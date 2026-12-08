//! Pure-Rust collocated cell-centered Finite Volume Method (FVM) `Screening Solver`
//! for 3D steady incompressible single-phase internal flow and forced-convection heat transfer.
//!
//! Discretization highlights:
//! - Collocated cell-centered FVM on the canonical face-based [`VolumeMesh`] IR
//!   (supports structured hex ducts, 5-block O-grid hex pipes, and unstructured tetrahedral Volume Meshes).
//! - Steady SIMPLE pressure-velocity coupling with Majumdar/Rhie-Chow face flux interpolation
//!   (under-relaxation-independent converged fluxes).
//! - Over-relaxed non-orthogonal diffusive flux decomposition (`Sf = E + T`) with
//!   explicit non-orthogonal pressure-correction pass on non-orthogonal meshes.
//! - Peclet-blended deferred-correction convection (2nd-order linear when `Pe <= 2`,
//!   smoothly bounded toward upwind at high `Pe`).
//! - Weighted least-squares (WLS) cell gradient reconstruction with exact linear boundary
//!   pressure extrapolation for accurate global force balance and pressure drop.
//! - Pure-Rust preconditioned iterative linear solvers on precomputed CSR sparsity graphs:
//!   Symmetric Gauss-Seidel Preconditioned Conjugate Gradient (SGS-PCG) for SPD pressure
//!   correction, and SGS-Preconditioned BiCGSTAB (with Gauss-Seidel fallback) for momentum
//!   and thermal energy equations.
//! - Direct reuse of [`ResidualHistory`], [`FieldData`], and [`RunSummary`] from [`crate::post`].

use crate::case_spec::{BoundaryPatchSpec, CaseSpec, HookField, HookTarget, PatchKind};
use crate::error::{CfdError, Result};
use crate::physics_hook::{CompiledHook, CompiledHookSet, HookEvalContext, HookVar, HookVariant};
use crate::post::{FieldData, ResidualHistory, RunSummary};
use crate::volume_mesh::VolumeMesh;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

/// Integrated flow and thermal diagnostics across a single `Boundary Patch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchFlowStats {
    pub name: String,
    pub kind: PatchKind,
    pub area_m2: f64,
    /// Net mass flow rate across patch (`kg/s`): positive = leaving domain, negative = entering.
    pub mass_flow_kg_s: f64,
    /// Area-averaged static pressure on the patch (`Pa`).
    pub avg_pressure_pa: f64,
    /// Mass-flow-weighted (or area-averaged) velocity magnitude (`m/s`).
    pub avg_velocity_m_s: f64,
    /// Area-averaged outward normal velocity (`m/s`).
    pub avg_normal_velocity_m_s: f64,
    /// Mass-flow-weighted (inlets/outlets) or area-averaged (walls) temperature (`K`).
    #[serde(default)]
    pub avg_temp_k: Option<f64>,
    /// Net heat transfer into the fluid across the patch (`W`), positive = heat entering domain.
    #[serde(default)]
    pub heat_transfer_w: Option<f64>,
}

/// Complete output of one `Screening Solver` run (`baseline` or `variant`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveOutput {
    pub variant: HookVariant,
    pub summary: RunSummary,
    pub residuals: ResidualHistory,
    pub fields: FieldData,
    pub patch_stats: Vec<PatchFlowStats>,
    pub warnings: Vec<String>,
}

/// Paired `baseline` + optional `variant` outputs from [`solve_both_variants`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolvePairOutput {
    pub baseline: SolveOutput,
    pub variant: Option<SolveOutput>,
}

// ============================================================================
// Small vector & linear-algebra primitives
// ============================================================================

use crate::vec3::{add3, dot3, norm3, scale3, sub3};

#[inline]
fn lerp3(a: [f64; 3], b: [f64; 3], g: f64) -> [f64; 3] {
    let om = 1.0 - g;
    [
        g * a[0] + om * b[0],
        g * a[1] + om * b[1],
        g * a[2] + om * b[2],
    ]
}

#[inline]
fn harmonic_mean(a: f64, b: f64, g: f64) -> f64 {
    let denom = g / a + (1.0 - g) / b;
    if denom > 0.0 && denom.is_finite() {
        1.0 / denom
    } else {
        g * a + (1.0 - g) * b
    }
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn norm2_slice(a: &[f64]) -> f64 {
    dot_slice(a, a).sqrt()
}

/// Invert a symmetric positive semi-definite 3x3 matrix with tiny ridge regularization
/// when rank-deficient (e.g., 1-cell-thick mesh slabs).
fn invert_sym3_safe(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let tr = m[0][0] + m[1][1] + m[2][2];
    if !tr.is_finite() || tr <= 1e-30 {
        return [[0.0; 3]; 3];
    }

    let det = det3(m);
    let scale3_ref = (tr / 3.0).powi(3);
    let a = if det > 1e-12 * scale3_ref {
        m
    } else {
        let eps = 1e-8 * tr;
        [
            [m[0][0] + eps, m[0][1], m[0][2]],
            [m[1][0], m[1][1] + eps, m[1][2]],
            [m[2][0], m[2][1], m[2][2] + eps],
        ]
    };

    let d = det3(a);
    if !d.is_finite() || d.abs() <= 1e-30 {
        return [[0.0; 3]; 3];
    }
    let inv_d = 1.0 / d;
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
    let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    [
        [c00 * inv_d, c01 * inv_d, c02 * inv_d],
        [c01 * inv_d, c11 * inv_d, c12 * inv_d],
        [c02 * inv_d, c12 * inv_d, c22 * inv_d],
    ]
}

#[inline]
fn det3(a: [[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

#[inline]
fn matvec3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

// ============================================================================
// Precomputed CSR sparsity pattern and iterative linear solvers
// ============================================================================

struct CsrPattern {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    diag_pos: Vec<usize>,
    face_on_pos: Vec<usize>,
    face_no_pos: Vec<usize>,
}

impl CsrPattern {
    fn from_mesh(mesh: &VolumeMesh) -> Result<Self> {
        let n = mesh.n_cells;
        let n_int = mesh.n_internal_faces();
        let mut rows: Vec<Vec<usize>> = (0..n).map(|c| vec![c]).collect();
        for f in 0..n_int {
            let o = mesh.owner[f];
            let nb = mesh.neighbour[f];
            rows[o].push(nb);
            rows[nb].push(o);
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut diag_pos = vec![0usize; n];
        row_ptr.push(0);
        for (c, row) in rows.iter_mut().enumerate() {
            row.sort_unstable();
            row.dedup();
            for &col in row.iter() {
                if col == c {
                    diag_pos[c] = col_idx.len();
                }
                col_idx.push(col);
            }
            row_ptr.push(col_idx.len());
        }

        let find_entry = |r: usize, c: usize| -> Result<usize> {
            let start = row_ptr[r];
            let end = row_ptr[r + 1];
            col_idx[start..end]
                .binary_search(&c)
                .map(|off| start + off)
                .map_err(|_| {
                    CfdError::Solver(format!("missing CSR sparsity entry ({r}, {c})"))
                })
        };

        let mut face_on_pos = Vec::with_capacity(n_int);
        let mut face_no_pos = Vec::with_capacity(n_int);
        for f in 0..n_int {
            let o = mesh.owner[f];
            let nb = mesh.neighbour[f];
            face_on_pos.push(find_entry(o, nb)?);
            face_no_pos.push(find_entry(nb, o)?);
        }

        Ok(Self {
            n,
            row_ptr,
            col_idx,
            diag_pos,
            face_on_pos,
            face_no_pos,
        })
    }

    #[inline]
    fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    fn matvec(&self, vals: &[f64], x: &[f64], y: &mut [f64]) {
        for (i, yi) in y.iter_mut().enumerate().take(self.n) {
            let mut sum = 0.0;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum += vals[k] * x[self.col_idx[k]];
            }
            *yi = sum;
        }
    }

    /// Apply Symmetric Gauss-Seidel preconditioner `z = M^{-1} r` where
    /// `M = (D + L) D^{-1} (D + U)` (exact SPD preconditioner when `A` is SPD).
    fn apply_sgs(&self, vals: &[f64], r: &[f64], z: &mut [f64]) {
        let n = self.n;
        // Forward sweep: (D + L) y = r
        for i in 0..n {
            let start = self.row_ptr[i];
            let dpos = self.diag_pos[i];
            let diag = vals[dpos];
            let mut sum = 0.0;
            for k in start..dpos {
                sum += vals[k] * z[self.col_idx[k]];
            }
            z[i] = if diag.abs() > 1e-30 {
                (r[i] - sum) / diag
            } else {
                0.0
            };
        }
        // Backward sweep: (D + U) z = D y
        for i in (0..n).rev() {
            let dpos = self.diag_pos[i];
            let end = self.row_ptr[i + 1];
            let diag = vals[dpos];
            if diag.abs() <= 1e-30 {
                continue;
            }
            let mut sum = 0.0;
            for k in (dpos + 1)..end {
                sum += vals[k] * z[self.col_idx[k]];
            }
            z[i] -= sum / diag;
        }
    }

    /// Perform `sweeps` forward-backward Gauss-Seidel sweeps directly on `A x = b`.
    fn gauss_seidel_sweeps(&self, vals: &[f64], b: &[f64], x: &mut [f64], sweeps: usize) {
        let n = self.n;
        for _ in 0..sweeps {
            for i in 0..n {
                let start = self.row_ptr[i];
                let dpos = self.diag_pos[i];
                let end = self.row_ptr[i + 1];
                let diag = vals[dpos];
                if diag.abs() <= 1e-30 {
                    continue;
                }
                let mut sum = 0.0;
                for k in start..dpos {
                    sum += vals[k] * x[self.col_idx[k]];
                }
                for k in (dpos + 1)..end {
                    sum += vals[k] * x[self.col_idx[k]];
                }
                x[i] = (b[i] - sum) / diag;
            }
            for i in (0..n).rev() {
                let start = self.row_ptr[i];
                let dpos = self.diag_pos[i];
                let end = self.row_ptr[i + 1];
                let diag = vals[dpos];
                if diag.abs() <= 1e-30 {
                    continue;
                }
                let mut sum = 0.0;
                for k in start..dpos {
                    sum += vals[k] * x[self.col_idx[k]];
                }
                for k in (dpos + 1)..end {
                    sum += vals[k] * x[self.col_idx[k]];
                }
                x[i] = (b[i] - sum) / diag;
            }
        }
    }
}

/// Reusable scratch buffers for zero-allocation-per-iteration linear solves.
struct LinearWorkspace {
    r: Vec<f64>,
    r_hat: Vec<f64>,
    p: Vec<f64>,
    v: Vec<f64>,
    s: Vec<f64>,
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    x_backup: Vec<f64>,
}

impl LinearWorkspace {
    fn new(n: usize) -> Self {
        Self {
            r: vec![0.0; n],
            r_hat: vec![0.0; n],
            p: vec![0.0; n],
            v: vec![0.0; n],
            s: vec![0.0; n],
            t: vec![0.0; n],
            y: vec![0.0; n],
            z: vec![0.0; n],
            x_backup: vec![0.0; n],
        }
    }
}

/// Tolerance and iteration budget for one sparse linear solve.
#[derive(Debug, Clone, Copy)]
struct LinearSolveConfig {
    max_iters: usize,
    rel_tol: f64,
    abs_tol: f64,
}

/// Borrowed view of current cell-centered primary fields for hook evaluation.
struct FieldState<'a> {
    u: &'a [f64],
    v: &'a [f64],
    w: &'a [f64],
    p: &'a [f64],
    temp: &'a [f64],
}

/// Solve SPD linear system `A x = b` via Symmetric Gauss-Seidel Preconditioned Conjugate Gradient.
fn solve_sgs_pcg(
    pat: &CsrPattern,
    vals: &[f64],
    b: &[f64],
    x: &mut [f64],
    ws: &mut LinearWorkspace,
    cfg: LinearSolveConfig,
) {
    let n = pat.n;
    pat.matvec(vals, x, &mut ws.v);
    for ((ri, &bi), &vi) in ws.r[..n].iter_mut().zip(&b[..n]).zip(&ws.v[..n]) {
        *ri = bi - vi;
    }
    let r0_norm = norm2_slice(&ws.r);
    if !r0_norm.is_finite() || r0_norm <= cfg.abs_tol {
        return;
    }
    let target = (r0_norm * cfg.rel_tol).max(cfg.abs_tol);

    pat.apply_sgs(vals, &ws.r, &mut ws.z);
    ws.p.copy_from_slice(&ws.z);
    let mut rz_old = dot_slice(&ws.r, &ws.z);
    if !rz_old.is_finite() || rz_old <= 1e-300 {
        pat.gauss_seidel_sweeps(vals, b, x, 20);
        return;
    }

    for _ in 0..cfg.max_iters {
        pat.matvec(vals, &ws.p, &mut ws.v);
        let p_ap = dot_slice(&ws.p, &ws.v);
        if !p_ap.is_finite() || p_ap <= 1e-300 {
            break;
        }
        let alpha = rz_old / p_ap;
        for ((xi, ri), (&pi, &vi)) in x[..n]
            .iter_mut()
            .zip(&mut ws.r[..n])
            .zip(ws.p[..n].iter().zip(&ws.v[..n]))
        {
            *xi += alpha * pi;
            *ri -= alpha * vi;
        }
        let r_norm = norm2_slice(&ws.r);
        if !r_norm.is_finite() || r_norm <= target {
            break;
        }
        pat.apply_sgs(vals, &ws.r, &mut ws.z);
        let rz_new = dot_slice(&ws.r, &ws.z);
        if !rz_new.is_finite() || rz_new <= 1e-300 {
            break;
        }
        let beta = rz_new / rz_old;
        for (pi, &zi) in ws.p[..n].iter_mut().zip(&ws.z[..n]) {
            *pi = zi + beta * *pi;
        }
        rz_old = rz_new;
    }
}

/// Solve non-symmetric diagonally dominant system `A x = b` via Right-Preconditioned
/// SGS-BiCGSTAB with guaranteed Gauss-Seidel fallback on breakdown.
fn solve_sgs_bicgstab(
    pat: &CsrPattern,
    vals: &[f64],
    b: &[f64],
    x: &mut [f64],
    ws: &mut LinearWorkspace,
    cfg: LinearSolveConfig,
) {
    let n = pat.n;
    ws.x_backup.copy_from_slice(x);
    pat.matvec(vals, x, &mut ws.v);
    for ((ri, &bi), &vi) in ws.r[..n].iter_mut().zip(&b[..n]).zip(&ws.v[..n]) {
        *ri = bi - vi;
    }
    let r0_norm = norm2_slice(&ws.r);
    if !r0_norm.is_finite() || r0_norm <= cfg.abs_tol {
        return;
    }
    let target = (r0_norm * cfg.rel_tol).max(cfg.abs_tol);

    ws.r_hat.copy_from_slice(&ws.r);
    ws.p.fill(0.0);
    ws.v.fill(0.0);

    let mut rho_old = 1.0_f64;
    let mut alpha = 1.0_f64;
    let mut omega = 1.0_f64;
    let mut broke_down = false;

    for iter in 0..cfg.max_iters {
        let rho = dot_slice(&ws.r_hat, &ws.r);
        if !rho.is_finite() || rho.abs() <= 1e-300 {
            broke_down = true;
            break;
        }
        if iter == 0 {
            ws.p.copy_from_slice(&ws.r);
        } else {
            if omega.abs() <= 1e-300 {
                broke_down = true;
                break;
            }
            let beta = (rho / rho_old) * (alpha / omega);
            if !beta.is_finite() {
                broke_down = true;
                break;
            }
            for ((pi, &ri), &vi) in ws.p[..n].iter_mut().zip(&ws.r[..n]).zip(&ws.v[..n]) {
                *pi = ri + beta * (*pi - omega * vi);
            }
        }

        pat.apply_sgs(vals, &ws.p, &mut ws.y);
        pat.matvec(vals, &ws.y, &mut ws.v);

        let rv = dot_slice(&ws.r_hat, &ws.v);
        if !rv.is_finite() || rv.abs() <= 1e-300 {
            broke_down = true;
            break;
        }
        alpha = rho / rv;

        for ((si, &ri), &vi) in ws.s[..n].iter_mut().zip(&ws.r[..n]).zip(&ws.v[..n]) {
            *si = ri - alpha * vi;
        }
        let s_norm = norm2_slice(&ws.s);
        if !s_norm.is_finite() {
            broke_down = true;
            break;
        }
        if s_norm <= target {
            for (xi, &yi) in x[..n].iter_mut().zip(&ws.y[..n]) {
                *xi += alpha * yi;
            }
            return;
        }

        pat.apply_sgs(vals, &ws.s, &mut ws.z);
        pat.matvec(vals, &ws.z, &mut ws.t);

        let tt = dot_slice(&ws.t, &ws.t);
        if !tt.is_finite() || tt <= 1e-300 {
            for (xi, &yi) in x[..n].iter_mut().zip(&ws.y[..n]) {
                *xi += alpha * yi;
            }
            broke_down = true;
            break;
        }
        omega = dot_slice(&ws.t, &ws.s) / tt;
        if !omega.is_finite() {
            broke_down = true;
            break;
        }
        for (((xi, ri), (&yi, &zi)), (&si, &ti)) in x[..n]
            .iter_mut()
            .zip(&mut ws.r[..n])
            .zip(ws.y[..n].iter().zip(&ws.z[..n]))
            .zip(ws.s[..n].iter().zip(&ws.t[..n]))
        {
            *xi += alpha * yi + omega * zi;
            *ri = si - omega * ti;
        }
        let r_norm = norm2_slice(&ws.r);
        if !r_norm.is_finite() {
            broke_down = true;
            break;
        }
        if r_norm <= target {
            return;
        }
        rho_old = rho;
    }

    if broke_down {
        pat.matvec(vals, x, &mut ws.v);
        let mut cur_r2 = 0.0;
        let mut finite = true;
        for (&bi, &vi) in b[..n].iter().zip(&ws.v[..n]) {
            let ri = bi - vi;
            if !ri.is_finite() {
                finite = false;
                break;
            }
            cur_r2 += ri * ri;
        }
        if !finite || cur_r2.sqrt() > r0_norm {
            x.copy_from_slice(&ws.x_backup);
        }
        pat.gauss_seidel_sweeps(vals, b, x, 16);
    }
}

// ============================================================================
// Precomputed FVM face geometry & Weighted Least-Squares (WLS) gradients
// ============================================================================

struct InternalFaceGeom {
    owner: usize,
    neighbour: usize,
    sf: [f64; 3],
    normal: [f64; 3],
    d_vec: [f64; 3],
    g_f: f64,
    d_geom: f64,
    t_vec: [f64; 3],
    non_ortho_weight: f64,
}

struct BoundaryFaceGeom {
    face_idx: usize,
    owner: usize,
    patch_idx: usize,
    center: [f64; 3],
    sf: [f64; 3],
    area: f64,
    normal: [f64; 3],
    d_b: [f64; 3],
    d_perp: f64,
    d_geom: f64,
    t_vec: [f64; 3],
    non_ortho_weight: f64,
}

struct MeshGeom {
    internal: Vec<InternalFaceGeom>,
    boundary: Vec<BoundaryFaceGeom>,
    has_non_ortho: bool,
}

impl MeshGeom {
    fn from_mesh(mesh: &VolumeMesh) -> Self {
        let n_int = mesh.n_internal_faces();
        let n_faces = mesh.faces.len();
        let mut internal = Vec::with_capacity(n_int);
        let mut has_non_ortho = false;

        for f in 0..n_int {
            let owner = mesh.owner[f];
            let neighbour = mesh.neighbour[f];
            let co = mesh.cell_centroids[owner];
            let cn = mesh.cell_centroids[neighbour];
            let cf = mesh.face_centers[f];
            let sf = mesh.face_area_vectors[f];
            let area = mesh.face_areas[f];
            let normal = scale3(sf, 1.0 / area.max(1e-30));

            let d_vec = sub3(cn, co);
            let d_len = norm3(d_vec).max(1e-30);

            let do_n = dot3(sub3(cf, co), normal);
            let dn_n = dot3(sub3(cn, cf), normal);
            let g_raw = if do_n > 0.0 && dn_n > 0.0 {
                dn_n / (do_n + dn_n)
            } else {
                let do_e = norm3(sub3(cf, co));
                let dn_e = norm3(sub3(cn, cf));
                if do_e + dn_e > 1e-30 {
                    dn_e / (do_e + dn_e)
                } else {
                    0.5
                }
            };
            let g_f = g_raw.clamp(0.05, 0.95);

            // Over-relaxed decomposition: Sf = E + T, E = d_geom * d_vec.
            let proj = dot3(sf, d_vec);
            let cos_theta = (proj / (area * d_len)).clamp(0.0, 1.0);
            let cos_safe = cos_theta.max(0.25);
            let d_geom = area / (d_len * cos_safe);
            let e_vec = scale3(d_vec, d_geom);
            let t_vec = sub3(sf, e_vec);
            if norm3(t_vec) > 1e-4 * area {
                has_non_ortho = true;
            }
            let non_ortho_weight = (cos_theta / 0.5).clamp(0.0, 1.0);

            internal.push(InternalFaceGeom {
                owner,
                neighbour,
                sf,
                normal,
                d_vec,
                g_f,
                d_geom,
                t_vec,
                non_ortho_weight,
            });
        }

        let mut face_patch_lookup = vec![0usize; n_faces - n_int];
        for (pi, patch) in mesh.patches.iter().enumerate() {
            let start = patch.start_face.saturating_sub(n_int);
            let end = (patch.start_face + patch.n_faces).saturating_sub(n_int);
            for slot in &mut face_patch_lookup[start..end] {
                *slot = pi;
            }
        }

        let mut boundary = Vec::with_capacity(n_faces - n_int);
        for (bf, &patch_idx) in face_patch_lookup.iter().enumerate() {
            let f = n_int + bf;
            let owner = mesh.owner[f];
            let co = mesh.cell_centroids[owner];
            let cf = mesh.face_centers[f];
            let sf = mesh.face_area_vectors[f];
            let area = mesh.face_areas[f];
            let normal = scale3(sf, 1.0 / area.max(1e-30));

            let d_b = sub3(cf, co);
            let d_len = norm3(d_b).max(1e-30);
            let d_perp = dot3(d_b, normal).max(1e-12);

            let proj = dot3(sf, d_b);
            let cos_theta = (proj / (area * d_len)).clamp(0.0, 1.0);
            let cos_safe = cos_theta.max(0.25);
            let d_geom = area / (d_len * cos_safe);
            let e_vec = scale3(d_b, d_geom);
            let t_vec = sub3(sf, e_vec);
            if norm3(t_vec) > 1e-4 * area {
                has_non_ortho = true;
            }
            let non_ortho_weight = (cos_theta / 0.5).clamp(0.0, 1.0);

            boundary.push(BoundaryFaceGeom {
                face_idx: f,
                owner,
                patch_idx,
                center: cf,
                sf,
                area,
                normal,
                d_b,
                d_perp,
                d_geom,
                t_vec,
                non_ortho_weight,
            });
        }

        Self {
            internal,
            boundary,
            has_non_ortho,
        }
    }
}

/// Precomputed per-cell inverse 3x3 normal matrix for Weighted Least-Squares gradient reconstruction.
struct WlsMatrices {
    inv_g: Vec<[[f64; 3]; 3]>,
}

impl WlsMatrices {
    fn build(n_cells: usize, geom: &MeshGeom, include_bface: &[bool]) -> Self {
        let mut g_mat = vec![[[0.0_f64; 3]; 3]; n_cells];

        let mut accum = |c: usize, d: [f64; 3]| {
            let d2 = dot3(d, d);
            if d2 <= 1e-30 {
                return;
            }
            let w = 1.0 / d2;
            for r in 0..3 {
                for col in 0..3 {
                    g_mat[c][r][col] += w * d[r] * d[col];
                }
            }
        };

        for f in &geom.internal {
            accum(f.owner, f.d_vec);
            accum(f.neighbour, scale3(f.d_vec, -1.0));
        }
        for (bf, b) in geom.boundary.iter().enumerate() {
            if include_bface[bf] {
                accum(b.owner, b.d_b);
            }
        }

        let inv_g = g_mat.into_iter().map(invert_sym3_safe).collect();
        Self { inv_g }
    }

    fn compute_scalar_grad(
        &self,
        geom: &MeshGeom,
        phi: &[f64],
        bface_dirichlet: &[Option<f64>],
        out_grad: &mut [[f64; 3]],
    ) {
        let n = self.inv_g.len();
        for g in out_grad.iter_mut().take(n) {
            *g = [0.0; 3];
        }

        for f in &geom.internal {
            let d2 = dot3(f.d_vec, f.d_vec);
            if d2 <= 1e-30 {
                continue;
            }
            let w = 1.0 / d2;
            let dphi = phi[f.neighbour] - phi[f.owner];
            let contrib = scale3(f.d_vec, w * dphi);
            out_grad[f.owner] = add3(out_grad[f.owner], contrib);
            out_grad[f.neighbour] = add3(out_grad[f.neighbour], contrib);
        }

        for (bf, b) in geom.boundary.iter().enumerate() {
            if let Some(phi_b) = bface_dirichlet[bf] {
                let d2 = dot3(b.d_b, b.d_b);
                if d2 <= 1e-30 {
                    continue;
                }
                let w = 1.0 / d2;
                let dphi = phi_b - phi[b.owner];
                let contrib = scale3(b.d_b, w * dphi);
                out_grad[b.owner] = add3(out_grad[b.owner], contrib);
            }
        }

        for (og, &inv) in out_grad[..n].iter_mut().zip(&self.inv_g[..n]) {
            *og = matvec3(inv, *og);
        }
    }
}

// ============================================================================
// Boundary Conditions & Physics Hook resolution
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum VelBc {
    Fixed([f64; 3]),
    ZeroGradient,
    Slip,
}

#[derive(Debug, Clone, Copy)]
enum PresBc {
    Fixed(f64),
    ZeroGradient,
}

#[derive(Debug, Clone, Copy)]
enum TempBc {
    Fixed(f64),
    HeatFlux(f64),
    Adiabatic,
    ZeroGradient { backflow_temp: f64 },
}

fn hook_uses_field_vars(hook: &CompiledHook, variant: HookVariant) -> bool {
    hook.uses_var(variant, HookVar::Temp)
        || hook.uses_var(variant, HookVar::P)
        || hook.uses_var(variant, HookVar::U)
        || hook.uses_var(variant, HookVar::V)
        || hook.uses_var(variant, HookVar::W)
}

fn find_patch_hook<'a>(
    patch_spec: Option<&BoundaryPatchSpec>,
    patch_name: &str,
    field: HookField,
    hooks: &'a CompiledHookSet,
) -> Option<&'a CompiledHook> {
    if let Some(ps) = patch_spec {
        if let Some(ref hname) = ps.hook {
            if let Some(h) = hooks.get(hname) {
                if h.field() == field
                    && matches!(
                        h.target(),
                        HookTarget::BoundaryProfile | HookTarget::WallHeatFlux
                    )
                {
                    return Some(h);
                }
            }
        }
    }
    hooks.find_for_patch(patch_name, field).filter(|h| {
        matches!(
            h.target(),
            HookTarget::BoundaryProfile | HookTarget::WallHeatFlux
        )
    })
}

struct PatchHookBindings<'a> {
    spec: Option<&'a BoundaryPatchSpec>,
    kind: PatchKind,
    vel_mag: Option<&'a CompiledHook>,
    vel_x: Option<&'a CompiledHook>,
    vel_y: Option<&'a CompiledHook>,
    vel_z: Option<&'a CompiledHook>,
    pressure: Option<&'a CompiledHook>,
    temp: Option<&'a CompiledHook>,
    heat_flux: Option<&'a CompiledHook>,
}

struct BoundaryState {
    vel: Vec<VelBc>,
    pres: Vec<PresBc>,
    temp: Vec<TempBc>,
    has_fixed_pressure: bool,
    has_dynamic_bcs: bool,
    zero_tangential_wall_patches: Vec<usize>,
}

fn resolve_patch_bindings<'a>(
    spec: &'a CaseSpec,
    mesh: &VolumeMesh,
    hooks: &'a CompiledHookSet,
) -> Result<Vec<PatchHookBindings<'a>>> {
    let mut bindings = Vec::with_capacity(mesh.patches.len());
    for mp in &mesh.patches {
        let ps = spec.patches.iter().find(|p| p.name == mp.name);
        if let Some(p) = ps {
            if p.kind != mp.kind {
                return Err(CfdError::Solver(format!(
                    "Boundary Patch '{}' kind mismatch: CaseSpec has {:?}, VolumeMesh has {:?}",
                    mp.name, p.kind, mp.kind
                )));
            }
        } else if matches!(mp.kind, PatchKind::Inlet) {
            return Err(CfdError::Solver(format!(
                "VolumeMesh inlet patch '{}' is missing from CaseSpec.patches",
                mp.name
            )));
        }
        bindings.push(PatchHookBindings {
            spec: ps,
            kind: mp.kind,
            vel_mag: find_patch_hook(ps, &mp.name, HookField::Velocity, hooks),
            vel_x: find_patch_hook(ps, &mp.name, HookField::VelocityX, hooks),
            vel_y: find_patch_hook(ps, &mp.name, HookField::VelocityY, hooks),
            vel_z: find_patch_hook(ps, &mp.name, HookField::VelocityZ, hooks),
            pressure: find_patch_hook(ps, &mp.name, HookField::Pressure, hooks),
            temp: find_patch_hook(ps, &mp.name, HookField::Temperature, hooks),
            heat_flux: find_patch_hook(ps, &mp.name, HookField::HeatFlux, hooks),
        });
    }
    Ok(bindings)
}

fn evaluate_boundary_state(
    spec: &CaseSpec,
    geom: &MeshGeom,
    bindings: &[PatchHookBindings<'_>],
    variant: HookVariant,
    state: &FieldState<'_>,
) -> Result<BoundaryState> {
    let n_bf = geom.boundary.len();
    let mut vel_bcs = Vec::with_capacity(n_bf);
    let mut pres_bcs = Vec::with_capacity(n_bf);
    let mut temp_bcs = Vec::with_capacity(n_bf);
    let mut has_fixed_pressure = false;
    let mut wall_configured_nonzero = vec![false; bindings.len()];
    let mut wall_tangential_nonzero = vec![false; bindings.len()];

    let mut has_dynamic_bcs = false;
    for b in bindings {
        for h in [
            b.vel_mag,
            b.vel_x,
            b.vel_y,
            b.vel_z,
            b.pressure,
            b.temp,
            b.heat_flux,
        ]
        .into_iter()
        .flatten()
        {
            if hook_uses_field_vars(h, variant) {
                has_dynamic_bcs = true;
            }
        }
    }

    for bf in &geom.boundary {
        let b = &bindings[bf.patch_idx];
        let o = bf.owner;
        let ctx = HookEvalContext::from_position(bf.center)
            .with_temperature(state.temp[o])
            .with_pressure(state.p[o])
            .with_velocity([state.u[o], state.v[o], state.w[o]]);

        let (vbc, pbc) = match b.kind {
            PatchKind::Inlet => {
                if let Some(h) = b.vel_mag {
                    let mag = h.eval_checked(variant, &ctx)?;
                    (VelBc::Fixed(scale3(bf.normal, -mag)), PresBc::ZeroGradient)
                } else if b.vel_x.is_some() || b.vel_y.is_some() || b.vel_z.is_some() {
                    let base = b.spec.and_then(|s| s.velocity).unwrap_or([0.0; 3]);
                    let vx = match b.vel_x {
                        Some(h) => h.eval_checked(variant, &ctx)?,
                        None => base[0],
                    };
                    let vy = match b.vel_y {
                        Some(h) => h.eval_checked(variant, &ctx)?,
                        None => base[1],
                    };
                    let vz = match b.vel_z {
                        Some(h) => h.eval_checked(variant, &ctx)?,
                        None => base[2],
                    };
                    (VelBc::Fixed([vx, vy, vz]), PresBc::ZeroGradient)
                } else if let Some(v_vec) = b.spec.and_then(|s| s.velocity) {
                    (VelBc::Fixed(v_vec), PresBc::ZeroGradient)
                } else if let Some(vmag) = b.spec.and_then(|s| s.velocity_magnitude) {
                    (VelBc::Fixed(scale3(bf.normal, -vmag)), PresBc::ZeroGradient)
                } else if let Some(h) = b.pressure {
                    let pb = h.eval_checked(variant, &ctx)?;
                    has_fixed_pressure = true;
                    (VelBc::ZeroGradient, PresBc::Fixed(pb))
                } else if let Some(pb) = b.spec.and_then(|s| s.pressure) {
                    has_fixed_pressure = true;
                    (VelBc::ZeroGradient, PresBc::Fixed(pb))
                } else {
                    return Err(CfdError::Solver(
                        "inlet patch has neither velocity nor pressure boundary condition".into(),
                    ));
                }
            }
            PatchKind::Outlet => {
                let pb = if let Some(h) = b.pressure {
                    h.eval_checked(variant, &ctx)?
                } else {
                    b.spec
                        .and_then(|s| s.pressure)
                        .unwrap_or(spec.fluid.reference_pressure)
                };
                has_fixed_pressure = true;
                (VelBc::ZeroGradient, PresBc::Fixed(pb))
            }
            PatchKind::Wall => {
                let is_slip = b.spec.is_some_and(|s| s.slip);
                let vbc = if is_slip {
                    VelBc::Slip
                } else if b.vel_x.is_some() || b.vel_y.is_some() || b.vel_z.is_some() {
                    let base = b.spec.and_then(|s| s.velocity).unwrap_or([0.0; 3]);
                    let vx = match b.vel_x {
                        Some(h) => h.eval_checked(variant, &ctx)?,
                        None => base[0],
                    };
                    let vy = match b.vel_y {
                        Some(h) => h.eval_checked(variant, &ctx)?,
                        None => base[1],
                    };
                    let vz = match b.vel_z {
                        Some(h) => h.eval_checked(variant, &ctx)?,
                        None => base[2],
                    };
                    let raw = [vx, vy, vz];
                    // Enforce impermeability: project out any normal component across walls.
                    let vn = dot3(raw, bf.normal);
                    let tan = sub3(raw, scale3(bf.normal, vn));
                    let raw_sq = dot3(raw, raw);
                    if raw_sq > 1e-24 {
                        wall_configured_nonzero[bf.patch_idx] = true;
                        if dot3(tan, tan) > 1e-24 * raw_sq {
                            wall_tangential_nonzero[bf.patch_idx] = true;
                        }
                    }
                    VelBc::Fixed(tan)
                } else if let Some(h) = b.vel_mag {
                    let mag = h.eval_checked(variant, &ctx)?;
                    let fallback_dir = if bf.normal[0].abs() < 0.9 {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let ref_dir = b.spec.and_then(|s| s.velocity).unwrap_or(fallback_dir);
                    let tan = sub3(ref_dir, scale3(bf.normal, dot3(ref_dir, bf.normal)));
                    let tan_len = norm3(tan);
                    if mag.abs() > 1e-12 {
                        wall_configured_nonzero[bf.patch_idx] = true;
                    }
                    if tan_len > 1e-12 {
                        if mag.abs() > 1e-12 {
                            wall_tangential_nonzero[bf.patch_idx] = true;
                        }
                        VelBc::Fixed(scale3(tan, mag / tan_len))
                    } else {
                        VelBc::Fixed([0.0, 0.0, 0.0])
                    }
                } else if let Some(v_vec) = b.spec.and_then(|s| s.velocity) {
                    // Enforce zero normal flux across moving walls by keeping only tangential shear velocity.
                    let vn = dot3(v_vec, bf.normal);
                    let tan = sub3(v_vec, scale3(bf.normal, vn));
                    let raw_sq = dot3(v_vec, v_vec);
                    if raw_sq > 1e-24 {
                        wall_configured_nonzero[bf.patch_idx] = true;
                        if dot3(tan, tan) > 1e-24 * raw_sq {
                            wall_tangential_nonzero[bf.patch_idx] = true;
                        }
                    }
                    VelBc::Fixed(tan)
                } else {
                    VelBc::Fixed([0.0, 0.0, 0.0])
                };
                (vbc, PresBc::ZeroGradient)
            }
            PatchKind::Symmetry => (VelBc::Slip, PresBc::ZeroGradient),
        };

        let tbc = match b.kind {
            PatchKind::Inlet => {
                if let Some(h) = b.temp {
                    let tb = h.eval_checked(variant, &ctx)?;
                    TempBc::Fixed(tb)
                } else {
                    let tb = b
                        .spec
                        .and_then(|s| s.temperature)
                        .unwrap_or(spec.thermal.initial_temperature);
                    TempBc::Fixed(tb)
                }
            }
            PatchKind::Outlet => {
                let backflow_temp = b
                    .spec
                    .and_then(|s| s.temperature)
                    .unwrap_or(spec.thermal.initial_temperature);
                TempBc::ZeroGradient { backflow_temp }
            }
            PatchKind::Wall => {
                if let Some(h) = b.temp {
                    TempBc::Fixed(h.eval_checked(variant, &ctx)?)
                } else if let Some(h) = b.heat_flux {
                    TempBc::HeatFlux(h.eval_checked(variant, &ctx)?)
                } else if let Some(tb) = b.spec.and_then(|s| s.temperature) {
                    TempBc::Fixed(tb)
                } else if let Some(qf) = b.spec.and_then(|s| s.heat_flux) {
                    TempBc::HeatFlux(qf)
                } else {
                    TempBc::Adiabatic
                }
            }
            PatchKind::Symmetry => TempBc::Adiabatic,
        };

        vel_bcs.push(vbc);
        pres_bcs.push(pbc);
        temp_bcs.push(tbc);
    }

    let zero_tangential_wall_patches = (0..bindings.len())
        .filter(|&p| wall_configured_nonzero[p] && !wall_tangential_nonzero[p])
        .collect();

    Ok(BoundaryState {
        vel: vel_bcs,
        pres: pres_bcs,
        temp: temp_bcs,
        has_fixed_pressure,
        has_dynamic_bcs,
        zero_tangential_wall_patches,
    })
}

/// Evaluate volumetric material properties and body/heat sources across all cells.
struct CellPhysics {
    rho: Vec<f64>,
    mu: Vec<f64>,
    k: Vec<f64>,
    q_vol: Vec<f64>,
    mom_src: Vec<[f64; 3]>,
}

struct PhysicsHooks<'a> {
    rho: Option<&'a CompiledHook>,
    mu: Option<&'a CompiledHook>,
    k: Option<&'a CompiledHook>,
    q_vol: Vec<&'a CompiledHook>,
    mom_x: Vec<&'a CompiledHook>,
    mom_y: Vec<&'a CompiledHook>,
    mom_z: Vec<&'a CompiledHook>,
    has_dynamic: bool,
}

impl<'a> PhysicsHooks<'a> {
    fn from_set(hooks: &'a CompiledHookSet, variant: HookVariant) -> Self {
        let rho = hooks.find_by_target_and_field(HookTarget::MaterialProperty, HookField::Density);
        let mu = hooks.find_by_target_and_field(HookTarget::MaterialProperty, HookField::Viscosity);
        let k = hooks.find_by_target_and_field(
            HookTarget::MaterialProperty,
            HookField::ThermalConductivity,
        );
        let mut q_vol = Vec::new();
        let mut mom_x = Vec::new();
        let mut mom_y = Vec::new();
        let mut mom_z = Vec::new();
        for h in hooks.hooks() {
            if h.target() == HookTarget::VolumetricSource {
                match h.field() {
                    HookField::HeatSource => q_vol.push(h),
                    HookField::MomentumSourceX => mom_x.push(h),
                    HookField::MomentumSourceY => mom_y.push(h),
                    HookField::MomentumSourceZ => mom_z.push(h),
                    _ => {}
                }
            }
        }
        let has_dynamic = [rho, mu, k]
            .into_iter()
            .flatten()
            .chain(q_vol.iter().copied())
            .chain(mom_x.iter().copied())
            .chain(mom_y.iter().copied())
            .chain(mom_z.iter().copied())
            .any(|h| hook_uses_field_vars(h, variant));

        Self {
            rho,
            mu,
            k,
            q_vol,
            mom_x,
            mom_y,
            mom_z,
            has_dynamic,
        }
    }

    fn evaluate(
        &self,
        spec: &CaseSpec,
        mesh: &VolumeMesh,
        variant: HookVariant,
        state: &FieldState<'_>,
        out: &mut CellPhysics,
    ) -> Result<()> {
        let n = mesh.n_cells;
        let base_q = spec.thermal.volumetric_heat_source.unwrap_or(0.0);
        let any_hook = self.rho.is_some()
            || self.mu.is_some()
            || self.k.is_some()
            || !self.q_vol.is_empty()
            || !self.mom_x.is_empty()
            || !self.mom_y.is_empty()
            || !self.mom_z.is_empty();

        if !any_hook {
            out.rho.fill(spec.fluid.density);
            out.mu.fill(spec.fluid.viscosity);
            out.k.fill(spec.fluid.thermal_conductivity);
            out.q_vol.fill(base_q);
            out.mom_src.fill([0.0; 3]);
            return Ok(());
        }

        for c in 0..n {
            let ctx = HookEvalContext::from_position(mesh.cell_centroids[c])
                .with_temperature(state.temp[c])
                .with_pressure(state.p[c])
                .with_velocity([state.u[c], state.v[c], state.w[c]]);

            let rho_c = match self.rho {
                Some(h) => {
                    let val = h.eval_checked(variant, &ctx)?;
                    if val <= 0.0 {
                        return Err(CfdError::Solver(format!(
                            "density Physics Hook '{}' evaluated to non-positive value {val} at cell {c}",
                            h.name()
                        )));
                    }
                    val
                }
                None => spec.fluid.density,
            };
            let mu_c = match self.mu {
                Some(h) => {
                    let val = h.eval_checked(variant, &ctx)?;
                    if val <= 0.0 {
                        return Err(CfdError::Solver(format!(
                            "viscosity Physics Hook '{}' evaluated to non-positive value {val} at cell {c}",
                            h.name()
                        )));
                    }
                    val
                }
                None => spec.fluid.viscosity,
            };
            let k_c = match self.k {
                Some(h) => {
                    let val = h.eval_checked(variant, &ctx)?;
                    if val <= 0.0 {
                        return Err(CfdError::Solver(format!(
                            "thermal conductivity Physics Hook '{}' evaluated to non-positive value {val} at cell {c}",
                            h.name()
                        )));
                    }
                    val
                }
                None => spec.fluid.thermal_conductivity,
            };

            let mut q_c = base_q;
            for h in &self.q_vol {
                q_c += h.eval_checked(variant, &ctx)?;
            }

            let mut mx = 0.0;
            for h in &self.mom_x {
                mx += h.eval_checked(variant, &ctx)?;
            }
            let mut my = 0.0;
            for h in &self.mom_y {
                my += h.eval_checked(variant, &ctx)?;
            }
            let mut mz = 0.0;
            for h in &self.mom_z {
                mz += h.eval_checked(variant, &ctx)?;
            }

            out.rho[c] = rho_c;
            out.mu[c] = mu_c;
            out.k[c] = k_c;
            out.q_vol[c] = q_c;
            out.mom_src[c] = [mx, my, mz];
        }
        Ok(())
    }
}

// ============================================================================
// Hydraulic diameter & post-solve conservation diagnostics
// ============================================================================

/// Compute domain axis-aligned bounding-box extents `[lx, ly, lz]` from `mesh.points`.
fn compute_domain_extents(mesh: &VolumeMesh) -> [f64; 3] {
    if mesh.points.is_empty() {
        return [0.0; 3];
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &pt in &mesh.points {
        for k in 0..3 {
            lo[k] = lo[k].min(pt[k]);
            hi[k] = hi[k].max(pt[k]);
        }
    }
    [
        (hi[0] - lo[0]).max(0.0),
        (hi[1] - lo[1]).max(0.0),
        (hi[2] - lo[2]).max(0.0),
    ]
}

/// Project anisotropic component-wise momentum inverse-diagonal `d = [V/a_u, V/a_v, V/a_w]`
/// onto face unit normal `n`: `d_n = d_x n_x^2 + d_y n_y^2 + d_z n_z^2`.
#[inline]
fn normal_d(d: [f64; 3], n: [f64; 3]) -> f64 {
    d[0] * n[0] * n[0] + d[1] * n[1] * n[1] + d[2] * n[2] * n[2]
}

/// Compute exact inlet perimeter from boundary edges of all inlet faces, returning
/// `(inlet_area, inlet_perimeter, hydraulic_diameter)`.
fn compute_inlet_hydraulic_diameter(mesh: &VolumeMesh) -> (f64, f64, f64) {
    let mut inlet_area = 0.0;
    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();

    for patch in &mesh.patches {
        if patch.kind != PatchKind::Inlet {
            continue;
        }
        inlet_area += patch.area;
        let end = patch.start_face + patch.n_faces;
        for f in patch.start_face..end {
            let verts = &mesh.faces[f];
            let k = verts.len();
            for i in 0..k {
                let a = verts[i];
                let b = verts[(i + 1) % k];
                let key = if a < b { (a, b) } else { (b, a) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
    }

    let mut perim = 0.0;
    for ((a, b), count) in edge_counts {
        if count == 1 {
            perim += norm3(sub3(mesh.points[b], mesh.points[a]));
        }
    }

    let dh = if perim > 1e-12 && inlet_area > 1e-18 {
        4.0 * inlet_area / perim
    } else if inlet_area > 1e-18 {
        (4.0 * inlet_area / PI).sqrt()
    } else {
        0.0
    };
    (inlet_area, perim, dh)
}

// ============================================================================
// Public Screening Solver Entrypoints
// ============================================================================

/// Solve 3D steady incompressible internal flow (and coupled forced-convection heat transfer
/// when active on `spec`) on `mesh` using the collocated FVM SIMPLE Screening Solver.
pub fn solve_screening(
    spec: &CaseSpec,
    mesh: &VolumeMesh,
    hooks: &CompiledHookSet,
    variant: HookVariant,
) -> Result<SolveOutput> {
    spec.validate()?;
    mesh.validate()?;

    let n = mesh.n_cells;
    let n_int = mesh.n_internal_faces();
    let n_faces = mesh.faces.len();
    let n_bf = n_faces - n_int;
    let thermal_active = spec.thermal_active();

    let pat = CsrPattern::from_mesh(mesh)?;
    let geom = MeshGeom::from_mesh(mesh);
    let patch_bindings = resolve_patch_bindings(spec, mesh, hooks)?;
    let phys_hooks = PhysicsHooks::from_set(hooks, variant);

    // Initialize primary fields.
    let mut u = vec![0.0_f64; n];
    let mut v = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];
    let mut p = vec![spec.fluid.reference_pressure; n];
    let mut temp = vec![spec.thermal.initial_temperature; n];

    let init_state = FieldState {
        u: &u,
        v: &v,
        w: &w,
        p: &p,
        temp: &temp,
    };
    let mut bcs =
        evaluate_boundary_state(spec, &geom, &patch_bindings, variant, &init_state)?;

    let mut phys = CellPhysics {
        rho: vec![spec.fluid.density; n],
        mu: vec![spec.fluid.viscosity; n],
        k: vec![spec.fluid.thermal_conductivity; n],
        q_vol: vec![spec.thermal.volumetric_heat_source.unwrap_or(0.0); n],
        mom_src: vec![[0.0; 3]; n],
    };
    phys_hooks.evaluate(spec, mesh, variant, &init_state, &mut phys)?;

    // Initialize pressure from average fixed-pressure outlet, velocity from average inlet,
    // and thermal reference shift from bulk inlet temperature.
    let mut p_out_sum = 0.0;
    let mut p_out_area = 0.0;
    let mut u_in_sum = [0.0; 3];
    let mut a_in_sum = 0.0;
    let mut m_in_init = 0.0;
    let mut mt_in_init = 0.0;
    let mut at_in_init = 0.0;
    let mut a_in_t_init = 0.0;

    for (bf, bg) in geom.boundary.iter().enumerate() {
        if let PresBc::Fixed(pb) = bcs.pres[bf] {
            if mesh.patches[bg.patch_idx].kind == PatchKind::Outlet {
                p_out_sum += pb * bg.area;
                p_out_area += bg.area;
            }
        }
        if mesh.patches[bg.patch_idx].kind == PatchKind::Inlet {
            a_in_sum += bg.area;
            if let TempBc::Fixed(tb) = bcs.temp[bf] {
                at_in_init += tb * bg.area;
                a_in_t_init += bg.area;
            }
            if let VelBc::Fixed(ub) = bcs.vel[bf] {
                u_in_sum = add3(u_in_sum, scale3(ub, bg.area));
                let m_in_f = (-phys.rho[bg.owner] * dot3(ub, bg.sf)).max(0.0);
                m_in_init += m_in_f;
                if let TempBc::Fixed(tb) = bcs.temp[bf] {
                    mt_in_init += m_in_f * tb;
                }
            }
        }
    }

    let p_init = if p_out_area > 1e-18 {
        p_out_sum / p_out_area
    } else {
        spec.fluid.reference_pressure
    };
    p.fill(p_init);

    let u_init = if a_in_sum > 1e-18 {
        scale3(u_in_sum, 1.0 / a_in_sum)
    } else {
        [0.0; 3]
    };
    for c in 0..n {
        u[c] = u_init[0];
        v[c] = u_init[1];
        w[c] = u_init[2];
    }

    let t_ref_bulk = if m_in_init > 1e-18 && mt_in_init > 0.0 {
        mt_in_init / m_in_init
    } else if a_in_t_init > 1e-18 {
        at_in_init / a_in_t_init
    } else {
        spec.thermal.initial_temperature
    };
    if thermal_active {
        temp.fill(t_ref_bulk);
    }

    let domain_extents = compute_domain_extents(mesh);
    let max_domain_extent = domain_extents[0]
        .max(domain_extents[1])
        .max(domain_extents[2])
        .max(1e-12);
    let vol_total_geom: f64 = mesh.cell_volumes.iter().sum();

    // Initialize face mass fluxes conservatively at inlets/outlets.
    let mut face_mdot = vec![0.0_f64; n_faces];
    for (f, ig) in geom.internal.iter().enumerate() {
        let rho_f = ig.g_f * phys.rho[ig.owner] + (1.0 - ig.g_f) * phys.rho[ig.neighbour];
        face_mdot[f] = rho_f * dot3(u_init, ig.sf);
    }
    let mut total_m_in = 0.0;
    let mut total_out_area = 0.0;
    for (bf, bg) in geom.boundary.iter().enumerate() {
        if mesh.patches[bg.patch_idx].kind == PatchKind::Wall {
            face_mdot[bg.face_idx] = 0.0;
            continue;
        }
        match bcs.vel[bf] {
            VelBc::Fixed(ub) => {
                let mf = phys.rho[bg.owner] * dot3(ub, bg.sf);
                face_mdot[bg.face_idx] = mf;
                if mf < 0.0 {
                    total_m_in += -mf;
                }
            }
            VelBc::Slip => {
                face_mdot[bg.face_idx] = 0.0;
            }
            VelBc::ZeroGradient => {
                if mesh.patches[bg.patch_idx].kind == PatchKind::Outlet {
                    total_out_area += bg.area;
                }
            }
        }
    }
    if total_out_area > 1e-18 && total_m_in > 0.0 {
        let flux_per_area = total_m_in / total_out_area;
        for (bf, bg) in geom.boundary.iter().enumerate() {
            if matches!(bcs.vel[bf], VelBc::ZeroGradient)
                && mesh.patches[bg.patch_idx].kind == PatchKind::Outlet
            {
                face_mdot[bg.face_idx] = flux_per_area * bg.area;
            }
        }
    }

    // Precompute WLS gradient matrices for pressure, velocity, and temperature.
    let p_dirichlet_flags: Vec<bool> = bcs
        .pres
        .iter()
        .map(|bc| matches!(bc, PresBc::Fixed(_)))
        .collect();
    let u_dirichlet_flags: Vec<bool> = bcs
        .vel
        .iter()
        .map(|bc| matches!(bc, VelBc::Fixed(_)))
        .collect();
    let t_dirichlet_flags: Vec<bool> = bcs
        .temp
        .iter()
        .map(|bc| matches!(bc, TempBc::Fixed(_)))
        .collect();

    let wls_p = WlsMatrices::build(n, &geom, &p_dirichlet_flags);
    let wls_u = WlsMatrices::build(n, &geom, &u_dirichlet_flags);
    let wls_t = WlsMatrices::build(n, &geom, &t_dirichlet_flags);

    // Reusable work arrays (zero allocations inside SIMPLE loop).
    let mut vals = vec![0.0_f64; pat.nnz()];
    let mut rhs = vec![0.0_f64; n];
    let mut ws = LinearWorkspace::new(n);

    let mut grad_p = vec![[0.0_f64; 3]; n];
    let mut grad_u = vec![[0.0_f64; 3]; n];
    let mut grad_v = vec![[0.0_f64; 3]; n];
    let mut grad_w = vec![[0.0_f64; 3]; n];
    let mut grad_t = vec![[0.0_f64; 3]; n];
    let mut grad_pp = vec![[0.0_f64; 3]; n];

    let mut bface_p_dir: Vec<Option<f64>> = vec![None; n_bf];
    let mut bface_ux_dir: Vec<Option<f64>> = vec![None; n_bf];
    let mut bface_uy_dir: Vec<Option<f64>> = vec![None; n_bf];
    let mut bface_uz_dir: Vec<Option<f64>> = vec![None; n_bf];
    let mut bface_th_dir: Vec<Option<f64>> = vec![None; n_bf];

    let mut p_force = vec![[0.0_f64; 3]; n];
    let mut u_old = vec![0.0_f64; n];
    let mut v_old = vec![0.0_f64; n];
    let mut w_old = vec![0.0_f64; n];
    let mut ap_diag = vec![[0.0_f64; 3]; n];
    let mut d_cell = vec![[0.0_f64; 3]; n];
    let mut mdot_star = vec![0.0_f64; n_faces];
    let mut mass_imb = vec![0.0_f64; n];
    let mut pp = vec![0.0_f64; n];
    let mut c_int = vec![0.0_f64; n_int];
    let mut c_bnd = vec![0.0_f64; n_bf];
    let mut q_no_int = vec![0.0_f64; n_int];
    let mut q_no_bnd = vec![0.0_f64; n_bf];
    let mut theta = vec![0.0_f64; n];
    let mut theta_old = vec![0.0_f64; n];
    for c in 0..n {
        theta[c] = temp[c] - t_ref_bulk;
    }

    let alpha_u = spec.solver.relaxation_u;
    let alpha_p = spec.solver.relaxation_p;
    let alpha_t = spec.solver.relaxation_t;
    let tol = spec.solver.residual_tolerance;
    let max_iters = spec.solver.max_iterations;
    let cp = spec.fluid.specific_heat;

    let mut residuals = ResidualHistory::new();
    let mut converged = false;

    for iter in 1..=max_iters {
        // 1. Refresh field-dependent material properties and boundary hooks if present.
        if iter > 1 && (phys_hooks.has_dynamic || bcs.has_dynamic_bcs) {
            let state = FieldState {
                u: &u,
                v: &v,
                w: &w,
                p: &p,
                temp: &temp,
            };
            if phys_hooks.has_dynamic {
                phys_hooks.evaluate(spec, mesh, variant, &state, &mut phys)?;
            }
            if bcs.has_dynamic_bcs {
                bcs = evaluate_boundary_state(spec, &geom, &patch_bindings, variant, &state)?;
            }
        }

        // Populate boundary Dirichlet value caches for WLS gradients.
        for bf in 0..n_bf {
            bface_p_dir[bf] = match bcs.pres[bf] {
                PresBc::Fixed(pb) => Some(pb),
                PresBc::ZeroGradient => None,
            };
            match bcs.vel[bf] {
                VelBc::Fixed(ub) => {
                    bface_ux_dir[bf] = Some(ub[0]);
                    bface_uy_dir[bf] = Some(ub[1]);
                    bface_uz_dir[bf] = Some(ub[2]);
                }
                VelBc::ZeroGradient | VelBc::Slip => {
                    bface_ux_dir[bf] = None;
                    bface_uy_dir[bf] = None;
                    bface_uz_dir[bf] = None;
                }
            }
        }

        // 2. Reconstruct cell gradients via Weighted Least Squares.
        wls_p.compute_scalar_grad(&geom, &p, &bface_p_dir, &mut grad_p);
        wls_u.compute_scalar_grad(&geom, &u, &bface_ux_dir, &mut grad_u);
        wls_u.compute_scalar_grad(&geom, &v, &bface_uy_dir, &mut grad_v);
        wls_u.compute_scalar_grad(&geom, &w, &bface_uz_dir, &mut grad_w);

        // 3. Conservative Green-Gauss cell pressure force: -sum_f p_f * Sf_out.
        p_force.fill([0.0; 3]);
        for ig in &geom.internal {
            let pf = ig.g_f * p[ig.owner] + (1.0 - ig.g_f) * p[ig.neighbour];
            let f_vec = scale3(ig.sf, pf);
            p_force[ig.owner] = sub3(p_force[ig.owner], f_vec);
            p_force[ig.neighbour] = add3(p_force[ig.neighbour], f_vec);
        }
        for (bf, bg) in geom.boundary.iter().enumerate() {
            let pf = match bcs.pres[bf] {
                PresBc::Fixed(pb) => pb,
                PresBc::ZeroGradient => p[bg.owner] + dot3(grad_p[bg.owner], bg.d_b),
            };
            p_force[bg.owner] = sub3(p_force[bg.owner], scale3(bg.sf, pf));
        }

        // Velocity scale for component-invariant momentum residual normalization.
        let mut u_max_cur = norm3(u_init);
        let mut a_moving_wall_iter = 0.0;
        for (bf, bg) in geom.boundary.iter().enumerate() {
            if let VelBc::Fixed(ub) = bcs.vel[bf] {
                let sp = norm3(ub);
                if sp > u_max_cur {
                    u_max_cur = sp;
                }
                if mesh.patches[bg.patch_idx].kind == PatchKind::Wall && sp > 1e-12 {
                    a_moving_wall_iter += bg.area;
                }
            }
        }
        for c in 0..n {
            let umag = (u[c] * u[c] + v[c] * v[c] + w[c] * w[c]).sqrt();
            if umag > u_max_cur {
                u_max_cur = umag;
            }
        }
        let u_scale = u_max_cur.max(1e-6);

        u_old.copy_from_slice(&u);
        v_old.copy_from_slice(&v);
        w_old.copy_from_slice(&w);
        ap_diag.fill([0.0; 3]);

        // 4. Assemble and solve U, V, W momentum equations.
        let mut mom_res = [0.0_f64; 3];
        for comp in 0..3 {
            vals.fill(0.0);
            rhs.fill(0.0);

            let (phi_old, grad_phi) = match comp {
                0 => (&u_old[..], &grad_u[..]),
                1 => (&v_old[..], &grad_v[..]),
                _ => (&w_old[..], &grad_w[..]),
            };

            // Internal faces: orthogonal diffusion + Patankar upwind + deferred non-orth & central.
            for (f, ig) in geom.internal.iter().enumerate() {
                let o = ig.owner;
                let nb = ig.neighbour;
                let mu_f = harmonic_mean(phys.mu[o], phys.mu[nb], ig.g_f);
                let diff_f = mu_f * ig.d_geom;

                let mf = face_mdot[f];
                let f_pos = mf.max(0.0);
                let f_neg = (-mf).max(0.0);

                // Bounded Patankar convection + orthogonal diffusion.
                let coeff_on = diff_f + f_neg;
                let coeff_no = diff_f + f_pos;
                vals[pat.diag_pos[o]] += coeff_on;
                vals[pat.face_on_pos[f]] -= coeff_on;
                vals[pat.diag_pos[nb]] += coeff_no;
                vals[pat.face_no_pos[f]] -= coeff_no;

                // Explicit non-orthogonal diffusive flux correction.
                if ig.non_ortho_weight > 0.0 && dot3(ig.t_vec, ig.t_vec) > 0.0 {
                    let gf = lerp3(grad_phi[o], grad_phi[nb], ig.g_f);
                    let s_no = ig.non_ortho_weight * mu_f * dot3(gf, ig.t_vec);
                    rhs[o] += s_no;
                    rhs[nb] -= s_no;
                }

                // Peclet-blended deferred convection correction (2nd-order linear when Pe <= 2).
                if mf.abs() > 0.0 {
                    let pe_f = mf.abs() / diff_f.max(1e-30);
                    let gamma = (2.0 / pe_f.max(1e-12)).min(1.0);
                    let phi_up = if mf >= 0.0 { phi_old[o] } else { phi_old[nb] };
                    let phi_lin = ig.g_f * phi_old[o] + (1.0 - ig.g_f) * phi_old[nb];
                    let s_conv = -mf * gamma * (phi_lin - phi_up);
                    rhs[o] += s_conv;
                    rhs[nb] -= s_conv;
                }
            }

            // Boundary faces.
            for (bf, bg) in geom.boundary.iter().enumerate() {
                let o = bg.owner;
                match bcs.vel[bf] {
                    VelBc::Fixed(ub) => {
                        let mf = face_mdot[bg.face_idx];
                        let f_neg = (-mf).max(0.0);
                        let diff_b = phys.mu[o] * bg.d_geom;
                        let coeff = diff_b + f_neg;
                        vals[pat.diag_pos[o]] += coeff;
                        rhs[o] += coeff * ub[comp];
                        if bg.non_ortho_weight > 0.0 && dot3(bg.t_vec, bg.t_vec) > 0.0 {
                            rhs[o] += bg.non_ortho_weight
                                * phys.mu[o]
                                * dot3(grad_phi[o], bg.t_vec);
                        }
                    }
                    VelBc::ZeroGradient => {
                        // Zero normal velocity gradient -> zero diffusive flux;
                        // outflow advection cancels under Patankar continuity subtraction.
                    }
                    VelBc::Slip => {
                        // Enforce zero normal velocity and zero tangential shear.
                        let diff_n = phys.mu[o] * bg.area / bg.d_perp;
                        let nk = bg.normal[comp];
                        vals[pat.diag_pos[o]] += diff_n * nk * nk;
                        let u_cell_old = [u_old[o], v_old[o], w_old[o]];
                        for (m, &um) in u_cell_old.iter().enumerate() {
                            if m != comp {
                                rhs[o] -= diff_n * nk * bg.normal[m] * um;
                            }
                        }
                    }
                }
            }

            // Cell pressure gradient and body-force sources.
            for c in 0..n {
                rhs[c] += p_force[c][comp] + phys.mom_src[c][comp] * mesh.cell_volumes[c];
            }

            // Compute scaled unrelaxed momentum residual before applying under-relaxation.
            pat.matvec(&vals, phi_old, &mut ws.v);
            let mut res_num = 0.0;
            let mut res_den_scale = 0.0;
            let mut res_den_val = 0.0;
            for c in 0..n {
                res_num += (rhs[c] - ws.v[c]).abs();
                let a_diag = vals[pat.diag_pos[c]].abs();
                res_den_scale += a_diag * u_scale;
                res_den_val += a_diag * phi_old[c].abs();
            }
            mom_res[comp] = res_num / res_den_scale.max(res_den_val).max(1e-30);

            // Patankar implicit under-relaxation.
            let inv_alpha = 1.0 / alpha_u;
            let one_minus_over_alpha = (1.0 - alpha_u) / alpha_u;
            for c in 0..n {
                let a_unrel = vals[pat.diag_pos[c]].max(1e-30);
                let a_rel = a_unrel * inv_alpha;
                vals[pat.diag_pos[c]] = a_rel;
                rhs[c] += one_minus_over_alpha * a_unrel * phi_old[c];
                ap_diag[c][comp] = a_rel;
            }

            // Solve momentum component with SGS-BiCGSTAB.
            let target_field = match comp {
                0 => &mut u[..],
                1 => &mut v[..],
                _ => &mut w[..],
            };
            solve_sgs_bicgstab(
                &pat,
                &vals,
                &rhs,
                target_field,
                &mut ws,
                LinearSolveConfig {
                    max_iters: 30,
                    rel_tol: 1e-3,
                    abs_tol: 1e-18,
                },
            );
        }

        // 5. Rhie-Chow face mass flux interpolation (Majumdar under-relaxation consistent).
        for c in 0..n {
            let vc = mesh.cell_volumes[c];
            d_cell[c] = [
                vc / ap_diag[c][0].max(1e-30),
                vc / ap_diag[c][1].max(1e-30),
                vc / ap_diag[c][2].max(1e-30),
            ];
        }

        for (f, ig) in geom.internal.iter().enumerate() {
            let o = ig.owner;
            let nb = ig.neighbour;
            let u_star_f = lerp3([u[o], v[o], w[o]], [u[nb], v[nb], w[nb]], ig.g_f);
            let u_old_f = lerp3(
                [u_old[o], v_old[o], w_old[o]],
                [u_old[nb], v_old[nb], w_old[nb]],
                ig.g_f,
            );
            let d_f = normal_d(lerp3(d_cell[o], d_cell[nb], ig.g_f), ig.normal);
            let rho_f = ig.g_f * phys.rho[o] + (1.0 - ig.g_f) * phys.rho[nb];
            let grad_p_f = lerp3(grad_p[o], grad_p[nb], ig.g_f);
            let dp_rc = (p[nb] - p[o]) - dot3(grad_p_f, ig.d_vec);

            c_int[f] = rho_f * d_f * ig.d_geom;
            mdot_star[f] = rho_f * dot3(u_star_f, ig.sf) - c_int[f] * dp_rc
                + (1.0 - alpha_u) * (face_mdot[f] - rho_f * dot3(u_old_f, ig.sf));
        }

        let mut iter_m_in = 0.0;
        for (bf, bg) in geom.boundary.iter().enumerate() {
            let o = bg.owner;
            let rho_o = phys.rho[o];
            if mesh.patches[bg.patch_idx].kind == PatchKind::Wall {
                c_bnd[bf] = 0.0;
                mdot_star[bg.face_idx] = 0.0;
                continue;
            }
            match (bcs.vel[bf], bcs.pres[bf]) {
                (VelBc::Fixed(ub), _) => {
                    c_bnd[bf] = 0.0;
                    let mf = rho_o * dot3(ub, bg.sf);
                    mdot_star[bg.face_idx] = mf;
                    if mf < 0.0 {
                        iter_m_in += -mf;
                    }
                }
                (VelBc::Slip, _) => {
                    c_bnd[bf] = 0.0;
                    mdot_star[bg.face_idx] = 0.0;
                }
                (VelBc::ZeroGradient, PresBc::Fixed(pb)) => {
                    let dp_rc = (pb - p[o]) - dot3(grad_p[o], bg.d_b);
                    let cb = rho_o * normal_d(d_cell[o], bg.normal) * bg.d_geom;
                    c_bnd[bf] = cb;
                    let mf = rho_o * dot3([u[o], v[o], w[o]], bg.sf) - cb * dp_rc
                        + (1.0 - alpha_u)
                            * (face_mdot[bg.face_idx]
                                - rho_o * dot3([u_old[o], v_old[o], w_old[o]], bg.sf));
                    mdot_star[bg.face_idx] = mf;
                    if mf < 0.0 {
                        iter_m_in += -mf;
                    }
                }
                (VelBc::ZeroGradient, PresBc::ZeroGradient) => {
                    c_bnd[bf] = 0.0;
                    mdot_star[bg.face_idx] = rho_o * dot3([u[o], v[o], w[o]], bg.sf);
                }
            }
        }

        // 6. Cell mass imbalance and scaled continuity residual.
        mass_imb.fill(0.0);
        for (f, ig) in geom.internal.iter().enumerate() {
            let mf = mdot_star[f];
            mass_imb[ig.owner] += mf;
            mass_imb[ig.neighbour] -= mf;
        }
        for bg in &geom.boundary {
            mass_imb[bg.owner] += mdot_star[bg.face_idx];
        }

        let m_scale = if a_in_sum > 1e-18 {
            iter_m_in
                .max(spec.fluid.density * u_scale * a_in_sum.max(1e-6))
                .max(1e-30)
        } else {
            let a_char = if a_moving_wall_iter > 1e-18 {
                a_moving_wall_iter
            } else {
                vol_total_geom / max_domain_extent
            };
            (spec.fluid.density * u_scale * a_char).max(1e-30)
        };
        let cont_res = mass_imb.iter().map(|v| v.abs()).sum::<f64>() / m_scale;

        // 7. Assemble and solve SPD Pressure-Correction equation A_p p' = -R_mass.
        vals.fill(0.0);
        for c in 0..n {
            rhs[c] = -mass_imb[c];
        }
        for (f, ig) in geom.internal.iter().enumerate() {
            let cf = c_int[f];
            vals[pat.diag_pos[ig.owner]] += cf;
            vals[pat.diag_pos[ig.neighbour]] += cf;
            vals[pat.face_on_pos[f]] -= cf;
            vals[pat.face_no_pos[f]] -= cf;
        }
        for (bf, bg) in geom.boundary.iter().enumerate() {
            let cb = c_bnd[bf];
            if cb > 0.0 {
                vals[pat.diag_pos[bg.owner]] += cb;
            }
        }
        if !bcs.has_fixed_pressure {
            // Symmetrically pin cell 0 (zero row 0 and column 0 off-diagonals) so A_p stays
            // strictly SPD for SGS-PCG when no fixed-pressure boundary patch exists.
            let start = pat.row_ptr[0];
            let end = pat.row_ptr[1];
            let d0 = vals[pat.diag_pos[0]].max(1e-30);
            for k in start..end {
                let col = pat.col_idx[k];
                if col != 0 {
                    let c_start = pat.row_ptr[col];
                    if pat.col_idx[c_start] == 0 {
                        vals[c_start] = 0.0;
                    }
                }
                vals[k] = 0.0;
            }
            vals[pat.diag_pos[0]] = d0;
            rhs[0] = 0.0;
        }

        pp.fill(0.0);
        solve_sgs_pcg(
            &pat,
            &vals,
            &rhs,
            &mut pp,
            &mut ws,
            LinearSolveConfig {
                max_iters: 300,
                rel_tol: 1e-7,
                abs_tol: 1e-22,
            },
        );

        // Explicit non-orthogonal pressure-correction pass on non-orthogonal meshes.
        q_no_int.fill(0.0);
        q_no_bnd.fill(0.0);
        if geom.has_non_ortho {
            for (slot, bc) in bface_p_dir.iter_mut().zip(&bcs.pres) {
                *slot = match bc {
                    PresBc::Fixed(_) => Some(0.0),
                    PresBc::ZeroGradient => None,
                };
            }
            wls_p.compute_scalar_grad(&geom, &pp, &bface_p_dir, &mut grad_pp);
            for c in 0..n {
                rhs[c] = -mass_imb[c];
            }
            for (f, ig) in geom.internal.iter().enumerate() {
                if ig.non_ortho_weight > 0.0 && dot3(ig.t_vec, ig.t_vec) > 0.0 {
                    let o = ig.owner;
                    let nb = ig.neighbour;
                    let d_f = normal_d(lerp3(d_cell[o], d_cell[nb], ig.g_f), ig.normal);
                    let rho_f = ig.g_f * phys.rho[o] + (1.0 - ig.g_f) * phys.rho[nb];
                    let gpp_f = lerp3(grad_pp[o], grad_pp[nb], ig.g_f);
                    let qno = ig.non_ortho_weight * rho_f * d_f * dot3(gpp_f, ig.t_vec);
                    q_no_int[f] = qno;
                    rhs[o] += qno;
                    rhs[nb] -= qno;
                }
            }
            for (bf, bg) in geom.boundary.iter().enumerate() {
                if c_bnd[bf] > 0.0
                    && bg.non_ortho_weight > 0.0
                    && dot3(bg.t_vec, bg.t_vec) > 0.0
                {
                    let o = bg.owner;
                    let qno = bg.non_ortho_weight
                        * phys.rho[o]
                        * normal_d(d_cell[o], bg.normal)
                        * dot3(grad_pp[o], bg.t_vec);
                    q_no_bnd[bf] = qno;
                    rhs[o] += qno;
                }
            }
            if !bcs.has_fixed_pressure {
                rhs[0] = 0.0;
            }
            solve_sgs_pcg(
                &pat,
                &vals,
                &rhs,
                &mut pp,
                &mut ws,
                LinearSolveConfig {
                    max_iters: 200,
                    rel_tol: 1e-7,
                    abs_tol: 1e-22,
                },
            );
        }

        // 8. Correct face mass fluxes, pressures, and cell velocities.
        for (f, ig) in geom.internal.iter().enumerate() {
            face_mdot[f] = mdot_star[f] + c_int[f] * (pp[ig.owner] - pp[ig.neighbour]) - q_no_int[f];
        }
        for (bf, bg) in geom.boundary.iter().enumerate() {
            if c_bnd[bf] > 0.0 {
                face_mdot[bg.face_idx] =
                    mdot_star[bg.face_idx] + c_bnd[bf] * pp[bg.owner] - q_no_bnd[bf];
            } else {
                face_mdot[bg.face_idx] = mdot_star[bg.face_idx];
            }
        }

        for c in 0..n {
            p[c] += alpha_p * pp[c];
        }

        // Green-Gauss gradient of p' for velocity correction: u = u* - d_c * grad(p').
        grad_pp.fill([0.0; 3]);
        for ig in &geom.internal {
            let ppf = ig.g_f * pp[ig.owner] + (1.0 - ig.g_f) * pp[ig.neighbour];
            let fvec = scale3(ig.sf, ppf);
            grad_pp[ig.owner] = add3(grad_pp[ig.owner], fvec);
            grad_pp[ig.neighbour] = sub3(grad_pp[ig.neighbour], fvec);
        }
        for (bf, bg) in geom.boundary.iter().enumerate() {
            let ppf = match bcs.pres[bf] {
                PresBc::Fixed(_) => 0.0,
                PresBc::ZeroGradient => pp[bg.owner],
            };
            grad_pp[bg.owner] = add3(grad_pp[bg.owner], scale3(bg.sf, ppf));
        }
        for c in 0..n {
            let inv_v = 1.0 / mesh.cell_volumes[c];
            let gpp = scale3(grad_pp[c], inv_v);
            u[c] -= d_cell[c][0] * gpp[0];
            v[c] -= d_cell[c][1] * gpp[1];
            w[c] -= d_cell[c][2] * gpp[2];
        }

        // 9. Solve coupled steady thermal energy equation (shifted theta = T - T_ref_bulk).
        let energy_res = if thermal_active {
            for (slot, bc) in bface_th_dir.iter_mut().zip(&bcs.temp) {
                *slot = match bc {
                    TempBc::Fixed(tb) => Some(tb - t_ref_bulk),
                    TempBc::HeatFlux(_) | TempBc::Adiabatic | TempBc::ZeroGradient { .. } => None,
                };
            }
            wls_t.compute_scalar_grad(&geom, &theta, &bface_th_dir, &mut grad_t);
            theta_old.copy_from_slice(&theta);

            vals.fill(0.0);
            rhs.fill(0.0);

            // Compute post-correction cell mass residual for M-matrix safety on early iters.
            mass_imb.fill(0.0);
            for (f, ig) in geom.internal.iter().enumerate() {
                let mf = face_mdot[f];
                mass_imb[ig.owner] += mf;
                mass_imb[ig.neighbour] -= mf;
            }
            for bg in &geom.boundary {
                mass_imb[bg.owner] += face_mdot[bg.face_idx];
            }

            // Internal faces: conservative advection + harmonic conduction + deferred corrections.
            for (f, ig) in geom.internal.iter().enumerate() {
                let o = ig.owner;
                let nb = ig.neighbour;
                let k_f = harmonic_mean(phys.k[o], phys.k[nb], ig.g_f);
                let diff_f = k_f * ig.d_geom;

                let mcp = face_mdot[f] * cp;
                let c_pos = mcp.max(0.0);
                let c_neg = (-mcp).max(0.0);

                vals[pat.diag_pos[o]] += diff_f + c_pos;
                vals[pat.face_on_pos[f]] -= diff_f + c_neg;
                vals[pat.diag_pos[nb]] += diff_f + c_neg;
                vals[pat.face_no_pos[f]] -= diff_f + c_pos;

                if ig.non_ortho_weight > 0.0 && dot3(ig.t_vec, ig.t_vec) > 0.0 {
                    let gtf = lerp3(grad_t[o], grad_t[nb], ig.g_f);
                    let s_no = ig.non_ortho_weight * k_f * dot3(gtf, ig.t_vec);
                    rhs[o] += s_no;
                    rhs[nb] -= s_no;
                }

                if mcp.abs() > 0.0 {
                    let pe_t = mcp.abs() / diff_f.max(1e-30);
                    let gamma_t = (2.0 / pe_t.max(1e-12)).min(1.0);
                    let th_up = if mcp >= 0.0 {
                        theta_old[o]
                    } else {
                        theta_old[nb]
                    };
                    let th_lin = ig.g_f * theta_old[o] + (1.0 - ig.g_f) * theta_old[nb];
                    let s_conv = -mcp * gamma_t * (th_lin - th_up);
                    rhs[o] += s_conv;
                    rhs[nb] -= s_conv;
                }
            }

            // Boundary faces.
            let mut q_source_mag = 0.0;
            for (bf, bg) in geom.boundary.iter().enumerate() {
                let o = bg.owner;
                let mcp = face_mdot[bg.face_idx] * cp;
                match bcs.temp[bf] {
                    TempBc::Fixed(tb) => {
                        let th_b = tb - t_ref_bulk;
                        let c_pos = mcp.max(0.0);
                        let c_neg = (-mcp).max(0.0);
                        let diff_b = phys.k[o] * bg.d_geom;
                        vals[pat.diag_pos[o]] += diff_b + c_pos;
                        rhs[o] += (diff_b + c_neg) * th_b;
                        if bg.non_ortho_weight > 0.0 && dot3(bg.t_vec, bg.t_vec) > 0.0 {
                            rhs[o] += bg.non_ortho_weight
                                * phys.k[o]
                                * dot3(grad_t[o], bg.t_vec);
                        }
                        q_source_mag += (diff_b * (th_b - theta_old[o])).abs();
                    }
                    TempBc::HeatFlux(qf) => {
                        let q_face = qf * bg.area;
                        rhs[o] += q_face;
                        q_source_mag += q_face.abs();
                    }
                    TempBc::Adiabatic => {}
                    TempBc::ZeroGradient { backflow_temp } => {
                        if mcp >= 0.0 {
                            vals[pat.diag_pos[o]] += mcp;
                        } else {
                            rhs[o] += (-mcp) * (backflow_temp - t_ref_bulk);
                        }
                    }
                }
            }

            for c in 0..n {
                let q_cell = phys.q_vol[c] * mesh.cell_volumes[c];
                rhs[c] += q_cell;
                q_source_mag += q_cell.abs();
                if mass_imb[c] < 0.0 {
                    let stab = (-mass_imb[c]) * cp;
                    vals[pat.diag_pos[c]] += stab;
                    rhs[c] += stab * theta_old[c];
                }
            }

            // Scaled unrelaxed energy residual.
            pat.matvec(&vals, &theta_old, &mut ws.v);
            let mut e_num = 0.0;
            let mut e_den_val = 0.0;
            for c in 0..n {
                e_num += (rhs[c] - ws.v[c]).abs();
                e_den_val += vals[pat.diag_pos[c]].abs() * theta_old[c].abs();
            }
            let e_den = e_den_val
                .max(q_source_mag)
                .max(m_scale * cp * 1.0)
                .max(1e-12);
            let r_e = e_num / e_den;

            // Implicit under-relaxation on energy.
            let inv_at = 1.0 / alpha_t;
            let om_at = (1.0 - alpha_t) / alpha_t;
            for c in 0..n {
                let a_unrel = vals[pat.diag_pos[c]].max(1e-30);
                vals[pat.diag_pos[c]] = a_unrel * inv_at;
                rhs[c] += om_at * a_unrel * theta_old[c];
            }

            solve_sgs_bicgstab(
                &pat,
                &vals,
                &rhs,
                &mut theta,
                &mut ws,
                LinearSolveConfig {
                    max_iters: 60,
                    rel_tol: 1e-6,
                    abs_tol: 1e-18,
                },
            );
            for c in 0..n {
                temp[c] = theta[c] + t_ref_bulk;
            }
            Some(r_e)
        } else {
            None
        };

        let mom_max = mom_res[0].max(mom_res[1]).max(mom_res[2]);
        if !cont_res.is_finite()
            || !mom_max.is_finite()
            || energy_res.is_some_and(|e| !e.is_finite())
            || cont_res > 1e12
            || mom_max > 1e12
        {
            return Err(CfdError::Solver(format!(
                "Screening Solver diverged at iteration {iter} (continuity={cont_res:.3e}, momentum={mom_max:.3e})"
            )));
        }

        residuals.push(iter, cont_res, mom_res[0], mom_res[1], mom_res[2], energy_res);

        // Compute current global mass imbalance for convergence gate.
        let mut g_in = 0.0;
        let mut g_out = 0.0;
        for bg in &geom.boundary {
            let mf = face_mdot[bg.face_idx];
            match mesh.patches[bg.patch_idx].kind {
                PatchKind::Inlet => {
                    if mf < 0.0 {
                        g_in += -mf;
                    } else {
                        g_out += mf;
                    }
                }
                PatchKind::Outlet => {
                    if mf > 0.0 {
                        g_out += mf;
                    } else {
                        g_in += -mf;
                    }
                }
                PatchKind::Wall | PatchKind::Symmetry => {}
            }
        }
        let global_m_err_pct = 100.0 * (g_in - g_out).abs() / g_in.max(g_out).max(1e-30);

        let energy_ok = energy_res.is_none_or(|e| e <= tol);
        if iter >= 5 && cont_res <= tol && mom_max <= tol && energy_ok && global_m_err_pct < 0.5 {
            converged = true;
            break;
        }
    }

    // Recompute final WLS pressure & temperature gradients for exact boundary post-processing.
    for bf in 0..n_bf {
        bface_p_dir[bf] = match bcs.pres[bf] {
            PresBc::Fixed(pb) => Some(pb),
            PresBc::ZeroGradient => None,
        };
        if thermal_active {
            bface_th_dir[bf] = match bcs.temp[bf] {
                TempBc::Fixed(tb) => Some(tb - t_ref_bulk),
                TempBc::HeatFlux(_) | TempBc::Adiabatic | TempBc::ZeroGradient { .. } => None,
            };
        }
    }
    wls_p.compute_scalar_grad(&geom, &p, &bface_p_dir, &mut grad_p);
    if thermal_active {
        wls_t.compute_scalar_grad(&geom, &theta, &bface_th_dir, &mut grad_t);
    }

    // Integrate patch-level flow & thermal statistics.
    let mut patch_stats = Vec::with_capacity(mesh.patches.len());
    let mut total_m_in_kg_s = 0.0;
    let mut total_m_out_kg_s = 0.0;
    let mut p_in_area_sum = 0.0;
    let mut a_in_total = 0.0;
    let mut p_out_area_sum = 0.0;
    let mut a_out_total = 0.0;
    let mut mt_in_sum = 0.0;
    let mut m_in_t_denom = 0.0;
    let mut mt_out_sum = 0.0;
    let mut m_out_t_denom = 0.0;
    let mut wall_heat_in_w = 0.0;
    let mut wall_heat_abs_w = 0.0;
    let mut inlet_diff_heat_w = 0.0;
    let mut moving_wall_area_m2 = 0.0;
    let mut moving_wall_speed_area = 0.0;
    let mut moving_wall_dir_area = [0.0_f64; 3];

    for (pi, patch) in mesh.patches.iter().enumerate() {
        let start_bf = patch.start_face - n_int;
        let end_bf = start_bf + patch.n_faces;

        let mut area_sum = 0.0;
        let mut m_net = 0.0;
        let mut p_area_sum = 0.0;
        let mut u_mag_weight_sum = 0.0;
        let mut u_weight_total = 0.0;
        let mut un_area_sum = 0.0;
        let mut t_weight_sum = 0.0;
        let mut t_weight_total = 0.0;
        let mut q_into_fluid_w = 0.0;

        for bf in start_bf..end_bf {
            let bg = &geom.boundary[bf];
            let o = bg.owner;
            let mf = face_mdot[bg.face_idx];
            area_sum += bg.area;
            m_net += mf;

            let pf = match bcs.pres[bf] {
                PresBc::Fixed(pb) => pb,
                PresBc::ZeroGradient => p[o] + dot3(grad_p[o], bg.d_b),
            };
            p_area_sum += pf * bg.area;

            let uf = match bcs.vel[bf] {
                VelBc::Fixed(ub) => ub,
                VelBc::ZeroGradient => [u[o], v[o], w[o]],
                VelBc::Slip => {
                    let uo = [u[o], v[o], w[o]];
                    sub3(uo, scale3(bg.normal, dot3(uo, bg.normal)))
                }
            };
            let un = mf / (phys.rho[o] * bg.area.max(1e-30));
            un_area_sum += un * bg.area;

            let flow_w = if matches!(patch.kind, PatchKind::Inlet | PatchKind::Outlet) {
                mf.abs()
            } else {
                bg.area
            };
            let u_mag_f = norm3(uf);
            u_mag_weight_sum += u_mag_f * flow_w;
            u_weight_total += flow_w;
            if patch.kind == PatchKind::Wall && u_mag_f > 1e-12 {
                moving_wall_area_m2 += bg.area;
                moving_wall_speed_area += u_mag_f * bg.area;
                for k in 0..3 {
                    moving_wall_dir_area[k] += uf[k].abs() * bg.area;
                }
            }

            if thermal_active {
                let (tf, q_face_in) = match bcs.temp[bf] {
                    TempBc::Fixed(tb) => {
                        let q_diff = phys.k[o] * bg.d_geom * (tb - temp[o])
                            + bg.non_ortho_weight * phys.k[o] * dot3(grad_t[o], bg.t_vec);
                        (tb, q_diff)
                    }
                    TempBc::HeatFlux(qf) => {
                        let tw = temp[o] + qf * bg.d_perp / phys.k[o].max(1e-30);
                        (tw, qf * bg.area)
                    }
                    TempBc::Adiabatic => (temp[o], 0.0),
                    TempBc::ZeroGradient { .. } => (temp[o], 0.0),
                };

                t_weight_sum += tf * flow_w;
                t_weight_total += flow_w;
                q_into_fluid_w += q_face_in;

                match patch.kind {
                    PatchKind::Inlet => {
                        if mf < 0.0 {
                            mt_in_sum += (-mf) * tf;
                            m_in_t_denom += -mf;
                        }
                        inlet_diff_heat_w += q_face_in;
                    }
                    PatchKind::Outlet => {
                        if mf > 0.0 {
                            mt_out_sum += mf * tf;
                            m_out_t_denom += mf;
                        }
                    }
                    PatchKind::Wall => {
                        wall_heat_in_w += q_face_in;
                        wall_heat_abs_w += q_face_in.abs();
                    }
                    PatchKind::Symmetry => {}
                }
            }
        }

        match patch.kind {
            PatchKind::Inlet => {
                total_m_in_kg_s += (-m_net).max(0.0);
                p_in_area_sum += p_area_sum;
                a_in_total += area_sum;
            }
            PatchKind::Outlet => {
                total_m_out_kg_s += m_net.max(0.0);
                p_out_area_sum += p_area_sum;
                a_out_total += area_sum;
            }
            PatchKind::Wall | PatchKind::Symmetry => {}
        }

        let inv_area = 1.0 / area_sum.max(1e-30);
        let avg_vel = if u_weight_total > 1e-30 {
            u_mag_weight_sum / u_weight_total
        } else {
            0.0
        };
        let avg_temp = if thermal_active {
            if t_weight_total > 1e-30 {
                Some(t_weight_sum / t_weight_total)
            } else {
                Some(t_ref_bulk)
            }
        } else {
            None
        };

        patch_stats.push(PatchFlowStats {
            name: mesh.patches[pi].name.clone(),
            kind: patch.kind,
            area_m2: area_sum,
            mass_flow_kg_s: m_net,
            avg_pressure_pa: p_area_sum * inv_area,
            avg_velocity_m_s: avg_vel,
            avg_normal_velocity_m_s: un_area_sum * inv_area,
            avg_temp_k: avg_temp,
            heat_transfer_w: if thermal_active {
                Some(q_into_fluid_w)
            } else {
                None
            },
        });
    }

    let p_in_avg = if a_in_total > 1e-30 {
        p_in_area_sum / a_in_total
    } else {
        0.0
    };
    let p_out_avg = if a_out_total > 1e-30 {
        p_out_area_sum / a_out_total
    } else {
        0.0
    };
    let pressure_drop_pa = p_in_avg - p_out_avg;

    let mut max_velocity_m_s = 0.0_f64;
    let mut vol_total = 0.0;
    let mut rho_vol_sum = 0.0;
    let mut mu_vol_sum = 0.0;
    let mut vol_heat_in_w = 0.0;
    for c in 0..n {
        let umag = (u[c] * u[c] + v[c] * v[c] + w[c] * w[c]).sqrt();
        if umag > max_velocity_m_s {
            max_velocity_m_s = umag;
        }
        let vc = mesh.cell_volumes[c];
        vol_total += vc;
        rho_vol_sum += phys.rho[c] * vc;
        mu_vol_sum += phys.mu[c] * vc;
        if thermal_active {
            vol_heat_in_w += phys.q_vol[c] * vc;
        }
    }

    // Hydraulic diameter (open duct/pipe) or characteristic cavity length & Reynolds number.
    let (inlet_area_m2, _inlet_perim_m, dh_m) = compute_inlet_hydraulic_diameter(mesh);
    let rho_eff = if vol_total > 1e-30 {
        rho_vol_sum / vol_total
    } else {
        spec.fluid.density
    };
    let mu_eff = if vol_total > 1e-30 {
        mu_vol_sum / vol_total
    } else {
        spec.fluid.viscosity
    };
    let (u_char_m_s, l_char_m) = if inlet_area_m2 > 1e-30 {
        (total_m_in_kg_s / (rho_eff * inlet_area_m2), dh_m)
    } else if moving_wall_area_m2 > 1e-18 {
        let u_wall = moving_wall_speed_area / moving_wall_area_m2;
        let dir_sum =
            moving_wall_dir_area[0] + moving_wall_dir_area[1] + moving_wall_dir_area[2];
        let l_cav = if dir_sum > 1e-18 {
            (moving_wall_dir_area[0] * domain_extents[0]
                + moving_wall_dir_area[1] * domain_extents[1]
                + moving_wall_dir_area[2] * domain_extents[2])
                / dir_sum
        } else {
            max_domain_extent
        };
        (u_wall, l_cav)
    } else {
        (max_velocity_m_s, max_domain_extent)
    };
    let u_mean_inlet = if inlet_area_m2 > 1e-30 {
        u_char_m_s
    } else {
        0.0
    };
    let reynolds_number = if l_char_m > 0.0 && mu_eff > 0.0 {
        Some(rho_eff * u_char_m_s * l_char_m / mu_eff)
    } else {
        None
    };

    let mass_imbalance_pct = if a_in_total > 1e-30 || a_out_total > 1e-30 {
        100.0 * (total_m_in_kg_s - total_m_out_kg_s).abs()
            / total_m_in_kg_s.max(total_m_out_kg_s).max(1e-30)
    } else {
        // Enclosed domain: evaluate post-correction cell-by-cell discrete continuity error.
        mass_imb.fill(0.0);
        for (f, ig) in geom.internal.iter().enumerate() {
            let mf = face_mdot[f];
            mass_imb[ig.owner] += mf;
            mass_imb[ig.neighbour] -= mf;
        }
        for bg in &geom.boundary {
            mass_imb[bg.owner] += face_mdot[bg.face_idx];
        }
        let a_char = if moving_wall_area_m2 > 1e-18 {
            moving_wall_area_m2
        } else {
            vol_total / max_domain_extent
        };
        let enc_scale = (rho_eff * u_char_m_s.max(max_velocity_m_s).max(1e-6) * a_char).max(1e-30);
        let imb_l1: f64 = mass_imb.iter().map(|v| v.abs()).sum();
        100.0 * imb_l1 / enc_scale
    };

    // Thermal diagnostics & energy balance error (%).
    let (
        bulk_inlet_temp_k,
        bulk_outlet_temp_k,
        max_temp_k,
        heat_input_w,
        heat_removed_w,
        energy_imbalance_pct,
    ) = if thermal_active {
        let t_in_bulk = if m_in_t_denom > 1e-30 {
            mt_in_sum / m_in_t_denom
        } else {
            t_ref_bulk
        };
        let t_out_bulk = if m_out_t_denom > 1e-30 {
            mt_out_sum / m_out_t_denom
        } else {
            t_in_bulk
        };
        let t_max = temp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let q_in_total = wall_heat_in_w + vol_heat_in_w;
        let q_adv_net = total_m_out_kg_s * cp * (t_out_bulk - t_in_bulk);
        let e_err_pct = if total_m_out_kg_s > 1e-18 {
            let q_balance_in = q_in_total + inlet_diff_heat_w;
            let q_scale = q_balance_in.abs().max(q_adv_net.abs());
            if q_scale > 1e-12 {
                100.0 * (q_balance_in - q_adv_net).abs() / q_scale
            } else {
                0.0
            }
        } else {
            let q_scale = vol_heat_in_w
                .abs()
                .max(wall_heat_in_w.abs())
                .max(0.5 * wall_heat_abs_w);
            if q_scale > 1e-12 {
                100.0 * q_in_total.abs() / q_scale
            } else {
                0.0
            }
        };
        (
            Some(t_in_bulk),
            Some(t_out_bulk),
            Some(t_max),
            Some(q_in_total),
            Some(q_adv_net),
            Some(e_err_pct),
        )
    } else {
        (None, None, None, None, None, None)
    };

    // Build mandatory diagnostic warnings (moving-wall projection, turbulent regime, non-convergence).
    let mut warnings = Vec::new();
    for &pidx in &bcs.zero_tangential_wall_patches {
        let pname = &mesh.patches[pidx].name;
        warnings.push(format!(
            "moving wall patch '{pname}' has non-zero configured velocity whose tangential projection onto the wall face is zero (normal component is projected out to enforce impermeability)"
        ));
    }
    if let Some(re) = reynolds_number {
        if re > spec.solver.laminar_re_limit {
            warnings.push(format!(
                "laminar regime exceeded: Re={re:.0} > {:.0} (Screening Solver is laminar-only in v1; verify with Reference Solver such as ANSYS Fluent or OpenFOAM using a turbulence model)",
                spec.solver.laminar_re_limit
            ));
        }
    }
    if !converged {
        warnings.push(format!(
            "Screening Solver reached max_iterations ({max_iters}) without meeting residual_tolerance ({tol:.1e})"
        ));
    }

    let mut extra_metrics = BTreeMap::new();
    extra_metrics.insert("hydraulic_diameter_m".into(), l_char_m);
    extra_metrics.insert("inlet_mean_velocity_m_s".into(), u_mean_inlet);
    if inlet_area_m2 <= 1e-30 {
        extra_metrics.insert("characteristic_velocity_m_s".into(), u_char_m_s);
    }
    if let Some(tin) = bulk_inlet_temp_k {
        extra_metrics.insert("bulk_inlet_temp_k".into(), tin);
        extra_metrics.insert("wall_heat_input_w".into(), wall_heat_in_w);
        extra_metrics.insert("volumetric_heat_input_w".into(), vol_heat_in_w);
        extra_metrics.insert("inlet_diffusive_heat_w".into(), inlet_diff_heat_w);
    }

    let fields = FieldData {
        u,
        v,
        w,
        p,
        temp: if thermal_active { Some(temp) } else { None },
    };

    let summary = RunSummary {
        case_name: spec.name.clone(),
        label: variant.as_str().to_string(),
        solver: "forma-screening-fvm".to_string(),
        converged,
        iterations: residuals.len(),
        n_cells: n,
        final_continuity_residual: residuals.final_continuity().unwrap_or(f64::NAN),
        final_momentum_residual: residuals.final_momentum().unwrap_or(f64::NAN),
        final_energy_residual: residuals.final_energy(),
        mass_flow_in_kg_s: total_m_in_kg_s,
        mass_flow_out_kg_s: total_m_out_kg_s,
        mass_imbalance_pct,
        pressure_drop_pa,
        max_velocity_m_s,
        bulk_outlet_temp_k,
        max_temp_k,
        heat_input_w,
        heat_removed_w,
        energy_imbalance_pct,
        reynolds_number,
        warnings: warnings.clone(),
        extra_metrics,
    };

    Ok(SolveOutput {
        variant,
        summary,
        residuals,
        fields,
        patch_stats,
        warnings,
    })
}

/// Solve `baseline` and, when a variant is configured, `variant` through [`solve_screening`].
pub fn solve_both_variants(
    spec: &CaseSpec,
    mesh: &VolumeMesh,
    hooks: &CompiledHookSet,
) -> Result<SolvePairOutput> {
    let baseline = solve_screening(spec, mesh, hooks, HookVariant::Baseline)?;
    let run_variant = match spec.solver.run_variant {
        Some(flag) => flag,
        None => spec.has_variant() || hooks.has_variant(),
    };
    let variant = if run_variant {
        Some(solve_screening(spec, mesh, hooks, HookVariant::Variant)?)
    } else {
        None
    };
    Ok(SolvePairOutput { baseline, variant })
}
