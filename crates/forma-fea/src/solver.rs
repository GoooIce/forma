//! Pure-Rust FEA `Screening Solver`:
//! - 3D isotropic linear-elastic statics (`C3D10`, `C3D8`, `C3D20`, diagnostic `C3D4`)
//! - 3D steady-state solid heat conduction (Dirichlet `Temperature`, `HeatFlux`, Robin `Convection`, volumetric `q_dot`)
//! - One-way thermo-elastic thermal stress coupling (solved temperature field or prescribed `delta_t` / `T`)
//! - Exact geometric 6-DOF rigid-body nullspace detection + factorization pivot guard (zero silent weak springs)
//! - Multi-`Load Case` single-factorization reuse and envelope aggregation
//! - Dual stress reporting (`max_vm`, `p99_vm`, sharp-corner `| bevel(...)` hint), FDM dual `SF_xy`/`SF_z`, and nonlinearity honesty warnings

use crate::case_spec::{
    kelvin_to_celsius, meters_to_mm, pa_to_mpa, AnalysisMode, CaseSpec, DisplayConventions,
    LinearSolverMode, LoadCaseSpec, MaterialSpec, MechanicalBc, ThermalBc,
    ENGINEERING_DISPLAY_UNITS,
};
use crate::element_mesh::{
    c3d10_shape_and_derivs, c3d20_shape_and_derivs, c3d4_shape_derivs, c3d8_shape_and_derivs,
    generate_element_mesh, quad4_shape_and_derivs, quad8_shape_and_derivs, tri6_shape_and_derivs,
    ElementKind, ElementMesh, ElementQualityReport, FacetKind, MeshOutcome, C3D10_NODE_NAT,
    C3D20_EDGE_CORNERS, GAUSS_1D_2, GAUSS_1D_3, HEX_CORNER_NAT, TET_GAUSS_4, TRI_GAUSS_3,
};
use crate::error::{FeaError, Result};
use crate::linear_solver::{
    preview_rcm_skyline, solve_block_ssor_pcg, solve_thermal_sgs_pcg, FactorizedSystem,
    LinearBackendUsed, LinearSolveReport, SparseSymMatrix, AUTO_MAX_SKYLINE_ENTRIES,
};
use crate::patches::bind_case_surface;
use forma_cae::sparse::CsrPattern;
use forma_cae::vec3::{add3, cross3, dot3, norm3, scale3, sub3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

fn default_display_units() -> DisplayConventions {
    ENGINEERING_DISPLAY_UNITS
}

/// Callback signature for custom per-patch Dirichlet displacement injection `(patch_name, pos) -> [Option<f64>; 3]`.
pub type PrescribedDispCallback<'a> = &'a dyn Fn(&str, [f64; 3]) -> [Option<f64>; 3];

/// Callback signature for custom per-patch Dirichlet temperature injection `(patch_name, pos) -> Option<f64>`.
pub type PrescribedTempCallback<'a> = &'a dyn Fn(&str, [f64; 3]) -> Option<f64>;

/// Optional runtime Rust closures for exact volumetric source / Dirichlet injection
/// (used by 3D elastic & thermal `Manufactured Solution (MMS)` V&V benchmarks).
#[derive(Default)]
pub struct SourceCallbacks<'a> {
    /// Additional volumetric mechanical body force density `[fx, fy, fz]` in N/m³ at `(x, y, z)`.
    pub body_force: Option<&'a dyn Fn([f64; 3]) -> [f64; 3]>,
    /// Additional volumetric internal heat generation `q_dot` in W/m³ at `(x, y, z)`.
    pub heat_source: Option<&'a dyn Fn([f64; 3]) -> f64>,
    /// Optional per-patch Dirichlet displacement override `(patch_name, pos) -> [Option<f64>; 3]`.
    pub prescribed_disp: Option<PrescribedDispCallback<'a>>,
    /// Optional per-patch Dirichlet temperature override `(patch_name, pos) -> Option<f64>`.
    pub prescribed_temp: Option<PrescribedTempCallback<'a>>,
}

/// Structured engineering honesty warning category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticKind {
    /// `max_von_mises / p99_von_mises > singularity_ratio_threshold` (suggests `| bevel(...)`).
    StressSingularity,
    /// Mandatory FDM interlayer anisotropy warning along `print_axis`.
    FdmAnisotropy,
    /// Peak stress exceeds material yield strength (plasticity / nonlinearity warning).
    YieldExceeded,
    /// Maximum principal strain exceeds 2% (large-strain geometric nonlinearity warning).
    LargeStrain,
    /// Mesh through-thickness resolution warning (`< 2` elements across wall).
    ThroughThickness,
    /// General mesh quality warning forwarded from `ElementQualityReport`.
    MeshQuality,
}

/// Actionable engineering diagnostic warning emitted by the `Screening Solver`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticWarning {
    pub kind: DiagnosticKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_case: Option<String>,
    pub message: String,
    pub recommendation: String,
}

/// Integrated support reaction force and moment on a constrained `Boundary Patch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchReaction {
    pub patch_name: String,
    /// Total reaction force `[Rx, Ry, Rz]` exerted BY the support ON the solid (SI Newtons).
    pub force_n: [f64; 3],
    /// Total reaction moment about the global origin `[Mx, My, Mz]` (SI N·m).
    pub moment_nm: [f64; 3],
}

/// Integrated heat inflow and temperature statistics on a thermal `Boundary Patch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchHeatFlow {
    pub patch_name: String,
    /// Net heat rate entering the solid through this patch in Watts (`> 0` heats solid).
    pub heat_in_w: f64,
    pub avg_temp_k: f64,
    pub min_temp_k: f64,
    pub max_temp_k: f64,
}

/// Steady-state 3D solid heat conduction field and conservation balance result (SI units).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalFieldResult {
    pub node_temp_k: Vec<f64>,
    pub node_heat_flux_w_m2: Vec<[f64; 3]>,
    pub element_temp_k: Vec<f64>,
    pub element_heat_flux_w_m2: Vec<[f64; 3]>,
    pub min_temp_k: f64,
    pub max_temp_k: f64,
    pub total_heat_gen_w: f64,
    pub total_heat_in_w: f64,
    pub total_heat_out_w: f64,
    pub heat_balance_error_w: f64,
    pub heat_balance_rel_err: f64,
    pub patch_heat_flows: Vec<PatchHeatFlow>,
    pub linear_solve: LinearSolveReport,
}

/// Static 3D linear-elastic field, stress invariants, safety factors, and equilibrium result (SI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuralFieldResult {
    pub node_disp_m: Vec<[f64; 3]>,
    pub node_disp_mag_m: Vec<f64>,
    /// Nodal Cauchy stress tensor in Voigt order `[sxx, syy, szz, txy, tyz, tzx]` (Pa).
    pub node_stress_pa: Vec<[f64; 6]>,
    /// Nodal total engineering strain in Voigt order `[exx, eyy, ezz, gxy, gyz, gzx]`.
    pub node_strain: Vec<[f64; 6]>,
    pub node_von_mises_pa: Vec<f64>,
    /// Nodal principal stresses sorted `[sigma_1 >= sigma_2 >= sigma_3]` (Pa).
    pub node_principal_stress_pa: Vec<[f64; 3]>,
    /// Nodal principal strains sorted `[eps_1 >= eps_2 >= eps_3]`.
    pub node_principal_strain: Vec<[f64; 3]>,
    /// Element volume-averaged Cauchy stress in Voigt order `[sxx, syy, szz, txy, tyz, tzx]` (Pa).
    pub element_stress_pa: Vec<[f64; 6]>,
    pub element_von_mises_pa: Vec<f64>,
    pub max_disp_m: f64,
    pub max_disp_node: usize,
    pub max_von_mises_pa: f64,
    pub max_von_mises_node: usize,
    /// Volume-weighted 99th-percentile von Mises stress (singularity-resilient screening metric, Pa).
    pub p99_von_mises_pa: f64,
    /// Ratio `max_von_mises_pa / p99_von_mises_pa` (`1.0` when stress is zero).
    pub singularity_ratio: f64,
    pub max_principal_stress_pa: f64,
    pub min_principal_stress_pa: f64,
    /// Maximum absolute principal strain magnitude across the solid (triggers > 2% warning).
    pub max_principal_strain: f64,
    /// Peak conservative interlayer stress along `material.print_axis` (Pa, FDM materials only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_interlayer_stress_pa: Option<f64>,
    /// In-plane / isotropic yield safety factor `yield_xy / max_von_mises_pa`.
    pub safety_factor_xy: f64,
    /// Conservative interlayer yield safety factor `yield_z / max_interlayer_stress_pa` (FDM only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_factor_z: Option<f64>,
    /// Governing minimum safety factor (`sf_xy.min(sf_z)` for FDM, `sf_xy` for isotropic metals).
    pub min_safety_factor: f64,
    /// Total elastic strain energy (Joules).
    pub strain_energy_j: f64,
    /// Total integrated mechanical external force `[Fx, Fy, Fz]` (N).
    pub total_external_force_n: [f64; 3],
    /// Total integrated support reaction force `[Rx, Ry, Rz]` (N).
    pub total_reaction_force_n: [f64; 3],
    /// Euclidean norm `||total_external_force_n + total_reaction_force_n||_2` (N).
    pub force_balance_residual_n: f64,
    pub patch_reactions: Vec<PatchReaction>,
    pub linear_solve: LinearSolveReport,
}

/// Results for a single named `Load Case`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadCaseResult {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural: Option<StructuralFieldResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<ThermalFieldResult>,
    pub warnings: Vec<DiagnosticWarning>,
}

/// Worst-case summary envelope across all solved `Load Cases`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveEnvelope {
    pub governing_load_case: String,
    pub max_disp_m: f64,
    pub max_von_mises_pa: f64,
    pub p99_von_mises_pa: f64,
    pub min_safety_factor: f64,
    pub min_safety_factor_xy: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_safety_factor_z: Option<f64>,
    pub max_principal_strain: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_temp_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temp_k: Option<f64>,
}

/// Complete FEA `Screening Solver` result (exact SI fields + engineering-unit summary formatter).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaSolveResult {
    pub case_name: String,
    pub mode: AnalysisMode,
    pub element_kind: ElementKind,
    pub n_nodes: usize,
    pub n_elements: usize,
    pub n_dofs_structural: usize,
    pub n_dofs_thermal: usize,
    pub total_volume_m3: f64,
    pub mass_kg: f64,
    #[serde(default = "default_display_units")]
    pub display_units: DisplayConventions,
    pub structural_factorization_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_backend: Option<LinearBackendUsed>,
    pub load_cases: Vec<LoadCaseResult>,
    pub envelope: SolveEnvelope,
    pub warnings: Vec<DiagnosticWarning>,
    pub total_solve_time_ms: f64,
}

impl FeaSolveResult {
    /// Format a compact engineering-unit summary (`mm`, `MPa`, `SF`, `°C`/`K`) alongside diagnostics.
    pub fn engineering_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            &mut out,
            "FEA Case '{}' ({:?}, {}): {} nodes, {} elements, mass={:.4} kg, elapsed={:.1} ms",
            self.case_name,
            self.mode,
            self.element_kind.calculix_type(),
            self.n_nodes,
            self.n_elements,
            self.mass_kg,
            self.total_solve_time_ms
        );
        if let Some(backend) = self.structural_backend {
            let _ = writeln!(
                &mut out,
                "Linear solver: {:?} (structural_dofs={}, factorizations={})",
                backend, self.n_dofs_structural, self.structural_factorization_count
            );
        }
        if matches!(self.mode, AnalysisMode::Structural | AnalysisMode::ThermoElastic) {
            if self.display_units.is_si() {
                let _ = writeln!(
                    &mut out,
                    "Envelope (governing='{}'): max_disp={:.6e} m, max_vm={:.4e} Pa, p99_vm={:.4e} Pa, max_strain={:.3}%",
                    self.envelope.governing_load_case,
                    self.envelope.max_disp_m,
                    self.envelope.max_von_mises_pa,
                    self.envelope.p99_von_mises_pa,
                    self.envelope.max_principal_strain * 100.0
                );
            } else {
                let _ = writeln!(
                    &mut out,
                    "Envelope (governing='{}'): max_disp={:.4} mm, max_vm={:.2} MPa, p99_vm={:.2} MPa, max_strain={:.3}%",
                    self.envelope.governing_load_case,
                    meters_to_mm(self.envelope.max_disp_m),
                    pa_to_mpa(self.envelope.max_von_mises_pa),
                    pa_to_mpa(self.envelope.p99_von_mises_pa),
                    self.envelope.max_principal_strain * 100.0
                );
            }
            if let Some(sf_z) = self.envelope.min_safety_factor_z {
                let _ = writeln!(
                    &mut out,
                    "Safety Factor: min_SF={:.2} SF (SF_xy={:.2} SF, SF_z={:.2} SF)",
                    self.envelope.min_safety_factor, self.envelope.min_safety_factor_xy, sf_z
                );
            } else {
                let _ = writeln!(
                    &mut out,
                    "Safety Factor: min_SF={:.2} SF (SF_xy={:.2} SF)",
                    self.envelope.min_safety_factor, self.envelope.min_safety_factor_xy
                );
            }
        }
        if let (Some(tmin), Some(tmax)) = (self.envelope.min_temp_k, self.envelope.max_temp_k) {
            let _ = writeln!(
                &mut out,
                "Temperature: min={:.2} °C ({:.2} K), max={:.2} °C ({:.2} K)",
                kelvin_to_celsius(tmin),
                tmin,
                kelvin_to_celsius(tmax),
                tmax
            );
        }
        if self.load_cases.len() > 1 {
            for lc in &self.load_cases {
                if let Some(ref st) = lc.structural {
                    let _ = writeln!(
                        &mut out,
                        "  Load Case '{}': max_disp={:.4} mm, max_vm={:.2} MPa, p99_vm={:.2} MPa, min_SF={:.2} SF",
                        lc.name,
                        meters_to_mm(st.max_disp_m),
                        pa_to_mpa(st.max_von_mises_pa),
                        pa_to_mpa(st.p99_von_mises_pa),
                        st.min_safety_factor
                    );
                }
            }
        }
        for w in &self.warnings {
            let lc_tag = w
                .load_case
                .as_deref()
                .map(|n| format!("[{n}] "))
                .unwrap_or_default();
            let _ = writeln!(
                &mut out,
                "WARNING ({:?}) {lc_tag}{} | Recommendation: {}",
                w.kind, w.message, w.recommendation
            );
        }
        out
    }
}

/// Exact Gauss-point evaluation sample for MMS `L2` error integration and stress/flux verification.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussPointSample {
    pub element: usize,
    pub pos: [f64; 3],
    /// Integration volume weight `w_gp * det(J)` in m³.
    pub weight_vol: f64,
    pub disp: [f64; 3],
    pub stress: [f64; 6],
    pub strain: [f64; 6],
    pub temp_k: Option<f64>,
    pub heat_flux: Option<[f64; 3]>,
}

/// Compute von Mises equivalent stress from Cauchy Voigt stress `[sxx, syy, szz, txy, tyz, tzx]`.
#[inline]
pub fn von_mises_stress(s: [f64; 6]) -> f64 {
    let dxy = s[0] - s[1];
    let dyz = s[1] - s[2];
    let dzx = s[2] - s[0];
    let shear = s[3] * s[3] + s[4] * s[4] + s[5] * s[5];
    (0.5 * (dxy * dxy + dyz * dyz + dzx * dzx) + 3.0 * shear)
        .max(0.0)
        .sqrt()
}

// ============================================================================
// Small Symmetric Matrix Eigensolver (Exact 3x3 Principals & 6x6 Rigid-Body Check)
// ============================================================================

/// Compute eigenvalues (sorted descending) and corresponding unit eigenvectors (columns of `v`)
/// of an `N x N` symmetric matrix via cyclic Jacobi rotations.
fn sym_jacobi_eigen<const N: usize>(mut a: [[f64; N]; N]) -> ([f64; N], [[f64; N]; N]) {
    let mut v = [[0.0_f64; N]; N];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _sweep in 0..50 {
        let mut max_off = 0.0_f64;
        for (p, row_p) in a.iter().enumerate() {
            for &val in row_p.iter().skip(p + 1) {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        for p in 0..N {
            for q in (p + 1)..N {
                let apq = a[p][q];
                if apq.abs() <= 1e-18 {
                    continue;
                }
                let diff = a[q][q] - a[p][p];
                let t = if diff.abs() < 1e-30 {
                    1.0
                } else {
                    let tau = diff / (2.0 * apq);
                    if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    }
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                let app = a[p][p] - t * apq;
                let aqq = a[q][q] + t * apq;
                a[p][p] = app;
                a[q][q] = aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                let mut new_p = [0.0_f64; N];
                let mut new_q = [0.0_f64; N];
                for (r, row_r) in a.iter_mut().enumerate() {
                    if r != p && r != q {
                        let arp = row_r[p];
                        let arq = row_r[q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        row_r[p] = nrp;
                        row_r[q] = nrq;
                        new_p[r] = nrp;
                        new_q[r] = nrq;
                    }
                }
                for (r, (&np, &nq)) in new_p.iter().zip(&new_q).enumerate() {
                    if r != p && r != q {
                        a[p][r] = np;
                        a[q][r] = nq;
                    }
                }
                for row in &mut v {
                    let vp = row[p];
                    let vq = row[q];
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }

    let mut evals = [0.0_f64; N];
    let mut order: [usize; N] = [0; N];
    for i in 0..N {
        evals[i] = a[i][i];
        order[i] = i;
    }
    order.sort_by(|&i, &j| evals[j].total_cmp(&evals[i]));

    let mut sorted_evals = [0.0_f64; N];
    let mut sorted_vecs = [[0.0_f64; N]; N];
    for (new_c, &old_c) in order.iter().enumerate() {
        sorted_evals[new_c] = evals[old_c];
        for r in 0..N {
            sorted_vecs[r][new_c] = v[r][old_c];
        }
    }
    (sorted_evals, sorted_vecs)
}

/// Compute sorted principal stresses `[s1 >= s2 >= s3]` from Voigt Cauchy stress.
#[inline]
pub fn principal_stresses(s: [f64; 6]) -> [f64; 3] {
    let mat = [
        [s[0], s[3], s[5]],
        [s[3], s[1], s[4]],
        [s[5], s[4], s[2]],
    ];
    sym_jacobi_eigen(mat).0
}

/// Compute sorted principal strains `[e1 >= e2 >= e3]` from Voigt engineering strain.
#[inline]
pub fn principal_strains(e: [f64; 6]) -> [f64; 3] {
    let mat = [
        [e[0], 0.5 * e[3], 0.5 * e[5]],
        [0.5 * e[3], e[1], 0.5 * e[4]],
        [0.5 * e[5], 0.5 * e[4], e[2]],
    ];
    sym_jacobi_eigen(mat).0
}

// ============================================================================
// High-Order Volume & Surface Quadrature Helpers
// ============================================================================

/// 5-point degree-3 symmetric Gauss rule on the reference tetrahedron (exact for cubic integrands,
/// sum of weights = 1/6). Used for spatially varying body-force / heat-source RHS integration.
const TET_GAUSS_5_RHS: [([f64; 3], f64); 5] = [
    ([0.25, 0.25, 0.25], -2.0 / 15.0),
    ([0.5, 1.0 / 6.0, 1.0 / 6.0], 3.0 / 40.0),
    ([1.0 / 6.0, 0.5, 1.0 / 6.0], 3.0 / 40.0),
    ([1.0 / 6.0, 1.0 / 6.0, 0.5], 3.0 / 40.0),
    ([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0], 3.0 / 40.0),
];

/// Exact 7-point degree-5 Radon/Cowper Gauss rule on the reference triangle (all strictly positive
/// weights, sum = 1/2). Integrates `Tri6` quadratic shape-function products `N_i * N_j` exactly.
fn tri_gauss_7() -> [([f64; 2], f64); 7] {
    let s15 = 15.0_f64.sqrt();
    let a1 = (9.0 + 2.0 * s15) / 21.0;
    let b1 = (6.0 - s15) / 21.0;
    let w1 = (155.0 - s15) / 2400.0;
    let a2 = (9.0 - 2.0 * s15) / 21.0;
    let b2 = (6.0 + s15) / 21.0;
    let w2 = (155.0 + s15) / 2400.0;
    [
        ([1.0 / 3.0, 1.0 / 3.0], 9.0 / 80.0),
        ([a1, b1], w1),
        ([b1, a1], w1),
        ([b1, b1], w1),
        ([a2, b2], w2),
        ([b2, a2], w2),
        ([b2, b2], w2),
    ]
}

fn volume_gauss_points(kind: ElementKind, high_order_rhs: bool) -> Vec<([f64; 3], f64)> {
    match kind {
        ElementKind::C3D4 => {
            if high_order_rhs {
                TET_GAUSS_4.to_vec()
            } else {
                vec![([0.25, 0.25, 0.25], 1.0 / 6.0)]
            }
        }
        ElementKind::C3D10 => {
            if high_order_rhs {
                TET_GAUSS_5_RHS.to_vec()
            } else {
                TET_GAUSS_4.to_vec()
            }
        }
        ElementKind::C3D8 => {
            let mut pts = Vec::with_capacity(8);
            for &(xi, wx) in &GAUSS_1D_2 {
                for &(eta, wy) in &GAUSS_1D_2 {
                    for &(zeta, wz) in &GAUSS_1D_2 {
                        pts.push(([xi, eta, zeta], wx * wy * wz));
                    }
                }
            }
            pts
        }
        ElementKind::C3D20 => {
            let mut pts = Vec::with_capacity(27);
            for &(xi, wx) in &GAUSS_1D_3 {
                for &(eta, wy) in &GAUSS_1D_3 {
                    for &(zeta, wz) in &GAUSS_1D_3 {
                        pts.push(([xi, eta, zeta], wx * wy * wz));
                    }
                }
            }
            pts
        }
    }
}

fn element_node_nat_coords(kind: ElementKind) -> Vec<[f64; 3]> {
    match kind {
        ElementKind::C3D4 => C3D10_NODE_NAT[..4].to_vec(),
        ElementKind::C3D10 => C3D10_NODE_NAT.to_vec(),
        ElementKind::C3D8 => HEX_CORNER_NAT.to_vec(),
        ElementKind::C3D20 => {
            let mut out = Vec::with_capacity(20);
            out.extend_from_slice(&HEX_CORNER_NAT);
            for &(a, b) in &C3D20_EDGE_CORNERS {
                out.push(scale3(add3(HEX_CORNER_NAT[a], HEX_CORNER_NAT[b]), 0.5));
            }
            out
        }
    }
}

/// Evaluate shape functions `N` and natural derivatives `[dN/dxi0, dN/dxi1, dN/dxi2]` for `kind`.
fn eval_element_basis(
    kind: ElementKind,
    nat: [f64; 3],
    n_out: &mut [f64; 20],
    dn_out: &mut [[f64; 3]; 20],
) -> usize {
    match kind {
        ElementKind::C3D4 => {
            let [r, s, t] = nat;
            n_out[0] = 1.0 - r - s - t;
            n_out[1] = r;
            n_out[2] = s;
            n_out[3] = t;
            let dn = c3d4_shape_derivs();
            dn_out[..4].copy_from_slice(&dn);
            4
        }
        ElementKind::C3D10 => {
            let (n, dn) = c3d10_shape_and_derivs(nat[0], nat[1], nat[2]);
            n_out[..10].copy_from_slice(&n);
            dn_out[..10].copy_from_slice(&dn);
            10
        }
        ElementKind::C3D8 => {
            let (n, dn) = c3d8_shape_and_derivs(nat[0], nat[1], nat[2]);
            n_out[..8].copy_from_slice(&n);
            dn_out[..8].copy_from_slice(&dn);
            8
        }
        ElementKind::C3D20 => {
            let (n, dn) = c3d20_shape_and_derivs(nat[0], nat[1], nat[2]);
            n_out[..20].copy_from_slice(&n);
            dn_out[..20].copy_from_slice(&dn);
            20
        }
    }
}

/// Compute `det(J)` and physical shape function gradients `dN/dx` from nodal coordinates and natural derivatives.
fn compute_physical_grads(
    coords: &[[f64; 3]],
    dn_nat: &[[f64; 3]],
    dn_phys: &mut [[f64; 3]; 20],
) -> Result<f64> {
    let mut r0 = [0.0; 3];
    let mut r1 = [0.0; 3];
    let mut r2 = [0.0; 3];
    for (p, g) in coords.iter().zip(dn_nat.iter()) {
        r0[0] += g[0] * p[0];
        r0[1] += g[0] * p[1];
        r0[2] += g[0] * p[2];
        r1[0] += g[1] * p[0];
        r1[1] += g[1] * p[1];
        r1[2] += g[1] * p[2];
        r2[0] += g[2] * p[0];
        r2[1] += g[2] * p[1];
        r2[2] += g[2] * p[2];
    }
    let c0 = cross3(r1, r2);
    let c1 = cross3(r2, r0);
    let c2 = cross3(r0, r1);
    let det_j = dot3(c2, r2);
    if !det_j.is_finite() || det_j <= 1e-30 {
        return Err(FeaError::MeshQuality(format!(
            "non-positive element Jacobian determinant {det_j:.3e} encountered during FE assembly"
        )));
    }
    let inv_det = 1.0 / det_j;
    let c0 = scale3(c0, inv_det);
    let c1 = scale3(c1, inv_det);
    let c2 = scale3(c2, inv_det);
    for (i, g) in dn_nat.iter().enumerate() {
        dn_phys[i] = [
            g[0] * c0[0] + g[1] * c1[0] + g[2] * c2[0],
            g[0] * c0[1] + g[1] * c1[1] + g[2] * c2[1],
            g[0] * c0[2] + g[1] * c1[2] + g[2] * c2[2],
        ];
    }
    Ok(det_j)
}

/// Evaluate surface facet quadrature points yielding `(pos, n_values, outward_area_vec, dA)`.
struct FacetGp {
    pos: [f64; 3],
    n: [f64; 8],
    n_count: usize,
    /// Oriented outward differential area vector `(t_u x t_v) * w` (points outward, norm = `da`).
    outward_da_vec: [f64; 3],
    /// Scalar differential area `||t_u x t_v|| * w`.
    da: f64,
}

fn eval_facet_gauss_points(
    kind: FacetKind,
    nodes: &[[f64; 3]],
    f_nodes: &[usize],
    expected_normal: [f64; 3],
) -> Vec<FacetGp> {
    let mut out = Vec::new();
    match kind {
        FacetKind::Tri3 => {
            let p0 = nodes[f_nodes[0]];
            let p1 = nodes[f_nodes[1]];
            let p2 = nodes[f_nodes[2]];
            let mut cr = cross3(sub3(p1, p0), sub3(p2, p0));
            if dot3(cr, expected_normal) < 0.0 {
                cr = scale3(cr, -1.0);
            }
            let j = norm3(cr);
            for &([u, v], w) in &TRI_GAUSS_3 {
                let mut n = [0.0; 8];
                n[0] = 1.0 - u - v;
                n[1] = u;
                n[2] = v;
                let pos = add3(add3(scale3(p0, n[0]), scale3(p1, n[1])), scale3(p2, n[2]));
                out.push(FacetGp {
                    pos,
                    n,
                    n_count: 3,
                    outward_da_vec: scale3(cr, w),
                    da: j * w,
                });
            }
        }
        FacetKind::Tri6 => {
            let tri7 = tri_gauss_7();
            for &([u, v], w) in &tri7 {
                let (n6, dn6) = tri6_shape_and_derivs(u, v);
                let mut pos = [0.0; 3];
                let mut tu = [0.0; 3];
                let mut tv = [0.0; 3];
                let mut n = [0.0; 8];
                for k in 0..6 {
                    let p = nodes[f_nodes[k]];
                    n[k] = n6[k];
                    pos = add3(pos, scale3(p, n6[k]));
                    tu = add3(tu, scale3(p, dn6[k][0]));
                    tv = add3(tv, scale3(p, dn6[k][1]));
                }
                let mut cr = cross3(tu, tv);
                if dot3(cr, expected_normal) < 0.0 {
                    cr = scale3(cr, -1.0);
                }
                let j = norm3(cr);
                out.push(FacetGp {
                    pos,
                    n,
                    n_count: 6,
                    outward_da_vec: scale3(cr, w),
                    da: j * w,
                });
            }
        }
        FacetKind::Quad4 => {
            for &(xi, wx) in &GAUSS_1D_2 {
                for &(eta, wy) in &GAUSS_1D_2 {
                    let w = wx * wy;
                    let (n4, dn4) = quad4_shape_and_derivs(xi, eta);
                    let mut pos = [0.0; 3];
                    let mut t1 = [0.0; 3];
                    let mut t2 = [0.0; 3];
                    let mut n = [0.0; 8];
                    for k in 0..4 {
                        let p = nodes[f_nodes[k]];
                        n[k] = n4[k];
                        pos = add3(pos, scale3(p, n4[k]));
                        t1 = add3(t1, scale3(p, dn4[k][0]));
                        t2 = add3(t2, scale3(p, dn4[k][1]));
                    }
                    let mut cr = cross3(t1, t2);
                    if dot3(cr, expected_normal) < 0.0 {
                        cr = scale3(cr, -1.0);
                    }
                    let j = norm3(cr);
                    out.push(FacetGp {
                        pos,
                        n,
                        n_count: 4,
                        outward_da_vec: scale3(cr, w),
                        da: j * w,
                    });
                }
            }
        }
        FacetKind::Quad8 => {
            for &(xi, wx) in &GAUSS_1D_3 {
                for &(eta, wy) in &GAUSS_1D_3 {
                    let w = wx * wy;
                    let (n8, dn8) = quad8_shape_and_derivs(xi, eta);
                    let mut pos = [0.0; 3];
                    let mut t1 = [0.0; 3];
                    let mut t2 = [0.0; 3];
                    for k in 0..8 {
                        let p = nodes[f_nodes[k]];
                        pos = add3(pos, scale3(p, n8[k]));
                        t1 = add3(t1, scale3(p, dn8[k][0]));
                        t2 = add3(t2, scale3(p, dn8[k][1]));
                    }
                    let mut cr = cross3(t1, t2);
                    if dot3(cr, expected_normal) < 0.0 {
                        cr = scale3(cr, -1.0);
                    }
                    let j = norm3(cr);
                    out.push(FacetGp {
                        pos,
                        n: n8,
                        n_count: 8,
                        outward_da_vec: scale3(cr, w),
                        da: j * w,
                    });
                }
            }
        }
    }
    out
}

// ============================================================================
// Kinematic Constraints, Oblique Nodal Rotations & Rigid-Body Nullspace Check
// ============================================================================

#[derive(Debug, Clone)]
struct ScalarNodeConstraint {
    dir: [f64; 3],
    val: f64,
    patch_name: String,
}

#[derive(Debug, Clone)]
struct NodeLocalFrame {
    /// Columns of `q` are the local basis `[q0, q1, q2]` such that `u_global = Q * u_local`.
    /// When `is_rotated == false`, `q` is the 3x3 identity matrix.
    q: [[f64; 3]; 3],
    is_rotated: bool,
    /// `fixed[d]` is true if local component `d` is constrained to `val[d]`.
    fixed: [bool; 3],
    val: [f64; 3],
    /// Contributing constraint patch names & directions for exact reaction attribution.
    raw_constraints: Vec<ScalarNodeConstraint>,
}

impl Default for NodeLocalFrame {
    fn default() -> Self {
        Self {
            q: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            is_rotated: false,
            fixed: [false; 3],
            val: [0.0; 3],
            raw_constraints: Vec::new(),
        }
    }
}

struct CompiledConstraints {
    frames: Vec<NodeLocalFrame>,
    /// Maps local DOF `3*node + d` to reduced free DOF index (or `None` if constrained).
    free_map: Vec<Option<usize>>,
    n_free: usize,
    /// Contiguous `(start, end)` ranges of free DOFs grouped by node (width 1..=3) for Block-SSOR PCG.
    block_ranges: Vec<(usize, usize)>,
    /// Local prescribed values for all `3*n_nodes` DOFs (`0.0` on free DOFs).
    u_prescribed_local: Vec<f64>,
    has_nonzero_prescribed: bool,
    constrained_patch_names: Vec<String>,
}

fn mat3_mul_vec(q: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        q[0][0] * v[0] + q[0][1] * v[1] + q[0][2] * v[2],
        q[1][0] * v[0] + q[1][1] * v[1] + q[1][2] * v[2],
        q[2][0] * v[0] + q[2][1] * v[1] + q[2][2] * v[2],
    ]
}

fn mat3_transpose_mul_vec(q: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        q[0][0] * v[0] + q[1][0] * v[1] + q[2][0] * v[2],
        q[0][1] * v[0] + q[1][1] * v[1] + q[2][1] * v[2],
        q[0][2] * v[0] + q[1][2] * v[1] + q[2][2] * v[2],
    ]
}

fn complete_orthonormal_basis(basis: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let mut cols: Vec<[f64; 3]> = basis.to_vec();
    let candidates = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    while cols.len() < 3 {
        let mut best_v = [0.0; 3];
        let mut best_n = -1.0_f64;
        for &c in &candidates {
            let mut v = c;
            for b in &cols {
                let d = dot3(v, *b);
                v = sub3(v, scale3(*b, d));
            }
            let n = norm3(v);
            if n > best_n {
                best_n = n;
                best_v = v;
            }
        }
        cols.push(scale3(best_v, 1.0 / best_n.max(1e-30)));
    }
    // Ensure right-handed orientation det(Q) = +1.
    if dot3(cross3(cols[0], cols[1]), cols[2]) < 0.0 && basis.len() < 3 {
        cols[2] = scale3(cols[2], -1.0);
    }
    // Store columns into Q[row][col].
    let mut q = [[0.0_f64; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            q[r][c] = cols[c][r];
        }
    }
    q
}

fn compile_mechanical_constraints(
    spec: &CaseSpec,
    mesh: &ElementMesh,
    callbacks: Option<&SourceCallbacks<'_>>,
) -> Result<CompiledConstraints> {
    let n_nodes = mesh.n_nodes();
    let mut node_constraints: Vec<Vec<ScalarNodeConstraint>> = vec![Vec::new(); n_nodes];
    let mut constrained_patch_names: Vec<String> = Vec::new();

    for p_spec in &spec.patches {
        let Some(m_patch) = mesh.patch_by_name(&p_spec.name) else {
            if p_spec.constraint.is_some() {
                return Err(FeaError::PatchBinding(format!(
                    "constrained Boundary Patch '{}' is missing from Element Mesh",
                    p_spec.name
                )));
            }
            continue;
        };

        // Check callback override first if present.
        if let Some(cb) = callbacks.and_then(|c| c.prescribed_disp) {
            let mut any_cb = false;
            for &ni in &m_patch.node_indices {
                let vals = cb(&p_spec.name, mesh.nodes[ni]);
                for (axis, opt_v) in vals.into_iter().enumerate() {
                    if let Some(v) = opt_v {
                        any_cb = true;
                        let mut dir = [0.0; 3];
                        dir[axis] = 1.0;
                        node_constraints[ni].push(ScalarNodeConstraint {
                            dir,
                            val: v,
                            patch_name: p_spec.name.clone(),
                        });
                    }
                }
            }
            if any_cb {
                constrained_patch_names.push(p_spec.name.clone());
                continue;
            }
        }

        let Some(ref bc) = p_spec.constraint else {
            continue;
        };
        constrained_patch_names.push(p_spec.name.clone());

        match bc {
            MechanicalBc::Fixed => {
                for &ni in &m_patch.node_indices {
                    for axis in 0..3 {
                        let mut dir = [0.0; 3];
                        dir[axis] = 1.0;
                        node_constraints[ni].push(ScalarNodeConstraint {
                            dir,
                            val: 0.0,
                            patch_name: p_spec.name.clone(),
                        });
                    }
                }
            }
            MechanicalBc::Displacement { x, y, z } => {
                let cx = x.as_ref().map(|e| e.compile()).transpose()?;
                let cy = y.as_ref().map(|e| e.compile()).transpose()?;
                let cz = z.as_ref().map(|e| e.compile()).transpose()?;
                for &ni in &m_patch.node_indices {
                    let pos = mesh.nodes[ni];
                    for (axis, comp) in [(0, &cx), (1, &cy), (2, &cz)] {
                        if let Some(expr) = comp {
                            let v = expr.eval_at_checked(pos)?;
                            let mut dir = [0.0; 3];
                            dir[axis] = 1.0;
                            node_constraints[ni].push(ScalarNodeConstraint {
                                dir,
                                val: v,
                                patch_name: p_spec.name.clone(),
                            });
                        }
                    }
                }
            }
            MechanicalBc::Roller { normal } => {
                let raw_n = normal.unwrap_or(m_patch.avg_normal);
                let len = norm3(raw_n);
                if !len.is_finite() || len <= 1e-12 {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "Roller normal on patch '{}' has zero length",
                        p_spec.name
                    )));
                }
                let unit_n = scale3(raw_n, 1.0 / len);
                for &ni in &m_patch.node_indices {
                    node_constraints[ni].push(ScalarNodeConstraint {
                        dir: unit_n,
                        val: 0.0,
                        patch_name: p_spec.name.clone(),
                    });
                }
            }
            _ => {}
        }
    }

    // Strict geometric 6-DOF rigid-body kinematic sufficiency check BEFORE any factorization!
    check_rigid_body_constraints(mesh, &node_constraints)?;

    // Build per-node local frames (identity when all constraints on a node are axis-aligned).
    let mut frames = Vec::with_capacity(n_nodes);
    let mut free_map = vec![None; n_nodes * 3];
    let mut block_ranges = Vec::new();
    let mut u_prescribed_local = vec![0.0_f64; n_nodes * 3];
    let mut has_nonzero_prescribed = false;
    let mut next_free = 0usize;

    for (ni, clist) in node_constraints.into_iter().enumerate() {
        let mut frame = NodeLocalFrame::default();
        if !clist.is_empty() {
            let all_axis_aligned = clist.iter().all(|c| {
                c.dir[0].abs() >= 1.0 - 1e-10
                    || c.dir[1].abs() >= 1.0 - 1e-10
                    || c.dir[2].abs() >= 1.0 - 1e-10
            });

            if all_axis_aligned {
                for c in &clist {
                    let (axis, sign) = if c.dir[0].abs() >= 1.0 - 1e-10 {
                        (0, c.dir[0].signum())
                    } else if c.dir[1].abs() >= 1.0 - 1e-10 {
                        (1, c.dir[1].signum())
                    } else {
                        (2, c.dir[2].signum())
                    };
                    let val = c.val * sign;
                    if frame.fixed[axis] && (frame.val[axis] - val).abs() > 1e-9 * (1.0 + val.abs())
                    {
                        return Err(FeaError::InvalidCaseSpec(format!(
                            "conflicting displacement constraints on node {ni} axis {axis}: {:.6e} vs {:.6e} (patch '{}')",
                            frame.val[axis], val, c.patch_name
                        )));
                    }
                    frame.fixed[axis] = true;
                    frame.val[axis] = val;
                }
            } else {
                // Exact Gram-Schmidt orthonormalization of linear constraints a_k . u = g_k.
                let mut basis: Vec<[f64; 3]> = Vec::new();
                let mut rhs_ortho: Vec<f64> = Vec::new();
                for c in &clist {
                    let mut v = c.dir;
                    let mut g = c.val;
                    for (b, &gb) in basis.iter().zip(rhs_ortho.iter()) {
                        let proj = dot3(v, *b);
                        v = sub3(v, scale3(*b, proj));
                        g -= proj * gb;
                    }
                    let nrm = norm3(v);
                    if nrm > 1e-10 {
                        basis.push(scale3(v, 1.0 / nrm));
                        rhs_ortho.push(g / nrm);
                    } else if g.abs() > 1e-9 * (1.0 + c.val.abs()) {
                        return Err(FeaError::InvalidCaseSpec(format!(
                            "conflicting oblique displacement/roller constraints on node {ni} (patch '{}')",
                            c.patch_name
                        )));
                    }
                }
                frame.q = complete_orthonormal_basis(&basis);
                frame.is_rotated = true;
                for (k, &gk) in rhs_ortho.iter().enumerate() {
                    frame.fixed[k] = true;
                    frame.val[k] = gk;
                }
            }
            frame.raw_constraints = clist;
        }

        let block_start = next_free;
        for d in 0..3 {
            let gdof = 3 * ni + d;
            if frame.fixed[d] {
                u_prescribed_local[gdof] = frame.val[d];
                if frame.val[d].abs() > 0.0 {
                    has_nonzero_prescribed = true;
                }
            } else {
                free_map[gdof] = Some(next_free);
                next_free += 1;
            }
        }
        if next_free > block_start {
            block_ranges.push((block_start, next_free));
        }
        frames.push(frame);
    }

    Ok(CompiledConstraints {
        frames,
        free_map,
        n_free: next_free,
        block_ranges,
        u_prescribed_local,
        has_nonzero_prescribed,
        constrained_patch_names,
    })
}

/// Exact 6-DOF rigid-body kinematic sufficiency test (3 translations + 3 rotations).
///
/// Forms the 6×6 Gram matrix of all nodal kinematic constraints centered at the constrained
/// node centroid and verifies all 6 rigid-body modes (`Tx, Ty, Tz, Rx, Ry, Rz`) are restrained.
fn check_rigid_body_constraints(
    mesh: &ElementMesh,
    node_constraints: &[Vec<ScalarNodeConstraint>],
) -> Result<()> {
    let mut n_constrained_nodes = 0usize;
    let mut c_bc = [0.0_f64; 3];
    let mut total_eqs = 0usize;
    for (ni, clist) in node_constraints.iter().enumerate() {
        if !clist.is_empty() {
            c_bc = add3(c_bc, mesh.nodes[ni]);
            n_constrained_nodes += 1;
            total_eqs += clist.len();
        }
    }

    if total_eqs == 0 {
        return Err(FeaError::UnderConstrained(
            "no displacement constraints declared; missing all 6 rigid-body modes [Tx, Ty, Tz, Rx, Ry, Rz] (hint: add `fixed = true`, `roller = true`, or `disp = [...]` on supporting Boundary Patches)"
                .into(),
        ));
    }

    c_bc = scale3(c_bc, 1.0 / (n_constrained_nodes as f64));
    let diag_len = norm3(sub3(mesh.bbox_max, mesh.bbox_min)).max(1e-12);

    // Build 6x6 symmetric Gram matrix G = sum (R_i^T n_k)(R_i^T n_k)^T.
    let mut g = [[0.0_f64; 6]; 6];
    for (ni, clist) in node_constraints.iter().enumerate() {
        if clist.is_empty() {
            continue;
        }
        let r = scale3(sub3(mesh.nodes[ni], c_bc), 1.0 / diag_len);
        for c in clist {
            let n = c.dir;
            // v = R_i^T n = [nx, ny, nz, (r x n)_x, (r x n)_y, (r x n)_z]
            // Verify: (omega x r) . n = omega . (r x n)!
            let r_cross_n = cross3(r, n);
            let v = [n[0], n[1], n[2], r_cross_n[0], r_cross_n[1], r_cross_n[2]];
            for a in 0..6 {
                for b in 0..6 {
                    g[a][b] += v[a] * v[b];
                }
            }
        }
    }

    let (evals, evecs) = sym_jacobi_eigen(g);
    let max_eval = evals[0].abs();
    let null_tol = 1e-11 * max_eval.max(1.0);

    let mut null_cols = Vec::new();
    for (col, &lam) in evals.iter().enumerate() {
        if !lam.is_finite() || lam <= null_tol {
            null_cols.push(col);
        }
    }

    if !null_cols.is_empty() {
        const LABELS: [&str; 6] = ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"];
        let mut missing = Vec::new();
        for (axis, &label) in LABELS.iter().enumerate() {
            let proj_sq: f64 = null_cols.iter().map(|&c| evecs[axis][c].powi(2)).sum();
            if proj_sq.sqrt() > 0.1 {
                missing.push(label);
            }
        }
        if missing.is_empty() {
            missing.extend_from_slice(&LABELS);
        }
        return Err(FeaError::UnderConstrained(format!(
            "model has {} unconstrained rigid-body mode(s): missing kinematic constraints for [{}] (hint: add Fixed, Roller, or Displacement constraints to eliminate all 3 translations and 3 rotations; forma-fea never adds silent weak springs)",
            null_cols.len(),
            missing.join(", ")
        )));
    }

    Ok(())
}

// ============================================================================
// Structural Stiffness & Consistent Load Assembly
// ============================================================================

/// Assemble global unrotated 3D linear-elastic stiffness matrix `K_global` (size `3*n_nodes`).
fn assemble_global_stiffness(mesh: &ElementMesh, mat: &MaterialSpec) -> Result<SparseSymMatrix> {
    let n_nodes = mesh.n_nodes();
    let n_dofs = n_nodes * 3;

    // Build node-level adjacency, then expand 3x3 to DOF-level CSR pattern.
    let mut node_adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for elem in &mesh.elements {
        for &ni in elem {
            node_adj[ni].extend_from_slice(elem);
        }
    }
    for (ni, nbrs) in node_adj.iter_mut().enumerate() {
        nbrs.push(ni);
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let mut dof_adj: Vec<Vec<usize>> = Vec::with_capacity(n_dofs);
    for nbrs in &node_adj {
        let mut row = Vec::with_capacity(nbrs.len() * 3);
        for &nj in nbrs {
            row.push(3 * nj);
            row.push(3 * nj + 1);
            row.push(3 * nj + 2);
        }
        dof_adj.push(row.clone());
        dof_adj.push(row.clone());
        dof_adj.push(row);
    }
    let pat = CsrPattern::from_adjacency(n_dofs, &mut dof_adj);
    let mut vals = vec![0.0_f64; pat.nnz()];

    let lam = mat.lame_lambda();
    let g = mat.shear_modulus();
    let c1 = lam + 2.0 * g;
    let c2 = lam;

    let gp_list = volume_gauss_points(mesh.kind, false);
    let n_elem_nodes = mesh.kind.nodes_per_element();

    let mut coords = [[0.0_f64; 3]; 20];
    let mut n_buf = [0.0_f64; 20];
    let mut dn_nat = [[0.0_f64; 3]; 20];
    let mut dn_phys = [[0.0_f64; 3]; 20];

    for elem in &mesh.elements {
        for (k, &ni) in elem.iter().enumerate() {
            coords[k] = mesh.nodes[ni];
        }

        // Accumulate local element stiffness blocks (only upper triangle a <= b, mirrored on scatter).
        let mut ke = vec![0.0_f64; (n_elem_nodes * 3) * (n_elem_nodes * 3)];
        let stride = n_elem_nodes * 3;

        for &(nat, w) in &gp_list {
            let n_cnt = eval_element_basis(mesh.kind, nat, &mut n_buf, &mut dn_nat);
            let det_j = compute_physical_grads(&coords[..n_cnt], &dn_nat[..n_cnt], &mut dn_phys)?;
            let dv = w * det_j;

            for a in 0..n_cnt {
                let [ax, ay, az] = dn_phys[a];
                let ra = 3 * a;
                for (b, &[bx, by, bz]) in dn_phys.iter().enumerate().take(n_cnt).skip(a) {
                    let rb = 3 * b;

                    let k00 = (c1 * ax * bx + g * (ay * by + az * bz)) * dv;
                    let k01 = (c2 * ax * by + g * ay * bx) * dv;
                    let k02 = (c2 * ax * bz + g * az * bx) * dv;
                    let k10 = (c2 * ay * bx + g * ax * by) * dv;
                    let k11 = (c1 * ay * by + g * (ax * bx + az * bz)) * dv;
                    let k12 = (c2 * ay * bz + g * az * by) * dv;
                    let k20 = (c2 * az * bx + g * ax * bz) * dv;
                    let k21 = (c2 * az * by + g * ay * bz) * dv;
                    let k22 = (c1 * az * bz + g * (ax * bx + ay * by)) * dv;

                    ke[ra * stride + rb] += k00;
                    ke[ra * stride + (rb + 1)] += k01;
                    ke[ra * stride + (rb + 2)] += k02;
                    ke[(ra + 1) * stride + rb] += k10;
                    ke[(ra + 1) * stride + (rb + 1)] += k11;
                    ke[(ra + 1) * stride + (rb + 2)] += k12;
                    ke[(ra + 2) * stride + rb] += k20;
                    ke[(ra + 2) * stride + (rb + 1)] += k21;
                    ke[(ra + 2) * stride + (rb + 2)] += k22;
                }
            }
        }

        // Scatter symmetric element stiffness into global CSR matrix.
        for (a, &na) in elem.iter().enumerate().take(n_elem_nodes) {
            let ga = 3 * na;
            let ra = 3 * a;
            for (b, &nb) in elem.iter().enumerate().take(n_elem_nodes).skip(a) {
                let gb = 3 * nb;
                let rb = 3 * b;
                if a == b {
                    for d0 in 0..3 {
                        for d1 in 0..3 {
                            let v = ke[(ra + d0) * stride + (rb + d1)];
                            if let Some(pos) = pat.entry_pos(ga + d0, gb + d1) {
                                vals[pos] += v;
                            }
                        }
                    }
                } else {
                    for d0 in 0..3 {
                        for d1 in 0..3 {
                            let v = ke[(ra + d0) * stride + (rb + d1)];
                            if let Some(pos) = pat.entry_pos(ga + d0, gb + d1) {
                                vals[pos] += v;
                            }
                            if let Some(pos) = pat.entry_pos(gb + d1, ga + d0) {
                                vals[pos] += v;
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(SparseSymMatrix::from_csr(pat, vals))
}

/// Extract reduced symmetric free-DOF stiffness `K_ff` and constant Dirichlet lift `K_fc * u_c`,
/// applying nodal orthogonal rotations `Q_i^T K_ij Q_j` transparently on oblique-roller nodes.
fn build_reduced_system(
    k_global: &SparseSymMatrix,
    constraints: &CompiledConstraints,
) -> (SparseSymMatrix, Vec<f64>) {
    let n_nodes = constraints.frames.len();
    let n_free = constraints.n_free;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_free];
    let mut k_fc_uc = vec![0.0_f64; n_free];

    let any_rotated = constraints.frames.iter().any(|f| f.is_rotated);

    if !any_rotated {
        // Fast path: identity frames everywhere.
        for r in 0..k_global.n() {
            let Some(fr) = constraints.free_map[r] else {
                continue;
            };
            for idx in k_global.pat.row_ptr[r]..k_global.pat.row_ptr[r + 1] {
                let c = k_global.pat.col_idx[idx];
                if let Some(fc) = constraints.free_map[c] {
                    adj[fr].push(fc);
                } else if constraints.has_nonzero_prescribed {
                    k_fc_uc[fr] += k_global.vals[idx] * constraints.u_prescribed_local[c];
                }
            }
        }
        let pat = CsrPattern::from_adjacency(n_free, &mut adj);
        let mut vals = vec![0.0_f64; pat.nnz()];
        for r in 0..k_global.n() {
            let Some(fr) = constraints.free_map[r] else {
                continue;
            };
            for idx in k_global.pat.row_ptr[r]..k_global.pat.row_ptr[r + 1] {
                let c = k_global.pat.col_idx[idx];
                if let Some(fc) = constraints.free_map[c] {
                    if let Some(pos) = pat.entry_pos(fr, fc) {
                        vals[pos] += k_global.vals[idx];
                    }
                }
            }
        }
        return (SparseSymMatrix::from_csr(pat, vals), k_fc_uc);
    }

    // General path with oblique-roller nodal rotations: transform 3x3 nodal blocks Q_i^T * K_ij * Q_j.
    let mut node_blocks: Vec<Vec<(usize, [[f64; 3]; 3])>> = vec![Vec::new(); n_nodes];
    for (i, nb_row) in node_blocks.iter_mut().enumerate() {
        // Collect unique neighbor nodes j from row 3*i.
        let mut nbr_nodes: Vec<usize> = Vec::new();
        let row_start = k_global.pat.row_ptr[3 * i];
        let row_end = k_global.pat.row_ptr[3 * i + 1];
        for &col in &k_global.pat.col_idx[row_start..row_end] {
            let nj = col / 3;
            if nbr_nodes.last().copied() != Some(nj) {
                nbr_nodes.push(nj);
            }
        }
        let qi = &constraints.frames[i].q;
        let rot_i = constraints.frames[i].is_rotated;
        for &j in &nbr_nodes {
            let mut blk = [[0.0_f64; 3]; 3];
            for (a, blk_row) in blk.iter_mut().enumerate() {
                for (b, slot) in blk_row.iter_mut().enumerate() {
                    if let Some(pos) = k_global.pat.entry_pos(3 * i + a, 3 * j + b) {
                        *slot = k_global.vals[pos];
                    }
                }
            }
            let qj = &constraints.frames[j].q;
            let rot_j = constraints.frames[j].is_rotated;
            // tmp = blk * Q_j (if rot_j)
            let tmp = if rot_j {
                let mut m = [[0.0; 3]; 3];
                for a in 0..3 {
                    for b in 0..3 {
                        m[a][b] =
                            blk[a][0] * qj[0][b] + blk[a][1] * qj[1][b] + blk[a][2] * qj[2][b];
                    }
                }
                m
            } else {
                blk
            };
            // out = Q_i^T * tmp (if rot_i)
            let rot_blk = if rot_i {
                let mut m = [[0.0; 3]; 3];
                for a in 0..3 {
                    for b in 0..3 {
                        m[a][b] =
                            qi[0][a] * tmp[0][b] + qi[1][a] * tmp[1][b] + qi[2][a] * tmp[2][b];
                    }
                }
                m
            } else {
                tmp
            };

            for (a, rot_row) in rot_blk.iter().enumerate() {
                if let Some(fr) = constraints.free_map[3 * i + a] {
                    for (b, &val) in rot_row.iter().enumerate() {
                        if let Some(fc) = constraints.free_map[3 * j + b] {
                            adj[fr].push(fc);
                        } else if constraints.has_nonzero_prescribed {
                            k_fc_uc[fr] += val * constraints.u_prescribed_local[3 * j + b];
                        }
                    }
                }
            }
            nb_row.push((j, rot_blk));
        }
    }

    let pat = CsrPattern::from_adjacency(n_free, &mut adj);
    let mut vals = vec![0.0_f64; pat.nnz()];
    for (i, blks) in node_blocks.iter().enumerate() {
        for &(j, rot_blk) in blks {
            for (a, rot_row) in rot_blk.iter().enumerate() {
                if let Some(fr) = constraints.free_map[3 * i + a] {
                    for (b, &val) in rot_row.iter().enumerate() {
                        if let Some(fc) = constraints.free_map[3 * j + b] {
                            if let Some(pos) = pat.entry_pos(fr, fc) {
                                vals[pos] += val;
                            }
                        }
                    }
                }
            }
        }
    }

    (SparseSymMatrix::from_csr(pat, vals), k_fc_uc)
}

/// Assemble consistent global mechanical load vector `f_mech` (SI Newtons) and total resultant external force.
fn assemble_mechanical_loads(
    mesh: &ElementMesh,
    mat: &MaterialSpec,
    lc: &LoadCaseSpec,
    callbacks: Option<&SourceCallbacks<'_>>,
) -> Result<(Vec<f64>, [f64; 3])> {
    let n_dofs = mesh.n_dofs_structural();
    let mut f = vec![0.0_f64; n_dofs];

    // 1. Surface patch loads (Force, Pressure, Traction).
    for (patch_name, bc) in &lc.patch_loads {
        let Some(patch) = mesh.patch_by_name(patch_name) else {
            return Err(FeaError::PatchBinding(format!(
                "loaded Boundary Patch '{patch_name}' in Load Case '{}' is missing from Element Mesh",
                lc.name
            )));
        };

        match bc {
            MechanicalBc::Force { value: total_force } => {
                // Compute exact quadrature area over the patch so sum(f_nodal) == total_force to machine precision.
                let mut exact_area = 0.0_f64;
                for &fi in &patch.facet_indices {
                    let facet = &mesh.boundary_facets[fi];
                    for gp in
                        eval_facet_gauss_points(facet.kind, &mesh.nodes, &facet.nodes, facet.normal)
                    {
                        exact_area += gp.da;
                    }
                }
                if exact_area <= 1e-30 {
                    return Err(FeaError::Solver(format!(
                        "Boundary Patch '{patch_name}' has zero area; cannot distribute total Force"
                    )));
                }
                let traction = scale3(*total_force, 1.0 / exact_area);
                for &fi in &patch.facet_indices {
                    let facet = &mesh.boundary_facets[fi];
                    for gp in
                        eval_facet_gauss_points(facet.kind, &mesh.nodes, &facet.nodes, facet.normal)
                    {
                        for k in 0..gp.n_count {
                            let ni = facet.nodes[k];
                            let w = gp.n[k] * gp.da;
                            f[3 * ni] += w * traction[0];
                            f[3 * ni + 1] += w * traction[1];
                            f[3 * ni + 2] += w * traction[2];
                        }
                    }
                }
            }
            MechanicalBc::Pressure { value } => {
                let compiled = value.compile()?;
                for &fi in &patch.facet_indices {
                    let facet = &mesh.boundary_facets[fi];
                    for gp in
                        eval_facet_gauss_points(facet.kind, &mesh.nodes, &facet.nodes, facet.normal)
                    {
                        let p = compiled.eval_at_checked(gp.pos)?;
                        // Positive pressure acts INWARD along -n_out!
                        let force_da = scale3(gp.outward_da_vec, -p);
                        for k in 0..gp.n_count {
                            let ni = facet.nodes[k];
                            let nk = gp.n[k];
                            f[3 * ni] += nk * force_da[0];
                            f[3 * ni + 1] += nk * force_da[1];
                            f[3 * ni + 2] += nk * force_da[2];
                        }
                    }
                }
            }
            MechanicalBc::Traction { value } => {
                let compiled = value.compile()?;
                for &fi in &patch.facet_indices {
                    let facet = &mesh.boundary_facets[fi];
                    for gp in
                        eval_facet_gauss_points(facet.kind, &mesh.nodes, &facet.nodes, facet.normal)
                    {
                        let t = compiled.eval_at_checked(gp.pos)?;
                        for k in 0..gp.n_count {
                            let ni = facet.nodes[k];
                            let w = gp.n[k] * gp.da;
                            f[3 * ni] += w * t[0];
                            f[3 * ni + 1] += w * t[1];
                            f[3 * ni + 2] += w * t[2];
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // 2. Volumetric body loads (gravity + body_force + optional MMS callback).
    let has_grav = lc.body_load.gravity.is_some();
    let compiled_bf = lc
        .body_load
        .body_force
        .as_ref()
        .map(|bf| bf.compile())
        .transpose()?;
    let cb_bf = callbacks.and_then(|c| c.body_force);

    if has_grav || compiled_bf.is_some() || cb_bf.is_some() {
        let grav_force = lc
            .body_load
            .gravity
            .map(|g| scale3(g, mat.density))
            .unwrap_or([0.0; 3]);
        let spatial = compiled_bf
            .as_ref()
            .is_some_and(|c| c.as_constant().is_none())
            || cb_bf.is_some();
        let gp_list = volume_gauss_points(mesh.kind, spatial);
        let mut coords = [[0.0_f64; 3]; 20];
        let mut n_buf = [0.0_f64; 20];
        let mut dn_nat = [[0.0_f64; 3]; 20];
        let mut dn_phys = [[0.0_f64; 3]; 20];

        for elem in &mesh.elements {
            for (k, &ni) in elem.iter().enumerate() {
                coords[k] = mesh.nodes[ni];
            }
            for &(nat, w) in &gp_list {
                let n_cnt = eval_element_basis(mesh.kind, nat, &mut n_buf, &mut dn_nat);
                let det_j =
                    compute_physical_grads(&coords[..n_cnt], &dn_nat[..n_cnt], &mut dn_phys)?;
                let dv = w * det_j;
                let mut pos = [0.0; 3];
                for a in 0..n_cnt {
                    pos = add3(pos, scale3(coords[a], n_buf[a]));
                }
                let mut bf = grav_force;
                if let Some(ref c) = compiled_bf {
                    bf = add3(bf, c.eval_at_checked(pos)?);
                }
                if let Some(cb) = cb_bf {
                    bf = add3(bf, cb(pos));
                }
                for a in 0..n_cnt {
                    let ni = elem[a];
                    let nv = n_buf[a] * dv;
                    f[3 * ni] += nv * bf[0];
                    f[3 * ni + 1] += nv * bf[1];
                    f[3 * ni + 2] += nv * bf[2];
                }
            }
        }
    }

    let mut total_ext = [0.0_f64; 3];
    for ni in 0..mesh.n_nodes() {
        total_ext[0] += f[3 * ni];
        total_ext[1] += f[3 * ni + 1];
        total_ext[2] += f[3 * ni + 2];
    }

    Ok((f, total_ext))
}

/// Assemble equivalent thermal nodal load vector `f_th = integral(B^T * D * eps_th dV)` in SI Newtons.
fn assemble_thermal_equivalent_load(
    mesh: &ElementMesh,
    mat: &MaterialSpec,
    node_temp_k: &[f64],
    t_ref: f64,
) -> Result<Vec<f64>> {
    let n_dofs = mesh.n_dofs_structural();
    let mut f_th = vec![0.0_f64; n_dofs];
    let coeff = (3.0 * mat.lame_lambda() + 2.0 * mat.shear_modulus()) * mat.thermal_expansion;
    if coeff.abs() <= 1e-30 {
        return Ok(f_th);
    }

    let gp_list = volume_gauss_points(mesh.kind, false);
    let mut coords = [[0.0_f64; 3]; 20];
    let mut t_elem = [t_ref; 20];
    let mut n_buf = [0.0_f64; 20];
    let mut dn_nat = [[0.0_f64; 3]; 20];
    let mut dn_phys = [[0.0_f64; 3]; 20];

    for elem in &mesh.elements {
        let n_cnt = elem.len();
        for (k, &ni) in elem.iter().enumerate() {
            coords[k] = mesh.nodes[ni];
            t_elem[k] = node_temp_k[ni];
        }
        for &(nat, w) in &gp_list {
            eval_element_basis(mesh.kind, nat, &mut n_buf, &mut dn_nat);
            let det_j = compute_physical_grads(&coords[..n_cnt], &dn_nat[..n_cnt], &mut dn_phys)?;
            let mut t_gp = 0.0;
            for a in 0..n_cnt {
                t_gp += n_buf[a] * t_elem[a];
            }
            let scale = coeff * (t_gp - t_ref) * w * det_j;
            for a in 0..n_cnt {
                let ni = elem[a];
                f_th[3 * ni] += dn_phys[a][0] * scale;
                f_th[3 * ni + 1] += dn_phys[a][1] * scale;
                f_th[3 * ni + 2] += dn_phys[a][2] * scale;
            }
        }
    }

    Ok(f_th)
}

// ============================================================================
// 3D Steady-State Solid Heat Conduction Solver & Energy Balance
// ============================================================================

/// Assemble global scalar thermal conduction matrix `K_cond = integral(k * grad(N)^T grad(N) dV)`.
fn assemble_thermal_conduction_matrix(
    mesh: &ElementMesh,
    k_cond: f64,
) -> Result<SparseSymMatrix> {
    let n_nodes = mesh.n_nodes();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for elem in &mesh.elements {
        for &ni in elem {
            adj[ni].extend_from_slice(elem);
        }
    }
    let pat = CsrPattern::from_adjacency(n_nodes, &mut adj);
    let mut vals = vec![0.0_f64; pat.nnz()];

    let gp_list = volume_gauss_points(mesh.kind, false);
    let mut coords = [[0.0_f64; 3]; 20];
    let mut n_buf = [0.0_f64; 20];
    let mut dn_nat = [[0.0_f64; 3]; 20];
    let mut dn_phys = [[0.0_f64; 3]; 20];

    for elem in &mesh.elements {
        let n_cnt = elem.len();
        for (k, &ni) in elem.iter().enumerate() {
            coords[k] = mesh.nodes[ni];
        }
        for &(nat, w) in &gp_list {
            eval_element_basis(mesh.kind, nat, &mut n_buf, &mut dn_nat);
            let det_j = compute_physical_grads(&coords[..n_cnt], &dn_nat[..n_cnt], &mut dn_phys)?;
            let kd = k_cond * w * det_j;
            for a in 0..n_cnt {
                let ga = elem[a];
                for b in a..n_cnt {
                    let gb = elem[b];
                    let v = kd * dot3(dn_phys[a], dn_phys[b]);
                    if let Some(pos) = pat.entry_pos(ga, gb) {
                        vals[pos] += v;
                    }
                    if a != b {
                        if let Some(pos) = pat.entry_pos(gb, ga) {
                            vals[pos] += v;
                        }
                    }
                }
            }
        }
    }

    Ok(SparseSymMatrix::from_csr(pat, vals))
}

/// Evaluate a prescribed (non-PDE) temperature field from `delta_t` or `prescribed_temperature`, if present.
fn eval_prescribed_temperature_field(
    spec: &CaseSpec,
    mesh: &ElementMesh,
    lc: &LoadCaseSpec,
    t_ref: f64,
) -> Result<Option<Vec<f64>>> {
    let dt_expr = lc.delta_t.as_ref().or(spec.thermal.delta_t.as_ref());
    let t_expr = lc
        .prescribed_temperature
        .as_ref()
        .or(spec.thermal.prescribed_temperature.as_ref());
    if let Some(expr) = dt_expr {
        let compiled = expr.compile()?;
        let mut temps = Vec::with_capacity(mesh.n_nodes());
        for &pos in &mesh.nodes {
            temps.push(t_ref + compiled.eval_at_checked(pos)?);
        }
        return Ok(Some(temps));
    }
    if let Some(expr) = t_expr {
        let compiled = expr.compile()?;
        let mut temps = Vec::with_capacity(mesh.n_nodes());
        for &pos in &mesh.nodes {
            let t = compiled.eval_at_checked(pos)?;
            if t <= 0.0 {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "prescribed temperature must be > 0 K, evaluated {t:.3} K"
                )));
            }
            temps.push(t);
        }
        return Ok(Some(temps));
    }
    Ok(None)
}

/// Solve 3D steady-state heat conduction for a single `Load Case` using SGS-PCG and verify energy balance.
fn solve_thermal_load_case(
    spec: &CaseSpec,
    mesh: &ElementMesh,
    k_cond_base: &SparseSymMatrix,
    lc: &LoadCaseSpec,
    callbacks: Option<&SourceCallbacks<'_>>,
) -> Result<ThermalFieldResult> {
    let n_nodes = mesh.n_nodes();
    let k_cond = spec.material.thermal_conductivity;

    // Collect effective thermal BCs per patch (load case overrides base patch thermal BC).
    let mut eff_thermal: BTreeMap<String, ThermalBc> = BTreeMap::new();
    for p in &spec.patches {
        if let Some(ref tbc) = p.thermal {
            eff_thermal.insert(p.name.clone(), tbc.clone());
        }
    }
    for (pname, tbc) in &lc.thermal_bcs {
        eff_thermal.insert(pname.clone(), tbc.clone());
    }

    // Clone base conduction matrix so Robin convection terms can be added cleanly.
    let mut k_total = k_cond_base.clone();
    let mut f_vol = vec![0.0_f64; n_nodes];
    let mut f_flux = vec![0.0_f64; n_nodes];
    let mut f_conv = vec![0.0_f64; n_nodes];

    let mut dirichlet_val: Vec<Option<f64>> = vec![None; n_nodes];
    let mut dirichlet_patches: Vec<Vec<String>> = vec![Vec::new(); n_nodes];
    let mut flux_patch_heat_in: BTreeMap<String, f64> = BTreeMap::new();
    let mut conv_patches: Vec<(String, crate::case_spec::CompiledScalar, crate::case_spec::CompiledScalar)> =
        Vec::new();
    let mut has_positive_convection = false;

    for p_spec in &spec.patches {
        let Some(m_patch) = mesh.patch_by_name(&p_spec.name) else {
            continue;
        };

        // Callback Dirichlet temperature override takes precedence when returning Some.
        if let Some(cb) = callbacks.and_then(|c| c.prescribed_temp) {
            let mut any_cb = false;
            for &ni in &m_patch.node_indices {
                if let Some(t_val) = cb(&p_spec.name, mesh.nodes[ni]) {
                    any_cb = true;
                    if let Some(prev) = dirichlet_val[ni] {
                        if (prev - t_val).abs() > 1e-7 * (1.0 + t_val.abs()) {
                            return Err(FeaError::InvalidCaseSpec(format!(
                                "conflicting Dirichlet temperatures on node {ni}: {prev:.6} K vs {t_val:.6} K"
                            )));
                        }
                    }
                    dirichlet_val[ni] = Some(t_val);
                    dirichlet_patches[ni].push(p_spec.name.clone());
                }
            }
            if any_cb {
                continue;
            }
        }

        let Some(tbc) = eff_thermal.get(&p_spec.name) else {
            continue;
        };
        match tbc {
            ThermalBc::Temperature { value } => {
                let compiled = value.compile()?;
                for &ni in &m_patch.node_indices {
                    let t_val = compiled.eval_at_checked(mesh.nodes[ni])?;
                    if t_val <= 0.0 {
                        return Err(FeaError::InvalidCaseSpec(format!(
                            "Dirichlet temperature on patch '{}' evaluated non-positive {t_val:.3} K",
                            p_spec.name
                        )));
                    }
                    if let Some(prev) = dirichlet_val[ni] {
                        if (prev - t_val).abs() > 1e-7 * (1.0 + t_val.abs()) {
                            return Err(FeaError::InvalidCaseSpec(format!(
                                "conflicting Dirichlet temperatures on node {ni} (patch '{}'): {prev:.6} K vs {t_val:.6} K",
                                p_spec.name
                            )));
                        }
                    }
                    dirichlet_val[ni] = Some(t_val);
                    dirichlet_patches[ni].push(p_spec.name.clone());
                }
            }
            ThermalBc::HeatFlux { value } => {
                let compiled = value.compile()?;
                let mut q_patch_total = 0.0_f64;
                for &fi in &m_patch.facet_indices {
                    let facet = &mesh.boundary_facets[fi];
                    for gp in
                        eval_facet_gauss_points(facet.kind, &mesh.nodes, &facet.nodes, facet.normal)
                    {
                        let q_in = compiled.eval_at_checked(gp.pos)?;
                        q_patch_total += q_in * gp.da;
                        for k in 0..gp.n_count {
                            f_flux[facet.nodes[k]] += gp.n[k] * q_in * gp.da;
                        }
                    }
                }
                flux_patch_heat_in.insert(p_spec.name.clone(), q_patch_total);
            }
            ThermalBc::Convection { h, t_inf } => {
                let ch = h.compile()?;
                let ct = t_inf.compile()?;
                for &fi in &m_patch.facet_indices {
                    let facet = &mesh.boundary_facets[fi];
                    for gp in
                        eval_facet_gauss_points(facet.kind, &mesh.nodes, &facet.nodes, facet.normal)
                    {
                        let hv = ch.eval_at_checked(gp.pos)?;
                        let tv = ct.eval_at_checked(gp.pos)?;
                        if hv < 0.0 {
                            return Err(FeaError::InvalidCaseSpec(format!(
                                "convection coefficient h on patch '{}' evaluated negative ({hv:.3e})",
                                p_spec.name
                            )));
                        }
                        if hv > 0.0 {
                            has_positive_convection = true;
                        }
                        let h_da = hv * gp.da;
                        for a in 0..gp.n_count {
                            let ga = facet.nodes[a];
                            f_conv[ga] += gp.n[a] * h_da * tv;
                            for b in 0..gp.n_count {
                                let gb = facet.nodes[b];
                                if let Some(pos) = k_total.pat.entry_pos(ga, gb) {
                                    k_total.vals[pos] += gp.n[a] * gp.n[b] * h_da;
                                }
                            }
                        }
                    }
                }
                conv_patches.push((p_spec.name.clone(), ch, ct));
            }
        }
    }

    let n_dirichlet = dirichlet_val.iter().filter(|v| v.is_some()).count();
    if n_dirichlet == 0 && !has_positive_convection {
        return Err(FeaError::UnderConstrained(
            "steady-state thermal system has unconstrained constant temperature mode (floating thermal reference): add at least one Temperature (Dirichlet) or positive Convection (h > 0) Boundary Patch"
                .into(),
        ));
    }

    // Volumetric heat generation q_dot (W/m^3).
    let q_dot_expr = lc
        .volumetric_heat_source
        .as_ref()
        .or(spec.thermal.volumetric_heat_source.as_ref());
    let compiled_qdot = q_dot_expr.map(|e| e.compile()).transpose()?;
    let cb_qdot = callbacks.and_then(|c| c.heat_source);
    let mut total_heat_gen_w = 0.0_f64;

    if compiled_qdot.is_some() || cb_qdot.is_some() {
        let spatial = compiled_qdot
            .as_ref()
            .is_some_and(|c| c.as_constant().is_none())
            || cb_qdot.is_some();
        let gp_list = volume_gauss_points(mesh.kind, spatial);
        let mut coords = [[0.0_f64; 3]; 20];
        let mut n_buf = [0.0_f64; 20];
        let mut dn_nat = [[0.0_f64; 3]; 20];
        let mut dn_phys = [[0.0_f64; 3]; 20];

        for elem in &mesh.elements {
            let n_cnt = elem.len();
            for (k, &ni) in elem.iter().enumerate() {
                coords[k] = mesh.nodes[ni];
            }
            for &(nat, w) in &gp_list {
                eval_element_basis(mesh.kind, nat, &mut n_buf, &mut dn_nat);
                let det_j =
                    compute_physical_grads(&coords[..n_cnt], &dn_nat[..n_cnt], &mut dn_phys)?;
                let dv = w * det_j;
                let mut pos = [0.0; 3];
                for a in 0..n_cnt {
                    pos = add3(pos, scale3(coords[a], n_buf[a]));
                }
                let mut qv = 0.0;
                if let Some(ref c) = compiled_qdot {
                    qv += c.eval_at_checked(pos)?;
                }
                if let Some(cb) = cb_qdot {
                    qv += cb(pos);
                }
                total_heat_gen_w += qv * dv;
                for a in 0..n_cnt {
                    f_vol[elem[a]] += n_buf[a] * qv * dv;
                }
            }
        }
    }

    // Build reduced thermal free-DOF system K_T_ff * T_f = f_T_f - K_T_fc * T_c.
    let mut free_map = vec![None; n_nodes];
    let mut n_free = 0usize;
    for ni in 0..n_nodes {
        if dirichlet_val[ni].is_none() {
            free_map[ni] = Some(n_free);
            n_free += 1;
        }
    }

    let mut rhs_total = vec![0.0_f64; n_nodes];
    for ni in 0..n_nodes {
        rhs_total[ni] = f_vol[ni] + f_flux[ni] + f_conv[ni];
    }

    // Shift thermal unknown theta = T - t_shift to avoid Kelvin-offset floating-point cancellation
    // (K_cond * 1 = 0 identically; Robin term shifts T_inf -> T_inf - t_shift).
    let mut shift_sum = 0.0_f64;
    let mut shift_cnt = 0usize;
    for &opt_t in &dirichlet_val {
        if let Some(t) = opt_t {
            shift_sum += t;
            shift_cnt += 1;
        }
    }
    let t_shift = if shift_cnt > 0 {
        shift_sum / (shift_cnt as f64)
    } else {
        spec.effective_t_ref()
    };

    let mut rhs_total_shifted = vec![0.0_f64; n_nodes];
    let mut k_shift = vec![0.0_f64; n_nodes];
    let ones_shift = vec![t_shift; n_nodes];
    k_total.matvec(&ones_shift, &mut k_shift);
    for ni in 0..n_nodes {
        rhs_total_shifted[ni] = rhs_total[ni] - k_shift[ni];
    }

    let mut adj_f: Vec<Vec<usize>> = vec![Vec::new(); n_free];
    let mut rhs_f = vec![0.0_f64; n_free];
    for r in 0..n_nodes {
        let Some(fr) = free_map[r] else {
            continue;
        };
        rhs_f[fr] = rhs_total_shifted[r];
        for idx in k_total.pat.row_ptr[r]..k_total.pat.row_ptr[r + 1] {
            let c = k_total.pat.col_idx[idx];
            if let Some(fc) = free_map[c] {
                adj_f[fr].push(fc);
            } else if let Some(tc) = dirichlet_val[c] {
                rhs_f[fr] -= k_total.vals[idx] * (tc - t_shift);
            }
        }
    }
    let pat_f = CsrPattern::from_adjacency(n_free, &mut adj_f);
    let mut vals_f = vec![0.0_f64; pat_f.nnz()];
    for r in 0..n_nodes {
        let Some(fr) = free_map[r] else {
            continue;
        };
        for idx in k_total.pat.row_ptr[r]..k_total.pat.row_ptr[r + 1] {
            let c = k_total.pat.col_idx[idx];
            if let Some(fc) = free_map[c] {
                if let Some(pos) = pat_f.entry_pos(fr, fc) {
                    vals_f[pos] += k_total.vals[idx];
                }
            }
        }
    }
    let k_ff = SparseSymMatrix::from_csr(pat_f, vals_f);

    let t_solve = Instant::now();
    let (theta_free, iters, rel_res) = if n_free == 0 {
        (Vec::new(), 0, 0.0)
    } else {
        let tol = spec.solver.residual_tolerance.min(1.0e-12);
        solve_thermal_sgs_pcg(&k_ff, &rhs_f, spec.solver.max_iterations, tol)?
    };
    let solve_time_ms = t_solve.elapsed().as_secs_f64() * 1e3;

    let mut node_temp_k = vec![0.0_f64; n_nodes];
    let mut min_temp_k = f64::INFINITY;
    let mut max_temp_k = f64::NEG_INFINITY;
    for ni in 0..n_nodes {
        let t = if let Some(fr) = free_map[ni] {
            theta_free[fr] + t_shift
        } else {
            dirichlet_val[ni].unwrap_or(spec.effective_t_ref())
        };
        node_temp_k[ni] = t;
        min_temp_k = min_temp_k.min(t);
        max_temp_k = max_temp_k.max(t);
    }

    // Exact nodal thermal reactions R_T = K_total * T - rhs_total (heat flow into solid at Dirichlet nodes).
    let mut kt = vec![0.0_f64; n_nodes];
    k_total.matvec(&node_temp_k, &mut kt);
    let mut dirichlet_patch_heat_in: BTreeMap<String, f64> = BTreeMap::new();
    for ni in 0..n_nodes {
        if !dirichlet_patches[ni].is_empty() {
            let r_t = kt[ni] - rhs_total[ni];
            let share = r_t / (dirichlet_patches[ni].len() as f64);
            for pname in &dirichlet_patches[ni] {
                *dirichlet_patch_heat_in.entry(pname.clone()).or_insert(0.0) += share;
            }
        }
    }

    // Integrate exact convective heat inflow integral(h * (T_inf - T_h) dA) on convection patches.
    let mut conv_patch_heat_in: BTreeMap<String, f64> = BTreeMap::new();
    for (pname, ch, ct) in &conv_patches {
        if let Some(m_patch) = mesh.patch_by_name(pname) {
            let mut q_conv = 0.0_f64;
            for &fi in &m_patch.facet_indices {
                let facet = &mesh.boundary_facets[fi];
                for gp in
                    eval_facet_gauss_points(facet.kind, &mesh.nodes, &facet.nodes, facet.normal)
                {
                    let hv = ch.eval_at_checked(gp.pos)?;
                    let tv = ct.eval_at_checked(gp.pos)?;
                    let mut t_gp = 0.0;
                    for k in 0..gp.n_count {
                        t_gp += gp.n[k] * node_temp_k[facet.nodes[k]];
                    }
                    q_conv += hv * (tv - t_gp) * gp.da;
                }
            }
            conv_patch_heat_in.insert(pname.clone(), q_conv);
        }
    }

    let mut patch_heat_flows = Vec::with_capacity(mesh.patches.len());
    let mut sum_patch_heat_in = 0.0_f64;
    let mut total_heat_in_w = total_heat_gen_w.max(0.0);
    let mut total_heat_out_w = (-total_heat_gen_w).max(0.0);

    for mp in &mesh.patches {
        let mut pmin = f64::INFINITY;
        let mut pmax = f64::NEG_INFINITY;
        let mut psum = 0.0_f64;
        for &ni in &mp.node_indices {
            let t = node_temp_k[ni];
            pmin = pmin.min(t);
            pmax = pmax.max(t);
            psum += t;
        }
        let avg_temp_k = if mp.node_indices.is_empty() {
            0.0
        } else {
            psum / (mp.node_indices.len() as f64)
        };
        if mp.node_indices.is_empty() {
            pmin = 0.0;
            pmax = 0.0;
        }

        let heat_in_w = dirichlet_patch_heat_in.get(&mp.name).copied().unwrap_or(0.0)
            + flux_patch_heat_in.get(&mp.name).copied().unwrap_or(0.0)
            + conv_patch_heat_in.get(&mp.name).copied().unwrap_or(0.0);

        sum_patch_heat_in += heat_in_w;
        if heat_in_w >= 0.0 {
            total_heat_in_w += heat_in_w;
        } else {
            total_heat_out_w += -heat_in_w;
        }
        patch_heat_flows.push(PatchHeatFlow {
            patch_name: mp.name.clone(),
            heat_in_w,
            avg_temp_k,
            min_temp_k: pmin,
            max_temp_k: pmax,
        });
    }

    let heat_balance_error_w = sum_patch_heat_in + total_heat_gen_w;
    let scale = total_heat_in_w.max(total_heat_out_w).max(1e-12);
    let heat_balance_rel_err = heat_balance_error_w.abs() / scale;

    // Recover element volume-averaged temperature & heat flux, and nodal heat flux q = -k * grad(T).
    let gp_list = volume_gauss_points(mesh.kind, false);
    let node_nats = element_node_nat_coords(mesh.kind);
    let mut element_temp_k = Vec::with_capacity(mesh.n_elements());
    let mut element_heat_flux_w_m2 = Vec::with_capacity(mesh.n_elements());
    let mut node_flux_acc = vec![[0.0_f64; 3]; n_nodes];
    let mut node_flux_cnt = vec![0usize; n_nodes];

    let mut coords = [[0.0_f64; 3]; 20];
    let mut t_elem = [0.0_f64; 20];
    let mut n_buf = [0.0_f64; 20];
    let mut dn_nat = [[0.0_f64; 3]; 20];
    let mut dn_phys = [[0.0_f64; 3]; 20];

    for elem in &mesh.elements {
        let n_cnt = elem.len();
        for (k, &ni) in elem.iter().enumerate() {
            coords[k] = mesh.nodes[ni];
            t_elem[k] = node_temp_k[ni];
        }
        let mut e_t = 0.0_f64;
        let mut e_q = [0.0_f64; 3];
        let mut e_vol = 0.0_f64;
        for &(nat, w) in &gp_list {
            eval_element_basis(mesh.kind, nat, &mut n_buf, &mut dn_nat);
            let det_j = compute_physical_grads(&coords[..n_cnt], &dn_nat[..n_cnt], &mut dn_phys)?;
            let dv = w * det_j;
            let mut t_gp = 0.0;
            let mut grad_t = [0.0; 3];
            for a in 0..n_cnt {
                t_gp += n_buf[a] * t_elem[a];
                grad_t = add3(grad_t, scale3(dn_phys[a], t_elem[a]));
            }
            e_t += t_gp * dv;
            e_q = add3(e_q, scale3(grad_t, -k_cond * dv));
            e_vol += dv;
        }
        if e_vol > 0.0 {
            e_t /= e_vol;
            e_q = scale3(e_q, 1.0 / e_vol);
        }
        element_temp_k.push(e_t);
        element_heat_flux_w_m2.push(e_q);

        for (a, &nat) in node_nats.iter().enumerate().take(n_cnt) {
            eval_element_basis(mesh.kind, nat, &mut n_buf, &mut dn_nat);
            let _ = compute_physical_grads(&coords[..n_cnt], &dn_nat[..n_cnt], &mut dn_phys)?;
            let mut grad_t = [0.0; 3];
            for b in 0..n_cnt {
                grad_t = add3(grad_t, scale3(dn_phys[b], t_elem[b]));
            }
            let ni = elem[a];
            node_flux_acc[ni] = add3(node_flux_acc[ni], scale3(grad_t, -k_cond));
            node_flux_cnt[ni] += 1;
        }
    }

    let node_heat_flux_w_m2: Vec<[f64; 3]> = (0..n_nodes)
        .map(|ni| {
            if node_flux_cnt[ni] > 0 {
                scale3(node_flux_acc[ni], 1.0 / (node_flux_cnt[ni] as f64))
            } else {
                [0.0; 3]
            }
        })
        .collect();

    let linear_solve = LinearSolveReport {
        backend: LinearBackendUsed::ScalarSgsPcg,
        n_dofs: n_nodes,
        n_free_dofs: n_free,
        nnz: k_ff.nnz(),
        profile_nnz: 0,
        bandwidth_before: k_ff.half_bandwidth(),
        bandwidth_after: 0,
        factorization_count: 0,
        iterations: iters,
        relative_residual: rel_res,
        factor_time_ms: 0.0,
        solve_time_ms,
    };

    Ok(ThermalFieldResult {
        node_temp_k,
        node_heat_flux_w_m2,
        element_temp_k,
        element_heat_flux_w_m2,
        min_temp_k,
        max_temp_k,
        total_heat_gen_w,
        total_heat_in_w,
        total_heat_out_w,
        heat_balance_error_w,
        heat_balance_rel_err,
        patch_heat_flows,
        linear_solve,
    })
}

// ============================================================================
// Stress, Strain, Reactions & Engineering Diagnostics Recovery
// ============================================================================

#[inline]
fn eval_strain_stress(
    dn_phys: &[[f64; 3]],
    u_elem: &[[f64; 3]],
    lam: f64,
    g: f64,
    eps_th: f64,
) -> ([f64; 6], [f64; 6]) {
    let mut exx = 0.0;
    let mut eyy = 0.0;
    let mut ezz = 0.0;
    let mut gxy = 0.0;
    let mut gyz = 0.0;
    let mut gzx = 0.0;
    for (grad, u) in dn_phys.iter().zip(u_elem.iter()) {
        exx += grad[0] * u[0];
        eyy += grad[1] * u[1];
        ezz += grad[2] * u[2];
        gxy += grad[1] * u[0] + grad[0] * u[1];
        gyz += grad[2] * u[1] + grad[1] * u[2];
        gzx += grad[2] * u[0] + grad[0] * u[2];
    }
    let strain = [exx, eyy, ezz, gxy, gyz, gzx];
    let em_xx = exx - eps_th;
    let em_yy = eyy - eps_th;
    let em_zz = ezz - eps_th;
    let tr = em_xx + em_yy + em_zz;
    let two_g = 2.0 * g;
    let stress = [
        lam * tr + two_g * em_xx,
        lam * tr + two_g * em_yy,
        lam * tr + two_g * em_zz,
        g * gxy,
        g * gyz,
        g * gzx,
    ];
    (strain, stress)
}

#[inline]
fn interlayer_equiv_stress(s: [f64; 6], axis: usize) -> f64 {
    // Normal stress perpendicular to layer plane + shear stresses on layer plane:
    // sqrt(sigma_nn^2 + 3 * (tau_n1^2 + tau_n2^2))
    let (snn, t1, t2) = match axis {
        0 => (s[0], s[3], s[5]),
        1 => (s[1], s[3], s[4]),
        _ => (s[2], s[4], s[5]),
    };
    (snn * snn + 3.0 * (t1 * t1 + t2 * t2)).sqrt()
}

fn volume_weighted_quantile(samples: &mut [(f64, f64)], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_vol: f64 = samples.iter().map(|(_, v)| *v).sum();
    if total_vol <= 0.0 {
        return samples.last().map(|(s, _)| *s).unwrap_or(0.0);
    }
    let target = q.clamp(0.0, 1.0) * total_vol;
    let mut acc = 0.0_f64;
    for &(val, vol) in samples.iter() {
        acc += vol;
        if acc >= target {
            return val;
        }
    }
    samples.last().map(|(s, _)| *s).unwrap_or(0.0)
}

struct PostprocessInput<'a> {
    k_global: &'a SparseSymMatrix,
    constraints: &'a CompiledConstraints,
    u_global: &'a [f64],
    f_total_global: &'a [f64],
    total_external_force_n: [f64; 3],
    node_temp_k: Option<&'a [f64]>,
    t_ref: f64,
}

fn postprocess_structural(
    spec: &CaseSpec,
    mesh: &ElementMesh,
    input: PostprocessInput<'_>,
    lc_name: &str,
    linear_solve: LinearSolveReport,
) -> Result<(StructuralFieldResult, Vec<DiagnosticWarning>)> {
    let PostprocessInput {
        k_global,
        constraints,
        u_global,
        f_total_global,
        total_external_force_n,
        node_temp_k,
        t_ref,
    } = input;
    let n_nodes = mesh.n_nodes();
    let n_elems = mesh.n_elements();
    let mat = &spec.material;
    let lam = mat.lame_lambda();
    let g = mat.shear_modulus();
    let alpha = mat.thermal_expansion;

    let mut node_disp_m = Vec::with_capacity(n_nodes);
    let mut node_disp_mag_m = Vec::with_capacity(n_nodes);
    let mut max_disp_m = 0.0_f64;
    let mut max_disp_node = 0usize;
    for ni in 0..n_nodes {
        let u = [u_global[3 * ni], u_global[3 * ni + 1], u_global[3 * ni + 2]];
        let mag = norm3(u);
        if mag > max_disp_m {
            max_disp_m = mag;
            max_disp_node = ni;
        }
        node_disp_m.push(u);
        node_disp_mag_m.push(mag);
    }

    // Reactions: R = K_global * u_global - f_total_global
    let mut ku = vec![0.0_f64; n_nodes * 3];
    k_global.matvec(u_global, &mut ku);
    let mut total_reaction_force_n = [0.0_f64; 3];
    let mut patch_react_force: std::collections::BTreeMap<&str, [f64; 3]> =
        constraints
            .constrained_patch_names
            .iter()
            .map(|n| (n.as_str(), [0.0; 3]))
            .collect();
    let mut patch_react_moment: std::collections::BTreeMap<&str, [f64; 3]> =
        constraints
            .constrained_patch_names
            .iter()
            .map(|n| (n.as_str(), [0.0; 3]))
            .collect();

    for (ni, frame) in constraints.frames.iter().enumerate() {
        if frame.raw_constraints.is_empty() {
            continue;
        }
        let ri = [
            ku[3 * ni] - f_total_global[3 * ni],
            ku[3 * ni + 1] - f_total_global[3 * ni + 1],
            ku[3 * ni + 2] - f_total_global[3 * ni + 2],
        ];
        total_reaction_force_n = add3(total_reaction_force_n, ri);

        // Attribute reaction force components cleanly to each constraining patch on this node.
        let pos = mesh.nodes[ni];
        if !frame.is_rotated {
            for axis in 0..3 {
                if !frame.fixed[axis] {
                    continue;
                }
                let contributors: Vec<&str> = frame
                    .raw_constraints
                    .iter()
                    .filter(|c| c.dir[axis].abs() >= 1.0 - 1e-10)
                    .map(|c| c.patch_name.as_str())
                    .collect();
                if !contributors.is_empty() {
                    let share = ri[axis] / (contributors.len() as f64);
                    let mut f_part = [0.0; 3];
                    f_part[axis] = share;
                    let m_part = cross3(pos, f_part);
                    for pname in contributors {
                        if let Some(pf) = patch_react_force.get_mut(pname) {
                            *pf = add3(*pf, f_part);
                        }
                        if let Some(pm) = patch_react_moment.get_mut(pname) {
                            *pm = add3(*pm, m_part);
                        }
                    }
                }
            }
        } else {
            // Split reaction across unique constraining patches on oblique-roller node.
            let mut uniq: Vec<&str> = frame
                .raw_constraints
                .iter()
                .map(|c| c.patch_name.as_str())
                .collect();
            uniq.sort_unstable();
            uniq.dedup();
            let inv = 1.0 / (uniq.len().max(1) as f64);
            let f_part = scale3(ri, inv);
            let m_part = cross3(pos, f_part);
            for pname in uniq {
                if let Some(pf) = patch_react_force.get_mut(pname) {
                    *pf = add3(*pf, f_part);
                }
                if let Some(pm) = patch_react_moment.get_mut(pname) {
                    *pm = add3(*pm, m_part);
                }
            }
        }
    }

    let force_balance_residual_n = norm3(add3(total_external_force_n, total_reaction_force_n));
    let patch_reactions: Vec<PatchReaction> = constraints
        .constrained_patch_names
        .iter()
        .map(|name| PatchReaction {
            patch_name: name.clone(),
            force_n: patch_react_force[name.as_str()],
            moment_nm: patch_react_moment[name.as_str()],
        })
        .collect();

    // Gauss-point integration for volume-weighted p99 von Mises, element average stress, and strain energy,
    // plus nodal evaluation averaged across incident elements (matching CalculiX nodal stress recovery).
    let gp_list = volume_gauss_points(mesh.kind, false);
    let node_nats = element_node_nat_coords(mesh.kind);

    let mut gp_vm_samples: Vec<(f64, f64)> = Vec::with_capacity(n_elems * gp_list.len());
    let mut element_stress_pa = Vec::with_capacity(n_elems);
    let mut element_von_mises_pa = Vec::with_capacity(n_elems);
    let mut node_stress_acc = vec![[0.0_f64; 6]; n_nodes];
    let mut node_strain_acc = vec![[0.0_f64; 6]; n_nodes];
    let mut node_count = vec![0usize; n_nodes];
    let is_fdm = mat.is_fdm || mat.yield_strength_z.is_some();
    let print_axis_idx = mat.print_axis.axis_index();
    let mut strain_energy_j = 0.0_f64;
    let mut max_gp_vm = 0.0_f64;
    let mut max_elem_nodal_vm = 0.0_f64;
    let mut max_elem_nodal_vm_node = 0usize;
    let mut max_interlayer = 0.0_f64;

    let mut coords = [[0.0_f64; 3]; 20];
    let mut u_elem = [[0.0_f64; 3]; 20];
    let mut t_elem = [t_ref; 20];
    let mut n_buf = [0.0_f64; 20];
    let mut dn_nat = [[0.0_f64; 3]; 20];
    let mut dn_phys = [[0.0_f64; 3]; 20];

    for elem in &mesh.elements {
        let n_cnt = elem.len();
        for (k, &ni) in elem.iter().enumerate() {
            coords[k] = mesh.nodes[ni];
            u_elem[k] = node_disp_m[ni];
            t_elem[k] = node_temp_k.map(|t| t[ni]).unwrap_or(t_ref);
        }

        // 1. Gauss-point stress, p99 samples, strain energy, element volume-averaged stress.
        let mut e_stress = [0.0_f64; 6];
        let mut e_vol = 0.0_f64;
        for &(nat, w) in &gp_list {
            eval_element_basis(mesh.kind, nat, &mut n_buf, &mut dn_nat);
            let det_j = compute_physical_grads(&coords[..n_cnt], &dn_nat[..n_cnt], &mut dn_phys)?;
            let dv = w * det_j;
            let mut t_gp = 0.0;
            for k in 0..n_cnt {
                t_gp += n_buf[k] * t_elem[k];
            }
            let eps_th = alpha * (t_gp - t_ref);
            let (strain, stress) =
                eval_strain_stress(&dn_phys[..n_cnt], &u_elem[..n_cnt], lam, g, eps_th);
            let vm = von_mises_stress(stress);
            gp_vm_samples.push((vm, dv));
            max_gp_vm = max_gp_vm.max(vm);
            if is_fdm {
                max_interlayer =
                    max_interlayer.max(interlayer_equiv_stress(stress, print_axis_idx));
            }

            // Elastic strain energy: 0.5 * (eps - eps_th)^T * sigma * dV
            let se = (strain[0] - eps_th) * stress[0]
                + (strain[1] - eps_th) * stress[1]
                + (strain[2] - eps_th) * stress[2]
                + strain[3] * stress[3]
                + strain[4] * stress[4]
                + strain[5] * stress[5];
            strain_energy_j += 0.5 * se * dv;

            for c in 0..6 {
                e_stress[c] += stress[c] * dv;
            }
            e_vol += dv;
        }
        if e_vol > 0.0 {
            for c in &mut e_stress {
                *c /= e_vol;
            }
        }
        element_von_mises_pa.push(von_mises_stress(e_stress));
        element_stress_pa.push(e_stress);

        // 2. Nodal stress/strain recovery at local element nodes averaged across incident elements.
        for (a, &nat) in node_nats.iter().enumerate().take(n_cnt) {
            eval_element_basis(mesh.kind, nat, &mut n_buf, &mut dn_nat);
            let det_j = compute_physical_grads(&coords[..n_cnt], &dn_nat[..n_cnt], &mut dn_phys)?;
            let _ = det_j;
            let eps_th = alpha * (t_elem[a] - t_ref);
            let (strain, stress) =
                eval_strain_stress(&dn_phys[..n_cnt], &u_elem[..n_cnt], lam, g, eps_th);
            let ni = elem[a];
            let evm = von_mises_stress(stress);
            if evm > max_elem_nodal_vm {
                max_elem_nodal_vm = evm;
                max_elem_nodal_vm_node = ni;
            }
            if is_fdm {
                max_interlayer = max_interlayer.max(interlayer_equiv_stress(stress, print_axis_idx));
            }
            for c in 0..6 {
                node_stress_acc[ni][c] += stress[c];
                node_strain_acc[ni][c] += strain[c];
            }
            node_count[ni] += 1;
        }
    }

    let mut node_stress_pa = Vec::with_capacity(n_nodes);
    let mut node_strain = Vec::with_capacity(n_nodes);
    let mut node_von_mises_pa = Vec::with_capacity(n_nodes);
    let mut node_principal_stress_pa = Vec::with_capacity(n_nodes);
    let mut node_principal_strain = Vec::with_capacity(n_nodes);

    let mut max_nodal_vm = 0.0_f64;
    let mut max_von_mises_node = 0usize;
    let mut max_principal_stress_pa = f64::NEG_INFINITY;
    let mut min_principal_stress_pa = f64::INFINITY;
    let mut max_principal_strain = 0.0_f64;

    for ni in 0..n_nodes {
        let inv = if node_count[ni] > 0 {
            1.0 / (node_count[ni] as f64)
        } else {
            0.0
        };
        let mut s = [0.0; 6];
        let mut e = [0.0; 6];
        for c in 0..6 {
            s[c] = node_stress_acc[ni][c] * inv;
            e[c] = node_strain_acc[ni][c] * inv;
        }
        let vm = von_mises_stress(s);
        if vm > max_nodal_vm {
            max_nodal_vm = vm;
            max_von_mises_node = ni;
        }
        if is_fdm {
            max_interlayer = max_interlayer.max(interlayer_equiv_stress(s, print_axis_idx));
        }
        let ps = principal_stresses(s);
        let pe = principal_strains(e);
        max_principal_stress_pa = max_principal_stress_pa.max(ps[0]);
        min_principal_stress_pa = min_principal_stress_pa.min(ps[2]);
        max_principal_strain = max_principal_strain
            .max(pe[0].abs())
            .max(pe[1].abs())
            .max(pe[2].abs());

        node_stress_pa.push(s);
        node_strain.push(e);
        node_von_mises_pa.push(vm);
        node_principal_stress_pa.push(ps);
        node_principal_strain.push(pe);
    }

    if n_nodes == 0 {
        max_principal_stress_pa = 0.0;
        min_principal_stress_pa = 0.0;
    }

    let max_von_mises_pa = max_elem_nodal_vm.max(max_nodal_vm).max(max_gp_vm);
    if max_elem_nodal_vm > max_nodal_vm {
        max_von_mises_node = max_elem_nodal_vm_node;
    }
    let p99_von_mises_pa = volume_weighted_quantile(&mut gp_vm_samples, 0.99);
    let singularity_ratio = if p99_von_mises_pa > 1e-12 {
        max_von_mises_pa / p99_von_mises_pa
    } else {
        1.0
    };

    const MAX_FINITE_SF: f64 = 1.0e6;
    let safety_factor_xy = if max_von_mises_pa > 1e-12 {
        (mat.yield_strength_xy / max_von_mises_pa).min(MAX_FINITE_SF)
    } else {
        MAX_FINITE_SF
    };
    let (max_interlayer_stress_pa, safety_factor_z, min_safety_factor) = if is_fdm {
        let yz = mat.effective_yield_z();
        let sf_z = if max_interlayer > 1e-12 {
            (yz / max_interlayer).min(MAX_FINITE_SF)
        } else {
            MAX_FINITE_SF
        };
        (Some(max_interlayer), Some(sf_z), safety_factor_xy.min(sf_z))
    } else {
        (None, None, safety_factor_xy)
    };

    let warnings = collect_structural_warnings(
        spec,
        lc_name,
        StructuralDiagnosticMetrics {
            max_vm: max_von_mises_pa,
            p99_vm: p99_von_mises_pa,
            singularity_ratio,
            max_principal_strain,
            sf_xy: safety_factor_xy,
            sf_z: safety_factor_z,
            max_interlayer: max_interlayer_stress_pa,
        },
    );

    let result = StructuralFieldResult {
        node_disp_m,
        node_disp_mag_m,
        node_stress_pa,
        node_strain,
        node_von_mises_pa,
        node_principal_stress_pa,
        node_principal_strain,
        element_stress_pa,
        element_von_mises_pa,
        max_disp_m,
        max_disp_node,
        max_von_mises_pa,
        max_von_mises_node,
        p99_von_mises_pa,
        singularity_ratio,
        max_principal_stress_pa,
        min_principal_stress_pa,
        max_principal_strain,
        max_interlayer_stress_pa,
        safety_factor_xy,
        safety_factor_z,
        min_safety_factor,
        strain_energy_j,
        total_external_force_n,
        total_reaction_force_n,
        force_balance_residual_n,
        patch_reactions,
        linear_solve,
    };
    Ok((result, warnings))
}

struct StructuralDiagnosticMetrics {
    max_vm: f64,
    p99_vm: f64,
    singularity_ratio: f64,
    max_principal_strain: f64,
    sf_xy: f64,
    sf_z: Option<f64>,
    max_interlayer: Option<f64>,
}

fn collect_structural_warnings(
    spec: &CaseSpec,
    lc_name: &str,
    metrics: StructuralDiagnosticMetrics,
) -> Vec<DiagnosticWarning> {
    let StructuralDiagnosticMetrics {
        max_vm,
        p99_vm,
        singularity_ratio,
        max_principal_strain,
        sf_xy,
        sf_z,
        max_interlayer,
    } = metrics;
    let mut warnings = Vec::new();
    let mat = &spec.material;

    if p99_vm > 1e-12 && singularity_ratio > spec.solver.singularity_ratio_threshold {
        warnings.push(DiagnosticWarning {
            kind: DiagnosticKind::StressSingularity,
            load_case: Some(lc_name.to_string()),
            message: format!(
                "localized stress spike detected: max_vm / p99_vm = {singularity_ratio:.2} (max_vm = {:.2} MPa, p99_vm = {:.2} MPa, threshold = {:.2})",
                max_vm * 1e-6,
                p99_vm * 1e-6,
                spec.solver.singularity_ratio_threshold
            ),
            recommendation: "add a fillet on sharp re-entrant corners via `| bevel(...)` and re-run GCI on `p99_vm` or `max_disp`"
                .to_string(),
        });
    }

    if mat.is_fdm || mat.yield_strength_z.is_some() {
        let sf_z_val = sf_z.unwrap_or(sf_xy);
        warnings.push(DiagnosticWarning {
            kind: DiagnosticKind::FdmAnisotropy,
            load_case: Some(lc_name.to_string()),
            message: format!(
                "FDM anisotropic polymer '{}' along print_axis='{}': SF_xy={sf_xy:.2} (yield_xy={:.1} MPa), interlayer SF_z={sf_z_val:.2} (yield_z={:.1} MPa), governing min_SF={:.2}",
                mat.name,
                mat.print_axis.as_str(),
                mat.yield_strength_xy * 1e-6,
                mat.effective_yield_z() * 1e-6,
                sf_xy.min(sf_z_val)
            ),
            recommendation: "isotropic Screening Solver stiffness approximates printed raster stiffness; orient primary tensile stress in-plane (perpendicular to print_axis) and physically test critical FDM parts"
                .to_string(),
        });
    }

    let xy_yield_exceeded = max_vm > mat.yield_strength_xy * spec.solver.yield_warning_ratio;
    let interlayer_yield_exceeded = max_interlayer
        .is_some_and(|s| s > mat.effective_yield_z() * spec.solver.yield_warning_ratio);
    if xy_yield_exceeded || interlayer_yield_exceeded {
        let message = match (xy_yield_exceeded, interlayer_yield_exceeded) {
            (true, true) => {
                let il_mpa = max_interlayer.unwrap_or(max_vm) * 1e-6;
                format!(
                    "peak von Mises stress ({:.2} MPa) exceeds in-plane yield limit ({:.2} MPa) and interlayer stress ({il_mpa:.2} MPa along print_axis='{}') exceeds yield_z ({:.2} MPa); linear small-strain elasticity is no longer valid beyond yield",
                    max_vm * 1e-6,
                    mat.yield_strength_xy * 1e-6,
                    mat.print_axis.as_str(),
                    mat.effective_yield_z() * 1e-6,
                )
            }
            (false, true) => {
                let il_mpa = max_interlayer.unwrap_or(0.0) * 1e-6;
                let sf_z_val = sf_z.unwrap_or(0.0);
                format!(
                    "peak FDM interlayer stress ({il_mpa:.2} MPa along print_axis='{}') exceeds interlayer yield_z limit ({:.2} MPa, SF_z={sf_z_val:.2}; in-plane SF_xy={sf_xy:.2}); linear small-strain elasticity is no longer valid beyond interlayer delamination/yield",
                    mat.print_axis.as_str(),
                    mat.effective_yield_z() * 1e-6,
                )
            }
            (true, false) => format!(
                "peak stress ({:.2} MPa) exceeds linear-elastic yield limit ({:.2} MPa); linear small-strain elasticity is no longer valid beyond yield",
                max_vm * 1e-6,
                mat.yield_strength_xy * 1e-6
            ),
            (false, false) => unreachable!(),
        };
        let recommendation = if !xy_yield_exceeded && interlayer_yield_exceeded {
            "re-orient print_axis so primary tension runs in-plane, thicken high-stress layers, or verify failure in the CalculiX Reference Solver".to_string()
        } else {
            "verify elastoplastic yielding in the CalculiX Reference Solver (`*PLASTIC`) or thicken high-stress sections".to_string()
        };
        warnings.push(DiagnosticWarning {
            kind: DiagnosticKind::YieldExceeded,
            load_case: Some(lc_name.to_string()),
            message,
            recommendation,
        });
    }

    if max_principal_strain > spec.solver.large_strain_warning {
        warnings.push(DiagnosticWarning {
            kind: DiagnosticKind::LargeStrain,
            load_case: Some(lc_name.to_string()),
            message: format!(
                "maximum principal strain ({:.2}%) exceeds {:.2}% small-strain threshold; geometric nonlinearity is significant",
                max_principal_strain * 100.0,
                spec.solver.large_strain_warning * 100.0
            ),
            recommendation: "re-run with geometric nonlinearity (`*STEP, NLGEOM`) in the CalculiX Reference Solver"
                .to_string(),
        });
    }

    warnings
}

// ============================================================================
// Public Solver Entrypoints & Gauss-Point MMS Sampler
// ============================================================================

/// Evaluate exact Gauss-point displacements, stresses, strains, temperatures, and heat fluxes.
pub fn sample_gauss_points(
    mesh: &ElementMesh,
    material: &MaterialSpec,
    disp: Option<&[[f64; 3]]>,
    temp_k: Option<&[f64]>,
    t_ref: f64,
) -> Vec<GaussPointSample> {
    let gp_list = volume_gauss_points(mesh.kind, false);
    let lam = material.lame_lambda();
    let g = material.shear_modulus();
    let alpha = material.thermal_expansion;
    let k_cond = material.thermal_conductivity;

    let mut samples = Vec::with_capacity(mesh.n_elements() * gp_list.len());
    let mut coords = [[0.0_f64; 3]; 20];
    let mut u_elem = [[0.0_f64; 3]; 20];
    let mut t_elem = [t_ref; 20];
    let mut n_buf = [0.0_f64; 20];
    let mut dn_nat = [[0.0_f64; 3]; 20];
    let mut dn_phys = [[0.0_f64; 3]; 20];

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let n_cnt = elem.len();
        for (k, &ni) in elem.iter().enumerate() {
            coords[k] = mesh.nodes[ni];
            u_elem[k] = disp.map(|d| d[ni]).unwrap_or([0.0; 3]);
            t_elem[k] = temp_k.map(|t| t[ni]).unwrap_or(t_ref);
        }
        for &(nat, w) in &gp_list {
            eval_element_basis(mesh.kind, nat, &mut n_buf, &mut dn_nat);
            let Ok(det_j) = compute_physical_grads(&coords[..n_cnt], &dn_nat[..n_cnt], &mut dn_phys)
            else {
                continue;
            };
            let mut pos = [0.0; 3];
            let mut u_gp = [0.0; 3];
            let mut t_gp = 0.0;
            let mut grad_t = [0.0; 3];
            for a in 0..n_cnt {
                pos = add3(pos, scale3(coords[a], n_buf[a]));
                u_gp = add3(u_gp, scale3(u_elem[a], n_buf[a]));
                t_gp += n_buf[a] * t_elem[a];
                grad_t = add3(grad_t, scale3(dn_phys[a], t_elem[a]));
            }
            let eps_th = if temp_k.is_some() {
                alpha * (t_gp - t_ref)
            } else {
                0.0
            };
            let (strain, stress) = if disp.is_some() {
                eval_strain_stress(&dn_phys[..n_cnt], &u_elem[..n_cnt], lam, g, eps_th)
            } else {
                ([0.0; 6], [0.0; 6])
            };
            samples.push(GaussPointSample {
                element: ei,
                pos,
                weight_vol: w * det_j,
                disp: u_gp,
                stress,
                strain,
                temp_k: temp_k.map(|_| t_gp),
                heat_flux: temp_k.map(|_| scale3(grad_t, -k_cond)),
            });
        }
    }
    samples
}

/// End-to-end entrypoint: bind `Boundary Patches`, generate quality-gated `Element Mesh`, and solve.
pub fn solve_case(
    spec: &CaseSpec,
    base_dir: Option<&Path>,
) -> Result<(ElementMesh, ElementQualityReport, FeaSolveResult)> {
    spec.validate()?;
    let surface = bind_case_surface(spec, base_dir)?;
    match generate_element_mesh(&surface, &spec.mesh)? {
        MeshOutcome::Ready { mesh, quality } => {
            let mut result = solve_case_on_mesh(spec, &mesh)?;
            // Forward through-thickness and mesh quality warnings cleanly.
            for w in &quality.warnings {
                let kind = if w.to_ascii_lowercase().contains("through-thickness")
                    || w.to_ascii_lowercase().contains("thickness")
                {
                    DiagnosticKind::ThroughThickness
                } else {
                    DiagnosticKind::MeshQuality
                };
                result.warnings.push(DiagnosticWarning {
                    kind,
                    load_case: None,
                    message: w.clone(),
                    recommendation:
                        "refine mesh.target_edge_length so thin walls contain at least 2 elements across thickness"
                            .to_string(),
                });
            }
            Ok((mesh, quality, result))
        }
        MeshOutcome::Fallback { reason, .. } => Err(FeaError::MeshQuality(format!(
            "Element Mesh quality gate failed (STL + Gmsh .geo fallback required): {reason}"
        ))),
    }
}

/// Solve a validated `CaseSpec` on an existing `ElementMesh`.
pub fn solve_case_on_mesh(spec: &CaseSpec, mesh: &ElementMesh) -> Result<FeaSolveResult> {
    solve_case_on_mesh_with_callbacks(spec, mesh, None)
}

/// Solve a validated `CaseSpec` on an existing `ElementMesh` with optional MMS/custom source hooks.
pub fn solve_case_on_mesh_with_callbacks(
    spec: &CaseSpec,
    mesh: &ElementMesh,
    callbacks: Option<&SourceCallbacks<'_>>,
) -> Result<FeaSolveResult> {
    let t_total = Instant::now();
    spec.validate()?;
    mesh.validate()?;

    let n_nodes = mesh.n_nodes();
    let n_dofs_structural = mesh.n_dofs_structural();
    let t_ref = spec.effective_t_ref();

    let need_structural = matches!(spec.mode, AnalysisMode::Structural | AnalysisMode::ThermoElastic);
    let need_thermal_matrix = matches!(spec.mode, AnalysisMode::Thermal)
        || (matches!(spec.mode, AnalysisMode::ThermoElastic)
            && spec.load_cases.iter().any(|lc| {
                lc.delta_t.is_none()
                    && spec.thermal.delta_t.is_none()
                    && lc.prescribed_temperature.is_none()
                    && spec.thermal.prescribed_temperature.is_none()
            }));

    // Assemble base thermal conduction matrix ONCE if any Load Case solves the thermal PDE.
    let k_cond_base = if need_thermal_matrix {
        Some(assemble_thermal_conduction_matrix(
            mesh,
            spec.material.thermal_conductivity,
        )?)
    } else {
        None
    };

    // Assemble & factorize structural stiffness ONCE across all Load Cases.
    struct StructuralState {
        constraints: CompiledConstraints,
        k_global: SparseSymMatrix,
        k_ff: SparseSymMatrix,
        k_fc_uc: Vec<f64>,
        backend: LinearBackendUsed,
        factorized: Option<FactorizedSystem>,
    }

    let struct_state = if need_structural {
        let constraints = compile_mechanical_constraints(spec, mesh, callbacks)?;
        let k_global = assemble_global_stiffness(mesh, &spec.material)?;
        let (k_ff, k_fc_uc) = build_reduced_system(&k_global, &constraints);

        let (backend, factorized) = if constraints.n_free == 0 {
            (LinearBackendUsed::DirectLdlt, None)
        } else {
            match spec.solver.linear_solver {
                LinearSolverMode::DirectLdlt => {
                    let fact = FactorizedSystem::factorize_ldlt(&k_ff)?;
                    (LinearBackendUsed::DirectLdlt, Some(fact))
                }
                LinearSolverMode::BlockPcg => (LinearBackendUsed::BlockSsorPcg, None),
                LinearSolverMode::Auto => {
                    if constraints.n_free <= spec.solver.direct_dof_limit {
                        let t_fac = Instant::now();
                        let (perm, bw_before, _bw_after, profile_nnz) = preview_rcm_skyline(&k_ff);
                        if profile_nnz <= AUTO_MAX_SKYLINE_ENTRIES {
                            let fact = FactorizedSystem::factorize_ldlt_with_perm(
                                &k_ff, perm, bw_before, t_fac,
                            )?;
                            (LinearBackendUsed::DirectLdlt, Some(fact))
                        } else {
                            (LinearBackendUsed::BlockSsorPcg, None)
                        }
                    } else {
                        (LinearBackendUsed::BlockSsorPcg, None)
                    }
                }
            }
        };

        Some(StructuralState {
            constraints,
            k_global,
            k_ff,
            k_fc_uc,
            backend,
            factorized,
        })
    } else {
        None
    };

    let structural_factorization_count = struct_state
        .as_ref()
        .map(|s| usize::from(s.factorized.is_some()))
        .unwrap_or(0);
    let structural_backend = struct_state.as_ref().map(|s| s.backend);

    let mut load_case_results = Vec::with_capacity(spec.load_cases.len());
    let mut all_warnings = Vec::new();
    let mut prescribed_temp_range: Option<(f64, f64)> = None;

    for lc in &spec.load_cases {
        // 1. Thermal stage (steady-state PDE solve or prescribed delta_t / T field).
        let (thermal_res, coupled_node_temp): (Option<ThermalFieldResult>, Option<Vec<f64>>) =
            match spec.mode {
                AnalysisMode::Structural => (None, None),
                AnalysisMode::Thermal => {
                    let k_base = k_cond_base.as_ref().ok_or_else(|| {
                        FeaError::Solver("thermal conductivity matrix not assembled".into())
                    })?;
                    let th = solve_thermal_load_case(spec, mesh, k_base, lc, callbacks)?;
                    (Some(th), None)
                }
                AnalysisMode::ThermoElastic => {
                    if let Some(prescribed_t) =
                        eval_prescribed_temperature_field(spec, mesh, lc, t_ref)?
                    {
                        for &t in &prescribed_t {
                            prescribed_temp_range = Some(match prescribed_temp_range {
                                Some((lo, hi)) => (lo.min(t), hi.max(t)),
                                None => (t, t),
                            });
                        }
                        (None, Some(prescribed_t))
                    } else {
                        let k_base = k_cond_base.as_ref().ok_or_else(|| {
                            FeaError::Solver("thermal conductivity matrix not assembled".into())
                        })?;
                        let th = solve_thermal_load_case(spec, mesh, k_base, lc, callbacks)?;
                        let temps = th.node_temp_k.clone();
                        (Some(th), Some(temps))
                    }
                }
            };

        // 2. Structural stage (reusing single factorization across all Load Cases).
        let (structural_res, lc_warnings) = if let Some(ref ss) = struct_state {
            let (mut f_total, total_ext) =
                assemble_mechanical_loads(mesh, &spec.material, lc, callbacks)?;
            if let Some(ref temps) = coupled_node_temp {
                let f_th = assemble_thermal_equivalent_load(mesh, &spec.material, temps, t_ref)?;
                for (ft, &fv) in f_total.iter_mut().zip(&f_th) {
                    *ft += fv;
                }
            }

            let rhs_free = build_reduced_rhs(&f_total, &ss.constraints, &ss.k_fc_uc);

            let t_solve = Instant::now();
            let (u_free, iters, rel_res) = if ss.constraints.n_free == 0 {
                (Vec::new(), 0, 0.0)
            } else if let Some(ref fact) = ss.factorized {
                let (u_f, res) = fact.solve_with_residual(&ss.k_ff, &rhs_free)?;
                (u_f, 1, res)
            } else {
                solve_block_ssor_pcg(
                    &ss.k_ff,
                    &rhs_free,
                    &ss.constraints.block_ranges,
                    spec.solver.max_iterations,
                    spec.solver.residual_tolerance,
                )?
            };
            let solve_time_ms = t_solve.elapsed().as_secs_f64() * 1e3;

            let u_global = scatter_and_unrotate(&u_free, &ss.constraints);
            let linear_report = LinearSolveReport {
                backend: ss.backend,
                n_dofs: n_dofs_structural,
                n_free_dofs: ss.constraints.n_free,
                nnz: ss.k_ff.nnz(),
                profile_nnz: ss.factorized.as_ref().map(|f| f.profile_nnz).unwrap_or(0),
                bandwidth_before: ss
                    .factorized
                    .as_ref()
                    .map(|f| f.bandwidth_before)
                    .unwrap_or_else(|| ss.k_ff.half_bandwidth()),
                bandwidth_after: ss.factorized.as_ref().map(|f| f.bandwidth_after).unwrap_or(0),
                factorization_count: structural_factorization_count,
                iterations: iters,
                relative_residual: rel_res,
                factor_time_ms: ss.factorized.as_ref().map(|f| f.factor_time_ms).unwrap_or(0.0),
                solve_time_ms,
            };

            let (st, w) = postprocess_structural(
                spec,
                mesh,
                PostprocessInput {
                    k_global: &ss.k_global,
                    constraints: &ss.constraints,
                    u_global: &u_global,
                    f_total_global: &f_total,
                    total_external_force_n: total_ext,
                    node_temp_k: coupled_node_temp.as_deref(),
                    t_ref,
                },
                &lc.name,
                linear_report,
            )?;
            (Some(st), w)
        } else {
            (None, Vec::new())
        };

        all_warnings.extend(lc_warnings.iter().cloned());
        load_case_results.push(LoadCaseResult {
            name: lc.name.clone(),
            structural: structural_res,
            thermal: thermal_res,
            warnings: lc_warnings,
        });
    }

    let mut envelope = aggregate_envelope(&load_case_results);
    if let Some((lo, hi)) = prescribed_temp_range {
        envelope.min_temp_k = Some(envelope.min_temp_k.map_or(lo, |p| p.min(lo)));
        envelope.max_temp_k = Some(envelope.max_temp_k.map_or(hi, |p| p.max(hi)));
    }
    Ok(FeaSolveResult {
        case_name: spec.name.clone(),
        mode: spec.mode,
        element_kind: mesh.kind,
        n_nodes,
        n_elements: mesh.n_elements(),
        n_dofs_structural,
        n_dofs_thermal: mesh.n_dofs_thermal(),
        total_volume_m3: mesh.total_volume_m3,
        mass_kg: mesh.total_volume_m3 * spec.material.density,
        display_units: spec.display_units,
        structural_factorization_count,
        structural_backend,
        load_cases: load_case_results,
        envelope,
        warnings: all_warnings,
        total_solve_time_ms: t_total.elapsed().as_secs_f64() * 1e3,
    })
}

fn build_reduced_rhs(
    f_global: &[f64],
    constraints: &CompiledConstraints,
    k_fc_uc: &[f64],
) -> Vec<f64> {
    let mut rhs = vec![0.0_f64; constraints.n_free];
    for (ni, frame) in constraints.frames.iter().enumerate() {
        let fg = [f_global[3 * ni], f_global[3 * ni + 1], f_global[3 * ni + 2]];
        let fl = if frame.is_rotated {
            mat3_transpose_mul_vec(&frame.q, fg)
        } else {
            fg
        };
        for (d, &fld) in fl.iter().enumerate() {
            if let Some(fr) = constraints.free_map[3 * ni + d] {
                rhs[fr] = fld - k_fc_uc[fr];
            }
        }
    }
    rhs
}

fn scatter_and_unrotate(u_free: &[f64], constraints: &CompiledConstraints) -> Vec<f64> {
    let n_nodes = constraints.frames.len();
    let mut u_global = vec![0.0_f64; n_nodes * 3];
    for (ni, frame) in constraints.frames.iter().enumerate() {
        let mut ul = [0.0_f64; 3];
        for (d, uld) in ul.iter_mut().enumerate() {
            let gdof = 3 * ni + d;
            *uld = if let Some(fr) = constraints.free_map[gdof] {
                u_free[fr]
            } else {
                constraints.u_prescribed_local[gdof]
            };
        }
        let ug = if frame.is_rotated {
            mat3_mul_vec(&frame.q, ul)
        } else {
            ul
        };
        u_global[3 * ni] = ug[0];
        u_global[3 * ni + 1] = ug[1];
        u_global[3 * ni + 2] = ug[2];
    }
    u_global
}

fn aggregate_envelope(load_cases: &[LoadCaseResult]) -> SolveEnvelope {
    let mut governing_load_case = load_cases
        .first()
        .map(|lc| lc.name.clone())
        .unwrap_or_default();
    let mut max_disp_m = 0.0_f64;
    let mut max_von_mises_pa = 0.0_f64;
    let mut p99_von_mises_pa = 0.0_f64;
    let mut min_safety_factor = f64::INFINITY;
    let mut min_safety_factor_xy = f64::INFINITY;
    let mut min_safety_factor_z: Option<f64> = None;
    let mut max_principal_strain = 0.0_f64;
    let mut min_temp_k: Option<f64> = None;
    let mut max_temp_k: Option<f64> = None;

    for lc in load_cases {
        if let Some(ref st) = lc.structural {
            if st.min_safety_factor < min_safety_factor
                || (st.min_safety_factor == min_safety_factor
                    && st.max_von_mises_pa > max_von_mises_pa)
            {
                governing_load_case = lc.name.clone();
            }
            max_disp_m = max_disp_m.max(st.max_disp_m);
            max_von_mises_pa = max_von_mises_pa.max(st.max_von_mises_pa);
            p99_von_mises_pa = p99_von_mises_pa.max(st.p99_von_mises_pa);
            min_safety_factor = min_safety_factor.min(st.min_safety_factor);
            min_safety_factor_xy = min_safety_factor_xy.min(st.safety_factor_xy);
            if let Some(sfz) = st.safety_factor_z {
                min_safety_factor_z = Some(min_safety_factor_z.map_or(sfz, |prev| prev.min(sfz)));
            }
            max_principal_strain = max_principal_strain.max(st.max_principal_strain);
        }
        if let Some(ref th) = lc.thermal {
            min_temp_k = Some(min_temp_k.map_or(th.min_temp_k, |prev| prev.min(th.min_temp_k)));
            max_temp_k = Some(max_temp_k.map_or(th.max_temp_k, |prev| prev.max(th.max_temp_k)));
        }
    }

    if !min_safety_factor.is_finite() {
        min_safety_factor = 0.0;
        min_safety_factor_xy = 0.0;
    }

    SolveEnvelope {
        governing_load_case,
        max_disp_m,
        max_von_mises_pa,
        p99_von_mises_pa,
        min_safety_factor,
        min_safety_factor_xy,
        min_safety_factor_z,
        max_principal_strain,
        min_temp_k,
        max_temp_k,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn factorial(n: usize) -> f64 {
        (1..=n).fold(1.0, |acc, v| acc * (v as f64))
    }

    #[test]
    fn tri_gauss_7_integrates_all_degree_5_monomials_exactly() {
        let pts = tri_gauss_7();
        for a in 0..=5usize {
            for b in 0..=(5 - a) {
                let num: f64 = pts
                    .iter()
                    .map(|&([u, v], w)| w * u.powi(a as i32) * v.powi(b as i32))
                    .sum();
                let exact = factorial(a) * factorial(b) / factorial(a + b + 2);
                assert!(
                    (num - exact).abs() < 1e-14,
                    "tri_gauss_7 failed for u^{a} v^{b}: num={num:.16e}, exact={exact:.16e}"
                );
            }
        }
    }

    #[test]
    fn tet_gauss_5_rhs_integrates_all_degree_3_monomials_exactly() {
        for a in 0..=3usize {
            for b in 0..=(3 - a) {
                for c in 0..=(3 - a - b) {
                    let num: f64 = TET_GAUSS_5_RHS
                        .iter()
                        .map(|&([r, s, t], w)| {
                            w * r.powi(a as i32) * s.powi(b as i32) * t.powi(c as i32)
                        })
                        .sum();
                    let exact =
                        factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3);
                    assert!(
                        (num - exact).abs() < 1e-14,
                        "TET_GAUSS_5_RHS failed for r^{a} s^{b} t^{c}: num={num:.16e}, exact={exact:.16e}"
                    );
                }
            }
        }
    }
}
