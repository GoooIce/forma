//! Pure-Rust dual-mode sparse symmetric linear solver for `forma-fea`:
//! - George-Liu Reverse Cuthill-McKee (RCM) bandwidth/profile-reducing ordering
//! - Skyline sparse symmetric `LDL^T` direct factorization with multi-`Load Case` reuse
//! - Strict zero/non-positive pivot singularity detection (never adds silent weak springs)
//! - Variable nodal block (1×1..3×3) Block-SSOR Preconditioned Conjugate Gradient (`BlockPcg`)
//! - Scalar Symmetric Gauss-Seidel PCG wrapper (`forma_cae::sparse::solve_sgs_pcg`)

use crate::error::{FeaError, Result};
use forma_cae::sparse::{
    dot_slice, norm2_slice, solve_sgs_pcg, CsrPattern, LinearSolveConfig, LinearWorkspace,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::Instant;

/// Maximum skyline lower-triangle entry count permitted in `Auto` mode before falling back
/// to 3×3 Block-SSOR PCG (~400 MB RAM guard for pathological 3D cube graphs).
pub const AUTO_MAX_SKYLINE_ENTRIES: usize = 50_000_000;

/// Linear algebra backend actually executed for a solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearBackendUsed {
    DirectLdlt,
    BlockSsorPcg,
    ScalarSgsPcg,
}

/// Convergence, sparsity, and timing telemetry for one linear solve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearSolveReport {
    pub backend: LinearBackendUsed,
    pub n_dofs: usize,
    pub n_free_dofs: usize,
    pub nnz: usize,
    pub profile_nnz: usize,
    pub bandwidth_before: usize,
    pub bandwidth_after: usize,
    pub factorization_count: usize,
    pub iterations: usize,
    pub relative_residual: f64,
    pub factor_time_ms: f64,
    pub solve_time_ms: f64,
}

/// Symmetric sparse matrix in full CSR format (sorted columns per row, diagonal always present).
#[derive(Debug, Clone)]
pub struct SparseSymMatrix {
    pub pat: CsrPattern,
    pub vals: Vec<f64>,
}

impl SparseSymMatrix {
    /// Assemble a symmetric sparse matrix from `(row, col, val)` triplets, summing duplicates.
    pub fn from_triplets(n: usize, triplets: &[(usize, usize, f64)]) -> Self {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &(r, c, _) in triplets {
            if r < n && c < n {
                adj[r].push(c);
            }
        }
        let pat = CsrPattern::from_adjacency(n, &mut adj);
        let mut vals = vec![0.0_f64; pat.nnz()];
        for &(r, c, v) in triplets {
            if let Some(pos) = pat.entry_pos(r, c) {
                vals[pos] += v;
            }
        }
        Self { pat, vals }
    }

    /// Construct directly from a pre-built `CsrPattern` and aligned value vector.
    pub fn from_csr(pat: CsrPattern, vals: Vec<f64>) -> Self {
        debug_assert_eq!(pat.nnz(), vals.len());
        Self { pat, vals }
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.pat.n
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.pat.nnz()
    }

    /// Compute `y = A * x`.
    #[inline]
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        self.pat.matvec(&self.vals, x, y);
    }

    /// Compute the half-bandwidth `max_{A_ij != 0} |i - j|`.
    pub fn half_bandwidth(&self) -> usize {
        let mut bw = 0usize;
        for i in 0..self.pat.n {
            for &j in &self.pat.col_idx[self.pat.row_ptr[i]..self.pat.row_ptr[i + 1]] {
                bw = bw.max(i.abs_diff(j));
            }
        }
        bw
    }

    /// Compute relative residual `||A * x - b||_2 / max(||b||_2, 1e-30)`.
    pub fn relative_residual(&self, x: &[f64], b: &[f64]) -> f64 {
        let n = self.pat.n;
        if n == 0 {
            return 0.0;
        }
        let b_norm = norm2_slice(&b[..n]);
        let mut ax = vec![0.0; n];
        self.matvec(x, &mut ax);
        let mut r_sq = 0.0;
        for i in 0..n {
            let d = b[i] - ax[i];
            r_sq += d * d;
        }
        let r_norm = r_sq.sqrt();
        if b_norm <= 1e-30 {
            r_norm
        } else {
            r_norm / b_norm
        }
    }
}

/// Four-way unrolled inner product to let LLVM auto-vectorize contiguous skyline slices.
#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let chunks_a = a.chunks_exact(4);
    let chunks_b = b.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        sum += x * y;
    }
    sum
}

/// Compute George-Liu Reverse Cuthill-McKee permutation (`perm[new_idx] = old_idx`)
/// minimizing matrix bandwidth and skyline profile across all connected components.
pub fn reverse_cuthill_mckee(n: usize, row_ptr: &[usize], col_idx: &[usize]) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }

    // Off-diagonal degree of each vertex.
    let mut deg = vec![0usize; n];
    for i in 0..n {
        let mut d = 0usize;
        for &j in &col_idx[row_ptr[i]..row_ptr[i + 1]] {
            if j != i {
                d += 1;
            }
        }
        deg[i] = d;
    }

    let mut visited = vec![false; n];
    let mut perm = Vec::with_capacity(n);
    let mut dist = vec![usize::MAX; n];
    let mut bfs_order = Vec::with_capacity(n);
    let mut queue = VecDeque::new();
    let mut neighbors = Vec::new();
    let mut comp_nodes = Vec::new();

    for start_scan in 0..n {
        if visited[start_scan] {
            continue;
        }
        // Pick lowest-degree unvisited vertex in this component as initial seed.
        // First do a quick component discovery if isolated, or George-Liu starting from start_scan.
        let mut seed = start_scan;
        let mut best_depth = 0usize;

        for _pass in 0..6 {
            bfs_order.clear();
            queue.clear();
            dist[seed] = 0;
            bfs_order.push(seed);
            queue.push_back(seed);
            let mut max_d = 0usize;

            while let Some(u) = queue.pop_front() {
                let du = dist[u];
                for &v in &col_idx[row_ptr[u]..row_ptr[u + 1]] {
                    if !visited[v] && dist[v] == usize::MAX {
                        dist[v] = du + 1;
                        if du + 1 > max_d {
                            max_d = du + 1;
                        }
                        bfs_order.push(v);
                        queue.push_back(v);
                    }
                }
            }

            // Pick minimum-degree vertex in the deepest level.
            let mut next_seed = seed;
            let mut min_deg_last = usize::MAX;
            for &u in &bfs_order {
                if dist[u] == max_d && deg[u] < min_deg_last {
                    min_deg_last = deg[u];
                    next_seed = u;
                }
            }
            // Reset dist for touched vertices.
            for &u in &bfs_order {
                dist[u] = usize::MAX;
            }

            if max_d > best_depth && next_seed != seed {
                best_depth = max_d;
                seed = next_seed;
            } else {
                break;
            }
        }

        // Standard Cuthill-McKee BFS from pseudo-peripheral `seed`.
        comp_nodes.clear();
        queue.clear();
        visited[seed] = true;
        queue.push_back(seed);
        comp_nodes.push(seed);

        while let Some(u) = queue.pop_front() {
            neighbors.clear();
            for &v in &col_idx[row_ptr[u]..row_ptr[u + 1]] {
                if !visited[v] {
                    visited[v] = true;
                    neighbors.push(v);
                }
            }
            neighbors.sort_unstable_by_key(|&v| (deg[v], v));
            for &v in &neighbors {
                queue.push_back(v);
                comp_nodes.push(v);
            }
        }

        // Reverse Cuthill-McKee order for this component.
        comp_nodes.reverse();
        perm.extend_from_slice(&comp_nodes);
    }

    perm
}

/// Preview the RCM ordering, bandwidth, and skyline profile size before allocating numeric factors.
pub fn preview_rcm_skyline(mat: &SparseSymMatrix) -> (Vec<usize>, usize, usize, usize) {
    let n = mat.n();
    let bw_before = mat.half_bandwidth();
    let perm = reverse_cuthill_mckee(n, &mat.pat.row_ptr, &mat.pat.col_idx);
    let mut inv_perm = vec![0usize; n];
    for (new_i, &old_i) in perm.iter().enumerate() {
        inv_perm[old_i] = new_i;
    }

    let mut bw_after = 0usize;
    let mut profile_nnz = 0usize;
    for (new_i, &old_i) in perm.iter().enumerate() {
        let mut fc = new_i;
        for &old_j in &mat.pat.col_idx[mat.pat.row_ptr[old_i]..mat.pat.row_ptr[old_i + 1]] {
            let new_j = inv_perm[old_j];
            if new_j < fc {
                fc = new_j;
            }
        }
        let span = new_i - fc;
        bw_after = bw_after.max(span);
        profile_nnz = profile_nnz.saturating_add(span);
    }

    (perm, bw_before, bw_after, profile_nnz)
}

/// Cached RCM-reordered skyline `LDL^T` numeric factorization for fast multi-`Load Case` reuse.
#[derive(Debug, Clone)]
pub struct FactorizedSystem {
    pub n: usize,
    pub bandwidth_before: usize,
    pub bandwidth_after: usize,
    pub profile_nnz: usize,
    pub factor_time_ms: f64,
    perm: Vec<usize>,
    first_col: Vec<usize>,
    row_start: Vec<usize>,
    l_vals: Vec<f64>,
    diag: Vec<f64>,
}

impl FactorizedSystem {
    /// Compute RCM ordering and skyline sparse symmetric `LDL^T` factorization of SPD `mat`.
    ///
    /// Fails hard with [`FeaError::UnderConstrained`] if any pivot is zero, non-positive,
    /// or below numerical singularity tolerance (never injects weak springs).
    pub fn factorize_ldlt(mat: &SparseSymMatrix) -> Result<Self> {
        let t0 = Instant::now();
        let n = mat.n();
        if n == 0 {
            return Ok(Self {
                n: 0,
                bandwidth_before: 0,
                bandwidth_after: 0,
                profile_nnz: 0,
                factor_time_ms: 0.0,
                perm: Vec::new(),
                first_col: Vec::new(),
                row_start: vec![0],
                l_vals: Vec::new(),
                diag: Vec::new(),
            });
        }

        let bandwidth_before = mat.half_bandwidth();
        let perm = reverse_cuthill_mckee(n, &mat.pat.row_ptr, &mat.pat.col_idx);
        Self::factorize_ldlt_with_perm(mat, perm, bandwidth_before, t0)
    }

    /// Factorize using a precomputed permutation (avoids recomputing RCM after `preview_rcm_skyline`).
    pub fn factorize_ldlt_with_perm(
        mat: &SparseSymMatrix,
        perm: Vec<usize>,
        bandwidth_before: usize,
        t0: Instant,
    ) -> Result<Self> {
        let n = mat.n();
        let mut inv_perm = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv_perm[old_i] = new_i;
        }

        let mut first_col = vec![0usize; n];
        let mut row_start = Vec::with_capacity(n + 1);
        row_start.push(0usize);
        let mut bandwidth_after = 0usize;

        for new_i in 0..n {
            let old_i = perm[new_i];
            let mut fc = new_i;
            for &old_j in &mat.pat.col_idx[mat.pat.row_ptr[old_i]..mat.pat.row_ptr[old_i + 1]] {
                let new_j = inv_perm[old_j];
                if new_j < fc {
                    fc = new_j;
                }
            }
            first_col[new_i] = fc;
            let span = new_i - fc;
            bandwidth_after = bandwidth_after.max(span);
            let next_start = row_start[new_i]
                .checked_add(span)
                .ok_or_else(|| FeaError::Solver("skyline profile size overflow".into()))?;
            row_start.push(next_start);
        }

        let profile_nnz = row_start[n];
        let mut l_vals = vec![0.0_f64; profile_nnz];
        let mut diag = vec![0.0_f64; n];
        let mut orig_diag = vec![0.0_f64; n];

        for old_i in 0..n {
            let new_i = inv_perm[old_i];
            let fc_i = first_col[new_i];
            let rs_i = row_start[new_i];
            for k in mat.pat.row_ptr[old_i]..mat.pat.row_ptr[old_i + 1] {
                let old_j = mat.pat.col_idx[k];
                let new_j = inv_perm[old_j];
                let val = mat.vals[k];
                if new_j == new_i {
                    diag[new_i] = val;
                    orig_diag[new_i] = val.abs();
                } else if new_j < new_i {
                    l_vals[rs_i + (new_j - fc_i)] = val;
                }
            }
        }

        let diag_scale = orig_diag.iter().copied().fold(0.0_f64, f64::max);
        if !diag_scale.is_finite() || diag_scale <= 0.0 {
            return Err(FeaError::UnderConstrained(
                "stiffness matrix diagonal is zero or non-finite; check material properties and kinematic constraints"
                    .into(),
            ));
        }

        // Skyline row-wise LDL^T numeric factorization.
        for i in 0..n {
            let fc_i = first_col[i];
            let rs_i = row_start[i];
            let re_i = row_start[i + 1];

            let (prev_rows, cur_and_after) = l_vals.split_at_mut(rs_i);
            let row_i = &mut cur_and_after[..(re_i - rs_i)];

            for j in fc_i..i {
                let fc_j = first_col[j];
                let k_start = fc_i.max(fc_j);
                let len = j - k_start;
                if len > 0 {
                    let rs_j = row_start[j];
                    let off_i = k_start - fc_i;
                    let off_j = rs_j + (k_start - fc_j);
                    let dot = dot_f64(&row_i[off_i..(off_i + len)], &prev_rows[off_j..(off_j + len)]);
                    row_i[j - fc_i] -= dot;
                }
            }

            let mut d_i = diag[i];
            for j in fc_i..i {
                let u_ji = row_i[j - fc_i];
                let l_ij = u_ji / diag[j];
                d_i -= u_ji * l_ij;
                row_i[j - fc_i] = l_ij;
            }

            let pivot_tol = 1e-12 * orig_diag[i].max(diag_scale * 1e-12);
            if !d_i.is_finite() || d_i <= pivot_tol {
                return Err(FeaError::UnderConstrained(format!(
                    "singular or non-positive pivot at free DOF {} (pivot={d_i:.3e}, orig_diag={:.3e}, diag_scale={diag_scale:.3e}): missing translational/rotational rigid-body constraint (Tx/Ty/Tz/Rx/Ry/Rz) or disconnected component",
                    perm[i], orig_diag[i]
                )));
            }
            diag[i] = d_i;
        }

        let factor_time_ms = t0.elapsed().as_secs_f64() * 1e3;

        Ok(Self {
            n,
            bandwidth_before,
            bandwidth_after,
            profile_nnz,
            factor_time_ms,
            perm,
            first_col,
            row_start,
            l_vals,
            diag,
        })
    }

    /// Solve `A x = rhs` via forward, diagonal, and backward substitution reusing the factorization.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let n = self.n;
        if rhs.len() != n {
            return Err(FeaError::Solver(format!(
                "RHS length {} does not match factorized system dimension {n}",
                rhs.len()
            )));
        }
        if n == 0 {
            return Ok(Vec::new());
        }

        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            y[i] = rhs[self.perm[i]];
        }

        // Forward substitution: L * y = P * rhs
        for i in 0..n {
            let fc_i = self.first_col[i];
            let rs_i = self.row_start[i];
            let re_i = self.row_start[i + 1];
            if re_i > rs_i {
                let s = dot_f64(&self.l_vals[rs_i..re_i], &y[fc_i..i]);
                y[i] -= s;
            }
        }

        // Diagonal scaling: D * z = y
        for (yi, &di) in y.iter_mut().zip(&self.diag) {
            *yi /= di;
        }

        // Backward substitution: L^T * x_perm = z
        for i in (0..n).rev() {
            let yi = y[i];
            if yi == 0.0 {
                continue;
            }
            let fc_i = self.first_col[i];
            let rs_i = self.row_start[i];
            let re_i = self.row_start[i + 1];
            if re_i > rs_i {
                let row_l = &self.l_vals[rs_i..re_i];
                for (yk, &lik) in y[fc_i..i].iter_mut().zip(row_l.iter()) {
                    *yk -= yi * lik;
                }
            }
        }

        let mut x = vec![0.0_f64; n];
        for i in 0..n {
            let v = y[i];
            if !v.is_finite() {
                return Err(FeaError::Solver(format!(
                    "non-finite solution entry at DOF {} after LDL^T back-substitution",
                    self.perm[i]
                )));
            }
            x[self.perm[i]] = v;
        }
        Ok(x)
    }

    /// Solve `A x = rhs` and compute exact relative residual `||A x - rhs||_2 / ||rhs||_2`,
    /// applying 1 step of iterative refinement whenever `rel_res > 1e-12` on ill-conditioned systems.
    pub fn solve_with_residual(
        &self,
        mat: &SparseSymMatrix,
        rhs: &[f64],
    ) -> Result<(Vec<f64>, f64)> {
        let mut x = self.solve(rhs)?;
        let mut rel_res = mat.relative_residual(&x, rhs);
        if rel_res > 1e-12 && self.n > 0 {
            let mut ax = vec![0.0_f64; self.n];
            mat.matvec(&x, &mut ax);
            let mut r = vec![0.0_f64; self.n];
            for i in 0..self.n {
                r[i] = rhs[i] - ax[i];
            }
            if let Ok(dx) = self.solve(&r) {
                let mut x_ref = x.clone();
                for i in 0..self.n {
                    x_ref[i] += dx[i];
                }
                let ref_res = mat.relative_residual(&x_ref, rhs);
                if ref_res.is_finite() && ref_res < rel_res {
                    x = x_ref;
                    rel_res = ref_res;
                }
            }
        }
        Ok((x, rel_res))
    }
}

/// Inverted small nodal diagonal block (`1x1`, `2x2`, or `3x3`) for Block-SSOR preconditioning.
#[derive(Debug, Clone, Copy)]
enum BlockInv {
    B1(f64),
    B2([[f64; 2]; 2]),
    B3([[f64; 3]; 3]),
}

impl BlockInv {
    #[inline]
    fn mul_into(&self, v: &[f64], out: &mut [f64]) {
        match *self {
            Self::B1(inv) => {
                out[0] = inv * v[0];
            }
            Self::B2(m) => {
                out[0] = m[0][0] * v[0] + m[0][1] * v[1];
                out[1] = m[1][0] * v[0] + m[1][1] * v[1];
            }
            Self::B3(m) => {
                out[0] = m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2];
                out[1] = m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2];
                out[2] = m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2];
            }
        }
    }

    #[inline]
    fn sub_mul_into(&self, v: &[f64], out: &mut [f64]) {
        match *self {
            Self::B1(inv) => {
                out[0] -= inv * v[0];
            }
            Self::B2(m) => {
                out[0] -= m[0][0] * v[0] + m[0][1] * v[1];
                out[1] -= m[1][0] * v[0] + m[1][1] * v[1];
            }
            Self::B3(m) => {
                out[0] -= m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2];
                out[1] -= m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2];
                out[2] -= m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2];
            }
        }
    }
}

fn invert_spd_block(
    mat: &SparseSymMatrix,
    start: usize,
    end: usize,
    diag_scale: f64,
) -> Result<BlockInv> {
    let k = end - start;
    let get = |r: usize, c: usize| -> f64 {
        mat.pat
            .entry_pos(start + r, start + c)
            .map(|p| mat.vals[p])
            .unwrap_or(0.0)
    };
    let tol1 = 1e-14 * diag_scale.max(1e-30);
    match k {
        1 => {
            let a00 = get(0, 0);
            if !a00.is_finite() || a00 <= tol1 {
                return Err(FeaError::UnderConstrained(format!(
                    "singular 1x1 diagonal block at DOF {start} (a00={a00:.3e})"
                )));
            }
            Ok(BlockInv::B1(1.0 / a00))
        }
        2 => {
            let a00 = get(0, 0);
            let a01 = get(0, 1);
            let a11 = get(1, 1);
            let det = a00 * a11 - a01 * a01;
            if !det.is_finite() || a00 <= tol1 || det <= tol1 * tol1 {
                return Err(FeaError::UnderConstrained(format!(
                    "singular 2x2 diagonal block at DOFs {start}..{end} (det={det:.3e})"
                )));
            }
            let inv_det = 1.0 / det;
            Ok(BlockInv::B2([
                [a11 * inv_det, -a01 * inv_det],
                [-a01 * inv_det, a00 * inv_det],
            ]))
        }
        3 => {
            let a00 = get(0, 0);
            let a01 = get(0, 1);
            let a02 = get(0, 2);
            let a11 = get(1, 1);
            let a12 = get(1, 2);
            let a22 = get(2, 2);
            let c00 = a11 * a22 - a12 * a12;
            let c01 = -(a01 * a22 - a12 * a02);
            let c02 = a01 * a12 - a11 * a02;
            let c11 = a00 * a22 - a02 * a02;
            let c12 = -(a00 * a12 - a01 * a02);
            let c22 = a00 * a11 - a01 * a01;
            let det = a00 * c00 + a01 * c01 + a02 * c02;
            if !det.is_finite() || a00 <= tol1 || c22 <= tol1 * tol1 || det <= tol1 * tol1 * tol1 {
                return Err(FeaError::UnderConstrained(format!(
                    "singular 3x3 diagonal block at DOFs {start}..{end} (det={det:.3e})"
                )));
            }
            let inv_det = 1.0 / det;
            Ok(BlockInv::B3([
                [c00 * inv_det, c01 * inv_det, c02 * inv_det],
                [c01 * inv_det, c11 * inv_det, c12 * inv_det],
                [c02 * inv_det, c12 * inv_det, c22 * inv_det],
            ]))
        }
        other => Err(FeaError::Solver(format!(
            "unsupported nodal block size {other} in Block-SSOR PCG (expected 1..=3)"
        ))),
    }
}

fn apply_block_sgs(
    mat: &SparseSymMatrix,
    blocks: &[(usize, usize)],
    inv_blocks: &[BlockInv],
    r: &[f64],
    z: &mut [f64],
) {
    let rp = &mat.pat.row_ptr;
    let ci = &mat.pat.col_idx;
    let vals = &mat.vals;

    // Forward sweep: (D_B + L_B) * y = r
    for (&(start, end), inv) in blocks.iter().zip(inv_blocks.iter()) {
        let mut loc = [0.0_f64; 3];
        for row in start..end {
            let mut sum = 0.0;
            for k in rp[row]..rp[row + 1] {
                let col = ci[k];
                if col >= start {
                    break;
                }
                sum += vals[k] * z[col];
            }
            loc[row - start] = r[row] - sum;
        }
        inv.mul_into(&loc[..(end - start)], &mut z[start..end]);
    }

    // Backward sweep: (D_B + L_B^T) * z = D_B * y  =>  z_b = y_b - D_bb^{-1} * (U_B * z)_b
    for (&(start, end), inv) in blocks.iter().zip(inv_blocks.iter()).rev() {
        let mut loc = [0.0_f64; 3];
        for row in start..end {
            let mut sum = 0.0;
            let row_end = rp[row + 1];
            for k in (mat.pat.diag_pos[row] + 1)..row_end {
                let col = ci[k];
                if col >= end {
                    sum += vals[k] * z[col];
                }
            }
            loc[row - start] = sum;
        }
        inv.sub_mul_into(&loc[..(end - start)], &mut z[start..end]);
    }
}

/// Solve SPD structural linear system using nodal variable-size (1×1..3×3) Block-SSOR PCG.
///
/// `block_ranges` must partition `0..mat.n()` into contiguous sorted intervals `(start, end)`
/// of width `1..=3` corresponding to the free DOFs of each node.
pub fn solve_block_ssor_pcg(
    mat: &SparseSymMatrix,
    rhs: &[f64],
    block_ranges: &[(usize, usize)],
    max_iters: usize,
    rel_tol: f64,
) -> Result<(Vec<f64>, usize, f64)> {
    let n = mat.n();
    if rhs.len() != n {
        return Err(FeaError::Solver(format!(
            "RHS length {} does not match matrix dimension {n}",
            rhs.len()
        )));
    }
    if n == 0 {
        return Ok((Vec::new(), 0, 0.0));
    }

    let b_norm = norm2_slice(rhs);
    if !b_norm.is_finite() {
        return Err(FeaError::Solver("non-finite RHS vector in Block-SSOR PCG".into()));
    }
    if b_norm <= 1e-30 {
        return Ok((vec![0.0; n], 0, 0.0));
    }

    let mut diag_scale = 0.0_f64;
    for i in 0..n {
        diag_scale = diag_scale.max(mat.vals[mat.pat.diag_pos[i]].abs());
    }
    if !diag_scale.is_finite() || diag_scale <= 0.0 {
        return Err(FeaError::UnderConstrained(
            "zero stiffness diagonal detected in Block-SSOR PCG".into(),
        ));
    }

    let mut inv_blocks = Vec::with_capacity(block_ranges.len());
    let mut covered = 0usize;
    for &(start, end) in block_ranges {
        if start != covered || end <= start || end - start > 3 || end > n {
            return Err(FeaError::Solver(format!(
                "invalid nodal block range ({start}, {end}) for n={n}"
            )));
        }
        inv_blocks.push(invert_spd_block(mat, start, end, diag_scale)?);
        covered = end;
    }
    if covered != n {
        return Err(FeaError::Solver(format!(
            "nodal block ranges covered {covered} DOFs out of {n}"
        )));
    }

    let mut x = vec![0.0_f64; n];
    let mut r = rhs.to_vec();
    let mut z = vec![0.0_f64; n];
    let mut p = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; n];

    let target = (b_norm * rel_tol).max(1e-30);

    apply_block_sgs(mat, block_ranges, &inv_blocks, &r, &mut z);
    p.copy_from_slice(&z);
    let mut rz_old = dot_slice(&r, &z);
    if !rz_old.is_finite() || rz_old <= 0.0 {
        return Err(FeaError::UnderConstrained(format!(
            "Block-SSOR preconditioner produced non-positive r^T z ({rz_old:.3e}); check constraints"
        )));
    }

    let mut iters = 0usize;

    for iter in 0..max_iters {
        iters = iter + 1;
        mat.matvec(&p, &mut ap);
        let p_ap = dot_slice(&p, &ap);
        if !p_ap.is_finite() || p_ap <= 1e-30 * diag_scale * dot_slice(&p, &p).max(1e-300) {
            return Err(FeaError::UnderConstrained(format!(
                "Block-SSOR PCG encountered zero/non-positive curvature p^T K p = {p_ap:.3e} at iteration {iters}; system may be under-constrained"
            )));
        }
        let alpha = rz_old / p_ap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }

        let r_norm = norm2_slice(&r);
        if !r_norm.is_finite() {
            return Err(FeaError::Solver(format!(
                "Block-SSOR PCG diverged to non-finite residual at iteration {iters}"
            )));
        }
        if r_norm <= target {
            // Recompute true residual to verify no drift.
            let true_rel = mat.relative_residual(&x, rhs);
            if true_rel <= rel_tol * 2.0 {
                return Ok((x, iters, true_rel));
            }
            // Refresh residual and continue.
            mat.matvec(&x, &mut ap);
            for i in 0..n {
                r[i] = rhs[i] - ap[i];
            }
        }

        apply_block_sgs(mat, block_ranges, &inv_blocks, &r, &mut z);
        let rz_new = dot_slice(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            break;
        }
        let beta = rz_new / rz_old;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }

    let true_rel = mat.relative_residual(&x, rhs);
    if true_rel.is_finite() && true_rel <= rel_tol * 2.0 {
        Ok((x, iters, true_rel))
    } else {
        Err(FeaError::Solver(format!(
            "Block-SSOR PCG did not converge in {iters} iterations (rel_res={true_rel:.3e}, target={rel_tol:.3e}); consider increasing solver.max_iterations or using direct_ldlt"
        )))
    }
}

/// Solve scalar SPD steady-state thermal system using `forma_cae::sparse::solve_sgs_pcg`.
pub fn solve_thermal_sgs_pcg(
    mat: &SparseSymMatrix,
    rhs: &[f64],
    max_iters: usize,
    rel_tol: f64,
) -> Result<(Vec<f64>, usize, f64)> {
    let n = mat.n();
    if rhs.len() != n {
        return Err(FeaError::Solver(format!(
            "thermal RHS length {} does not match matrix dimension {n}",
            rhs.len()
        )));
    }
    if n == 0 {
        return Ok((Vec::new(), 0, 0.0));
    }

    let b_norm = norm2_slice(rhs);
    if !b_norm.is_finite() {
        return Err(FeaError::Solver("non-finite thermal RHS vector".into()));
    }
    if b_norm <= 1e-30 {
        return Ok((vec![0.0; n], 0, 0.0));
    }

    let mut x = vec![0.0_f64; n];
    let mut ws = LinearWorkspace::new(n);
    let cfg = LinearSolveConfig {
        max_iters,
        rel_tol,
        abs_tol: (b_norm * rel_tol).min(1e-18),
    };
    let stats = solve_sgs_pcg(&mat.pat, &mat.vals, rhs, &mut x, &mut ws, cfg);
    let true_rel = mat.relative_residual(&x, rhs);

    if stats.converged || (true_rel.is_finite() && true_rel <= rel_tol * 5.0) {
        Ok((x, stats.iters, true_rel))
    } else {
        Err(FeaError::Solver(format!(
            "thermal SGS-PCG did not converge in {} iterations (rel_res={true_rel:.3e}, target={rel_tol:.3e})",
            stats.iters
        )))
    }
}
