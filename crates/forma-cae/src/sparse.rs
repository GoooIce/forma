//! Pure-Rust compressed sparse row (`CSR`) pattern and preconditioned Krylov solvers
//! (SGS-PCG and SGS-BiCGSTAB) shared across Forma CAE screening solvers.

/// Compressed Sparse Row (`CSR`) sparsity structure with explicit diagonal pointers.
#[derive(Debug, Clone)]
pub struct CsrPattern {
    pub n: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub diag_pos: Vec<usize>,
}

impl CsrPattern {
    /// Build a sorted, deduplicated `CSR` pattern from per-row column adjacency lists.
    /// Automatically ensures diagonal entry `(i, i)` is present in every row.
    pub fn from_adjacency(n: usize, rows: &mut [Vec<usize>]) -> Self {
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut diag_pos = vec![0usize; n];
        row_ptr.push(0);

        for (r, row) in rows.iter_mut().enumerate().take(n) {
            row.push(r);
            row.sort_unstable();
            row.dedup();
            for &col in row.iter() {
                if col == r {
                    diag_pos[r] = col_idx.len();
                }
                col_idx.push(col);
            }
            row_ptr.push(col_idx.len());
        }

        Self {
            n,
            row_ptr,
            col_idx,
            diag_pos,
        }
    }

    /// Total number of stored non-zero entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// Binary-search the value-array offset for `(row, col)`.
    #[inline]
    pub fn entry_pos(&self, row: usize, col: usize) -> Option<usize> {
        if row >= self.n {
            return None;
        }
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        self.col_idx[start..end]
            .binary_search(&col)
            .ok()
            .map(|off| start + off)
    }

    /// Compute sparse matrix-vector product `y = A * x`.
    pub fn matvec(&self, vals: &[f64], x: &[f64], y: &mut [f64]) {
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
    pub fn apply_sgs(&self, vals: &[f64], r: &[f64], z: &mut [f64]) {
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
    pub fn gauss_seidel_sweeps(&self, vals: &[f64], b: &[f64], x: &mut [f64], sweeps: usize) {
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
#[derive(Debug, Clone)]
pub struct LinearWorkspace {
    pub r: Vec<f64>,
    pub r_hat: Vec<f64>,
    pub p: Vec<f64>,
    pub v: Vec<f64>,
    pub s: Vec<f64>,
    pub t: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub x_backup: Vec<f64>,
}

impl LinearWorkspace {
    pub fn new(n: usize) -> Self {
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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearSolveConfig {
    pub max_iters: usize,
    pub rel_tol: f64,
    pub abs_tol: f64,
}

/// Convergence summary returned by sparse iterative linear solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearSolveStats {
    pub iters: usize,
    pub initial_norm: f64,
    pub final_norm: f64,
    pub converged: bool,
}

/// Inner product of two equal-length slices.
#[inline]
pub fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Euclidean L2 norm of a slice.
#[inline]
pub fn norm2_slice(a: &[f64]) -> f64 {
    dot_slice(a, a).sqrt()
}

/// Solve SPD linear system `A x = b` via Symmetric Gauss-Seidel Preconditioned Conjugate Gradient.
pub fn solve_sgs_pcg(
    pat: &CsrPattern,
    vals: &[f64],
    b: &[f64],
    x: &mut [f64],
    ws: &mut LinearWorkspace,
    cfg: LinearSolveConfig,
) -> LinearSolveStats {
    let n = pat.n;
    pat.matvec(vals, x, &mut ws.v);
    for ((ri, &bi), &vi) in ws.r[..n].iter_mut().zip(&b[..n]).zip(&ws.v[..n]) {
        *ri = bi - vi;
    }
    let r0_norm = norm2_slice(&ws.r[..n]);
    if !r0_norm.is_finite() || r0_norm <= cfg.abs_tol {
        return LinearSolveStats {
            iters: 0,
            initial_norm: r0_norm,
            final_norm: r0_norm,
            converged: r0_norm.is_finite() && r0_norm <= cfg.abs_tol,
        };
    }
    let target = (r0_norm * cfg.rel_tol).max(cfg.abs_tol);

    pat.apply_sgs(vals, &ws.r[..n], &mut ws.z[..n]);
    ws.p[..n].copy_from_slice(&ws.z[..n]);
    let mut rz_old = dot_slice(&ws.r[..n], &ws.z[..n]);
    if !rz_old.is_finite() || rz_old <= 1e-300 {
        pat.gauss_seidel_sweeps(vals, b, x, 20);
        pat.matvec(vals, x, &mut ws.v);
        for ((ri, &bi), &vi) in ws.r[..n].iter_mut().zip(&b[..n]).zip(&ws.v[..n]) {
            *ri = bi - vi;
        }
        let final_norm = norm2_slice(&ws.r[..n]);
        return LinearSolveStats {
            iters: 20,
            initial_norm: r0_norm,
            final_norm,
            converged: final_norm.is_finite() && final_norm <= target,
        };
    }

    let mut last_norm = r0_norm;
    let mut iters = 0usize;
    let mut converged = false;

    for iter in 0..cfg.max_iters {
        iters = iter + 1;
        pat.matvec(vals, &ws.p[..n], &mut ws.v[..n]);
        let p_ap = dot_slice(&ws.p[..n], &ws.v[..n]);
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
        let r_norm = norm2_slice(&ws.r[..n]);
        last_norm = r_norm;
        if !r_norm.is_finite() || r_norm <= target {
            converged = r_norm.is_finite() && r_norm <= target;
            break;
        }
        pat.apply_sgs(vals, &ws.r[..n], &mut ws.z[..n]);
        let rz_new = dot_slice(&ws.r[..n], &ws.z[..n]);
        if !rz_new.is_finite() || rz_new <= 1e-300 {
            break;
        }
        let beta = rz_new / rz_old;
        for (pi, &zi) in ws.p[..n].iter_mut().zip(&ws.z[..n]) {
            *pi = zi + beta * *pi;
        }
        rz_old = rz_new;
    }

    LinearSolveStats {
        iters,
        initial_norm: r0_norm,
        final_norm: last_norm,
        converged,
    }
}

/// Solve non-symmetric diagonally dominant system `A x = b` via Right-Preconditioned
/// SGS-BiCGSTAB with guaranteed Gauss-Seidel fallback on breakdown.
pub fn solve_sgs_bicgstab(
    pat: &CsrPattern,
    vals: &[f64],
    b: &[f64],
    x: &mut [f64],
    ws: &mut LinearWorkspace,
    cfg: LinearSolveConfig,
) -> LinearSolveStats {
    let n = pat.n;
    ws.x_backup[..n].copy_from_slice(&x[..n]);
    pat.matvec(vals, x, &mut ws.v);
    for ((ri, &bi), &vi) in ws.r[..n].iter_mut().zip(&b[..n]).zip(&ws.v[..n]) {
        *ri = bi - vi;
    }
    let r0_norm = norm2_slice(&ws.r[..n]);
    if !r0_norm.is_finite() || r0_norm <= cfg.abs_tol {
        return LinearSolveStats {
            iters: 0,
            initial_norm: r0_norm,
            final_norm: r0_norm,
            converged: r0_norm.is_finite() && r0_norm <= cfg.abs_tol,
        };
    }
    let target = (r0_norm * cfg.rel_tol).max(cfg.abs_tol);

    ws.r_hat[..n].copy_from_slice(&ws.r[..n]);
    ws.p[..n].fill(0.0);
    ws.v[..n].fill(0.0);

    let mut rho_old = 1.0_f64;
    let mut alpha = 1.0_f64;
    let mut omega = 1.0_f64;
    let mut broke_down = false;
    let mut iters = 0usize;
    let mut last_norm = r0_norm;

    for iter in 0..cfg.max_iters {
        iters = iter + 1;
        let rho = dot_slice(&ws.r_hat[..n], &ws.r[..n]);
        if !rho.is_finite() || rho.abs() <= 1e-300 {
            broke_down = true;
            break;
        }
        if iter == 0 {
            ws.p[..n].copy_from_slice(&ws.r[..n]);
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

        pat.apply_sgs(vals, &ws.p[..n], &mut ws.y[..n]);
        pat.matvec(vals, &ws.y[..n], &mut ws.v[..n]);

        let rv = dot_slice(&ws.r_hat[..n], &ws.v[..n]);
        if !rv.is_finite() || rv.abs() <= 1e-300 {
            broke_down = true;
            break;
        }
        alpha = rho / rv;

        for ((si, &ri), &vi) in ws.s[..n].iter_mut().zip(&ws.r[..n]).zip(&ws.v[..n]) {
            *si = ri - alpha * vi;
        }
        let s_norm = norm2_slice(&ws.s[..n]);
        if !s_norm.is_finite() {
            broke_down = true;
            break;
        }
        if s_norm <= target {
            for (xi, &yi) in x[..n].iter_mut().zip(&ws.y[..n]) {
                *xi += alpha * yi;
            }
            return LinearSolveStats {
                iters,
                initial_norm: r0_norm,
                final_norm: s_norm,
                converged: true,
            };
        }

        pat.apply_sgs(vals, &ws.s[..n], &mut ws.z[..n]);
        pat.matvec(vals, &ws.z[..n], &mut ws.t[..n]);

        let tt = dot_slice(&ws.t[..n], &ws.t[..n]);
        if !tt.is_finite() || tt <= 1e-300 {
            for (xi, &yi) in x[..n].iter_mut().zip(&ws.y[..n]) {
                *xi += alpha * yi;
            }
            broke_down = true;
            break;
        }
        omega = dot_slice(&ws.t[..n], &ws.s[..n]) / tt;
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
        let r_norm = norm2_slice(&ws.r[..n]);
        last_norm = r_norm;
        if !r_norm.is_finite() {
            broke_down = true;
            break;
        }
        if r_norm <= target {
            return LinearSolveStats {
                iters,
                initial_norm: r0_norm,
                final_norm: r_norm,
                converged: true,
            };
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
            x[..n].copy_from_slice(&ws.x_backup[..n]);
        }
        pat.gauss_seidel_sweeps(vals, b, x, 16);
        pat.matvec(vals, x, &mut ws.v);
        for ((ri, &bi), &vi) in ws.r[..n].iter_mut().zip(&b[..n]).zip(&ws.v[..n]) {
            *ri = bi - vi;
        }
        last_norm = norm2_slice(&ws.r[..n]);
    }

    LinearSolveStats {
        iters,
        initial_norm: r0_norm,
        final_norm: last_norm,
        converged: last_norm.is_finite() && last_norm <= target,
    }
}
