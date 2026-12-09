use forma_fea::error::FeaError;
use forma_fea::linear_solver::{
    reverse_cuthill_mckee, solve_block_ssor_pcg, solve_thermal_sgs_pcg, FactorizedSystem,
    SparseSymMatrix,
};

/// Build a scrambled 3D grid 3-DOF-per-node SPD matrix (coupled blocks, mimicking 3D elasticity)
/// with known exact solution `x_exact` so ground truth is 100% independent of the solver.
fn build_scrambled_3d_block_spd(
    nx: usize,
    ny: usize,
    nz: usize,
) -> (SparseSymMatrix, Vec<(usize, usize)>) {
    let n_nodes = nx * ny * nz;
    // Deterministic permutation to scramble node indices and produce huge initial bandwidth.
    let mut node_perm = Vec::with_capacity(n_nodes);
    let mut step = 13usize;
    while gcd(step, n_nodes) != 1 {
        step += 1;
    }
    for i in 0..n_nodes {
        node_perm.push((i * step + 7) % n_nodes);
    }

    let n_dofs = n_nodes * 3;
    let mut triplets: Vec<(usize, usize, f64)> = Vec::new();
    let idx = |ix: usize, iy: usize, iz: usize| node_perm[(iz * ny + iy) * nx + ix];

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let u = idx(ix, iy, iz);
                // Strong SPD 3x3 diagonal block with off-diagonal coupling (like Poisson effect)
                let diag_block = [
                    [20.0, 2.5, -1.5],
                    [2.5, 22.0, 2.0],
                    [-1.5, 2.0, 24.0],
                ];
                for (a, row) in diag_block.iter().enumerate() {
                    for (b, &val) in row.iter().enumerate() {
                        triplets.push((3 * u + a, 3 * u + b, val));
                    }
                }
                // Connect to +x, +y, +z neighbors symmetrically
                let neighbors = [
                    (ix + 1 < nx).then(|| idx(ix + 1, iy, iz)),
                    (iy + 1 < ny).then(|| idx(ix, iy + 1, iz)),
                    (iz + 1 < nz).then(|| idx(ix, iy, iz + 1)),
                ];
                for v in neighbors.into_iter().flatten() {
                    let off = [
                        [-2.5, -0.3, 0.2],
                        [-0.3, -2.8, -0.25],
                        [0.2, -0.25, -3.0],
                    ];
                    for (a, row) in off.iter().enumerate() {
                        for (b, &val) in row.iter().enumerate() {
                            triplets.push((3 * u + a, 3 * v + b, val));
                            triplets.push((3 * v + b, 3 * u + a, val));
                        }
                    }
                }
            }
        }
    }

    let mat = SparseSymMatrix::from_triplets(n_dofs, &triplets);
    let blocks: Vec<(usize, usize)> = (0..n_nodes).map(|u| (3 * u, 3 * u + 3)).collect();
    (mat, blocks)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[test]
fn rcm_reduces_bandwidth_and_ldlt_reuses_single_factorization_across_multiple_rhs() {
    let (mat, _) = build_scrambled_3d_block_spd(8, 3, 3);
    let n = mat.n();
    let bw_before = mat.half_bandwidth();

    let perm = reverse_cuthill_mckee(n, &mat.pat.row_ptr, &mat.pat.col_idx);
    assert_eq!(perm.len(), n);
    let mut seen = vec![false; n];
    for &old in &perm {
        assert!(old < n);
        assert!(!seen[old], "RCM permutation must be a bijection");
        seen[old] = true;
    }

    let fact = FactorizedSystem::factorize_ldlt(&mat).expect("SPD system must factorize");
    assert!(
        fact.bandwidth_after < bw_before,
        "RCM must strictly reduce scrambled bandwidth: before={bw_before}, after={}",
        fact.bandwidth_after
    );

    // Solve 3 distinct analytical RHS vectors reusing the single factorization.
    for case_idx in 0..3 {
        let x_exact: Vec<f64> = (0..n)
            .map(|i| ((i as f64 + 1.0) * (case_idx as f64 + 1.3)).sin() + 0.01 * (i as f64))
            .collect();
        let mut b = vec![0.0; n];
        mat.matvec(&x_exact, &mut b);

        let (x_sol, rel_res) = fact
            .solve_with_residual(&mat, &b)
            .expect("solve with cached factorization");
        assert!(
            rel_res < 1e-12,
            "case {case_idx} relative residual too large: {rel_res:.3e}"
        );
        let max_err = x_sol
            .iter()
            .zip(&x_exact)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-11,
            "case {case_idx} max solution error too large: {max_err:.3e}"
        );
    }
}

#[test]
fn ldlt_hard_fails_with_under_constrained_on_singular_rigid_body_matrix() {
    // 1D free-free spring chain of 6 DOFs: constant vector [1,1,1,1,1,1] is in nullspace!
    let n = 6;
    let mut triplets = Vec::new();
    for i in 0..(n - 1) {
        triplets.push((i, i, 10.0));
        triplets.push((i + 1, i + 1, 10.0));
        triplets.push((i, i + 1, -10.0));
        triplets.push((i + 1, i, -10.0));
    }
    let mat = SparseSymMatrix::from_triplets(n, &triplets);
    let err = FactorizedSystem::factorize_ldlt(&mat)
        .expect_err("singular free-free matrix must fail hard, never add weak springs");
    assert!(
        matches!(err, FeaError::UnderConstrained(_)),
        "expected FeaError::UnderConstrained, got {err:?}"
    );
}

#[test]
fn block_ssor_pcg_matches_direct_ldlt_including_mixed_block_sizes() {
    let (mat, mut blocks) = build_scrambled_3d_block_spd(6, 3, 3);
    // Split last 3-DOF block into a 2x2 + 1x1 block to verify variable nodal blocks (partial BCs).
    let last = blocks.pop().unwrap();
    blocks.push((last.0, last.0 + 2));
    blocks.push((last.0 + 2, last.1));

    let n = mat.n();
    let x_exact: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).cos() * 2.0 - 0.5).collect();
    let mut b = vec![0.0; n];
    mat.matvec(&x_exact, &mut b);

    let (x_pcg, iters, rel_res) =
        solve_block_ssor_pcg(&mat, &b, &blocks, 2000, 1e-11).expect("block-SSOR PCG must converge");
    assert!(iters > 0 && iters < 200, "unexpected iteration count: {iters}");
    assert!(rel_res <= 1e-10, "PCG relative residual too high: {rel_res:.3e}");

    let fact = FactorizedSystem::factorize_ldlt(&mat).unwrap();
    let x_direct = fact.solve(&b).unwrap();
    let max_diff = x_pcg
        .iter()
        .zip(&x_direct)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-9,
        "block-SSOR PCG diverged from direct LDL^T by {max_diff:.3e}"
    );
}

#[test]
fn scalar_thermal_sgs_pcg_solves_3d_poisson_system_accurately() {
    // 5x5x5 3D discrete Laplacian with Dirichlet-like diagonal shift
    let nx = 5;
    let ny = 5;
    let nz = 5;
    let n = nx * ny * nz;
    let mut triplets = Vec::new();
    let id = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let u = id(ix, iy, iz);
                let mut diag = if ix == 0 { 2.0 } else { 0.0 };
                let dirs = [
                    (ix > 0).then(|| id(ix - 1, iy, iz)),
                    (ix + 1 < nx).then(|| id(ix + 1, iy, iz)),
                    (iy > 0).then(|| id(ix, iy - 1, iz)),
                    (iy + 1 < ny).then(|| id(ix, iy + 1, iz)),
                    (iz > 0).then(|| id(ix, iy, iz - 1)),
                    (iz + 1 < nz).then(|| id(ix, iy, iz + 1)),
                ];
                for v in dirs.into_iter().flatten() {
                    diag += 1.0;
                    triplets.push((u, v, -1.0));
                }
                triplets.push((u, u, diag));
            }
        }
    }
    let mat = SparseSymMatrix::from_triplets(n, &triplets);
    let t_exact: Vec<f64> = (0..n).map(|i| 300.0 + 0.5 * (i as f64)).collect();
    let mut rhs = vec![0.0; n];
    mat.matvec(&t_exact, &mut rhs);

    let (t_sol, iters, rel_res) =
        solve_thermal_sgs_pcg(&mat, &rhs, 2000, 1e-11).expect("thermal SGS-PCG must converge");
    assert!(iters > 0 && iters < 200);
    assert!(rel_res <= 1e-10, "thermal rel_res={rel_res:.3e}");
    let max_err = t_sol
        .iter()
        .zip(&t_exact)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1e-7, "thermal max_err={max_err:.3e}");
}
