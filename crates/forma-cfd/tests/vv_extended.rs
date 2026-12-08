//! Self-contained OpenFOAM / ASME V&V 20 verification & validation benchmark suite
//! for the pure-Rust `forma-cfd` Screening Solver (ADR-0004, ticket #22).

use forma_cfd::mms::{
    compute_field_errors, compute_nusselt_constant_flux, compute_nusselt_constant_temp,
    compute_nusselt_lmtd, observed_order, ExactScalarField, SinCosThermalField,
    NU_PARALLEL_PLATES_CONST_FLUX, NU_PARALLEL_PLATES_CONST_TEMP,
};
use forma_cfd::{
    bind_case_geometry, generate_volume_mesh, solve_screening, CaseSpec, CellKind, CompiledHookSet,
    HookVariant, MeshOutcome, MeshPatch, PatchKind, VolumeMesh,
};
use std::f64::consts::{FRAC_PI_2, PI};
use std::time::Instant;

fn mesh_case(spec: &CaseSpec) -> VolumeMesh {
    let bound = bind_case_geometry(spec, None).expect("bind CaseSpec geometry");
    match generate_volume_mesh(&bound, &spec.mesh).expect("generate VolumeMesh") {
        MeshOutcome::Ready { mesh, .. } => mesh,
        MeshOutcome::Fallback { reason, .. } => {
            panic!("expected quality-gated VolumeMesh, got fallback: {reason}");
        }
    }
}

/// Published 17-point vertical centerline profile `u(0.5, y)` for Re = 100
/// from Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, Table I.
const GHIA_RE100_U_VERTICAL: &[(f64, f64)] = &[
    (1.0000, 1.00000),
    (0.9766, 0.84123),
    (0.9688, 0.78871),
    (0.9609, 0.73722),
    (0.9531, 0.68717),
    (0.8516, 0.23151),
    (0.7344, 0.00332),
    (0.6172, -0.13641),
    (0.5000, -0.20581),
    (0.4531, -0.21090),
    (0.2813, -0.15662),
    (0.1719, -0.10150),
    (0.1016, -0.06434),
    (0.0703, -0.04775),
    (0.0625, -0.04192),
    (0.0547, -0.03717),
    (0.0000, 0.00000),
];

/// Published 17-point horizontal centerline profile `v(x, 0.5)` for Re = 100
/// from Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, Table II.
const GHIA_RE100_V_HORIZONTAL: &[(f64, f64)] = &[
    (1.0000, 0.00000),
    (0.9688, -0.05906),
    (0.9609, -0.07391),
    (0.9531, -0.08864),
    (0.9453, -0.10313),
    (0.9063, -0.16914),
    (0.8594, -0.22445),
    (0.8047, -0.24533),
    (0.5000, 0.05454),
    (0.2344, 0.17527),
    (0.2266, 0.17507),
    (0.1563, 0.16077),
    (0.0938, 0.12317),
    (0.0781, 0.10890),
    (0.0703, 0.10091),
    (0.0625, 0.09233),
    (0.0000, 0.00000),
];

/// Bilinearly sample a 2D-extruded `(nx, ny, 1)` structured cell field shifted into `[0, 1]^2`
/// with exact Dirichlet wall values at `y=0` (`0`), `y=1` (`u_lid`), `x=0` (`0`), `x=1` (`0`).
fn sample_cavity_profile_u(
    mesh: &VolumeMesh,
    u: &[f64],
    nx: usize,
    ny: usize,
    x_query: f64,
    y_query: f64,
    u_lid: f64,
) -> f64 {
    if y_query <= 0.0 || x_query <= 0.0 || x_query >= 1.0 {
        return 0.0;
    }
    if y_query >= 1.0 {
        return u_lid;
    }
    let dx = 1.0 / (nx as f64);
    let dy = 1.0 / (ny as f64);

    // Map cell centers to structured `(i, j)` grid on `[0, 1]^2` (Forma `box(1, 1, dz)` is centered at 0).
    let mut grid = vec![vec![0.0_f64; ny]; nx];
    for (c, &u_val) in u.iter().enumerate().take(mesh.n_cells) {
        let [cx, cy, _] = mesh.cell_centroids[c];
        let x01 = cx + 0.5;
        let y01 = cy + 0.5;
        let i = ((x01 / dx).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let j = ((y01 / dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        grid[i][j] = u_val;
    }

    // Interpolate along x at `x_query` for every cell row `j`, then linearly interpolate along y
    // including exact boundary values at `y = 0` (0) and `y = 1` (`u_lid`).
    let fx = x_query / dx - 0.5;
    let i0 = (fx.floor() as isize).clamp(0, (nx - 1) as isize) as usize;
    let i1 = (i0 + 1).min(nx - 1);
    let tx = (fx - (i0 as f64)).clamp(0.0, 1.0);

    let mut ys = Vec::with_capacity(ny + 2);
    let mut us = Vec::with_capacity(ny + 2);
    ys.push(0.0);
    us.push(0.0);
    for (j, (&u0, &u1)) in grid[i0].iter().zip(&grid[i1]).enumerate() {
        ys.push((j as f64 + 0.5) * dy);
        us.push(u0 * (1.0 - tx) + u1 * tx);
    }
    ys.push(1.0);
    us.push(u_lid);

    for k in 0..(ys.len() - 1) {
        if y_query >= ys[k] && y_query <= ys[k + 1] {
            let t = (y_query - ys[k]) / (ys[k + 1] - ys[k]);
            return us[k] * (1.0 - t) + us[k + 1] * t;
        }
    }
    0.0
}

fn sample_cavity_profile_v(
    mesh: &VolumeMesh,
    v: &[f64],
    nx: usize,
    ny: usize,
    x_query: f64,
    y_query: f64,
) -> f64 {
    if x_query <= 0.0 || x_query >= 1.0 || y_query <= 0.0 || y_query >= 1.0 {
        return 0.0;
    }
    let dx = 1.0 / (nx as f64);
    let dy = 1.0 / (ny as f64);

    let mut grid = vec![vec![0.0_f64; ny]; nx];
    for (c, &v_val) in v.iter().enumerate().take(mesh.n_cells) {
        let [cx, cy, _] = mesh.cell_centroids[c];
        let x01 = cx + 0.5;
        let y01 = cy + 0.5;
        let i = ((x01 / dx).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let j = ((y01 / dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        grid[i][j] = v_val;
    }

    let fy = y_query / dy - 0.5;
    let j0 = (fy.floor() as isize).clamp(0, (ny - 1) as isize) as usize;
    let j1 = (j0 + 1).min(ny - 1);
    let ty = (fy - (j0 as f64)).clamp(0.0, 1.0);

    let mut xs = Vec::with_capacity(nx + 2);
    let mut vs = Vec::with_capacity(nx + 2);
    xs.push(0.0);
    vs.push(0.0);
    for (i, col) in grid.iter().enumerate() {
        xs.push((i as f64 + 0.5) * dx);
        vs.push(col[j0] * (1.0 - ty) + col[j1] * ty);
    }
    xs.push(1.0);
    vs.push(0.0);

    for k in 0..(xs.len() - 1) {
        if x_query >= xs[k] && x_query <= xs[k + 1] {
            let t = (x_query - xs[k]) / (xs[k + 1] - xs[k]);
            return vs[k] * (1.0 - t) + vs[k + 1] * t;
        }
    }
    0.0
}

/// Locate the primary clockwise vortex center via the discrete streamfunction
/// `psi(x, y) = integral_0^y u(x, eta) d_eta` (minimum `psi` inside `[0, 1]^2`).
fn locate_primary_vortex_center(
    mesh: &VolumeMesh,
    u: &[f64],
    nx: usize,
    ny: usize,
) -> (f64, f64, f64) {
    let dx = 1.0 / (nx as f64);
    let dy = 1.0 / (ny as f64);
    let mut u_grid = vec![vec![0.0_f64; ny]; nx];
    for (c, &u_val) in u.iter().enumerate().take(mesh.n_cells) {
        let [cx, cy, _] = mesh.cell_centroids[c];
        let i = (((cx + 0.5) / dx).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let j = (((cy + 0.5) / dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        u_grid[i][j] = u_val;
    }

    // Streamfunction at cell-top interfaces `y_j = (j + 1) * dy` for column `i`.
    let mut best_psi = f64::INFINITY;
    let mut best_x = 0.5;
    let mut best_y = 0.5;
    for (i, col) in u_grid.iter().enumerate() {
        let x_c = (i as f64 + 0.5) * dx;
        let mut psi = 0.0_f64;
        for (j, &u_val) in col.iter().enumerate() {
            psi += u_val * dy;
            let y_top = (j as f64 + 1.0) * dy;
            if psi < best_psi {
                best_psi = psi;
                best_x = x_c;
                best_y = y_top;
            }
        }
    }
    (best_x, best_y, best_psi)
}

/// Benchmark 2 (ADR-0004): Lid-Driven Cavity at Re = 100 (Ghia, Ghia & Shin 1982).
///
/// Enclosed 2D-extruded unit square cavity (`1 x 1` in XY, thin Z with `symmetry` front/back,
/// stationary left/right/bottom walls, moving top lid `u = [1, 0, 0]`, zero inlets/outlets).
#[test]
fn vv_ext_2_lid_driven_cavity_ghia_re100() {
    let nx = 32usize;
    let ny = 32usize;
    let toml = format!(
        r#"
name = "vv_ext_lid_driven_cavity_re100"

[geometry]
script = '''
cav = box(1.0, 1.0, 0.05)
  | tag("lid", faces="max_y")
  | tag("sym_front", faces="max_z")
  | tag("sym_back", faces="min_z")
'''

[fluid]
name = "cavity_fluid"
density = 1.0
viscosity = 0.01

[[patches]]
name = "lid"
kind = "wall"
velocity = [1.0, 0.0, 0.0]

[[patches]]
name = "sym_front"
kind = "symmetry"

[[patches]]
name = "sym_back"
kind = "symmetry"

[mesh]
strategy = "structured"
divisions = [{nx}, {ny}, 1]

[solver]
max_iterations = 800
residual_tolerance = 1e-5
relaxation_u = 0.7
relaxation_p = 0.3
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid enclosed cavity CaseSpec");
    let mesh = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");

    let t0 = Instant::now();
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("Lid-Driven Cavity solve succeeds");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert!(
        out.summary.converged,
        "Lid-Driven Cavity failed to converge: c={:.2e} u={:.2e} ({} iters)",
        out.summary.final_continuity_residual,
        out.summary.final_momentum_residual,
        out.summary.iterations
    );
    assert!(
        out.summary.final_continuity_residual < 1e-4,
        "continuity residual {:.2e} >= 1e-4",
        out.summary.final_continuity_residual
    );
    assert!(
        out.summary.mass_imbalance_pct < 1.0,
        "mass imbalance {:.4}% >= 1.0%",
        out.summary.mass_imbalance_pct
    );

    // Characteristic Reynolds number for enclosed cavity must be computed cleanly (Re = 100).
    let re = out
        .summary
        .reynolds_number
        .expect("enclosed cavity Re must be computed from moving wall & domain length");
    assert!(
        (re - 100.0).abs() < 5.0,
        "expected cavity Re ~= 100.0, got {re:.2}"
    );

    // Verify zero mass flux across the moving wall patch.
    let lid_stat = out
        .patch_stats
        .iter()
        .find(|p| p.name == "lid")
        .expect("lid patch stats present");
    assert!(
        lid_stat.mass_flow_kg_s.abs() < 1e-12,
        "moving lid must have zero normal mass flux, got {:.3e}",
        lid_stat.mass_flow_kg_s
    );

    // Primary vortex center in upper-right quadrant (Ghia exact: x = 0.617, y = 0.734, psi = -0.1034).
    let (vx, vy, psi_min) = locate_primary_vortex_center(&mesh, &out.fields.u, nx, ny);

    // Vertical centerline profile RMSE vs Ghia Table I & minimum u(0.5, y).
    let mut u_sq_err = 0.0_f64;
    let mut u_min_centerline = f64::INFINITY;
    for &(y, u_ghia) in GHIA_RE100_U_VERTICAL {
        let u_num = sample_cavity_profile_u(&mesh, &out.fields.u, nx, ny, 0.5, y, 1.0);
        if u_num < u_min_centerline {
            u_min_centerline = u_num;
        }
        let d = u_num - u_ghia;
        u_sq_err += d * d;
    }
    let u_rmse = (u_sq_err / (GHIA_RE100_U_VERTICAL.len() as f64)).sqrt();

    let mut v_sq_err = 0.0_f64;
    for &(x, v_ghia) in GHIA_RE100_V_HORIZONTAL {
        let v_num = sample_cavity_profile_v(&mesh, &out.fields.v, nx, ny, x, 0.5);
        let d = v_num - v_ghia;
        v_sq_err += d * d;
    }
    let v_rmse = (v_sq_err / (GHIA_RE100_V_HORIZONTAL.len() as f64)).sqrt();

    eprintln!(
        "[V&V Ext 2 Ghia Cavity Re=100] cells={} iters={} time={:.1}ms Re={:.1} cont={:.2e} vortex=({:.3},{:.3}) psi_min={:.4} u_min={:.4} u_RMSE={:.4} v_RMSE={:.4}",
        out.summary.n_cells,
        out.summary.iterations,
        elapsed_ms,
        re,
        out.summary.final_continuity_residual,
        vx,
        vy,
        psi_min,
        u_min_centerline,
        u_rmse,
        v_rmse,
    );

    assert!(
        (0.55..=0.70).contains(&vx) && (0.65..=0.80).contains(&vy),
        "primary vortex center ({vx:.3}, {vy:.3}) outside Ghia upper-right box [0.55..0.70] x [0.65..0.80]"
    );
    assert!(
        (-0.26..=-0.15).contains(&u_min_centerline),
        "minimum vertical centerline u(0.5, y) = {u_min_centerline:.4} outside [-0.26, -0.15] (Ghia: -0.2109)"
    );
    assert!(
        u_rmse < 0.02,
        "vertical centerline u RMSE vs Ghia 17-pt table = {u_rmse:.4} >= 0.02"
    );
    assert!(
        v_rmse < 0.02,
        "horizontal centerline v RMSE vs Ghia 17-pt table = {v_rmse:.4} >= 0.02"
    );
}

/// Seam test: Moving wall driven by a `BoundaryProfile` velocity `Physics Hook` on `PatchKind::Wall`
/// produces Couette shear flow with strictly zero normal wall flux.
#[test]
fn moving_wall_velocity_hook_drives_enclosed_couette_flow() {
    let toml = r#"
name = "moving_wall_hook_cavity"

[geometry]
script = '''
cav = box(1.0, 1.0, 0.05)
  | tag("lid", faces="max_y")
  | tag("sym_front", faces="max_z")
  | tag("sym_back", faces="min_z")
'''

[fluid]
density = 1.0
viscosity = 0.02

[[patches]]
name = "lid"
kind = "wall"
hook = "lid_vel_x"

[[patches]]
name = "sym_front"
kind = "symmetry"

[[patches]]
name = "sym_back"
kind = "symmetry"

[[hooks]]
name = "lid_vel_x"
target = "boundary_profile"
field = "velocity_x"
patch = "lid"
baseline = "u_lid"
[hooks.params]
u_lid = 0.5

[mesh]
strategy = "structured"
divisions = [12, 12, 1]

[solver]
max_iterations = 400
residual_tolerance = 1e-5
"#;

    let spec = CaseSpec::from_toml_str(toml).expect("valid moving-wall hook CaseSpec");
    let mesh = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("moving-wall hook solve succeeds");

    assert!(out.summary.converged, "moving-wall hook cavity did not converge");
    assert!(
        out.summary.max_velocity_m_s > 0.25,
        "expected moving-wall velocity hook to drive internal flow (max_u={:.4})",
        out.summary.max_velocity_m_s
    );
    let re = out.summary.reynolds_number.expect("Re computed");
    assert!((re - 25.0).abs() < 2.0, "expected Re ~= 25, got {re:.2}");
}

/// Benchmark 1A (ADR-0004): Method of Manufactured Solutions (MMS) — 2D Thermal Convection-Diffusion.
///
/// Domain: `[−0.5, 0.5] × [−0.5, 0.5] × [−0.05, 0.05]` (`L = 1.0`, `H = 1.0`), uniform flow
/// `u = (U0, 0, 0)` (slip walls on `±y`, symmetry on `±z`), manufactured temperature field:
/// `T(x, y) = T0 + dT * sin((pi/2) * (x + 0.5)) * cos(pi * y)`
/// which satisfies exact `T = T0` at inlet (`x = -0.5`) and walls (`y = ±0.5`), and exact
/// `dT/dx = 0` at outlet (`x = +0.5`), with non-zero streamwise convection and 2D conduction.
/// Verified across `8 -> 16 -> 32` refined grids for strictly decreasing `L2` error and order `p >= 0.85`.
#[test]
fn vv_ext_1a_mms_thermal_convection_diffusion_order_of_accuracy() {
    let lx = 1.0_f64;
    let ly = 1.0_f64;
    let lz = 0.1_f64;
    let rho = 1.0_f64;
    let mu = 0.01_f64;
    let cp = 10.0_f64;
    let k = 1.0_f64;
    let u0 = 0.5_f64; // Pe = rho * cp * u0 * L / k = 5.0 (both convection and diffusion active!)
    let t0 = 300.0_f64;
    let dt = 20.0_f64;

    // T(x, y) = 300 + 20 * sin(pi/2 * x + pi/4) * cos(pi * y)
    let exact = SinCosThermalField::new(t0, dt, [FRAC_PI_2, PI, 0.0], [PI / 4.0, 0.0, 0.0]);
    let q_expr = exact.thermal_source_expr([u0, 0.0, 0.0], rho, cp, k);

    let grids = [8usize, 16, 32];
    let mut hs = Vec::new();
    let mut l2s = Vec::new();
    let t_start = Instant::now();

    for &n in &grids {
        let toml = format!(
            r#"
name = "vv_ext_mms_thermal_{n}"

[geometry]
script = '''
dom = box({lx}, {ly}, {lz})
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("top_wall", faces="max_y")
  | tag("bot_wall", faces="min_y")
  | tag("sym_front", faces="max_z")
  | tag("sym_back", faces="min_z")
'''

[fluid]
name = "mms_fluid"
density = {rho}
viscosity = {mu}
specific_heat = {cp}
thermal_conductivity = {k}
reference_temperature = {t0}

[thermal]
enabled = true
initial_temperature = {t0}

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [{u0}, 0.0, 0.0]
temperature = {t0}

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "top_wall"
kind = "wall"
slip = true
temperature = {t0}

[[patches]]
name = "bot_wall"
kind = "wall"
slip = true
temperature = {t0}

[[patches]]
name = "sym_front"
kind = "symmetry"

[[patches]]
name = "sym_back"
kind = "symmetry"

[[hooks]]
name = "mms_heat_source"
target = "volumetric_source"
field = "heat_source"
baseline = "{q_expr}"

[mesh]
strategy = "structured"
divisions = [{n}, {n}, 1]

[solver]
max_iterations = 400
residual_tolerance = 1e-8
relaxation_u = 0.7
relaxation_p = 0.3
relaxation_t = 0.9
"#
        );

        let spec = CaseSpec::from_toml_str(&toml).expect("valid thermal MMS CaseSpec");
        let mesh = mesh_case(&spec);
        let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile MMS heat hook");
        let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
            .expect("thermal MMS solve succeeds");
        assert!(
            out.summary.converged,
            "thermal MMS grid {n} failed to converge"
        );
        let temp = out.fields.temp.as_ref().expect("temperature field present");
        let norms = compute_field_errors(&mesh, temp, &exact);
        assert!(norms.l2.is_finite() && norms.l1.is_finite() && norms.linf.is_finite());
        hs.push(lx / (n as f64));
        l2s.push(norms.l2);
    }

    let p_01 = observed_order(hs[0], l2s[0], hs[1], l2s[1]);
    let p_12 = observed_order(hs[1], l2s[1], hs[2], l2s[2]);
    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1e3;

    eprintln!(
        "[V&V Ext 1A MMS Thermal Conv-Diff] grids={grids:?} time={elapsed_ms:.1}ms L2=[{:.4e}, {:.4e}, {:.4e}] p_coarse={p_01:.3} p_fine={p_12:.3}",
        l2s[0], l2s[1], l2s[2]
    );

    assert!(
        l2s[1] < l2s[0] && l2s[2] < l2s[1],
        "MMS thermal L2 error must strictly decrease: {l2s:?}"
    );
    assert!(
        p_01 >= 0.85 && p_12 >= 1.5,
        "expected thermal MMS convergence order p_coarse >= 0.85 & p_fine >= 1.5, got p_01={p_01:.3}, p_12={p_12:.3}"
    );
}

/// Benchmark 1B (ADR-0004): Method of Manufactured Solutions (MMS) — Viscous Momentum Flow.
///
/// Exact divergence-free 2D parallel sinusoidal viscous channel flow:
/// `u(y) = U0 * cos(pi * y / H)`, `v = w = 0`, `p = 0`, on `y in [-H/2, H/2]` with no-slip walls
/// at `y = ±H/2` (`u = 0`), exact Dirichlet profile on inlet, zero-gradient outlet, and exact
/// manufactured volumetric momentum source `S_x(y) = mu * (pi / H)^2 * U0 * cos(pi * y / H)`.
#[test]
fn vv_ext_1b_mms_viscous_momentum_order_of_accuracy() {
    let lx = 0.4_f64;
    let ly = 1.0_f64;
    let lz = 0.1_f64;
    let rho = 1.0_f64;
    let mu = 0.05_f64;
    let u0 = 0.5_f64;

    // u(y) = u0 * cos(pi * y) = u0 * sin(0 * x + pi/2) * cos(pi * y) * cos(0 * z)
    let exact_u = SinCosThermalField::new(0.0, u0, [0.0, PI, 0.0], [FRAC_PI_2, 0.0, 0.0]);
    let inlet_expr = exact_u.value_expr();
    let mom_src_expr = exact_u.viscous_momentum_source_expr([0.0, 0.0, 0.0], rho, mu, 0.0);
    // Sanity-check exact manufactured field at wall & centerline.
    assert!(exact_u.value([0.0, 0.5, 0.0]).abs() < 1e-12);
    assert!((exact_u.value([0.0, 0.0, 0.0]) - u0).abs() < 1e-12);

    let grids = [8usize, 16, 32];
    let mut hs = Vec::new();
    let mut l2s = Vec::new();
    let t_start = Instant::now();

    for &ny in &grids {
        let toml = format!(
            r#"
name = "vv_ext_mms_viscous_{ny}"

[geometry]
script = '''
dom = box({lx}, {ly}, {lz})
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("top_wall", faces="max_y")
  | tag("bot_wall", faces="min_y")
  | tag("sym_front", faces="max_z")
  | tag("sym_back", faces="min_z")
'''

[fluid]
name = "mms_viscous_fluid"
density = {rho}
viscosity = {mu}

[[patches]]
name = "inlet"
kind = "inlet"
hook = "mms_inlet_u"

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "top_wall"
kind = "wall"

[[patches]]
name = "bot_wall"
kind = "wall"

[[patches]]
name = "sym_front"
kind = "symmetry"

[[patches]]
name = "sym_back"
kind = "symmetry"

[[hooks]]
name = "mms_inlet_u"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "{inlet_expr}"

[[hooks]]
name = "mms_mom_x"
target = "volumetric_source"
field = "momentum_source_x"
baseline = "{mom_src_expr}"

[mesh]
strategy = "structured"
divisions = [6, {ny}, 1]

[solver]
max_iterations = 400
residual_tolerance = 1e-8
relaxation_u = 0.7
relaxation_p = 0.3
"#
        );

        let spec = CaseSpec::from_toml_str(&toml).expect("valid viscous MMS CaseSpec");
        let mesh = mesh_case(&spec);
        let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile viscous MMS hooks");
        let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
            .expect("viscous MMS solve succeeds");
        assert!(
            out.summary.converged,
            "viscous MMS grid ny={ny} failed to converge"
        );
        let norms = compute_field_errors(&mesh, &out.fields.u, &exact_u);
        hs.push(ly / (ny as f64));
        l2s.push(norms.l2);
    }

    let p_01 = observed_order(hs[0], l2s[0], hs[1], l2s[1]);
    let p_12 = observed_order(hs[1], l2s[1], hs[2], l2s[2]);
    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1e3;

    eprintln!(
        "[V&V Ext 1B MMS Viscous Momentum] ny={grids:?} time={elapsed_ms:.1}ms L2=[{:.4e}, {:.4e}, {:.4e}] p_coarse={p_01:.3} p_fine={p_12:.3}",
        l2s[0], l2s[1], l2s[2]
    );

    assert!(
        l2s[1] < l2s[0] && l2s[2] < l2s[1],
        "MMS viscous L2 error must strictly decrease: {l2s:?}"
    );
    assert!(
        p_01 >= 0.85 && p_12 >= 1.5,
        "expected viscous MMS convergence order p_coarse >= 0.85 & p_fine >= 1.5, got p_01={p_01:.3}, p_12={p_12:.3}"
    );
}

#[derive(Clone, Copy)]
struct ParallelPlateGrid {
    nx: usize,
    nz: usize,
    lx: f64,
    hz: f64,
}

/// Extract `(t_bulk, t_wall_cell_avg)` at axial column `ix_target` of a `(nx, 1, nz)` parallel-plate
/// channel (`x` streamwise, `y` symmetry, `z` wall-normal between `-H/2` and `+H/2`).
fn sample_parallel_plate_station(
    mesh: &VolumeMesh,
    u: &[f64],
    temp: &[f64],
    grid: ParallelPlateGrid,
    ix_target: usize,
) -> (f64, f64) {
    let dx = grid.lx / (grid.nx as f64);
    let dz = grid.hz / (grid.nz as f64);
    let mut ut_sum = 0.0_f64;
    let mut u_sum = 0.0_f64;
    let mut t_bot = 0.0_f64;
    let mut t_top = 0.0_f64;
    let mut bot_seen = false;
    let mut top_seen = false;

    for c in 0..mesh.n_cells {
        let [cx, _, cz] = mesh.cell_centroids[c];
        let ix =
            (((cx + 0.5 * grid.lx) / dx).floor() as isize).clamp(0, (grid.nx - 1) as isize) as usize;
        if ix != ix_target {
            continue;
        }
        let iz =
            (((cz + 0.5 * grid.hz) / dz).floor() as isize).clamp(0, (grid.nz - 1) as isize) as usize;
        let uc = u[c].max(0.0);
        ut_sum += uc * temp[c] * mesh.cell_volumes[c];
        u_sum += uc * mesh.cell_volumes[c];
        if iz == 0 {
            t_bot = temp[c];
            bot_seen = true;
        }
        if iz == grid.nz - 1 {
            t_top = temp[c];
            top_seen = true;
        }
    }
    assert!(
        bot_seen && top_seen && u_sum > 0.0,
        "station ix={ix_target} missing wall/bulk samples"
    );
    (ut_sum / u_sum, 0.5 * (t_bot + t_top))
}

/// Benchmark 3A (ADR-0004): Thermal Graetz Problem — Parallel Plates with Constant Wall Heat Flux.
///
/// Fully developed laminar Poiseuille flow between parallel plates (`z in [-H/2, +H/2]`,
/// `symmetry` on Y sides, hydraulic diameter `D_h = 2H`) with symmetric constant wall heat
/// flux `q''` on both top and bottom plates. Analytical fully developed Nusselt number:
/// `Nu_inf = 140 / 17 = 8.2353` (Shah & London 1978).
#[test]
fn vv_ext_3a_thermal_graetz_constant_heat_flux_nusselt() {
    let lx = 0.24_f64;
    let ly = 0.02_f64;
    let hz = 0.02_f64; // D_h = 2 * H = 0.04 m
    let dh = 2.0 * hz;
    let rho = 1000.0_f64;
    let mu = 1.0e-3_f64;
    let cp = 1000.0_f64;
    let k = 1.0_f64;
    let u_mean = 0.002_f64; // Re_Dh = 80, Pr = 1.0 -> Pe_Dh = 80, x* = L/(Dh*Pe) = 0.075 > 0.05
    let t_in = 300.0_f64;
    let q_flux = 500.0_f64;
    let nx = 32usize;
    let nz = 20usize;
    let dz = hz / (nz as f64);

    let toml = format!(
        r#"
name = "vv_ext_graetz_const_flux"

[geometry]
script = '''
chan = box({lx}, {ly}, {hz})
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("top_plate", faces="max_z")
  | tag("bot_plate", faces="min_z")
  | tag("sym_front", faces="max_y")
  | tag("sym_back", faces="min_y")
'''

[fluid]
name = "graetz_fluid"
density = {rho}
viscosity = {mu}
specific_heat = {cp}
thermal_conductivity = {k}
reference_temperature = {t_in}

[thermal]
enabled = true
initial_temperature = {t_in}

[[patches]]
name = "inlet"
kind = "inlet"
hook = "poiseuille_2d"
temperature = {t_in}

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "top_plate"
kind = "wall"
heat_flux = {q_flux}

[[patches]]
name = "bot_plate"
kind = "wall"
heat_flux = {q_flux}

[[patches]]
name = "sym_front"
kind = "symmetry"

[[patches]]
name = "sym_back"
kind = "symmetry"

[[hooks]]
name = "poiseuille_2d"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "1.5 * u_mean * max(0.0, 1.0 - (2.0 * z / H) * (2.0 * z / H))"
[hooks.params]
u_mean = {u_mean}
H = {hz}

[mesh]
strategy = "structured"
divisions = [{nx}, 1, {nz}]

[solver]
max_iterations = 500
residual_tolerance = 1e-6
relaxation_u = 0.7
relaxation_p = 0.3
relaxation_t = 0.9
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid Graetz const-flux CaseSpec");
    let mesh = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");

    let t0 = Instant::now();
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("Graetz const-flux solve succeeds");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert!(out.summary.converged, "Graetz const-flux did not converge");
    assert!(
        out.summary.mass_imbalance_pct < 1.0,
        "mass imbalance {:.4}% >= 1.0%",
        out.summary.mass_imbalance_pct
    );
    let energy_err_pct = out
        .summary
        .energy_imbalance_pct
        .expect("energy imbalance computed");
    assert!(
        energy_err_pct < 1.0,
        "energy imbalance {energy_err_pct:.4}% >= 1.0%"
    );

    let temp = out.fields.temp.as_ref().expect("temp field present");
    // Sample well inside the thermally developed zone (x/L ~= 0.85, x* ~= 0.064) away from outlet zero-grad edge.
    let ix_eval = (nx * 85) / 100;
    let plate_grid = ParallelPlateGrid { nx, nz, lx, hz };
    let (t_bulk, t_wall_cell) =
        sample_parallel_plate_station(&mesh, &out.fields.u, temp, plate_grid, ix_eval);
    let t_wall = t_wall_cell + q_flux * (0.5 * dz) / k;
    let nu_num = compute_nusselt_constant_flux(q_flux, t_wall, t_bulk, dh, k);
    let nu_err_pct =
        100.0 * (nu_num - NU_PARALLEL_PLATES_CONST_FLUX).abs() / NU_PARALLEL_PLATES_CONST_FLUX;

    eprintln!(
        "[V&V Ext 3A Graetz Const-Flux] cells={} iters={} time={elapsed_ms:.1}ms Nu={nu_num:.3} (anal={NU_PARALLEL_PLATES_CONST_FLUX:.3} err={nu_err_pct:.2}%) E_err={energy_err_pct:.4}%",
        out.summary.n_cells, out.summary.iterations
    );

    assert!(
        nu_err_pct < 2.0,
        "Graetz const-flux Nu error {nu_err_pct:.2}% >= 2.0% (got {nu_num:.3}, analytical {NU_PARALLEL_PLATES_CONST_FLUX:.3})"
    );
}

/// Benchmark 3B (ADR-0004): Thermal Graetz Problem — Parallel Plates with Constant Wall Temperature.
///
/// Same fully developed parallel-plate channel with isothermal walls `T_w = 350 K` (`T_in = 300 K`).
/// Analytical fully developed asymptotic Nusselt number: `Nu_inf = 7.5407` (Shah & London 1978).
#[test]
fn vv_ext_3b_thermal_graetz_constant_wall_temp_nusselt() {
    let lx = 0.20_f64;
    let ly = 0.02_f64;
    let hz = 0.02_f64; // D_h = 2 * H = 0.04 m
    let dh = 2.0 * hz;
    let rho = 1000.0_f64;
    let mu = 1.0e-3_f64;
    let cp = 1000.0_f64;
    let k = 1.0_f64;
    let u_mean = 0.002_f64; // Pe_Dh = 80, x*_out = 0.0625
    let t_in = 300.0_f64;
    let t_wall = 350.0_f64;
    let nx = 32usize;
    let nz = 20usize;
    let dz = hz / (nz as f64);

    let toml = format!(
        r#"
name = "vv_ext_graetz_const_temp"

[geometry]
script = '''
chan = box({lx}, {ly}, {hz})
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("top_plate", faces="max_z")
  | tag("bot_plate", faces="min_z")
  | tag("sym_front", faces="max_y")
  | tag("sym_back", faces="min_y")
'''

[fluid]
name = "graetz_fluid"
density = {rho}
viscosity = {mu}
specific_heat = {cp}
thermal_conductivity = {k}
reference_temperature = {t_in}

[thermal]
enabled = true
initial_temperature = {t_in}

[[patches]]
name = "inlet"
kind = "inlet"
hook = "poiseuille_2d"
temperature = {t_in}

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "top_plate"
kind = "wall"
temperature = {t_wall}

[[patches]]
name = "bot_plate"
kind = "wall"
temperature = {t_wall}

[[patches]]
name = "sym_front"
kind = "symmetry"

[[patches]]
name = "sym_back"
kind = "symmetry"

[[hooks]]
name = "poiseuille_2d"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "1.5 * u_mean * max(0.0, 1.0 - (2.0 * z / H) * (2.0 * z / H))"
[hooks.params]
u_mean = {u_mean}
H = {hz}

[mesh]
strategy = "structured"
divisions = [{nx}, 1, {nz}]

[solver]
max_iterations = 500
residual_tolerance = 1e-6
relaxation_u = 0.7
relaxation_p = 0.3
relaxation_t = 0.9
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid Graetz const-temp CaseSpec");
    let mesh = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");

    let t0 = Instant::now();
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("Graetz const-temp solve succeeds");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert!(out.summary.converged, "Graetz const-temp did not converge");
    assert!(out.summary.mass_imbalance_pct < 1.0);
    let energy_err_pct = out
        .summary
        .energy_imbalance_pct
        .expect("energy imbalance computed");
    assert!(
        energy_err_pct < 1.0,
        "energy imbalance {energy_err_pct:.4}% >= 1.0%"
    );

    let temp = out.fields.temp.as_ref().expect("temp field present");
    let ix_eval = (nx * 75) / 100; // x/L = 0.75 -> x* = 0.047 (fully developed, well before outlet)
    let plate_grid = ParallelPlateGrid { nx, nz, lx, hz };
    let (t_bulk, t_wall_cell) =
        sample_parallel_plate_station(&mesh, &out.fields.u, temp, plate_grid, ix_eval);
    let q_wall_local = k * (t_wall - t_wall_cell) / (0.5 * dz);
    let nu_local = compute_nusselt_constant_temp(q_wall_local, t_wall, t_bulk, dh, k);
    let nu_err_pct =
        100.0 * (nu_local - NU_PARALLEL_PLATES_CONST_TEMP).abs() / NU_PARALLEL_PLATES_CONST_TEMP;

    // Cross-check via LMTD over the developed sub-interval [0.55*L, 0.85*L].
    let ix1 = (nx * 55) / 100;
    let ix2 = (nx * 85) / 100;
    let (tb1, _) = sample_parallel_plate_station(&mesh, &out.fields.u, temp, plate_grid, ix1);
    let (tb2, _) = sample_parallel_plate_station(&mesh, &out.fields.u, temp, plate_grid, ix2);
    let dx = lx / (nx as f64);
    let m_dot = out.summary.mass_flow_in_kg_s;
    let q_seg = m_dot * cp * (tb2 - tb1);
    let area_seg = 2.0 * ly * ((ix2 - ix1) as f64) * dx;
    let nu_lmtd = compute_nusselt_lmtd(q_seg, area_seg, t_wall, tb1, tb2, dh, k);
    let nu_lmtd_err_pct =
        100.0 * (nu_lmtd - NU_PARALLEL_PLATES_CONST_TEMP).abs() / NU_PARALLEL_PLATES_CONST_TEMP;

    eprintln!(
        "[V&V Ext 3B Graetz Const-Temp] cells={} iters={} time={elapsed_ms:.1}ms Nu_local={nu_local:.3} (err={nu_err_pct:.2}%) Nu_lmtd={nu_lmtd:.3} (err={nu_lmtd_err_pct:.2}%) (anal={NU_PARALLEL_PLATES_CONST_TEMP:.3}) E_err={energy_err_pct:.4}%",
        out.summary.n_cells, out.summary.iterations
    );

    assert!(
        nu_err_pct < 2.0,
        "Graetz const-temp local Nu error {nu_err_pct:.2}% >= 2.0% (got {nu_local:.3}, analytical {NU_PARALLEL_PLATES_CONST_TEMP:.3})"
    );
    assert!(
        nu_lmtd_err_pct < 5.0,
        "Graetz const-temp LMTD Nu error {nu_lmtd_err_pct:.2}% >= 5.0% (got {nu_lmtd:.3}, analytical {NU_PARALLEL_PLATES_CONST_TEMP:.3})"
    );
}

struct BackstepMeshConfig {
    nx_up: usize,
    nx_down: usize,
    ny_step: usize,
    ny_inlet: usize,
    l_up: f64,
    l_down: f64,
    s_height: f64,
    h_inlet: f64,
    dz: f64,
}

/// Build an exact 0-degree non-orthogonal 2D-extruded L-shaped hexahedral `VolumeMesh` for a
/// backward-facing step (`x in [-l_up, l_down]`, step of height `s` on `x in [-l_up, 0], y in [0, s]`,
/// inlet channel `y in [s, s + h]`, downstream channel `y in [0, s + h]`, thickness `dz` in Z).
fn build_backward_facing_step_mesh(
    cfg: &BackstepMeshConfig,
) -> (VolumeMesh, Vec<Option<usize>>, Vec<f64>) {
    let BackstepMeshConfig {
        nx_up,
        nx_down,
        ny_step,
        ny_inlet,
        l_up,
        l_down,
        s_height,
        h_inlet,
        dz,
    } = *cfg;
    let nx_tot = nx_up + nx_down;
    let ny_tot = ny_step + ny_inlet;

    let mut xs = Vec::with_capacity(nx_tot + 1);
    for i in 0..=nx_up {
        xs.push(-l_up + l_up * (i as f64) / (nx_up as f64));
    }
    for i in 1..=nx_down {
        xs.push(l_down * (i as f64) / (nx_down as f64));
    }

    let mut ys = Vec::with_capacity(ny_tot + 1);
    for j in 0..=ny_step {
        ys.push(s_height * (j as f64) / (ny_step as f64));
    }
    for j in 1..=ny_inlet {
        ys.push(s_height + h_inlet * (j as f64) / (ny_inlet as f64));
    }
    let zs = [0.0, dz];

    let is_active = |i: usize, j: usize| -> bool { i >= nx_up || j >= ny_step };

    // Assign sequential cell indices in row-major (j, i) order so owner < neighbour always holds.
    let mut cell_id = vec![None::<usize>; nx_tot * ny_tot];
    let mut n_cells = 0usize;
    for j in 0..ny_tot {
        for i in 0..nx_tot {
            if is_active(i, j) {
                cell_id[j * nx_tot + i] = Some(n_cells);
                n_cells += 1;
            }
        }
    }
    let cid = |i: usize, j: usize| -> Option<usize> { cell_id[j * nx_tot + i] };

    // Compact active vertex table so every stored vertex belongs to an active cell.
    let mut pt_map = vec![None::<usize>; (nx_tot + 1) * (ny_tot + 1) * 2];
    let mut points: Vec<[f64; 3]> = Vec::new();
    let pt_flat = |i: usize, j: usize, k: usize| -> usize {
        (k * (ny_tot + 1) + j) * (nx_tot + 1) + i
    };
    let mut get_pt = |i: usize, j: usize, k: usize| -> usize {
        let slot = pt_flat(i, j, k);
        if let Some(id) = pt_map[slot] {
            id
        } else {
            let id = points.len();
            points.push([xs[i], ys[j], zs[k]]);
            pt_map[slot] = Some(id);
            id
        }
    };

    let mut faces: Vec<Vec<usize>> = Vec::new();
    let mut owner: Vec<usize> = Vec::new();
    let mut neighbour: Vec<usize> = Vec::new();

    // 1. Internal faces first (owner < neighbour, Sf pointing owner -> neighbour).
    // +X internal faces between (i, j) and (i + 1, j).
    for j in 0..ny_tot {
        for i in 0..(nx_tot - 1) {
            if let (Some(o), Some(nb)) = (cid(i, j), cid(i + 1, j)) {
                faces.push(vec![
                    get_pt(i + 1, j, 0),
                    get_pt(i + 1, j + 1, 0),
                    get_pt(i + 1, j + 1, 1),
                    get_pt(i + 1, j, 1),
                ]);
                owner.push(o);
                neighbour.push(nb);
            }
        }
    }
    // +Y internal faces between (i, j) and (i, j + 1).
    for j in 0..(ny_tot - 1) {
        for i in 0..nx_tot {
            if let (Some(o), Some(nb)) = (cid(i, j), cid(i, j + 1)) {
                faces.push(vec![
                    get_pt(i, j + 1, 0),
                    get_pt(i, j + 1, 1),
                    get_pt(i + 1, j + 1, 1),
                    get_pt(i + 1, j + 1, 0),
                ]);
                owner.push(o);
                neighbour.push(nb);
            }
        }
    }

    // 2. Contiguous boundary patches (outward-oriented normals).
    let mut patches: Vec<MeshPatch> = Vec::new();

    // Patch: inlet (-X at i = 0, j in ny_step..ny_tot)
    let inlet_start = faces.len();
    for j in ny_step..ny_tot {
        if let Some(o) = cid(0, j) {
            faces.push(vec![
                get_pt(0, j, 0),
                get_pt(0, j, 1),
                get_pt(0, j + 1, 1),
                get_pt(0, j + 1, 0),
            ]);
            owner.push(o);
        }
    }
    patches.push(MeshPatch {
        name: "inlet".to_string(),
        kind: PatchKind::Inlet,
        start_face: inlet_start,
        n_faces: faces.len() - inlet_start,
        area: 0.0,
    });

    // Patch: outlet (+X at i = nx_tot - 1, j in 0..ny_tot)
    let outlet_start = faces.len();
    for j in 0..ny_tot {
        if let Some(o) = cid(nx_tot - 1, j) {
            faces.push(vec![
                get_pt(nx_tot, j, 0),
                get_pt(nx_tot, j + 1, 0),
                get_pt(nx_tot, j + 1, 1),
                get_pt(nx_tot, j, 1),
            ]);
            owner.push(o);
        }
    }
    patches.push(MeshPatch {
        name: "outlet".to_string(),
        kind: PatchKind::Outlet,
        start_face: outlet_start,
        n_faces: faces.len() - outlet_start,
        area: 0.0,
    });

    // Patch: walls (top, bottom downstream, inlet floor, vertical step face)
    let wall_start = faces.len();
    // Bottom wall downstream (-Y at j = 0, i in nx_up..nx_tot)
    for i in nx_up..nx_tot {
        if let Some(o) = cid(i, 0) {
            faces.push(vec![
                get_pt(i, 0, 0),
                get_pt(i + 1, 0, 0),
                get_pt(i + 1, 0, 1),
                get_pt(i, 0, 1),
            ]);
            owner.push(o);
        }
    }
    // Upstream inlet floor (-Y at j = ny_step, i in 0..nx_up)
    for i in 0..nx_up {
        if let Some(o) = cid(i, ny_step) {
            faces.push(vec![
                get_pt(i, ny_step, 0),
                get_pt(i + 1, ny_step, 0),
                get_pt(i + 1, ny_step, 1),
                get_pt(i, ny_step, 1),
            ]);
            owner.push(o);
        }
    }
    // Vertical step wall (-X at i = nx_up, j in 0..ny_step)
    for j in 0..ny_step {
        if let Some(o) = cid(nx_up, j) {
            faces.push(vec![
                get_pt(nx_up, j, 0),
                get_pt(nx_up, j, 1),
                get_pt(nx_up, j + 1, 1),
                get_pt(nx_up, j + 1, 0),
            ]);
            owner.push(o);
        }
    }
    // Top wall (+Y at j = ny_tot - 1, i in 0..nx_tot)
    for i in 0..nx_tot {
        if let Some(o) = cid(i, ny_tot - 1) {
            faces.push(vec![
                get_pt(i, ny_tot, 0),
                get_pt(i, ny_tot, 1),
                get_pt(i + 1, ny_tot, 1),
                get_pt(i + 1, ny_tot, 0),
            ]);
            owner.push(o);
        }
    }
    patches.push(MeshPatch {
        name: "walls".to_string(),
        kind: PatchKind::Wall,
        start_face: wall_start,
        n_faces: faces.len() - wall_start,
        area: 0.0,
    });

    // Patch: sym_back (-Z at k = 0)
    let sym_back_start = faces.len();
    for j in 0..ny_tot {
        for i in 0..nx_tot {
            if let Some(o) = cid(i, j) {
                faces.push(vec![
                    get_pt(i, j, 0),
                    get_pt(i, j + 1, 0),
                    get_pt(i + 1, j + 1, 0),
                    get_pt(i + 1, j, 0),
                ]);
                owner.push(o);
            }
        }
    }
    patches.push(MeshPatch {
        name: "sym_back".to_string(),
        kind: PatchKind::Symmetry,
        start_face: sym_back_start,
        n_faces: faces.len() - sym_back_start,
        area: 0.0,
    });

    // Patch: sym_front (+Z at k = 1)
    let sym_front_start = faces.len();
    for j in 0..ny_tot {
        for i in 0..nx_tot {
            if let Some(o) = cid(i, j) {
                faces.push(vec![
                    get_pt(i, j, 1),
                    get_pt(i + 1, j, 1),
                    get_pt(i + 1, j + 1, 1),
                    get_pt(i, j + 1, 1),
                ]);
                owner.push(o);
            }
        }
    }
    patches.push(MeshPatch {
        name: "sym_front".to_string(),
        kind: PatchKind::Symmetry,
        start_face: sym_front_start,
        n_faces: faces.len() - sym_front_start,
        area: 0.0,
    });

    let mesh = VolumeMesh::from_topology_validated(
        points,
        faces,
        owner,
        neighbour,
        n_cells,
        vec![CellKind::Hex; n_cells],
        patches,
    )
    .expect("valid orthogonal L-shaped backward-facing step VolumeMesh");

    (mesh, cell_id, xs)
}

/// Benchmark 4 (ADR-0004): Laminar Backward-Facing Step at Re = 100 (Armaly et al. 1983 / Gartling).
///
/// 2D-extruded L-shaped channel with step height `S = 1.0`, inlet height `h = S = 1.0`,
/// expansion ratio `ER = H / h = 2.0`, parabolic inlet velocity (`U_mean = 1.0`),
/// `Re = rho * U_mean * (2h) / mu = 100`, no-slip walls, zero-gradient outlet, and symmetry Z faces.
/// Verifies clean SIMPLE convergence, mass conservation `< 1%`, physical flow separation (`u < 0`
/// immediately behind the step), and primary reattachment length `X_r / S in [2.0, 4.5]`.
#[test]
fn vv_ext_4_laminar_backward_facing_step_re100() {
    let s_height = 1.0_f64;
    let h_inlet = 1.0_f64;
    let l_up = 2.0_f64;
    let l_down = 12.0_f64;
    let dz = 0.1_f64;
    let nx_up = 10usize;
    let nx_down = 60usize;
    let ny_step = 12usize;
    let ny_inlet = 12usize;
    let nx_tot = nx_up + nx_down;

    let rho = 1.0_f64;
    let u_mean = 1.0_f64;
    let mu = 0.02_f64; // Re = rho * u_mean * (2 * h_inlet) / mu = 100.0

    let (mesh, cell_id, _xs) = build_backward_facing_step_mesh(&BackstepMeshConfig {
        nx_up,
        nx_down,
        ny_step,
        ny_inlet,
        l_up,
        l_down,
        s_height,
        h_inlet,
        dz,
    });
    let report = mesh.validate().expect("backstep mesh validation");
    assert!(
        report.max_non_orthogonality_deg < 1e-9,
        "expected exact 0-deg non-orthogonality, got {:.4}",
        report.max_non_orthogonality_deg
    );

    let toml = format!(
        r#"
name = "vv_ext_backward_facing_step_re100"

[geometry]
script = "box(1, 1, 1)"

[fluid]
name = "bfs_fluid"
density = {rho}
viscosity = {mu}

[[patches]]
name = "inlet"
kind = "inlet"
hook = "bfs_parabolic_inlet"

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "walls"
kind = "wall"

[[patches]]
name = "sym_back"
kind = "symmetry"

[[patches]]
name = "sym_front"
kind = "symmetry"

[[hooks]]
name = "bfs_parabolic_inlet"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "6.0 * u_mean * max(0.0, (y - S) * (S + H_in - y) / (H_in * H_in))"
[hooks.params]
u_mean = {u_mean}
S = {s_height}
H_in = {h_inlet}

[solver]
max_iterations = 800
residual_tolerance = 1e-5
relaxation_u = 0.65
relaxation_p = 0.25
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid backstep CaseSpec");
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile backstep hooks");

    let t0 = Instant::now();
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("backward-facing step solve succeeds");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert!(
        out.summary.converged,
        "Backstep did not converge: c={:.2e} u={:.2e} ({} iters)",
        out.summary.final_continuity_residual,
        out.summary.final_momentum_residual,
        out.summary.iterations
    );
    assert!(
        out.summary.mass_imbalance_pct < 1.0,
        "Backstep mass imbalance {:.4}% >= 1.0%",
        out.summary.mass_imbalance_pct
    );

    // Inspect bottom-wall adjacent cells (j = 0, i in nx_up..nx_tot) behind the step (x > 0).
    let mut bottom_samples: Vec<(f64, f64)> = Vec::with_capacity(nx_down);
    for slot in cell_id.iter().take(nx_tot).skip(nx_up) {
        let c = slot.expect("downstream bottom cell active");
        bottom_samples.push((mesh.cell_centroids[c][0], out.fields.u[c]));
    }

    let u_min_behind_step = bottom_samples
        .iter()
        .take(nx_down / 2)
        .map(|&(_, u)| u)
        .fold(f64::INFINITY, f64::min);
    assert!(
        u_min_behind_step < -0.01,
        "expected negative streamwise velocity behind step confirming flow separation, got u_min={u_min_behind_step:.5}"
    );

    // Find primary reattachment point X_r where near-wall u crosses from <= 0 to > 0.
    let mut x_reattach: Option<f64> = None;
    for pair in bottom_samples.windows(2) {
        let (x0, u0) = pair[0];
        let (x1, u1) = pair[1];
        if u0 <= 0.0 && u1 > 0.0 {
            let t = -u0 / (u1 - u0);
            x_reattach = Some(x0 + t * (x1 - x0));
            break;
        }
    }
    let xr = x_reattach.expect("reattachment zero-crossing not found along bottom wall");
    let xr_over_s = xr / s_height;

    eprintln!(
        "[V&V Ext 4 Backstep Re=100] cells={} iters={} time={elapsed_ms:.1}ms m_err={:.4}% u_min_recirc={u_min_behind_step:.4} Xr/S={xr_over_s:.3} (lit ~3.0)",
        out.summary.n_cells, out.summary.iterations, out.summary.mass_imbalance_pct
    );

    assert!(
        (2.4..=3.4).contains(&xr_over_s),
        "Backstep reattachment length X_r/S = {xr_over_s:.3} outside laminar Re=100 band [2.4, 3.4]"
    );
}

/// Seam test: A moving wall whose configured velocity includes an unintended normal component
/// projects strictly onto the wall tangent plane with zero normal mass leakage.
#[test]
fn moving_wall_projects_out_normal_velocity_for_zero_wall_flux() {
    let toml = r#"
name = "moving_wall_normal_projection"

[geometry]
script = '''
cav = box(1.0, 1.0, 0.05)
  | tag("lid", faces="max_y")
  | tag("sym_front", faces="max_z")
  | tag("sym_back", faces="min_z")
'''

[fluid]
density = 1.0
viscosity = 0.02

[[patches]]
name = "lid"
kind = "wall"
velocity = [0.8, 0.4, 0.0]

[[patches]]
name = "sym_front"
kind = "symmetry"

[[patches]]
name = "sym_back"
kind = "symmetry"

[mesh]
strategy = "structured"
divisions = [10, 10, 1]

[solver]
max_iterations = 400
residual_tolerance = 1e-5
"#;

    let spec = CaseSpec::from_toml_str(toml).expect("valid moving-wall CaseSpec");
    let mesh = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("moving-wall solve succeeds");

    assert!(out.summary.converged, "cavity did not converge");
    assert!(out.summary.mass_imbalance_pct < 1e-3);
    let lid = out
        .patch_stats
        .iter()
        .find(|p| p.name == "lid")
        .expect("lid stats present");
    assert!(
        lid.mass_flow_kg_s.abs() < 1e-12,
        "wall must remain impermeable (mass_flow={:.3e})",
        lid.mass_flow_kg_s
    );
    assert!(
        (lid.avg_velocity_m_s - 0.8).abs() < 1e-9,
        "expected tangential speed 0.8 m/s after projecting out normal 0.4, got {:.6}",
        lid.avg_velocity_m_s
    );
    assert!(
        out.warnings.is_empty(),
        "moving wall with nonzero tangential velocity should not warn: {:?}",
        out.warnings
    );

    // Purely normal velocity [0, 1, 0] on max_y lid projects to zero tangential velocity -> emit warning
    let normal_only_toml = toml.replace("velocity = [0.8, 0.4, 0.0]", "velocity = [0.0, 1.0, 0.0]");
    let norm_spec = CaseSpec::from_toml_str(&normal_only_toml).expect("parse normal-only lid");
    let norm_mesh = mesh_case(&norm_spec);
    let norm_hooks = CompiledHookSet::compile(&norm_spec.hooks).expect("compile hooks");
    let norm_out = solve_screening(&norm_spec, &norm_mesh, &norm_hooks, HookVariant::Baseline)
        .expect("normal-only lid solve succeeds");
    assert!(
        norm_out
            .warnings
            .iter()
            .any(|w| w.contains("lid") && w.contains("tangential")),
        "expected moving-wall zero-tangential warning, got: {:?}",
        norm_out.warnings
    );
}

/// Seam test: Enclosed thermal conduction domain (zero inlets/outlets) with volumetric heat source
/// and isothermal walls conserves steady thermal energy (`|Q_vol + Q_wall| / |Q_vol| < 1%`) and
/// matches the manufactured cosine solution `T(x, y) = 300 + 15 * cos(pi * x) * cos(pi * y)`.
#[test]
fn enclosed_thermal_conduction_mms_conserves_energy() {
    let t0 = 300.0_f64;
    let k = 1.5_f64;
    // cos(pi*x) = sin(pi*x + pi/2)
    let exact = SinCosThermalField::new(t0, 15.0, [PI, PI, 0.0], [FRAC_PI_2, 0.0, 0.0]);
    let q_expr = exact.thermal_source_expr([0.0, 0.0, 0.0], 1.0, 100.0, k);

    let toml = format!(
        r#"
name = "enclosed_thermal_mms"

[geometry]
script = '''
box(1.0, 1.0, 0.1)
  | tag("wall_left", faces="min_x")
  | tag("wall_right", faces="max_x")
  | tag("wall_bot", faces="min_y")
  | tag("wall_top", faces="max_y")
  | tag("sym_front", faces="max_z")
  | tag("sym_back", faces="min_z")
'''

[fluid]
density = 1.0
viscosity = 0.05
specific_heat = 100.0
thermal_conductivity = {k}
reference_temperature = {t0}

[thermal]
enabled = true
initial_temperature = {t0}

[[patches]]
name = "wall_left"
kind = "wall"
temperature = {t0}

[[patches]]
name = "wall_right"
kind = "wall"
temperature = {t0}

[[patches]]
name = "wall_bot"
kind = "wall"
temperature = {t0}

[[patches]]
name = "wall_top"
kind = "wall"
temperature = {t0}

[[patches]]
name = "sym_front"
kind = "symmetry"

[[patches]]
name = "sym_back"
kind = "symmetry"

[[hooks]]
name = "zero_mom"
target = "volumetric_source"
field = "momentum_source_x"
baseline = "0.0"

[[hooks]]
name = "mms_q"
target = "volumetric_source"
field = "heat_source"
baseline = "{q_expr}"

[mesh]
strategy = "structured"
divisions = [16, 16, 1]

[solver]
max_iterations = 300
residual_tolerance = 1e-8
relaxation_t = 0.9
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid enclosed thermal MMS CaseSpec");
    let mesh = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("enclosed thermal MMS solve succeeds");

    assert!(out.summary.converged, "enclosed thermal MMS did not converge");
    let e_err = out
        .summary
        .energy_imbalance_pct
        .expect("energy_imbalance_pct computed");
    assert!(
        e_err < 1.0,
        "enclosed thermal energy balance error {e_err:.4}% >= 1.0%"
    );
    let temp = out.fields.temp.as_ref().expect("temp present");
    let norms = compute_field_errors(&mesh, temp, &exact);
    assert!(
        norms.l2 < 0.05,
        "enclosed thermal MMS L2 error {:.4e} >= 0.05",
        norms.l2
    );
}




