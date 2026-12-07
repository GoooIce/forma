//! Mandatory ADR-0003 Quantitative Verification & Validation (V&V) benchmark suite
//! for the pure-Rust `forma-cfd` Screening Solver.

use forma_cfd::{
    bind_case_geometry, compare_runs, emit_fluent_udf_pair, emit_openfoam_coded_hooks_pair,
    generate_volume_mesh, lint_fluent_udf, render_residuals_svg, sample_field_slice,
    solve_both_variants, solve_screening, CaseSpec, ChartOptions, CompiledHookSet, FieldQuantity,
    HookVariant, MeshOutcome, MesherKind, SliceOptions, SlicePlane,
};
use std::f64::consts::PI;
use std::time::Instant;

fn mesh_case(spec: &CaseSpec) -> (forma_cfd::VolumeMesh, MesherKind) {
    let bound = bind_case_geometry(spec, None).expect("bind CaseSpec geometry");
    match generate_volume_mesh(&bound, &spec.mesh).expect("generate VolumeMesh") {
        MeshOutcome::Ready {
            mesh, mesher_kind, ..
        } => (mesh, mesher_kind),
        MeshOutcome::Fallback { reason, .. } => {
            panic!("expected quality-gated VolumeMesh, got fallback: {reason}");
        }
    }
}

/// V&V 1 (ADR-0003): 3D laminar Hagen-Poiseuille circular pipe flow on the 5-block O-grid hex mesh.
///
/// Analytical solutions for fully developed laminar pipe flow of radius `R`, length `L`,
/// viscosity `mu`, mean velocity `u_mean`, volumetric flow rate `Q = pi * R^2 * u_mean`:
/// - `u(r) = 2 * u_mean * (1 - r^2 / R^2)` -> centerline `u_max = 2 * u_mean`
/// - `delta_P = 8 * mu * L * Q / (pi * R^4) = 8 * mu * L * u_mean / R^2`
#[test]
fn vv1_laminar_poiseuille_circular_pipe_matches_analytical_within_5_pct() {
    let radius = 0.05_f64; // D = 0.10 m
    let length = 1.0_f64; // L/D = 10
    let rho = 998.2_f64;
    let mu = 1.002e-3_f64;
    let u_mean = 0.001_f64; // Re = rho * u_mean * D / mu ~= 99.6 (laminar)

    let toml = format!(
        r#"
name = "vv1_poiseuille_pipe"

[geometry]
script = '''
pipe = cyl({radius}, {length}, segs=32, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
name = "water"
density = {rho}
viscosity = {mu}

[[patches]]
name = "inlet"
kind = "inlet"
hook = "parabolic_inlet"

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[hooks]]
name = "parabolic_inlet"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "2.0 * u_mean * max(0.0, 1.0 - (y * y + z * z) / (R * R))"
[hooks.params]
u_mean = {u_mean}
R = {radius}

[mesh]
strategy = "structured"
circumferential_divisions = 24
radial_divisions = 6
axial_divisions = 16

[solver]
max_iterations = 400
residual_tolerance = 1e-6
relaxation_u = 0.7
relaxation_p = 0.3
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid Poiseuille CaseSpec");
    let (mesh, mesher_kind) = mesh_case(&spec);
    assert_eq!(mesher_kind, MesherKind::StructuredPipeOGrid);

    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let t0 = Instant::now();
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("Poiseuille solve succeeds");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert!(
        out.summary.converged,
        "expected convergence, final residuals: c={:.2e} u={:.2e} ({} iters)",
        out.summary.final_continuity_residual,
        out.summary.final_momentum_residual,
        out.summary.iterations
    );
    assert!(
        out.summary.mass_imbalance_pct < 1.0,
        "mass imbalance {:.4}% >= 1.0%",
        out.summary.mass_imbalance_pct
    );

    // Analytical Hagen-Poiseuille pressure drop using actual discrete flow rate Q = m_in / rho,
    // plus cross-check against nominal Q = pi * R^2 * u_mean.
    let q_actual = out.summary.mass_flow_in_kg_s / rho;
    let dp_analytical_q = 8.0 * mu * length * q_actual / (PI * radius.powi(4));
    let dp_analytical_nom = 8.0 * mu * length * u_mean / (radius * radius);
    let dp_err_q_pct =
        100.0 * (out.summary.pressure_drop_pa - dp_analytical_q).abs() / dp_analytical_q;
    let dp_err_nom_pct =
        100.0 * (out.summary.pressure_drop_pa - dp_analytical_nom).abs() / dp_analytical_nom;

    let u_max_analytical = 2.0 * u_mean;
    let u_max_err_pct =
        100.0 * (out.summary.max_velocity_m_s - u_max_analytical).abs() / u_max_analytical;

    eprintln!(
        "[V&V 1 Poiseuille] cells={} iters={} time={:.1}ms dP={:.6}Pa (anal_Q={:.6}Pa err={:.2}%, anal_nom={:.6}Pa err={:.2}%) u_max={:.6}m/s (err={:.2}%) m_err={:.4}% Re={:.1}",
        out.summary.n_cells,
        out.summary.iterations,
        elapsed_ms,
        out.summary.pressure_drop_pa,
        dp_analytical_q,
        dp_err_q_pct,
        dp_analytical_nom,
        dp_err_nom_pct,
        out.summary.max_velocity_m_s,
        u_max_err_pct,
        out.summary.mass_imbalance_pct,
        out.summary.reynolds_number.unwrap_or(0.0),
    );

    assert!(
        dp_err_q_pct < 5.0,
        "Poiseuille dP error vs Q_actual {:.2}% >= 5.0% (got {:.6} Pa, analytical {:.6} Pa)",
        dp_err_q_pct,
        out.summary.pressure_drop_pa,
        dp_analytical_q
    );
    assert!(
        dp_err_nom_pct < 5.0,
        "Poiseuille dP error vs nominal {:.2}% >= 5.0% (got {:.6} Pa, analytical {:.6} Pa)",
        dp_err_nom_pct,
        out.summary.pressure_drop_pa,
        dp_analytical_nom
    );
    assert!(
        u_max_err_pct < 5.0,
        "Poiseuille centerline u_max error {:.2}% >= 5.0% (got {:.6} m/s, analytical {:.6} m/s)",
        u_max_err_pct,
        out.summary.max_velocity_m_s,
        u_max_analytical
    );

    let re = out.summary.reynolds_number.expect("Re computed");
    assert!(
        (re - 100.0).abs() < 10.0,
        "expected Re ~ 100, got {re:.2}"
    );
    assert!(
        out.warnings.is_empty() && out.summary.warnings.is_empty(),
        "unexpected warnings on laminar pipe: {:?}",
        out.warnings
    );

    // Verify parabolic radial profile at pipe midplane (x ~= 0).
    let mut r_samples = 0usize;
    let mut max_profile_err = 0.0_f64;
    for c in 0..mesh.n_cells {
        let [cx, cy, cz] = mesh.cell_centroids[c];
        if cx.abs() < length / 16.0 {
            let r_c = cy.hypot(cz);
            let u_exact = 2.0 * u_mean * (1.0 - (r_c * r_c) / (radius * radius));
            let err = (out.fields.u[c] - u_exact).abs() / u_max_analytical;
            max_profile_err = max_profile_err.max(err);
            r_samples += 1;
        }
    }
    assert!(r_samples >= 50, "expected midplane radial samples, got {r_samples}");
    assert!(
        max_profile_err < 0.05,
        "midplane parabolic profile max normalized error {:.2}% >= 5%",
        max_profile_err * 100.0
    );
}

/// V&V 2 (ADR-0003): 3D forced-convection heated rectangular duct.
///
/// Water enters a rectangular channel at uniform velocity and temperature `T_in = 300 K`
/// while the bottom wall (`heater`) supplies constant heat flux `q''` and all other walls
/// are adiabatic. Energy conservation requires:
/// - `Q_dot = q'' * A_heater`
/// - `delta_T_bulk = T_out_bulk - T_in = Q_dot / (m_dot * cp)`
#[test]
fn vv2_forced_convection_heated_rectangular_duct_conserves_energy_within_1_pct() {
    let lx = 0.40_f64;
    let ly = 0.04_f64;
    let lz = 0.02_f64;
    let rho = 998.2_f64;
    let mu = 1.002e-3_f64;
    let cp = 4182.0_f64;
    let k = 0.60_f64;
    let u_in = 0.02_f64; // Re = rho * u * D_h / mu ~= 532 (laminar forced convection)
    let t_in = 300.0_f64;
    let q_flux = 25000.0_f64; // W/m^2 -> Q = 25000 * (0.40 * 0.04) = 400 W

    let toml = format!(
        r#"
name = "vv2_heated_duct"

[geometry]
script = '''
duct = box({lx}, {ly}, {lz})
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''

[fluid]
name = "water"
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
velocity_magnitude = {u_in}
temperature = {t_in}

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "heater"
kind = "wall"
heat_flux = {q_flux}

[mesh]
strategy = "structured"
divisions = [20, 8, 8]

[solver]
max_iterations = 500
residual_tolerance = 1e-6
relaxation_u = 0.7
relaxation_p = 0.3
relaxation_t = 0.85
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid heated duct CaseSpec");
    let (mesh, mesher_kind) = mesh_case(&spec);
    assert_eq!(mesher_kind, MesherKind::StructuredDuct);

    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let t0 = Instant::now();
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("heated duct solve succeeds");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert!(
        out.summary.converged,
        "expected heated duct convergence, residuals: c={:.2e} u={:.2e} T={:?} ({} iters)",
        out.summary.final_continuity_residual,
        out.summary.final_momentum_residual,
        out.summary.final_energy_residual,
        out.summary.iterations
    );
    assert!(
        out.summary.mass_imbalance_pct < 1.0,
        "mass imbalance {:.4}% >= 1.0%",
        out.summary.mass_imbalance_pct
    );

    let energy_err_pct = out
        .summary
        .energy_imbalance_pct
        .expect("energy_imbalance_pct computed");
    let t_out_bulk = out
        .summary
        .bulk_outlet_temp_k
        .expect("bulk_outlet_temp_k computed");
    let t_max = out.summary.max_temp_k.expect("max_temp_k computed");
    let q_input = out.summary.heat_input_w.expect("heat_input_w computed");

    let q_analytical = q_flux * lx * ly;
    let m_dot_analytical = rho * u_in * ly * lz;
    let dt_analytical = q_analytical / (m_dot_analytical * cp);
    let dt_computed = t_out_bulk - t_in;
    let dt_err_pct = 100.0 * (dt_computed - dt_analytical).abs() / dt_analytical;

    eprintln!(
        "[V&V 2 Heated Duct] cells={} iters={} time={:.1}ms Q_in={:.2}W (anal={:.2}W) dT_bulk={:.4}K (anal={:.4}K err={:.3}%) T_max={:.2}K E_err={:.4}% m_err={:.4}% Re={:.1}",
        out.summary.n_cells,
        out.summary.iterations,
        elapsed_ms,
        q_input,
        q_analytical,
        dt_computed,
        dt_analytical,
        dt_err_pct,
        t_max,
        energy_err_pct,
        out.summary.mass_imbalance_pct,
        out.summary.reynolds_number.unwrap_or(0.0),
    );

    assert!(
        (q_input - q_analytical).abs() / q_analytical < 1e-4,
        "wall heat input {q_input:.4} W != analytical {q_analytical:.4} W"
    );
    assert!(
        energy_err_pct < 1.0,
        "thermal energy conservation error {energy_err_pct:.4}% >= 1.0%"
    );
    assert!(
        dt_err_pct < 2.0,
        "bulk outlet temperature rise error {dt_err_pct:.4}% >= 2.0% (got {dt_computed:.4} K, analytical {dt_analytical:.4} K)"
    );
    assert!(
        t_max > t_out_bulk && t_out_bulk > t_in,
        "expected T_max ({t_max:.2}) > T_out_bulk ({t_out_bulk:.2}) > T_in ({t_in:.2})"
    );
    assert!(
        out.warnings.is_empty(),
        "unexpected warnings on laminar heated duct: {:?}",
        out.warnings
    );
}

/// V&V 3 (ADR-0003): Dual-variant `Physics Hook` A/B run (`baseline` vs `variant`)
/// verifying Screening Solver physical deltas, conservation, Fluent MPI UDF static lint
/// (0 errors, 0 warnings), OpenFOAM parallel coded hooks emission, and zero-glue wiring
/// into `post::compare_runs`, `charts`, and `slice`.
#[test]
fn vv3_dual_variant_physics_hook_ab_run_and_reference_udf_parity() {
    let toml = r#"
name = "vv3_dual_variant_duct"

[geometry]
script = '''
duct = box(0.30, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
name = "water"
density = 998.2
viscosity = 1.002e-3
specific_heat = 4182.0
thermal_conductivity = 0.60
reference_temperature = 300.0

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
hook = "inlet_profile"
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[hooks]]
name = "inlet_profile"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "u_avg"
variant = "2.25 * u_avg * max(0.0, (1.0 - (y / half_w) * (y / half_w)) * (1.0 - (z / half_w) * (z / half_w)))"
[hooks.params]
u_avg = 0.015
half_w = 0.02

[[hooks]]
name = "core_heater"
target = "volumetric_source"
field = "heat_source"
baseline = "q_base"
variant = "q_base * boost"
[hooks.params]
q_base = 500000.0
boost = 1.0
[hooks.variant_params]
boost = 2.0

[mesh]
strategy = "structured"
divisions = [16, 8, 8]

[solver]
max_iterations = 450
residual_tolerance = 1e-6
relaxation_u = 0.7
relaxation_p = 0.3
relaxation_t = 0.85
"#;

    let spec = CaseSpec::from_toml_str(toml).expect("valid dual-variant CaseSpec");
    assert!(spec.has_variant());
    let (mesh, _) = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile dual-variant hooks");
    assert!(hooks.has_variant());

    let t0 = Instant::now();
    let pair = solve_both_variants(&spec, &mesh, &hooks).expect("solve both variants");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let base = &pair.baseline;
    let var = pair
        .variant
        .as_ref()
        .expect("variant SolveOutput must be present");

    assert_eq!(base.variant, HookVariant::Baseline);
    assert_eq!(var.variant, HookVariant::Variant);
    assert!(base.summary.converged, "baseline did not converge");
    assert!(var.summary.converged, "variant did not converge");
    assert!(
        base.summary.mass_imbalance_pct < 1.0,
        "baseline mass error {:.4}%",
        base.summary.mass_imbalance_pct
    );
    assert!(
        var.summary.mass_imbalance_pct < 1.0,
        "variant mass error {:.4}%",
        var.summary.mass_imbalance_pct
    );
    assert!(
        base.summary.energy_imbalance_pct.expect("base E_err") < 1.0,
        "baseline energy error"
    );
    assert!(
        var.summary.energy_imbalance_pct.expect("var E_err") < 1.0,
        "variant energy error"
    );

    // Physical A/B delta checks:
    // 1) Variant doubles volumetric heat source -> significantly higher outlet bulk & max temp.
    let t_out_b = base.summary.bulk_outlet_temp_k.expect("base T_out");
    let t_out_v = var.summary.bulk_outlet_temp_k.expect("var T_out");
    let t_max_b = base.summary.max_temp_k.expect("base T_max");
    let t_max_v = var.summary.max_temp_k.expect("var T_max");
    assert!(
        t_out_v > t_out_b + 0.5,
        "expected variant T_out ({t_out_v:.3} K) > baseline T_out ({t_out_b:.3} K)"
    );
    assert!(
        t_max_v > t_max_b + 0.5,
        "expected variant T_max ({t_max_v:.3} K) > baseline T_max ({t_max_b:.3} K)"
    );

    // 2) Variant applies peaked parabolic inlet profile -> distinct higher peak velocity.
    assert!(
        var.summary.max_velocity_m_s > base.summary.max_velocity_m_s * 1.05,
        "expected peaked parabolic inlet variant U_max ({:.5}) > uniform baseline U_max ({:.5})",
        var.summary.max_velocity_m_s,
        base.summary.max_velocity_m_s
    );

    // 3) Zero-glue integration with `post::compare_runs`, `charts`, and `slice`.
    let cmp = compare_runs(&base.summary, &var.summary);
    assert!(cmp.baseline_converged && cmp.variant_converged);
    let dt_metric = cmp
        .metric("bulk_outlet_temp_k")
        .expect("bulk_outlet_temp_k delta");
    assert!(dt_metric.abs_delta > 0.5);
    let svg = render_residuals_svg(&base.residuals, &ChartOptions::default())
        .expect("render residuals SVG directly from SolveOutput");
    assert!(svg.contains("<svg"));
    let slice = sample_field_slice(
        &mesh,
        &var.fields,
        &SliceOptions {
            plane: SlicePlane::Xz,
            offset: Some(0.0),
            quantity: FieldQuantity::Temperature,
            ..SliceOptions::default()
        },
    )
    .expect("sample 2D slice directly from SolveOutput");
    assert!(slice.max_value > slice.min_value);

    // 4) Reference Solver parity: Fluent MPI C UDF pair passes static linter with 0 errors & 0 warnings.
    let fluent_pair = emit_fluent_udf_pair(&hooks).expect("emit Fluent UDF pair");
    let lint_base = lint_fluent_udf(&fluent_pair.baseline.source);
    assert!(
        lint_base.is_clean(),
        "baseline Fluent UDF lint failed: {:?}",
        lint_base.issues
    );
    let fluent_var = fluent_pair
        .variant
        .as_ref()
        .expect("variant Fluent UDF must be emitted");
    let lint_var = lint_fluent_udf(&fluent_var.source);
    assert!(
        lint_var.is_clean(),
        "variant Fluent UDF lint failed: {:?}",
        lint_var.issues
    );
    assert_ne!(fluent_pair.baseline.source, fluent_var.source);

    // 5) OpenFOAM parallel coded hooks emitted cleanly for both variants.
    let of_pair = emit_openfoam_coded_hooks_pair(&hooks).expect("emit OpenFOAM coded hooks pair");
    assert_eq!(of_pair.baseline.hooks.len(), 2);
    let of_var = of_pair
        .variant
        .as_ref()
        .expect("variant OpenFOAM hooks must be emitted");
    assert_eq!(of_var.hooks.len(), 2);
    assert!(of_pair.baseline.monitor_function_object.contains("returnReduce"));
    assert!(of_var.hooks[0].dict_block.contains("codedFixedValue"));
    assert!(of_var.hooks[1].dict_block.contains("scalarCodedSource"));

    eprintln!(
        "[V&V 3 Dual-Variant A/B] time={:.1}ms base(T_out={:.3}K Umax={:.4}m/s E_err={:.3}%) var(T_out={:.3}K Umax={:.4}m/s E_err={:.3}%) fluent_lint=0err/0warn",
        elapsed_ms,
        t_out_b,
        base.summary.max_velocity_m_s,
        base.summary.energy_imbalance_pct.unwrap_or(0.0),
        t_out_v,
        var.summary.max_velocity_m_s,
        var.summary.energy_imbalance_pct.unwrap_or(0.0),
    );
}

/// V&V 4 (ADR-0003): High-Reynolds turbulent regime exceedance (`Re > 2300`) MUST emit
/// an explicit laminar-regime warning recommending Reference Solver verification.
#[test]
fn vv4_high_reynolds_case_emits_mandatory_turbulent_regime_warning() {
    // Water in D = 0.10 m pipe at U = 0.10 m/s -> Re = 998.2 * 0.10 * 0.10 / 1.002e-3 ~= 9962 >> 2300.
    let toml = r#"
name = "vv4_high_re_pipe"

[geometry]
script = '''
pipe = cyl(0.05, 0.5, segs=24, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
name = "water"
density = 998.2
viscosity = 1.002e-3

[[patches]]
name = "inlet"
kind = "inlet"
velocity_magnitude = 0.10

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[mesh]
strategy = "structured"
circumferential_divisions = 16
radial_divisions = 4
axial_divisions = 10

[solver]
max_iterations = 300
residual_tolerance = 1e-5
relaxation_u = 0.6
relaxation_p = 0.25
"#;

    let spec = CaseSpec::from_toml_str(toml).expect("valid high-Re CaseSpec");
    let (mesh, _) = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("high-Re solve finishes without diverging");

    let re = out.summary.reynolds_number.expect("Re computed");
    assert!(re > 2300.0, "expected Re > 2300, got {re:.1}");
    assert!(
        out.summary.mass_imbalance_pct < 1.0,
        "high-Re mass imbalance {:.4}% >= 1.0%",
        out.summary.mass_imbalance_pct
    );

    let has_regime_warning = out.warnings.iter().any(|w| {
        let low = w.to_ascii_lowercase();
        low.contains("laminar") && low.contains("reference solver")
    });
    assert!(
        has_regime_warning,
        "expected explicit laminar-regime exceedance warning recommending Reference Solver, got {:?}",
        out.warnings
    );
    assert_eq!(out.warnings, out.summary.warnings);
    assert!(
        out.summary.format_compact().contains("warn:"),
        "compact diagnostic must surface regime warning: {}",
        out.summary.format_compact()
    );
}

/// Additional seam test: Z-aligned circular pipe using built-in cylindrical `r` variable
/// (ensuring 100% parity with `HookEvalContext::from_position`, Fluent UDF, and OpenFOAM).
#[test]
fn z_aligned_poiseuille_pipe_with_cylindrical_r_hook_matches_analytical() {
    let radius = 0.04_f64;
    let length = 0.8_f64;
    let rho = 1000.0_f64;
    let mu = 0.002_f64;
    let u_mean = 0.0025_f64; // Re = 1000 * 0.0025 * 0.08 / 0.002 = 100

    let toml = format!(
        r#"
name = "z_pipe_r_hook"

[geometry]
script = '''
pipe = cyl({radius}, {length}, segs=32, axis="z")
  | tag("inlet", faces="min_z")
  | tag("outlet", faces="max_z")
'''

[fluid]
density = {rho}
viscosity = {mu}

[[patches]]
name = "inlet"
kind = "inlet"
hook = "z_parabolic"

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[hooks]]
name = "z_parabolic"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "2.0 * u_mean * max(0.0, 1.0 - (r * r) / (R * R))"
[hooks.params]
u_mean = {u_mean}
R = {radius}

[mesh]
strategy = "structured"
circumferential_divisions = 24
radial_divisions = 6
axial_divisions = 14

[solver]
max_iterations = 400
residual_tolerance = 1e-6
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid Z-pipe spec");
    let (mesh, _) = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline).expect("solve Z-pipe");

    assert!(out.summary.converged);
    let q_actual = out.summary.mass_flow_in_kg_s / rho;
    let dp_anal = 8.0 * mu * length * q_actual / (PI * radius.powi(4));
    let dp_err_pct = 100.0 * (out.summary.pressure_drop_pa - dp_anal).abs() / dp_anal;
    let u_err_pct = 100.0 * (out.summary.max_velocity_m_s - 2.0 * u_mean).abs() / (2.0 * u_mean);
    assert!(dp_err_pct < 5.0, "Z-pipe dP err {dp_err_pct:.2}%");
    assert!(u_err_pct < 5.0, "Z-pipe u_max err {u_err_pct:.2}%");
}

/// Additional seam test: Temperature-dependent fluid viscosity & thermal conductivity
/// via `HookTarget::MaterialProperty` modifies pressure drop and temperature field cleanly.
#[test]
fn temperature_dependent_material_property_hooks_couple_flow_and_energy() {
    let toml = r#"
name = "var_prop_duct"

[geometry]
script = '''
duct = box(0.24, 0.03, 0.03)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("hot_wall", faces="min_z")
'''

[fluid]
density = 998.2
viscosity = 0.002
specific_heat = 4182.0
thermal_conductivity = 0.60

[[patches]]
name = "inlet"
kind = "inlet"
velocity_magnitude = 0.015
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "hot_wall"
kind = "wall"
temperature = 360.0

[thermal]
enabled = true
initial_temperature = 300.0
volumetric_heat_source = 1500000.0

[[hooks]]
name = "temp_viscosity"
target = "material_property"
field = "viscosity"
baseline = "mu0"
variant = "mu0 * clamp(1.0 - 0.025 * (T - 300.0), 0.25, 1.5)"
[hooks.params]
mu0 = 0.002

[[hooks]]
name = "temp_conductivity"
target = "material_property"
field = "thermal_conductivity"
baseline = "k0"
variant = "k0 * (1.0 + 0.01 * (T - 300.0))"
[hooks.params]
k0 = 0.60

[mesh]
strategy = "structured"
divisions = [12, 6, 6]

[solver]
max_iterations = 400
residual_tolerance = 1e-6
"#;

    let spec = CaseSpec::from_toml_str(toml).expect("valid var-prop spec");
    let (mesh, _) = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let pair = solve_both_variants(&spec, &mesh, &hooks).expect("solve var-prop pair");

    let base = &pair.baseline;
    let var = pair.variant.as_ref().expect("variant present");
    assert!(base.summary.converged && var.summary.converged);
    assert!(base.summary.mass_imbalance_pct < 1.0 && var.summary.mass_imbalance_pct < 1.0);

    // Hotter fluid reduces viscosity in variant -> strictly lower pressure drop!
    assert!(
        var.summary.pressure_drop_pa < base.summary.pressure_drop_pa * 0.95,
        "expected temperature-thinned viscosity to reduce dP: base={:.4} Pa, var={:.4} Pa",
        base.summary.pressure_drop_pa,
        var.summary.pressure_drop_pa
    );
    // Higher thermal conductivity in variant transfers more heat from fixed-T hot wall -> hotter outlet!
    assert!(
        var.summary.bulk_outlet_temp_k.expect("var T_out")
            > base.summary.bulk_outlet_temp_k.expect("base T_out"),
        "expected higher conductivity variant to increase bulk outlet temperature"
    );
}

/// Additional seam test: Unstructured tetrahedral `VolumeMesh` (`strategy = "tet"`) converges
/// with conservative mass and thermal energy balance through the exact same FVM kernel.
#[test]
fn unstructured_tet_volume_mesh_converges_with_tight_mass_and_energy_conservation() {
    let toml = r#"
name = "tet_heated_duct"

[geometry]
script = '''
duct = box(0.20, 0.05, 0.05)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''

[fluid]
density = 998.2
viscosity = 2.0e-3
specific_heat = 4182.0
thermal_conductivity = 0.60

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
velocity_magnitude = 0.01
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "heater"
kind = "wall"
heat_flux = 10000.0

[mesh]
strategy = "tet"
target_edge_length = 0.03

[solver]
max_iterations = 400
residual_tolerance = 1e-5
relaxation_u = 0.6
relaxation_p = 0.25
relaxation_t = 0.8
"#;

    let spec = CaseSpec::from_toml_str(toml).expect("valid tet CaseSpec");
    let (mesh, mesher_kind) = mesh_case(&spec);
    assert_eq!(mesher_kind, MesherKind::UnstructuredTet);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("tet mesh solve succeeds");

    assert!(
        out.summary.converged,
        "tet mesh did not converge: c={:.2e} u={:.2e} T={:?}",
        out.summary.final_continuity_residual,
        out.summary.final_momentum_residual,
        out.summary.final_energy_residual
    );
    assert!(
        out.summary.mass_imbalance_pct < 1.0,
        "tet mass error {:.4}% >= 1.0%",
        out.summary.mass_imbalance_pct
    );
    assert!(
        out.summary.energy_imbalance_pct.expect("tet E_err") < 2.0,
        "tet energy error {:.4}% >= 2.0%",
        out.summary.energy_imbalance_pct.unwrap_or(100.0)
    );
    assert!(out.summary.pressure_drop_pa > 0.0);
}

/// Independent physics check: uniform laminar inlet in a circular pipe naturally develops
/// a parabolic Hagen-Poiseuille profile (`u_max ~= 2 * u_mean`) downstream purely from
/// wall shear and pressure-velocity coupling.
#[test]
fn developing_uniform_inlet_pipe_develops_parabolic_centerline_velocity() {
    let radius = 0.025_f64; // D = 0.05 m
    let length = 0.60_f64; // L/D = 12 >> L_e/D (~0.05 * Re = 2.0)
    let rho = 1000.0_f64;
    let mu = 0.0025_f64;
    let u_mean = 0.002_f64; // Re = 1000 * 0.002 * 0.05 / 0.0025 = 40

    let toml = format!(
        r#"
name = "developing_pipe"

[geometry]
script = '''
pipe = cyl({radius}, {length}, segs=24, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
density = {rho}
viscosity = {mu}

[[patches]]
name = "inlet"
kind = "inlet"
velocity_magnitude = {u_mean}

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[mesh]
strategy = "structured"
circumferential_divisions = 20
radial_divisions = 5
axial_divisions = 24

[solver]
max_iterations = 400
residual_tolerance = 1e-6
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid developing pipe spec");
    let (mesh, _) = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("developing pipe solve succeeds");

    assert!(out.summary.converged);
    assert!(out.summary.mass_imbalance_pct < 1.0);

    // Sample peak axial velocity in the fully developed downstream region (x > 0.15 m).
    let mut u_dev_max = 0.0_f64;
    for c in 0..mesh.n_cells {
        if mesh.cell_centroids[c][0] > 0.15 {
            u_dev_max = u_dev_max.max(out.fields.u[c]);
        }
    }
    let u_target = 2.0 * u_mean;
    let err_pct = 100.0 * (u_dev_max - u_target).abs() / u_target;
    assert!(
        err_pct < 5.0,
        "developing pipe downstream centerline velocity err {err_pct:.2}% >= 5% (got {u_dev_max:.6}, expected {u_target:.6})"
    );
}

/// Independent physics check: pressure-driven parallel-plate Poiseuille flow using
/// `PatchKind::Symmetry` sidewalls (`min_y`, `max_y`) and fixed `pressure` inlet/outlet.
///
/// Analytical parallel-plate solution (gap height `H`, length `L`, pressure drop `dP`):
/// - `u_mean = H^2 * dP / (12 * mu * L)`
/// - `u_max = 1.5 * u_mean`
#[test]
fn parallel_plate_poiseuille_with_symmetry_walls_and_pressure_inlet() {
    let lx = 0.40_f64;
    let ly = 0.04_f64;
    let lz = 0.02_f64; // gap height H = 0.02 m
    let rho = 1000.0_f64;
    let mu = 0.004_f64;
    let dp = 0.48_f64; // u_mean = 0.02^2 * 0.48 / (12 * 0.004 * 0.40) = 0.01 m/s -> Re = 100

    let toml = format!(
        r#"
name = "parallel_plates_pressure_driven"

[geometry]
script = '''
duct = box({lx}, {ly}, {lz})
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("sym_y0", faces="min_y")
  | tag("sym_y1", faces="max_y")
'''

[fluid]
density = {rho}
viscosity = {mu}

[[patches]]
name = "inlet"
kind = "inlet"
pressure = {dp}

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "sym_y0"
kind = "symmetry"

[[patches]]
name = "sym_y1"
kind = "symmetry"

[mesh]
strategy = "structured"
divisions = [12, 3, 12]

[solver]
max_iterations = 500
residual_tolerance = 1e-6
relaxation_u = 0.7
relaxation_p = 0.3
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid parallel-plate spec");
    let (mesh, _) = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("pressure-driven parallel-plate solve succeeds");

    assert!(out.summary.converged, "pressure-driven parallel plate did not converge");
    assert!(out.summary.mass_imbalance_pct < 1.0);

    let u_mean_anal = lz * lz * dp / (12.0 * mu * lx);
    let m_dot_anal = rho * u_mean_anal * ly * lz;
    let m_err_pct = 100.0 * (out.summary.mass_flow_in_kg_s - m_dot_anal).abs() / m_dot_anal;
    let u_max_anal = 1.5 * u_mean_anal;
    let u_max_err_pct = 100.0 * (out.summary.max_velocity_m_s - u_max_anal).abs() / u_max_anal;

    assert!(
        m_err_pct < 3.0,
        "parallel-plate flow rate error {m_err_pct:.2}% >= 3% (got {:.6e}, analytical {:.6e})",
        out.summary.mass_flow_in_kg_s,
        m_dot_anal
    );
    assert!(
        u_max_err_pct < 3.0,
        "parallel-plate u_max error {u_max_err_pct:.2}% >= 3% (got {:.6}, analytical {:.6})",
        out.summary.max_velocity_m_s,
        u_max_anal
    );
}

/// Seam test: spatially-varying `HookTarget::WallHeatFlux` (`HookField::HeatFlux`) integrates
/// exact total heat input and conserves thermal energy `< 1%`.
#[test]
fn spatially_varying_wall_heat_flux_hook_conserves_energy() {
    let lx = 0.40_f64;
    let ly = 0.04_f64;
    let lz = 0.02_f64;
    let q0 = 20000.0_f64; // q''(x) = q0 * (1 + 0.5 * x / (lx/2)), integral over [-lx/2, lx/2] = q0 * lx * ly
    let toml = format!(
        r#"
name = "wall_flux_hook_duct"

[geometry]
script = '''
duct = box({lx}, {ly}, {lz})
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''

[fluid]
density = 998.2
viscosity = 1.002e-3
specific_heat = 4182.0
thermal_conductivity = 0.60

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
velocity_magnitude = 0.02
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "heater"
kind = "wall"
hook = "graded_flux"

[[hooks]]
name = "graded_flux"
target = "wall_heat_flux"
field = "heat_flux"
patch = "heater"
baseline = "q0 * (1.0 + 0.5 * x / half_l)"
[hooks.params]
q0 = {q0}
half_l = 0.20

[mesh]
strategy = "structured"
divisions = [16, 6, 6]

[solver]
max_iterations = 400
residual_tolerance = 1e-6
"#
    );

    let spec = CaseSpec::from_toml_str(&toml).expect("valid wall-flux hook spec");
    let (mesh, _) = mesh_case(&spec);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let out = solve_screening(&spec, &mesh, &hooks, HookVariant::Baseline)
        .expect("wall-flux hook solve succeeds");

    assert!(out.summary.converged);
    let q_expected = q0 * lx * ly;
    let q_got = out.summary.heat_input_w.expect("heat_input_w");
    assert!(
        (q_got - q_expected).abs() / q_expected < 1e-4,
        "graded heat flux integral {q_got:.3} W != expected {q_expected:.3} W"
    );
    assert!(
        out.summary.energy_imbalance_pct.expect("E_err") < 1.0,
        "energy error {:.4}% >= 1%",
        out.summary.energy_imbalance_pct.unwrap_or(100.0)
    );
}

/// Seam test: negative viscosity Physics Hook fails cleanly with `CfdError::Solver`, and
/// `solver.run_variant = false` suppresses variant execution in `solve_both_variants`.
#[test]
fn solver_rejects_non_positive_property_hook_and_respects_run_variant_flag() {
    let bad_mu_toml = r#"
name = "bad_mu"

[geometry]
script = '''
duct = box(0.10, 0.02, 0.02)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
density = 1000.0
viscosity = 0.001

[[patches]]
name = "inlet"
kind = "inlet"
velocity_magnitude = 0.01

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[hooks]]
name = "bad_visc"
target = "material_property"
field = "viscosity"
baseline = "-0.001"

[mesh]
strategy = "structured"
divisions = [4, 3, 3]
"#;
    let bad_spec = CaseSpec::from_toml_str(bad_mu_toml).expect("spec parses");
    let (bad_mesh, _) = mesh_case(&bad_spec);
    let bad_hooks = CompiledHookSet::compile(&bad_spec.hooks).expect("hooks compile");
    let err = solve_screening(&bad_spec, &bad_mesh, &bad_hooks, HookVariant::Baseline)
        .expect_err("non-positive viscosity hook must fail");
    assert!(
        err.to_string().contains("non-positive"),
        "unexpected error message: {err}"
    );

    // Explicit `run_variant = false` skips variant even when a hook defines a variant.
    let skip_var_toml = r#"
name = "skip_variant"

[geometry]
script = '''
duct = box(0.10, 0.02, 0.02)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
density = 1000.0
viscosity = 0.002

[[patches]]
name = "inlet"
kind = "inlet"
hook = "u_in"

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[hooks]]
name = "u_in"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "0.01"
variant = "0.02"

[mesh]
strategy = "structured"
divisions = [6, 4, 4]

[solver]
max_iterations = 200
residual_tolerance = 1e-5
run_variant = false
"#;
    let skip_spec = CaseSpec::from_toml_str(skip_var_toml).expect("skip_variant spec");
    let (skip_mesh, _) = mesh_case(&skip_spec);
    let skip_hooks = CompiledHookSet::compile(&skip_spec.hooks).expect("skip hooks");
    let pair = solve_both_variants(&skip_spec, &skip_mesh, &skip_hooks)
        .expect("solve_both_variants with run_variant=false");
    assert!(pair.baseline.summary.converged);
    assert!(pair.variant.is_none());
}
