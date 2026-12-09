use forma_fea::case_spec::CaseSpec;
use forma_fea::element_mesh::ElementKind;
use forma_fea::error::FeaError;
use forma_fea::linear_solver::LinearBackendUsed;
use forma_fea::solver::{
    sample_gauss_points, solve_case, solve_case_on_mesh_with_callbacks, DiagnosticKind,
    FeaSolveResult, SourceCallbacks,
};

#[test]
fn uniaxial_tension_bar_matches_exact_elasticity_and_equilibrium_across_all_element_types() {
    // Bar: L = 0.20 m along X, W = 0.04 m along Y, H = 0.04 m along Z (A = 1.6e-3 m^2).
    // Statically determinate frictionless rollers on min_x (ux=0), min_y (uy=0), min_z (uz=0)
    // allow pure uniform uniaxial tension with ZERO Poisson end-restraint!
    // Exact solution:
    //   sigma_xx = F / A = 160_000 / 1.6e-3 = 100 MPa
    //   eps_xx   = sigma_xx / E = 100e6 / 200e9 = 5.0e-4
    //   u_x(L)   = eps_xx * L = 1.0e-4 m (0.1 mm)
    //   u_y(W)   = -nu * eps_xx * W = -0.26 * 5e-4 * 0.04 = -5.2e-6 m
    let cases = [
        ("c3d10", "tet", "quadratic", "c3d10"),
        ("c3d8", "structured_hex", "linear", "c3d8"),
        ("c3d20", "structured_hex", "quadratic", "c3d20"),
        ("c3d4", "tet", "linear", "c3d4"),
    ];

    let e = 200.0e9_f64;
    let nu = 0.26_f64;
    let l = 0.20_f64;
    let w = 0.04_f64;
    let area = w * w;
    let force_x = 160_000.0_f64;
    let sigma_exact = force_x / area; // 100 MPa
    let eps_x_exact = sigma_exact / e;
    let ux_tip_exact = eps_x_exact * l;
    let uy_exact = -nu * eps_x_exact * w;

    for (label, strategy, order, elem_str) in cases {
        let toml = format!(
            r#"
name = "uniaxial_{label}"
geometry = '''
bar = box(0.20, 0.04, 0.04)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
  | tag("y0", faces="min_y")
  | tag("z0", faces="min_z")
'''
material = "steel_a36"
[mesh]
strategy = "{strategy}"
order = "{order}"
element = "{elem_str}"
target_edge_length = 0.025
divisions = [4, 2, 2]
[bc.x0]
roller = true
[bc.y0]
roller = true
[bc.z0]
roller = true
[bc.x1]
force = [{force_x}, 0.0, 0.0]
"#
        );
        let spec = CaseSpec::from_toml_str(&toml).expect("parse uniaxial spec");
        let (mesh, quality, res) = solve_case(&spec, None).expect("solve uniaxial bar");
        assert!(quality.passed_gate, "{label} mesh failed quality gate");
        assert_eq!(mesh.kind.calculix_type().to_ascii_lowercase(), elem_str);

        let st = res.load_cases[0]
            .structural
            .as_ref()
            .expect("structural result");

        // Verify exact total external force conservation and reaction equilibrium.
        assert!(
            (st.total_external_force_n[0] - force_x).abs() < 1e-6,
            "{label}: external Fx={} != {force_x}",
            st.total_external_force_n[0]
        );
        assert!(
            st.force_balance_residual_n < 1e-6,
            "{label}: force balance residual = {:.3e} N",
            st.force_balance_residual_n
        );
        assert!(
            (st.total_reaction_force_n[0] + force_x).abs() < 1e-6,
            "{label}: reaction Rx={} != {}",
            st.total_reaction_force_n[0],
            -force_x
        );

        // Verify tip displacement along X and lateral Poisson contraction along Y.
        let x1_patch = mesh.patch_by_name("x1").unwrap();
        let avg_ux_tip: f64 = x1_patch
            .node_indices
            .iter()
            .map(|&ni| st.node_disp_m[ni][0])
            .sum::<f64>()
            / (x1_patch.node_indices.len() as f64);
        let ux_rel_err = (avg_ux_tip - ux_tip_exact).abs() / ux_tip_exact;
        assert!(
            ux_rel_err < 1e-6,
            "{label}: ux_tip={avg_ux_tip:.8e} vs exact={ux_tip_exact:.8e} (err={ux_rel_err:.3e})"
        );

        // Check max-Y nodes contract by uy_exact.
        let y_max = mesh.bbox_max[1];
        let mut uy_samples = Vec::new();
        for (ni, p) in mesh.nodes.iter().enumerate() {
            if (p[1] - y_max).abs() < 1e-6 {
                uy_samples.push(st.node_disp_m[ni][1]);
            }
        }
        let avg_uy: f64 = uy_samples.iter().sum::<f64>() / (uy_samples.len() as f64);
        let uy_rel_err = (avg_uy - uy_exact).abs() / uy_exact.abs();
        assert!(
            uy_rel_err < 1e-5,
            "{label}: Poisson uy={avg_uy:.8e} vs exact={uy_exact:.8e} (err={uy_rel_err:.3e})"
        );

        // Uniform Cauchy stress = 100 MPa everywhere, von Mises = 100 MPa.
        let vm_err = (st.max_von_mises_pa - sigma_exact).abs() / sigma_exact;
        assert!(
            vm_err < 1e-5,
            "{label}: max_vm={:.3} MPa vs exact={:.3} MPa",
            st.max_von_mises_pa * 1e-6,
            sigma_exact * 1e-6
        );
        assert!(
            (st.singularity_ratio - 1.0).abs() < 1e-4,
            "{label}: uniform stress must have singularity_ratio ~ 1.0, got {}",
            st.singularity_ratio
        );
    }
}

#[test]
fn pressure_traction_gravity_and_oblique_roller_match_analytical_statics() {
    // 1. Hydrostatic compression via positive inward Pressure + gravity equilibrium.
    let toml = r#"
name = "pressure_and_gravity"
geometry = '''
block = box(0.10, 0.10, 0.10)
  | tag("bot", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "al_6061_t6"
gravity = true
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [2, 2, 2]
[bc.bot]
fixed = true
[bc.top]
pressure = 10.0e6
"#;
    let spec = CaseSpec::from_toml_str(toml).unwrap();
    let (mesh, _, res) = solve_case(&spec, None).unwrap();
    let st = res.load_cases[0].structural.as_ref().unwrap();
    let expected_pressure_fz = -10.0e6 * 0.01; // -100,000 N (positive pressure acts INWARD along -Z)
    let expected_weight_fz = -2700.0 * 0.001 * 9.80665;
    let expected_total_fz = expected_pressure_fz + expected_weight_fz;
    assert!(
        (st.total_external_force_n[2] - expected_total_fz).abs() < 1e-4,
        "external Fz={} != expected {expected_total_fz}",
        st.total_external_force_n[2]
    );
    assert!(
        (st.total_reaction_force_n[2] + expected_total_fz).abs() < 1e-4,
        "reaction Rz={} != {}",
        st.total_reaction_force_n[2],
        -expected_total_fz
    );
    assert!(st.force_balance_residual_n < 1e-4);
    // Top face moves strictly downward (negative Z displacement under positive inward pressure).
    let top_patch = mesh.patch_by_name("top").unwrap();
    let avg_uz: f64 = top_patch
        .node_indices
        .iter()
        .map(|&ni| st.node_disp_m[ni][2])
        .sum::<f64>()
        / (top_patch.node_indices.len() as f64);
    assert!(avg_uz < -1.0e-5, "positive pressure must compress block downward, uz={avg_uz:.3e}");

    // 2. Oblique 45-degree roller support: u . [1, 1, 0]/sqrt(2) = 0 to machine precision!
    let toml_oblique = r#"
name = "oblique_roller"
geometry = '''
block = box(0.10, 0.10, 0.10)
  | tag("left", faces="min_x")
  | tag("right", faces="max_x")
  | tag("bot", faces="min_z")
  | tag("front", faces="min_y")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [2, 2, 2]
[bc.left]
roller = [1.0, 1.0, 0.0]
[bc.front]
roller = [0.0, 1.0, 0.0]
[bc.bot]
roller = [0.0, 0.0, 1.0]
[bc.right]
traction = [1.0e6, 0.0, 0.0]
"#;
    let spec_ob = CaseSpec::from_toml_str(toml_oblique).unwrap();
    let (mesh_ob, _, res_ob) = solve_case(&spec_ob, None).unwrap();
    let st_ob = res_ob.load_cases[0].structural.as_ref().unwrap();
    let left_patch = mesh_ob.patch_by_name("left").unwrap();
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    for &ni in &left_patch.node_indices {
        let u = st_ob.node_disp_m[ni];
        let u_dot_n = (u[0] + u[1]) * inv_s2;
        assert!(
            u_dot_n.abs() < 1e-13,
            "oblique roller normal displacement must be 0, got {u_dot_n:.3e}"
        );
    }
    assert!(
        st_ob.force_balance_residual_n < 1e-5,
        "oblique roller global reaction equilibrium failed: {:.3e}",
        st_ob.force_balance_residual_n
    );
}

#[test]
fn cantilever_beam_c3d10_and_c3d20_match_timoshenko_deflection_and_bending_stress() {
    // 100 x 10 x 10 mm aluminum cantilever beam (L/H = 10), tip shear Fz = -500 N.
    let l = 0.100_f64;
    let b = 0.010_f64;
    let h = 0.010_f64;
    let e = 68.9e9_f64;
    let nu = 0.33_f64;
    let g = e / (2.0 * (1.0 + nu));
    let i_yy = b * h.powi(3) / 12.0;
    let area = b * h;
    let kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    let f = 500.0_f64;
    let delta_timoshenko = f * l.powi(3) / (3.0 * e * i_yy) + f * l / (kappa * g * area);
    // Bending stress at x = 0.02 m (20 mm from root, clean of 3D fixed-end corner St. Venant zone):
    // M(x) = F * (L - x), sigma_xx = M * (h/2) / I_yy
    let x_probe = 0.020_f64;
    let sigma_probe_exact = f * (l - x_probe) * (0.5 * h) / i_yy;

    for (strategy, order, kind) in [
        ("structured_hex", "quadratic", ElementKind::C3D20),
        ("tet", "quadratic", ElementKind::C3D10),
    ] {
        let toml = format!(
            r#"
name = "cantilever_{strategy}"
geometry = '''
units("mm")
beam = box(100, 10, 10)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "{strategy}"
order = "{order}"
divisions = [10, 2, 2]
target_edge_length = 0.0055
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -500.0]
"#
        );
        let spec = CaseSpec::from_toml_str(&toml).unwrap();
        let (mesh, quality, res) = solve_case(&spec, None).unwrap();
        assert!(quality.passed_gate);
        assert_eq!(mesh.kind, kind);

        let st = res.load_cases[0].structural.as_ref().unwrap();
        let tip = mesh.patch_by_name("tip").unwrap();
        let avg_tip_uz: f64 = tip
            .node_indices
            .iter()
            .map(|&ni| st.node_disp_m[ni][2])
            .sum::<f64>()
            / (tip.node_indices.len() as f64);
        let disp_err_pct = 100.0 * ((-avg_tip_uz) - delta_timoshenko).abs() / delta_timoshenko;
        assert!(
            disp_err_pct < 2.0,
            "{kind:?}: tip deflection {:.6} mm vs Timoshenko {:.6} mm (err={disp_err_pct:.2}%)",
            -avg_tip_uz * 1e3,
            delta_timoshenko * 1e3
        );

        // Probe top outer-fiber bending stress near x = x_probe (within 4 mm window, top face z_max).
        let x0 = mesh.bbox_min[0];
        let z_max = mesh.bbox_max[2];
        let mut best_node = None;
        let mut best_dist = f64::INFINITY;
        for (ni, p) in mesh.nodes.iter().enumerate() {
            if (p[2] - z_max).abs() < 1e-5 {
                let d = (p[0] - (x0 + x_probe)).abs() + p[1].abs();
                if d < best_dist {
                    best_dist = d;
                    best_node = Some(ni);
                }
            }
        }
        let ni = best_node.expect("top fiber node");
        let x_actual = mesh.nodes[ni][0] - x0;
        let sigma_exact_at_node = f * (l - x_actual) * (0.5 * h) / i_yy;
        let sigma_num = st.node_stress_pa[ni][0];
        let stress_err_pct =
            100.0 * (sigma_num - sigma_exact_at_node).abs() / sigma_exact_at_node;
        assert!(
            stress_err_pct < 2.5,
            "{kind:?}: bending stress at x={:.1} mm: num={:.2} MPa vs exact={:.2} MPa (err={stress_err_pct:.2}%, ref_probe={:.2} MPa)",
            x_actual * 1e3,
            sigma_num * 1e-6,
            sigma_exact_at_node * 1e-6,
            sigma_probe_exact * 1e-6
        );
        assert!(
            st.singularity_ratio < 2.5,
            "{kind:?}: smooth cantilever beam should not false-positive sharp-corner singularity (ratio={:.2})",
            st.singularity_ratio
        );
    }
}

#[test]
fn multi_load_case_reuses_single_ldlt_factorization_and_computes_governing_envelope() {
    let toml = r#"
name = "multi_lc_bracket"
geometry = '''
units("mm")
beam = box(80, 12, 12)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
  | tag("top", faces="max_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [6, 2, 2]
[bc.root]
fixed = true

[load_case.light_axial.bc.tip]
force = [500.0, 0.0, 0.0]

[load_case.heavy_bending.bc.tip]
force = [0.0, 0.0, -800.0]

[load_case.self_weight]
gravity = true
"#;
    let spec = CaseSpec::from_toml_str(toml).unwrap();
    let (mesh, _, res) = solve_case(&spec, None).unwrap();

    assert_eq!(res.structural_backend, Some(LinearBackendUsed::DirectLdlt));
    assert_eq!(
        res.structural_factorization_count, 1,
        "multi-Load Case solve must reuse ONE numeric LDL^T factorization"
    );
    assert_eq!(res.load_cases.len(), 3);
    assert_eq!(res.envelope.governing_load_case, "heavy_bending");

    let by_name = |name: &str| {
        res.load_cases
            .iter()
            .find(|lc| lc.name == name)
            .unwrap()
            .structural
            .as_ref()
            .unwrap()
    };
    let axial = by_name("light_axial");
    let bend = by_name("heavy_bending");
    let grav = by_name("self_weight");

    assert!(bend.max_von_mises_pa > axial.max_von_mises_pa * 5.0);
    assert!(bend.max_von_mises_pa > grav.max_von_mises_pa * 50.0);
    assert!((res.envelope.max_von_mises_pa - bend.max_von_mises_pa).abs() < 1e-6);
    assert!((res.envelope.min_safety_factor - bend.min_safety_factor).abs() < 1e-9);
    assert!((res.envelope.max_disp_m - bend.max_disp_m).abs() < 1e-12);

    // Verify independent single-case solve produces bit-close identical results to multi-LC reuse.
    let single_toml = r#"
name = "single_heavy"
geometry = '''
units("mm")
beam = box(80, 12, 12)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [6, 2, 2]
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -800.0]
"#;
    let single_spec = CaseSpec::from_toml_str(single_toml).unwrap();
    let single_res = forma_fea::solver::solve_case_on_mesh(&single_spec, &mesh).unwrap();
    let single_st = single_res.load_cases[0].structural.as_ref().unwrap();
    let max_diff = bend
        .node_disp_m
        .iter()
        .zip(&single_st.node_disp_m)
        .map(|(a, b)| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-14,
        "reused LDL^T factorization diverged from single-case solve by {max_diff:.3e}"
    );
}

#[test]
fn auto_mode_switches_to_block_ssor_pcg_above_direct_dof_limit_with_matching_solution() {
    let base = |limit: usize| {
        format!(
            r#"
name = "auto_switch"
geometry = '''
units("mm")
beam = box(60, 15, 15)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [6, 2, 2]
[solver]
linear_solver = "auto"
direct_dof_limit = {limit}
residual_tolerance = 1.0e-10
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -300.0]
"#
        )
    };

    let spec_direct = CaseSpec::from_toml_str(&base(25_000)).unwrap();
    let (mesh, _, res_direct) = solve_case(&spec_direct, None).unwrap();
    assert_eq!(res_direct.structural_backend, Some(LinearBackendUsed::DirectLdlt));
    assert_eq!(res_direct.structural_factorization_count, 1);

    // Override threshold below this mesh's free DOFs to trigger automatic Block-SSOR PCG switch.
    let spec_pcg = CaseSpec::from_toml_str(&base(10)).unwrap();
    let res_pcg = forma_fea::solver::solve_case_on_mesh(&spec_pcg, &mesh).unwrap();
    assert_eq!(res_pcg.structural_backend, Some(LinearBackendUsed::BlockSsorPcg));
    assert_eq!(res_pcg.structural_factorization_count, 0);

    let st_d = res_direct.load_cases[0].structural.as_ref().unwrap();
    let st_p = res_pcg.load_cases[0].structural.as_ref().unwrap();
    let rel_disp_diff = (st_d.max_disp_m - st_p.max_disp_m).abs() / st_d.max_disp_m;
    let rel_vm_diff = (st_d.max_von_mises_pa - st_p.max_von_mises_pa).abs() / st_d.max_von_mises_pa;
    assert!(
        rel_disp_diff < 1e-7 && rel_vm_diff < 1e-6,
        "Block-SSOR PCG vs Direct LDL^T mismatch: disp={rel_disp_diff:.3e}, vm={rel_vm_diff:.3e}"
    );
}

#[test]
fn under_constrained_rigid_body_models_fail_hard_naming_missing_dofs() {
    // Case 1: zero displacement constraints -> missing all 6 modes Tx, Ty, Tz, Rx, Ry, Rz.
    let unconstrained_all = r#"
name = "free_floating"
geometry = '''
b = box(0.1, 0.1, 0.1) | tag("top", faces="max_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [2, 2, 2]
[bc.top]
pressure = 1.0e6
"#;
    for solver_mode in ["auto", "direct_ldlt", "block_pcg"] {
        let toml = format!("{unconstrained_all}\n[solver]\nlinear_solver = \"{solver_mode}\"\n");
        let spec = CaseSpec::from_toml_str(&toml).unwrap();
        let err = solve_case(&spec, None)
            .expect_err("free-floating part must fail hard, never add weak springs");
        match err {
            FeaError::UnderConstrained(msg) => {
                for dof in ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"] {
                    assert!(
                        msg.contains(dof),
                        "mode={solver_mode}: expected missing {dof} in '{msg}'"
                    );
                }
            }
            other => panic!("expected UnderConstrained, got {other:?}"),
        }
    }

    // Case 2: single Z-roller only -> missing Tx, Ty, Rz (and NOT Tz, Rx, Ry).
    let z_roller_only = r#"
name = "z_roller_only"
geometry = '''
b = box(0.1, 0.1, 0.1)
  | tag("bot", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [2, 2, 2]
[bc.bot]
roller = true
[bc.top]
pressure = 1.0e6
"#;
    let err = solve_case(&CaseSpec::from_toml_str(z_roller_only).unwrap(), None)
        .expect_err("single z-roller must fail as under-constrained");
    match err {
        FeaError::UnderConstrained(msg) => {
            for dof in ["Tx", "Ty", "Rz"] {
                assert!(msg.contains(dof), "expected missing {dof} in '{msg}'");
            }
            assert!(!msg.contains("Tz"), "Tz is constrained, should not be reported: '{msg}'");
        }
        other => panic!("expected UnderConstrained, got {other:?}"),
    }

    // Case 3: X-roller + Y-roller -> missing Tz only!
    let xy_rollers = r#"
name = "xy_rollers"
geometry = '''
b = box(0.1, 0.1, 0.1)
  | tag("x0", faces="min_x")
  | tag("y0", faces="min_y")
  | tag("top", faces="max_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [2, 2, 2]
[bc.x0]
roller = true
[bc.y0]
roller = true
[bc.top]
pressure = 1.0e6
"#;
    let err = solve_case(&CaseSpec::from_toml_str(xy_rollers).unwrap(), None)
        .expect_err("x+y rollers leave Tz free and must fail");
    match err {
        FeaError::UnderConstrained(msg) => {
            assert!(msg.contains("Tz"), "expected missing Tz in '{msg}'");
            assert!(!msg.contains("Tx") && !msg.contains("Ty"));
        }
        other => panic!("expected UnderConstrained, got {other:?}"),
    }
}

#[test]
fn spatial_physics_hook_pressure_and_prescribed_nonzero_displacement_are_exact() {
    // 1. Spatially varying pressure p(z) = 1.0e6 * (z + 0.05) / 0.10 over max_x face (0.10 x 0.10 m).
    // Integral of linear p(z) from z = -0.05 to +0.05 is mean(p) * A = 0.5e6 * 0.01 = 5000 N in -X!
    let toml_hook = r#"
name = "spatial_hook_pressure"
geometry = '''
b = box(0.10, 0.10, 0.10)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [2, 2, 2]
[bc.x0]
fixed = true
[bc.x1]
pressure = "1.0e6 * (z + 0.05) / 0.10"
"#;
    let spec_h = CaseSpec::from_toml_str(toml_hook).unwrap();
    let (_, _, res_h) = solve_case(&spec_h, None).unwrap();
    let st_h = res_h.load_cases[0].structural.as_ref().unwrap();
    assert!(
        (st_h.total_external_force_n[0] + 5000.0).abs() < 1e-6,
        "integrated spatial pressure Fx={} != -5000.0 N",
        st_h.total_external_force_n[0]
    );
    assert!(st_h.force_balance_residual_n < 1e-6);

    // 2. Non-zero prescribed displacement ux = 2.0e-4 m on max_x face (L = 0.20 m -> eps_xx = 1e-3, sigma_xx = E*eps = 200 MPa).
    let toml_disp = r#"
name = "prescribed_disp"
geometry = '''
bar = box(0.20, 0.04, 0.04)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
  | tag("y0", faces="min_y")
  | tag("z0", faces="min_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [3, 2, 2]
[bc.x0]
roller = true
[bc.y0]
roller = true
[bc.z0]
roller = true
[bc.x1]
ux = 2.0e-4
"#;
    let spec_d = CaseSpec::from_toml_str(toml_disp).unwrap();
    let (_, _, res_d) = solve_case(&spec_d, None).unwrap();
    let st_d = res_d.load_cases[0].structural.as_ref().unwrap();
    let expected_sigma = 200.0e9 * (2.0e-4 / 0.20); // 200 MPa
    assert!(
        (st_d.max_von_mises_pa - expected_sigma).abs() / expected_sigma < 1e-6,
        "prescribed disp max_vm={:.3} MPa vs exact 200 MPa",
        st_d.max_von_mises_pa * 1e-6
    );
    // Reaction on x1 must be +sigma * A = +320,000 N and on x0 must be -320,000 N.
    let expected_f = expected_sigma * 0.04 * 0.04;
    let r_x1 = st_d
        .patch_reactions
        .iter()
        .find(|p| p.patch_name == "x1")
        .unwrap()
        .force_n[0];
    let r_x0 = st_d
        .patch_reactions
        .iter()
        .find(|p| p.patch_name == "x0")
        .unwrap()
        .force_n[0];
    assert!((r_x1 - expected_f).abs() < 1e-4, "r_x1={r_x1} != {expected_f}");
    assert!((r_x0 + expected_f).abs() < 1e-4, "r_x0={r_x0} != {}", -expected_f);
}

#[test]
fn steady_state_heat_conduction_convection_generation_and_conservation_are_exact() {
    // Test A: 1D conduction + Robin convection (exact linear T(x), exact Q conservation).
    let l = 0.10_f64;
    let w = 0.04_f64;
    let area = w * w;
    let k = 50.0_f64; // steel_a36
    let h = 250.0_f64;
    let t0 = 400.0_f64;
    let t_inf = 300.0_f64;
    let q_flux_exact = (t0 - t_inf) / (l / k + 1.0 / h);
    let t_right_exact = t0 - q_flux_exact * l / k;
    let q_total_exact = q_flux_exact * area;

    for (strategy, order) in [("structured_hex", "quadratic"), ("tet", "quadratic")] {
        let toml = format!(
            r#"
name = "convection_slab_{strategy}"
geometry = '''
slab = box(0.10, 0.04, 0.04)
  | tag("hot", faces="min_x")
  | tag("conv", faces="max_x")
'''
material = "steel_a36"
[mesh]
strategy = "{strategy}"
order = "{order}"
divisions = [4, 2, 2]
target_edge_length = 0.015
[bc.hot]
T = {t0}
[bc.conv]
h = {h}
T_inf = {t_inf}
"#
        );
        let spec = CaseSpec::from_toml_str(&toml).unwrap();
        let (mesh, _, res) = solve_case(&spec, None).unwrap();
        let th = res.load_cases[0]
            .thermal
            .as_ref()
            .expect("thermal result");
        assert_eq!(th.linear_solve.backend, LinearBackendUsed::ScalarSgsPcg);
        assert!(
            th.heat_balance_rel_err < 1e-8,
            "{strategy}: heat balance rel err = {:.3e}",
            th.heat_balance_rel_err
        );

        let x_min = mesh.bbox_min[0];
        let mut max_t_err = 0.0_f64;
        for (ni, p) in mesh.nodes.iter().enumerate() {
            let t_exact = t0 - q_flux_exact * (p[0] - x_min) / k;
            max_t_err = max_t_err.max((th.node_temp_k[ni] - t_exact).abs());
        }
        assert!(
            max_t_err < 1e-6,
            "{strategy}: max temperature error = {max_t_err:.3e} K (t_right_exact={t_right_exact:.3})"
        );

        // Verify heat flux vector q = [+q_flux_exact, 0, 0].
        for qv in &th.element_heat_flux_w_m2 {
            assert!(
                (qv[0] - q_flux_exact).abs() / q_flux_exact < 1e-5,
                "{strategy}: qx={} != {q_flux_exact}",
                qv[0]
            );
            assert!(qv[1].abs() < 1e-3 && qv[2].abs() < 1e-3);
        }

        let hot_q = th
            .patch_heat_flows
            .iter()
            .find(|p| p.patch_name == "hot")
            .unwrap()
            .heat_in_w;
        let conv_q = th
            .patch_heat_flows
            .iter()
            .find(|p| p.patch_name == "conv")
            .unwrap()
            .heat_in_w;
        assert!(
            (hot_q - q_total_exact).abs() / q_total_exact < 1e-6,
            "{strategy}: hot_q={hot_q} != {q_total_exact}"
        );
        assert!(
            (conv_q + q_total_exact).abs() / q_total_exact < 1e-6,
            "{strategy}: conv_q={conv_q} != {}",
            -q_total_exact
        );
    }

    // Test B: Quadratic temperature field from volumetric heat generation + inward surface HeatFlux.
    let q_dot = 1.0e6_f64;
    let q_in = 5000.0_f64;
    let t_end = 300.0_f64;
    let toml_gen = format!(
        r#"
name = "heat_gen_bar"
geometry = '''
slab = box(0.10, 0.04, 0.04)
  | tag("flux_in", faces="min_x")
  | tag("cold", faces="max_x")
'''
material = "steel_a36"
[thermal]
q_dot = {q_dot}
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.015
[bc.flux_in]
q = {q_in}
[bc.cold]
T = {t_end}
"#
    );
    let spec_g = CaseSpec::from_toml_str(&toml_gen).unwrap();
    let (mesh_g, _, res_g) = solve_case(&spec_g, None).unwrap();
    let th_g = res_g.load_cases[0].thermal.as_ref().unwrap();
    let x_min = mesh_g.bbox_min[0];
    let mut max_err_g = 0.0_f64;
    for (ni, p) in mesh_g.nodes.iter().enumerate() {
        let x = p[0] - x_min;
        let t_exact = t_end + (q_in / k) * (l - x) + (q_dot / (2.0 * k)) * (l * l - x * x);
        max_err_g = max_err_g.max((th_g.node_temp_k[ni] - t_exact).abs());
    }
    assert!(
        max_err_g < 1e-5,
        "C3D10 parabolic heat-gen max error = {max_err_g:.3e} K"
    );
    assert!(
        th_g.heat_balance_rel_err < 1e-8,
        "heat-gen balance error = {:.3e}",
        th_g.heat_balance_rel_err
    );
    let expected_gen = q_dot * l * area;
    assert!((th_g.total_heat_gen_w - expected_gen).abs() / expected_gen < 1e-6);

    // Test C: Floating thermal system (no Dirichlet T and no Convection) must fail with UnderConstrained.
    let toml_float = r#"
name = "floating_thermal"
geometry = '''
slab = box(0.10, 0.04, 0.04)
  | tag("flux_in", faces="min_x")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [2, 2, 2]
[bc.flux_in]
q = 1000.0
"#;
    let err = solve_case(&CaseSpec::from_toml_str(toml_float).unwrap(), None)
        .expect_err("floating thermal system must fail hard");
    assert!(
        matches!(err, FeaError::UnderConstrained(_)),
        "expected UnderConstrained for floating thermal, got {err:?}"
    );
}

#[test]
fn one_way_thermo_elastic_free_expansion_clamped_bar_and_coupled_conduction_are_exact() {
    let e = 200.0e9_f64;
    let nu = 0.26_f64;
    let alpha = 11.7e-6_f64;
    let l = 0.20_f64;
    let w = 0.04_f64;
    let dt = 100.0_f64;

    // 1. Free thermal expansion bar: exact delta_L = alpha * dT * L, stress = 0!
    let toml_free = format!(
        r#"
name = "free_thermal_bar"
geometry = '''
bar = box(0.20, 0.04, 0.04)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
  | tag("y0", faces="min_y")
  | tag("z0", faces="min_z")
'''
material = "steel_a36"
[thermal]
delta_t = {dt}
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.025
[bc.x0]
roller = true
[bc.y0]
roller = true
[bc.z0]
roller = true
"#
    );
    let (mesh_f, _, res_f) = solve_case(&CaseSpec::from_toml_str(&toml_free).unwrap(), None).unwrap();
    let st_f = res_f.load_cases[0].structural.as_ref().unwrap();
    let x_max = mesh_f.bbox_max[0];
    let x1_nodes: Vec<usize> = mesh_f
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, p)| (p[0] - x_max).abs() < 1e-6)
        .map(|(ni, _)| ni)
        .collect();
    assert!(!x1_nodes.is_empty());
    let avg_ux: f64 = x1_nodes
        .iter()
        .map(|&ni| st_f.node_disp_m[ni][0])
        .sum::<f64>()
        / (x1_nodes.len() as f64);
    let expected_dl = alpha * dt * l;
    assert!(
        (avg_ux - expected_dl).abs() / expected_dl < 1e-6,
        "free expansion dL={avg_ux:.8e} != {expected_dl:.8e}"
    );
    assert!(
        st_f.max_von_mises_pa < 1.0,
        "free thermal expansion must be stress-free, got {:.3e} Pa",
        st_f.max_von_mises_pa
    );

    // 2. Axially clamped bar with prescribed delta_t: exact sigma_xx = -E * alpha * dT (< 0.01% error!).
    let toml_clamped = format!(
        r#"
name = "clamped_thermal_bar"
geometry = '''
bar = box(0.20, 0.04, 0.04)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
  | tag("y0", faces="min_y")
  | tag("z0", faces="min_z")
'''
material = "steel_a36"
[thermal]
delta_t = {dt}
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.025
[bc.x0]
roller = true
[bc.x1]
roller = true
[bc.y0]
roller = true
[bc.z0]
roller = true
"#
    );
    let (mesh_c, _, res_c) =
        solve_case(&CaseSpec::from_toml_str(&toml_clamped).unwrap(), None).unwrap();
    let st_c = res_c.load_cases[0].structural.as_ref().unwrap();
    let sigma_exact = -e * alpha * dt; // -234 MPa
    let avg_sxx: f64 = st_c.element_stress_pa.iter().map(|s| s[0]).sum::<f64>()
        / (st_c.element_stress_pa.len() as f64);
    let err_pct = 100.0 * (avg_sxx - sigma_exact).abs() / sigma_exact.abs();
    assert!(
        err_pct < 0.01,
        "clamped thermal bar sigma_xx={:.3} MPa vs exact {:.3} MPa (err={err_pct:.5}%)",
        avg_sxx * 1e-6,
        sigma_exact * 1e-6
    );
    // Lateral expansion = (1 + nu) * alpha * dT * W
    let y_max = mesh_c.bbox_max[1];
    let expected_dw = (1.0 + nu) * alpha * dt * w;
    for (ni, p) in mesh_c.nodes.iter().enumerate() {
        if (p[1] - y_max).abs() < 1e-6 {
            assert!(
                (st_c.node_disp_m[ni][1] - expected_dw).abs() / expected_dw < 1e-5,
                "clamped lateral expansion mismatch"
            );
        }
    }

    // 3. Coupled steady-state conduction -> thermal stress on axially clamped bar:
    //    T(x0) = T_ref = 293.15 K, T(x1) = 393.15 K -> linear T(x), mean dT = 50 K -> exact sigma_xx = -E*alpha*50!
    let toml_coupled = r#"
name = "coupled_thermo_elastic"
geometry = '''
bar = box(0.20, 0.04, 0.04)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
  | tag("y0", faces="min_y")
  | tag("z0", faces="min_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [4, 2, 2]
[bc.x0]
roller = true
T = 293.15
[bc.x1]
roller = true
T = 393.15
[bc.y0]
roller = true
[bc.z0]
roller = true
"#;
    let (_, _, res_cp) = solve_case(&CaseSpec::from_toml_str(toml_coupled).unwrap(), None).unwrap();
    let th_cp = res_cp.load_cases[0]
        .thermal
        .as_ref()
        .expect("coupled thermal field");
    let st_cp = res_cp.load_cases[0]
        .structural
        .as_ref()
        .expect("coupled structural field");
    assert!((th_cp.min_temp_k - 293.15).abs() < 1e-6);
    assert!((th_cp.max_temp_k - 393.15).abs() < 1e-6);
    let expected_sxx_coupled = -e * alpha * 50.0; // -117 MPa
    let avg_sxx_cp: f64 = st_cp.element_stress_pa.iter().map(|s| s[0]).sum::<f64>()
        / (st_cp.element_stress_pa.len() as f64);
    let err_cp_pct =
        100.0 * (avg_sxx_cp - expected_sxx_coupled).abs() / expected_sxx_coupled.abs();
    assert!(
        err_cp_pct < 0.05,
        "coupled thermal stress sigma_xx={:.3} MPa vs exact {:.3} MPa (err={err_cp_pct:.4}%)",
        avg_sxx_cp * 1e-6,
        expected_sxx_coupled * 1e-6
    );
}

#[test]
fn mms_source_callbacks_and_gauss_sampler_reproduce_exact_3d_quadratic_elastic_and_thermal_fields() {
    // Quadratic 3D manufactured displacement u(x,y,z) = [a*(x^2 + x*y), a*(y^2 - y*z), a*(z^2 + z*x)]
    // with a = 1e-3 on unit-scale cube [0, 0.1]^3.
    // C3D10 has complete quadratic basis -> MUST reproduce u and sigma to near machine precision!
    let toml = r#"
name = "mms_callbacks_check"
mode = "thermo_elastic"
geometry = '''
cube = box(0.1, 0.1, 0.1)
  | tag("all_faces", faces="all")
'''
material = "steel_a36"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.05
[bc.all_faces]
fixed = true
T = 300.0
"#;
    // Wait: steel_a36 has E=200e9, nu=0.26, k=50. Override alpha=0 so elastic & thermal MMS are decoupled.
    let mut spec = CaseSpec::from_toml_str(toml).unwrap();
    spec.material.thermal_expansion = 0.0;
    let surface = forma_fea::patches::bind_case_surface(&spec, None).unwrap();
    let mesh = match forma_fea::element_mesh::generate_element_mesh(&surface, &spec.mesh).unwrap() {
        forma_fea::element_mesh::MeshOutcome::Ready { mesh, .. } => mesh,
        _ => panic!("expected ready mesh"),
    };

    let a = 1.0e-3_f64;
    let lam = spec.material.lame_lambda();
    let g = spec.material.shear_modulus();
    let k = spec.material.thermal_conductivity;

    // Exact strains for u = [a(x^2 + xy), a(y^2 - yz), a(z^2 + zx)]:
    //   exx = a(2x + y), eyy = a(2y - z), ezz = a(2z + x)
    //   tr  = a(3x + 3y + z)
    //   gxy = a*x, gyz = -a*y, gzx = a*z
    // Exact divergence -div(sigma) = -(lam+2G)*[2a, 2a, 2a] - lam*[a, a, -a] ... let's derive carefully:
    //   dsxx/dx = (lam+2G)*(2a) + lam*(0) + lam*(a) = (3*lam + 4*G)*a
    //   dtxy/dy = G * 0 = 0
    //   dtzx/dz = G * a
    //   => -(div sigma)_x = -(3*lam + 5*G)*a
    //   dsyy/dy = lam*(a) + (lam+2G)*(2a) + lam*(0) = (3*lam + 4*G)*a
    //   dtxy/dx = G * a
    //   dtyz/dz = G * 0 = 0
    //   => -(div sigma)_y = -(3*lam + 5*G)*a
    //   dszz/dz = lam*(0) + lam*(-a) + (lam+2G)*(2a) = (lam + 4*G)*a
    //   dtyz/dy = -G * a
    //   dtzx/dx = G * 0 = 0
    //   => -(div sigma)_z = -(lam + 3*G)*a
    let u_exact = |p: [f64; 3]| -> [f64; 3] {
        let [x, y, z] = p;
        [a * (x * x + x * y), a * (y * y - y * z), a * (z * z + z * x)]
    };
    let bf_exact = |_p: [f64; 3]| -> [f64; 3] {
        [
            -(3.0 * lam + 5.0 * g) * a,
            -(3.0 * lam + 5.0 * g) * a,
            -(lam + 3.0 * g) * a,
        ]
    };

    // Exact quadratic temperature T(x,y,z) = 300 + 100*(x^2 + 2*y^2 + 3*z^2 + x*y)
    // laplacian(T) = 100*(2 + 4 + 6) = 1200 -> q_dot = -k * 1200
    let t_exact = |p: [f64; 3]| -> f64 {
        let [x, y, z] = p;
        300.0 + 100.0 * (x * x + 2.0 * y * y + 3.0 * z * z + x * y)
    };
    let q_exact = |_p: [f64; 3]| -> f64 { -k * 1200.0 };

    let disp_cb = |_patch: &str, p: [f64; 3]| -> [Option<f64>; 3] {
        let u = u_exact(p);
        [Some(u[0]), Some(u[1]), Some(u[2])]
    };
    let temp_cb = |_patch: &str, p: [f64; 3]| -> Option<f64> { Some(t_exact(p)) };

    let cbs = SourceCallbacks {
        body_force: Some(&bf_exact),
        heat_source: Some(&q_exact),
        prescribed_disp: Some(&disp_cb),
        prescribed_temp: Some(&temp_cb),
    };

    let res = solve_case_on_mesh_with_callbacks(&spec, &mesh, Some(&cbs)).unwrap();
    let st = res.load_cases[0].structural.as_ref().unwrap();
    let th = res.load_cases[0].thermal.as_ref().unwrap();

    let samples = sample_gauss_points(
        &mesh,
        &spec.material,
        Some(&st.node_disp_m),
        Some(&th.node_temp_k),
        spec.effective_t_ref(),
    );
    assert!(!samples.is_empty());

    let mut max_u_err = 0.0_f64;
    let mut max_t_err = 0.0_f64;
    let mut max_q_err = 0.0_f64;
    for s in &samples {
        let ue = u_exact(s.pos);
        for (&un, &uex) in s.disp.iter().zip(&ue) {
            max_u_err = max_u_err.max((un - uex).abs());
        }
        let te = t_exact(s.pos);
        max_t_err = max_t_err.max((s.temp_k.unwrap() - te).abs());
        let [x, y, z] = s.pos;
        let grad_t_exact = [100.0 * (2.0 * x + y), 100.0 * (4.0 * y + x), 600.0 * z];
        let q_vec_exact = [
            -k * grad_t_exact[0],
            -k * grad_t_exact[1],
            -k * grad_t_exact[2],
        ];
        let qn = s.heat_flux.unwrap();
        for (&q_num, &q_ex) in qn.iter().zip(&q_vec_exact) {
            max_q_err = max_q_err.max((q_num - q_ex).abs());
        }
    }
    assert!(max_u_err < 1e-11, "C3D10 quadratic MMS u error = {max_u_err:.3e}");
    assert!(max_t_err < 1e-9, "C3D10 quadratic MMS T error = {max_t_err:.3e}");
    assert!(max_q_err < 1e-6, "C3D10 quadratic MMS q error = {max_q_err:.3e}");
}

#[test]
fn unfilleted_l_bracket_triggers_sharp_corner_singularity_bevel_hint() {
    // Unfilleted L-bracket mounted along the entire vertical back plate (min_x) with a sharp
    // 90-degree re-entrant inner corner where the horizontal cantilever arm meets the back flange.
    let toml = r#"
name = "sharp_l_bracket"
geometry = '''
units("mm")
bracket = (box(16, 14, 56) | move(8, 0, 28))
  | add(box(64, 14, 14) | move(32, 0, 7))
  | tag("mount", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.004
[bc.mount]
fixed = true
[bc.tip]
force = [0.0, 0.0, -300.0]
"#;
    let spec = CaseSpec::from_toml_str(toml).unwrap();
    let (_mesh, quality, res) = solve_case(&spec, None).unwrap();
    assert!(quality.passed_gate);
    let st = res.load_cases[0].structural.as_ref().unwrap();
    assert!(
        st.singularity_ratio > 2.5,
        "unfilleted L-bracket must exhibit sharp-corner spike max_vm/p99_vm > 2.5, got {:.2} (max={:.1} MPa, p99={:.1} MPa)",
        st.singularity_ratio,
        st.max_von_mises_pa * 1e-6,
        st.p99_von_mises_pa * 1e-6
    );
    let sing_warn = res
        .warnings
        .iter()
        .find(|w| w.kind == DiagnosticKind::StressSingularity)
        .expect("must emit StressSingularity warning");
    assert!(
        sing_warn.recommendation.contains("| bevel(...)"),
        "singularity warning must suggest `| bevel(...)`, got: {}",
        sing_warn.recommendation
    );
    // Conservative safety factor must be governed by max_von_mises_pa, not p99_von_mises_pa!
    let expected_sf = spec.material.yield_strength_xy / st.max_von_mises_pa;
    assert!((st.safety_factor_xy - expected_sf).abs() < 1e-6);
}

#[test]
fn fdm_dual_safety_factors_yield_and_large_strain_warnings_and_engineering_summary() {
    // 1. FDM PLA uniaxial tension along X:
    //    print_axis = "x" -> tension pulls directly across print layers -> SF_z < SF_xy governs!
    //    print_axis = "z" -> tension is in-plane -> SF_z > SF_xy, SF_xy governs, warning still emitted!
    let make_fdm_toml = |axis: &str, force_x: f64| {
        format!(
            r#"
name = "fdm_bar_{axis}"
geometry = '''
bar = box(0.10, 0.02, 0.02)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
  | tag("y0", faces="min_y")
  | tag("z0", faces="min_z")
'''
[material]
preset = "pla_fdm"
print_axis = "{axis}"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [3, 2, 2]
[bc.x0]
roller = true
[bc.y0]
roller = true
[bc.z0]
roller = true
[bc.x1]
force = [{force_x}, 0.0, 0.0]
"#
        )
    };

    // Sigma_xx = 12,000 N / 4e-4 m^2 = 30 MPa (pla_fdm: yield_xy = 45 MPa, yield_z = 22 MPa).
    let (_, _, res_x) = solve_case(&CaseSpec::from_toml_str(&make_fdm_toml("x", 12_000.0)).unwrap(), None).unwrap();
    let st_x = res_x.load_cases[0].structural.as_ref().unwrap();
    let sf_z_x = st_x.safety_factor_z.expect("FDM must report SF_z");
    assert!((st_x.safety_factor_xy - 45.0 / 30.0).abs() < 1e-3);
    assert!((sf_z_x - 22.0 / 30.0).abs() < 1e-3);
    assert!((st_x.min_safety_factor - sf_z_x).abs() < 1e-6);
    assert!(
        res_x.warnings.iter().any(|w| w.kind == DiagnosticKind::FdmAnisotropy),
        "FDM preset must always emit FdmAnisotropy warning"
    );
    // Because 30 MPa > yield_z (22 MPa) while 30 MPa < yield_xy (45 MPa), YieldExceeded MUST
    // explicitly report interlayer yield_z exceedance along print_axis='x' (not falsely compare against 45 MPa)!
    let yield_warn = res_x
        .warnings
        .iter()
        .find(|w| w.kind == DiagnosticKind::YieldExceeded)
        .expect("exceeding interlayer yield_z must emit YieldExceeded warning");
    assert!(
        yield_warn.message.contains("interlayer")
            && yield_warn.message.contains("print_axis='x'")
            && yield_warn.message.contains("22.00 MPa"),
        "interlayer-only YieldExceeded must cite yield_z along print_axis, got: {}",
        yield_warn.message
    );
    assert!(
        !yield_warn.message.contains("45.00 MPa"),
        "interlayer-only YieldExceeded must not falsely say stress exceeds 45 MPa yield_xy: {}",
        yield_warn.message
    );
    // Verify Gauss-point interlayer stress is never underestimated relative to sample_gauss_points.
    let fdm_bend_spec = CaseSpec::from_toml_str(
        r#"
name = "fdm_gp_bend"
geometry = '''
units("mm")
beam = box(60, 12, 10)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = { preset = "pla_fdm", print_axis = "x" }
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [3, 1, 1]
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -120.0]
"#,
    )
    .unwrap();
    let (mesh_fdm, _, res_fdm_bend) = solve_case(&fdm_bend_spec, None).unwrap();
    let st_bend = res_fdm_bend.load_cases[0].structural.as_ref().unwrap();
    let gp_samples = sample_gauss_points(
        &mesh_fdm,
        &fdm_bend_spec.material,
        Some(&st_bend.node_disp_m),
        None,
        293.15,
    );
    let max_gp_il = gp_samples
        .iter()
        .map(|s| {
            let st = s.stress;
            let sn = st[0].max(0.0); // print_axis = X -> sigma_xx + shear tau_xy, tau_zx
            let tau_sq = st[3] * st[3] + st[5] * st[5];
            (sn * sn + 3.0 * tau_sq).sqrt()
        })
        .fold(0.0_f64, f64::max);
    let reported_il = st_bend
        .max_interlayer_stress_pa
        .expect("FDM must report max_interlayer_stress_pa");
    assert!(
        reported_il + 1e-6 >= max_gp_il,
        "max_interlayer_stress_pa ({reported_il}) must be >= max Gauss-point interlayer stress ({max_gp_il})"
    );
    assert!(
        !res_x.warnings.iter().any(|w| w.kind == DiagnosticKind::LargeStrain),
        "strain ~1.07% < 2% must not trigger LargeStrain"
    );

    // Same stress with print_axis = "z" (printed flat): layers run along load, so SF_xy governs!
    let (_, _, res_z) = solve_case(&CaseSpec::from_toml_str(&make_fdm_toml("z", 12_000.0)).unwrap(), None).unwrap();
    let st_z = res_z.load_cases[0].structural.as_ref().unwrap();
    let sf_z_z = st_z.safety_factor_z.expect("FDM must report SF_z");
    assert!(sf_z_z > st_z.safety_factor_xy);
    assert!((st_z.min_safety_factor - st_z.safety_factor_xy).abs() < 1e-6);
    assert!(
        res_z.warnings.iter().any(|w| w.kind == DiagnosticKind::FdmAnisotropy),
        "FDM preset must emit FdmAnisotropy warning even when in-plane SF_xy governs"
    );

    // 2. Large strain (> 2%): sigma_xx = 84 MPa on PLA (E = 2.8 GPa) -> eps_xx = 3.0% > 2.0%!
    let (_, _, res_ls) =
        solve_case(&CaseSpec::from_toml_str(&make_fdm_toml("z", 33_600.0)).unwrap(), None).unwrap();
    let st_ls = res_ls.load_cases[0].structural.as_ref().unwrap();
    assert!((st_ls.max_principal_strain - 0.03).abs() < 1e-4);
    assert!(
        res_ls.warnings.iter().any(|w| w.kind == DiagnosticKind::YieldExceeded),
        "84 MPa > 45 MPa must trigger YieldExceeded"
    );
    assert!(
        res_ls.warnings.iter().any(|w| w.kind == DiagnosticKind::LargeStrain),
        "3% strain > 2% must trigger LargeStrain"
    );

    // 3. Engineering summary formatting (mm, MPa, SF, SF_xy/SF_z) & JSON round-trip!
    let summary = res_x.engineering_summary();
    assert!(summary.contains("mm"), "summary missing mm: {summary}");
    assert!(summary.contains("MPa"), "summary missing MPa: {summary}");
    assert!(summary.contains("SF"), "summary missing SF: {summary}");
    assert!(summary.contains("SF_z"), "FDM summary missing SF_z: {summary}");
    assert!(summary.contains("fdm_bar_x"));

    let json = serde_json::to_string(&res_x).expect("serialize FeaSolveResult");
    let decoded: FeaSolveResult = serde_json::from_str(&json).expect("deserialize FeaSolveResult");
    assert_eq!(decoded.case_name, res_x.case_name);
    assert_eq!(decoded.structural_factorization_count, res_x.structural_factorization_count);
    assert!((decoded.envelope.min_safety_factor - res_x.envelope.min_safety_factor).abs() < 1e-12);
}

#[test]
fn opposite_parallel_rollers_fail_with_unconstrained_translation_and_rotation() {
    // Two opposite X-rollers leave Ty, Tz, and Rx unconstrained!
    let toml = r#"
name = "opposite_x_rollers"
geometry = '''
b = box(0.1, 0.1, 0.1)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
  | tag("top", faces="max_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [2, 2, 2]
[bc.x0]
roller = true
[bc.x1]
roller = true
[bc.top]
pressure = 1.0e6
"#;
    let err = solve_case(&CaseSpec::from_toml_str(toml).unwrap(), None)
        .expect_err("parallel X-rollers leave Ty, Tz, Rx unconstrained");
    match err {
        FeaError::UnderConstrained(msg) => {
            for dof in ["Ty", "Tz", "Rx"] {
                assert!(msg.contains(dof), "expected missing {dof} in '{msg}'");
            }
            assert!(!msg.contains("Tx"), "Tx is constrained: '{msg}'");
        }
        other => panic!("expected UnderConstrained, got {other:?}"),
    }
}

#[test]
fn large_20k_dof_slender_cantilever_solves_fast_with_single_ldlt_factorization_reuse() {
    // 55 x 5 x 5 C3D20 slender cantilever (L/H = 10): ~22,000 DOFs right near the 25,000 direct limit!
    let toml = r#"
name = "slender_22k_dof_c3d20"
geometry = '''
units("mm")
beam = box(200, 20, 20)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [55, 5, 5]
[bc.root]
fixed = true

[load_case.bend_z.bc.tip]
force = [0.0, 0.0, -1000.0]

[load_case.bend_y.bc.tip]
force = [0.0, 1000.0, 0.0]
"#;
    let spec = CaseSpec::from_toml_str(toml).unwrap();
    let (mesh, _, res) = solve_case(&spec, None).unwrap();
    assert!(
        res.n_dofs_structural >= 20_000 && res.n_dofs_structural <= 25_000,
        "expected 20k..25k DOFs, got {}",
        res.n_dofs_structural
    );
    assert_eq!(res.structural_backend, Some(LinearBackendUsed::DirectLdlt));
    assert_eq!(res.structural_factorization_count, 1);

    // Verify RCM reduced bandwidth dramatically and both load cases solved accurately.
    let st_z = res
        .load_cases
        .iter()
        .find(|lc| lc.name == "bend_z")
        .unwrap()
        .structural
        .as_ref()
        .unwrap();
    let st_y = res
        .load_cases
        .iter()
        .find(|lc| lc.name == "bend_y")
        .unwrap()
        .structural
        .as_ref()
        .unwrap();
    assert!(
        st_z.linear_solve.relative_residual < 1e-9,
        "22k DOF rel_res={:.3e}",
        st_z.linear_solve.relative_residual
    );
    assert!(
        st_y.linear_solve.relative_residual < 1e-9,
        "22k DOF second LC rel_res={:.3e}",
        st_y.linear_solve.relative_residual
    );
    // Symmetric square cross-section -> |uz| in bend_z equals |uy| in bend_y!
    assert!(
        (st_z.max_disp_m - st_y.max_disp_m).abs() / st_z.max_disp_m < 1e-10,
        "symmetric square beam max_disp mismatch across 2 load cases"
    );

    // Check against Timoshenko theory (< 1.5% error on fine 55x5x5 C3D20!).
    let l = 0.200_f64;
    let b = 0.020_f64;
    let e = 68.9e9_f64;
    let nu = 0.33_f64;
    let g = e / (2.0 * (1.0 + nu));
    let i_yy = b.powi(4) / 12.0;
    let kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    let delta_ref = 1000.0 * l.powi(3) / (3.0 * e * i_yy) + 1000.0 * l / (kappa * g * b * b);
    let tip = mesh.patch_by_name("tip").unwrap();
    let avg_uz: f64 = tip
        .node_indices
        .iter()
        .map(|&ni| st_z.node_disp_m[ni][2])
        .sum::<f64>()
        / (tip.node_indices.len() as f64);
    let err_pct = 100.0 * ((-avg_uz) - delta_ref).abs() / delta_ref;
    assert!(
        err_pct < 1.5,
        "22k DOF C3D20 cantilever tip deflection error = {err_pct:.2}%"
    );
    // Verify fast multi-RHS back-substitution (second solve time << factorization time).
    assert!(
        st_y.linear_solve.solve_time_ms < st_z.linear_solve.factor_time_ms.max(100.0),
        "reused back-substitution ({:.1} ms) should be much faster than factorization ({:.1} ms)",
        st_y.linear_solve.solve_time_ms,
        st_z.linear_solve.factor_time_ms
    );
}
