//! Integration tests for first-class 3-level Roache Grid Convergence Index (`GCI`)
//! in `forma-fea` (Issue #30 / ADR-0005).

use forma_fea::case_spec::{CaseSpec, GciTarget};
use forma_fea::element_mesh::ElementKind;
use forma_fea::gci::{
    compute_roache_gci, compute_roache_gci_named, run_fea_gci, FeaGciOptions, FeaGciReport,
    GciStatus,
};

#[test]
fn roache_gci_recovers_exact_order_and_handles_oscillatory_flat_diverging_without_nan() {
    // 1. Exact 2nd-order convergence: phi(h) = 2.5 + 1.2 * h^2, r = 1.5
    let h = [0.01_f64, 0.015, 0.0225];
    let phi = [
        2.5 + 1.2 * h[0] * h[0],
        2.5 + 1.2 * h[1] * h[1],
        2.5 + 1.2 * h[2] * h[2],
    ];
    let m = compute_roache_gci_named("max_disp_m", "m", h, phi, 5.0);
    assert_eq!(m.status, GciStatus::Converged);
    assert!((m.apparent_order - 2.0).abs() < 1e-6);
    assert!((m.phi_ext - 2.5).abs() < 1e-9);
    assert!(m.gci_fine_pct > 0.0 && m.gci_fine_pct < 0.1);
    assert!((m.asymptotic_ratio - 1.0).abs() < 0.02);

    // 2. Oscillatory triple (sign reversal) -> honest Oscillatory status, zero NaNs
    let osc = compute_roache_gci(h, [10.02, 9.96, 10.12], 5.0);
    assert_eq!(osc.status, GciStatus::Oscillatory);
    assert!(osc.apparent_order.is_finite() && (0.5..=4.0).contains(&osc.apparent_order));
    assert!(osc.phi_ext.is_finite());
    assert!(osc.gci_fine_pct.is_finite() && osc.gci_fine_pct >= 0.0);
    assert!(osc.asymptotic_ratio.is_finite());

    // 3. Exact flat constant triple -> Converged with GCI = 0%, zero NaNs
    let flat = compute_roache_gci(h, [100.0, 100.0, 100.0], 5.0);
    assert_eq!(flat.status, GciStatus::Converged);
    assert_eq!(flat.gci_fine_pct, 0.0);
    assert!((flat.phi_ext - 100.0).abs() < 1e-12);
    assert!(flat.asymptotic_ratio.is_finite());

    // 4. Exact zero triple -> Converged with GCI = 0%, zero divide-by-zero
    let zero = compute_roache_gci(h, [0.0, 0.0, 0.0], 5.0);
    assert_eq!(zero.status, GciStatus::Converged);
    assert_eq!(zero.gci_fine_pct, 0.0);
    assert_eq!(zero.phi_ext, 0.0);

    // 5. Monotonically diverging triple (singular-corner stress blow-up) -> NeedsRefinement, finite
    let div = compute_roache_gci(h, [420.0, 290.0, 240.0], 5.0);
    assert_eq!(div.status, GciStatus::NeedsRefinement);
    assert!(div.apparent_order.is_finite());
    assert!(div.phi_ext.is_finite());
    assert!(div.gci_fine_pct.is_finite() && div.gci_fine_pct > 5.0);
}

#[test]
fn structured_hex_cantilever_gci_converges_and_serializes_cleanly() {
    let toml = r#"
name = "cantilever_hex_gci"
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
divisions = [10, 2, 2]
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -500.0]
"#;
    let spec = CaseSpec::from_toml_str(toml).expect("parse cantilever spec");
    let report = run_fea_gci(&spec, &FeaGciOptions::default()).expect("run structured hex GCI");

    assert_eq!(report.case_name, "cantilever_hex_gci");
    assert_eq!(report.target, GciTarget::MaxDisp);
    assert_eq!(report.primary_metric, "max_disp_m");
    assert_eq!(report.levels.len(), 3);
    assert_eq!(report.levels[0].label, "coarse");
    assert_eq!(report.levels[1].label, "medium");
    assert_eq!(report.levels[2].label, "fine");
    assert!(report.levels.iter().all(|l| l.element_kind == ElementKind::C3D20));

    // Strictly monotonic refinement with r >= 1.25
    assert!(report.levels[0].n_elements < report.levels[1].n_elements);
    assert!(report.levels[1].n_elements < report.levels[2].n_elements);
    assert!(report.levels[0].n_dofs < report.levels[1].n_dofs);
    assert!(report.levels[1].n_dofs < report.levels[2].n_dofs);
    assert!(
        report.r_32 >= 1.25 && report.r_21 >= 1.25,
        "expected r >= 1.25, got r_32={:.3}, r_21={:.3}",
        report.r_32,
        report.r_21
    );

    // Primary metric max_disp converges well under 5%
    let primary = report.primary().expect("primary metric");
    assert_eq!(primary.name, "max_disp_m");
    assert!(primary.gci_fine_pct.is_finite() && primary.gci_fine_pct < 5.0);
    assert!(primary.apparent_order.is_finite());
    assert!(primary.phi_ext > 0.0 && primary.phi_ext.is_finite());
    assert_eq!(report.overall_status, GciStatus::Converged);

    // Secondary structural metrics p99_vm and max_vm are also tracked
    assert!(report.metric("p99_vm_pa").is_some());
    assert!(report.metric("max_vm_pa").is_some());

    // Compact summary & JSON file round-trip
    let summary = report.compact_summary();
    assert!(summary.contains("CONVERGED"), "summary: {summary}");
    assert!(summary.contains("cantilever_hex_gci"), "summary: {summary}");
    assert!(summary.contains("max_disp"), "summary: {summary}");
    assert!(summary.contains("mm"), "summary: {summary}");

    let tmp_path = std::env::temp_dir().join(format!(
        "forma_fea_gci_test_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_path);
    report.write_json(&tmp_path).expect("write GCI json");
    let raw = std::fs::read_to_string(&tmp_path).expect("read GCI json");
    let decoded: FeaGciReport = serde_json::from_str(&raw).expect("decode GCI json");
    assert_eq!(decoded.case_name, report.case_name);
    assert_eq!(decoded.levels.len(), 3);
    assert_eq!(decoded.primary_metric, report.primary_metric);
    assert_eq!(decoded.overall_status, report.overall_status);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn unstructured_c3d10_gci_scales_target_edge_and_supports_p99_vm_and_max_vm_targets() {
    let toml = r#"
name = "cantilever_c3d10_gci"
geometry = '''
units("mm")
beam = box(160, 20, 20)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "steel_a36"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.015
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -800.0]
"#;
    let spec = CaseSpec::from_toml_str(toml).expect("parse C3D10 spec");

    // 1. Default MaxDisp target on unstructured C3D10
    let report = run_fea_gci(
        &spec,
        &FeaGciOptions {
            refinement_ratio: Some(1.35),
            ..FeaGciOptions::default()
        },
    )
    .expect("run C3D10 GCI");

    assert!(report.levels.iter().all(|l| l.element_kind == ElementKind::C3D10));
    assert!(report.levels[0].n_elements < report.levels[1].n_elements);
    assert!(report.levels[1].n_elements < report.levels[2].n_elements);
    assert!(report.levels[0].n_dofs < report.levels[1].n_dofs);
    assert!(report.levels[1].n_dofs < report.levels[2].n_dofs);
    assert!(
        report.r_32 >= 1.25 && report.r_21 >= 1.25,
        "expected C3D10 r >= 1.25, got r_32={:.3}, r_21={:.3}",
        report.r_32,
        report.r_21
    );
    let disp_m = report.primary().expect("primary max_disp_m");
    assert_eq!(disp_m.name, "max_disp_m");
    assert!(
        disp_m.gci_fine_pct < 5.0 && disp_m.gci_fine_pct.is_finite(),
        "C3D10 cantilever max_disp GCI_fine = {:.2}%",
        disp_m.gci_fine_pct
    );
    assert_eq!(report.overall_status, GciStatus::Converged);

    // 2. Override target to P99Vm and MaxVm (also verified via [gci] table in CaseSpec)
    let report_p99 = run_fea_gci(
        &spec,
        &FeaGciOptions {
            target: Some(GciTarget::P99Vm),
            refinement_ratio: Some(1.35),
            ..FeaGciOptions::default()
        },
    )
    .expect("run C3D10 P99Vm GCI");
    assert_eq!(report_p99.target, GciTarget::P99Vm);
    assert_eq!(report_p99.primary_metric, "p99_vm_pa");
    assert!(report_p99.primary().unwrap().gci_fine_pct.is_finite());

    let mut spec_max_vm = spec;
    spec_max_vm.gci = Some(forma_fea::case_spec::GciConfig {
        target: GciTarget::MaxVm,
        refinement_ratio: 1.35,
        levels: 3,
        target_gci_pct: 5.0,
    });
    let report_max_vm = run_fea_gci(&spec_max_vm, &FeaGciOptions::default())
        .expect("run C3D10 MaxVm GCI from CaseSpec [gci]");
    assert_eq!(report_max_vm.target, GciTarget::MaxVm);
    assert_eq!(report_max_vm.primary_metric, "max_vm_pa");
    assert!(report_max_vm.primary().unwrap().gci_fine_pct.is_finite());
}

#[test]
fn solid_cylinder_thermal_and_thermo_elastic_gci_track_all_active_metrics() {
    // 1. Structured solid cylinder C3D20 under axial compression
    let cyl_toml = r#"
name = "shaft_c3d20_gci"
geometry = '''
units("mm")
shaft = cyl(15, 60, segs=32, axis="z")
  | tag("base", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "ti_6al_4v"
[mesh]
strategy = "structured_hex"
order = "quadratic"
radial_divisions = 2
circumferential_divisions = 12
axial_divisions = 3
[bc.base]
fixed = true
[bc.top]
pressure = 10.0e6
"#;
    let cyl_spec = CaseSpec::from_toml_str(cyl_toml).expect("parse cyl spec");
    let cyl_rep = run_fea_gci(
        &cyl_spec,
        &FeaGciOptions {
            refinement_ratio: Some(1.35),
            ..FeaGciOptions::default()
        },
    )
    .expect("run solid cyl GCI");
    assert_eq!(cyl_rep.overall_status, GciStatus::Converged);
    assert!(cyl_rep.r_32 >= 1.25 && cyl_rep.r_21 >= 1.25);
    assert!(cyl_rep.primary().unwrap().gci_fine_pct < 5.0);

    // 2. Pure thermal 3D solid conduction -> auto-defaults target to MaxTemp!
    let th_toml = r#"
name = "thermal_block_gci"
mode = "thermal"
geometry = '''
block = box(0.10, 0.06, 0.04)
  | tag("cold", faces="min_x")
  | tag("hot", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [4, 2, 2]
[thermal]
q_dot = 2.0e6
[bc.cold]
T = 300.0
[bc.hot]
h = 80.0
T_inf = 300.0
"#;
    let th_spec = CaseSpec::from_toml_str(th_toml).expect("parse thermal spec");
    let th_rep = run_fea_gci(&th_spec, &FeaGciOptions::default()).expect("run thermal GCI");
    assert_eq!(th_rep.target, GciTarget::MaxTemp);
    assert_eq!(th_rep.primary_metric, "max_temp_k");
    assert_eq!(th_rep.metrics.len(), 1);
    assert_eq!(th_rep.overall_status, GciStatus::Converged);
    assert!(th_rep.primary().unwrap().gci_fine_pct < 1.0);
    assert!(th_rep.compact_summary().contains("max_temp"));

    // 3. Coupled thermo-elastic tracks all 4 metrics: max_disp, p99_vm, max_vm, max_temp
    let te_toml = r#"
name = "thermo_elastic_gci"
mode = "thermo_elastic"
geometry = '''
bar = box(0.10, 0.04, 0.04)
  | tag("left", faces="min_x")
  | tag("right", faces="max_x")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [4, 2, 2]
[bc.left]
fixed = true
T = 293.15
[bc.right]
T = 393.15
"#;
    let te_spec = CaseSpec::from_toml_str(te_toml).expect("parse thermo-elastic spec");
    let te_rep = run_fea_gci(&te_spec, &FeaGciOptions::default()).expect("run thermo-elastic GCI");
    assert_eq!(te_rep.target, GciTarget::MaxDisp);
    assert!(te_rep.metric("max_disp_m").is_some());
    assert!(te_rep.metric("p99_vm_pa").is_some());
    assert!(te_rep.metric("max_vm_pa").is_some());
    assert!(te_rep.metric("max_temp_k").is_some());
    assert_eq!(te_rep.overall_status, GciStatus::Converged);

    // 4. Hollow thick-walled cylinder structured C3D20 radial conduction GCI
    let hollow_toml = r#"
name = "hollow_cyl_thermal_gci"
mode = "thermal"
geometry = '''
units("mm")
bore = cyl(20, 40, segs=48, axis="z") | tag("inner", faces="side")
outer = cyl(40, 20, segs=48, axis="z") | tag("outer", faces="side")
vessel = outer | cut(bore)
'''
material = "steel_304"
[mesh]
strategy = "structured_hex"
order = "quadratic"
radial_divisions = 2
circumferential_divisions = 16
axial_divisions = 1
[bc.inner]
T = 400.0
[bc.outer]
h = 50.0
T_inf = 300.0
"#;
    let hollow_spec = CaseSpec::from_toml_str(hollow_toml).expect("parse hollow cyl thermal spec");
    let hollow_rep = run_fea_gci(
        &hollow_spec,
        &FeaGciOptions {
            refinement_ratio: Some(1.35),
            ..FeaGciOptions::default()
        },
    )
    .expect("run hollow cyl thermal GCI");
    assert_eq!(hollow_rep.target, GciTarget::MaxTemp);
    assert!(hollow_rep.r_32 >= 1.25 && hollow_rep.r_21 >= 1.25);
    assert_eq!(hollow_rep.overall_status, GciStatus::Converged);
}

#[test]
fn sharp_corner_l_bracket_flags_singularity_warning_while_tracking_max_disp_and_p99_vm() {
    let toml = r#"
name = "sharp_l_bracket_gci"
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
target_edge_length = 0.006
[bc.mount]
fixed = true
[bc.tip]
force = [0.0, 0.0, -300.0]
"#;
    let spec = CaseSpec::from_toml_str(toml).expect("parse L-bracket spec");
    let report = run_fea_gci(
        &spec,
        &FeaGciOptions {
            refinement_ratio: Some(1.30),
            ..FeaGciOptions::default()
        },
    )
    .expect("run sharp L-bracket GCI");

    // Must flag SingularityWarning because max_vm / p99_vm > 2.5 at re-entrant corner
    assert!(
        report.has_singularity_warning(),
        "expected SingularityWarning on unfilleted L-bracket; ratios = {:?}",
        report
            .levels
            .iter()
            .map(|l| l.singularity_ratio)
            .collect::<Vec<_>>()
    );
    let sw = report.singularity_warnings.last().unwrap();
    assert!(sw.singularity_ratio > 2.5);
    assert!(sw.recommendation.contains("| bevel(...)"));

    // All metrics remain completely finite (no NaN/Inf) even with sharp corner stress growth
    for m in &report.metrics {
        assert!(m.gci_fine_pct.is_finite(), "non-finite GCI for {}", m.name);
        assert!(m.apparent_order.is_finite(), "non-finite p for {}", m.name);
        assert!(m.phi_ext.is_finite(), "non-finite phi_ext for {}", m.name);
        assert!(
            m.asymptotic_ratio.is_finite(),
            "non-finite AR for {}",
            m.name
        );
    }

    // Displacement remains singularity-resilient and converges well!
    let disp = report.metric("max_disp_m").expect("max_disp_m");
    assert!(
        disp.gci_fine_pct < 5.0,
        "displacement GCI on sharp L-bracket should stay < 5%, got {:.2}%",
        disp.gci_fine_pct
    );
    assert_eq!(report.overall_status, GciStatus::Converged);
    assert!(report.compact_summary().contains("singularity:"));
}

#[test]
fn invalid_gci_options_and_mode_target_mismatches_fail_cleanly() {
    let struct_toml = r#"
name = "struct_only"
geometry = '''
b = box(0.1, 0.04, 0.04)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "steel_a36"
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -100.0]
"#;
    let struct_spec = CaseSpec::from_toml_str(struct_toml).unwrap();

    // Invalid refinement ratio < MIN_GCI_REFINEMENT_RATIO
    assert!(run_fea_gci(
        &struct_spec,
        &FeaGciOptions {
            refinement_ratio: Some(1.05),
            ..FeaGciOptions::default()
        },
    )
    .is_err());

    // Invalid target_gci_pct <= 0
    assert!(run_fea_gci(
        &struct_spec,
        &FeaGciOptions {
            target_gci_pct: Some(0.0),
            ..FeaGciOptions::default()
        },
    )
    .is_err());

    // MaxTemp on structural-only case
    assert!(run_fea_gci(
        &struct_spec,
        &FeaGciOptions {
            target: Some(GciTarget::MaxTemp),
            ..FeaGciOptions::default()
        },
    )
    .is_err());

    // MaxDisp on thermal-only case
    let th_toml = r#"
name = "th_only"
mode = "thermal"
geometry = '''
b = box(0.1, 0.04, 0.04)
  | tag("a", faces="min_x")
  | tag("b", faces="max_x")
'''
material = "steel_a36"
[bc.a]
T = 300.0
[bc.b]
T = 350.0
"#;
    let th_spec = CaseSpec::from_toml_str(th_toml).unwrap();
    assert!(run_fea_gci(
        &th_spec,
        &FeaGciOptions {
            target: Some(GciTarget::MaxDisp),
            ..FeaGciOptions::default()
        },
    )
    .is_err());
}

