//! Integration and verification tests for 3-level Roache Grid Convergence Index (`GCI`)
//! mesh-independence checks (Issue #20 / ADR-0004).

use forma_cfd::case_spec::CaseSpec;
use forma_cfd::error::CfdError;
use forma_cfd::gci::{compute_roache_gci, run_gci, GciOptions, GciReport, GciStatus};
use forma_cfd::mesher::MesherKind;
use forma_cfd::physics_hook::HookVariant;
use forma_cfd::pipeline::{run_case, PipelineStatus, RunOptions};

#[test]
fn roache_gci_recovers_exact_second_order_convergence_and_extrapolation() {
    // Exact 2nd-order function: phi(h) = 10.0 + 2.0 * h^2
    // Equal refinement ratio r_21 = r_32 = 1.5 (fine -> medium -> coarse)
    let h = [0.10_f64, 0.15, 0.225];
    let phi = [
        10.0 + 2.0 * h[0] * h[0],
        10.0 + 2.0 * h[1] * h[1],
        10.0 + 2.0 * h[2] * h[2],
    ];

    let m = compute_roache_gci(h, phi, 5.0);
    assert_eq!(m.status, GciStatus::Converged);
    assert!(
        (m.apparent_order - 2.0).abs() < 1e-6,
        "expected p ~= 2.0, got {}",
        m.apparent_order
    );
    assert!(
        (m.phi_ext - 10.0).abs() < 1e-9,
        "expected phi_ext ~= 10.0, got {}",
        m.phi_ext
    );
    assert!(
        (m.r_21 - 1.5).abs() < 1e-9 && (m.r_32 - 1.5).abs() < 1e-9,
        "unexpected ratios r_21={} r_32={}",
        m.r_21,
        m.r_32
    );
    assert!(
        (m.asymptotic_ratio - 1.0).abs() < 0.02,
        "expected asymptotic_ratio ~= 1.0, got {}",
        m.asymptotic_ratio
    );
    assert!(
        m.gci_fine_pct > 0.0 && m.gci_fine_pct < 0.5,
        "expected small positive GCI_fine, got {}%",
        m.gci_fine_pct
    );
    assert!(m.gci_coarse_pct > m.gci_fine_pct);

    // Non-equal refinement ratios r_21 = 1.25, r_32 = 1.6 (generalized Celik q(p) solve)
    let h_uneq = [0.05_f64, 0.0625, 0.10];
    let phi_uneq = [
        10.0 + 2.0 * h_uneq[0] * h_uneq[0],
        10.0 + 2.0 * h_uneq[1] * h_uneq[1],
        10.0 + 2.0 * h_uneq[2] * h_uneq[2],
    ];
    let m_uneq = compute_roache_gci(h_uneq, phi_uneq, 5.0);
    assert_eq!(m_uneq.status, GciStatus::Converged);
    assert!(
        (m_uneq.apparent_order - 2.0).abs() < 1e-6,
        "unequal-ratio p expected 2.0, got {}",
        m_uneq.apparent_order
    );
    assert!(
        (m_uneq.phi_ext - 10.0).abs() < 1e-9,
        "unequal-ratio phi_ext expected 10.0, got {}",
        m_uneq.phi_ext
    );

    // Coarse-to-fine ordering normalizes to identical result
    let m_rev = compute_roache_gci(
        [h_uneq[2], h_uneq[1], h_uneq[0]],
        [phi_uneq[2], phi_uneq[1], phi_uneq[0]],
        5.0,
    );
    assert!((m_rev.apparent_order - m_uneq.apparent_order).abs() < 1e-12);
    assert!((m_rev.phi_ext - m_uneq.phi_ext).abs() < 1e-12);
    assert!((m_rev.gci_fine_pct - m_uneq.gci_fine_pct).abs() < 1e-12);

    // Tight target threshold triggers NeedsRefinement when GCI_fine > target
    let m_strict = compute_roache_gci(h, phi, 0.05);
    assert_eq!(m_strict.status, GciStatus::NeedsRefinement);
}

#[test]
fn roache_gci_handles_oscillatory_exact_constant_and_diverging_sequences_without_nan() {
    // 1. Oscillatory sequence (sign change: eps_32 and eps_21 have opposite signs)
    let h = [0.10_f64, 0.15, 0.225];
    let phi_osc = [10.02_f64, 9.95, 10.15];
    let osc = compute_roache_gci(h, phi_osc, 5.0);
    assert_eq!(osc.status, GciStatus::Oscillatory);
    assert!(osc.apparent_order.is_finite() && (0.5..=4.0).contains(&osc.apparent_order));
    assert!(osc.phi_ext.is_finite());
    assert!(osc.gci_fine_pct.is_finite() && osc.gci_fine_pct >= 0.0);
    assert!(osc.gci_coarse_pct.is_finite() && osc.gci_coarse_pct >= 0.0);
    assert!(osc.asymptotic_ratio.is_finite());
    assert!(osc.approx_rel_error_pct.is_finite());
    assert!(osc.ext_rel_error_pct.is_finite());

    // 2. Exact constant / zero-difference sequence -> Converged, GCI_fine = 0%, phi_ext = phi_1
    let phi_const = [42.5_f64, 42.5, 42.5];
    let exact = compute_roache_gci(h, phi_const, 5.0);
    assert_eq!(exact.status, GciStatus::Converged);
    assert_eq!(exact.gci_fine_pct, 0.0);
    assert!((exact.phi_ext - 42.5).abs() < 1e-12);
    assert!(exact.apparent_order.is_finite());
    assert!(exact.asymptotic_ratio.is_finite());

    // 3. Zero-valued exact sequence -> still finite and Converged with GCI = 0%
    let zero_exact = compute_roache_gci(h, [0.0, 0.0, 0.0], 5.0);
    assert_eq!(zero_exact.status, GciStatus::Converged);
    assert_eq!(zero_exact.gci_fine_pct, 0.0);
    assert_eq!(zero_exact.phi_ext, 0.0);
    assert!(zero_exact.asymptotic_ratio.is_finite());

    // 4. Monotonically diverging sequence (error growing as h shrinks) -> NeedsRefinement, finite
    let phi_div = [14.0_f64, 11.0, 10.5];
    let div = compute_roache_gci(h, phi_div, 5.0);
    assert_eq!(div.status, GciStatus::NeedsRefinement);
    assert!(div.apparent_order.is_finite() && (0.5..=4.0).contains(&div.apparent_order));
    assert!(div.phi_ext.is_finite());
    assert!(div.gci_fine_pct.is_finite() && div.gci_fine_pct > 5.0);
    assert!(div.asymptotic_ratio.is_finite());

    // 5. Coarse == medium, fine shifted -> no ln(0) NaN
    let phi_flat_coarse = [10.5_f64, 10.0, 10.0];
    let flat = compute_roache_gci(h, phi_flat_coarse, 5.0);
    assert!(flat.apparent_order.is_finite());
    assert!(flat.phi_ext.is_finite());
    assert!(flat.gci_fine_pct.is_finite());
    assert!(flat.asymptotic_ratio.is_finite());

    // 6. Wire serialization uses exact snake_case enum strings
    assert_eq!(
        serde_json::to_string(&GciStatus::Converged).expect("ser"),
        "\"converged\""
    );
    assert_eq!(
        serde_json::to_string(&GciStatus::Oscillatory).expect("ser"),
        "\"oscillatory\""
    );
    assert_eq!(
        serde_json::to_string(&GciStatus::NeedsRefinement).expect("ser"),
        "\"needs_refinement\""
    );
}

#[test]
fn live_gci_on_minimal_poiseuille_circular_pipe_converges_under_5_pct() {
    let pipe_toml = r#"
name = "gci_poiseuille_pipe"
geometry = '''
pipe = cyl(0.05, 1.0, segs=32, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.001)"
[bc.outlet]
p = 0.0
"#;
    let non_empty_lines = pipe_toml.lines().filter(|l| !l.trim().is_empty()).count();
    assert!(
        non_empty_lines <= 12,
        "expected minimal ~10-line pipe Case Spec, got {non_empty_lines} lines"
    );

    let spec = CaseSpec::from_toml_str(pipe_toml).expect("minimal pipe parses");
    let report = run_gci(&spec, &GciOptions::default()).expect("3-level pipe GCI runs");

    assert_eq!(report.case_name, "gci_poiseuille_pipe");
    assert_eq!(report.coarse().mesher_kind, MesherKind::StructuredPipeOGrid);
    assert_eq!(report.medium().mesher_kind, MesherKind::StructuredPipeOGrid);
    assert_eq!(report.fine().mesher_kind, MesherKind::StructuredPipeOGrid);

    assert!(
        report.coarse().n_cells < report.medium().n_cells
            && report.medium().n_cells < report.fine().n_cells,
        "expected strict cell progression coarse < medium < fine, got {}/{}/{}",
        report.coarse().n_cells,
        report.medium().n_cells,
        report.fine().n_cells
    );
    assert!(
        report.r_21 >= 1.15 && report.r_32 >= 1.15,
        "expected effective ratios >= 1.15, got r_21={:.3}, r_32={:.3}",
        report.r_21,
        report.r_32
    );
    assert!(report.coarse().converged && report.medium().converged && report.fine().converged);

    // Isothermal pipe evaluates delta_p_pa and max_velocity_m_s (no bulk_outlet_temp_k)
    let dp = report.metric("delta_p_pa").expect("delta_p_pa metric");
    let umax = report
        .metric("max_velocity_m_s")
        .expect("max_velocity_m_s metric");
    assert!(report.metric("bulk_outlet_temp_k").is_none());

    for m in [dp, umax] {
        assert!(m.apparent_order.is_finite() && (0.5..=4.0).contains(&m.apparent_order));
        assert!(m.phi_ext.is_finite());
        assert!(m.asymptotic_ratio.is_finite());
        assert!(
            m.gci_fine_pct.is_finite() && m.gci_fine_pct < 5.0,
            "metric '{}' GCI_fine = {:.3}% >= 5.0% (values={:?}, p={:.3}, ext={:.6})",
            m.name,
            m.gci_fine_pct,
            m.values,
            m.apparent_order,
            m.phi_ext
        );
    }

    assert_eq!(
        report.status,
        GciStatus::Converged,
        "expected Converged pipe GCI, got:\n{}",
        report.format_compact()
    );

    // Compact summary (~80 tokens) includes cells, metrics, and verdict
    let compact = report.format_compact();
    assert!(compact.contains("CONVERGED"), "compact={compact}");
    assert!(
        compact.contains(&format!(
            "{}/{}/{}",
            report.coarse().n_cells,
            report.medium().n_cells,
            report.fine().n_cells
        )),
        "compact missing cell triple: {compact}"
    );
    assert!(compact.contains("dP:"), "compact={compact}");
    assert!(compact.contains("Umax:"), "compact={compact}");
    assert!(compact.contains("GCI="), "compact={compact}");
    assert!(
        compact.len() < 450,
        "compact GCI summary should stay ~80 tokens (<450 bytes), got {} bytes:\n{compact}",
        compact.len()
    );

    // JSON round-trip preserves structure and metrics
    let json = report.to_json_pretty().expect("serialize GciReport");
    let rt: GciReport = serde_json::from_str(&json).expect("deserialize GciReport");
    assert_eq!(rt.case_name, report.case_name);
    assert_eq!(rt.status, report.status);
    assert_eq!(rt.levels.len(), 3);
    assert_eq!(rt.metrics.len(), report.metrics.len());
    for (a, b) in rt.metrics.iter().zip(&report.metrics) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.status, b.status);
        assert!((a.gci_fine_pct - b.gci_fine_pct).abs() < 1e-12);
        assert!((a.phi_ext - b.phi_ext).abs() < 1e-12);
    }
}

#[test]
fn live_gci_on_minimal_heated_rectangular_duct_includes_thermal_metric_under_5_pct() {
    // Laminar forced-convection heated square duct (Re ~= 80, L/D = 10)
    let duct_toml = r#"
name = "gci_heated_duct"
geometry = '''
duct = box(0.40, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.002)"
T = 300.0
[bc.outlet]
p = 0.0
[bc.heater]
q = 2500.0
[mesh]
divisions = [16, 10, 10]
[gci]
refinement_ratio = 1.4
target_gci_pct = 5.0
"#;
    let spec = CaseSpec::from_toml_str(duct_toml).expect("minimal heated duct parses");
    assert!(spec.thermal_active());

    let report = run_gci(&spec, &GciOptions::default()).expect("3-level heated duct GCI runs");
    assert_eq!(report.coarse().mesher_kind, MesherKind::StructuredDuct);
    assert_eq!(report.medium().mesher_kind, MesherKind::StructuredDuct);
    assert_eq!(report.fine().mesher_kind, MesherKind::StructuredDuct);
    assert!(
        report.coarse().n_cells < report.medium().n_cells
            && report.medium().n_cells < report.fine().n_cells,
        "expected coarse < medium < fine cells, got {}/{}/{}",
        report.coarse().n_cells,
        report.medium().n_cells,
        report.fine().n_cells
    );
    assert!(
        report.r_21 >= 1.15 && report.r_32 >= 1.15,
        "expected effective ratios >= 1.15, got r_21={:.3}, r_32={:.3}",
        report.r_21,
        report.r_32
    );

    let dp = report.metric("delta_p_pa").expect("delta_p_pa metric");
    let umax = report
        .metric("max_velocity_m_s")
        .expect("max_velocity_m_s metric");
    let tout = report
        .metric("bulk_outlet_temp_k")
        .expect("bulk_outlet_temp_k metric");

    for m in [dp, umax, tout] {
        assert!(m.apparent_order.is_finite() && (0.5..=4.0).contains(&m.apparent_order));
        assert!(m.phi_ext.is_finite());
        assert!(m.asymptotic_ratio.is_finite());
        assert!(
            m.gci_fine_pct.is_finite() && m.gci_fine_pct < 5.0,
            "metric '{}' GCI_fine = {:.3}% >= 5.0% (values={:?}, p={:.3}, ext={:.6})",
            m.name,
            m.gci_fine_pct,
            m.values,
            m.apparent_order,
            m.phi_ext
        );
    }

    assert_eq!(
        report.status,
        GciStatus::Converged,
        "expected Converged heated duct GCI, got:\n{}",
        report.format_compact()
    );
    assert!(report.max_gci_fine_pct() < 5.0);
    let compact = report.format_compact();
    assert!(compact.contains("T_out:"), "compact missing T_out: {compact}");
    assert!(
        compact.len() < 450,
        "compact heated duct GCI summary unexpectedly verbose ({} bytes):\n{compact}",
        compact.len()
    );
}

#[test]
fn live_gci_honestly_flags_under_resolved_entrance_duct_as_needs_refinement() {
    // High-Re (Re ~= 600) short developing duct with uniform inlet has an under-resolved
    // inlet boundary layer at default coarse/medium/fine density -> honest NeedsRefinement.
    let duct_toml = r#"
name = "under_resolved_entrance"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = 0.015
[bc.outlet]
p = 0.0
"#;
    let spec = CaseSpec::from_toml_str(duct_toml).expect("under-resolved duct parses");
    let report = run_gci(&spec, &GciOptions::default()).expect("GCI runs cleanly");

    assert_eq!(report.status, GciStatus::NeedsRefinement);
    assert!(report.coarse().n_cells < report.medium().n_cells);
    assert!(report.medium().n_cells < report.fine().n_cells);
    for m in &report.metrics {
        assert!(m.apparent_order.is_finite());
        assert!(m.phi_ext.is_finite());
        assert!(m.gci_fine_pct.is_finite());
        assert!(m.gci_coarse_pct.is_finite());
        assert!(m.asymptotic_ratio.is_finite());
    }
    assert!(report.format_compact().contains("NEEDS_REFINEMENT"));
}

#[test]
fn live_gci_supports_unstructured_tet_scaling_max_cells_cap_variant_and_validation() {
    // 1. Unstructured tetrahedral target_edge_length scaling
    let tet_toml = r#"
name = "gci_tet_duct"
geometry = '''
duct = box(0.20, 0.05, 0.05)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = { preset = "water", viscosity = 2.0e-3 }
[bc.inlet]
u = 0.01
[bc.outlet]
p = 0.0
[mesh]
strategy = "tet"
target_edge_length = 0.028
max_cells = 15000
[solver]
max_iterations = 400
relaxation_u = 0.6
relaxation_p = 0.25
"#;
    let tet_spec = CaseSpec::from_toml_str(tet_toml).expect("tet spec parses");
    let tet_opts = GciOptions {
        refinement_ratio: Some(1.3),
        ..GciOptions::default()
    };
    let tet_rep = run_gci(&tet_spec, &tet_opts).expect("unstructured tet GCI runs");
    assert_eq!(tet_rep.coarse().mesher_kind, MesherKind::UnstructuredTet);
    assert_eq!(tet_rep.medium().mesher_kind, MesherKind::UnstructuredTet);
    assert_eq!(tet_rep.fine().mesher_kind, MesherKind::UnstructuredTet);
    assert!(tet_rep.coarse().n_cells < tet_rep.medium().n_cells);
    assert!(tet_rep.medium().n_cells < tet_rep.fine().n_cells);
    assert!(tet_rep.fine().n_cells <= 15_000);
    assert!(tet_rep.r_21 >= 1.15 && tet_rep.r_32 >= 1.15);
    for m in &tet_rep.metrics {
        assert!(m.apparent_order.is_finite());
        assert!(m.phi_ext.is_finite());
        assert!(m.gci_fine_pct.is_finite());
        assert!(m.asymptotic_ratio.is_finite());
    }

    // 2. Structured max_cells cap + Variant evaluation
    let capped_toml = r#"
name = "gci_capped_variant"
geometry = '''
duct = box(0.20, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "uniform(0.002)"
u_variant = "parabolic(0.002)"
[bc.outlet]
p = 0.0
[mesh]
divisions = [12, 8, 8]
max_cells = 1500
"#;
    let capped_spec = CaseSpec::from_toml_str(capped_toml).expect("capped spec parses");
    let var_opts = GciOptions {
        refinement_ratio: Some(1.35),
        variant: HookVariant::Variant,
        ..GciOptions::default()
    };
    let var_rep = run_gci(&capped_spec, &var_opts).expect("capped variant GCI runs");
    assert_eq!(var_rep.variant, HookVariant::Variant);
    assert!(var_rep.fine().n_cells <= 1500);
    assert!(var_rep.coarse().n_cells < var_rep.medium().n_cells);
    assert!(var_rep.medium().n_cells < var_rep.fine().n_cells);
    assert!(var_rep.r_21 >= 1.15 && var_rep.r_32 >= 1.15);

    // 3. Invalid GciOptions fail cleanly with actionable errors
    let bad_ratio = GciOptions {
        refinement_ratio: Some(1.05),
        ..GciOptions::default()
    };
    assert!(run_gci(&capped_spec, &bad_ratio).is_err());

    let bad_target = GciOptions {
        target_gci_pct: Some(0.0),
        ..GciOptions::default()
    };
    assert!(run_gci(&capped_spec, &bad_target).is_err());
}

#[test]
fn roache_gci_preserves_nonzero_uncertainty_for_micro_scale_values() {
    // Exact 2nd-order sequence at ~1e-12 magnitude must NOT be masked to 0.0% by a 1.0 floor in zero_tol.
    let h = [0.10_f64, 0.15, 0.225];
    let base = 1.0e-12_f64;
    let coeff = 2.0e-12_f64;
    let phi = [
        base + coeff * h[0] * h[0],
        base + coeff * h[1] * h[1],
        base + coeff * h[2] * h[2],
    ];
    let m = compute_roache_gci(h, phi, 5.0);
    assert!(
        m.gci_fine_pct > 0.0,
        "micro-scale GCI_fine must not be masked to 0.0%, got {}",
        m.gci_fine_pct
    );
    assert!(
        (m.apparent_order - 2.0).abs() < 1e-5,
        "expected p ~= 2.0 for micro-scale 2nd-order triple, got {}",
        m.apparent_order
    );
    assert!(
        (m.phi_ext - base).abs() / base < 1e-6,
        "expected phi_ext ~= {base:.3e}, got {:.3e}",
        m.phi_ext
    );
}

#[test]
fn live_gci_2d_slab_uses_2d_ratios_and_skips_vacuous_dp_for_enclosed_cavity() {
    // 1. 2D-slab enclosed lid-driven cavity (divisions = [16, 16, 1], r = 1.5 -> 10x10 / 16x16 / 24x24)
    let cavity_toml = r#"
name = "gci_2d_cavity"
geometry = '''
cav = box(1.0, 1.0, 0.05)
  | tag("lid", faces="max_y")
  | tag("sym_front", faces="max_z")
  | tag("sym_back", faces="min_z")
'''
fluid = { name = "cav", density = 1.0, viscosity = 0.05 }
[bc.lid]
u = [1.0, 0.0, 0.0]
[bc.sym_front]
[bc.sym_back]
[mesh]
strategy = "structured"
divisions = [16, 16, 1]
[solver]
max_iterations = 400
residual_tolerance = 1e-5
[gci]
refinement_ratio = 1.5
target_gci_pct = 5.0
"#;
    let cav_spec = CaseSpec::from_toml_str(cavity_toml).expect("parse 2D cavity spec");
    let cav_rep = run_gci(&cav_spec, &GciOptions::default()).expect("run 2D cavity GCI");
    assert_eq!(cav_rep.coarse().n_cells, 100);
    assert_eq!(cav_rep.medium().n_cells, 256);
    assert_eq!(cav_rep.fine().n_cells, 576);
    assert!(
        (cav_rep.r_32 - 1.60).abs() < 1e-9,
        "expected exact 2D r_32 = 1.60, got {:.6}",
        cav_rep.r_32
    );
    assert!(
        (cav_rep.r_21 - 1.50).abs() < 1e-9,
        "expected exact 2D r_21 = 1.50, got {:.6}",
        cav_rep.r_21
    );
    assert!(
        cav_rep.metric("delta_p_pa").is_none(),
        "enclosed cavity must skip vacuous delta_p_pa GCI metric"
    );
    assert!(cav_rep.metric("max_velocity_m_s").is_some());

    // 2. 2D-slab open parallel-plate channel (divisions = [16, 16, 1], r = 1.5 -> r_32=1.60, r_21=1.50)
    let slab_channel_toml = r#"
name = "gci_2d_channel"
geometry = '''
chan = box(0.40, 0.04, 0.02)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("sym_front", faces="max_z")
  | tag("sym_back", faces="min_z")
'''
fluid = "water"
[bc.inlet]
u = "1.5 * 0.002 * max(0.0, 1.0 - (y / 0.02) * (y / 0.02))"
[bc.outlet]
p = 0.0
[bc.sym_front]
[bc.sym_back]
[mesh]
strategy = "structured"
divisions = [16, 16, 1]
[gci]
refinement_ratio = 1.5
target_gci_pct = 5.0
"#;
    let ch_spec = CaseSpec::from_toml_str(slab_channel_toml).expect("parse 2D channel spec");
    let ch_rep = run_gci(&ch_spec, &GciOptions::default()).expect("run 2D channel GCI");
    assert!(
        (ch_rep.r_32 - 1.60).abs() < 1e-9 && (ch_rep.r_21 - 1.50).abs() < 1e-9,
        "expected 2D ratios 1.60/1.50, got {:.4}/{:.4}",
        ch_rep.r_32,
        ch_rep.r_21
    );
    let dp = ch_rep.metric("delta_p_pa").expect("open channel has dP");
    assert!(
        dp.apparent_order <= 2.6,
        "2D-slab apparent order must not be inflated by 3D cbrt scaling, got p={:.3}",
        dp.apparent_order
    );
}

#[test]
fn gci_validation_parity_unconverged_downgrade_and_pipeline_status_propagation() {
    let base_toml = r#"
name = "gci_status_check"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.002)"
[bc.outlet]
p = 0.0
[mesh]
divisions = [10, 6, 6]
"#;
    let spec = CaseSpec::from_toml_str(base_toml).expect("parse base duct");

    // 1. CaseSpec::validate enforces refinement_ratio >= 1.15 and levels == 3
    let bad_ratio_toml = format!("{base_toml}\n[gci]\nrefinement_ratio = 1.10\n");
    assert!(
        matches!(
            CaseSpec::from_toml_str(&bad_ratio_toml),
            Err(CfdError::InvalidCaseSpec(_))
        ),
        "gci.refinement_ratio = 1.10 (< 1.15) must fail CaseSpec::validate()"
    );
    let bad_levels_toml = format!("{base_toml}\n[gci]\nlevels = 4\n");
    assert!(
        matches!(
            CaseSpec::from_toml_str(&bad_levels_toml),
            Err(CfdError::InvalidCaseSpec(_))
        ),
        "gci.levels = 4 (!= 3) must fail CaseSpec::validate()"
    );

    // 2. Unconverged GCI level downgrades Converged -> NeedsRefinement even with huge target_gci_pct
    let mut unconv_spec = spec.clone();
    unconv_spec.solver.max_iterations = 2;
    unconv_spec.solver.residual_tolerance = 1e-12;
    let unconv_rep = run_gci(
        &unconv_spec,
        &GciOptions {
            target_gci_pct: Some(500.0),
            ..GciOptions::default()
        },
    )
    .expect("unconverged GCI still produces report");
    assert!(!unconv_rep.warnings.is_empty());
    assert_ne!(
        unconv_rep.status,
        GciStatus::Converged,
        "unconverged GCI levels must never report Converged"
    );

    // 3. Pipeline run_case propagates non-converged GCI into PipelineStatus::Warn and rejects gci + !solve
    let warn_rep = run_case(
        &spec,
        None,
        &RunOptions {
            solve: true,
            export: false,
            charts: false,
            gci: true,
            gci_ratio: Some(1.3),
            gci_target: Some(0.001),
            ..RunOptions::default()
        },
    )
    .expect("run_case with tight GCI target runs");
    let gci = warn_rep.gci.as_ref().expect("gci present");
    assert_ne!(gci.status, GciStatus::Converged);
    assert_eq!(
        warn_rep.status,
        PipelineStatus::Warn,
        "pipeline status must be Warn when GCI is {:?}, got {:?} (warnings={:?})",
        gci.status,
        warn_rep.status,
        warn_rep.warnings
    );
    let compact = warn_rep.format_compact();
    assert!(
        compact.contains("CFD WARN"),
        "compact must show CFD WARN alongside non-converged GCI:\n{compact}"
    );

    let invalid_combo = run_case(
        &spec,
        None,
        &RunOptions {
            solve: false,
            export: false,
            charts: false,
            gci: true,
            ..RunOptions::default()
        },
    );
    assert!(
        matches!(invalid_combo, Err(CfdError::InvalidCaseSpec(_))),
        "run_case with gci=true and solve=false must fail cleanly"
    );

    // 4. Bump loop preserves even/odd parity for axes with base >= 4 (divisions=[6,6,6], r=1.15)
    let mut parity_spec = spec;
    parity_spec.mesh.divisions = Some([6, 6, 6]);
    let parity_rep = run_gci(
        &parity_spec,
        &GciOptions {
            refinement_ratio: Some(1.15),
            ..GciOptions::default()
        },
    )
    .expect("parity GCI runs");
    for lvl in &parity_rep.levels {
        // Every level for a cube with even divisions has n_cells = k^3 where k is even -> n_cells % 8 == 0
        assert_eq!(
            lvl.n_cells % 8,
            0,
            "level '{}' cells={} broke even parity during bump loop",
            lvl.label,
            lvl.n_cells
        );
    }
}
