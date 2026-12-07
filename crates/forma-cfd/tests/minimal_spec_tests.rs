//! Integration tests for minimalist CaseSpec v2 ergonomics, Fluid Presets,
//! profile shorthands, zero-shot SPEC_CFD, bridge alignment, vec3 consolidation,
//! and typed pipeline report enums (Issue #19 / ADR-0004).

use forma_cfd::bridge::{
    execute_verify, BridgeMode, VerifyBackend, VerifyRequest, DEFAULT_OPENFOAM_DOCKER_IMAGE,
};
use forma_cfd::case_spec::{
    CaseSpec, ChartKind, GciConfig, HookField, HookTarget, PatchKind, SlicePlane, SweepConfig,
};
use forma_cfd::patches::bind_case_geometry;
use forma_cfd::physics_hook::{CompiledExpr, CompiledHookSet, HookEvalContext, HookVariant};
use forma_cfd::pipeline::{
    run_case, ArtifactKind, CompareMode, MeshReportStatus, PipelineStatus, RunOptions,
};
use forma_cfd::presets::{
    expand_profile_shorthand, fluid_preset, list_fluid_presets, ParabolicHint,
};
use forma_cfd::spec_doc::SPEC_CFD;
use forma_cfd::vec3::{
    add3, cross3, dist3, dist_sq3, dot3, is_finite3, neg3, norm3, norm_sq3, normalize3, scale3,
    sub3,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn vec3_helpers_satisfy_3d_vector_identities_and_zero_guard() {
    let a = [1.0, 2.0, -3.0];
    let b = [-4.0, 5.0, 6.0];
    assert_eq!(add3(a, b), [-3.0, 7.0, 3.0]);
    assert_eq!(sub3(a, b), [5.0, -3.0, -9.0]);
    assert_eq!(scale3(a, 2.5), [2.5, 5.0, -7.5]);
    assert_eq!(neg3(a), [-1.0, -2.0, 3.0]);
    assert!((dot3(a, b) - (-4.0 + 10.0 - 18.0)).abs() < 1e-12);

    let ex = [1.0, 0.0, 0.0];
    let ey = [0.0, 1.0, 0.0];
    let ez = [0.0, 0.0, 1.0];
    assert_eq!(cross3(ex, ey), ez);
    assert_eq!(cross3(ey, ex), neg3(ez));

    let v = [3.0, 4.0, 12.0];
    assert!((norm_sq3(v) - 169.0).abs() < 1e-12);
    assert!((norm3(v) - 13.0).abs() < 1e-12);
    assert!((dist_sq3([1.0, 2.0, 3.0], [4.0, 6.0, 15.0]) - 169.0).abs() < 1e-12);
    assert!((dist3([1.0, 2.0, 3.0], [4.0, 6.0, 15.0]) - 13.0).abs() < 1e-12);

    let u = normalize3(v);
    assert!((norm3(u) - 1.0).abs() < 1e-12);
    assert!((u[0] - 3.0 / 13.0).abs() < 1e-12);
    assert_eq!(normalize3([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    assert!(is_finite3(v));
    assert!(!is_finite3([1.0, f64::NAN, 0.0]));
}

#[test]
fn openfoam_default_docker_image_uses_esi_simplefoam_compatible_image() {
    assert_eq!(DEFAULT_OPENFOAM_DOCKER_IMAGE, "opencfd/openfoam-default:2406");
    let req = VerifyRequest::new(
        VerifyBackend::OpenFoam,
        BridgeMode::DryRun,
        "/tmp/forma_esi_case",
    );
    let res = execute_verify(&req).expect("dry-run succeeds offline");
    assert!(
        res.plan.steps[0]
            .shell_preview
            .contains("opencfd/openfoam-default:2406"),
        "expected ESI OpenFOAM image in dry-run preview, got: {}",
        res.plan.steps[0].shell_preview
    );
}

#[test]
fn pipeline_report_enums_preserve_exact_snake_case_wire_json() {
    assert_eq!(
        serde_json::to_string(&MeshReportStatus::Ready).expect("ser"),
        "\"ready\""
    );
    assert_eq!(
        serde_json::to_string(&MeshReportStatus::Fallback).expect("ser"),
        "\"fallback\""
    );
    assert_eq!(
        serde_json::to_string(&CompareMode::Runs).expect("ser"),
        "\"runs\""
    );
    assert_eq!(
        serde_json::to_string(&CompareMode::Series).expect("ser"),
        "\"series\""
    );
    assert_eq!(
        serde_json::to_string(&CompareMode::RunVsExternal).expect("ser"),
        "\"run_vs_external\""
    );
    for (kind, expected) in [
        (ArtifactKind::Stl, "\"stl\""),
        (ArtifactKind::Fallback, "\"fallback\""),
        (ArtifactKind::FluentMsh, "\"fluent_msh\""),
        (ArtifactKind::FluentStl, "\"fluent_stl\""),
        (ArtifactKind::FluentJournal, "\"fluent_journal\""),
        (ArtifactKind::FluentUdf, "\"fluent_udf\""),
        (ArtifactKind::FluentOther, "\"fluent_other\""),
        (ArtifactKind::OpenfoamFile, "\"openfoam_file\""),
        (ArtifactKind::OpenfoamVariantFile, "\"openfoam_variant_file\""),
        (ArtifactKind::RunSummary, "\"run_summary\""),
        (ArtifactKind::ChartSvg, "\"chart_svg\""),
        (ArtifactKind::ChartPng, "\"chart_png\""),
        (ArtifactKind::SliceSvg, "\"slice_svg\""),
        (ArtifactKind::SlicePng, "\"slice_png\""),
    ] {
        assert_eq!(serde_json::to_string(&kind).expect("ser"), expected);
        let roundtrip: ArtifactKind = serde_json::from_str(expected).expect("de");
        assert_eq!(roundtrip, kind);
    }
}

#[test]
fn fluid_presets_provide_accurate_si_properties_and_case_insensitive_lookup() {
    let presets = list_fluid_presets();
    let names: Vec<&str> = presets.iter().map(|p| p.name).collect();
    assert_eq!(names, vec!["water", "air", "glycol50", "oil"]);

    let water = fluid_preset("water").expect("water preset");
    assert!((water.density - 998.2).abs() < 1e-6);
    assert!((water.viscosity - 1.002e-3).abs() < 1e-9);
    assert!((water.specific_heat - 4182.0).abs() < 1e-6);
    assert!((water.thermal_conductivity - 0.60).abs() < 1e-6);
    assert!((water.reference_temperature - 300.0).abs() < 1e-6);

    let air = fluid_preset("  AIR ").expect("case-insensitive air lookup");
    assert!(air.density > 1.1 && air.density < 1.25);
    assert!(air.viscosity > 1.7e-5 && air.viscosity < 2.0e-5);
    assert!(air.specific_heat > 990.0 && air.specific_heat < 1020.0);
    assert!(air.thermal_conductivity > 0.024 && air.thermal_conductivity < 0.028);

    let glycol = fluid_preset("glycol50").expect("glycol50 preset");
    assert!(glycol.density > 1030.0 && glycol.viscosity > water.viscosity);

    let oil = fluid_preset("oil").expect("oil preset");
    assert!(oil.viscosity > 0.01 && oil.thermal_conductivity < 0.25);

    assert!(fluid_preset("liquid_unobtanium").is_none());
}

#[test]
fn expand_profile_shorthand_handles_uniform_parabolic_variants_and_raw_expressions() {
    // 1. uniform(u)
    let u = expand_profile_shorthand("uniform(0.015)").expect("uniform shorthand");
    assert!(u.geometry_hint.is_none());
    let ce = CompiledExpr::parse_and_compile(&u.expression, &u.params).expect("uniform compiles");
    assert!((ce.eval(&HookEvalContext::from_position([0.0, 0.0, 0.0])) - 0.015).abs() < 1e-12);

    // 2. parabolic(u_avg) — 1-arg auto-geometry form compiles cleanly statically
    let p1 = expand_profile_shorthand("parabolic(0.015)").expect("1-arg parabolic");
    assert_eq!(p1.geometry_hint, Some(ParabolicHint::Auto { u_avg: 0.015 }));
    let c1 = CompiledExpr::parse_and_compile(&p1.expression, &p1.params).expect("p1 compiles");
    assert!((c1.eval(&HookEvalContext::from_position([0.0, 0.0, 0.0])) - 0.030).abs() < 1e-12);

    // 3. parabolic(u_avg, r) — 2-arg explicit radius form works statically at r=0 and r=R
    let p2 = expand_profile_shorthand("parabolic(0.015, 0.02)").expect("2-arg parabolic");
    assert_eq!(
        p2.geometry_hint,
        Some(ParabolicHint::Radius {
            u_avg: 0.015,
            radius: 0.02
        })
    );
    let c2 = CompiledExpr::parse_and_compile(&p2.expression, &p2.params).expect("p2 compiles");
    assert!((c2.eval(&HookEvalContext::from_position([0.0, 0.0, 0.0])) - 0.030).abs() < 1e-12);
    assert!((c2.eval(&HookEvalContext::from_position([0.01, 0.0, 0.0])) - 0.0225).abs() < 1e-12);
    assert!(c2.eval(&HookEvalContext::from_position([0.02, 0.0, 0.0])).abs() < 1e-12);

    // 4. parabolic(u_avg, ha, hb) — 3-arg rectangular form
    let p3 = expand_profile_shorthand("parabolic(0.02, 0.04, 0.02)").expect("3-arg parabolic");
    assert_eq!(
        p3.geometry_hint,
        Some(ParabolicHint::Rect {
            u_avg: 0.02,
            half_a: 0.04,
            half_b: 0.02
        })
    );
    let c3 = CompiledExpr::parse_and_compile(&p3.expression, &p3.params).expect("p3 compiles");
    assert!((c3.eval(&HookEvalContext::from_position([0.0, 0.0, 0.0])) - 0.045).abs() < 1e-12);

    // 5. Raw Physics Hook expression passes through untouched
    let raw = expand_profile_shorthand("0.05 * (1.0 - y * y)").expect("raw expr");
    assert_eq!(raw.expression, "0.05 * (1.0 - y * y)");
    assert!(raw.params.is_empty());
    assert!(raw.geometry_hint.is_none());

    // 6. Malformed shorthands error with actionable hints
    let err_empty = expand_profile_shorthand("parabolic()").expect_err("empty parabolic");
    assert!(err_empty.to_string().contains("parabolic("));
    let err_neg_r = expand_profile_shorthand("parabolic(0.01, -0.02)").expect_err("neg radius");
    assert!(err_neg_r.to_string().contains("> 0"));
    let err_bad_u = expand_profile_shorthand("uniform(0.01, 0.02)").expect_err("2-arg uniform");
    assert!(err_bad_u.to_string().contains("uniform("));
}

#[test]
fn fluid_shorthand_supports_bare_string_preset_with_overrides_and_actionable_error() {
    let air_toml = r#"
geometry = '''
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "air"
[bc.inlet]
u = 0.05
[bc.outlet]
p = 0.0
"#;
    let spec = CaseSpec::from_toml_str(air_toml).expect("bare fluid = 'air' parses");
    assert_eq!(spec.fluid.name, "air");
    assert!((spec.fluid.density - 1.177).abs() < 1e-6);
    assert!((spec.fluid.viscosity - 1.846e-5).abs() < 1e-9);
    assert!(spec.charts.is_empty(), "omitted charts must stay empty");
    assert!(!spec.thermal.enabled);

    // Preset table + partial overrides
    let glycol_toml = r#"
geometry = '''
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = { preset = "glycol50", t_ref = 320.0, viscosity = 2.5e-3 }
[bc.inlet]
u = 0.02
[bc.outlet]
p = 0.0
"#;
    let gspec = CaseSpec::from_toml_str(glycol_toml).expect("preset + override parses");
    assert_eq!(gspec.fluid.name, "glycol50");
    assert!((gspec.fluid.density - 1065.0).abs() < 1e-6);
    assert!((gspec.fluid.viscosity - 2.5e-3).abs() < 1e-9);
    assert!((gspec.fluid.reference_temperature - 320.0).abs() < 1e-6);
    assert!((gspec.thermal.initial_temperature - 320.0).abs() < 1e-6);

    // JSON round-trip preserves exact canonical CaseSpec
    let json = serde_json::to_string(&gspec).expect("to json");
    let roundtrip = CaseSpec::from_json_str(&json).expect("json roundtrip");
    assert_eq!(roundtrip, gspec);

    // Invalid fluid preset gives actionable hint listing accepted presets
    let bad_toml = air_toml.replace("fluid = \"air\"", "fluid = \"mercury\"");
    let err = CaseSpec::from_toml_str(&bad_toml).expect_err("unknown preset must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("water")
            && msg.contains("air")
            && msg.contains("glycol50")
            && msg.contains("oil"),
        "expected error hint listing valid presets, got: {msg}"
    );
}

#[test]
fn bc_map_shorthand_infers_kinds_thermal_auto_charts_and_resolves_parabolic_geometry() {
    let toml = r#"
name = "compact_duct"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet_main", faces="min_x")
  | tag("outlet_main", faces="max_x")
  | tag("heater", faces="min_z")
  | tag("sym_top", faces="max_z")
'''
fluid = "water"
charts = "auto"

[bc.inlet_main]
u = "uniform(0.015)"
u_variant = "parabolic(0.015)"
T = 300.0

[bc.outlet_main]
p = 0.0

[bc.heater]
q = 25000.0

[bc.sym_top]
"#;
    let spec = CaseSpec::from_toml_str(toml).expect("compact [bc.*] parses");
    assert!(spec.thermal.enabled, "thermal.enabled must auto-infer true");
    assert!(spec.thermal_active());
    assert!(spec.has_variant());

    // Patch kind inference
    let by_name = |n: &str| {
        spec.patches
            .iter()
            .find(|p| p.name == n)
            .unwrap_or_else(|| panic!("missing patch {n}"))
    };
    assert_eq!(by_name("inlet_main").kind, PatchKind::Inlet);
    assert_eq!(by_name("inlet_main").temperature, Some(300.0));
    assert_eq!(by_name("outlet_main").kind, PatchKind::Outlet);
    assert_eq!(by_name("outlet_main").pressure, Some(0.0));
    assert_eq!(by_name("heater").kind, PatchKind::Wall);
    assert_eq!(by_name("heater").heat_flux, Some(25000.0));
    assert_eq!(by_name("sym_top").kind, PatchKind::Symmetry);

    // charts = "auto" synthesizes residuals + |U| slice + T slice + comparison
    assert_eq!(spec.charts.len(), 4);
    assert_eq!(spec.charts[0].kind, ChartKind::Residuals);
    assert_eq!(spec.charts[1].kind, ChartKind::Slice);
    assert_eq!(spec.charts[1].field.as_deref(), Some("|U|"));
    assert_eq!(spec.charts[1].plane, Some(SlicePlane::Xy));
    assert_eq!(spec.charts[2].kind, ChartKind::Slice);
    assert_eq!(spec.charts[2].field.as_deref(), Some("T"));
    assert_eq!(spec.charts[3].kind, ChartKind::Comparison);

    // Geometry-aware parabolic resolution adapts to X-normal rectangular duct (half_a=0.02, half_b=0.02)
    let bound = bind_case_geometry(&spec, None).expect("geometry binds");
    let resolved = spec.resolve_for_geometry(&bound);
    let hooks = CompiledHookSet::compile(&resolved.hooks).expect("resolved hooks compile");
    let h = hooks
        .find_for_patch("inlet_main", HookField::Velocity)
        .expect("inlet velocity hook");
    assert_eq!(h.target(), HookTarget::BoundaryProfile);

    // Baseline is uniform 0.015 everywhere on min_x face
    let center_ctx = HookEvalContext::from_position([-0.12, 0.0, 0.0]);
    let wall_ctx = HookEvalContext::from_position([-0.12, 0.02, 0.0]);
    assert!((h.eval(HookVariant::Baseline, &center_ctx) - 0.015).abs() < 1e-12);
    assert!((h.eval(HookVariant::Baseline, &wall_ctx) - 0.015).abs() < 1e-12);

    // Variant is rectangular parabolic: 2.25 * 0.015 = 0.03375 at center, 0 at wall y=0.02
    assert!((h.eval(HookVariant::Variant, &center_ctx) - 2.25 * 0.015).abs() < 1e-12);
    assert!(h.eval(HookVariant::Variant, &wall_ctx).abs() < 1e-12);

    // Idempotent second call produces identical spec
    assert_eq!(resolved.resolve_for_geometry(&bound), resolved);

    // Explicit [thermal] enabled = false is authoritative even with T/q declarations & charts = "auto"
    let disabled_thermal = r#"
geometry = '''
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
charts = "auto"
[thermal]
enabled = false
[bc.inlet]
u = 0.01
T = 300.0
[bc.outlet]
p = 0.0
[bc.wall]
q = 10000.0
[mesh]
divisions = [6, 4, 4]
"#;
    let dspec = CaseSpec::from_toml_str(disabled_thermal).expect("explicit thermal=false parses");
    assert!(!dspec.thermal.enabled);
    assert!(dspec.thermal.explicitly_disabled);
    assert!(
        !dspec.thermal_active(),
        "[thermal] enabled = false must override T/q declarations in thermal_active()"
    );
    assert!(
        !dspec.charts.iter().any(|c| c.name == "midplane_temp"),
        "charts = \"auto\" must not synthesize midplane_temp when [thermal] enabled = false"
    );
    let djson = serde_json::to_string(&dspec).expect("serialize disabled thermal spec");
    let drt = CaseSpec::from_json_str(&djson).expect("roundtrip disabled thermal spec");
    assert_eq!(drt, dspec);
    assert!(!drt.thermal_active());

    let drep = run_case(&dspec, None, &RunOptions::default())
        .expect("isothermal solve with explicit [thermal] enabled = false");
    let dbase = drep.baseline.as_ref().expect("baseline summary");
    assert!(dbase.converged);
    assert!(
        dbase.bulk_outlet_temp_k.is_none(),
        "explicit [thermal] enabled = false must solve isothermally, got T_out={:?}",
        dbase.bulk_outlet_temp_k
    );
    assert!(dbase.max_temp_k.is_none());

    // WallHeatFlux hook alone must activate thermal_active() unless explicitly disabled
    let whf_hook_toml = r#"
geometry = '''
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''
fluid = "water"
[bc.inlet]
u = 0.01
[bc.outlet]
p = 0.0
[bc.heater]
[[hooks]]
name = "heater_flux"
target = "wall_heat_flux"
field = "temperature"
patch = "heater"
baseline = "5000.0"
"#;
    let whf_spec = CaseSpec::from_toml_str(whf_hook_toml).expect("wall_heat_flux hook parses");
    assert!(whf_spec.thermal_active());
}

#[test]
fn gci_and_sweep_configs_deserialize_validate_and_roundtrip() {
    let toml = r#"
geometry = '''
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = 0.02
[bc.outlet]
p = 0.0

[gci]
refinement_ratio = 1.4
levels = 3
target_gci_pct = 2.5

[sweep]
max_points = 12
chart = true
[sweep.params]
u_in = [0.01, 0.02, 0.04]
"bc.heater.q" = [1000.0, 5000.0]
"#;
    let spec = CaseSpec::from_toml_str(toml).expect("gci + sweep parses");
    assert_eq!(
        spec.gci,
        Some(GciConfig {
            refinement_ratio: 1.4,
            levels: 3,
            target_gci_pct: 2.5,
        })
    );
    let sweep = spec.sweep.as_ref().expect("sweep config");
    assert_eq!(sweep.max_points, 12);
    assert!(sweep.chart);
    assert_eq!(sweep.params["u_in"], vec![0.01, 0.02, 0.04]);
    assert_eq!(sweep.params["bc.heater.q"], vec![1000.0, 5000.0]);
    assert_eq!(SweepConfig::default().max_points, 16);
    assert_eq!(GciConfig::default().levels, 3);

    // JSON round-trip
    let json = serde_json::to_string(&spec).expect("to json");
    let rt = CaseSpec::from_json_str(&json).expect("from json");
    assert_eq!(rt, spec);

    // Invalid GCI ratio <= 1.0 rejected
    let mut bad_gci = spec.clone();
    bad_gci.gci.as_mut().expect("gci").refinement_ratio = 1.0;
    assert!(bad_gci.validate().is_err());

    // Invalid GCI levels < 3 rejected
    let mut bad_levels = spec.clone();
    bad_levels.gci.as_mut().expect("gci").levels = 2;
    assert!(bad_levels.validate().is_err());

    // Empty sweep params rejected
    let mut bad_sweep = spec;
    bad_sweep.sweep.as_mut().expect("sweep").params.clear();
    assert!(bad_sweep.validate().is_err());
}

#[test]
fn enclosed_cavity_validation_allows_moving_wall_or_momentum_source_and_rejects_static_walls() {
    // 1. Moving-wall lid-driven cavity (0 inlets, 0 outlets) passes validation
    let cavity_toml = r#"
name = "lid_cavity"
geometry = '''
cav = box(0.1, 0.1, 0.01)
  | tag("lid", faces="max_y")
'''
fluid = "water"
[bc.lid]
u = [0.01, 0.0, 0.0]
"#;
    let cav = CaseSpec::from_toml_str(cavity_toml).expect("moving-wall cavity must validate");
    assert_eq!(cav.patches.len(), 1);
    assert_eq!(cav.patches[0].kind, PatchKind::Wall);
    assert_eq!(cav.patches[0].velocity, Some([0.01, 0.0, 0.0]));

    // 2. Enclosed volumetric momentum-source domain (0 inlets, 0 outlets, 0 explicit patches) passes
    let mms_toml = r#"
name = "mms_box"
geometry = "dom = box(1.0, 1.0, 1.0)"
fluid = "water"
[[hooks]]
name = "body_force_x"
target = "volumetric_source"
field = "momentum_source_x"
baseline = "sin(pi * x) * cos(pi * y)"
"#;
    let mms = CaseSpec::from_toml_str(mms_toml).expect("momentum-source enclosed box must validate");
    assert!(mms.patches.is_empty());
    assert_eq!(mms.hooks.len(), 1);

    // 3. Static-wall-only case with zero velocity is rejected with actionable hint
    let static_toml = r#"
name = "dead_box"
geometry = '''
cav = box(0.1, 0.1, 0.1)
  | tag("top_wall", faces="max_y")
'''
fluid = "water"
[bc.top_wall]
q = 1000.0
"#;
    let err = CaseSpec::from_toml_str(static_toml).expect_err("static-wall-only must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("inlet") && msg.contains("moving wall"),
        "expected actionable hint mentioning inlet and moving wall, got: {msg}"
    );

    // 4. Invalid hook syntax produces actionable hint showing built-in variables
    let bad_hook_toml = r#"
geometry = '''
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "unknown_var * 2.0"
[bc.outlet]
p = 0.0
"#;
    let herr = CaseSpec::from_toml_str(bad_hook_toml).expect_err("invalid hook syntax must fail");
    let hmsg = herr.to_string();
    assert!(
        hmsg.contains("x,y,z") && hmsg.contains("unknown_var"),
        "expected hook error with valid-vars hint, got: {hmsg}"
    );
}

static MINIMAL_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let id = MINIMAL_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("{prefix}_{}_{}", std::process::id(), id));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[test]
fn spec_cfd_is_compact_complete_and_contains_valid_minimal_toml_example() {
    assert!(
        SPEC_CFD.len() <= 2000,
        "SPEC_CFD must stay <= 2000 bytes (~350-450 tokens), got {} bytes:\n{SPEC_CFD}",
        SPEC_CFD.len()
    );
    for needle in [
        "water",
        "air",
        "glycol50",
        "oil",
        "[bc.",
        "parabolic(",
        "uniform(",
        "charts = \"auto\"",
        "[gci]",
        "3-level",
        "refinement_ratio",
        "target_gci_pct",
        "[sweep]",
        "bc.<p>.<u|q|T|p>",
        "fluid.<k>",
        "hooks.<h>.<p>",
        "geom.<v>",
        "name",
        "field",
        "patch",
        "x,y,z,r,t,T,p,u,v,w,pi",
        "cfd_run",
        "forma-cfd",
    ] {
        assert!(
            SPEC_CFD.contains(needle),
            "SPEC_CFD missing required documentation token '{needle}'"
        );
    }
    assert!(
        !SPEC_CFD.contains("levels=3"),
        "SPEC_CFD should document 3-level GCI without suggesting configurable levels=3"
    );

    // Extract the embedded TOML example fenced block and assert it parses cleanly!
    let start = SPEC_CFD
        .find("```toml\n")
        .expect("SPEC_CFD must embed a ```toml example");
    let after = &SPEC_CFD[start + "```toml\n".len()..];
    let end = after.find("\n```").expect("closing fence");
    let example = &after[..end];
    let line_count = example.lines().filter(|l| !l.trim().is_empty()).count();
    assert!(
        line_count <= 16,
        "SPEC_CFD minimal example should stay concise (<= 16 lines), got {line_count}:\n{example}"
    );
    let parsed = CaseSpec::from_toml_str(example).expect("SPEC_CFD embedded TOML must parse");
    assert!(parsed.thermal_active());
    assert!(!parsed.charts.is_empty());
}

#[test]
fn minimal_heated_channel_matches_verbose_v1_spec_and_emits_auto_charts() {
    let minimal_toml = r#"
name = "min_heated_channel"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''
fluid = "water"
charts = "auto"
[bc.inlet]
u = "parabolic(0.015)"
T = 300.0
[bc.outlet]
p = 0.0
[bc.heater]
q = 25000.0
[mesh]
divisions = [10, 6, 6]
"#;
    let non_empty_lines = minimal_toml
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    assert!(
        non_empty_lines <= 18,
        "minimal heated channel unexpectedly long: {non_empty_lines} lines"
    );

    let verbose_v1_toml = r#"
name = "min_heated_channel"
unit = "m"

[geometry]
script = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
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
hook = "inlet_parabolic"
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "heater"
kind = "wall"
heat_flux = 25000.0

[[hooks]]
name = "inlet_parabolic"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "2.25 * u_avg * max(0.0, (1.0 - (y / half_a) * (y / half_a)) * (1.0 - (z / half_b) * (z / half_b)))"
[hooks.params]
u_avg = 0.015
half_a = 0.02
half_b = 0.02

[mesh]
strategy = "structured"
divisions = [10, 6, 6]
"#;

    let min_spec = CaseSpec::from_toml_str(minimal_toml).expect("minimal channel parses");
    let v1_spec = CaseSpec::from_toml_str(verbose_v1_toml).expect("v1 channel parses");

    let tmp = TempDirGuard::new("min_channel");
    let min_rep = run_case(&min_spec, Some(&tmp.path), &RunOptions::default())
        .expect("minimal channel runs");
    let v1_rep = run_case(&v1_spec, None, &RunOptions::default()).expect("v1 channel runs");

    assert_eq!(min_rep.status, PipelineStatus::Ok);
    assert_eq!(min_rep.mesh.status, MeshReportStatus::Ready);

    let m = min_rep.baseline.as_ref().expect("minimal baseline");
    let v = v1_rep.baseline.as_ref().expect("v1 baseline");
    assert!(m.converged);
    assert!(v.converged);
    assert!(
        m.energy_imbalance_pct.expect("energy balance") < 1.0,
        "energy imbalance too high: {:?}",
        m.energy_imbalance_pct
    );

    // Exact numerical equivalence between ~15-line minimal spec and ~55-line verbose v1 spec!
    assert!(
        (m.pressure_drop_pa - v.pressure_drop_pa).abs() < 1e-9,
        "dP mismatch: minimal={} vs v1={}",
        m.pressure_drop_pa,
        v.pressure_drop_pa
    );
    assert!(
        (m.max_velocity_m_s - v.max_velocity_m_s).abs() < 1e-9,
        "Umax mismatch: minimal={} vs v1={}",
        m.max_velocity_m_s,
        v.max_velocity_m_s
    );
    assert!(
        (m.bulk_outlet_temp_k.expect("T_out") - v.bulk_outlet_temp_k.expect("T_out")).abs() < 1e-9,
        "T_out mismatch: minimal={:?} vs v1={:?}",
        m.bulk_outlet_temp_k,
        v.bulk_outlet_temp_k
    );
    assert!(
        (m.max_temp_k.expect("T_max") - v.max_temp_k.expect("T_max")).abs() < 1e-9,
        "T_max mismatch: minimal={:?} vs v1={:?}",
        m.max_temp_k,
        v.max_temp_k
    );

    // Auto-generated charts + clean UDF lint
    let charts_dir = tmp.path.join("charts");
    for stem in ["residuals", "midplane_vel", "midplane_temp"] {
        assert!(charts_dir.join(format!("{stem}.svg")).is_file());
        assert!(charts_dir.join(format!("{stem}.png")).is_file());
    }
    assert!(min_rep.udf_lint.as_ref().expect("udf lint").baseline.is_clean());
    assert!(min_rep
        .artifacts
        .iter()
        .any(|a| a.kind == ArtifactKind::SlicePng));
}

#[test]
fn minimal_poiseuille_pipe_matches_verbose_v1_and_analytical_solution() {
    let minimal_pipe_toml = r#"
name = "min_poiseuille_pipe"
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
[mesh]
circumferential_divisions = 24
radial_divisions = 6
axial_divisions = 16
"#;

    let minimal_explicit_r_toml =
        minimal_pipe_toml.replace("parabolic(0.001)", "parabolic(0.001, 0.05)");

    let verbose_pipe_toml = r#"
name = "min_poiseuille_pipe"
[geometry]
script = '''
pipe = cyl(0.05, 1.0, segs=32, axis="x")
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
u_mean = 0.001
R = 0.05
[mesh]
strategy = "structured"
circumferential_divisions = 24
radial_divisions = 6
axial_divisions = 16
"#;

    let spec_auto = CaseSpec::from_toml_str(minimal_pipe_toml).expect("minimal pipe parses");
    let spec_r = CaseSpec::from_toml_str(&minimal_explicit_r_toml).expect("2-arg pipe parses");
    let spec_v1 = CaseSpec::from_toml_str(verbose_pipe_toml).expect("v1 pipe parses");

    let rep_auto = run_case(&spec_auto, None, &RunOptions::default()).expect("auto pipe runs");
    let rep_r = run_case(&spec_r, None, &RunOptions::default()).expect("2-arg pipe runs");
    let rep_v1 = run_case(&spec_v1, None, &RunOptions::default()).expect("v1 pipe runs");

    assert_eq!(rep_auto.status, PipelineStatus::Ok);
    let b_auto = rep_auto.baseline.as_ref().expect("auto baseline");
    let b_r = rep_r.baseline.as_ref().expect("2-arg baseline");
    let b_v1 = rep_v1.baseline.as_ref().expect("v1 baseline");

    assert!(b_auto.converged);
    assert!(
        (b_auto.pressure_drop_pa - b_v1.pressure_drop_pa).abs() < 1e-9,
        "auto pipe dP={} vs v1 dP={}",
        b_auto.pressure_drop_pa,
        b_v1.pressure_drop_pa
    );
    assert!(
        (b_r.pressure_drop_pa - b_v1.pressure_drop_pa).abs() < 1e-9,
        "2-arg pipe dP={} vs v1 dP={}",
        b_r.pressure_drop_pa,
        b_v1.pressure_drop_pa
    );
    assert!((b_auto.max_velocity_m_s - b_v1.max_velocity_m_s).abs() < 1e-9);

    // Cross-check analytical Hagen-Poiseuille dP = 8 * mu * L * u_avg / R^2 and u_max = 2 * u_avg
    let dp_anal = 8.0 * 1.002e-3 * 1.0 * 0.001 / (0.05 * 0.05);
    let dp_err_pct = 100.0 * (b_auto.pressure_drop_pa - dp_anal).abs() / dp_anal;
    let umax_err_pct = 100.0 * (b_auto.max_velocity_m_s - 0.002).abs() / 0.002;
    assert!(dp_err_pct < 5.0, "Poiseuille dP error {dp_err_pct:.2}% >= 5%");
    assert!(umax_err_pct < 5.0, "Poiseuille u_max error {umax_err_pct:.2}% >= 5%");
}

#[test]
fn minimal_dual_variant_shorthand_runs_both_variants_with_clean_exports_and_charts() {
    let toml = r#"
name = "min_ab_duct"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
charts = "auto"
[bc.inlet]
u = "uniform(0.015)"
u_variant = "parabolic(0.015)"
[bc.outlet]
p = 0.0
[mesh]
divisions = [8, 5, 5]
[export]
fluent = true
openfoam = true
"#;
    let spec = CaseSpec::from_toml_str(toml).expect("dual-variant minimal spec parses");
    assert!(spec.has_variant());
    assert_eq!(spec.charts.len(), 3); // residuals, midplane_vel, ab_metrics

    let tmp = TempDirGuard::new("min_ab");
    let rep = run_case(&spec, Some(&tmp.path), &RunOptions::default()).expect("dual-variant runs");
    assert_eq!(rep.status, PipelineStatus::Ok);
    assert!(rep.baseline.as_ref().expect("baseline").converged);
    assert!(rep.variant.as_ref().expect("variant").converged);
    assert!(rep.comparison.is_some());

    let udf = rep.udf_lint.as_ref().expect("udf lint");
    assert!(udf.baseline.is_clean());
    assert!(udf.variant.as_ref().expect("variant udf lint").is_clean());
    assert!(tmp.path.join("charts/ab_metrics.svg").is_file());
    assert!(tmp.path.join("charts/ab_metrics.png").is_file());
    assert!(tmp.path.join("openfoam/0/U").is_file());
    assert!(tmp.path.join("openfoam_variant/0/U").is_file());
}

#[test]
fn rectangular_parabolic_clamps_both_axes_outside_corner_quadrants() {
    // 1. Static EXPR_PARABOLIC_RECT (3-arg shorthand) must evaluate to 0.0 when |x| > ha AND |y| > hb.
    let p3 = expand_profile_shorthand("parabolic(0.02, 0.04, 0.02)").expect("3-arg parabolic");
    let c3 = CompiledExpr::parse_and_compile(&p3.expression, &p3.params).expect("compile p3");
    let outside_both = c3.eval(&HookEvalContext::from_position([0.08, 0.05, 0.0]));
    assert!(
        outside_both == 0.0,
        "static rectangular parabolic outside both half-extents must be 0.0, got {outside_both}"
    );
    let outside_one = c3.eval(&HookEvalContext::from_position([0.08, 0.0, 0.0]));
    assert!(outside_one == 0.0);

    // 2. Geometry-resolved rectangular parabolic on an X-normal duct (half_a=0.02, half_b=0.02)
    // must also evaluate to 0.0 when |y| > 0.02 AND |z| > 0.02.
    let toml = r#"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.02)"
[bc.outlet]
p = 0.0
"#;
    let spec = CaseSpec::from_toml_str(toml).expect("parse duct");
    let bound = bind_case_geometry(&spec, None).expect("bind duct");
    let resolved = spec.resolve_for_geometry(&bound);
    let hooks = CompiledHookSet::compile(&resolved.hooks).expect("compile resolved");
    let h = hooks
        .find_for_patch("inlet", HookField::Velocity)
        .expect("inlet hook");
    let corner_val = h.eval(
        HookVariant::Baseline,
        &HookEvalContext::from_position([-0.12, 0.04, 0.04]),
    );
    assert!(
        corner_val == 0.0,
        "resolved rectangular parabolic outside both half-extents must be 0.0, got {corner_val}"
    );
}

#[test]
fn mixed_parabolic_baseline_and_variant_resolve_independently_without_clobbering() {
    // Case A: baseline explicit radius (0.01) + variant auto geometry extent on a 0.04x0.04 duct (half=0.02)
    let mixed_auto_duct = r#"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.015, 0.01)"
u_variant = "parabolic(0.02)"
[bc.outlet]
p = 0.0
"#;
    let spec_a = CaseSpec::from_toml_str(mixed_auto_duct).expect("parse mixed auto duct");
    let bound_a = bind_case_geometry(&spec_a, None).expect("bind duct");
    let res_a = spec_a.resolve_for_geometry(&bound_a);
    let hooks_a = CompiledHookSet::compile(&res_a.hooks).expect("compile mixed auto duct");
    let h_a = hooks_a
        .find_for_patch("inlet", HookField::Velocity)
        .expect("inlet hook");

    // At (y=0.01, z=0): baseline has half=0.01 -> u=0; variant has auto half=0.02 -> u = 2.25 * 0.02 * (1 - 0.25)
    let y01 = HookEvalContext::from_position([-0.12, 0.01, 0.0]);
    let center = HookEvalContext::from_position([-0.12, 0.0, 0.0]);
    assert!((h_a.eval(HookVariant::Baseline, &center) - 2.25 * 0.015).abs() < 1e-12);
    assert!(
        h_a.eval(HookVariant::Baseline, &y01).abs() < 1e-12,
        "baseline must retain explicit half=0.01 (expected 0 at y=0.01, got {})",
        h_a.eval(HookVariant::Baseline, &y01)
    );
    assert!(
        (h_a.eval(HookVariant::Variant, &y01) - 2.25 * 0.02 * 0.75).abs() < 1e-12,
        "variant must use auto geometry half=0.02, got {}",
        h_a.eval(HookVariant::Variant, &y01)
    );

    // Case A2: same mixed form on a circular pipe (R=0.05): baseline keeps r=0.01, variant gets R=0.05
    let mixed_auto_pipe = r#"
geometry = '''
pipe = cyl(0.05, 0.5, segs=32, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.015, 0.01)"
u_variant = "parabolic(0.02)"
[bc.outlet]
p = 0.0
"#;
    let spec_p = CaseSpec::from_toml_str(mixed_auto_pipe).expect("parse mixed auto pipe");
    let bound_p = bind_case_geometry(&spec_p, None).expect("bind pipe");
    let res_p = spec_p.resolve_for_geometry(&bound_p);
    let hooks_p = CompiledHookSet::compile(&res_p.hooks).expect("compile mixed auto pipe");
    let h_p = hooks_p
        .find_for_patch("inlet", HookField::Velocity)
        .expect("inlet pipe hook");
    let r01 = HookEvalContext::from_position([-0.25, 0.01, 0.0]);
    assert!(
        h_p.eval(HookVariant::Baseline, &r01).abs() < 1e-12,
        "pipe baseline must retain r=0.01 (got {})",
        h_p.eval(HookVariant::Baseline, &r01)
    );
    let expected_var_pipe = 2.0 * 0.02 * (1.0 - (0.01_f64 / 0.05).powi(2));
    assert!(
        (h_p.eval(HookVariant::Variant, &r01) - expected_var_pipe).abs() < 1e-6,
        "pipe variant must use auto R=0.05 (expected {expected_var_pipe}, got {})",
        h_p.eval(HookVariant::Variant, &r01)
    );

    // Case B: baseline 2-arg radius (0.01) + variant 3-arg rect (0.015, 0.02) on a duct
    let mixed_rect_duct = r#"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.015, 0.01)"
u_variant = "parabolic(0.02, 0.015, 0.02)"
[bc.outlet]
p = 0.0
"#;
    let spec_b = CaseSpec::from_toml_str(mixed_rect_duct).expect("parse mixed rect duct");
    let bound_b = bind_case_geometry(&spec_b, None).expect("bind rect duct");
    let res_b = spec_b.resolve_for_geometry(&bound_b);
    let hooks_b = CompiledHookSet::compile(&res_b.hooks).expect("compile mixed rect duct");
    let h_b = hooks_b
        .find_for_patch("inlet", HookField::Velocity)
        .expect("inlet rect hook");

    let pt_y = HookEvalContext::from_position([-0.12, 0.01, 0.0]);
    let pt_z = HookEvalContext::from_position([-0.12, 0.0, 0.01]);
    assert!(
        h_b.eval(HookVariant::Baseline, &pt_y).abs() < 1e-12,
        "baseline must keep half_a=0.01, got {}",
        h_b.eval(HookVariant::Baseline, &pt_y)
    );
    assert!(
        h_b.eval(HookVariant::Baseline, &pt_z).abs() < 1e-12,
        "baseline must keep half_b=0.01, got {}",
        h_b.eval(HookVariant::Baseline, &pt_z)
    );
    let exp_var_y = 2.25 * 0.02 * (1.0 - (0.01_f64 / 0.015).powi(2));
    let exp_var_z = 2.25 * 0.02 * (1.0 - (0.01_f64 / 0.02).powi(2));
    assert!(
        (h_b.eval(HookVariant::Variant, &pt_y) - exp_var_y).abs() < 1e-12,
        "variant must use half_a=0.015 (expected {exp_var_y}, got {})",
        h_b.eval(HookVariant::Variant, &pt_y)
    );
    assert!(
        (h_b.eval(HookVariant::Variant, &pt_z) - exp_var_z).abs() < 1e-12,
        "variant must use half_b=0.02 (expected {exp_var_z}, got {})",
        h_b.eval(HookVariant::Variant, &pt_z)
    );
    // Idempotent second resolve
    assert_eq!(res_b.resolve_for_geometry(&bound_b), res_b);
}
