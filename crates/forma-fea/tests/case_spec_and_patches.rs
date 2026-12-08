use forma_fea::case_spec::{
    AnalysisMode, CaseSpec, ChartKind, ElementOrder, GciTarget, LengthUnit, MechanicalBc,
    MeshStrategy, ScalarExpr, SweepValue, ThermalBc, Vec3Expr, ENGINEERING_DISPLAY_UNITS,
    SI_DISPLAY_UNITS,
};
use forma_fea::element_mesh::ElementKind;
use forma_fea::error::FeaError;
use forma_fea::patches::{bind_case_surface, DEFAULT_FREE_PATCH_NAME};
use forma_fea::presets::PrintAxis;
use forma_fea::spec_doc::SPEC_FEA;

#[test]
fn spec_fea_is_compact_and_its_embedded_minimal_example_parses_and_binds() {
    assert!(
        SPEC_FEA.len() <= 1_680,
        "SPEC_FEA must stay compact (<= 1,680 bytes; <= 450 tokens), got {} bytes",
        SPEC_FEA.len()
    );
    let approx_tokens = SPEC_FEA.len().div_ceil(4);
    assert!(
        approx_tokens <= 450,
        "SPEC_FEA token budget exceeded: {} bytes (~{} tokens, limit <= 450)",
        SPEC_FEA.len(),
        approx_tokens
    );
    assert!(
        SPEC_FEA.contains("[export]") && SPEC_FEA.contains("calculix=true"),
        "SPEC_FEA must document [export] calculix/stl options"
    );

    // Extract the embedded ```toml ... ``` snippet from SPEC_FEA and ensure it parses and binds cleanly!
    let start = SPEC_FEA
        .find("```toml\n")
        .expect("SPEC_FEA must contain a ```toml snippet")
        + "```toml\n".len();
    let end = SPEC_FEA[start..]
        .find("\n```")
        .expect("closing fence in SPEC_FEA")
        + start;
    let snippet = &SPEC_FEA[start..end];
    let non_empty_lines = snippet.lines().filter(|l| !l.trim().is_empty()).count();
    assert!(
        non_empty_lines <= 15,
        "SPEC_FEA minimal example should be ~12 lines, got {non_empty_lines} lines"
    );

    let spec = CaseSpec::from_toml_str(snippet).expect("SPEC_FEA example must parse cleanly");
    assert_eq!(spec.mode, AnalysisMode::Structural);
    assert_eq!(spec.material.name, "al_6061_t6");
    assert_eq!(spec.display_units, ENGINEERING_DISPLAY_UNITS);
    assert_eq!(spec.mesh.resolved_tet_kind(), ElementKind::C3D10);
    assert_eq!(spec.mesh.strategy, MeshStrategy::Tet);
    assert_eq!(spec.mesh.order, ElementOrder::Quadratic);
    assert_eq!(spec.load_cases.len(), 1);
    assert_eq!(spec.load_cases[0].name, "default");
    assert!(spec
        .charts
        .iter()
        .any(|c| c.kind == ChartKind::DeformedHeatmap));

    // Geometry has `units("mm")`, so binding inherits mm and scales 100x10x10 mm -> 0.1x0.01x0.01 m!
    let surf = bind_case_surface(&spec, None).expect("bind SPEC_FEA cantilever surface");
    assert_eq!(surf.source_unit, LengthUnit::Millimeter);
    assert!((surf.volume_m3 - 1.0e-5).abs() < 1e-9);
    assert!(surf.patch_by_name("root").is_some());
    assert!(surf.patch_by_name("tip").is_some());
    let free = surf
        .patch_by_name(DEFAULT_FREE_PATCH_NAME)
        .expect("untagged exterior faces must route to traction-free adiabatic 'free' patch");
    assert!(free.is_default_fallback);
    assert!(free.area_m2 > 0.0);
}

#[test]
fn minimal_and_explicit_specs_cover_thermal_thermo_elastic_multi_load_case_and_json_roundtrip() {
    // 1. Minimal steady-state thermal (~12 lines), auto-infers Thermal mode.
    let thermal_toml = r#"
name = "heatsink_block"
geometry = '''
block = box(0.1, 0.05, 0.02)
  | tag("hot", faces="min_z")
  | tag("conv", faces="max_z")
'''
material = "al_6061_t6"
[bc.hot]
T = 360.0
[bc.conv]
h = 50.0
T_inf = 300.0
"#;
    let therm_spec = CaseSpec::from_toml_str(thermal_toml).expect("parse minimal thermal spec");
    assert_eq!(therm_spec.mode, AnalysisMode::Thermal);
    assert_eq!(therm_spec.unit, LengthUnit::Meter);
    let therm_surf = bind_case_surface(&therm_spec, None).expect("bind thermal surface");
    assert_eq!(therm_surf.source_unit, LengthUnit::Meter);
    assert!((therm_surf.volume_m3 - 1.0e-4).abs() < 1e-10);

    // 2. Minimal thermo-elastic spec with FDM preset override and prescribed delta_t.
    let thermo_elastic_toml = r#"
name = "fdm_clamp_thermal"
unit = "mm"
geometry = '''
bar = box(80, 10, 10)
  | tag("left", faces="min_x")
  | tag("right", faces="max_x")
'''
material = { preset = "pla_fdm", print_axis = "x", yield_z = 20.0e6 }
[thermal]
delta_t = 40.0
[bc.left]
fixed = true
[bc.right]
ux = 0.0
"#;
    let te_spec = CaseSpec::from_toml_str(thermo_elastic_toml).expect("parse thermo-elastic spec");
    assert_eq!(te_spec.mode, AnalysisMode::ThermoElastic);
    assert_eq!(te_spec.unit, LengthUnit::Millimeter);
    assert!(te_spec.material.is_fdm);
    assert_eq!(te_spec.material.print_axis, PrintAxis::X);
    assert_eq!(te_spec.material.yield_strength_xy, 45.0e6);
    assert_eq!(te_spec.material.yield_strength_z, Some(20.0e6));
    assert_eq!(
        te_spec.patch_by_name("right").and_then(|p| p.constraint.clone()),
        Some(MechanicalBc::Displacement {
            x: Some(ScalarExpr::Constant(0.0)),
            y: None,
            z: None,
        })
    );
    let te_surf = bind_case_surface(&te_spec, None).expect("bind explicit mm unit surface");
    assert_eq!(te_surf.source_unit, LengthUnit::Millimeter);
    assert!((te_surf.volume_m3 - 8.0e-6).abs() < 1e-12);

    // 3. Multi-Load Case TOML + equivalent JSON roundtrip.
    let multi_lc_toml = r#"
name = "bracket_multiload"
geometry = '''
units("mm")
part = box(80, 20, 10)
  | tag("mount", faces="min_x")
  | tag("tip", faces="max_x")
  | tag("top", faces="max_z")
'''
material = "steel_a36"
gravity = true
[bc.mount]
fixed = true
[load_case.bending.bc.tip]
force = [0.0, 0.0, -500.0]
[load_case.pressure_and_heat.bc.top]
pressure = 1.5e6
[load_case.pressure_and_heat]
delta_t = 35.0
[gci]
target = "p99_vm"
refinement_ratio = 1.4
"#;
    let ml_spec = CaseSpec::from_toml_str(multi_lc_toml).expect("parse multi-Load Case spec");
    assert_eq!(ml_spec.mode, AnalysisMode::ThermoElastic);
    assert_eq!(ml_spec.load_cases.len(), 2);
    let lc_bend = ml_spec.load_case_by_name("bending").expect("bending load case");
    assert!(lc_bend.body_load.gravity.is_some());
    assert_eq!(
        lc_bend.patch_loads.get("tip"),
        Some(&MechanicalBc::Force {
            value: [0.0, 0.0, -500.0]
        })
    );
    let lc_ph = ml_spec
        .load_case_by_name("pressure_and_heat")
        .expect("pressure_and_heat load case");
    assert_eq!(
        lc_ph.patch_loads.get("top"),
        Some(&MechanicalBc::Pressure {
            value: ScalarExpr::Constant(1.5e6)
        })
    );
    assert_eq!(lc_ph.delta_t, Some(ScalarExpr::Constant(35.0)));
    assert_eq!(ml_spec.gci.as_ref().map(|g| g.target), Some(GciTarget::P99Vm));
    // Auto-registered patches from load cases bind cleanly!
    let ml_surf = bind_case_surface(&ml_spec, None).expect("bind multi-load-case surface");
    assert!(ml_surf.patch_by_name("mount").is_some());
    assert!(ml_surf.patch_by_name("tip").is_some());
    assert!(ml_surf.patch_by_name("top").is_some());

    // Canonical JSON roundtrip preserves full CaseSpec fidelity.
    let json_text = serde_json::to_string_pretty(&ml_spec).expect("serialize CaseSpec to JSON");
    let roundtripped = CaseSpec::from_json_str(&json_text).expect("deserialize CaseSpec from JSON");
    assert_eq!(roundtripped, ml_spec);
}

#[test]
fn explicit_full_table_syntax_matches_minimal_shorthand_semantics() {
    let explicit_toml = r#"
name = "explicit_beam"
unit = "m"
mode = "structural"

[geometry]
script = '''
beam = box(1.0, 0.1, 0.1)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''

[material]
name = "custom_steel"
E = 205.0e9
nu = 0.28
rho = 7800.0
yield_xy = 300.0e6
k = 45.0
alpha = 12.0e-6
t_ref = 293.15

[[patches]]
name = "root"
tag = "root"
disp = [0.0, 0.0, 0.0]

[[patches]]
name = "tip"
selector = "max_x"

[[load_cases]]
name = "downward"
[load_cases.bc.tip]
traction = [0.0, 0.0, -1.0e5]
"#;
    let spec = CaseSpec::from_toml_str(explicit_toml).expect("parse explicit full-table spec");
    assert_eq!(spec.material.name, "custom_steel");
    assert!(!spec.material.is_fdm);
    assert_eq!(spec.patches.len(), 2);
    assert_eq!(spec.load_cases.len(), 1);
    assert_eq!(spec.load_cases[0].name, "downward");
    assert_eq!(
        spec.load_cases[0].patch_loads.get("tip"),
        Some(&MechanicalBc::Traction {
            value: Vec3Expr::Constant([0.0, 0.0, -1.0e5])
        })
    );
    let surf = bind_case_surface(&spec, None).expect("bind explicit spec surface");
    assert!((surf.volume_m3 - 0.01).abs() < 1e-10);
}

#[test]
fn point_edge_loads_overlapping_patches_and_load_case_constraints_are_strictly_rejected() {
    // 1. Top-level point_loads rejected with actionable singularity hint.
    let top_point = r#"
name = "bad_point"
geometry = 'b = box(1, 1, 1) | tag("root", faces="min_x")'
material = "steel_a36"
[bc.root]
fixed = true
[[point_loads]]
at = [0.5, 0.0, 0.0]
force = [0.0, 0.0, -100.0]
"#;
    let err = CaseSpec::from_toml_str(top_point).expect_err("must reject top-level point_loads");
    let msg = err.to_string();
    assert!(
        msg.contains("singularit") && msg.contains("Boundary Patch"),
        "expected actionable point-load rejection message, got: {msg}"
    );

    // 2. Patch-level edge_load / point key rejected.
    let bc_edge = r#"
name = "bad_edge"
geometry = 'b = box(1, 1, 1) | tag("root", faces="min_x")'
material = "steel_a36"
[bc.root]
fixed = true
[bc.tip]
edge = [0.5, 0.0, 0.0]
force = [0.0, 0.0, -100.0]
"#;
    let err = CaseSpec::from_toml_str(bc_edge).expect_err("must reject edge load in [bc.*]");
    assert!(err.to_string().contains("Boundary Patch"));

    // 3. Constraint inside a Load Case rejected (constraints must be shared across load cases).
    let lc_constraint = r#"
name = "bad_lc_constraint"
geometry = 'b = box(1, 1, 1) | tag("root", faces="min_x") | tag("tip", faces="max_x")'
material = "steel_a36"
[bc.root]
fixed = true
[load_case.c1.bc.tip]
fixed = true
"#;
    let err = CaseSpec::from_toml_str(lc_constraint)
        .expect_err("must reject displacement constraint inside load_case");
    assert!(
        err.to_string().contains("shared across all Load Cases"),
        "expected shared-constraint diagnostic, got: {err}"
    );

    // 4. Overlapping Boundary Patches rejected during surface binding with PatchOverlap.
    let overlap = r#"
name = "overlap_case"
geometry = '''
b = box(1, 1, 1)
  | tag("left", faces="min_x")
'''
material = "steel_a36"
[bc.p1]
selector = "min_x"
fixed = true
[bc.p2]
selector = "min_x | max_x"
pressure = 1.0e5
"#;
    let spec = CaseSpec::from_toml_str(overlap).expect("spec parses before geometry overlap check");
    let bind_err = bind_case_surface(&spec, None).expect_err("must reject overlapping Boundary Patches");
    assert!(
        matches!(bind_err, FeaError::PatchOverlap { .. }),
        "expected FeaError::PatchOverlap, got: {bind_err:?}"
    );
}

#[test]
fn spatial_physics_hooks_compile_and_evaluate_cleanly_against_bound_patches_and_centroids() {
    let hook_toml = r#"
name = "spatial_hooks_case"
geometry = '''
tank = box(1.0, 0.5, 0.4)
  | tag("base", faces="min_z")
  | tag("wall_p", faces="max_x")
  | tag("top_heat", faces="max_z")
'''
material = "steel_304"

[bc.base]
fixed = true
[bc.top_heat]
T = "300.0 + 40.0 * x"

[[hooks]]
name = "hydrostatic_wall"
field = "pressure"
patch = "wall_p"
expr = "rho_w * g * max(0.0, h_top - z)"
[hooks.params]
rho_w = 1000.0
g = 9.81
h_top = 0.2

[[hooks]]
name = "vol_heat"
field = "heat_source"
expr = "q0 * (1.0 + 0.5 * y)"
[hooks.params]
q0 = 2.0e4
"#;
    let spec = CaseSpec::from_toml_str(hook_toml).expect("parse spatial Physics Hook spec");
    assert_eq!(spec.mode, AnalysisMode::ThermoElastic);
    let surf = bind_case_surface(&spec, None).expect("bind surface");

    // 1. Named hook compiles directly via CaseSpec::compile_hooks() and evaluates at patch centroid.
    let compiled_hooks = spec.compile_hooks().expect("compile all hooks");
    let hydro = compiled_hooks.get("hydrostatic_wall").expect("hydrostatic_wall");
    let wall_patch = surf.patch_by_name("wall_p").expect("wall_p patch");
    // Centroid of max_x face of box(1.0, 0.5, 0.4) centered at origin is (0.5, 0.0, 0.0).
    let mut c = [0.0_f64; 3];
    for &fi in &wall_patch.face_indices {
        let fc = surf.mesh.face_centroid(fi);
        c[0] += fc.x;
        c[1] += fc.y;
        c[2] += fc.z;
    }
    let nf = wall_patch.face_indices.len() as f64;
    let patch_centroid = [c[0] / nf, c[1] / nf, c[2] / nf];
    let p_at_centroid = hydro
        .eval_checked(&forma_cae::expr::HookEvalContext::from_position(patch_centroid))
        .expect("eval hydro");
    // Expected: 1000 * 9.81 * (0.2 - 0.0) = 1962.0 Pa.
    assert!((p_at_centroid - 1962.0).abs() < 1e-6);

    // 2. Hook is also seamlessly attached onto LoadCaseSpec::patch_loads and volumetric_heat_source.
    let lc = &spec.load_cases[0];
    let Some(MechanicalBc::Pressure { value: p_expr }) = lc.patch_loads.get("wall_p") else {
        panic!("expected Pressure BC attached from hydrostatic_wall hook");
    };
    let compiled_p = p_expr.compile().expect("compile attached pressure expr");
    assert!((compiled_p.eval_at(patch_centroid) - 1962.0).abs() < 1e-6);

    // 3. Inline thermal expression on top_heat evaluates accurately.
    let Some(ThermalBc::Temperature { value: t_expr }) = lc.thermal_bcs.get("top_heat") else {
        panic!("expected Temperature BC on top_heat");
    };
    let compiled_t = t_expr.compile().expect("compile inline temperature expr");
    assert!((compiled_t.eval_at([0.25, 0.0, 0.2]) - 310.0).abs() < 1e-9);

    // 4. Volumetric heat source hook evaluates at element centroid.
    let compiled_q = lc
        .volumetric_heat_source
        .as_ref()
        .expect("volumetric heat source attached")
        .compile()
        .expect("compile q_dot");
    assert!((compiled_q.eval_at([0.0, 0.2, 0.0]) - 22_000.0).abs() < 1e-6);
}

#[test]
fn explicit_patches_accept_symmetry_alias_solid_preset_sweeps_and_honest_display_units() {
    // 1. Explicit `[[patches]]` accepts `constraint = { kind = "symmetry" }` and top-level `kind = "symmetry"`.
    let sym_toml = r#"
name = "explicit_symmetry_and_preset_sweep"
display_units = "si"
geometry = '''
h = 10
beam = box(100, 10, h)
  | tag("sym_x", faces="min_x")
  | tag("sym_y", faces="min_y")
  | tag("sym_z", faces="min_z")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"

[[patches]]
name = "sym_x"
constraint = { kind = "symmetry" }

[[patches]]
name = "sym_y"
constraint = { kind = "symmetry", normal = [0.0, -1.0, 0.0] }

[[patches]]
name = "sym_z"
kind = "symmetry"

[[patches]]
name = "tip"
force = [100.0, 0.0, 0.0]

[sweep]
max_points = 12

[sweep.params]
"geom.h" = [8.0, 12.0]
"material.preset" = ["al_6061_t6", "steel_a36", "petg_fdm"]
"#;
    let spec = CaseSpec::from_toml_str(sym_toml).expect("parse symmetry + preset sweep + si units");
    assert_eq!(spec.display_units, SI_DISPLAY_UNITS);
    assert_eq!(
        spec.patch_by_name("sym_x").and_then(|p| p.constraint.clone()),
        Some(MechanicalBc::Roller { normal: None })
    );
    assert_eq!(
        spec.patch_by_name("sym_y").and_then(|p| p.constraint.clone()),
        Some(MechanicalBc::Roller {
            normal: Some([0.0, -1.0, 0.0])
        })
    );
    assert_eq!(
        spec.patch_by_name("sym_z").and_then(|p| p.constraint.clone()),
        Some(MechanicalBc::Roller { normal: None })
    );

    let sweep = spec.sweep.as_ref().expect("sweep config");
    assert_eq!(
        sweep.params.get("geom.h"),
        Some(&vec![SweepValue::Number(8.0), SweepValue::Number(12.0)])
    );
    assert_eq!(
        sweep.params.get("material.preset"),
        Some(&vec![
            SweepValue::Text("al_6061_t6".into()),
            SweepValue::Text("steel_a36".into()),
            SweepValue::Text("petg_fdm".into()),
        ])
    );

    // JSON round-trip preserves SI_DISPLAY_UNITS and polymorphic SweepValue params!
    let json = serde_json::to_string(&spec).expect("serialize");
    let rt = CaseSpec::from_json_str(&json).expect("deserialize");
    assert_eq!(rt.display_units, SI_DISPLAY_UNITS);
    assert_eq!(rt, spec);

    // 2. Unrecognized display_units MUST fail validation cleanly (never silently discarded!).
    let bad_units = r#"
name = "bad_units"
display_units = "imperial_psi"
geometry = 'b = box(1, 1, 1) | tag("root", faces="min_x")'
material = "steel_a36"
[bc.root]
fixed = true
"#;
    let err = CaseSpec::from_toml_str(bad_units).expect_err("must reject unknown display_units");
    assert!(
        err.to_string().contains("display_units"),
        "expected display_units error, got: {err}"
    );
}
