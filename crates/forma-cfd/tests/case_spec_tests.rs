use forma_cfd::{CaseSpec, CfdError, ChartKind, HookField, HookTarget, LengthUnit, PatchKind};

const SAMPLE_TOML: &str = r#"
name = "heated_duct_ab"
unit = "m"

[geometry]
script = '''
duct = box(1.0, 0.1, 0.1)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''

[fluid]
name = "water"
density = 998.2
viscosity = 1.002e-3
specific_heat = 4182.0
thermal_conductivity = 0.6
reference_temperature = 300.0

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
temperature = 300.0
hook = "inlet_profile"

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "heater"
kind = "wall"
heat_flux = 5000.0

[[hooks]]
name = "inlet_profile"
target = "boundary_profile"
field = "velocity_x"
patch = "inlet"
baseline = "u_mean"
variant = "1.5 * u_mean * (1 - (2*y/H)^2)"
params = { u_mean = 0.05, H = 0.1 }

[mesh]
strategy = "structured"
divisions = [20, 8, 8]

[solver]
max_iterations = 300
residual_tolerance = 1e-6

[export]
stl = true
fluent = true
openfoam = true
mpi_ranks = 4

[[charts]]
kind = "residuals"
name = "convergence"

[[charts]]
kind = "slice"
name = "midplane_temp"
field = "T"
plane = "xz"
offset = 0.0
"#;

#[test]
fn parses_equivalent_toml_and_json_case_specs_identically() {
    let from_toml = CaseSpec::from_toml_str(SAMPLE_TOML).expect("valid TOML CaseSpec");
    assert_eq!(from_toml.name, "heated_duct_ab");
    assert_eq!(from_toml.unit, LengthUnit::Meter);
    assert_eq!(from_toml.patches.len(), 3);
    assert_eq!(from_toml.patches[0].kind, PatchKind::Inlet);
    assert_eq!(from_toml.hooks.len(), 1);
    assert_eq!(from_toml.hooks[0].target, HookTarget::BoundaryProfile);
    assert_eq!(from_toml.hooks[0].field, HookField::VelocityX);
    assert!(from_toml.has_variant());
    assert!(from_toml.thermal_active());
    assert_eq!(from_toml.charts.len(), 2);
    assert_eq!(from_toml.charts[0].kind, ChartKind::Residuals);
    assert_eq!(from_toml.charts[1].kind, ChartKind::Slice);

    let json_text = serde_json::to_string_pretty(&from_toml).expect("serialize CaseSpec to JSON");
    let from_json = CaseSpec::from_json_str(&json_text).expect("valid JSON CaseSpec");
    assert_eq!(from_toml, from_json);

    let auto_toml = CaseSpec::from_str_auto(SAMPLE_TOML).expect("auto-detect TOML");
    let auto_json = CaseSpec::from_str_auto(&json_text).expect("auto-detect JSON");
    assert_eq!(auto_toml, from_toml);
    assert_eq!(auto_json, from_json);
}

#[test]
fn loads_case_spec_from_file_by_extension() {
    let dir = std::env::temp_dir().join(format!("forma_cfd_case_spec_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let toml_path = dir.join("case.toml");
    let json_path = dir.join("case.json");

    std::fs::write(&toml_path, SAMPLE_TOML).expect("write case.toml");
    let spec_toml = CaseSpec::from_file(&toml_path).expect("load TOML file");

    let json_str = serde_json::to_string_pretty(&spec_toml).expect("to json");
    std::fs::write(&json_path, json_str).expect("write case.json");
    let spec_json = CaseSpec::from_file(&json_path).expect("load JSON file");

    assert_eq!(spec_toml, spec_json);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rejects_physically_and_structurally_invalid_case_specs() {
    let base = CaseSpec::from_toml_str(SAMPLE_TOML).expect("valid base spec");

    // 1. Non-positive viscosity
    let mut bad_visc = base.clone();
    bad_visc.fluid.viscosity = 0.0;
    assert!(matches!(
        bad_visc.validate(),
        Err(CfdError::InvalidCaseSpec(_))
    ));

    // 2. Negative density
    let mut bad_rho = base.clone();
    bad_rho.fluid.density = -1.0;
    assert!(matches!(
        bad_rho.validate(),
        Err(CfdError::InvalidCaseSpec(_))
    ));

    // 3. Non-positive specific heat
    let mut bad_cp = base.clone();
    bad_cp.fluid.specific_heat = 0.0;
    assert!(matches!(
        bad_cp.validate(),
        Err(CfdError::InvalidCaseSpec(_))
    ));

    // 4. Missing outlet patch
    let mut no_outlet = base.clone();
    no_outlet.patches.retain(|p| p.kind != PatchKind::Outlet);
    let err = no_outlet.validate().expect_err("missing outlet must fail");
    assert!(err.to_string().contains("outlet"), "err={err}");

    // 5. Missing inlet patch
    let mut no_inlet = base.clone();
    no_inlet.patches.retain(|p| p.kind != PatchKind::Inlet);
    no_inlet.hooks.clear();
    let err = no_inlet.validate().expect_err("missing inlet must fail");
    assert!(err.to_string().contains("inlet"), "err={err}");

    // 6. Multiple geometry sources simultaneously
    let mut multi_geom = base.clone();
    multi_geom.geometry.script_file = Some("pipe.forma".into());
    assert!(matches!(
        multi_geom.validate(),
        Err(CfdError::InvalidCaseSpec(_))
    ));

    // 7. Conflicting temperature + heat_flux on same patch
    let mut conflict_thermal = base.clone();
    conflict_thermal.patches[2].temperature = Some(350.0);
    assert!(matches!(
        conflict_thermal.validate(),
        Err(CfdError::InvalidCaseSpec(_))
    ));

    // 8. Hook referencing nonexistent patch
    let mut bad_hook_patch = base.clone();
    bad_hook_patch.hooks[0].patch = Some("ghost_patch".into());
    assert!(matches!(
        bad_hook_patch.validate(),
        Err(CfdError::InvalidCaseSpec(_))
    ));

    // 9. Relaxation factor out of (0, 1]
    let mut bad_relax = base;
    bad_relax.solver.relaxation_p = 1.5;
    assert!(matches!(
        bad_relax.validate(),
        Err(CfdError::InvalidCaseSpec(_))
    ));

    // 10. Unknown field in TOML rejected deterministically (typo guard)
    let typo_toml = SAMPLE_TOML.replace("viscosity = 1.002e-3", "viscostiy = 1.002e-3");
    assert!(
        CaseSpec::from_toml_str(&typo_toml).is_err(),
        "unknown field typo must be rejected"
    );
}
