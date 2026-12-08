use forma_cae::toml_lite::parse_toml;
use forma_fea::presets::{list_solid_presets, solid_preset, solid_preset_names, PrintAxis};
use std::path::PathBuf;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn forma_fea_is_excluded_from_default_members_and_core_dependencies() {
    let root = workspace_root();
    let root_toml =
        std::fs::read_to_string(root.join("Cargo.toml")).expect("read root Cargo.toml");
    let parsed = parse_toml(&root_toml).expect("parse root Cargo.toml");

    let members: Vec<&str> = parsed["workspace"]["members"]
        .as_array()
        .expect("workspace.members array")
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    let default_members: Vec<&str> = parsed["workspace"]["default-members"]
        .as_array()
        .expect("workspace.default-members array")
        .iter()
        .filter_map(|v| v.as_str())
        .collect();

    assert!(
        members.contains(&"crates/forma-fea"),
        "crates/forma-fea must be registered in workspace.members"
    );
    assert!(
        !default_members.contains(&"crates/forma-fea"),
        "crates/forma-fea MUST remain excluded from workspace.default-members"
    );

    for core_crate in [
        "forma-core",
        "forma-lang",
        "forma-cli",
        "forma-mcp",
        "forma-wasm",
    ] {
        let manifest = std::fs::read_to_string(
            root.join("crates").join(core_crate).join("Cargo.toml"),
        )
        .expect("read core crate Cargo.toml");
        assert!(
            !manifest.contains("forma-fea"),
            "core crate '{core_crate}' must not depend on forma-fea"
        );
    }

    let fea_manifest =
        std::fs::read_to_string(root.join("crates/forma-fea/Cargo.toml")).expect("read forma-fea Cargo.toml");
    let fea_parsed = parse_toml(&fea_manifest).expect("parse forma-fea Cargo.toml");
    let deps = fea_parsed["dependencies"]
        .as_object()
        .expect("dependencies object");
    let allowed = [
        "forma-cae",
        "forma-core",
        "forma-lang",
        "serde",
        "serde_json",
        "thiserror",
    ];
    for key in deps.keys() {
        assert!(
            allowed.contains(&key.as_str()),
            "unexpected external dependency '{key}' in forma-fea/Cargo.toml"
        );
    }
}

#[test]
fn solid_presets_cover_all_6_metals_and_5_fdm_polymers_with_valid_si_properties() {
    let expected_metals = [
        "steel_a36",
        "steel_304",
        "al_6061_t6",
        "al_7075_t6",
        "ti_6al_4v",
        "brass_c360",
    ];
    let expected_fdm = ["pla_fdm", "petg_fdm", "abs_fdm", "asa_fdm", "pa_cf"];

    assert_eq!(list_solid_presets().len(), 11);
    assert_eq!(solid_preset_names().len(), 11);

    for name in expected_metals {
        let p = solid_preset(name).unwrap_or_else(|| panic!("missing metal preset '{name}'"));
        assert_eq!(p.name, name);
        assert!(!p.is_fdm, "metal preset '{name}' must not be marked is_fdm");
        assert!(p.yield_strength_z.is_none());
        assert_eq!(p.effective_yield_z(), p.yield_strength_xy);
        assert!(p.youngs_modulus >= 50.0e9 && p.youngs_modulus <= 250.0e9);
        assert!(p.poissons_ratio > 0.2 && p.poissons_ratio < 0.4);
        assert!(p.density >= 2500.0 && p.density <= 9000.0);
        assert!(p.yield_strength_xy >= 150.0e6 && p.yield_strength_xy <= 1000.0e6);
        assert!(p.thermal_conductivity > 5.0);
        assert!(p.thermal_expansion > 5.0e-6 && p.thermal_expansion < 30.0e-6);
        assert!((p.reference_temperature - 293.15).abs() < 1e-9);
    }

    for name in expected_fdm {
        let p = solid_preset(name).unwrap_or_else(|| panic!("missing FDM preset '{name}'"));
        assert_eq!(p.name, name);
        assert!(p.is_fdm, "FDM preset '{name}' must be marked is_fdm");
        let yz = p
            .yield_strength_z
            .unwrap_or_else(|| panic!("FDM preset '{name}' must carry conservative yield_strength_z"));
        assert!(
            yz > 0.0 && yz < p.yield_strength_xy,
            "FDM preset '{name}' interlayer yield_z ({yz}) must be strictly less than yield_xy ({})",
            p.yield_strength_xy
        );
        assert_eq!(p.print_axis, PrintAxis::Z);
        assert_eq!(p.print_axis.unit_vector(), [0.0, 0.0, 1.0]);
        assert!(p.youngs_modulus >= 1.5e9 && p.youngs_modulus <= 10.0e9);
        assert!(p.poissons_ratio > 0.3 && p.poissons_ratio < 0.45);
        assert!(p.density >= 950.0 && p.density <= 1500.0);
        assert!(p.thermal_conductivity > 0.05 && p.thermal_conductivity < 1.0);
        assert!(p.thermal_expansion > 10.0e-6 && p.thermal_expansion < 120.0e-6);
    }

    // Case-insensitive and hyphenated lookups resolve cleanly.
    assert_eq!(solid_preset("AL-6061-T6").map(|p| p.name), Some("al_6061_t6"));
    assert_eq!(solid_preset("PA-CF").map(|p| p.name), Some("pa_cf"));
    assert!(solid_preset("unobtainium").is_none());

    // Every built-in Solid Preset loads cleanly via CaseSpec and supports per-property overrides.
    for name in solid_preset_names() {
        let toml = format!(
            r#"
name = "preset_smoke_{name}"
geometry = 'b = box(0.1, 0.02, 0.02) | tag("root", faces="min_x") | tag("tip", faces="max_x")'
material = "{name}"
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -10.0]
"#
        );
        let spec = forma_fea::CaseSpec::from_toml_str(&toml)
            .unwrap_or_else(|e| panic!("CaseSpec failed for preset '{name}': {e}"));
        assert_eq!(spec.material.name, *name);
        assert!(spec.material.shear_modulus() > 0.0);
        assert!(spec.material.lame_lambda() > 0.0);
        assert!(spec.material.bulk_modulus() > 0.0);
    }
}
