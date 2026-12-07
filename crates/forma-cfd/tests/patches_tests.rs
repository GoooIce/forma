use forma_cfd::{bind_case_geometry, CaseSpec, CfdError, LengthUnit, PatchKind};
use forma_core::import::read_stl_bytes;
use forma_core::invariants::MeshInvariants;

fn parse_stl_solids(stl: &str) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let mut active: Option<String> = None;
    let mut tris = 0usize;
    for line in stl.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("endsolid") {
            let start = active.take().expect("endsolid without solid");
            assert_eq!(start, rest.trim());
            out.push((start, tris));
            tris = 0;
        } else if let Some(rest) = l.strip_prefix("solid") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                active = Some(rest.trim().to_string());
                tris = 0;
            }
        } else if l.starts_with("facet normal") {
            tris += 1;
        }
    }
    assert!(active.is_none());
    out
}

#[test]
fn binds_tagged_pipe_with_default_wall_fallback_area_reporting_and_stl_roundtrip() {
    let toml = r#"
name = "circular_pipe"

[geometry]
script = '''
pipe = cyl(0.05, 1.0, segs=32, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
density = 998.2
viscosity = 1.002e-3

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.05, 0.0, 0.0]

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0
"#;

    let spec = CaseSpec::from_toml_str(toml).expect("valid pipe case");
    let bound = bind_case_geometry(&spec, None).expect("bind pipe geometry");

    // 32-gon cylinder of R=0.05m, L=1.0m: exact polygon areas
    assert_eq!(bound.patches.len(), 3, "inlet, outlet, and fallback wall");
    let inlet = bound.patch_by_name("inlet").expect("inlet patch");
    let outlet = bound.patch_by_name("outlet").expect("outlet patch");
    let wall = bound.patch_by_name("wall").expect("fallback wall patch");

    assert_eq!(inlet.kind, PatchKind::Inlet);
    assert_eq!(outlet.kind, PatchKind::Outlet);
    assert_eq!(wall.kind, PatchKind::Wall);
    assert!(wall.is_default_fallback);
    assert!(!inlet.is_default_fallback);

    // Analytical 32-gon cap area: 0.5 * 32 * R^2 * sin(2*pi/32) ≈ 0.0078036 m^2
    let expected_cap = 16.0 * 0.05_f64.powi(2) * (std::f64::consts::TAU / 32.0).sin();
    assert!((inlet.area_m2 - expected_cap).abs() < 1e-6);
    assert!((outlet.area_m2 - expected_cap).abs() < 1e-6);

    // Fallback reporting must match wall patch exactly
    assert_eq!(bound.untagged_fallback_faces, 32);
    assert!((bound.untagged_fallback_area_m2 - wall.area_m2).abs() < 1e-12);
    assert!((bound.untagged_fallback_area_fraction - wall.area_fraction).abs() < 1e-12);
    assert!(bound.untagged_fallback_area_fraction > 0.90);

    // Multi-solid ASCII STL export round-trips cleanly and stays watertight
    let stl_bytes = bound
        .export_tagged_stl_bytes()
        .expect("export multi-solid STL");
    let stl_text = std::str::from_utf8(&stl_bytes).expect("utf-8 STL");
    let solids = parse_stl_solids(stl_text);
    assert_eq!(
        solids,
        vec![
            ("inlet".to_string(), 30),
            ("outlet".to_string(), 30),
            ("wall".to_string(), 64),
        ]
    );
    let reimported = read_stl_bytes(&stl_bytes).expect("re-import STL");
    let inv = MeshInvariants::compute(&reimported);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
}

#[test]
fn binds_untagged_duct_via_face_selector_and_scales_mm_units_to_si_meters() {
    let toml = r#"
name = "mm_heated_duct"
unit = "mm"

[geometry]
script = '''
duct = box(1000, 100, 100)
'''

[fluid]
density = 1.225
viscosity = 1.81e-5

[[patches]]
name = "inlet"
kind = "inlet"
selector = "min_x"
velocity_magnitude = 0.2

[[patches]]
name = "outlet"
kind = "outlet"
selector = "max_x"
pressure = 0.0

[[patches]]
name = "heater"
kind = "wall"
selector = "min_z"
heat_flux = 1000.0
"#;

    let spec = CaseSpec::from_toml_str(toml).expect("valid mm duct spec");
    let bound = bind_case_geometry(&spec, None).expect("bind mm duct");
    assert_eq!(bound.source_unit, LengthUnit::Millimeter);
    assert!((bound.scale_to_meters - 1e-3).abs() < 1e-12);

    // 1.0 m x 0.1 m x 0.1 m box -> volume 0.01 m^3, inlet 0.01 m^2, heater 0.1 m^2, 3 fallback walls 0.3 m^2
    assert!((bound.volume_m3 - 0.01).abs() < 1e-9);
    assert!((bound.patch_by_name("inlet").expect("inlet").area_m2 - 0.01).abs() < 1e-9);
    assert!((bound.patch_by_name("outlet").expect("outlet").area_m2 - 0.01).abs() < 1e-9);
    assert!((bound.patch_by_name("heater").expect("heater").area_m2 - 0.10).abs() < 1e-9);
    assert!((bound.patch_by_name("wall").expect("wall").area_m2 - 0.30).abs() < 1e-9);
    assert_eq!(bound.untagged_fallback_faces, 3);
    assert!((bound.untagged_fallback_area_fraction - 0.30 / 0.42).abs() < 1e-9);

    let stl_bytes = bound.export_tagged_stl_bytes().expect("export STL");
    let solids = parse_stl_solids(std::str::from_utf8(&stl_bytes).expect("utf-8"));
    let names: Vec<&str> = solids.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["inlet", "outlet", "heater", "wall"]);
}

#[test]
fn rejects_overlapping_boundary_patches_and_zero_match_patches() {
    let overlap_toml = r#"
name = "overlap_test"

[geometry]
script = '''
b = box(1, 0.2, 0.2)
'''

[fluid]
density = 1.0
viscosity = 1e-3

[[patches]]
name = "inlet"
kind = "inlet"
selector = "min_x"
velocity = [1.0, 0.0, 0.0]

[[patches]]
name = "outlet"
kind = "outlet"
selector = "left"
pressure = 0.0
"#;
    let spec = CaseSpec::from_toml_str(overlap_toml).expect("schema valid");
    let err = bind_case_geometry(&spec, None).expect_err("overlapping patch faces must error");
    assert!(
        matches!(
            err,
            CfdError::PatchOverlap {
                ref first_patch,
                ref second_patch,
                ..
            } if first_patch == "inlet" && second_patch == "outlet"
        ),
        "expected PatchOverlap(inlet, outlet), got {err:?}"
    );

    let zero_match_toml = r#"
name = "zero_match_test"

[geometry]
script = '''
b = box(1, 0.2, 0.2)
'''

[fluid]
density = 1.0
viscosity = 1e-3

[[patches]]
name = "inlet"
kind = "inlet"
selector = "x>10"
velocity = [1.0, 0.0, 0.0]

[[patches]]
name = "outlet"
kind = "outlet"
selector = "max_x"
pressure = 0.0
"#;
    let spec2 = CaseSpec::from_toml_str(zero_match_toml).expect("schema valid");
    let err2 = bind_case_geometry(&spec2, None).expect_err("zero-match patch must error");
    assert!(
        matches!(err2, CfdError::PatchBinding(_)) && err2.to_string().contains("0 faces"),
        "expected PatchBinding(0 faces), got {err2:?}"
    );
}

#[test]
fn preserves_tags_across_boolean_t_junction_and_explicit_wall_bc() {
    let toml = r#"
name = "tee_junction"

[geometry]
script = '''
main_pipe = cyl(0.05, 1.0, segs=24, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
branch = cyl(0.03, 0.4, segs=24, axis="z")
  | move(0, 0, 0.2)
  | tag("branch_inlet", faces="max_z")
tee = main_pipe | add(branch)
'''
part = "tee"

[fluid]
density = 998.2
viscosity = 1.002e-3

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.1, 0.0, 0.0]

[[patches]]
name = "branch_inlet"
kind = "inlet"
velocity = [0.0, 0.0, -0.1]

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "wall"
kind = "wall"
temperature = 310.0
"#;
    let spec = CaseSpec::from_toml_str(toml).expect("valid tee spec");
    let bound = bind_case_geometry(&spec, None).expect("bind tee geometry");
    assert_eq!(bound.patches.len(), 4);
    let wall = bound.patch_by_name("wall").expect("wall patch");
    assert!(wall.is_default_fallback);
    assert_eq!(wall.spec.temperature, Some(310.0));
    assert!(bound.untagged_fallback_faces > 0);
    assert!(bound.untagged_fallback_area_m2 > 0.0);

    let stl_bytes = bound.export_tagged_stl_bytes().expect("export tee STL");
    let solids = parse_stl_solids(std::str::from_utf8(&stl_bytes).expect("utf-8"));
    let names: Vec<&str> = solids.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["inlet", "branch_inlet", "outlet", "wall"]);
}

#[test]
fn supports_script_file_stl_file_roundtrip_compound_selector_and_rejects_open_mesh() {
    let dir = std::env::temp_dir().join(format!("forma_cfd_patches_files_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // 1. Load Forma-Pipe from script_file relative to base_dir
    let script_path = dir.join("duct.forma");
    std::fs::write(
        &script_path,
        "duct = box(1.0, 0.2, 0.2) | tag(\"inlet\", faces=\"min_x\") | tag(\"outlet\", faces=\"max_x\")\n",
    )
    .expect("write duct.forma");

    let script_file_toml = r#"
name = "file_backed"

[geometry]
script_file = "duct.forma"

[fluid]
density = 998.2
viscosity = 1.002e-3

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.1, 0.0, 0.0]

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "top_wall"
kind = "wall"
selector = "top & !inlet"
heat_flux = 500.0
"#;
    let spec = CaseSpec::from_toml_str(script_file_toml).expect("valid script_file spec");
    let bound = bind_case_geometry(&spec, Some(&dir)).expect("bind from script_file");
    assert_eq!(bound.patches.len(), 4);
    assert!((bound.patch_by_name("top_wall").expect("top_wall").area_m2 - 0.2).abs() < 1e-9);

    // 2. Export tagged STL and re-load via stl_file (preserving patch tags!)
    let stl_path = dir.join("duct.stl");
    bound.export_tagged_stl(&stl_path).expect("write duct.stl");

    let stl_case_toml = r#"
name = "stl_backed"

[geometry]
stl_file = "duct.stl"

[fluid]
density = 998.2
viscosity = 1.002e-3

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.1, 0.0, 0.0]

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "top_wall"
kind = "wall"
heat_flux = 500.0
"#;
    let stl_spec = CaseSpec::from_toml_str(stl_case_toml).expect("valid stl_file spec");
    let rebound = bind_case_geometry(&stl_spec, Some(&dir)).expect("bind from tagged STL");
    assert!((rebound.volume_m3 - bound.volume_m3).abs() < 1e-9);
    assert!((rebound.patch_by_name("top_wall").expect("top_wall").area_m2 - 0.2).abs() < 1e-9);

    // 3. Open (non-watertight) mesh is rejected by bind_mesh_patches
    let mut open_mesh = bound.mesh;
    open_mesh.faces.pop();
    let open_err = forma_cfd::bind_mesh_patches(open_mesh, LengthUnit::Meter, &spec)
        .expect_err("open mesh must be rejected");
    assert!(matches!(open_err, CfdError::InvalidMesh(_)), "err={open_err:?}");

    let _ = std::fs::remove_dir_all(&dir);
}
