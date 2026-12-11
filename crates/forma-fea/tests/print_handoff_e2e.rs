//! Black-box integration & end-to-end tests for consuming `forma.print-handoff.v1`
//! manifests in `forma-fea` (Case Spec API, CLI `run`/`inspect`/`export`, and MCP
//! `fea_run`/`fea_inspect`), chained with real `forma-print orient` invocations.

use forma_core::export::{export_mesh_bytes, write_glb_bytes_with_unit};
use forma_core::math::Vec3;
use forma_core::primitives::make_box;
use forma_core::Unit;
use forma_fea::case_spec::{CaseSpec, LengthUnit};
use forma_fea::mcp::tools_list_json;
use forma_fea::patches::bind_case_surface;
use forma_fea::presets::PrintAxis;
use forma_fea::SPEC_FEA;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "forma_fea_handoff_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn join(&self, rel: &str) -> PathBuf {
        self.path.join(rel)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn write_test_box_mesh(path: &std::path::Path, ext: &str) {
    let mut m = make_box(60.0, 12.0, 8.0, 1);
    m.translate(Vec3::new(30.0, 6.0, 4.0));
    let bytes = export_mesh_bytes(&m, ext).expect("export test box mesh");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create mesh parent dir");
    }
    std::fs::write(path, bytes).expect("write test box mesh");
}

fn write_handoff_manifest(
    path: &std::path::Path,
    mesh_path: &str,
    material_id: &str,
    printer_id: &str,
    print_axis: &str,
) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create manifest parent dir");
    }
    let manifest = json!({
        "schema": "forma.print-handoff.v1",
        "units": "mm",
        "mesh_path": mesh_path,
        "print_axis": print_axis,
        "printer_id": printer_id,
        "material_id": material_id,
        "rotation": {
            "rotated_from_input": true,
            "source": "face_normal",
            "down_direction": [0.0, 0.0, -1.0],
            "z_yaw_deg": 0.0,
            "euler_xyz_deg": [0.0, 0.0, 0.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            "matrix": [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]
            ]
        },
        "printability": {
            "printable": true,
            "overhang_area_pct": 1.5,
            "floating_islands": 0,
            "bbox_min_mm": [0.0, 0.0, 0.0],
            "bbox_max_mm": [60.0, 12.0, 8.0],
            "size_mm": [60.0, 12.0, 8.0]
        }
    });
    let text = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
    std::fs::write(path, text).expect("write manifest");
}

#[test]
fn case_spec_consumes_print_handoff_for_all_five_shared_fdm_materials_and_binds_in_mm() {
    let tmp = TempDirGuard::new("five_fdm_materials");
    let mesh_path = tmp.join("print_out/meshes/oriented.stl");
    write_test_box_mesh(&mesh_path, "stl");

    let expected_mappings = [
        ("PLA", "pla_fdm"),
        ("PETG", "petg_fdm"),
        ("ABS", "abs_fdm"),
        ("ASA", "asa_fdm"),
        ("PA_CF", "pa_cf"),
    ];

    for (print_mat, expected_preset) in expected_mappings {
        let manifest_path = tmp.join(&format!("print_out/handoff_{print_mat}.json"));
        write_handoff_manifest(
            &manifest_path,
            "meshes/oriented.stl",
            print_mat,
            "bambu_p1s",
            "z",
        );

        let case_path = tmp.join(&format!("cases/case_{print_mat}.toml"));
        std::fs::create_dir_all(case_path.parent().expect("case parent")).expect("mkdir cases");
        let case_toml = format!(
            r#"
name = "handoff_{print_mat}"
print_handoff = "../print_out/handoff_{print_mat}.json"

[bc.bed]
selector = "min_z"
fixed = true

[bc.tip]
selector = "max_x"
force = [0.0, 0.0, -40.0]
"#
        );
        std::fs::write(&case_path, case_toml).expect("write case toml");

        let spec = CaseSpec::from_file(&case_path)
            .unwrap_or_else(|e| panic!("CaseSpec::from_file failed for {print_mat}: {e}"));
        assert_eq!(spec.unit, LengthUnit::Millimeter);
        assert_eq!(spec.material.name, expected_preset);
        assert_eq!(spec.material.preset.as_deref(), Some(expected_preset));
        assert!(spec.material.is_fdm, "{print_mat} must preserve is_fdm");
        assert!(
            spec.material.yield_strength_z.is_some(),
            "{print_mat} must preserve yield_strength_z"
        );
        assert_eq!(spec.material.print_axis, PrintAxis::Z);

        let trace = spec
            .print_handoff
            .as_ref()
            .expect("print_handoff traceability metadata must be populated");
        assert_eq!(trace.schema, "forma.print-handoff.v1");
        assert_eq!(trace.printer_id, "bambu_p1s");
        assert_eq!(trace.material_id, print_mat);
        assert_eq!(trace.print_axis, PrintAxis::Z);
        assert!(trace.printable);
        assert_eq!(trace.floating_islands, 0);
        assert!((trace.overhang_area_pct - 1.5).abs() < 1e-9);

        let surface = bind_case_surface(&spec, case_path.parent())
            .unwrap_or_else(|e| panic!("bind_case_surface failed for {print_mat}: {e}"));
        assert_eq!(surface.source_unit, LengthUnit::Millimeter);
        let expected_vol_m3 = 60.0 * 12.0 * 8.0 * 1e-9;
        assert!(
            (surface.volume_m3 - expected_vol_m3).abs() < 1e-10,
            "volume mismatch for {print_mat}: got {}, expected {expected_vol_m3}",
            surface.volume_m3
        );
        assert!(surface.patch_by_name("bed").is_some());
        assert!(surface.patch_by_name("tip").is_some());

        // Serialized CaseSpec JSON must roundtrip cleanly.
        let serialized = serde_json::to_string_pretty(&spec).expect("serialize CaseSpec");
        let roundtripped = CaseSpec::from_json_str(&serialized).expect("roundtrip CaseSpec JSON");
        assert_eq!(roundtripped, spec);
    }
}

#[test]
fn print_handoff_handles_stl_obj_and_glb_with_consistent_mm_scale_and_rejects_unsupported_mesh_ext() {
    let tmp = TempDirGuard::new("mesh_formats");
    let mut box_mm = make_box(60.0, 12.0, 8.0, 1);
    box_mm.translate(Vec3::new(30.0, 6.0, 4.0));

    let stl_path = tmp.join("part.stl");
    std::fs::write(&stl_path, export_mesh_bytes(&box_mm, "stl").expect("stl")).expect("write stl");
    let obj_path = tmp.join("part.obj");
    std::fs::write(&obj_path, export_mesh_bytes(&box_mm, "obj").expect("obj")).expect("write obj");
    let glb_path = tmp.join("part.glb");
    std::fs::write(
        &glb_path,
        write_glb_bytes_with_unit(&box_mm, true, Unit::Millimeter).expect("glb"),
    )
    .expect("write glb");

    let expected_vol_m3 = 60.0 * 12.0 * 8.0 * 1e-9;
    let expected_tip_area_m2 = 12.0 * 8.0 * 1e-6;

    for (label, mesh_file) in [("stl", "part.stl"), ("obj", "part.obj"), ("glb", "part.glb")] {
        let manifest_path = tmp.join(&format!("handoff_{label}.json"));
        write_handoff_manifest(&manifest_path, mesh_file, "PLA", "bambu_p1s", "z");
        let case_path = tmp.join(&format!("case_{label}.toml"));
        std::fs::write(
            &case_path,
            format!(
                r#"
name = "fmt_{label}"
print_handoff = "handoff_{label}.json"

[bc.bed]
selector = "min_z"
fixed = true

[bc.tip]
selector = "x>59"
force = [0.0, 0.0, -25.0]
"#
            ),
        )
        .expect("write case");

        let spec = CaseSpec::from_file(&case_path)
            .unwrap_or_else(|e| panic!("from_file failed for {label}: {e}"));
        let surf = bind_case_surface(&spec, case_path.parent())
            .unwrap_or_else(|e| panic!("bind_case_surface failed for {label}: {e}"));
        assert_eq!(surf.source_unit, LengthUnit::Millimeter);
        assert!(
            (surf.volume_m3 - expected_vol_m3).abs() < 1e-9,
            "{label} volume mismatch: got {}, expected {expected_vol_m3}",
            surf.volume_m3
        );
        let tip = surf.patch_by_name("tip").expect("tip patch via x>59 in mm");
        assert!(
            (tip.area_m2 - expected_tip_area_m2).abs() < 1e-8,
            "{label} tip area mismatch: got {}, expected {expected_tip_area_m2}",
            tip.area_m2
        );
    }

    // Unsupported mesh extension (.3mf) fails cleanly with actionable hint.
    let fake_3mf = tmp.join("part.3mf");
    std::fs::write(&fake_3mf, b"PK\x03\x04dummy").expect("write dummy 3mf");
    let bad_manifest = tmp.join("handoff_3mf.json");
    write_handoff_manifest(&bad_manifest, "part.3mf", "PLA", "bambu_p1s", "z");
    let bad_case = tmp.join("case_3mf.toml");
    std::fs::write(
        &bad_case,
        r#"
name = "fmt_3mf"
print_handoff = "handoff_3mf.json"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write 3mf case");
    let err = CaseSpec::from_file(&bad_case).expect_err(".3mf mesh_path must fail clearly");
    let msg = err.to_string();
    assert!(
        msg.contains(".3mf") && msg.contains(".stl"),
        "expected actionable format error for .3mf, got: {msg}"
    );
}

#[test]
fn unsupported_print_materials_fail_loudly_and_explicit_overrides_take_precedence() {
    let tmp = TempDirGuard::new("materials_and_overrides");
    let mesh_path = tmp.join("oriented.stl");
    write_test_box_mesh(&mesh_path, "stl");

    // 1. All unmapped print materials MUST fail loudly with actionable field guidance.
    for unmapped in ["TPU", "RESIN_STD", "RESIN_TOUGH", "SLS_PA12", "UNKNOWN_MAT"] {
        let manifest_path = tmp.join(&format!("handoff_{unmapped}.json"));
        write_handoff_manifest(&manifest_path, "oriented.stl", unmapped, "bambu_p1s", "z");
        let case_path = tmp.join(&format!("case_reject_{unmapped}.toml"));
        std::fs::write(
            &case_path,
            format!(
                r#"
name = "reject_{unmapped}"
print_handoff = "handoff_{unmapped}.json"
[bc.bed]
selector = "min_z"
fixed = true
[bc.tip]
selector = "max_x"
force = [0.0, 0.0, -10.0]
"#
            ),
        )
        .expect("write reject case");

        let err = CaseSpec::from_file(&case_path)
            .expect_err(&format!("{unmapped} without explicit material must fail"));
        let msg = err.to_string();
        assert!(
            msg.contains(unmapped)
                && msg.contains("E")
                && msg.contains("nu")
                && msg.contains("yield_xy")
                && msg.contains("yield_z"),
            "expected actionable missing-property error naming '{unmapped}' and E/nu/yield_xy/yield_z, got: {msg}"
        );
    }

    // 2. Partial material table with only print_axis on unsupported TPU must still fail loudly.
    let tpu_axis_only = tmp.join("case_tpu_axis_only.toml");
    std::fs::write(
        &tpu_axis_only,
        r#"
name = "tpu_axis_only"
print_handoff = "handoff_TPU.json"
material = { print_axis = "x" }
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write tpu axis-only case");
    let err = CaseSpec::from_file(&tpu_axis_only)
        .expect_err("partial material table without core properties on TPU must fail");
    assert!(err.to_string().contains("TPU"));

    // 3. Explicit custom [material] override on RESIN_TOUGH succeeds and inherits manifest print_axis = Z.
    let resin_custom = tmp.join("case_resin_custom.toml");
    std::fs::write(
        &resin_custom,
        r#"
name = "resin_custom_override"
print_handoff = "handoff_RESIN_TOUGH.json"

[material]
name = "vetted_resin_tough"
E = 2.6e9
nu = 0.37
rho = 1180.0
yield_xy = 55.0e6
yield_z = 48.0e6

[bc.bed]
selector = "min_z"
fixed = true
[bc.tip]
selector = "max_x"
force = [0.0, 0.0, -30.0]
"#,
    )
    .expect("write resin custom override");
    let spec_resin = CaseSpec::from_file(&resin_custom).expect("custom resin override must succeed");
    assert_eq!(spec_resin.unit, LengthUnit::Millimeter);
    assert_eq!(spec_resin.material.name, "vetted_resin_tough");
    assert!((spec_resin.material.youngs_modulus - 2.6e9).abs() < 1.0);
    assert_eq!(spec_resin.material.yield_strength_z, Some(48.0e6));
    assert!(spec_resin.material.is_fdm);
    assert_eq!(spec_resin.material.print_axis, PrintAxis::Z);
    assert_eq!(
        spec_resin
            .print_handoff
            .as_ref()
            .expect("handoff trace")
            .material_id,
        "RESIN_TOUGH"
    );

    // 4. Explicit isotropic custom [material] override on SLS_PA12 with custom print_axis = X.
    let pa12_custom = tmp.join("case_pa12_custom.toml");
    std::fs::write(
        &pa12_custom,
        r#"
name = "pa12_custom_override"
print_handoff = "handoff_SLS_PA12.json"

[material]
name = "sls_pa12_vetted"
E = 1.7e9
nu = 0.39
rho = 1010.0
yield_xy = 48.0e6
print_axis = "x"

[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write pa12 custom override");
    let spec_pa12 = CaseSpec::from_file(&pa12_custom).expect("custom pa12 override must succeed");
    assert_eq!(spec_pa12.material.name, "sls_pa12_vetted");
    assert!(!spec_pa12.material.is_fdm);
    assert_eq!(spec_pa12.material.print_axis, PrintAxis::X);

    // 5. Explicit preset & print_axis overrides on a PLA handoff take precedence cleanly.
    let pla_manifest = tmp.join("handoff_PLA.json");
    write_handoff_manifest(&pla_manifest, "oriented.stl", "PLA", "bambu_p1s", "z");

    let top_axis_case = tmp.join("case_pla_top_axis.toml");
    std::fs::write(
        &top_axis_case,
        r#"
name = "pla_top_axis"
print_handoff = "handoff_PLA.json"
print_axis = "x"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write top_axis case");
    let spec_top_ax = CaseSpec::from_file(&top_axis_case).expect("top-level print_axis override");
    assert_eq!(spec_top_ax.material.name, "pla_fdm");
    assert_eq!(spec_top_ax.material.print_axis, PrintAxis::X);

    let table_axis_case = tmp.join("case_pla_table_axis.toml");
    std::fs::write(
        &table_axis_case,
        r#"
name = "pla_table_axis"
print_handoff = "handoff_PLA.json"
material = { print_axis = "y", yield_z = 19.0e6 }
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write table_axis case");
    let spec_tbl_ax = CaseSpec::from_file(&table_axis_case).expect("material table axis override");
    assert_eq!(spec_tbl_ax.material.name, "pla_fdm");
    assert_eq!(spec_tbl_ax.material.print_axis, PrintAxis::Y);
    assert_eq!(spec_tbl_ax.material.yield_strength_z, Some(19.0e6));

    let preset_override_case = tmp.join("case_pla_override_petg.toml");
    std::fs::write(
        &preset_override_case,
        r#"
name = "override_petg"
print_handoff = "handoff_PLA.json"
material = "petg_fdm"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write preset override case");
    let spec_petg = CaseSpec::from_file(&preset_override_case).expect("preset override");
    assert_eq!(spec_petg.material.name, "petg_fdm");
    assert_eq!(spec_petg.material.print_axis, PrintAxis::Z);

    // Conflicting top-level print_axis and material.print_axis must fail fast.
    let conflict_axis = tmp.join("case_conflict_axis.toml");
    std::fs::write(
        &conflict_axis,
        r#"
name = "conflict_axis"
print_handoff = "handoff_PLA.json"
print_axis = "x"
material = { print_axis = "y" }
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write conflict axis case");
    let conflict_err = CaseSpec::from_file(&conflict_axis).expect_err("conflicting print_axis must fail");
    assert!(conflict_err.to_string().contains("print_axis"));
}

#[test]
fn invalid_missing_or_mismatched_print_handoff_manifests_fail_fast() {
    let tmp = TempDirGuard::new("invalid_manifests");
    let mesh_path = tmp.join("oriented.stl");
    write_test_box_mesh(&mesh_path, "stl");

    // 1. Missing manifest file.
    let missing_case = tmp.join("missing.toml");
    std::fs::write(
        &missing_case,
        r#"
name = "missing_manifest"
print_handoff = "does_not_exist.json"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write missing case");
    let err = CaseSpec::from_file(&missing_case).expect_err("missing manifest must fail");
    assert!(err.to_string().contains("does_not_exist.json"));

    // 2. Invalid JSON manifest.
    let bad_json_manifest = tmp.join("bad.json");
    std::fs::write(&bad_json_manifest, "{ not valid json").expect("write bad json");
    let bad_json_case = tmp.join("bad_json.toml");
    std::fs::write(
        &bad_json_case,
        r#"
name = "bad_json"
print_handoff = "bad.json"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write bad json case");
    let err = CaseSpec::from_file(&bad_json_case).expect_err("invalid JSON manifest must fail");
    assert!(err.to_string().contains("JSON"));

    // 3. Unsupported schema version (even when extra v1 fields are omitted).
    let bad_schema_manifest = tmp.join("v2.json");
    std::fs::write(
        &bad_schema_manifest,
        r#"{"schema":"forma.print-handoff.v2","units":"mm","mesh_path":"oriented.stl"}"#,
    )
    .expect("write v2 manifest");
    let bad_schema_case = tmp.join("bad_schema.toml");
    std::fs::write(
        &bad_schema_case,
        r#"
name = "bad_schema"
print_handoff = "v2.json"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write bad schema case");
    let err = CaseSpec::from_file(&bad_schema_case).expect_err("unsupported schema must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("forma.print-handoff.v2") && msg.contains("forma.print-handoff.v1"),
        "expected schema version mismatch diagnostic, got: {msg}"
    );

    // 4. Unsupported manifest units ("m").
    let bad_units_manifest = tmp.join("bad_units.json");
    std::fs::write(
        &bad_units_manifest,
        json!({
            "schema": "forma.print-handoff.v1",
            "units": "m",
            "mesh_path": "oriented.stl",
            "print_axis": "z",
            "printer_id": "bambu_p1s",
            "material_id": "PLA"
        })
        .to_string(),
    )
    .expect("write bad units manifest");
    let bad_units_case = tmp.join("bad_units.toml");
    std::fs::write(
        &bad_units_case,
        r#"
name = "bad_units"
print_handoff = "bad_units.json"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write bad units case");
    let err = CaseSpec::from_file(&bad_units_case).expect_err("unsupported units must fail");
    assert!(err.to_string().contains("units") && err.to_string().contains("mm"));

    // 5. Invalid print_axis in manifest.
    let bad_axis_manifest = tmp.join("bad_axis.json");
    write_handoff_manifest(&bad_axis_manifest, "oriented.stl", "PLA", "bambu_p1s", "diagonal");
    let bad_axis_case = tmp.join("bad_axis.toml");
    std::fs::write(
        &bad_axis_case,
        r#"
name = "bad_axis"
print_handoff = "bad_axis.json"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write bad axis case");
    let err = CaseSpec::from_file(&bad_axis_case).expect_err("invalid print_axis must fail");
    assert!(err.to_string().contains("diagonal") && err.to_string().contains("print_axis"));

    // 6. Missing referenced oriented mesh file.
    let missing_mesh_manifest = tmp.join("missing_mesh.json");
    write_handoff_manifest(
        &missing_mesh_manifest,
        "missing_oriented.stl",
        "PLA",
        "bambu_p1s",
        "z",
    );
    let missing_mesh_case = tmp.join("missing_mesh.toml");
    std::fs::write(
        &missing_mesh_case,
        r#"
name = "missing_mesh"
print_handoff = "missing_mesh.json"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write missing mesh case");
    let err = CaseSpec::from_file(&missing_mesh_case).expect_err("missing mesh file must fail");
    assert!(err.to_string().contains("missing_oriented.stl"));

    // 7. Conflicting Case Spec unit = "m" against handoff units = "mm".
    let good_manifest = tmp.join("good.json");
    write_handoff_manifest(&good_manifest, "oriented.stl", "PLA", "bambu_p1s", "z");
    let unit_conflict_case = tmp.join("unit_conflict.toml");
    std::fs::write(
        &unit_conflict_case,
        r#"
name = "unit_conflict"
unit = "m"
print_handoff = "good.json"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write unit conflict case");
    let err = CaseSpec::from_file(&unit_conflict_case).expect_err("unit conflict must fail");
    assert!(err.to_string().contains("conflicts with print_handoff units"));
}

fn fea_bin() -> &'static str {
    env!("CARGO_BIN_EXE_forma-fea")
}

fn resolve_or_build_forma_print_bin(tmp: &TempDirGuard) -> PathBuf {
    let fea_exe = PathBuf::from(fea_bin());
    let bin_dir = fea_exe.parent().expect("forma-fea bin dir");
    let print_name = format!("forma-print{}", std::env::consts::EXE_SUFFIX);
    let sibling = bin_dir.join(&print_name);
    if sibling.is_file() {
        return sibling;
    }
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf();
    let build_target = tmp.join("forma_print_target");
    let is_release = bin_dir
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s == "release");
    let mut cmd = Command::new(cargo);
    cmd.current_dir(&workspace_root)
        .args(["build", "--locked", "-p", "forma-print", "--target-dir"])
        .arg(&build_target);
    if is_release {
        cmd.arg("--release");
    }
    let status = cmd.status().expect("build forma-print binary");
    assert!(
        status.success(),
        "failed building forma-print for print-to-FEA E2E test"
    );
    build_target
        .join(if is_release { "release" } else { "debug" })
        .join(&print_name)
}

fn send_mcp_and_recv(
    stdin: &mut impl Write,
    reader: &mut impl BufRead,
    req: &Value,
) -> Value {
    let line = serde_json::to_string(req).expect("serialize rpc request");
    writeln!(stdin, "{line}").expect("write rpc line");
    stdin.flush().expect("flush rpc stdin");
    let mut resp_line = String::new();
    let n = reader.read_line(&mut resp_line).expect("read rpc line");
    assert!(n > 0, "unexpected EOF reading MCP response");
    serde_json::from_str(&resp_line).expect("parse rpc response json")
}

fn run_forma_print_orient(
    print_exe: &Path,
    input_forma: &Path,
    printer: &str,
    material: &str,
    out_mesh: &Path,
    handoff_json: &Path,
) {
    let output = Command::new(print_exe)
        .args([
            "orient",
            input_forma.to_str().expect("input utf8"),
            "--printer",
            printer,
            "--material",
            material,
            "--out",
            out_mesh.to_str().expect("out utf8"),
            "--handoff",
            handoff_json.to_str().expect("handoff utf8"),
            "--json",
        ])
        .output()
        .expect("spawn forma-print orient");
    assert!(
        output.status.success(),
        "forma-print orient ({material}) failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(out_mesh.is_file(), "oriented mesh missing: {}", out_mesh.display());
    assert!(
        handoff_json.is_file(),
        "handoff manifest missing: {}",
        handoff_json.display()
    );
}

#[test]
fn e2e_cli_and_mcp_chain_forma_print_orient_into_forma_fea() {
    let tmp = TempDirGuard::new("full_chain");
    let print_exe = resolve_or_build_forma_print_bin(&tmp);

    // Tall part that `forma-print orient` rotates flat onto the bed (Z=0, height=12mm along +Z).
    let part_forma = tmp.join("part.forma");
    std::fs::write(&part_forma, "units(\"mm\")\npart = box(40, 16, 12) | rot(0, 90, 0)\n")
        .expect("write part.forma");

    let print_dir = tmp.join("print");
    let cases_dir = tmp.join("cases");
    std::fs::create_dir_all(&print_dir).expect("mkdir print");
    std::fs::create_dir_all(&cases_dir).expect("mkdir cases");

    // 1. CLI chain across all 5 shared FDM materials: orient -> forma-fea run -> verify SF_xy/SF_z & anisotropy warning.
    let shared_materials = [
        ("PLA", "pla_fdm"),
        ("PETG", "petg_fdm"),
        ("ABS", "abs_fdm"),
        ("ASA", "asa_fdm"),
        ("PA_CF", "pa_cf"),
    ];
    let mut pla_sf_z_default = 0.0_f64;
    let mut pla_disp_stl_mm = 0.0_f64;
    let mut pla_vol_stl_m3 = 0.0_f64;

    for (print_mat, expected_preset) in shared_materials {
        let out_stl = print_dir.join(format!("oriented_{print_mat}.stl"));
        let handoff = print_dir.join(format!("handoff_{print_mat}.json"));
        run_forma_print_orient(&print_exe, &part_forma, "bambu_p1s", print_mat, &out_stl, &handoff);

        let manifest_val: Value =
            serde_json::from_str(&std::fs::read_to_string(&handoff).expect("read handoff"))
                .expect("parse handoff json");
        assert_eq!(manifest_val["schema"], "forma.print-handoff.v1");
        assert_eq!(manifest_val["units"], "mm");
        assert_eq!(manifest_val["print_axis"], "z");
        assert_eq!(manifest_val["material_id"], print_mat);
        assert_eq!(manifest_val["rotation"]["rotated_from_input"], true);

        let case_file = cases_dir.join(format!("run_{print_mat}.toml"));
        std::fs::write(
            &case_file,
            format!(
                r#"
name = "printed_{print_mat}"
print_handoff = "../print/handoff_{print_mat}.json"

[bc.bed]
selector = "min_z"
fixed = true

[bc.top]
selector = "max_z"
force = [0.0, 0.0, 4000.0]
"#
            ),
        )
        .expect("write case file");

        let run_dir = tmp.join(&format!("out_{print_mat}"));
        let run_out = Command::new(fea_bin())
            .args([
                "run",
                case_file.to_str().expect("case utf8"),
                "--out-dir",
                run_dir.to_str().expect("out dir utf8"),
                "--no-charts",
                "--json",
            ])
            .output()
            .expect("spawn forma-fea run");
        assert!(
            run_out.status.success(),
            "forma-fea run failed for {print_mat}: stdout={} stderr={}",
            String::from_utf8_lossy(&run_out.stdout),
            String::from_utf8_lossy(&run_out.stderr)
        );
        let report: Value =
            serde_json::from_slice(&run_out.stdout).expect("parse forma-fea run json");
        assert_eq!(report["solve"]["material_name"], expected_preset);
        assert_eq!(report["solve"]["is_fdm"], true);
        assert_eq!(report["solve"]["print_axis"], "z");
        assert_eq!(report["binding"]["source_unit"], "mm");
        assert_eq!(report["print_handoff"]["material_id"], print_mat);
        assert_eq!(report["print_handoff"]["printer_id"], "bambu_p1s");
        assert_eq!(report["print_handoff"]["rotated_from_input"], true);

        let sf_xy = report["solve"]["envelope"]["min_safety_factor_xy"]
            .as_f64()
            .expect("SF_xy");
        let sf_z = report["solve"]["envelope"]["min_safety_factor_z"]
            .as_f64()
            .expect("SF_z");
        assert!(sf_xy > 0.0 && sf_z > 0.0, "positive safety factors for {print_mat}");
        assert!(
            sf_z < sf_xy,
            "tension along print_axis=z must yield lower interlayer SF_z ({sf_z}) than SF_xy ({sf_xy}) for {print_mat}"
        );
        let warnings = report["solve"]["warnings"]
            .as_array()
            .expect("solve warnings array");
        assert!(
            warnings.iter().any(|w| w["kind"] == "fdm_anisotropy"),
            "missing mandatory FdmAnisotropy warning for {print_mat}: {warnings:?}"
        );
        assert!(run_dir.join("fea_report.json").is_file());

        if print_mat == "PLA" {
            pla_sf_z_default = sf_z;
            pla_disp_stl_mm = report["solve"]["max_disp_mm"].as_f64().expect("max_disp_mm");
            pla_vol_stl_m3 = report["binding"]["volume_m3"].as_f64().expect("volume_m3");
        }
    }

    // 2. CLI `forma-fea inspect` & `forma-fea export` on handoff-backed PLA case.
    let pla_case = cases_dir.join("run_PLA.toml");
    let insp_out = Command::new(fea_bin())
        .args(["inspect", pla_case.to_str().expect("utf8"), "--mesh", "--json"])
        .output()
        .expect("spawn forma-fea inspect");
    assert!(
        insp_out.status.success(),
        "forma-fea inspect failed: {}",
        String::from_utf8_lossy(&insp_out.stderr)
    );
    let insp_val: Value = serde_json::from_slice(&insp_out.stdout).expect("parse inspect json");
    assert_eq!(insp_val["ok"], true);
    assert_eq!(insp_val["material_name"], "pla_fdm");
    assert_eq!(insp_val["is_fdm"], true);
    assert_eq!(insp_val["print_axis"], "z");
    assert_eq!(insp_val["binding"]["source_unit"], "mm");
    assert_eq!(insp_val["print_handoff"]["material_id"], "PLA");

    let exp_dir = tmp.join("export_pla");
    let exp_out = Command::new(fea_bin())
        .args([
            "export",
            pla_case.to_str().expect("utf8"),
            "--out-dir",
            exp_dir.to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("spawn forma-fea export");
    assert!(
        exp_out.status.success(),
        "forma-fea export failed: {}",
        String::from_utf8_lossy(&exp_out.stderr)
    );
    let exp_val: Value = serde_json::from_slice(&exp_out.stdout).expect("parse export json");
    assert_eq!(exp_val["ok"], true);
    assert_eq!(exp_val["inp_lint"]["passed"], true);
    assert_eq!(exp_val["print_handoff"]["material_id"], "PLA");
    assert_eq!(exp_val["print_handoff"]["printer_id"], "bambu_p1s");
    assert_eq!(exp_val["print_handoff"]["print_axis"], "z");
    assert!(
        exp_val["print_handoff"]["size_mm"].is_array(),
        "export report print_handoff must retain size_mm: {exp_val}"
    );
    assert!(exp_dir.join("calculix/printed_PLA.inp").is_file());

    // Compact text output of `forma-fea export` must include handoff traceability line.
    let exp_text_dir = tmp.join("export_pla_text");
    let exp_text_out = Command::new(fea_bin())
        .args([
            "export",
            pla_case.to_str().expect("utf8"),
            "--target",
            "stl",
            "--out-dir",
            exp_text_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("spawn forma-fea export text");
    assert!(
        exp_text_out.status.success(),
        "forma-fea export text failed: {}",
        String::from_utf8_lossy(&exp_text_out.stderr)
    );
    let exp_text = String::from_utf8_lossy(&exp_text_out.stdout);
    assert!(
        exp_text.contains("handoff: printer=bambu_p1s mat=PLA axis=z"),
        "forma-fea export compact text must emit handoff summary line, got:\n{exp_text}"
    );

    // 3. Explicit print_axis="x" override changes physical interlayer SF_z under Z-tension!
    let pla_axis_x_case = cases_dir.join("run_PLA_axis_x.toml");
    std::fs::write(
        &pla_axis_x_case,
        r#"
name = "printed_PLA_axis_x"
print_handoff = "../print/handoff_PLA.json"
print_axis = "x"

[bc.bed]
selector = "min_z"
fixed = true

[bc.top]
selector = "max_z"
force = [0.0, 0.0, 4000.0]
"#,
    )
    .expect("write pla axis x case");
    let axis_x_out = Command::new(fea_bin())
        .args(["run", pla_axis_x_case.to_str().expect("utf8"), "--no-charts", "--json"])
        .output()
        .expect("run pla axis x");
    assert!(axis_x_out.status.success());
    let axis_x_val: Value = serde_json::from_slice(&axis_x_out.stdout).expect("parse axis x json");
    assert_eq!(axis_x_val["solve"]["print_axis"], "x");
    let pla_sf_z_axis_x = axis_x_val["solve"]["envelope"]["min_safety_factor_z"]
        .as_f64()
        .expect("sf_z axis x");
    assert!(
        pla_sf_z_axis_x > pla_sf_z_default * 1.4,
        "overriding print_axis to 'x' under Z-tension must raise interlayer SF_z (got axis=x {pla_sf_z_axis_x} vs axis=z {pla_sf_z_default})"
    );

    // 4. Oriented `.glb` from `forma-print orient` matches `.stl` volume and displacement within tight tolerance.
    let out_glb = print_dir.join("oriented_PLA.glb");
    let handoff_glb = print_dir.join("handoff_PLA_glb.json");
    run_forma_print_orient(&print_exe, &part_forma, "bambu_p1s", "PLA", &out_glb, &handoff_glb);
    let glb_case = cases_dir.join("run_PLA_glb.toml");
    std::fs::write(
        &glb_case,
        r#"
name = "printed_PLA_glb"
print_handoff = "../print/handoff_PLA_glb.json"

[bc.bed]
selector = "min_z"
fixed = true

[bc.top]
selector = "max_z"
force = [0.0, 0.0, 4000.0]
"#,
    )
    .expect("write glb case");
    let glb_out = Command::new(fea_bin())
        .args(["run", glb_case.to_str().expect("utf8"), "--no-charts", "--json"])
        .output()
        .expect("run pla glb");
    assert!(
        glb_out.status.success(),
        "forma-fea run on oriented .glb failed: {}",
        String::from_utf8_lossy(&glb_out.stderr)
    );
    let glb_val: Value = serde_json::from_slice(&glb_out.stdout).expect("parse glb json");
    let glb_vol = glb_val["binding"]["volume_m3"].as_f64().expect("glb vol");
    let glb_disp = glb_val["solve"]["max_disp_mm"].as_f64().expect("glb disp");
    assert!(
        ((glb_vol - pla_vol_stl_m3) / pla_vol_stl_m3).abs() < 1e-4,
        "GLB volume ({glb_vol}) must match STL volume ({pla_vol_stl_m3})"
    );
    assert!(
        ((glb_disp - pla_disp_stl_mm) / pla_disp_stl_mm).abs() < 0.05,
        "GLB displacement ({glb_disp} mm) must match STL displacement ({pla_disp_stl_mm} mm)"
    );

    // 5. Unsupported print materials from real `forma-print orient` (TPU, RESIN_STD, RESIN_TOUGH, SLS_PA12):
    //    must fail loudly without override, and succeed with explicit custom [material] override.
    for (printer, mat) in [
        ("bambu_p1s", "TPU"),
        ("elegoo_saturn_4_ultra", "RESIN_STD"),
        ("elegoo_saturn_4_ultra", "RESIN_TOUGH"),
        ("formlabs_fuse_1p", "SLS_PA12"),
    ] {
        let out_stl = print_dir.join(format!("oriented_{mat}.stl"));
        let handoff = print_dir.join(format!("handoff_{mat}.json"));
        run_forma_print_orient(&print_exe, &part_forma, printer, mat, &out_stl, &handoff);

        let reject_case = cases_dir.join(format!("reject_{mat}.toml"));
        std::fs::write(
            &reject_case,
            format!(
                r#"
name = "reject_{mat}"
print_handoff = "../print/handoff_{mat}.json"
[bc.bed]
selector = "min_z"
fixed = true
[bc.top]
selector = "max_z"
force = [0.0, 0.0, 500.0]
"#
            ),
        )
        .expect("write reject case");

        let rej = Command::new(fea_bin())
            .args(["run", reject_case.to_str().expect("utf8"), "--no-charts"])
            .output()
            .expect("run unsupported material");
        assert!(
            !rej.status.success(),
            "forma-fea run MUST reject unmapped print material {mat}"
        );
        let stderr = String::from_utf8_lossy(&rej.stderr);
        assert!(
            stderr.contains(mat)
                && stderr.contains("E")
                && stderr.contains("nu")
                && stderr.contains("yield_xy")
                && stderr.contains("yield_z"),
            "stderr for {mat} must name material and list E/nu/yield_xy/yield_z, got: {stderr}"
        );
    }

    let custom_resin_case = cases_dir.join("override_RESIN_TOUGH.toml");
    std::fs::write(
        &custom_resin_case,
        r#"
name = "resin_tough_verified"
print_handoff = "../print/handoff_RESIN_TOUGH.json"

[material]
name = "engineering_resin_tough"
E = 2.4e9
nu = 0.37
rho = 1180.0
yield_xy = 52.0e6
yield_z = 44.0e6

[bc.bed]
selector = "min_z"
fixed = true

[bc.top]
selector = "max_z"
force = [0.0, 0.0, 2000.0]
"#,
    )
    .expect("write custom resin case");
    let custom_out = Command::new(fea_bin())
        .args(["run", custom_resin_case.to_str().expect("utf8"), "--no-charts", "--json"])
        .output()
        .expect("run custom resin override");
    assert!(
        custom_out.status.success(),
        "custom override on RESIN_TOUGH failed: {}",
        String::from_utf8_lossy(&custom_out.stderr)
    );
    let custom_val: Value = serde_json::from_slice(&custom_out.stdout).expect("parse custom resin json");
    assert_eq!(custom_val["solve"]["material_name"], "engineering_resin_tough");
    assert_eq!(custom_val["solve"]["print_axis"], "z");
    assert!(custom_val["solve"]["envelope"]["min_safety_factor_z"].is_f64());
    assert_eq!(custom_val["print_handoff"]["material_id"], "RESIN_TOUGH");

    // 5b. JSON Case Spec via CLI stdin (`forma-fea run -`) resolves relative print_handoff against CWD.
    let json_case = json!({
        "name": "stdin_json_handoff",
        "print_handoff": "handoff_PLA.json",
        "bc": {
            "bed": { "selector": "min_z", "fixed": true },
            "top": { "selector": "max_z", "force": [0.0, 0.0, 2000.0] }
        }
    })
    .to_string();
    let mut stdin_child = Command::new(fea_bin())
        .args(["run", "-", "--no-charts", "--json"])
        .current_dir(&print_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma-fea run -");
    stdin_child
        .stdin
        .take()
        .expect("stdin pipe")
        .write_all(json_case.as_bytes())
        .expect("write stdin json case");
    let stdin_out = stdin_child.wait_with_output().expect("wait stdin run");
    assert!(
        stdin_out.status.success(),
        "forma-fea run - (JSON print_handoff) failed: {}",
        String::from_utf8_lossy(&stdin_out.stderr)
    );
    let stdin_val: Value = serde_json::from_slice(&stdin_out.stdout).expect("parse stdin run json");
    assert_eq!(stdin_val["solve"]["material_name"], "pla_fdm");
    assert_eq!(stdin_val["solve"]["print_axis"], "z");
    assert_eq!(stdin_val["print_handoff"]["material_id"], "PLA");

    // 6. MCP-to-MCP black-box roundtrip: `forma-print --mcp` `print_prep` -> `forma-fea --mcp` `fea_inspect` & `fea_run`.
    let mcp_petg_stl = print_dir.join("mcp_petg.stl");
    let mcp_petg_handoff = print_dir.join("mcp_petg_handoff.json");
    let mcp_tpu_stl = print_dir.join("mcp_tpu.stl");
    let mcp_tpu_handoff = print_dir.join("mcp_tpu_handoff.json");

    let mut print_child = Command::new(&print_exe)
        .arg("--mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn forma-print --mcp");
    let mut print_in = print_child.stdin.take().expect("print stdin");
    let mut print_out = BufReader::new(print_child.stdout.take().expect("print stdout"));

    let _ = send_mcp_and_recv(
        &mut print_in,
        &mut print_out,
        &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
    );
    let prep_petg = send_mcp_and_recv(
        &mut print_in,
        &mut print_out,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "print_prep",
                "arguments": {
                    "input": part_forma.to_str().expect("utf8"),
                    "printer": "bambu_p1s",
                    "material": "PETG",
                    "out": mcp_petg_stl.to_str().expect("utf8"),
                    "handoff_out": mcp_petg_handoff.to_str().expect("utf8")
                }
            }
        }),
    );
    assert_eq!(prep_petg["result"]["isError"], false, "print_prep PETG failed: {prep_petg}");

    let prep_tpu = send_mcp_and_recv(
        &mut print_in,
        &mut print_out,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "print_prep",
                "arguments": {
                    "input": part_forma.to_str().expect("utf8"),
                    "printer": "bambu_p1s",
                    "material": "TPU",
                    "out": mcp_tpu_stl.to_str().expect("utf8"),
                    "handoff_out": mcp_tpu_handoff.to_str().expect("utf8")
                }
            }
        }),
    );
    assert_eq!(prep_tpu["result"]["isError"], false, "print_prep TPU failed: {prep_tpu}");
    drop(print_in);
    let print_status = print_child.wait().expect("wait forma-print --mcp");
    assert!(print_status.success());

    let mut fea_child = Command::new(fea_bin())
        .arg("--mcp")
        .current_dir(&print_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn forma-fea --mcp");
    let mut fea_in = fea_child.stdin.take().expect("fea stdin");
    let mut fea_out = BufReader::new(fea_child.stdout.take().expect("fea stdout"));

    let _ = send_mcp_and_recv(
        &mut fea_in,
        &mut fea_out,
        &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
    );

    // 6a. MCP fea_inspect with inline TOML referencing relative CWD handoff manifest.
    let inline_petg = r#"
name = "mcp_petg_case"
print_handoff = "mcp_petg_handoff.json"
[bc.bed]
selector = "min_z"
fixed = true
[bc.top]
selector = "max_z"
force = [0.0, 0.0, 2500.0]
"#;
    let mcp_inspect = send_mcp_and_recv(
        &mut fea_in,
        &mut fea_out,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "fea_inspect",
                "arguments": { "case": inline_petg, "mesh": true }
            }
        }),
    );
    assert_eq!(mcp_inspect["result"]["isError"], false, "fea_inspect failed: {mcp_inspect}");
    let inspect_text = mcp_inspect["result"]["content"][0]["text"]
        .as_str()
        .expect("inspect text");
    assert!(
        inspect_text.contains("petg_fdm")
            && inspect_text.contains("FDM print_axis=z")
            && inspect_text.contains("handoff: printer=bambu_p1s mat=PETG"),
        "unexpected fea_inspect compact summary: {inspect_text}"
    );

    // 6b. MCP fea_run with inline PETG handoff solves cleanly with SF_xy, SF_z, and anisotropy warning.
    let mcp_run_petg = send_mcp_and_recv(
        &mut fea_in,
        &mut fea_out,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "fea_run",
                "arguments": { "case": inline_petg }
            }
        }),
    );
    assert_eq!(mcp_run_petg["result"]["isError"], false, "fea_run PETG failed: {mcp_run_petg}");
    let run_petg_text = mcp_run_petg["result"]["content"][0]["text"]
        .as_str()
        .expect("run petg text");
    assert!(
        run_petg_text.contains("petg_fdm")
            && run_petg_text.contains("SF_xy=")
            && run_petg_text.contains("SF_z=")
            && run_petg_text.contains("handoff: printer=bambu_p1s mat=PETG"),
        "unexpected fea_run PETG summary: {run_petg_text}"
    );

    // 6c. MCP fea_run rejects TPU handoff loudly when no override is supplied.
    let inline_tpu_reject = r#"
name = "mcp_tpu_reject"
print_handoff = "mcp_tpu_handoff.json"
[bc.bed]
selector = "min_z"
fixed = true
[bc.top]
selector = "max_z"
force = [0.0, 0.0, 100.0]
"#;
    let mcp_run_tpu_rej = send_mcp_and_recv(
        &mut fea_in,
        &mut fea_out,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "fea_run",
                "arguments": { "case": inline_tpu_reject }
            }
        }),
    );
    assert_eq!(mcp_run_tpu_rej["result"]["isError"], true);
    let tpu_err_text = mcp_run_tpu_rej["result"]["content"][0]["text"]
        .as_str()
        .expect("tpu err text");
    assert!(
        tpu_err_text.contains("TPU")
            && tpu_err_text.contains("E")
            && tpu_err_text.contains("nu")
            && tpu_err_text.contains("yield_xy")
            && tpu_err_text.contains("yield_z"),
        "MCP TPU error must name TPU and list E/nu/yield_xy/yield_z, got: {tpu_err_text}"
    );

    // 6d. MCP fea_run succeeds on TPU handoff when explicit custom [material] override is supplied.
    let inline_tpu_override = r#"
name = "mcp_tpu_custom"
print_handoff = "mcp_tpu_handoff.json"
[material]
name = "tpu_small_strain_screen"
E = 26.0e6
nu = 0.45
rho = 1210.0
yield_xy = 8.0e6
yield_z = 6.0e6
[bc.bed]
selector = "min_z"
fixed = true
[bc.top]
selector = "max_z"
force = [0.0, 0.0, 20.0]
"#;
    let mcp_run_tpu_ok = send_mcp_and_recv(
        &mut fea_in,
        &mut fea_out,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "fea_run",
                "arguments": { "case": inline_tpu_override }
            }
        }),
    );
    assert_eq!(
        mcp_run_tpu_ok["result"]["isError"], false,
        "fea_run custom TPU override failed: {mcp_run_tpu_ok}"
    );
    let tpu_ok_text = mcp_run_tpu_ok["result"]["content"][0]["text"]
        .as_str()
        .expect("tpu ok text");
    assert!(
        tpu_ok_text.contains("tpu_small_strain_screen")
            && tpu_ok_text.contains("SF_xy=")
            && tpu_ok_text.contains("SF_z="),
        "unexpected custom TPU override summary: {tpu_ok_text}"
    );

    // 6e. MCP fea_run fails fast on unknown schema version.
    let bad_schema = print_dir.join("bad_v2_handoff.json");
    std::fs::write(&bad_schema, r#"{"schema":"forma.print-handoff.v2"}"#).expect("write v2");
    let mcp_bad_schema = send_mcp_and_recv(
        &mut fea_in,
        &mut fea_out,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "fea_run",
                "arguments": {
                    "case": "name=\"bad\"\nprint_handoff=\"bad_v2_handoff.json\"\n[bc.bed]\nselector=\"min_z\"\nfixed=true\n"
                }
            }
        }),
    );
    assert_eq!(mcp_bad_schema["result"]["isError"], true);
    let bad_schema_text = mcp_bad_schema["result"]["content"][0]["text"]
        .as_str()
        .expect("bad schema text");
    assert!(bad_schema_text.contains("forma.print-handoff.v2"));

    drop(fea_in);
    let fea_status = fea_child.wait().expect("wait forma-fea --mcp");
    assert!(fea_status.success());
}

#[test]
fn spec_fea_documents_print_handoff_within_strict_byte_and_mcp_token_budgets() {
    assert!(
        SPEC_FEA.contains("print_handoff"),
        "SPEC_FEA must document print_handoff syntax for zero-shot agents"
    );
    assert!(
        SPEC_FEA.len() <= 1_680,
        "SPEC_FEA exceeded 1,680-byte ceiling: {} bytes",
        SPEC_FEA.len()
    );
    let compact = serde_json::to_string(&tools_list_json()).expect("compact mcp tools json");
    assert!(
        compact.len() <= 1_140 && compact.len().div_ceil(3) <= 380,
        "forma-fea MCP tools_list_json exceeded hard 1,140-byte / 380-token ceiling: {} bytes (~{} est tokens)",
        compact.len(),
        compact.len().div_ceil(3)
    );
}

#[test]
fn print_handoff_verifies_mesh_extent_against_size_mm_and_rejects_rescaled_or_stale_mesh() {
    let tmp = TempDirGuard::new("mesh_extent_check");

    // 1. 1000x metre-vs-mm rescaled STL (0.06 x 0.012 x 0.008 instead of 60 x 12 x 8 mm)
    let mut metre_box = make_box(0.06, 0.012, 0.008, 1);
    metre_box.translate(Vec3::new(0.03, 0.006, 0.004));
    let rescaled_stl = tmp.join("rescaled_m.stl");
    std::fs::write(&rescaled_stl, export_mesh_bytes(&metre_box, "stl").expect("stl"))
        .expect("write rescaled stl");
    let rescaled_manifest = tmp.join("handoff_rescaled.json");
    write_handoff_manifest(&rescaled_manifest, "rescaled_m.stl", "PLA", "bambu_p1s", "z");

    let rescaled_case = tmp.join("case_rescaled.toml");
    std::fs::write(
        &rescaled_case,
        r#"
name = "rescaled_stl"
print_handoff = "handoff_rescaled.json"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write rescaled case");

    let spec = CaseSpec::from_file(&rescaled_case).expect("parse case with rescaled stl");
    let err = bind_case_surface(&spec, rescaled_case.parent())
        .expect_err("1000x rescaled STL must fail print_handoff size_mm verification");
    let msg = err.to_string();
    assert!(
        msg.contains("size_mm") && msg.contains("60.000"),
        "expected actionable size_mm mismatch diagnostic, got: {msg}"
    );

    // 2. Stale/replaced STL with mismatched dimensions (80 x 12 x 8 instead of 60 x 12 x 8 mm)
    let mut stale_box = make_box(80.0, 12.0, 8.0, 1);
    stale_box.translate(Vec3::new(40.0, 6.0, 4.0));
    let stale_stl = tmp.join("stale.stl");
    std::fs::write(&stale_stl, export_mesh_bytes(&stale_box, "stl").expect("stl"))
        .expect("write stale stl");
    let stale_manifest = tmp.join("handoff_stale.json");
    write_handoff_manifest(&stale_manifest, "stale.stl", "PLA", "bambu_p1s", "z");
    let stale_case = tmp.join("case_stale.toml");
    std::fs::write(
        &stale_case,
        r#"
name = "stale_stl"
print_handoff = "handoff_stale.json"
[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write stale case");
    let stale_spec = CaseSpec::from_file(&stale_case).expect("parse stale case");
    let stale_err = bind_case_surface(&stale_spec, stale_case.parent())
        .expect_err("stale replaced STL must fail print_handoff size_mm verification");
    assert!(
        stale_err.to_string().contains("size_mm") && stale_err.to_string().contains("80.000"),
        "expected stale mesh extent mismatch diagnostic, got: {stale_err}"
    );
}

#[test]
fn partial_material_override_inherits_mapped_fdm_preset_and_rejects_unmapped_tpu() {
    let tmp = TempDirGuard::new("partial_material_override");
    let mesh_path = tmp.join("oriented.stl");
    write_test_box_mesh(&mesh_path, "stl");

    let pla_manifest = tmp.join("handoff_PLA.json");
    write_handoff_manifest(&pla_manifest, "oriented.stl", "PLA", "bambu_p1s", "z");
    let petg_manifest = tmp.join("handoff_PETG.json");
    write_handoff_manifest(&petg_manifest, "oriented.stl", "PETG", "bambu_p1s", "z");
    let tpu_manifest = tmp.join("handoff_TPU.json");
    write_handoff_manifest(&tpu_manifest, "oriented.stl", "TPU", "bambu_p1s", "z");

    let pla_base = forma_fea::case_spec::MaterialSpec::from_preset("pla_fdm").expect("pla_fdm");
    let petg_base = forma_fea::case_spec::MaterialSpec::from_preset("petg_fdm").expect("petg_fdm");

    // 1. Overriding E alone on PLA handoff succeeds and inherits remaining PLA properties.
    let pla_e_case = tmp.join("case_pla_e_only.toml");
    std::fs::write(
        &pla_e_case,
        r#"
name = "pla_e_only"
print_handoff = "handoff_PLA.json"

[material]
E = 2.5e9

[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write pla_e_only");
    let spec_pla = CaseSpec::from_file(&pla_e_case)
        .expect("overriding E alone on mapped PLA handoff must succeed");
    assert!((spec_pla.material.youngs_modulus - 2.5e9).abs() < 1.0);
    assert!((spec_pla.material.poissons_ratio - pla_base.poissons_ratio).abs() < 1e-12);
    assert!((spec_pla.material.density - pla_base.density).abs() < 1e-12);
    assert!((spec_pla.material.yield_strength_xy - pla_base.yield_strength_xy).abs() < 1e-6);
    assert_eq!(spec_pla.material.yield_strength_z, pla_base.yield_strength_z);
    assert!(spec_pla.material.is_fdm);
    assert_eq!(spec_pla.material.print_axis, PrintAxis::Z);

    // 2. Overriding a mixed subset (nu, yield_xy, k, print_axis) on PETG handoff inherits remaining PETG fields.
    let petg_subset_case = tmp.join("case_petg_subset.toml");
    std::fs::write(
        &petg_subset_case,
        r#"
name = "petg_subset"
print_handoff = "handoff_PETG.json"

[material]
nu = 0.36
yield_xy = 42.0e6
k = 0.25
print_axis = "x"

[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write petg_subset");
    let spec_petg = CaseSpec::from_file(&petg_subset_case)
        .expect("overriding subset of fields on mapped PETG handoff must succeed");
    assert!((spec_petg.material.youngs_modulus - petg_base.youngs_modulus).abs() < 1.0);
    assert!((spec_petg.material.poissons_ratio - 0.36).abs() < 1e-12);
    assert!((spec_petg.material.density - petg_base.density).abs() < 1e-12);
    assert!((spec_petg.material.yield_strength_xy - 42.0e6).abs() < 1e-6);
    assert_eq!(spec_petg.material.yield_strength_z, petg_base.yield_strength_z);
    assert!((spec_petg.material.thermal_conductivity - 0.25).abs() < 1e-12);
    assert_eq!(spec_petg.material.print_axis, PrintAxis::X);

    // 3. Overriding E alone on unsupported TPU handoff MUST still fail loudly!
    let tpu_e_case = tmp.join("case_tpu_e_only.toml");
    std::fs::write(
        &tpu_e_case,
        r#"
name = "tpu_e_only"
print_handoff = "handoff_TPU.json"

[material]
E = 26.0e6

[bc.bed]
selector = "min_z"
fixed = true
"#,
    )
    .expect("write tpu_e_only");
    let err = CaseSpec::from_file(&tpu_e_case)
        .expect_err("overriding E alone on unsupported TPU handoff must still fail");
    let msg = err.to_string();
    assert!(
        msg.contains("TPU") && msg.contains("E") && msg.contains("nu") && msg.contains("yield_xy"),
        "expected actionable TPU missing-property error, got: {msg}"
    );
}

#[test]
fn inline_print_handoff_map_validates_schema_units_axis_mesh_existence_and_extension() {
    let tmp = TempDirGuard::new("inline_handoff_validation");
    let mesh_path = tmp.join("oriented.stl");
    write_test_box_mesh(&mesh_path, "stl");
    let bad_3mf = tmp.join("part.3mf");
    std::fs::write(&bad_3mf, b"PK\x03\x04dummy").expect("write dummy 3mf");

    // 1. Bad schema version in inline print_handoff map must fail fast.
    let bad_schema = json!({
        "name": "inline_bad_schema",
        "print_handoff": {
            "schema": "forma.print-handoff.v2",
            "manifest_path": "",
            "mesh_path": mesh_path.to_str().expect("utf8"),
            "units": "mm",
            "print_axis": "z",
            "printer_id": "bambu_p1s",
            "material_id": "PLA"
        },
        "bc": {
            "bed": { "selector": "min_z", "fixed": true }
        }
    })
    .to_string();
    let err = CaseSpec::from_json_str(&bad_schema)
        .expect_err("inline print_handoff with bad schema must fail fast");
    assert!(
        err.to_string().contains("forma.print-handoff.v2")
            && err.to_string().contains("forma.print-handoff.v1"),
        "expected schema mismatch error, got: {err}"
    );

    // 2. Missing mesh file in inline print_handoff map must fail fast.
    let missing_mesh = json!({
        "name": "inline_missing_mesh",
        "print_handoff": {
            "schema": "forma.print-handoff.v1",
            "manifest_path": "",
            "mesh_path": tmp.join("does_not_exist.stl").to_str().expect("utf8"),
            "units": "mm",
            "print_axis": "z",
            "printer_id": "bambu_p1s",
            "material_id": "PLA"
        },
        "bc": {
            "bed": { "selector": "min_z", "fixed": true }
        }
    })
    .to_string();
    let err = CaseSpec::from_json_str(&missing_mesh)
        .expect_err("inline print_handoff with missing mesh must fail fast");
    assert!(
        err.to_string().contains("does_not_exist.stl"),
        "expected missing mesh file error, got: {err}"
    );

    // 3. Unsupported mesh extension (.3mf) in inline print_handoff map must fail fast.
    let bad_ext = json!({
        "name": "inline_bad_ext",
        "print_handoff": {
            "schema": "forma.print-handoff.v1",
            "manifest_path": "",
            "mesh_path": bad_3mf.to_str().expect("utf8"),
            "units": "mm",
            "print_axis": "z",
            "printer_id": "bambu_p1s",
            "material_id": "PLA"
        },
        "bc": {
            "bed": { "selector": "min_z", "fixed": true }
        }
    })
    .to_string();
    let err = CaseSpec::from_json_str(&bad_ext)
        .expect_err("inline print_handoff with .3mf mesh must fail fast");
    assert!(
        err.to_string().contains(".3mf") && err.to_string().contains(".stl"),
        "expected unsupported mesh extension error, got: {err}"
    );

    // 4. Invalid print_axis in inline print_handoff map must fail fast.
    let bad_axis = json!({
        "name": "inline_bad_axis",
        "print_handoff": {
            "schema": "forma.print-handoff.v1",
            "manifest_path": "",
            "mesh_path": mesh_path.to_str().expect("utf8"),
            "units": "mm",
            "print_axis": "diagonal",
            "printer_id": "bambu_p1s",
            "material_id": "PLA"
        },
        "bc": {
            "bed": { "selector": "min_z", "fixed": true }
        }
    })
    .to_string();
    let _ = CaseSpec::from_json_str(&bad_axis)
        .expect_err("inline print_handoff with invalid print_axis must fail fast");

    // 5. Valid inline print_handoff map succeeds cleanly.
    let valid_inline = json!({
        "name": "inline_valid",
        "print_handoff": {
            "schema": "forma.print-handoff.v1",
            "manifest_path": "",
            "mesh_path": mesh_path.to_str().expect("utf8"),
            "units": "mm",
            "print_axis": "z",
            "printer_id": "bambu_p1s",
            "material_id": "PLA",
            "size_mm": [60.0, 12.0, 8.0]
        },
        "bc": {
            "bed": { "selector": "min_z", "fixed": true }
        }
    })
    .to_string();
    let spec = CaseSpec::from_json_str(&valid_inline)
        .expect("valid inline print_handoff map must succeed");
    assert_eq!(spec.unit, LengthUnit::Millimeter);
    assert_eq!(spec.material.name, "pla_fdm");
    let surf = bind_case_surface(&spec, None).expect("valid inline handoff binds cleanly");
    assert_eq!(surf.source_unit, LengthUnit::Millimeter);
}
