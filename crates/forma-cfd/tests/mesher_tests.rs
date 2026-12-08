use forma_cfd::mesher::{
    build_fallback_bundle, evaluate_mesh_quality, generate_volume_mesh, mesh_structured_duct,
    mesh_structured_pipe, mesh_unstructured_tet, subdivide_long_edges, MeshOutcome,
    MeshQualityGate, MesherKind,
};
use forma_cfd::{
    bind_case_geometry, BoundGeometry, CaseSpec, CellKind, MeshConfig, MeshStrategy, PatchKind,
};
use forma_core::import::read_stl_bytes;
use forma_core::invariants::MeshInvariants;

fn bind_toml(toml: &str) -> BoundGeometry {
    let spec = CaseSpec::from_toml_str(toml).expect("valid CaseSpec");
    bind_case_geometry(&spec, None).expect("bind geometry")
}

fn pipe_case_toml(axis: &str, min_sel: &str, max_sel: &str) -> String {
    format!(
        r#"
name = "pipe_{axis}"

[geometry]
script = '''
pipe = cyl(0.05, 1.0, segs=32, axis="{axis}")
  | tag("inlet", faces="{min_sel}")
  | tag("outlet", faces="{max_sel}")
'''

[fluid]
density = 998.2
viscosity = 1.002e-3

[[patches]]
name = "inlet"
kind = "inlet"
velocity_magnitude = 0.05

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0
"#
    )
}

fn max_surface_edge_len(bound: &BoundGeometry) -> f64 {
    let mut max_len = 0.0_f64;
    for f in &bound.mesh.faces {
        let k = f.verts.len();
        for i in 0..k {
            let a = bound.mesh.verts[f.verts[i]];
            let b = bound.mesh.verts[f.verts[(i + 1) % k]];
            max_len = max_len.max((b - a).len());
        }
    }
    max_len
}

#[test]
fn subdivide_long_edges_splits_high_aspect_ratio_pipe_watertight_with_exact_patches() {
    let bound = bind_toml(&pipe_case_toml("x", "min_x", "max_x"));
    // Un-subdivided L/D=10 pipe has 1.0 m long lateral edges (~102:1 aspect ratio).
    assert!(max_surface_edge_len(&bound) > 0.99);

    let target_h = 0.03;
    let sub = subdivide_long_edges(&bound, target_h).expect("subdivide pipe");

    // All faces are triangles and every edge is within target spacing.
    assert!(sub.mesh.faces.iter().all(|f| f.verts.len() == 3));
    let sub_max_edge = max_surface_edge_len(&sub);
    assert!(
        sub_max_edge <= target_h * 1.05,
        "expected max edge <= {:.4}, got {:.4}",
        target_h * 1.05,
        sub_max_edge
    );

    // Must stay strictly watertight and manifold.
    let inv = MeshInvariants::compute(&sub.mesh);
    assert!(
        inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
        "subdivided pipe not watertight: {inv:?}"
    );

    // Volume and total surface area must be conserved.
    let vol_err = (sub.volume_m3 - bound.volume_m3).abs() / bound.volume_m3;
    assert!(vol_err < 1e-6, "volume drift {vol_err:.3e}");
    let area_err = (sub.total_surface_area_m2 - bound.total_surface_area_m2).abs()
        / bound.total_surface_area_m2;
    assert!(area_err < 1e-6, "total area drift {area_err:.3e}");

    // 100% of Boundary Patches and per-face tags preserved.
    assert_eq!(sub.patches.len(), bound.patches.len());
    assert_eq!(sub.face_patch.len(), sub.mesh.faces.len());
    for (orig, after) in bound.patches.iter().zip(&sub.patches) {
        assert_eq!(orig.name, after.name);
        assert_eq!(orig.kind, after.kind);
        let p_err = (after.area_m2 - orig.area_m2).abs() / orig.area_m2;
        assert!(
            p_err < 1e-6,
            "patch '{}' area drift {p_err:.3e}",
            orig.name
        );
        assert!(!after.face_indices.is_empty());
        for &fi in &after.face_indices {
            assert!(
                sub.mesh.faces[fi].has_tag(&after.name),
                "face {fi} lost patch tag '{}'",
                after.name
            );
        }
    }

    // Invalid target_edge_len must be rejected.
    assert!(subdivide_long_edges(&bound, 0.0).is_err());
    assert!(subdivide_long_edges(&bound, -0.01).is_err());
    assert!(subdivide_long_edges(&bound, f64::NAN).is_err());
}

fn heated_duct_toml() -> &'static str {
    r#"
name = "heated_duct_mm"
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
"#
}

#[test]
fn structured_duct_generates_orthogonal_hex_mesh_with_exact_volume_and_patches() {
    let bound = bind_toml(heated_duct_toml());
    let cfg = MeshConfig {
        divisions: Some([20, 4, 5]),
        ..MeshConfig::default()
    };

    let vm = mesh_structured_duct(&bound, &cfg).expect("mesh structured duct");
    let report = vm.validate().expect("validate structured duct");

    assert_eq!(vm.n_cells, 400);
    assert!(vm.cell_kinds.iter().all(|&k| k == CellKind::Hex));
    assert!(report.min_cell_volume > 0.0);
    assert!(
        report.max_non_orthogonality_deg < 1e-6,
        "expected orthogonal duct, got {} deg",
        report.max_non_orthogonality_deg
    );
    assert!(report.max_cell_divergence_ratio < 1e-12);

    // Exact 1.0 * 0.1 * 0.1 = 0.01 m^3 volume
    let vol_err = (report.total_volume - 0.01).abs() / 0.01;
    assert!(vol_err < 1e-9, "volume error {vol_err:.3e}");

    // Exact patch areas on all 4 patches
    assert_eq!(vm.patches.len(), 4);
    let check_patch = |name: &str, kind: PatchKind, expected_area: f64| {
        let (_, p) = vm.find_patch(name).expect("patch present");
        assert_eq!(p.kind, kind);
        assert!(p.n_faces > 0);
        let err = (p.area - expected_area).abs() / expected_area;
        assert!(
            err < 1e-9,
            "patch '{name}' area {} != expected {expected_area}",
            p.area
        );
    };
    check_patch("inlet", PatchKind::Inlet, 0.01);
    check_patch("outlet", PatchKind::Outlet, 0.01);
    check_patch("heater", PatchKind::Wall, 0.10);
    check_patch("wall", PatchKind::Wall, 0.30);

    // Non-box geometry (circular pipe) must be rejected by mesh_structured_duct
    let pipe = bind_toml(&pipe_case_toml("x", "min_x", "max_x"));
    assert!(mesh_structured_duct(&pipe, &cfg).is_err());
}

#[test]
fn structured_pipe_ogrid_generates_low_non_ortho_hex_mesh_across_all_axes() {
    let cfg = MeshConfig {
        radial_divisions: Some(4),
        circumferential_divisions: Some(24),
        axial_divisions: Some(16),
        ..MeshConfig::default()
    };

    for (axis, min_sel, max_sel) in [
        ("x", "min_x", "max_x"),
        ("y", "min_y", "max_y"),
        ("z", "min_z", "max_z"),
    ] {
        let bound = bind_toml(&pipe_case_toml(axis, min_sel, max_sel));
        let vm = mesh_structured_pipe(&bound, &cfg).expect("mesh structured pipe");
        let report = vm.validate().expect("validate pipe O-grid");

        // 5-block O-grid: n_c = 6 (24/4), n_r = 4 -> 36 + 4*6*4 = 132 quads * 16 axial = 2112 hexes
        assert_eq!(vm.n_cells, 2112, "unexpected cell count on axis {axis}");
        assert!(vm.cell_kinds.iter().all(|&k| k == CellKind::Hex));
        assert!(report.min_cell_volume > 0.0);
        assert!(
            report.max_non_orthogonality_deg < 20.0,
            "axis {axis} max non-orthogonality {:.2} deg >= 20 deg",
            report.max_non_orthogonality_deg
        );
        assert!(report.max_cell_divergence_ratio < 1e-12);

        let vol_err_pct = 100.0 * (report.total_volume - bound.volume_m3).abs() / bound.volume_m3;
        assert!(
            vol_err_pct < 1.0,
            "axis {axis} volume error {vol_err_pct:.3}% >= 1%"
        );

        assert_eq!(vm.patches.len(), 3);
        for bp in &bound.patches {
            let (_, mp) = vm.find_patch(&bp.name).expect("patch present in pipe mesh");
            assert_eq!(mp.kind, bp.kind);
            assert!(mp.n_faces > 0);
            let err_pct = 100.0 * (mp.area - bp.area_m2).abs() / bp.area_m2;
            assert!(
                err_pct < 1.0,
                "axis {axis} patch '{}' area error {err_pct:.3}% >= 1%",
                bp.name
            );
        }
    }

    // Rectangular box must be rejected by mesh_structured_pipe
    let duct = bind_toml(heated_duct_toml());
    assert!(mesh_structured_pipe(&duct, &cfg).is_err());
}

fn boolean_t_junction_toml() -> &'static str {
    r#"
name = "boolean_tee"

[geometry]
script = '''
main_run = cyl(0.05, 0.45, segs=20, axis="x")
branch = cyl(0.04, 0.25, segs=20, axis="y") | move(0, 0.125, 0)
tee = main_run | add(branch)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("branch_out", faces="max_y")
'''

[fluid]
density = 998.2
viscosity = 1.002e-3

[[patches]]
name = "inlet"
kind = "inlet"
velocity_magnitude = 0.05

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "branch_out"
kind = "outlet"
pressure = 0.0
"#
}

#[test]
fn unstructured_tet_meshes_duct_pipe_and_boolean_t_junction_validly() {
    // 1. Heated rectangular duct
    let duct = bind_toml(heated_duct_toml());
    let duct_cfg = MeshConfig {
        target_edge_length: Some(0.06),
        ..MeshConfig::default()
    };
    let duct_vm = mesh_unstructured_tet(&duct, &duct_cfg).expect("tet mesh duct");
    let duct_rep = duct_vm.validate().expect("validate tet duct");
    assert!(duct_vm.n_cells > 50);
    assert!(duct_vm.cell_kinds.iter().all(|&k| k == CellKind::Tet));
    assert!(duct_rep.min_cell_volume > 0.0);
    assert!(duct_rep.max_cell_divergence_ratio < 1e-6);
    let duct_vol_err_pct = 100.0 * (duct_rep.total_volume - duct.volume_m3).abs() / duct.volume_m3;
    assert!(
        duct_vol_err_pct < 2.0,
        "tet duct volume error {duct_vol_err_pct:.2}%"
    );
    assert_eq!(duct_vm.patches.len(), 4);
    for bp in &duct.patches {
        let (_, mp) = duct_vm.find_patch(&bp.name).expect("duct patch present");
        let err_pct = 100.0 * (mp.area - bp.area_m2).abs() / bp.area_m2;
        assert!(
            err_pct < 2.0,
            "tet duct patch '{}' area error {err_pct:.2}%",
            bp.name
        );
    }

    // 2. High-aspect-ratio L/D = 10 pipe (relies on automatic pre-subdivision)
    let pipe = bind_toml(&pipe_case_toml("x", "min_x", "max_x"));
    let pipe_cfg = MeshConfig {
        target_edge_length: Some(0.045),
        ..MeshConfig::default()
    };
    let pipe_vm = mesh_unstructured_tet(&pipe, &pipe_cfg).expect("tet mesh pipe");
    let pipe_rep = pipe_vm.validate().expect("validate tet pipe");
    assert!(pipe_vm.n_cells > 100);
    assert!(pipe_vm.cell_kinds.iter().all(|&k| k == CellKind::Tet));
    let pipe_vol_err_pct = 100.0 * (pipe_rep.total_volume - pipe.volume_m3).abs() / pipe.volume_m3;
    assert!(
        pipe_vol_err_pct < 5.0,
        "tet pipe volume error {pipe_vol_err_pct:.2}% (expected < 5% after pre-subdivision)"
    );
    assert_eq!(pipe_vm.patches.len(), 3);
    for bp in &pipe.patches {
        let (_, mp) = pipe_vm.find_patch(&bp.name).expect("pipe patch present");
        assert!(mp.n_faces > 0, "pipe patch '{}' has 0 faces", bp.name);
        let err_pct = 100.0 * (mp.area - bp.area_m2).abs() / bp.area_m2;
        assert!(
            err_pct < 5.0,
            "tet pipe patch '{}' area error {err_pct:.2}%",
            bp.name
        );
    }

    // 3. Non-convex boolean T-junction
    let tee = bind_toml(boolean_t_junction_toml());
    let tee_cfg = MeshConfig {
        target_edge_length: Some(0.03),
        ..MeshConfig::default()
    };
    let tee_vm = mesh_unstructured_tet(&tee, &tee_cfg).expect("tet mesh T-junction");
    let tee_rep = tee_vm.validate().expect("validate tet T-junction");
    assert!(tee_vm.n_cells > 100);
    assert!(tee_vm.cell_kinds.iter().all(|&k| k == CellKind::Tet));
    assert!(tee_rep.min_cell_volume > 0.0);
    assert!(tee_rep.max_cell_divergence_ratio < 1e-6);
    let tee_vol_err_pct = 100.0 * (tee_rep.total_volume - tee.volume_m3).abs() / tee.volume_m3;
    assert!(
        tee_vol_err_pct < 5.0,
        "tet T-junction volume error {tee_vol_err_pct:.2}%"
    );
    assert_eq!(tee_vm.patches.len(), 4);
    for bp in &tee.patches {
        let (_, mp) = tee_vm.find_patch(&bp.name).expect("tee patch present");
        assert!(mp.n_faces > 0, "tee patch '{}' has 0 faces", bp.name);
        let err_pct = 100.0 * (mp.area - bp.area_m2).abs() / bp.area_m2;
        assert!(
            err_pct < 6.0,
            "tet T-junction patch '{}' area error {err_pct:.2}%",
            bp.name
        );
    }
}

#[test]
fn quality_report_metrics_gate_checks_and_fallback_bundle_generation() {
    let pipe = bind_toml(&pipe_case_toml("x", "min_x", "max_x"));
    let cfg = MeshConfig {
        radial_divisions: Some(4),
        circumferential_divisions: Some(24),
        axial_divisions: Some(12),
        ..MeshConfig::default()
    };
    let vm = mesh_structured_pipe(&pipe, &cfg).expect("mesh pipe");

    // Default gate should pass cleanly on the O-grid pipe.
    let default_gate = MeshQualityGate::from_config(&cfg);
    let q = evaluate_mesh_quality(&vm, &pipe, &default_gate).expect("evaluate quality");
    assert!(q.passed_gate, "unexpected violations: {:?}", q.gate_violations);
    assert!(q.gate_violations.is_empty());
    assert_eq!(q.n_cells, vm.n_cells);
    assert_eq!(q.n_internal_faces, vm.n_internal_faces());
    assert_eq!(q.n_boundary_faces, vm.n_boundary_faces());
    assert!(q.min_cell_volume_m3 > 0.0 && q.max_cell_volume_m3 >= q.min_cell_volume_m3);
    assert!(q.mean_non_orthogonality_deg <= q.max_non_orthogonality_deg);
    assert!(q.max_non_orthogonality_deg < 20.0);
    assert_eq!(q.non_ortho_over_70_count, 0);
    assert!(q.max_skewness < 1.0);
    assert!(q.max_patch_area_error_pct < 1.0);
    assert!(q.volume_error_pct < 1.0);
    assert_eq!(q.patch_reports.len(), 3);

    // Impossibly strict non-orthogonality gate trips cleanly with explicit violations.
    let strict_gate = MeshQualityGate {
        max_non_orthogonality_deg: 0.5,
        ..default_gate
    };
    let q_strict = evaluate_mesh_quality(&vm, &pipe, &strict_gate).expect("evaluate strict gate");
    assert!(!q_strict.passed_gate);
    assert!(
        q_strict
            .gate_violations
            .iter()
            .any(|v| v.contains("non-orthogonality")),
        "expected non-orthogonality violation, got {:?}",
        q_strict.gate_violations
    );

    // Build fallback bundle on the non-convex T-junction and verify all 3 artifacts.
    let tee = bind_toml(boolean_t_junction_toml());
    let bundle = build_fallback_bundle(&tee, &cfg, "strict non-orthogonality limit exceeded")
        .expect("build fallback bundle");

    // 1. Multi-solid ASCII STL must contain all 4 patches and re-import watertight.
    let stl_str = std::str::from_utf8(&bundle.stl_bytes).expect("utf-8 STL");
    for patch_name in ["inlet", "outlet", "branch_out", "wall"] {
        assert!(
            stl_str.contains(&format!("solid {patch_name}")),
            "fallback STL missing solid '{patch_name}'"
        );
    }
    let reimported = read_stl_bytes(&bundle.stl_bytes).expect("reimport fallback STL");
    let inv = MeshInvariants::compute(&reimported);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);

    // 2. OpenFOAM snappyHexMeshDict must carry FoamFile header, all patches, and locationInMesh.
    assert!(bundle.snappy_hex_mesh_dict.contains("FoamFile"));
    assert!(bundle.snappy_hex_mesh_dict.contains("snappyHexMeshDict"));
    assert!(bundle.snappy_hex_mesh_dict.contains("locationInMesh"));
    for patch_name in ["inlet", "outlet", "branch_out", "wall"] {
        assert!(
            bundle.snappy_hex_mesh_dict.contains(patch_name),
            "snappyHexMeshDict missing patch '{patch_name}'"
        );
    }

    // 3. Fluent Meshing .jou journal must import domain.stl and reference every patch.
    assert!(bundle.fluent_meshing_journal.contains("domain.stl"));
    assert!(bundle.fluent_meshing_journal.contains("velocity-inlet"));
    assert!(bundle.fluent_meshing_journal.contains("pressure-outlet"));
    for patch_name in ["inlet", "outlet", "branch_out", "wall"] {
        assert!(
            bundle.fluent_meshing_journal.contains(patch_name),
            "Fluent .jou missing patch '{patch_name}'"
        );
    }

    // 4. Persisting bundle to disk writes all 3 expected files cleanly.
    let tmp_dir = std::env::temp_dir().join(format!(
        "forma_cfd_fallback_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let written = bundle.write_to_dir(&tmp_dir).expect("write fallback bundle");
    assert_eq!(written.len(), 3);
    for p in &written {
        assert!(p.exists(), "expected file {} to exist", p.display());
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn generate_volume_mesh_auto_dispatches_and_falls_back_when_gate_or_strategy_fails() {
    let default_cfg = MeshConfig::default();

    // 1. Auto on box -> StructuredDuct, Ready
    let duct = bind_toml(heated_duct_toml());
    match generate_volume_mesh(&duct, &default_cfg).expect("auto duct") {
        MeshOutcome::Ready {
            mesh,
            quality,
            mesher_kind,
        } => {
            assert_eq!(mesher_kind, MesherKind::StructuredDuct);
            assert!(quality.passed_gate);
            assert!(quality.max_non_orthogonality_deg < 1e-6);
            assert!(mesh.cell_kinds.iter().all(|&k| k == CellKind::Hex));
        }
        MeshOutcome::Fallback { reason, .. } => panic!("expected Ready duct, got Fallback: {reason}"),
    }

    // 2. Auto on circular straight pipe -> StructuredPipeOGrid, Ready
    let pipe = bind_toml(&pipe_case_toml("x", "min_x", "max_x"));
    match generate_volume_mesh(&pipe, &default_cfg).expect("auto pipe") {
        MeshOutcome::Ready {
            mesh,
            quality,
            mesher_kind,
        } => {
            assert_eq!(mesher_kind, MesherKind::StructuredPipeOGrid);
            assert!(quality.passed_gate);
            assert!(quality.max_non_orthogonality_deg < 20.0);
            assert!(quality.max_patch_area_error_pct < 1.0);
            assert!(mesh.cell_kinds.iter().all(|&k| k == CellKind::Hex));
        }
        MeshOutcome::Fallback { reason, .. } => panic!("expected Ready pipe, got Fallback: {reason}"),
    }

    // 3. Auto on boolean T-junction -> UnstructuredTet, Ready
    let tee = bind_toml(boolean_t_junction_toml());
    let tee_cfg = MeshConfig {
        target_edge_length: Some(0.03),
        ..MeshConfig::default()
    };
    match generate_volume_mesh(&tee, &tee_cfg).expect("auto tee") {
        MeshOutcome::Ready {
            mesh,
            quality,
            mesher_kind,
        } => {
            assert_eq!(mesher_kind, MesherKind::UnstructuredTet);
            assert!(quality.passed_gate, "tee violations: {:?}", quality.gate_violations);
            assert!(mesh.cell_kinds.iter().all(|&k| k == CellKind::Tet));
        }
        MeshOutcome::Fallback {
            quality, reason, ..
        } => panic!(
            "expected Ready T-junction, got Fallback: {reason} (quality: {quality:?})"
        ),
    }

    // 4. Explicit Structured on non-canonical T-junction -> Fallback bundle
    let struct_cfg = MeshConfig {
        strategy: MeshStrategy::Structured,
        ..MeshConfig::default()
    };
    match generate_volume_mesh(&tee, &struct_cfg).expect("structured on tee") {
        MeshOutcome::Fallback {
            quality,
            reason,
            bundle,
        } => {
            assert!(quality.is_none());
            assert!(!reason.is_empty());
            assert!(!bundle.stl_bytes.is_empty());
            assert!(bundle.snappy_hex_mesh_dict.contains("branch_out"));
            assert!(bundle.fluent_meshing_journal.contains("branch_out"));
        }
        MeshOutcome::Ready { .. } => {
            panic!("expected Fallback when requesting Structured on boolean T-junction")
        }
    }

    // 5. Strict non-orthogonality gate on Tet trips -> Fallback with populated quality report
    let strict_tet_cfg = MeshConfig {
        strategy: MeshStrategy::Tet,
        target_edge_length: Some(0.06),
        max_non_orthogonality_deg: 2.0,
        ..MeshConfig::default()
    };
    match generate_volume_mesh(&duct, &strict_tet_cfg).expect("strict tet duct") {
        MeshOutcome::Fallback {
            quality,
            reason,
            bundle,
        } => {
            let q = quality.expect("quality report present on gate failure");
            assert!(!q.passed_gate);
            assert!(reason.contains("non-orthogonality"));
            assert!(bundle.snappy_hex_mesh_dict.contains("heater"));
            assert!(bundle.fluent_meshing_journal.contains("heater"));
        }
        MeshOutcome::Ready { .. } => panic!("expected strict quality gate to trip Fallback"),
    }

    // 6. Exceeding max_cells returns Fallback gracefully
    let tiny_budget_cfg = MeshConfig {
        strategy: MeshStrategy::Structured,
        divisions: Some([10, 10, 10]),
        max_cells: 50,
        ..MeshConfig::default()
    };
    match generate_volume_mesh(&duct, &tiny_budget_cfg).expect("budget exceeded") {
        MeshOutcome::Fallback {
            quality,
            reason,
            bundle,
        } => {
            assert!(quality.is_none());
            assert!(reason.contains("max_cells"));
            assert!(!bundle.stl_bytes.is_empty());
        }
        MeshOutcome::Ready { .. } => panic!("expected Fallback when max_cells exceeded"),
    }

    // 7. Invalid MeshConfig inputs fail fast with InvalidCaseSpec error (not Fallback)
    let bad_cfg = MeshConfig {
        max_cells: 0,
        ..MeshConfig::default()
    };
    assert!(generate_volume_mesh(&duct, &bad_cfg).is_err());

    let bad_angle_cfg = MeshConfig {
        max_non_orthogonality_deg: 95.0,
        ..MeshConfig::default()
    };
    assert!(generate_volume_mesh(&duct, &bad_angle_cfg).is_err());
}

#[test]
fn subdivide_and_auto_mesh_work_on_non_convex_elbow_and_boolean_tee() {
    // Verify surface pre-subdivision stays watertight & patch-exact on boolean CSG geometry.
    let tee = bind_toml(boolean_t_junction_toml());
    let sub_tee = subdivide_long_edges(&tee, 0.03).expect("subdivide boolean tee");
    let inv = MeshInvariants::compute(&sub_tee.mesh);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    assert!((sub_tee.volume_m3 - tee.volume_m3).abs() / tee.volume_m3 < 1e-6);
    for (orig, after) in tee.patches.iter().zip(&sub_tee.patches) {
        let err = (after.area_m2 - orig.area_m2).abs() / orig.area_m2;
        assert!(err < 1e-6, "tee patch '{}' area drift {err:.3e}", orig.name);
    }

    // 90-degree rectangular elbow (non-convex L-duct) routed through Auto -> UnstructuredTet.
    let elbow_toml = r#"
name = "l_elbow"

[geometry]
script = '''
leg1 = box(0.30, 0.10, 0.10)
leg2 = box(0.10, 0.25, 0.10) | move(0.10, 0.125, 0)
elbow = leg1 | add(leg2)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_y")
'''

[fluid]
density = 1.225
viscosity = 1.81e-5

[[patches]]
name = "inlet"
kind = "inlet"
velocity_magnitude = 0.5

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0
"#;
    let elbow = bind_toml(elbow_toml);
    let elbow_cfg = MeshConfig {
        target_edge_length: Some(0.04),
        ..MeshConfig::default()
    };
    match generate_volume_mesh(&elbow, &elbow_cfg).expect("auto elbow") {
        MeshOutcome::Ready {
            mesh,
            quality,
            mesher_kind,
        } => {
            assert_eq!(mesher_kind, MesherKind::UnstructuredTet);
            assert!(quality.passed_gate);
            assert_eq!(quality.non_ortho_over_70_count, 0);
            assert!(quality.volume_error_pct < 1.0);
            assert!(quality.max_patch_area_error_pct < 1.0);
            assert!(mesh.cell_kinds.iter().all(|&k| k == CellKind::Tet));

            // Determinism check: a second identical run produces bit-for-bit identical output.
            match generate_volume_mesh(&elbow, &elbow_cfg).expect("auto elbow repeat") {
                MeshOutcome::Ready {
                    mesh: mesh2,
                    quality: quality2,
                    ..
                } => {
                    assert_eq!(mesh, mesh2, "unstructured tet mesher must be deterministic");
                    assert_eq!(quality, quality2);
                }
                MeshOutcome::Fallback { reason, .. } => {
                    panic!("second deterministic run unexpectedly fell back: {reason}")
                }
            }
        }
        MeshOutcome::Fallback {
            quality, reason, ..
        } => panic!("expected Ready elbow, got Fallback: {reason} ({quality:?})"),
    }
}

#[test]
fn fallback_fluent_journal_executes_every_patch_boundary_and_distinguishes_pressure_inlet() {
    let pressure_inlet_toml = r#"
name = "fallback_pressure_inlet"

[geometry]
script = '''
duct = box(0.2, 0.05, 0.05)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
density = 1.225
viscosity = 1.81e-5

[[patches]]
name = "inlet"
kind = "inlet"
pressure = 15.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0
"#;
    let bound = bind_toml(pressure_inlet_toml);
    let cfg = MeshConfig::default();
    let bundle = build_fallback_bundle(&bound, &cfg, "unit test fallback")
        .expect("build fallback bundle");

    let jou = &bundle.fluent_meshing_journal;

    // Track Update Boundaries state transitions: a set_state overwritten before Execute() is lost!
    let mut pending_state: Option<&str> = None;
    let mut executed_states: Vec<&str> = Vec::new();
    for line in jou.lines() {
        if line.contains("TaskObject['Update Boundaries'].Arguments.set_state(") {
            assert!(
                pending_state.is_none(),
                "Update Boundaries set_state was overwritten before Execute(): prev={pending_state:?}, next={line}"
            );
            pending_state = Some(line);
        } else if line.contains("TaskObject['Update Boundaries'].Execute()") {
            if let Some(st) = pending_state.take() {
                executed_states.push(st);
            }
        }
    }
    assert!(
        pending_state.is_none(),
        "dangling Update Boundaries set_state without Execute()"
    );
    assert!(
        !executed_states.is_empty(),
        "expected at least one executed Update Boundaries state"
    );

    let applied = executed_states.join("\n");
    for patch_name in ["inlet", "outlet", "wall"] {
        assert!(
            applied.contains(&format!("'{patch_name}'")),
            "executed Update Boundaries missing patch '{patch_name}':\n{applied}"
        );
    }
    assert!(
        applied.contains("'pressure-inlet'"),
        "pressure-specified inlet must map to 'pressure-inlet' in fallback journal:\n{applied}"
    );
    assert!(
        applied.contains("'pressure-outlet'"),
        "outlet must map to 'pressure-outlet':\n{applied}"
    );
    assert!(
        applied.contains("'wall'"),
        "wall must map to 'wall':\n{applied}"
    );

    // Unified snappyHexMeshDict header should include standard location "system";
    assert!(bundle.snappy_hex_mesh_dict.contains("location    \"system\";"));
}
