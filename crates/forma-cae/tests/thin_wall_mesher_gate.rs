//! Phase 0 Thin-Wall & Bolted-Bracket Mesher Gate (ADR-0005 / Ticket #26).
//!
//! Stress-tests `forma_cae::mesher::tet` in `TetMeshMode::FeaSolid` across four
//! representative mechanical geometries, verifying volume & `Boundary Patch` area
//! conservation without sharp-edge leakage, sharp-corner & bolt-hole preservation,
//! positive signed Jacobian / quality metrics, and `ThroughThicknessReport` diagnostics.

use forma_cae::mesher::{
    diagnose_through_thickness, evaluate_tet_quality, generate_raw_tet_mesh, RawTetMesh,
    TetMeshConfig, TetMeshMode,
};
use forma_cae::patches::{bind_surface_patches, eval_geometry_source, BoundSurface, PatchQuery};
use forma_cae::schema::{GeometrySpec, LengthUnit, ScriptDialect};

fn build_surface(script: &str, queries: &[PatchQuery]) -> BoundSurface {
    let geom = GeometrySpec {
        script: Some(script.to_string()),
        script_file: None,
        stl_file: None,
        dialect: ScriptDialect::Pipe,
        part: None,
    };
    let (mesh, unit) =
        eval_geometry_source(&geom, LengthUnit::Meter, None).expect("eval Forma-Pipe geometry");
    bind_surface_patches(mesh, unit, queries, "free").expect("bind surface patches")
}

fn max_patch_area_rel_err(surface: &BoundSurface, mesh: &RawTetMesh) -> f64 {
    let qual = evaluate_tet_quality(mesh, surface.patches.len());
    surface
        .patches
        .iter()
        .enumerate()
        .map(|(pi, patch)| (qual.patch_areas_m2[pi] - patch.area_m2).abs() / patch.area_m2.max(1e-18))
        .fold(0.0_f64, f64::max)
}

fn assert_patch_areas_match(surface: &BoundSurface, mesh: &RawTetMesh, max_rel_err: f64) {
    let qual = evaluate_tet_quality(mesh, surface.patches.len());
    for (pi, patch) in surface.patches.iter().enumerate() {
        let mesh_area = qual.patch_areas_m2[pi];
        let ref_area = patch.area_m2;
        let rel_err = (mesh_area - ref_area).abs() / ref_area.max(1e-18);
        assert!(
            rel_err <= max_rel_err,
            "patch '{}' area mismatch: mesh={mesh_area:.6e} m^2 vs surface={ref_area:.6e} m^2 (rel_err={:.2}% > {:.2}%)",
            patch.name,
            rel_err * 100.0,
            max_rel_err * 100.0
        );
    }
}

fn assert_points_contain(mesh: &RawTetMesh, target: [f64; 3], tol_m: f64, label: &str) {
    let best = mesh
        .points
        .iter()
        .map(|p| {
            let dx = p[0] - target[0];
            let dy = p[1] - target[1];
            let dz = p[2] - target[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .fold(f64::INFINITY, f64::min);
    assert!(
        best <= tol_m,
        "missing sharp corner '{label}' at {target:?} (nearest mesh node distance = {best:.3e} m > {tol_m:.3e} m)"
    );
}

#[test]
fn gate_1_cantilever_beam_lh10_preserves_geometry_patches_and_through_thickness() {
    // 100 mm x 10 mm x 10 mm cantilever beam (L/H = 10).
    let script = r#"
units("mm")
beam = box(100, 10, 10)
  | tag("fixed", faces="min_x")
  | tag("tip_load", faces="max_x")
"#;
    let queries = vec![
        PatchQuery {
            name: "fixed".into(),
            tag: None,
            selector: None,
        },
        PatchQuery {
            name: "tip_load".into(),
            tag: None,
            selector: None,
        },
    ];
    let surf = build_surface(script, &queries);

    // 1. Default automatic FeaSolid sizing must achieve >= 2 elements through thickness.
    let cfg = TetMeshConfig {
        target_edge_length: None,
        max_cells: 60_000,
        mode: TetMeshMode::FeaSolid,
    };
    let raw = generate_raw_tet_mesh(&surf, &cfg).expect("generate FeaSolid cantilever tet mesh");
    let qual = evaluate_tet_quality(&raw, surf.patches.len());

    assert_eq!(qual.inverted_tets, 0, "must have zero inverted tets");
    assert!(qual.min_jacobian > 0.0, "min Jacobian must be positive");
    assert!(
        qual.min_quality_ratio >= 0.12,
        "cantilever min_quality_ratio too low: {:.4}",
        qual.min_quality_ratio
    );
    assert!(
        qual.min_dihedral_deg >= 8.0,
        "cantilever min_dihedral_deg too low: {:.2} deg",
        qual.min_dihedral_deg
    );

    let vol_err = (qual.volume_m3 - surf.volume_m3).abs() / surf.volume_m3;
    assert!(
        vol_err < 0.005,
        "cantilever volume error {:.3}% exceeds 0.5%",
        vol_err * 100.0
    );
    assert_patch_areas_match(&surf, &raw, 0.005);

    // All 8 sharp box corners must survive conditioning verbatim.
    for sx in [-0.050, 0.050] {
        for sy in [-0.005, 0.005] {
            for sz in [-0.005, 0.005] {
                assert_points_contain(&raw, [sx, sy, sz], 1e-6, "beam corner");
            }
        }
    }

    let tt = diagnose_through_thickness(&raw);
    println!(
        "GATE1 cantilever_beam: h={:.2}mm nodes={} tets={} vol_err={:.3}% max_patch_err={:.3}% min_q={:.3} mean_q={:.3} min_dih={:.1}deg tt_min={} tt_mean={:.2}",
        raw.target_edge_length_m * 1e3,
        qual.n_nodes,
        qual.n_tets,
        vol_err * 100.0,
        max_patch_area_rel_err(&surf, &raw) * 100.0,
        qual.min_quality_ratio,
        qual.mean_quality_ratio,
        qual.min_dihedral_deg,
        tt.min_elements_across_wall,
        tt.mean_elements_across_wall
    );
    assert!(
        tt.passed && tt.min_elements_across_wall >= 2 && tt.warning.is_none(),
        "default FeaSolid cantilever must have >= 2 elements through thickness: {tt:?}"
    );

    // 2. Deliberately coarse target_edge_length (> wall thickness 10 mm) must stay valid
    //    AND trigger the < 2 elements through-thickness diagnostic warning.
    let coarse_cfg = TetMeshConfig {
        target_edge_length: Some(0.016),
        max_cells: 60_000,
        mode: TetMeshMode::FeaSolid,
    };
    let coarse =
        generate_raw_tet_mesh(&surf, &coarse_cfg).expect("generate coarse cantilever tet mesh");
    let coarse_qual = evaluate_tet_quality(&coarse, surf.patches.len());
    assert_eq!(coarse_qual.inverted_tets, 0);
    assert!(
        (coarse_qual.volume_m3 - surf.volume_m3).abs() / surf.volume_m3 < 0.01,
        "coarse cantilever must preserve volume"
    );
    let coarse_tt = diagnose_through_thickness(&coarse);
    assert!(
        !coarse_tt.passed && coarse_tt.min_elements_across_wall < 2,
        "coarse cantilever must report < 2 elements across 10 mm wall: {coarse_tt:?}"
    );
    assert!(
        coarse_tt
            .warning
            .as_deref()
            .is_some_and(|w| w.contains("< 2")),
        "coarse cantilever must emit mandatory < 2 through-thickness warning: {coarse_tt:?}"
    );
}

#[test]
fn gate_2_tensile_plate_with_central_hole_preserves_bore_sharp_edges_and_thickness() {
    // 100 mm x 50 mm x 4 mm thin plate with central R=10 mm (D=20 mm) circular through-hole.
    let script = r#"
units("mm")
plate = box(100, 50, 4)
  | cut(cyl(10, 10, segs=32))
  | tag("fixed", faces="min_x")
  | tag("tension", faces="max_x")
"#;
    let queries = vec![
        PatchQuery {
            name: "fixed".into(),
            tag: None,
            selector: None,
        },
        PatchQuery {
            name: "tension".into(),
            tag: None,
            selector: None,
        },
        PatchQuery {
            name: "hole_bore".into(),
            tag: None,
            selector: Some("x>-11 & x<11 & y>-11 & y<11 & !min_z & !max_z".into()),
        },
    ];
    let surf = build_surface(script, &queries);

    let hole_patch_idx = surf
        .patches
        .iter()
        .position(|p| p.name == "hole_bore")
        .expect("hole_bore patch");
    let expected_bore_area = 32.0 * 2.0 * 0.010 * (std::f64::consts::PI / 32.0).sin() * 0.004;
    let bore_bind_err =
        (surf.patches[hole_patch_idx].area_m2 - expected_bore_area).abs() / expected_bore_area;
    assert!(
        bore_bind_err < 0.01,
        "hole_bore bound area error {:.2}%",
        bore_bind_err * 100.0
    );

    let cfg = TetMeshConfig {
        target_edge_length: None,
        max_cells: 80_000,
        mode: TetMeshMode::FeaSolid,
    };
    let raw = generate_raw_tet_mesh(&surf, &cfg).expect("generate FeaSolid tensile plate tet mesh");
    let qual = evaluate_tet_quality(&raw, surf.patches.len());

    assert_eq!(qual.inverted_tets, 0, "plate must have zero inverted tets");
    assert!(qual.min_jacobian > 0.0, "plate min Jacobian must be positive");
    assert!(
        qual.min_quality_ratio >= 0.08,
        "plate min_quality_ratio too low: {:.4}",
        qual.min_quality_ratio
    );
    assert!(
        qual.min_dihedral_deg >= 5.0,
        "plate min_dihedral_deg too low: {:.2} deg",
        qual.min_dihedral_deg
    );

    let vol_err = (qual.volume_m3 - surf.volume_m3).abs() / surf.volume_m3;
    assert!(
        vol_err < 0.01,
        "plate volume error {:.3}% exceeds 1.0%",
        vol_err * 100.0
    );
    assert_patch_areas_match(&surf, &raw, 0.015);

    // Zero bridging tets inside the open central hole (r < 9.5 mm).
    for &tet in &raw.tets {
        let cx = 0.25
            * (raw.points[tet[0]][0]
                + raw.points[tet[1]][0]
                + raw.points[tet[2]][0]
                + raw.points[tet[3]][0]);
        let cy = 0.25
            * (raw.points[tet[0]][1]
                + raw.points[tet[1]][1]
                + raw.points[tet[2]][1]
                + raw.points[tet[3]][1]);
        let r = cx.hypot(cy);
        assert!(
            r >= 0.0095,
            "bridging tetrahedron detected inside central circular hole at r={:.3} mm",
            r * 1e3
        );
    }

    // Every vertex on hole_bore boundary triangles must stay on the R=10 mm bore cylinder.
    for bt in &raw.boundary_tris {
        if bt.patch_idx == hole_patch_idx {
            for &vi in &bt.verts {
                let p = raw.points[vi];
                let r = p[0].hypot(p[1]);
                assert!(
                    (r - 0.010).abs() <= 2e-4,
                    "hole_bore vertex drifted off R=10 mm cylinder: r={:.3} mm",
                    r * 1e3
                );
            }
        }
    }

    // All 8 sharp outer plate corners must survive conditioning verbatim.
    for sx in [-0.050, 0.050] {
        for sy in [-0.025, 0.025] {
            for sz in [-0.002, 0.002] {
                assert_points_contain(&raw, [sx, sy, sz], 1e-6, "plate corner");
            }
        }
    }

    let tt = diagnose_through_thickness(&raw);
    println!(
        "GATE2 tensile_plate_hole: h={:.2}mm nodes={} tets={} vol_err={:.3}% max_patch_err={:.3}% min_q={:.3} mean_q={:.3} min_dih={:.1}deg tt_min={} tt_mean={:.2}",
        raw.target_edge_length_m * 1e3,
        qual.n_nodes,
        qual.n_tets,
        vol_err * 100.0,
        max_patch_area_rel_err(&surf, &raw) * 100.0,
        qual.min_quality_ratio,
        qual.mean_quality_ratio,
        qual.min_dihedral_deg,
        tt.min_elements_across_wall,
        tt.mean_elements_across_wall
    );
    assert!(
        tt.passed && tt.min_elements_across_wall >= 2 && tt.warning.is_none(),
        "default FeaSolid tensile plate must have >= 2 elements across 4 mm wall: {tt:?}"
    );

    // Deliberately coarse spacing (> 4 mm plate thickness) must keep hole open & warn < 2 layers.
    let coarse_cfg = TetMeshConfig {
        target_edge_length: Some(0.007),
        max_cells: 60_000,
        mode: TetMeshMode::FeaSolid,
    };
    let coarse =
        generate_raw_tet_mesh(&surf, &coarse_cfg).expect("generate coarse tensile plate tet mesh");
    let coarse_qual = evaluate_tet_quality(&coarse, surf.patches.len());
    assert_eq!(coarse_qual.inverted_tets, 0);
    assert!(
        (coarse_qual.volume_m3 - surf.volume_m3).abs() / surf.volume_m3 < 0.02,
        "coarse plate must preserve solid volume without collapsing thin wall"
    );
    let coarse_tt = diagnose_through_thickness(&coarse);
    assert!(
        !coarse_tt.passed && coarse_tt.min_elements_across_wall < 2,
        "coarse plate must report < 2 elements across 4 mm wall: {coarse_tt:?}"
    );
    assert!(
        coarse_tt
            .warning
            .as_deref()
            .is_some_and(|w| w.contains("< 2")),
        "coarse plate must emit mandatory < 2 through-thickness warning: {coarse_tt:?}"
    );
}

#[test]
fn gate_3_bolted_thin_wall_l_bracket_preserves_4_holes_concave_corner_and_patches() {
    // 80 mm x 60 mm x 60 mm thin-wall L-bracket (t = 5 mm) with 4 M6 clearance bolt holes (R = 3.5 mm).
    let script = r#"
units("mm")
vert = box(5, 60, 60) | move(2.5, 0, 30)
horiz = box(80, 60, 5) | move(40, 0, 2.5)
bracket = vert
  | add(horiz)
  | cut(cyl(3.5, 16, segs=24, axis="x"), at=[(2.5, -16, 42), (2.5, 16, 42)])
  | cut(cyl(3.5, 16, segs=24, axis="z"), at=[(56, -16, 2.5), (56, 16, 2.5)])
"#;
    let queries = vec![
        PatchQuery {
            name: "mount_back".into(),
            tag: None,
            selector: Some("min_x".into()),
        },
        PatchQuery {
            name: "tip_end".into(),
            tag: None,
            selector: Some("max_x".into()),
        },
        PatchQuery {
            name: "bolt_bores".into(),
            tag: None,
            selector: Some(
                "x>0.1 & x<4.9 & z>35 & z<49 & y>-25 & y<25 | z>0.1 & z<4.9 & x>48 & x<64 & y>-25 & y<25"
                    .into(),
            ),
        },
    ];
    let surf = build_surface(script, &queries);

    let bores_idx = surf
        .patches
        .iter()
        .position(|p| p.name == "bolt_bores")
        .expect("bolt_bores patch");
    let expected_bores_area =
        4.0 * 24.0 * 2.0 * 0.0035 * (std::f64::consts::PI / 24.0).sin() * 0.005;
    let bores_bind_err =
        (surf.patches[bores_idx].area_m2 - expected_bores_area).abs() / expected_bores_area;
    assert!(
        bores_bind_err < 0.01,
        "bolt_bores bound area error {:.2}%",
        bores_bind_err * 100.0
    );

    let cfg = TetMeshConfig {
        target_edge_length: None,
        max_cells: 100_000,
        mode: TetMeshMode::FeaSolid,
    };
    let raw = generate_raw_tet_mesh(&surf, &cfg).expect("generate FeaSolid L-bracket tet mesh");
    let qual = evaluate_tet_quality(&raw, surf.patches.len());

    assert_eq!(qual.inverted_tets, 0, "L-bracket must have zero inverted tets");
    assert!(qual.min_jacobian > 0.0, "L-bracket min Jacobian must be positive");
    assert!(
        qual.min_quality_ratio >= 0.06,
        "L-bracket min_quality_ratio too low: {:.4}",
        qual.min_quality_ratio
    );
    assert!(
        qual.min_dihedral_deg >= 4.0,
        "L-bracket min_dihedral_deg too low: {:.2} deg",
        qual.min_dihedral_deg
    );

    let vol_err = (qual.volume_m3 - surf.volume_m3).abs() / surf.volume_m3;
    assert!(
        vol_err < 0.01,
        "L-bracket volume error {:.3}% exceeds 1.0%",
        vol_err * 100.0
    );
    assert_patch_areas_match(&surf, &raw, 0.02);

    // Zero exterior bridging tets in concave inner 90-deg region or inside any of the 4 bolt holes.
    for &tet in &raw.tets {
        let cx = 0.25
            * (raw.points[tet[0]][0]
                + raw.points[tet[1]][0]
                + raw.points[tet[2]][0]
                + raw.points[tet[3]][0]);
        let cy = 0.25
            * (raw.points[tet[0]][1]
                + raw.points[tet[1]][1]
                + raw.points[tet[2]][1]
                + raw.points[tet[3]][1]);
        let cz = 0.25
            * (raw.points[tet[0]][2]
                + raw.points[tet[1]][2]
                + raw.points[tet[2]][2]
                + raw.points[tet[3]][2]);

        assert!(
            !(cx > 0.0055 && cz > 0.0055),
            "bridging tet inside concave L-bracket corner at ({:.2}, {:.2}, {:.2}) mm",
            cx * 1e3,
            cy * 1e3,
            cz * 1e3
        );
        // 2 vertical-flange bolt holes along X at y = +-16 mm, z = 42 mm, R = 3.5 mm.
        for hy in [-0.016, 0.016] {
            let r = (cy - hy).hypot(cz - 0.042);
            assert!(
                r >= 0.0030,
                "bridging tet inside vertical-flange bolt hole (y={:.1} mm) at r={:.2} mm",
                hy * 1e3,
                r * 1e3
            );
        }
        // 2 horizontal-flange bolt holes along Z at x = 56 mm, y = +-16 mm, R = 3.5 mm.
        for hy in [-0.016, 0.016] {
            let r = (cx - 0.056).hypot(cy - hy);
            assert!(
                r >= 0.0030,
                "bridging tet inside horizontal-flange bolt hole (y={:.1} mm) at r={:.2} mm",
                hy * 1e3,
                r * 1e3
            );
        }
    }

    // Preserve key sharp outer corners and the inner concave 90-deg crease corners verbatim.
    for sy in [-0.030, 0.030] {
        assert_points_contain(&raw, [0.0, sy, 0.0], 1e-6, "back bottom corner");
        assert_points_contain(&raw, [0.0, sy, 0.060], 1e-6, "back top corner");
        assert_points_contain(&raw, [0.005, sy, 0.005], 1e-6, "inner concave corner");
        assert_points_contain(&raw, [0.080, sy, 0.0], 1e-6, "tip bottom corner");
        assert_points_contain(&raw, [0.080, sy, 0.005], 1e-6, "tip top corner");
    }

    let tt = diagnose_through_thickness(&raw);
    println!(
        "GATE3 bolted_l_bracket: h={:.2}mm nodes={} tets={} vol_err={:.3}% max_patch_err={:.3}% min_q={:.3} mean_q={:.3} min_dih={:.1}deg tt_min={} tt_mean={:.2}",
        raw.target_edge_length_m * 1e3,
        qual.n_nodes,
        qual.n_tets,
        vol_err * 100.0,
        max_patch_area_rel_err(&surf, &raw) * 100.0,
        qual.min_quality_ratio,
        qual.mean_quality_ratio,
        qual.min_dihedral_deg,
        tt.min_elements_across_wall,
        tt.mean_elements_across_wall
    );
    assert!(
        tt.passed && tt.min_elements_across_wall >= 2 && tt.warning.is_none(),
        "default FeaSolid L-bracket must have >= 2 elements across 5 mm flanges: {tt:?}"
    );

    // Deliberately coarse spacing (> 5 mm wall) must keep holes & concave corner intact and warn < 2.
    let coarse_cfg = TetMeshConfig {
        target_edge_length: Some(0.009),
        max_cells: 80_000,
        mode: TetMeshMode::FeaSolid,
    };
    let coarse =
        generate_raw_tet_mesh(&surf, &coarse_cfg).expect("generate coarse L-bracket tet mesh");
    let coarse_qual = evaluate_tet_quality(&coarse, surf.patches.len());
    assert_eq!(coarse_qual.inverted_tets, 0);
    assert!(
        (coarse_qual.volume_m3 - surf.volume_m3).abs() / surf.volume_m3 < 0.025,
        "coarse L-bracket must preserve volume without collapsing flanges"
    );
    let coarse_tt = diagnose_through_thickness(&coarse);
    assert!(
        !coarse_tt.passed && coarse_tt.min_elements_across_wall < 2,
        "coarse L-bracket must report < 2 elements across 5 mm flanges: {coarse_tt:?}"
    );
    assert!(
        coarse_tt
            .warning
            .as_deref()
            .is_some_and(|w| w.contains("< 2")),
        "coarse L-bracket must emit mandatory < 2 through-thickness warning: {coarse_tt:?}"
    );
}

#[test]
fn gate_4_finned_heatsink_preserves_thin_fins_channels_and_through_thickness() {
    // 50 mm x 40 mm x 4 mm base plate with 4 thin 3 mm x 16 mm vertical fins (7 mm air channels).
    let script = r#"
units("mm")
base = box(50, 40, 4) | move(0, 0, 2)
fin0 = box(50, 3, 17) | move(0, -15, 11.5)
fin1 = box(50, 3, 17) | move(0, -5, 11.5)
fin2 = box(50, 3, 17) | move(0, 5, 11.5)
fin3 = box(50, 3, 17) | move(0, 15, 11.5)
heatsink = base
  | add(fin0)
  | add(fin1)
  | add(fin2)
  | add(fin3)
  | tag("heat_source", faces="min_z")
  | tag("fin_tips", faces="max_z")
"#;
    let queries = vec![
        PatchQuery {
            name: "heat_source".into(),
            tag: None,
            selector: None,
        },
        PatchQuery {
            name: "fin_tips".into(),
            tag: None,
            selector: None,
        },
    ];
    let surf = build_surface(script, &queries);

    let expected_vol = 0.050 * 0.040 * 0.004 + 4.0 * 0.050 * 0.003 * 0.016;
    assert!(
        (surf.volume_m3 - expected_vol).abs() / expected_vol < 1e-4,
        "heatsink surface volume mismatch"
    );

    let cfg = TetMeshConfig {
        target_edge_length: None,
        max_cells: 100_000,
        mode: TetMeshMode::FeaSolid,
    };
    let raw = generate_raw_tet_mesh(&surf, &cfg).expect("generate FeaSolid finned heatsink mesh");
    let qual = evaluate_tet_quality(&raw, surf.patches.len());

    assert_eq!(qual.inverted_tets, 0, "heatsink must have zero inverted tets");
    assert!(qual.min_jacobian > 0.0, "heatsink min Jacobian must be positive");
    assert!(
        qual.min_quality_ratio >= 0.08,
        "heatsink min_quality_ratio too low: {:.4}",
        qual.min_quality_ratio
    );
    assert!(
        qual.min_dihedral_deg >= 5.0,
        "heatsink min_dihedral_deg too low: {:.2} deg",
        qual.min_dihedral_deg
    );

    let vol_err = (qual.volume_m3 - surf.volume_m3).abs() / surf.volume_m3;
    assert!(
        vol_err < 0.01,
        "heatsink volume error {:.3}% exceeds 1.0%",
        vol_err * 100.0
    );
    assert_patch_areas_match(&surf, &raw, 0.015);

    // Zero bridging tets inside any of the 3 inter-fin air channels above the 4 mm base plate.
    for &tet in &raw.tets {
        let cy = 0.25
            * (raw.points[tet[0]][1]
                + raw.points[tet[1]][1]
                + raw.points[tet[2]][1]
                + raw.points[tet[3]][1]);
        let cz = 0.25
            * (raw.points[tet[0]][2]
                + raw.points[tet[1]][2]
                + raw.points[tet[2]][2]
                + raw.points[tet[3]][2]);
        if cz > 0.0045 {
            let in_channel = (-0.0130..=-0.0070).contains(&cy)
                || (-0.0030..=0.0030).contains(&cy)
                || (0.0070..=0.0130).contains(&cy);
            assert!(
                !in_channel,
                "bridging tet inside heatsink inter-fin air channel at y={:.2} mm, z={:.2} mm",
                cy * 1e3,
                cz * 1e3
            );
        }
    }

    // All sharp fin-tip end corners must survive verbatim.
    for sx in [-0.025, 0.025] {
        for sy in [-0.0165, -0.0135, -0.0065, -0.0035, 0.0035, 0.0065, 0.0135, 0.0165] {
            assert_points_contain(&raw, [sx, sy, 0.020], 1e-6, "fin tip corner");
        }
    }

    let tt = diagnose_through_thickness(&raw);
    println!(
        "GATE4 finned_heatsink: h={:.2}mm nodes={} tets={} vol_err={:.3}% max_patch_err={:.3}% min_q={:.3} mean_q={:.3} min_dih={:.1}deg tt_min={} tt_mean={:.2}",
        raw.target_edge_length_m * 1e3,
        qual.n_nodes,
        qual.n_tets,
        vol_err * 100.0,
        max_patch_area_rel_err(&surf, &raw) * 100.0,
        qual.min_quality_ratio,
        qual.mean_quality_ratio,
        qual.min_dihedral_deg,
        tt.min_elements_across_wall,
        tt.mean_elements_across_wall
    );
    assert!(
        tt.passed && tt.min_elements_across_wall >= 2 && tt.warning.is_none(),
        "default FeaSolid heatsink must have >= 2 elements across 3 mm fins: {tt:?}"
    );

    // Deliberately coarse spacing (> 3 mm fin thickness) must preserve fins & warn < 2 layers.
    let coarse_cfg = TetMeshConfig {
        target_edge_length: Some(0.0055),
        max_cells: 80_000,
        mode: TetMeshMode::FeaSolid,
    };
    let coarse =
        generate_raw_tet_mesh(&surf, &coarse_cfg).expect("generate coarse heatsink tet mesh");
    let coarse_qual = evaluate_tet_quality(&coarse, surf.patches.len());
    assert_eq!(coarse_qual.inverted_tets, 0);
    assert!(
        (coarse_qual.volume_m3 - surf.volume_m3).abs() / surf.volume_m3 < 0.02,
        "coarse heatsink must preserve volume without losing thin fins"
    );
    let coarse_tt = diagnose_through_thickness(&coarse);
    assert!(
        !coarse_tt.passed && coarse_tt.min_elements_across_wall < 2,
        "coarse heatsink must report < 2 elements across 3 mm fins: {coarse_tt:?}"
    );
    assert!(
        coarse_tt
            .warning
            .as_deref()
            .is_some_and(|w| w.contains("< 2")),
        "coarse heatsink must emit mandatory < 2 through-thickness warning: {coarse_tt:?}"
    );
}

#[test]
fn gate_5_rejects_degenerate_inputs_and_exports_multi_solid_stl_on_bolted_bracket() {
    use forma_cae::error::CaeError;
    use forma_core::math::Vec3;
    use forma_core::PolyMesh;

    // Open (non-watertight) surface mesh must fail cleanly during patch binding.
    let mut open_mesh = PolyMesh::new();
    open_mesh.verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    ];
    open_mesh.add_face(vec![0, 1, 2], 0, Some("top"));
    let err = bind_surface_patches(open_mesh, LengthUnit::Meter, &[], "free")
        .expect_err("open surface mesh must be rejected");
    assert!(matches!(err, CaeError::InvalidMesh(_)));

    // Non-positive target_edge_length must fail cleanly with InvalidSpec.
    let beam = build_surface(
        r#"
units("mm")
b = box(20, 10, 10)
"#,
        &[],
    );
    let bad_cfg = TetMeshConfig {
        target_edge_length: Some(-0.001),
        max_cells: 10_000,
        mode: TetMeshMode::FeaSolid,
    };
    let cfg_err =
        generate_raw_tet_mesh(&beam, &bad_cfg).expect_err("negative target_edge_length must fail");
    assert!(matches!(cfg_err, CaeError::InvalidSpec(_)));

    // Empty RawTetMesh through-thickness diagnostic fails cleanly without panicking.
    let empty_raw = RawTetMesh {
        points: Vec::new(),
        tets: Vec::new(),
        boundary_tris: Vec::new(),
        n_surface_pts: 0,
        target_edge_length_m: 0.0,
    };
    let empty_tt = diagnose_through_thickness(&empty_raw);
    assert!(!empty_tt.passed && empty_tt.warning.is_some());

    // Multi-solid ASCII STL fallback export on a bolted thin-wall bracket preserves all patch tags.
    let bracket_script = r#"
units("mm")
vert = box(5, 40, 40) | move(2.5, 0, 20)
horiz = box(50, 40, 5) | move(25, 0, 2.5)
bracket = vert
  | add(horiz)
  | cut(cyl(3.0, 14, segs=20, axis="x"), at=[(2.5, -10, 28), (2.5, 10, 28)])
  | cut(cyl(3.0, 14, segs=20, axis="z"), at=[(35, -10, 2.5), (35, 10, 2.5)])
"#;
    let queries = vec![
        PatchQuery {
            name: "mount_back".into(),
            tag: None,
            selector: Some("min_x".into()),
        },
        PatchQuery {
            name: "tip_end".into(),
            tag: None,
            selector: Some("max_x".into()),
        },
        PatchQuery {
            name: "bolt_bores".into(),
            tag: None,
            selector: Some(
                "x>0.1 & x<4.9 & z>22 & z<34 & y>-16 & y<16 | z>0.1 & z<4.9 & x>29 & x<41 & y>-16 & y<16"
                    .into(),
            ),
        },
    ];
    let surf = build_surface(bracket_script, &queries);
    let stl_bytes = surf
        .export_tagged_stl_bytes("free")
        .expect("export multi-solid STL");
    let stl = String::from_utf8(stl_bytes).expect("ASCII STL");
    assert!(stl.contains("solid mount_back"));
    assert!(stl.contains("solid tip_end"));
    assert!(stl.contains("solid bolt_bores"));
    assert!(stl.contains("solid free"));
}
