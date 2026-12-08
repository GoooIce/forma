use forma_cae::mesher::{BoundaryTri, RawTetMesh};
use forma_cae::surface_index::SurfaceIndex;
use forma_cae::vec3::{add3, cross3, dot3, norm3, scale3, sub3};
use forma_fea::case_spec::{CaseSpec, ElementOrder, MeshConfig, MeshStrategy};
use forma_fea::element_mesh::{
    build_structured_box_hex, build_structured_cylinder_hex, c3d10_jacobian_det,
    c3d10_shape_and_derivs, c3d20_shape_and_derivs, c3d8_shape_and_derivs,
    detect_canonical_cylinder, element_jacobian_stats, evaluate_element_quality,
    facet_area_normal_centroid, generate_element_mesh, promote_raw_tets_to_c3d10,
    quad8_shape_and_derivs, tri6_shape_and_derivs, ElementKind, ElementMesh, FacetKind,
    MeshOutcome, C3D10_EDGE_CORNERS, C3D10_NODE_NAT, C3D10_OUTWARD_FACES, C3D20_EDGE_CORNERS,
    C3D20_OUTWARD_FACES, C3D8_OUTWARD_FACES, HEX_CORNER_NAT,
};
use forma_fea::patches::bind_case_surface;
use std::collections::HashSet;

fn bind_from_toml(toml: &str) -> (CaseSpec, forma_fea::patches::BoundSurface) {
    let spec = CaseSpec::from_toml_str(toml).expect("parse CaseSpec");
    let surf = bind_case_surface(&spec, None).expect("bind surface");
    (spec, surf)
}

#[test]
fn c3d10_c3d8_c3d20_shape_functions_node_ordering_and_calculix_faces_are_mathematically_exact() {
    // 1. C3D10 Kronecker delta, partition of unity, and finite-difference derivatives.
    for (j, &[r, s, t]) in C3D10_NODE_NAT.iter().enumerate() {
        let (n, dn) = c3d10_shape_and_derivs(r, s, t);
        let sum_n: f64 = n.iter().sum();
        assert!((sum_n - 1.0).abs() < 1e-12, "C3D10 sum(N) != 1 at node {j}");
        for (i, &ni) in n.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (ni - expected).abs() < 1e-12,
                "C3D10 Kronecker delta failed: N[{i}](node {j}) = {ni}"
            );
        }
        for axis in 0..3 {
            let sum_dn: f64 = dn.iter().map(|g| g[axis]).sum();
            assert!(sum_dn.abs() < 1e-12, "C3D10 sum(dN/d{axis}) != 0");
        }
    }

    // Verify exact CalculiX C3D10 edge midpoints match C3D10_NODE_NAT[4..10].
    for (k, &(a, b)) in C3D10_EDGE_CORNERS.iter().enumerate() {
        let mid = scale3(add3(C3D10_NODE_NAT[a], C3D10_NODE_NAT[b]), 0.5);
        let expected = C3D10_NODE_NAT[4 + k];
        assert!(
            norm3(sub3(mid, expected)) < 1e-14,
            "C3D10 edge node {} mismatch",
            4 + k
        );
    }

    // Finite-difference derivative check for C3D10 at interior point (0.21, 0.31, 0.17).
    let eps = 1e-7;
    let p = [0.21, 0.31, 0.17];
    let (_, dn_p) = c3d10_shape_and_derivs(p[0], p[1], p[2]);
    for axis in 0..3 {
        let mut pp = p;
        let mut pm = p;
        pp[axis] += eps;
        pm[axis] -= eps;
        let (np, _) = c3d10_shape_and_derivs(pp[0], pp[1], pp[2]);
        let (nm, _) = c3d10_shape_and_derivs(pm[0], pm[1], pm[2]);
        for i in 0..10 {
            let fd = (np[i] - nm[i]) / (2.0 * eps);
            assert!(
                (fd - dn_p[i][axis]).abs() < 1e-7,
                "C3D10 dN[{i}]/d{axis} mismatch: analytic={} fd={fd}",
                dn_p[i][axis]
            );
        }
    }

    // Verify C3D10 outward face normals point strictly outward on the reference tet.
    let tet_centroid = [0.25, 0.25, 0.25];
    for (idx, &(f, ccx_id)) in C3D10_OUTWARD_FACES.iter().enumerate() {
        assert_eq!(ccx_id as usize, idx + 1);
        let (area, normal, fc) = facet_area_normal_centroid(FacetKind::Tri6, &C3D10_NODE_NAT, &f);
        assert!(area > 0.4, "C3D10 reference face S{ccx_id} area={area}");
        assert!(
            dot3(normal, sub3(fc, tet_centroid)) > 0.0,
            "C3D10 face S{ccx_id} normal must point outward"
        );
        // Mid-edge nodes must lie on their corresponding corner edges!
        assert!(norm3(sub3(C3D10_NODE_NAT[f[3]], scale3(add3(C3D10_NODE_NAT[f[0]], C3D10_NODE_NAT[f[1]]), 0.5))) < 1e-14);
        assert!(norm3(sub3(C3D10_NODE_NAT[f[4]], scale3(add3(C3D10_NODE_NAT[f[1]], C3D10_NODE_NAT[f[2]]), 0.5))) < 1e-14);
        assert!(norm3(sub3(C3D10_NODE_NAT[f[5]], scale3(add3(C3D10_NODE_NAT[f[2]], C3D10_NODE_NAT[f[0]]), 0.5))) < 1e-14);
    }

    // 2. C3D8 and C3D20 Kronecker delta, CalculiX mid-edge ordering, and finite-difference derivatives.
    let mut c3d20_nat = [[0.0; 3]; 20];
    c3d20_nat[..8].copy_from_slice(&HEX_CORNER_NAT);
    for (k, &(a, b)) in C3D20_EDGE_CORNERS.iter().enumerate() {
        c3d20_nat[8 + k] = scale3(add3(HEX_CORNER_NAT[a], HEX_CORNER_NAT[b]), 0.5);
    }
    // Verify exact CalculiX ordering: 8..12 = bottom (zeta=-1), 12..16 = top (zeta=+1), 16..20 = vertical (zeta=0).
    for node in &c3d20_nat[8..12] {
        assert!((node[2] + 1.0).abs() < 1e-14);
    }
    for node in &c3d20_nat[12..16] {
        assert!((node[2] - 1.0).abs() < 1e-14);
    }
    for node in &c3d20_nat[16..20] {
        assert!(node[2].abs() < 1e-14);
    }

    for (j, &[xi, eta, zeta]) in c3d20_nat.iter().enumerate() {
        let (n20, dn20) = c3d20_shape_and_derivs(xi, eta, zeta);
        assert!((n20.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for (i, &ni) in n20.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (ni - expected).abs() < 1e-12,
                "C3D20 Kronecker delta failed at node {j} for N[{i}] = {ni}"
            );
        }
        for axis in 0..3 {
            assert!(dn20.iter().map(|g| g[axis]).sum::<f64>().abs() < 1e-12);
        }
    }

    let q = [0.23, -0.37, 0.41];
    let (_, dn8) = c3d8_shape_and_derivs(q[0], q[1], q[2]);
    let (_, dn20) = c3d20_shape_and_derivs(q[0], q[1], q[2]);
    for axis in 0..3 {
        let mut qp = q;
        let mut qm = q;
        qp[axis] += eps;
        qm[axis] -= eps;
        let (n8p, _) = c3d8_shape_and_derivs(qp[0], qp[1], qp[2]);
        let (n8m, _) = c3d8_shape_and_derivs(qm[0], qm[1], qm[2]);
        for i in 0..8 {
            let fd = (n8p[i] - n8m[i]) / (2.0 * eps);
            assert!((fd - dn8[i][axis]).abs() < 1e-7);
        }
        let (n20p, _) = c3d20_shape_and_derivs(qp[0], qp[1], qp[2]);
        let (n20m, _) = c3d20_shape_and_derivs(qm[0], qm[1], qm[2]);
        for i in 0..20 {
            let fd = (n20p[i] - n20m[i]) / (2.0 * eps);
            assert!((fd - dn20[i][axis]).abs() < 1e-7);
        }
    }

    // Verify C3D8 and C3D20 outward faces S1..S6 normals and areas on [-1, 1]^3 (area = 4.0 each).
    for &(f, ccx_id) in &C3D8_OUTWARD_FACES {
        let (area, normal, fc) = facet_area_normal_centroid(FacetKind::Quad4, &HEX_CORNER_NAT, &f);
        assert!((area - 4.0).abs() < 1e-12);
        assert!(dot3(normal, fc) > 0.99, "C3D8 face S{ccx_id} must point outward");
    }
    for &(f, ccx_id) in &C3D20_OUTWARD_FACES {
        let (area, normal, fc) = facet_area_normal_centroid(FacetKind::Quad8, &c3d20_nat, &f);
        assert!((area - 4.0).abs() < 1e-12);
        assert!(dot3(normal, fc) > 0.99, "C3D20 face S{ccx_id} must point outward");
    }

    // Quick derivative check on Tri6 and Quad8 surface facet bases.
    let (_, dt6) = tri6_shape_and_derivs(0.22, 0.35);
    let (_, dq8) = quad8_shape_and_derivs(0.19, -0.43);
    assert!(dt6.iter().map(|g| g[0]).sum::<f64>().abs() < 1e-12);
    assert!(dq8.iter().map(|g| g[1]).sum::<f64>().abs() < 1e-12);
}

#[test]
fn bolted_bracket_promotes_in_oe_to_valid_c3d10_with_positive_jacobians_and_patch_node_sets() {
    let toml = r#"
name = "bolted_plate"
geometry = '''
units("mm")
plate = box(60, 40, 8)
  | cut(cyl(8, 20, segs=24))
  | tag("mount", faces="min_x")
  | tag("pull", faces="max_x")
'''
material = "al_6061_t6"
[bc.mount]
fixed = true
[bc.pull]
force = [1000.0, 0.0, 0.0]
"#;
    let (spec, surf) = bind_from_toml(toml);
    let outcome = generate_element_mesh(&surf, &spec.mesh).expect("generate default C3D10 mesh");
    let MeshOutcome::Ready { mesh, quality } = outcome else {
        panic!("expected MeshOutcome::Ready for bolted plate C3D10 mesh");
    };

    assert_eq!(mesh.kind, ElementKind::C3D10);
    assert!(quality.passed_gate, "quality violations: {:?}", quality.gate_violations);
    assert_eq!(quality.inverted_elements, 0);
    assert_eq!(quality.zero_volume_elements, 0);
    assert_eq!(quality.open_boundary_edges, 0);
    assert_eq!(quality.non_manifold_boundary_edges, 0);
    assert_eq!(quality.self_intersections_detected, 0);
    assert!(quality.min_jacobian > 0.0);
    assert!(
        quality.volume_error_pct < 2.0,
        "volume error too high: {:.2}%",
        quality.volume_error_pct
    );
    assert!(
        quality.max_patch_area_error_pct < 2.0,
        "patch area error too high: {:.2}%",
        quality.max_patch_area_error_pct
    );
    mesh.validate().expect("ElementMesh::validate passes");

    // Verify exact O(E) shared edge-midpoint deduplication: total nodes == corners + unique edges.
    let mut unique_edges: HashSet<(usize, usize)> = HashSet::new();
    for elem in &mesh.elements {
        assert_eq!(elem.len(), 10);
        for &(a, b) in &C3D10_EDGE_CORNERS {
            let u = elem[a];
            let v = elem[b];
            unique_edges.insert(if u < v { (u, v) } else { (v, u) });
        }
    }
    assert_eq!(mesh.nodes.len(), mesh.n_corner_nodes + unique_edges.len());

    // Verify Boundary Patch face node sets contain both corners and mid-edge nodes on the right planes.
    let mount = mesh.patch_by_name("mount").expect("mount patch");
    assert!(!mount.facet_indices.is_empty());
    assert!(mount.node_indices.len() > mount.corner_node_indices.len());
    for &ni in &mount.node_indices {
        assert!(
            (mesh.nodes[ni][0] + 0.030).abs() < 1e-4,
            "mount patch node {ni} not on x = -0.030 m: {:?}",
            mesh.nodes[ni]
        );
    }
    for &fi in &mount.facet_indices {
        let f = &mesh.boundary_facets[fi];
        assert_eq!(f.kind, FacetKind::Tri6);
        assert!((1..=4).contains(&f.local_face));
        assert!(f.normal[0] < -0.99, "mount facet normal should point -X: {:?}", f.normal);
    }
}

#[test]
fn c3d10_curved_midnode_guard_reverts_edge_when_projection_would_invert_element() {
    // Construct a very thin right-handed raw tetrahedron whose top face is at z = 0.002 m,
    // paired with a synthetic CAD SurfaceIndex hovering far above at z = 0.015 m, so naive
    // projection would yank the mid-node excessively and cause negative Jacobian or cross-wall snap.
    let raw = RawTetMesh {
        points: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.1, 0.02],
        ],
        tets: vec![[0, 1, 2, 3]],
        boundary_tris: vec![
            BoundaryTri {
                verts: [0, 2, 1],
                owner_tet: 0,
                patch_idx: 0,
            },
            BoundaryTri {
                verts: [0, 1, 3],
                owner_tet: 0,
                patch_idx: 0,
            },
            BoundaryTri {
                verts: [1, 2, 3],
                owner_tet: 0,
                patch_idx: 0,
            },
            BoundaryTri {
                verts: [2, 0, 3],
                owner_tet: 0,
                patch_idx: 0,
            },
        ],
        n_surface_pts: 4,
        target_edge_length_m: 1.0,
    };

    // Build a CAD surface tilted steeply above the tet so straight midpoints project ~0.15 m upward
    // (within 0.25 * edge_len = 0.25 m, but large enough to invert the thin z = 0.02 m tet!).
    let mut cad_mesh = forma_core::PolyMesh::new();
    let v0 = cad_mesh.add_vert(forma_core::math::Vec3::new(0.0, 0.0, 0.12));
    let v1 = cad_mesh.add_vert(forma_core::math::Vec3::new(1.0, 0.0, 0.12));
    let v2 = cad_mesh.add_vert(forma_core::math::Vec3::new(0.0, 1.0, 0.12));
    cad_mesh.add_face(vec![v0, v1, v2], 0, None);
    let surf_idx = SurfaceIndex::from_mesh(&cad_mesh, &[0]);

    let promoted = promote_raw_tets_to_c3d10(
        &raw,
        &["free".to_string()],
        "free",
        Some(&surf_idx),
        true,
    )
    .expect("promotion must succeed safely by reverting inverting mid-nodes");

    assert!(
        promoted.curved_midnodes_reverted > 0,
        "expected guard to revert mid-nodes that would invert thin tet"
    );
    let (min_j, _, vol) = element_jacobian_stats(ElementKind::C3D10, &promoted.nodes, &promoted.elements[0]);
    assert!(
        min_j > 0.0 && vol > 0.0,
        "reverted C3D10 must retain strictly positive Jacobian (min_j={min_j}, vol={vol})"
    );
}

#[test]
fn canonical_structured_c3d8_and_c3d20_box_and_solid_and_hollow_cylinders_pass_all_gates() {
    // 1. Canonical box on C3D8 and C3D20.
    let box_toml = r#"
name = "box_hex"
geometry = '''
units("mm")
b = box(100, 20, 10)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "steel_a36"
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -100.0]
[mesh]
strategy = "structured_hex"
divisions = [10, 2, 2]
"#;
    let (_, box_surf) = bind_from_toml(box_toml);

    for (order, expected_kind, expected_facet) in [
        (ElementOrder::Linear, ElementKind::C3D8, FacetKind::Quad4),
        (ElementOrder::Quadratic, ElementKind::C3D20, FacetKind::Quad8),
    ] {
        let cfg = MeshConfig {
            strategy: MeshStrategy::StructuredHex,
            order,
            divisions: Some([10, 2, 2]),
            ..MeshConfig::default()
        };
        let (mesh, tt) = build_structured_box_hex(&box_surf, &cfg).expect("build box hex");
        assert_eq!(mesh.kind, expected_kind);
        assert_eq!(mesh.n_elements(), 40);
        assert!(tt.passed && tt.min_elements_across_wall == 2);
        let q = evaluate_element_quality(&mesh, &box_surf, &cfg, tt);
        assert!(q.passed_gate, "box {:?} violations: {:?}", expected_kind, q.gate_violations);
        assert!(q.volume_error_pct < 1e-6);
        assert!(q.max_patch_area_error_pct < 1e-6);
        assert!(mesh.boundary_facets.iter().all(|f| f.kind == expected_facet));
        mesh.validate().expect("box hex validate");
    }

    // 2. Canonical solid cylinder (5-block O-grid) on curved C3D20.
    let solid_cyl_toml = r#"
name = "solid_shaft"
geometry = '''
units("mm")
shaft = cyl(15, 60, segs=32, axis="z")
  | tag("base", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "ti_6al_4v"
[bc.base]
fixed = true
[bc.top]
pressure = 1.0e6
"#;
    let (_, solid_cyl_surf) = bind_from_toml(solid_cyl_toml);
    let detected = detect_canonical_cylinder(&solid_cyl_surf).expect("detect solid cylinder");
    assert!(detected.inner_radius.is_none());
    let cyl_cfg = MeshConfig {
        strategy: MeshStrategy::StructuredHex,
        order: ElementOrder::Quadratic,
        radial_divisions: Some(2),
        circumferential_divisions: Some(16),
        axial_divisions: Some(4),
        ..MeshConfig::default()
    };
    let MeshOutcome::Ready { mesh: cyl_mesh, quality: cyl_q } =
        generate_element_mesh(&solid_cyl_surf, &cyl_cfg).expect("generate solid cylinder C3D20")
    else {
        panic!("expected Ready solid cylinder C3D20");
    };
    assert_eq!(cyl_mesh.kind, ElementKind::C3D20);
    assert!(cyl_mesh.curved_midnodes_projected > 0);
    assert!(cyl_q.passed_gate, "solid cyl violations: {:?}", cyl_q.gate_violations);
    cyl_mesh.validate().expect("solid cylinder validate");

    // 3. Canonical hollow thick-walled cylinder (Lamé pressure vessel geometry) on curved C3D20!
    let hollow_cyl_toml = r#"
name = "lame_vessel"
geometry = '''
units("mm")
vessel = cyl(40, 20, segs=48, axis="z")
  | cut(cyl(20, 40, segs=48, axis="z"))
  | tag("bottom", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "steel_304"
[bc.bottom]
uz = 0.0
[bc.top]
uz = 0.0
"#;
    let (_, hollow_surf) = bind_from_toml(hollow_cyl_toml);
    let hollow_det = detect_canonical_cylinder(&hollow_surf).expect("detect hollow cylinder");
    let ri = hollow_det.inner_radius.expect("must detect inner bore radius");
    assert!((ri - 0.020).abs() < 5e-4, "expected r_i ~= 0.020 m, got {ri}");
    assert!((hollow_det.outer_radius - 0.040).abs() < 5e-4);

    let hollow_cfg = MeshConfig {
        strategy: MeshStrategy::StructuredHex,
        order: ElementOrder::Quadratic,
        radial_divisions: Some(3),
        circumferential_divisions: Some(24),
        axial_divisions: Some(2),
        ..MeshConfig::default()
    };
    let (hmesh, htt) = build_structured_cylinder_hex(&hollow_surf, &hollow_cfg)
        .expect("build hollow cylinder C3D20");
    assert_eq!(hmesh.kind, ElementKind::C3D20);
    assert_eq!(hmesh.n_elements(), 3 * 24 * 2);
    assert!(htt.passed && htt.min_elements_across_wall == 2);
    assert!(hmesh.curved_midnodes_projected > 0);
    let hq = evaluate_element_quality(&hmesh, &hollow_surf, &hollow_cfg, htt);
    assert!(hq.passed_gate, "hollow cyl violations: {:?}", hq.gate_violations);
    hmesh.validate().expect("hollow cylinder validate");
}

#[test]
fn c3d4_is_strictly_opt_in_and_thin_wall_emits_mandatory_through_thickness_warning() {
    let thin_toml = r#"
name = "thin_plate"
geometry = '''
units("mm")
plate = box(80, 40, 2)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "pla_fdm"
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -5.0]
"#;
    let (_, surf) = bind_from_toml(thin_toml);

    // 1. Single element across Z thickness in structured hex triggers mandatory < 2 layers warning!
    let thin_hex_cfg = MeshConfig {
        strategy: MeshStrategy::StructuredHex,
        order: ElementOrder::Quadratic,
        divisions: Some([8, 4, 1]),
        ..MeshConfig::default()
    };
    let MeshOutcome::Ready { mesh: hmesh, quality: hq } =
        generate_element_mesh(&surf, &thin_hex_cfg).expect("generate 1-layer thin hex")
    else {
        panic!("expected Ready for 1-layer thin hex with warning");
    };
    assert_eq!(hmesh.kind, ElementKind::C3D20);
    assert_eq!(hq.through_thickness.min_elements_across_wall, 1);
    assert!(!hq.through_thickness.passed);
    assert!(
        hq.warnings
            .iter()
            .any(|w| w.contains("through thickness") || w.contains("across wall")),
        "expected mandatory < 2 through-thickness warning, got: {:?}",
        hq.warnings
    );

    // 2. Coarse tet with target_edge_length >= wall thickness also emits through-thickness warning,
    //    and explicit C3D4 opt-in emits the diagnostic shear-locking warning!
    let coarse_c3d4_cfg = MeshConfig {
        strategy: MeshStrategy::Tet,
        element: Some(ElementKind::C3D4),
        target_edge_length: Some(0.015), // 15 mm >> 2 mm thickness -> 1 layer
        ..MeshConfig::default()
    };
    let MeshOutcome::Ready { mesh: tmesh, quality: tq } =
        generate_element_mesh(&surf, &coarse_c3d4_cfg).expect("generate coarse C3D4")
    else {
        panic!("expected Ready for coarse C3D4 diagnostic mesh");
    };
    assert_eq!(tmesh.kind, ElementKind::C3D4);
    assert_eq!(tq.through_thickness.min_elements_across_wall, 1);
    assert!(tq.warnings.iter().any(|w| w.contains("C3D4")));
    assert!(tq
        .warnings
        .iter()
        .any(|w| w.contains("across wall") || w.contains("through thickness") || w.contains("< 2")));
}

#[test]
fn degenerate_meshes_and_failed_quality_gates_return_clean_stl_and_gmsh_geo_fallback_bundle() {
    let bracket_toml = r#"
name = "l_bracket"
geometry = '''
units("mm")
part = box(40, 20, 6)
  | add(box(6, 20, 30) | move(-17, 0, 15))
  | tag("base", faces="min_z")
  | tag("load_top", faces="max_z")
'''
material = "steel_a36"
[bc.base]
fixed = true
[bc.load_top]
force = [0.0, 0.0, -200.0]
"#;
    let (_, surf) = bind_from_toml(bracket_toml);

    // 1. Trigger clean Fallback via impossible quality threshold (e.g., max_aspect_ratio = 0.5 < 1.0).
    let impossible_cfg = MeshConfig {
        strategy: MeshStrategy::Tet,
        max_aspect_ratio: 0.5, // No 3D tetrahedron can have aspect ratio < 1.0!
        ..MeshConfig::default()
    };
    let outcome = generate_element_mesh(&surf, &impossible_cfg)
        .expect("quality gate failure must return Ok(MeshOutcome::Fallback), not hard panic");
    let MeshOutcome::Fallback {
        quality,
        reason,
        bundle,
    } = outcome
    else {
        panic!("expected MeshOutcome::Fallback when quality gate fails");
    };
    assert!(quality.is_some());
    assert!(reason.contains("aspect ratio"));

    // Verify multi-solid ASCII STL groups all Boundary Patches cleanly.
    let stl_text = String::from_utf8(bundle.stl_bytes.clone()).expect("UTF-8 ASCII STL");
    assert!(stl_text.contains("solid base"), "STL missing `solid base`");
    assert!(stl_text.contains("solid load_top"), "STL missing `solid load_top`");
    assert!(stl_text.contains("solid free"), "STL missing `solid free`");
    assert!(stl_text.contains("endsolid base"));

    // Verify Gmsh .geo script references domain.stl and quadratic C3D10 settings.
    assert!(bundle.gmsh_geo.contains("Merge \"domain.stl\";"));
    assert!(bundle.gmsh_geo.contains("Mesh.ElementOrder = 2;"));
    assert!(bundle.gmsh_geo.contains("Physical Volume(\"SOLID\")"));
    assert!(bundle.gmsh_geo.contains("base"));
    assert!(bundle.gmsh_geo.contains("load_top"));

    // Verify write_to_dir persists both artifacts cleanly.
    let tmp_dir = std::env::temp_dir().join(format!("forma_fea_fallback_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let written = bundle.write_to_dir(&tmp_dir).expect("write fallback bundle");
    assert_eq!(written.len(), 2);
    assert!(tmp_dir.join("domain.stl").exists());
    assert!(tmp_dir.join("mesh_fallback.geo").exists());
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 2. Intentionally inverted C3D10 element is caught deterministically by quality audit & validate().
    let mut inverted_mesh = ElementMesh {
        kind: ElementKind::C3D10,
        nodes: vec![
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], // swapped corners 1 & 2 -> negative signed Jacobian!
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.0, 0.5],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
        ],
        elements: vec![vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
        n_corner_nodes: 4,
        boundary_facets: Vec::new(),
        patches: Vec::new(),
        total_volume_m3: -1.0 / 6.0,
        bbox_min: [0.0; 3],
        bbox_max: [1.0; 3],
        curved_midnodes_projected: 0,
        curved_midnodes_reverted: 0,
    };
    let coords: [[f64; 3]; 10] = inverted_mesh.nodes.clone().try_into().expect("10 nodes");
    assert!(c3d10_jacobian_det(&coords, [0.25, 0.25, 0.25]) < 0.0);
    assert!(inverted_mesh.validate().is_err());

    let dummy_tt = forma_cae::mesher::ThroughThicknessReport {
        min_elements_across_wall: 1,
        mean_elements_across_wall: 1.0,
        min_wall_thickness_m: 1.0,
        under_resolved_chords: 1,
        total_chords: 1,
        under_resolved_fraction: 1.0,
        passed: false,
        warning: None,
    };
    let inv_q = evaluate_element_quality(&inverted_mesh, &surf, &MeshConfig::default(), dummy_tt);
    assert!(!inv_q.passed_gate);
    assert_eq!(inv_q.inverted_elements, 1);

    // Fix orientation back to right-handed and verify positive Jacobian!
    inverted_mesh.nodes.swap(1, 2);
    inverted_mesh.nodes.swap(4, 6);
    inverted_mesh.nodes.swap(8, 9);
    let fixed_coords: [[f64; 3]; 10] = inverted_mesh.nodes.clone().try_into().expect("10 nodes");
    assert!(c3d10_jacobian_det(&fixed_coords, [0.25, 0.25, 0.25]) > 0.0);

    // 3. StructuredHex requested on non-canonical L-bracket falls back cleanly with STL + Gmsh .geo.
    let non_canonical_hex = MeshConfig {
        strategy: MeshStrategy::StructuredHex,
        ..MeshConfig::default()
    };
    let MeshOutcome::Fallback {
        quality: hex_q,
        reason: hex_reason,
        bundle: hex_bundle,
    } = generate_element_mesh(&surf, &non_canonical_hex).expect("fallback on non-canonical hex")
    else {
        panic!("expected Fallback when StructuredHex is requested on an L-bracket");
    };
    assert!(hex_q.is_none());
    assert!(hex_reason.contains("structured_hex"));
    assert!(hex_bundle.gmsh_geo.contains("Merge \"domain.stl\";"));

    // 4. Self-intersecting boundary facets and zero-volume elements are deterministically caught.
    let self_intersecting = ElementMesh {
        kind: ElementKind::C3D4,
        nodes: vec![
            // Tet 0 (collapsed zero-volume)
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
            // Disjoint piercing triangle vertices
            [0.2, 0.2, -0.5],
            [0.2, 0.2, 0.5],
            [0.8, 0.2, 0.0],
        ],
        elements: vec![vec![0, 1, 2, 3]],
        n_corner_nodes: 7,
        boundary_facets: vec![
            forma_fea::element_mesh::SurfaceFacet {
                kind: FacetKind::Tri3,
                nodes: vec![0, 1, 2],
                element: 0,
                local_face: 1,
                patch_idx: 0,
                normal: [0.0, 0.0, 1.0],
                area_m2: 0.5,
                centroid: [1.0 / 3.0, 1.0 / 3.0, 0.0],
            },
            forma_fea::element_mesh::SurfaceFacet {
                kind: FacetKind::Tri3,
                nodes: vec![4, 5, 6],
                element: 0,
                local_face: 2,
                patch_idx: 0,
                normal: [0.0, 1.0, 0.0],
                area_m2: 0.3,
                centroid: [0.4, 0.2, 0.0],
            },
        ],
        patches: Vec::new(),
        total_volume_m3: 0.0,
        bbox_min: [0.0, 0.0, -0.5],
        bbox_max: [1.0, 1.0, 0.5],
        curved_midnodes_projected: 0,
        curved_midnodes_reverted: 0,
    };
    let dummy_tt2 = forma_cae::mesher::ThroughThicknessReport {
        min_elements_across_wall: 2,
        mean_elements_across_wall: 2.0,
        min_wall_thickness_m: 1.0,
        under_resolved_chords: 0,
        total_chords: 1,
        under_resolved_fraction: 0.0,
        passed: true,
        warning: None,
    };
    let deg_q = evaluate_element_quality(&self_intersecting, &surf, &MeshConfig::default(), dummy_tt2);
    assert!(!deg_q.passed_gate);
    assert_eq!(deg_q.zero_volume_elements, 1);
    assert!(
        deg_q.self_intersections_detected >= 1,
        "expected self-intersection detection, got {}",
        deg_q.self_intersections_detected
    );
    let _ = cross3;
}
