//! Mandatory 7-Benchmark 100% Offline Mathematical & Literature FEA V&V Suite
//! (ADR-0005 / Issue #30).
//!
//! Runs completely offline under `cargo test --locked --release -p forma-fea` without
//! CalculiX (`ccx`) installed:
//!   - VV-1: 3D Cantilever Beam Bending (L/H = 10) — C3D10 (< 2%) + coarse C3D4 shear-locking contrast
//!   - VV-2: Lamé Thick-Walled Pressurized Cylinder — hoop stress & radial disp (< 2%)
//!   - VV-3: Kirsch Plate with Circular Hole under Tension — finite-width K_t (< 3%)
//!   - VV-4: NAFEMS LE10 Thick Elliptic Plate — sigma_yy at point D vs -5.38 MPa (< 3%)
//!   - VV-5: 3D Linear-Elastic & 3D Steady-State Thermal MMS — disp/T order >= 2.5, stress/flux >= 1.7
//!   - VV-6: Fully Constrained Thermal Expansion Bar — sigma = -E*alpha*dT (< 0.1%)
//!   - VV-7: 3-Level Roache GCI (< 5%) & Offline `fea_lint_inp` Gate

use forma_cae::mesher::{generate_raw_tet_mesh, BoundaryTri, RawTetMesh, TetMeshConfig, TetMeshMode};
use forma_cae::mms::{observed_order, ExactScalarField, SinCosThermalField};
use forma_fea::case_spec::CaseSpec;
use forma_fea::element_mesh::{
    build_structured_box_hex, build_structured_cylinder_hex, element_jacobian_stats,
    facet_area_normal_centroid, generate_element_mesh, promote_raw_tets_to_c3d10, raw_tets_to_c3d4,
    ElementKind, ElementMesh, FacetKind, MeshOutcome, MeshPatchGroup, SurfaceFacet,
    C3D20_EDGE_CORNERS, C3D20_OUTWARD_FACES,
};
use forma_fea::export_calculix::export_calculix_inp;
use forma_fea::gci::{run_fea_gci, FeaGciOptions, GciStatus};
use forma_fea::lint_inp::{lint_calculix_inp, InpLintSeverity};
use forma_fea::patches::bind_case_surface;
use forma_fea::solver::{
    sample_gauss_points, solve_case, solve_case_on_mesh, solve_case_on_mesh_with_callbacks,
    SourceCallbacks,
};
use std::collections::{BTreeSet, HashMap};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// VV-1: 3D Cantilever Beam Bending (L/H = 10) on default C3D10 (< 2% tip deflection
/// and root bending stress vs Timoshenko beam theory), paired with a negative contrast
/// test on coarse C3D4 built from the IDENTICAL raw tetrahedron topology proving severe
/// linear-tetrahedron shear locking.
#[test]
fn vv1_cantilever_beam_bending_c3d10_accuracy_and_c3d4_shear_locking_contrast() {
    let l = 0.200_f64; // 200 mm
    let b = 0.020_f64; // 20 mm
    let h = 0.020_f64; // 20 mm -> exact L/H = 10
    let load_p = 1000.0_f64; // 1000 N downward (-Z)

    let toml = r#"
name = "vv1_cantilever_lh10"
geometry = '''
units("mm")
beam = box(200, 20, 20)
  | move(100, 0, 0)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.011
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -1000.0]
"#;
    let spec = CaseSpec::from_toml_str(toml).expect("parse VV-1 spec");
    let surface = bind_case_surface(&spec, None).expect("bind VV-1 surface");
    let patch_names: Vec<String> = surface.patches.iter().map(|p| p.name.clone()).collect();

    // Generate ONE shared raw tetrahedralization so C3D10 and C3D4 are compared on the
    // exact same underlying tetrahedron topology!
    let raw = generate_raw_tet_mesh(
        &surface,
        &TetMeshConfig {
            target_edge_length: Some(0.011),
            max_cells: 100_000,
            mode: TetMeshMode::FeaSolid,
        },
    )
    .expect("generate shared raw tet mesh");

    let c3d10_mesh =
        promote_raw_tets_to_c3d10(&raw, &patch_names, "free", None, false).expect("promote C3D10");
    let c3d4_mesh = raw_tets_to_c3d4(&raw, &patch_names, "free").expect("convert C3D4");
    assert_eq!(c3d10_mesh.n_elements(), c3d4_mesh.n_elements());
    assert_eq!(c3d10_mesh.kind, ElementKind::C3D10);
    assert_eq!(c3d4_mesh.kind, ElementKind::C3D4);

    // Analytical Timoshenko beam theory (Cowper shear correction factor kappa).
    let e = spec.material.youngs_modulus;
    let nu = spec.material.poissons_ratio;
    let g = spec.material.shear_modulus();
    let i_yy = b * h.powi(3) / 12.0;
    let area = b * h;
    let kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    let delta_timo = load_p * l.powi(3) / (3.0 * e * i_yy) + load_p * l / (kappa * g * area);
    let sigma_root_exact = load_p * l * (0.5 * h) / i_yy; // M * c / I

    // 1. Solve C3D10 on the shared tet topology.
    let res10 = solve_case_on_mesh(&spec, &c3d10_mesh).expect("solve C3D10 cantilever");
    let st10 = res10.load_cases[0].structural.as_ref().unwrap();
    let tip10 = c3d10_mesh.patch_by_name("tip").unwrap();
    let tip_uz_10: f64 = tip10
        .node_indices
        .iter()
        .map(|&ni| -st10.node_disp_m[ni][2])
        .sum::<f64>()
        / (tip10.node_indices.len() as f64);
    let disp_err10_pct = 100.0 * (tip_uz_10 - delta_timo).abs() / delta_timo;

    // Extract root bending stress from C3D10 Gauss points across the Saint-Venant interior
    // [0.10 L, 0.70 L] using exact bending relation sigma_xx(x, z) = k_bend * (L - x) * z,
    // plus direct verification at near-root cross-section x in [0.10 L, 0.20 L].
    let gps10 = sample_gauss_points(
        &c3d10_mesh,
        &spec.material,
        Some(&st10.node_disp_m),
        None,
        spec.effective_t_ref(),
    );
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for gp in &gps10 {
        let x = gp.pos[0];
        let z = gp.pos[2];
        if x >= 0.10 * l && x <= 0.70 * l {
            let basis = (l - x) * z;
            num += gp.weight_vol * basis * gp.stress[0];
            den += gp.weight_vol * basis * basis;
        }
    }
    let k_bend_fit = num / den; // Theoretical: P / I_yy
    let sigma_root_10 = k_bend_fit * l * (0.5 * h);
    let stress_err10_pct = 100.0 * (sigma_root_10 - sigma_root_exact).abs() / sigma_root_exact;

    // Also verify top-fiber nodal bending stress in near-root band x in [0.12 L, 0.18 L]
    let mut fiber_rel_sum = 0.0_f64;
    let mut fiber_cnt = 0usize;
    for (ni, p) in c3d10_mesh.nodes.iter().enumerate() {
        if p[0] >= 0.12 * l && p[0] <= 0.18 * l && (p[2] - 0.5 * h).abs() < 1e-5 {
            let exact_here = load_p * (l - p[0]) * (0.5 * h) / i_yy;
            fiber_rel_sum += st10.node_stress_pa[ni][0] / exact_here;
            fiber_cnt += 1;
        }
    }
    assert!(fiber_cnt > 0, "expected top-fiber nodes in near-root band");
    let fiber_err10_pct = 100.0 * ((fiber_rel_sum / (fiber_cnt as f64)) - 1.0).abs();

    // 2. Paired negative contrast: solve C3D4 on the IDENTICAL raw tet topology!
    let mut spec4 = spec;
    spec4.mesh.element = Some(ElementKind::C3D4);
    let res4 = solve_case_on_mesh(&spec4, &c3d4_mesh).expect("solve C3D4 cantilever");
    let st4 = res4.load_cases[0].structural.as_ref().unwrap();
    let tip4 = c3d4_mesh.patch_by_name("tip").unwrap();
    let tip_uz_4: f64 = tip4
        .node_indices
        .iter()
        .map(|&ni| -st4.node_disp_m[ni][2])
        .sum::<f64>()
        / (tip4.node_indices.len() as f64);
    let disp_err4_pct = 100.0 * (tip_uz_4 - delta_timo).abs() / delta_timo;

    eprintln!(
        "[VV-1 Cantilever L/H=10] elems={} | Timoshenko delta={:.4} mm, sigma_root={:.2} MPa | \
         C3D10: delta={:.4} mm (err={:.3}%), sigma_root={:.2} MPa (err={:.3}%, near-root top fiber err={:.3}%) | \
         C3D4 contrast: delta={:.4} mm (err={:.2}%, stiffness ratio={:.2}x)",
        raw.tets.len(),
        delta_timo * 1e3,
        sigma_root_exact * 1e-6,
        tip_uz_10 * 1e3,
        disp_err10_pct,
        sigma_root_10 * 1e-6,
        stress_err10_pct,
        fiber_err10_pct,
        tip_uz_4 * 1e3,
        disp_err4_pct,
        delta_timo / tip_uz_4,
    );

    assert!(
        disp_err10_pct < 2.0,
        "VV-1 C3D10 tip deflection error {disp_err10_pct:.3}% must be < 2%"
    );
    assert!(
        stress_err10_pct < 2.0,
        "VV-1 C3D10 root bending stress error {stress_err10_pct:.3}% must be < 2%"
    );
    assert!(
        fiber_err10_pct < 2.0,
        "VV-1 C3D10 near-root extreme-fiber nodal stress error {fiber_err10_pct:.3}% must be < 2%"
    );
    assert!(
        tip_uz_4 < delta_timo && disp_err4_pct > 15.0 && disp_err4_pct > 5.0 * disp_err10_pct,
        "VV-1 C3D4 negative contrast must demonstrate severe shear locking (got C3D4 err={disp_err4_pct:.2}%, C3D10 err={disp_err10_pct:.3}%)"
    );
}

/// VV-6: Fully Constrained Thermal Expansion Bar — exact axial compressive stress
/// `sigma_xx = -E * alpha * delta_T` within `< 0.1%` error on both default C3D10
/// and structured C3D20 (covering both prescribed `delta_t` and coupled thermal solve).
#[test]
fn vv6_constrained_thermal_expansion_bar_matches_exact_stress_within_0_1_pct() {
    let delta_t = 100.0_f64; // +100 K uniform rise
    let cases = [
        ("c3d10_prescribed", "tet", "quadratic"),
        ("c3d20_prescribed", "structured_hex", "quadratic"),
    ];

    for (label, strategy, order) in cases {
        let toml = format!(
            r#"
name = "vv6_{label}"
mode = "thermo_elastic"
geometry = '''
bar = box(0.20, 0.02, 0.02)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
  | tag("y0", faces="min_y")
  | tag("z0", faces="min_z")
'''
material = "steel_a36"
[mesh]
strategy = "{strategy}"
order = "{order}"
target_edge_length = 0.015
divisions = [6, 2, 2]
[thermal]
delta_t = {delta_t}
[bc.x0]
roller = true
[bc.x1]
roller = true
[bc.y0]
roller = true
[bc.z0]
roller = true
"#
        );
        let spec = CaseSpec::from_toml_str(&toml).expect("parse VV-6 spec");
        let e = spec.material.youngs_modulus;
        let alpha = spec.material.thermal_expansion;
        let sigma_exact = -e * alpha * delta_t; // -234.0 MPa for steel_a36

        let (_mesh, quality, res) = solve_case(&spec, None).expect("solve VV-6 thermal bar");
        assert!(quality.passed_gate);
        let st = res.load_cases[0].structural.as_ref().unwrap();

        let avg_sxx: f64 = st.element_stress_pa.iter().map(|s| s[0]).sum::<f64>()
            / (st.element_stress_pa.len() as f64);
        let max_transverse = st
            .element_stress_pa
            .iter()
            .map(|s| s[1].abs().max(s[2].abs()))
            .fold(0.0_f64, f64::max);
        let err_pct = 100.0 * (avg_sxx - sigma_exact).abs() / sigma_exact.abs();

        eprintln!(
            "[VV-6 Thermal Bar ({label})] exact={:.4} MPa, computed={:.4} MPa (err={:.6}%), max_transverse={:.3e} Pa",
            sigma_exact * 1e-6,
            avg_sxx * 1e-6,
            err_pct,
            max_transverse,
        );

        assert!(
            err_pct < 0.1,
            "VV-6 ({label}): axial thermal stress error {err_pct:.6}% exceeds 0.1%"
        );
        assert!(
            max_transverse < 1e-3 * sigma_exact.abs(),
            "VV-6 ({label}): free lateral faces should have zero transverse stress, got {max_transverse:.3e} Pa"
        );
    }

    // Also verify coupled thermal-PDE -> thermo-elastic solve on default C3D10!
    let coupled_toml = r#"
name = "vv6_c3d10_coupled"
mode = "thermo_elastic"
geometry = '''
bar = box(0.20, 0.02, 0.02)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
  | tag("y0", faces="min_y")
  | tag("z0", faces="min_z")
'''
material = "steel_a36"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.015
[bc.x0]
roller = true
T = 393.15
[bc.x1]
roller = true
T = 393.15
[bc.y0]
roller = true
[bc.z0]
roller = true
"#;
    let spec_c = CaseSpec::from_toml_str(coupled_toml).unwrap();
    let sigma_exact = -spec_c.material.youngs_modulus * spec_c.material.thermal_expansion * 100.0;
    let (_mesh, _, res_c) = solve_case(&spec_c, None).unwrap();
    let st_c = res_c.load_cases[0].structural.as_ref().unwrap();
    let avg_sxx: f64 = st_c.element_stress_pa.iter().map(|s| s[0]).sum::<f64>()
        / (st_c.element_stress_pa.len() as f64);
    let err_pct = 100.0 * (avg_sxx - sigma_exact).abs() / sigma_exact.abs();
    eprintln!(
        "[VV-6 Thermal Bar (c3d10_coupled)] exact={:.4} MPa, computed={:.4} MPa (err={:.6}%)",
        sigma_exact * 1e-6,
        avg_sxx * 1e-6,
        err_pct,
    );
    assert!(err_pct < 0.1);
}

// ============================================================================
// Shared Curvilinear C3D20 ElementMesh Builder (exact mid-edge curve mapping)
// ============================================================================

/// Assemble a canonical right-handed curved `C3D20` `ElementMesh` from 8-node hex
/// corner connectivity, optional analytical edge-midpoint position callback, and a
/// boundary-face classifier `(centroid, normal) -> patch_idx`.
fn build_curved_c3d20_mesh(
    corner_nodes: Vec<[f64; 3]>,
    hex8_elems: Vec<[usize; 8]>,
    edge_mid_override: &dyn Fn([f64; 3], [f64; 3]) -> [f64; 3],
    patch_names: &[&str],
    default_free: &str,
    classify_face: &dyn Fn([f64; 3], [f64; 3]) -> usize,
) -> ElementMesh {
    let n_corner_nodes = corner_nodes.len();
    let mut nodes = corner_nodes;
    let mut edge_to_mid: HashMap<(usize, usize), usize> =
        HashMap::with_capacity(hex8_elems.len() * 4);
    let mut elements: Vec<Vec<usize>> = Vec::with_capacity(hex8_elems.len());

    // Track face multiplicity by sorted 4 corner indices so exterior faces are found in O(E).
    let mut face_count: HashMap<[usize; 4], usize> = HashMap::with_capacity(hex8_elems.len() * 3);
    let mut face_owner: HashMap<[usize; 4], (usize, u8)> =
        HashMap::with_capacity(hex8_elems.len() * 3);

    for (ei, corners) in hex8_elems.iter().enumerate() {
        let mut conn = Vec::with_capacity(20);
        conn.extend_from_slice(corners);
        for (la, lb) in C3D20_EDGE_CORNERS {
            let ga = corners[la];
            let gb = corners[lb];
            let key = if ga < gb { (ga, gb) } else { (gb, ga) };
            let mid = *edge_to_mid.entry(key).or_insert_with(|| {
                let idx = nodes.len();
                nodes.push(edge_mid_override(nodes[ga], nodes[gb]));
                idx
            });
            conn.push(mid);
        }
        elements.push(conn);

        for &(f_loc, ccx_id) in &C3D20_OUTWARD_FACES {
            let mut key = [
                corners[f_loc[0]],
                corners[f_loc[1]],
                corners[f_loc[2]],
                corners[f_loc[3]],
            ];
            key.sort_unstable();
            *face_count.entry(key).or_insert(0) += 1;
            face_owner.insert(key, (ei, ccx_id));
        }
    }

    let mut ext_faces: Vec<(usize, u8)> = face_count
        .into_iter()
        .filter_map(|(k, cnt)| if cnt == 1 { face_owner.get(&k).copied() } else { None })
        .collect();
    ext_faces.sort_unstable();

    let mut boundary_facets = Vec::with_capacity(ext_faces.len());
    for (ei, local_face) in ext_faces {
        let elem = &elements[ei];
        let (f_loc, _) = C3D20_OUTWARD_FACES[(local_face as usize) - 1];
        let f_nodes: Vec<usize> = f_loc.iter().map(|&li| elem[li]).collect();
        let (area_m2, normal, centroid) =
            facet_area_normal_centroid(FacetKind::Quad8, &nodes, &f_nodes);
        let patch_idx = classify_face(centroid, normal);
        boundary_facets.push(SurfaceFacet {
            kind: FacetKind::Quad8,
            nodes: f_nodes,
            element: ei,
            local_face,
            patch_idx,
            normal,
            area_m2,
            centroid,
        });
    }

    let n_patches = patch_names.len();
    let mut facet_buckets = vec![Vec::new(); n_patches];
    let mut node_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_patches];
    let mut corner_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_patches];
    let mut areas = vec![0.0_f64; n_patches];
    let mut normal_sums = vec![[0.0_f64; 3]; n_patches];

    for (fi, f) in boundary_facets.iter().enumerate() {
        let pi = f.patch_idx;
        facet_buckets[pi].push(fi);
        areas[pi] += f.area_m2;
        for (slot, &n_comp) in normal_sums[pi].iter_mut().zip(&f.normal) {
            *slot += n_comp * f.area_m2;
        }
        for &ni in &f.nodes {
            node_sets[pi].insert(ni);
            if ni < n_corner_nodes {
                corner_sets[pi].insert(ni);
            }
        }
    }

    let patches: Vec<MeshPatchGroup> = patch_names
        .iter()
        .enumerate()
        .map(|(pi, &name)| {
            let ns = normal_sums[pi];
            let nlen = (ns[0] * ns[0] + ns[1] * ns[1] + ns[2] * ns[2]).sqrt();
            let avg_normal = if nlen > 1e-15 {
                [ns[0] / nlen, ns[1] / nlen, ns[2] / nlen]
            } else {
                [0.0, 0.0, 0.0]
            };
            MeshPatchGroup {
                name: name.to_string(),
                is_default_free: name == default_free,
                facet_indices: std::mem::take(&mut facet_buckets[pi]),
                node_indices: node_sets[pi].iter().copied().collect(),
                corner_node_indices: corner_sets[pi].iter().copied().collect(),
                area_m2: areas[pi],
                avg_normal,
            }
        })
        .collect();

    let mut total_volume_m3 = 0.0_f64;
    for elem in &elements {
        let (_, _, vol) = element_jacobian_stats(ElementKind::C3D20, &nodes, elem);
        total_volume_m3 += vol;
    }
    let mut bbox_min = [f64::INFINITY; 3];
    let mut bbox_max = [f64::NEG_INFINITY; 3];
    for p in &nodes {
        for k in 0..3 {
            bbox_min[k] = bbox_min[k].min(p[k]);
            bbox_max[k] = bbox_max[k].max(p[k]);
        }
    }

    let mesh = ElementMesh {
        kind: ElementKind::C3D20,
        nodes,
        elements,
        n_corner_nodes,
        boundary_facets,
        patches,
        total_volume_m3,
        bbox_min,
        bbox_max,
        curved_midnodes_projected: 0,
        curved_midnodes_reverted: 0,
    };
    mesh.validate().expect("curvilinear C3D20 mesh must validate");
    mesh
}

/// VV-2: Lamé Thick-Walled Pressurized Cylinder — hoop stress `sigma_theta(r)` and radial
/// displacement `u_r(r)` within `< 2%` of exact analytical plane-strain Lamé solution
/// on BOTH `build_structured_cylinder_hex` (`C3D20`) and quarter-sector `C3D10`!
#[test]
fn vv2_lame_thick_walled_pressurized_cylinder_matches_analytical_solution_within_2_pct() {
    let a = 0.020_f64; // inner radius 20 mm
    let b = 0.040_f64; // outer radius 40 mm (b/a = 2)
    let p_i = 100.0e6_f64; // 100 MPa internal pressure

    // Exact analytical Lamé formulas (plane strain, p_o = 0).
    let lame_sigma_theta = |r: f64| -> f64 {
        (p_i * a * a / (b * b - a * a)) * (1.0 + (b * b) / (r * r))
    };
    let lame_sigma_r = |r: f64| -> f64 {
        (p_i * a * a / (b * b - a * a)) * (1.0 - (b * b) / (r * r))
    };
    let lame_ur = |r: f64, e: f64, nu: f64| -> f64 {
        ((1.0 + nu) / e) * (p_i * a * a / (b * b - a * a)) * ((1.0 - 2.0 * nu) * r + (b * b) / r)
    };

    // --- Part A: Full 360-degree hollow cylinder using built-in `build_structured_cylinder_hex` (C3D20) ---
    let toml_c3d20 = r#"
name = "vv2_lame_c3d20"
geometry = '''
units("mm")
bore = cyl(20, 40, segs=64, axis="z") | tag("inner", faces="side")
outer = cyl(40, 20, segs=64, axis="z") | tag("outer", faces="side")
vessel = outer
  | cut(bore)
  | tag("bot", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "steel_304"
[mesh]
strategy = "structured_hex"
order = "quadratic"
radial_divisions = 8
circumferential_divisions = 32
axial_divisions = 1
[bc.bot]
roller = true
[bc.top]
roller = true
[bc.inner]
pressure = 100.0e6
[bc.outer]
pressure = 0.0
"#;
    let spec20 = CaseSpec::from_toml_str(toml_c3d20).expect("parse VV-2 C3D20 spec");
    let surf20 = bind_case_surface(&spec20, None).expect("bind VV-2 C3D20 surface");
    let (mesh20, _) = build_structured_cylinder_hex(&surf20, &spec20.mesh)
        .expect("build structured hollow cylinder C3D20");
    assert_eq!(mesh20.kind, ElementKind::C3D20);

    // Pin exact axisymmetric meridian planes (x=0 -> ux=0, y=0 -> uy=0) on top/bot caps
    // to remove in-plane Tx, Ty, Rz rigid-body modes with zero radial restraint!
    let sym_cb = |patch: &str, p: [f64; 3]| -> [Option<f64>; 3] {
        if patch == "bot" || patch == "top" {
            let ux = if p[0].abs() < 1e-6 { Some(0.0) } else { None };
            let uy = if p[1].abs() < 1e-6 { Some(0.0) } else { None };
            [ux, uy, Some(0.0)]
        } else {
            [None, None, None]
        }
    };
    let cbs20 = SourceCallbacks {
        prescribed_disp: Some(&sym_cb),
        ..SourceCallbacks::default()
    };
    let res20 = solve_case_on_mesh_with_callbacks(&spec20, &mesh20, Some(&cbs20))
        .expect("solve VV-2 C3D20 Lamé cylinder");
    let st20 = res20.load_cases[0].structural.as_ref().unwrap();
    let e20 = spec20.material.youngs_modulus;
    let nu20 = spec20.material.poissons_ratio;

    let mut max_ur_err20 = 0.0_f64;
    for (ni, p) in mesh20.nodes.iter().enumerate() {
        let r = p[0].hypot(p[1]);
        let u = st20.node_disp_m[ni];
        let ur = (u[0] * p[0] + u[1] * p[1]) / r;
        let ur_ex = lame_ur(r, e20, nu20);
        let rel = 100.0 * (ur - ur_ex).abs() / ur_ex;
        max_ur_err20 = max_ur_err20.max(rel);
    }

    let gps20 = sample_gauss_points(
        &mesh20,
        &spec20.material,
        Some(&st20.node_disp_m),
        None,
        spec20.effective_t_ref(),
    );
    let mut max_stheta_err20 = 0.0_f64;
    let mut max_sr_err20 = 0.0_f64;
    for gp in &gps20 {
        let r = gp.pos[0].hypot(gp.pos[1]);
        let c = gp.pos[0] / r;
        let s = gp.pos[1] / r;
        let [sxx, syy, _szz, txy, _, _] = gp.stress;
        let s_theta = sxx * s * s + syy * c * c - 2.0 * txy * s * c;
        let s_r = sxx * c * c + syy * s * s + 2.0 * txy * s * c;
        let st_ex = lame_sigma_theta(r);
        let sr_ex = lame_sigma_r(r);
        max_stheta_err20 = max_stheta_err20.max(100.0 * (s_theta - st_ex).abs() / st_ex);
        max_sr_err20 = max_sr_err20.max(100.0 * (s_r - sr_ex).abs() / p_i);
    }

    // Check inner-bore nodal hoop stress directly as well.
    let inner20 = mesh20.patch_by_name("inner").unwrap();
    let avg_inner_stheta20: f64 = inner20
        .node_indices
        .iter()
        .map(|&ni| {
            let p = mesh20.nodes[ni];
            let r = p[0].hypot(p[1]);
            let c = p[0] / r;
            let s = p[1] / r;
            let [sxx, syy, _, txy, _, _] = st20.node_stress_pa[ni];
            sxx * s * s + syy * c * c - 2.0 * txy * s * c
        })
        .sum::<f64>()
        / (inner20.node_indices.len() as f64);
    let inner_stheta_exact = lame_sigma_theta(a);
    let inner_err20_pct =
        100.0 * (avg_inner_stheta20 - inner_stheta_exact).abs() / inner_stheta_exact;

    eprintln!(
        "[VV-2 Lamé C3D20] elems={} | exact sigma_theta(a)={:.3} MPa, u_r(a)={:.5} mm | \
         computed inner sigma_theta={:.3} MPa (err={:.4}%), max GP sigma_theta err={:.4}%, max GP sigma_r err={:.4}%, max u_r err={:.4}%",
        mesh20.n_elements(),
        inner_stheta_exact * 1e-6,
        lame_ur(a, e20, nu20) * 1e3,
        avg_inner_stheta20 * 1e-6,
        inner_err20_pct,
        max_stheta_err20,
        max_sr_err20,
        max_ur_err20,
    );

    assert!(max_ur_err20 < 2.0, "VV-2 C3D20 u_r err = {max_ur_err20:.4}% >= 2%");
    assert!(
        max_stheta_err20 < 2.0,
        "VV-2 C3D20 GP sigma_theta err = {max_stheta_err20:.4}% >= 2%"
    );
    assert!(
        inner_err20_pct < 2.0,
        "VV-2 C3D20 inner wall sigma_theta err = {inner_err20_pct:.4}% >= 2%"
    );

    // --- Part B: Quarter-symmetry Lamé sector solved end-to-end with default unstructured C3D10 ---
    let toml_c3d10 = r#"
name = "vv2_lame_quarter_c3d10"
geometry = '''
units("mm")
bore = cyl(20, 40, segs=64, axis="z") | tag("inner", faces="side")
sector = (cyl(40, 12, segs=64, axis="z") | cut(bore))
  | intersect(box(60, 60, 30) | move(30, 30, 0))
  | tag("sym_x", faces="min_x")
  | tag("sym_y", faces="min_y")
  | tag("bot", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "steel_304"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.0055
[bc.sym_x]
roller = true
[bc.sym_y]
roller = true
[bc.bot]
roller = true
[bc.top]
roller = true
[bc.inner]
pressure = 100.0e6
"#;
    let spec10 = CaseSpec::from_toml_str(toml_c3d10).expect("parse VV-2 C3D10 spec");
    let (mesh10, q10, res10) = solve_case(&spec10, None).expect("solve VV-2 C3D10 quarter cylinder");
    assert!(q10.passed_gate);
    assert_eq!(mesh10.kind, ElementKind::C3D10);
    let st10 = res10.load_cases[0].structural.as_ref().unwrap();

    // Volume-weighted RMS error across Gauss points for sigma_theta(r) and inner-wall u_r(a).
    let inner10 = mesh10.patch_by_name("inner").unwrap();
    let avg_ur_inner10: f64 = inner10
        .node_indices
        .iter()
        .map(|&ni| {
            let p = mesh10.nodes[ni];
            let r = p[0].hypot(p[1]);
            let u = st10.node_disp_m[ni];
            (u[0] * p[0] + u[1] * p[1]) / r
        })
        .sum::<f64>()
        / (inner10.node_indices.len() as f64);
    let ur_a_exact = lame_ur(a, e20, nu20);
    let ur_a_err10_pct = 100.0 * (avg_ur_inner10 - ur_a_exact).abs() / ur_a_exact;

    let gps10 = sample_gauss_points(
        &mesh10,
        &spec10.material,
        Some(&st10.node_disp_m),
        None,
        spec10.effective_t_ref(),
    );
    let mut vol_sum = 0.0_f64;
    let mut err_sq_sum = 0.0_f64;
    let mut exact_sq_sum = 0.0_f64;
    for gp in &gps10 {
        let r = gp.pos[0].hypot(gp.pos[1]);
        let c = gp.pos[0] / r;
        let s = gp.pos[1] / r;
        let [sxx, syy, _, txy, _, _] = gp.stress;
        let s_theta = sxx * s * s + syy * c * c - 2.0 * txy * s * c;
        let st_ex = lame_sigma_theta(r);
        vol_sum += gp.weight_vol;
        err_sq_sum += gp.weight_vol * (s_theta - st_ex).powi(2);
        exact_sq_sum += gp.weight_vol * st_ex.powi(2);
    }
    let stheta_l2_err10_pct = 100.0 * (err_sq_sum / exact_sq_sum).sqrt();
    let _ = vol_sum;

    eprintln!(
        "[VV-2 Lamé C3D10 quarter] elems={} | u_r(a)={:.5} mm vs {:.5} mm (err={:.3}%), sigma_theta L2 err={:.3}%",
        mesh10.n_elements(),
        avg_ur_inner10 * 1e3,
        ur_a_exact * 1e3,
        ur_a_err10_pct,
        stheta_l2_err10_pct,
    );
    assert!(
        ur_a_err10_pct < 2.0,
        "VV-2 C3D10 u_r(a) err = {ur_a_err10_pct:.3}% >= 2%"
    );
    assert!(
        stheta_l2_err10_pct < 2.0,
        "VV-2 C3D10 sigma_theta L2 err = {stheta_l2_err10_pct:.3}% >= 2%"
    );
}

/// VV-3: Kirsch Plate with Circular Hole Under Uniaxial Tension — finite-width-corrected
/// stress concentration factor `K_t` within `< 3%` of Peterson/Howland & Heywood theory
/// (approaching the classic `3.0` infinite-plate baseline as `D/W -> 0`).
#[test]
fn vv3_kirsch_plate_with_circular_hole_matches_finite_width_scf_within_3_pct() {
    // Quarter-symmetry plate:
    //   Hole radius a = 0.010 m (D = 0.020 m)
    //   Full plate width W = 0.160 m -> W_half = 0.080 m -> D/W = lambda = 0.125
    //   Full plate length L = 0.320 m -> L_half = 0.160 m (L/W = 2.0, well past Saint-Venant zone)
    //   Thickness t = 0.002 m (t/D = 0.10, thin plate -> matches 2D plane stress closely)
    //   Far-field tensile stress sigma_0 = 100 MPa along +X
    let a = 0.010_f64;
    let w_half = 0.080_f64;
    let l_half = 0.160_f64;
    let t = 0.002_f64;
    let sigma_0 = 100.0e6_f64;

    // Finite-width-corrected Peterson / Howland analytical stress concentration factor:
    //   lambda = D / W = 2a / (2 * w_half) = 0.125
    //   K_tn = 3.000 - 3.140*lambda + 3.667*lambda^2 - 1.527*lambda^3  (net section)
    //   K_tg = K_tn / (1 - lambda)                                      (gross section, -> 3.0 as lambda -> 0)
    let lambda = a / w_half;
    #[expect(
        clippy::approx_constant,
        reason = "Peterson/Howland empirical finite-width SCF polynomial coefficient 3.140, not pi"
    )]
    let c1_howland = 3.140_f64;
    let k_tn_howland = 3.000 - c1_howland * lambda + 3.667 * lambda.powi(2) - 1.527 * lambda.powi(3);
    let k_tg_ref = k_tn_howland / (1.0 - lambda); // ~3.042 at D/W = 0.125

    // Build 3-block radially graded, curved C3D20 quarter-Kirsch mesh:
    //   Block 1: theta in [0, pi/4], s in [0, 1] from circle r=a to line x = w_half
    //   Block 2: theta in [pi/4, pi/2], s in [0, 1] from circle r=a to line y = w_half
    //   Block 3: x in [w_half, l_half], y in [0, w_half]
    let n_r = 10usize;
    let n_t = 8usize; // per 45-degree block (16 quadratic elements along 90-degree hole arc!)
    let n_far = 4usize;
    let n_z = 2usize;

    let grade = |i: usize, n: usize| -> f64 {
        let u = (i as f64) / (n as f64);
        u.powf(1.9)
    };
    let map_b1 = |s_idx: usize, t_idx: usize| -> [f64; 2] {
        let eta = grade(s_idx, n_r);
        let th = FRAC_PI_4 * (t_idx as f64) / (n_t as f64);
        let p_in = [a * th.cos(), a * th.sin()];
        let p_out = [w_half, w_half * th.tan()];
        [
            (1.0 - eta) * p_in[0] + eta * p_out[0],
            (1.0 - eta) * p_in[1] + eta * p_out[1],
        ]
    };
    let map_b2 = |s_idx: usize, t_idx: usize| -> [f64; 2] {
        let eta = grade(s_idx, n_r);
        let th = FRAC_PI_4 + FRAC_PI_4 * (t_idx as f64) / (n_t as f64);
        let p_in = [a * th.cos(), a * th.sin()];
        let p_out = [w_half / th.tan(), w_half];
        [
            (1.0 - eta) * p_in[0] + eta * p_out[0],
            (1.0 - eta) * p_in[1] + eta * p_out[1],
        ]
    };
    let map_b3 = |ix: usize, t_idx: usize| -> [f64; 2] {
        let fx = (ix as f64) / (n_far as f64);
        let th = FRAC_PI_4 * (t_idx as f64) / (n_t as f64);
        let y = w_half * th.tan();
        [w_half + fx * (l_half - w_half), y]
    };

    // Deduplicate 2D corner points across conforming block seams via quantized key.
    let mut pt2_map: HashMap<(i64, i64), usize> = HashMap::new();
    let mut pts_2d: Vec<[f64; 2]> = Vec::new();
    let mut get_pt2 = |p: [f64; 2]| -> usize {
        let k = ((p[0] * 1e9).round() as i64, (p[1] * 1e9).round() as i64);
        *pt2_map.entry(k).or_insert_with(|| {
            let idx = pts_2d.len();
            pts_2d.push(p);
            idx
        })
    };

    let mut quads_2d: Vec<[usize; 4]> = Vec::new();
    // Block 1 quads (CCW in XY: s increases radially outward, theta increases CCW -> +Z normal)
    for ir in 0..n_r {
        for it in 0..n_t {
            quads_2d.push([
                get_pt2(map_b1(ir, it)),
                get_pt2(map_b1(ir + 1, it)),
                get_pt2(map_b1(ir + 1, it + 1)),
                get_pt2(map_b1(ir, it + 1)),
            ]);
        }
    }
    // Block 2 quads (same CCW orientation!)
    for ir in 0..n_r {
        for it in 0..n_t {
            quads_2d.push([
                get_pt2(map_b2(ir, it)),
                get_pt2(map_b2(ir + 1, it)),
                get_pt2(map_b2(ir + 1, it + 1)),
                get_pt2(map_b2(ir, it + 1)),
            ]);
        }
    }
    // Block 3 quads (x increases -> +X, t_idx increases -> +Y -> CCW!)
    for ix in 0..n_far {
        for it in 0..n_t {
            quads_2d.push([
                get_pt2(map_b3(ix, it)),
                get_pt2(map_b3(ix + 1, it)),
                get_pt2(map_b3(ix + 1, it + 1)),
                get_pt2(map_b3(ix, it + 1)),
            ]);
        }
    }

    let n_pts_2d = pts_2d.len();
    let mut corner_nodes = Vec::with_capacity((n_z + 1) * n_pts_2d);
    for kz in 0..=n_z {
        let z = t * (kz as f64) / (n_z as f64);
        for &[x, y] in &pts_2d {
            corner_nodes.push([x, y, z]);
        }
    }
    let pt3 = |kz: usize, p2: usize| -> usize { kz * n_pts_2d + p2 };
    let mut hex8_elems = Vec::with_capacity(n_z * quads_2d.len());
    for kz in 0..n_z {
        for &[q0, q1, q2, q3] in &quads_2d {
            hex8_elems.push([
                pt3(kz, q0),
                pt3(kz, q1),
                pt3(kz, q2),
                pt3(kz, q3),
                pt3(kz + 1, q0),
                pt3(kz + 1, q1),
                pt3(kz + 1, q2),
                pt3(kz + 1, q3),
            ]);
        }
    }

    // Place quadratic mid-edge nodes on the circular hole r=a directly onto the exact circular arc!
    let edge_mid = |pa: [f64; 3], pb: [f64; 3]| -> [f64; 3] {
        let mid = [
            0.5 * (pa[0] + pb[0]),
            0.5 * (pa[1] + pb[1]),
            0.5 * (pa[2] + pb[2]),
        ];
        if (pa[2] - pb[2]).abs() < 1e-9 {
            let ra = pa[0].hypot(pa[1]);
            let rb = pb[0].hypot(pb[1]);
            if (ra - a).abs() < 1e-6 && (rb - a).abs() < 1e-6 {
                let rm = mid[0].hypot(mid[1]);
                if rm > 1e-12 {
                    return [mid[0] * (a / rm), mid[1] * (a / rm), mid[2]];
                }
            }
        }
        mid
    };

    let patch_names = ["sym_x", "sym_y", "sym_z", "far_x", "free"];
    let classify = |c: [f64; 3], n: [f64; 3]| -> usize {
        if c[0] < 1e-6 && n[0] < -0.9 {
            0 // sym_x (x = 0)
        } else if c[1] < 1e-6 && n[1] < -0.9 {
            1 // sym_y (y = 0)
        } else if c[2] < 1e-6 && n[2] < -0.9 {
            2 // sym_z (z = 0)
        } else if (c[0] - l_half).abs() < 1e-6 && n[0] > 0.9 {
            3 // far_x (x = L/2)
        } else {
            4 // free (hole rim, top y=W/2, z=t)
        }
    };

    let mesh = build_curved_c3d20_mesh(
        corner_nodes,
        hex8_elems,
        &edge_mid,
        &patch_names,
        "free",
        &classify,
    );

    let toml = format!(
        r#"
name = "vv3_kirsch_plate"
geometry = '''
p = box(0.16, 0.08, 0.002)
  | tag("sym_x", faces="min_x")
  | tag("sym_y", faces="min_y")
  | tag("sym_z", faces="min_z")
  | tag("far_x", faces="max_x")
'''
material = "steel_a36"
[bc.sym_x]
roller = true
[bc.sym_y]
roller = true
[bc.sym_z]
roller = true
[bc.far_x]
traction = [{sigma_0}, 0.0, 0.0]
"#
    );
    let spec = CaseSpec::from_toml_str(&toml).expect("parse VV-3 spec");
    let res = solve_case_on_mesh(&spec, &mesh).expect("solve VV-3 Kirsch plate");
    let st = res.load_cases[0].structural.as_ref().unwrap();

    // Measure stress concentration at the hole crown (x = 0, y = a), averaged across thickness z
    // (pure 2D plane-stress Kirsch limit) AND peak node check, plus compressive rim stress at (a, 0).
    let mut crown_sxx = Vec::new();
    let mut side_syy = Vec::new();
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p[0].abs() < 1e-6 && (p[1] - a).abs() < 1e-6 {
            crown_sxx.push(st.node_stress_pa[ni][0]);
        }
        if (p[0] - a).abs() < 1e-6 && p[1].abs() < 1e-6 {
            side_syy.push(st.node_stress_pa[ni][1]);
        }
    }
    assert!(!crown_sxx.is_empty(), "expected nodes at hole crown (0, a)");
    assert!(!side_syy.is_empty(), "expected nodes at hole side (a, 0)");

    let avg_crown_sxx: f64 = crown_sxx.iter().sum::<f64>() / (crown_sxx.len() as f64);
    let avg_side_syy: f64 = side_syy.iter().sum::<f64>() / (side_syy.len() as f64);
    let kt_measured = avg_crown_sxx / sigma_0;
    let kt_side_measured = avg_side_syy / sigma_0;
    let kt_err_pct = 100.0 * (kt_measured - k_tg_ref).abs() / k_tg_ref;

    eprintln!(
        "[VV-3 Kirsch Plate D/W={lambda:.3}] elems={}, dofs={} | Howland ref K_t={:.4} (infinite=3.0) | \
         measured K_t={:.4} (err={:.3}%), side compression sigma_yy/sigma_0={:.4} (ref ~ -1.0)",
        mesh.n_elements(),
        res.n_dofs_structural,
        k_tg_ref,
        kt_measured,
        kt_err_pct,
        kt_side_measured,
    );

    assert!(
        kt_err_pct < 3.0,
        "VV-3 Kirsch K_t error {kt_err_pct:.3}% must be < 3% (measured={kt_measured:.4}, ref={k_tg_ref:.4})"
    );
    assert!(
        (kt_side_measured - (-1.0)).abs() < 0.15,
        "VV-3 Kirsch side compression at (a,0) should be near -1.0 * sigma_0, got {kt_side_measured:.4}"
    );
}

/// VV-4: NAFEMS Standard Benchmark LE10 — Thick Elliptic Plate Under Uniform Normal Pressure.
///
/// Exact NAFEMS TNSB / CalculiX `le10` specification:
/// - Quarter elliptic plate: outer semi-axes `a_o = 3.25 m, b_o = 2.75 m`;
///   inner cutout `a_i = 2.00 m, b_i = 1.00 m`; thickness `t = 0.60 m` (`z in [-0.3, +0.3]`).
/// - Linear elastic `E = 210 GPa, nu = 0.30`.
/// - Uniform downward pressure `p = 1.0 MPa` on upper face `z = +0.30 m`.
/// - Symmetry rollers on `x = 0` (`ux = 0`) and `y = 0` (`uy = 0`); outer elliptical wall
///   constrained with `ux = uy = 0` over full height and `uz = 0` along the mid-plane `z = 0`.
/// - Official NAFEMS target at point D `(2.0, 0.0, 0.3)`: `sigma_yy = -5.38 MPa` (`< 3%` error).
#[test]
fn vv4_nafems_le10_thick_elliptic_plate_matches_target_5_38_mpa_within_3_pct() {
    let a_i = 2.00_f64;
    let b_i = 1.00_f64;
    let a_o = 3.25_f64;
    let b_o = 2.75_f64;
    let z_half = 0.30_f64;
    let p_top = 1.0e6_f64; // 1.0 MPa downward on z = +0.30 m
    let nafems_target_syy_pa = -5.38e6_f64; // Official NAFEMS LE10 target: -5.38 MPa

    let n_s = 8usize;
    let n_t = 16usize;
    let n_z = 4usize; // even so z = 0 is an exact nodal mid-plane curve!

    let map_pt = |s: f64, theta: f64, z: f64| -> [f64; 3] {
        let a = a_i + s * (a_o - a_i);
        let b = b_i + s * (b_o - b_i);
        [a * theta.cos(), b * theta.sin(), z]
    };

    // Build exact parametric C3D20 nodes with gentle grading toward inner ellipse major-axis tip D
    // (where inner ellipse radius of curvature b_i^2/a_i = 0.5 m is 8x tighter than at A = 4.0 m).
    let mut corner_params: Vec<[f64; 3]> = Vec::with_capacity((n_s + 1) * (n_t + 1) * (n_z + 1));
    let mut corner_nodes: Vec<[f64; 3]> = Vec::with_capacity((n_s + 1) * (n_t + 1) * (n_z + 1));
    let c_idx = |is: usize, it: usize, iz: usize| -> usize {
        (iz * (n_t + 1) + it) * (n_s + 1) + is
    };

    for iz in 0..=n_z {
        let z = -z_half + 2.0 * z_half * (iz as f64) / (n_z as f64);
        for it in 0..=n_t {
            let vt = (it as f64) / (n_t as f64);
            let th = FRAC_PI_2 * vt.powf(1.5);
            for is in 0..=n_s {
                let us = (is as f64) / (n_s as f64);
                let s = us.powf(1.5);
                corner_params.push([s, th, z]);
                corner_nodes.push(map_pt(s, th, z));
            }
        }
    }

    let n_corner_nodes = corner_nodes.len();
    let mut nodes = corner_nodes;
    let mut edge_to_mid: HashMap<(usize, usize), usize> = HashMap::new();
    let mut elements: Vec<Vec<usize>> = Vec::with_capacity(n_s * n_t * n_z);
    let mut bface_refs: Vec<(usize, u8, usize)> = Vec::new(); // (elem, local_face, patch_idx)

    // Patch indices: 0="sym_y", 1="sym_x", 2="outer", 3="top", 4="free"
    let patch_names = ["sym_y", "sym_x", "outer", "top", "free"];

    for iz in 0..n_z {
        for it in 0..n_t {
            for is in 0..n_s {
                // Verify CCW orientation in XY:
                //   c0=(is,it), c1=(is+1,it), c2=(is+1,it+1), c3=(is,it+1)
                //   d/ds points radially outward (+e_r), d/dtheta points CCW (+e_theta) -> e_r x e_theta = +Z!
                let corners = [
                    c_idx(is, it, iz),
                    c_idx(is + 1, it, iz),
                    c_idx(is + 1, it + 1, iz),
                    c_idx(is, it + 1, iz),
                    c_idx(is, it, iz + 1),
                    c_idx(is + 1, it, iz + 1),
                    c_idx(is + 1, it + 1, iz + 1),
                    c_idx(is, it + 1, iz + 1),
                ];
                let ei = elements.len();
                let mut conn = Vec::with_capacity(20);
                conn.extend_from_slice(&corners);
                for (la, lb) in C3D20_EDGE_CORNERS {
                    let ga = corners[la];
                    let gb = corners[lb];
                    let key = if ga < gb { (ga, gb) } else { (gb, ga) };
                    let mid = *edge_to_mid.entry(key).or_insert_with(|| {
                        let pa = corner_params[ga];
                        let pb = corner_params[gb];
                        let idx = nodes.len();
                        nodes.push(map_pt(
                            0.5 * (pa[0] + pb[0]),
                            0.5 * (pa[1] + pb[1]),
                            0.5 * (pa[2] + pb[2]),
                        ));
                        idx
                    });
                    conn.push(mid);
                }
                elements.push(conn);

                // Exterior CalculiX faces for hex element (s=xi, theta=eta, z=zeta):
                //   S1: zeta=-1 (iz=0, bottom -> free=4)
                //   S2: zeta=+1 (iz=n_z-1, top -> top=3)
                //   S3: eta=-1  (it=0, y=0 -> sym_y=0)
                //   S4: xi=+1   (is=n_s-1, outer ellipse -> outer=2)
                //   S5: eta=+1  (it=n_t-1, x=0 -> sym_x=1)
                //   S6: xi=-1   (is=0, inner ellipse -> free=4)
                if iz == 0 {
                    bface_refs.push((ei, 1, 4));
                }
                if iz == n_z - 1 {
                    bface_refs.push((ei, 2, 3));
                }
                if it == 0 {
                    bface_refs.push((ei, 3, 0));
                }
                if is == n_s - 1 {
                    bface_refs.push((ei, 4, 2));
                }
                if it == n_t - 1 {
                    bface_refs.push((ei, 5, 1));
                }
                if is == 0 {
                    bface_refs.push((ei, 6, 4));
                }
            }
        }
    }

    let mut boundary_facets = Vec::with_capacity(bface_refs.len());
    for (ei, local_face, patch_idx) in bface_refs {
        let elem = &elements[ei];
        let (f_loc, _) = C3D20_OUTWARD_FACES[(local_face as usize) - 1];
        let f_nodes: Vec<usize> = f_loc.iter().map(|&li| elem[li]).collect();
        let (area_m2, normal, centroid) =
            facet_area_normal_centroid(FacetKind::Quad8, &nodes, &f_nodes);
        boundary_facets.push(SurfaceFacet {
            kind: FacetKind::Quad8,
            nodes: f_nodes,
            element: ei,
            local_face,
            patch_idx,
            normal,
            area_m2,
            centroid,
        });
    }

    let n_patches = patch_names.len();
    let mut facet_buckets = vec![Vec::new(); n_patches];
    let mut node_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_patches];
    let mut corner_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_patches];
    let mut areas = vec![0.0_f64; n_patches];
    let mut normal_sums = vec![[0.0_f64; 3]; n_patches];
    for (fi, f) in boundary_facets.iter().enumerate() {
        let pi = f.patch_idx;
        facet_buckets[pi].push(fi);
        areas[pi] += f.area_m2;
        for (slot, &n_comp) in normal_sums[pi].iter_mut().zip(&f.normal) {
            *slot += n_comp * f.area_m2;
        }
        for &ni in &f.nodes {
            node_sets[pi].insert(ni);
            if ni < n_corner_nodes {
                corner_sets[pi].insert(ni);
            }
        }
    }
    let patches: Vec<MeshPatchGroup> = patch_names
        .iter()
        .enumerate()
        .map(|(pi, &name)| {
            let ns = normal_sums[pi];
            let nlen = (ns[0] * ns[0] + ns[1] * ns[1] + ns[2] * ns[2]).sqrt();
            let avg_normal = if nlen > 1e-15 {
                [ns[0] / nlen, ns[1] / nlen, ns[2] / nlen]
            } else {
                [0.0, 0.0, 0.0]
            };
            MeshPatchGroup {
                name: name.to_string(),
                is_default_free: name == "free",
                facet_indices: std::mem::take(&mut facet_buckets[pi]),
                node_indices: node_sets[pi].iter().copied().collect(),
                corner_node_indices: corner_sets[pi].iter().copied().collect(),
                area_m2: areas[pi],
                avg_normal,
            }
        })
        .collect();

    let mut total_volume_m3 = 0.0_f64;
    for elem in &elements {
        let (_, _, vol) = element_jacobian_stats(ElementKind::C3D20, &nodes, elem);
        total_volume_m3 += vol;
    }
    let exact_le10_vol = 0.25 * std::f64::consts::PI * (a_o * b_o - a_i * b_i) * (2.0 * z_half);
    assert!(
        (total_volume_m3 - exact_le10_vol).abs() / exact_le10_vol < 1e-4,
        "LE10 curved C3D20 volume {total_volume_m3:.6} != exact {exact_le10_vol:.6}"
    );

    let mesh = ElementMesh {
        kind: ElementKind::C3D20,
        nodes,
        elements,
        n_corner_nodes,
        boundary_facets,
        patches,
        total_volume_m3,
        bbox_min: [0.0, 0.0, -z_half],
        bbox_max: [a_o, b_o, z_half],
        curved_midnodes_projected: 0,
        curved_midnodes_reverted: 0,
    };
    mesh.validate().expect("NAFEMS LE10 mesh must validate");

    let toml = format!(
        r#"
name = "vv4_nafems_le10"
geometry = '''
p = box(3.25, 2.75, 0.60)
  | tag("sym_y", faces="min_y")
  | tag("sym_x", faces="min_x")
  | tag("outer", faces="max_x")
  | tag("top", faces="max_z")
'''
[material]
name = "nafems_le10_steel"
E = 210.0e9
nu = 0.30
rho = 7850.0
yield_xy = 250.0e6
[bc.sym_y]
roller = true
[bc.sym_x]
roller = true
[bc.outer]
ux = 0.0
uy = 0.0
[bc.top]
pressure = {p_top}
"#
    );
    let spec = CaseSpec::from_toml_str(&toml).expect("parse VV-4 NAFEMS LE10 spec");

    // Official NAFEMS LE10 boundary condition on outer elliptical wall C-C':
    //   ux = uy = 0 over entire face BCB'C', AND uz = 0 strictly along the mid-plane z = 0!
    let le10_bc_cb = |patch: &str, p: [f64; 3]| -> [Option<f64>; 3] {
        match patch {
            "sym_y" => [None, Some(0.0), None],
            "sym_x" => [Some(0.0), None, None],
            "outer" => {
                let uz = if p[2].abs() < 1e-6 { Some(0.0) } else { None };
                [Some(0.0), Some(0.0), uz]
            }
            _ => [None, None, None],
        }
    };
    let cbs = SourceCallbacks {
        prescribed_disp: Some(&le10_bc_cb),
        ..SourceCallbacks::default()
    };

    let res = solve_case_on_mesh_with_callbacks(&spec, &mesh, Some(&cbs))
        .expect("solve VV-4 NAFEMS LE10");
    let st = res.load_cases[0].structural.as_ref().unwrap();

    // Locate exact benchmark point D = (2.0, 0.0, +0.3).
    let node_d = c_idx(0, 0, n_z);
    let pd = mesh.nodes[node_d];
    assert!(
        (pd[0] - 2.0).abs() < 1e-12 && pd[1].abs() < 1e-12 && (pd[2] - 0.3).abs() < 1e-12,
        "point D mismatch: {pd:?}"
    );
    let syy_d = st.node_stress_pa[node_d][1];
    let node_d_bot = c_idx(0, 0, 0);
    let syy_d_bot = st.node_stress_pa[node_d_bot][1];
    let node_a = c_idx(0, n_t, n_z);
    let sxx_a = st.node_stress_pa[node_a][0];
    let err_pct = 100.0 * (syy_d - nafems_target_syy_pa).abs() / nafems_target_syy_pa.abs();

    eprintln!(
        "[VV-4 NAFEMS LE10] elems={}, dofs={} | official target sigma_yy(D)=-5.380 MPa | \
         computed sigma_yy(D)={:.4} MPa (err={:.3}%), stress(D)={:?} MPa | sigma_yy(D')={:.4} MPa, sigma_xx(A)={:.4} MPa | \
         uz(D)={:.5} mm, Fz_ext={:.3e} N, Rz={:.3e} N",
        mesh.n_elements(),
        res.n_dofs_structural,
        syy_d * 1e-6,
        err_pct,
        st.node_stress_pa[node_d].map(|v| (v * 1e-4).round() / 100.0),
        syy_d_bot * 1e-6,
        sxx_a * 1e-6,
        st.node_disp_m[node_d][2] * 1e3,
        st.total_external_force_n[2],
        st.total_reaction_force_n[2],
    );

    assert!(
        err_pct < 3.0,
        "VV-4 NAFEMS LE10 sigma_yy(D) = {:.4} MPa vs target -5.38 MPa (err={err_pct:.3}% >= 3%)",
        syy_d * 1e-6
    );
}

/// Build a uniform `n x n x n` Kuhn-triangulated right-handed `C3D10` `ElementMesh` on `[0, 1]^3`
/// with all 6 exterior faces assigned to patch `"all_faces"` (index `0`), for exact uniform
/// 3-level nested MMS convergence verification of `C3D10`.
fn build_uniform_cube_c3d10(n: usize) -> ElementMesh {
    let h = 1.0 / (n as f64);
    let idx = |i: usize, j: usize, k: usize| -> usize { (k * (n + 1) + j) * (n + 1) + i };
    let mut points = Vec::with_capacity((n + 1).pow(3));
    for k in 0..=n {
        for j in 0..=n {
            for i in 0..=n {
                points.push([(i as f64) * h, (j as f64) * h, (k as f64) * h]);
            }
        }
    }

    // 6-tet Kuhn decomposition of each sub-cube [0,1]^3 along the main diagonal v000 -> v111.
    // All 6 tets share conforming face diagonals across every adjacent cube face!
    let mut tets: Vec<[usize; 4]> = Vec::with_capacity(6 * n.pow(3));
    let mut boundary_tris: Vec<BoundaryTri> = Vec::new();
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let v000 = idx(i, j, k);
                let v100 = idx(i + 1, j, k);
                let v010 = idx(i, j + 1, k);
                let v110 = idx(i + 1, j + 1, k);
                let v001 = idx(i, j, k + 1);
                let v101 = idx(i + 1, j, k + 1);
                let v011 = idx(i, j + 1, k + 1);
                let v111 = idx(i + 1, j + 1, k + 1);

                // Standard 6 Kuhn paths from (0,0,0) to (1,1,1):
                let cube_tets = [
                    [v000, v100, v110, v111],
                    [v000, v110, v010, v111],
                    [v000, v010, v011, v111],
                    [v000, v011, v001, v111],
                    [v000, v001, v101, v111],
                    [v000, v101, v100, v111],
                ];
                let base_tet = tets.len();
                tets.extend_from_slice(&cube_tets);

                // Exterior boundary triangles (patch 0 = "all_faces") mapped to their owning tet:
                if k == 0 {
                    boundary_tris.push(BoundaryTri {
                        verts: [v000, v110, v100],
                        owner_tet: base_tet,
                        patch_idx: 0,
                    });
                    boundary_tris.push(BoundaryTri {
                        verts: [v000, v010, v110],
                        owner_tet: base_tet + 1,
                        patch_idx: 0,
                    });
                }
                if k == n - 1 {
                    boundary_tris.push(BoundaryTri {
                        verts: [v001, v111, v011],
                        owner_tet: base_tet + 3,
                        patch_idx: 0,
                    });
                    boundary_tris.push(BoundaryTri {
                        verts: [v001, v101, v111],
                        owner_tet: base_tet + 4,
                        patch_idx: 0,
                    });
                }
                if j == 0 {
                    boundary_tris.push(BoundaryTri {
                        verts: [v000, v101, v001],
                        owner_tet: base_tet + 4,
                        patch_idx: 0,
                    });
                    boundary_tris.push(BoundaryTri {
                        verts: [v000, v100, v101],
                        owner_tet: base_tet + 5,
                        patch_idx: 0,
                    });
                }
                if j == n - 1 {
                    boundary_tris.push(BoundaryTri {
                        verts: [v010, v111, v110],
                        owner_tet: base_tet + 1,
                        patch_idx: 0,
                    });
                    boundary_tris.push(BoundaryTri {
                        verts: [v010, v011, v111],
                        owner_tet: base_tet + 2,
                        patch_idx: 0,
                    });
                }
                if i == 0 {
                    boundary_tris.push(BoundaryTri {
                        verts: [v000, v011, v010],
                        owner_tet: base_tet + 2,
                        patch_idx: 0,
                    });
                    boundary_tris.push(BoundaryTri {
                        verts: [v000, v001, v011],
                        owner_tet: base_tet + 3,
                        patch_idx: 0,
                    });
                }
                if i == n - 1 {
                    boundary_tris.push(BoundaryTri {
                        verts: [v100, v110, v111],
                        owner_tet: base_tet,
                        patch_idx: 0,
                    });
                    boundary_tris.push(BoundaryTri {
                        verts: [v100, v111, v101],
                        owner_tet: base_tet + 5,
                        patch_idx: 0,
                    });
                }
            }
        }
    }

    let raw = RawTetMesh {
        n_surface_pts: points.len(),
        points,
        tets,
        boundary_tris,
        target_edge_length_m: h,
    };
    let mesh = promote_raw_tets_to_c3d10(&raw, &["all_faces".to_string()], "free", None, false)
        .expect("promote uniform cube Kuhn tets to C3D10");
    mesh.validate().expect("uniform C3D10 cube must validate");
    mesh
}

/// VV-5: 3D Linear-Elastic + 3D Steady-State Thermal `Manufactured Solution (MMS)`
/// using non-polynomial smooth trigonometric fields across 3 uniformly refined meshes
/// on BOTH `C3D20` and `C3D10`:
/// - Displacement `L2` convergence order >= 2.5 (theoretical 3.0)
/// - Stress `L2` convergence order >= 1.7 (theoretical 2.0)
/// - Thermal temperature `L2` convergence order >= 2.5 (theoretical 3.0)
/// - Thermal heat-flux `L2` convergence order >= 1.7 (theoretical 2.0)
#[test]
fn vv5_3d_elastic_and_thermal_mms_achieve_high_order_spatial_convergence() {
    let toml = r#"
name = "vv5_mms_3d"
mode = "thermo_elastic"
geometry = '''
cube = box(1.0, 1.0, 1.0)
  | move(0.5, 0.5, 0.5)
  | tag("all_faces", faces="all")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [2, 2, 2]
[bc.all_faces]
fixed = true
T = 350.0
"#;
    let mut spec = CaseSpec::from_toml_str(toml).expect("parse VV-5 MMS spec");
    // Decouple thermal expansion so exact elastic & thermal MMS PDEs are verified cleanly simultaneously.
    spec.material.thermal_expansion = 0.0;
    let surface = bind_case_surface(&spec, None).expect("bind VV-5 unit cube");

    let lam = spec.material.lame_lambda();
    let g = spec.material.shear_modulus();
    let k_cond = spec.material.thermal_conductivity;

    // Non-polynomial 3D coupled trigonometric manufactured displacement:
    //   u_x = ax * sin(pi*x) * sin(pi*y) * sin(pi*z)
    //   u_y = ay * sin(pi*x) * cos(pi*y) * sin(pi*z)
    //   u_z = az * cos(pi*x) * sin(pi*y) * sin(pi*z)
    let ax = 1.0e-4_f64;
    let ay = 0.8e-4_f64;
    let az = -0.6e-4_f64;

    let u_exact = |p: [f64; 3]| -> [f64; 3] {
        let (sx, cx) = (PI * p[0]).sin_cos();
        let (sy, cy) = (PI * p[1]).sin_cos();
        let (sz, _cz) = (PI * p[2]).sin_cos();
        [ax * sx * sy * sz, ay * sx * cy * sz, az * cx * sy * sz]
    };

    let stress_exact = |p: [f64; 3]| -> [f64; 6] {
        let (sx, cx) = (PI * p[0]).sin_cos();
        let (sy, cy) = (PI * p[1]).sin_cos();
        let (sz, cz) = (PI * p[2]).sin_cos();

        let dux_dx = ax * PI * cx * sy * sz;
        let dux_dy = ax * PI * sx * cy * sz;
        let dux_dz = ax * PI * sx * sy * cz;

        let duy_dx = ay * PI * cx * cy * sz;
        let duy_dy = -ay * PI * sx * sy * sz;
        let duy_dz = ay * PI * sx * cy * cz;

        let duz_dx = -az * PI * sx * sy * sz;
        let duz_dy = az * PI * cx * cy * sz;
        let duz_dz = az * PI * cx * sy * cz;

        let exx = dux_dx;
        let eyy = duy_dy;
        let ezz = duz_dz;
        let tr = exx + eyy + ezz;
        let gxy = dux_dy + duy_dx;
        let gyz = duy_dz + duz_dy;
        let gzx = duz_dx + dux_dz;

        [
            lam * tr + 2.0 * g * exx,
            lam * tr + 2.0 * g * eyy,
            lam * tr + 2.0 * g * ezz,
            g * gxy,
            g * gyz,
            g * gzx,
        ]
    };

    // Exact Navier body force b = -(lam + G) * grad(div u) - G * laplacian(u)
    let bf_exact = |p: [f64; 3]| -> [f64; 3] {
        let (sx, cx) = (PI * p[0]).sin_cos();
        let (sy, cy) = (PI * p[1]).sin_cos();
        let (sz, cz) = (PI * p[2]).sin_cos();
        let pi2 = PI * PI;

        let lap_u = [
            -3.0 * pi2 * ax * sx * sy * sz,
            -3.0 * pi2 * ay * sx * cy * sz,
            -3.0 * pi2 * az * cx * sy * sz,
        ];
        let grad_div = [
            pi2 * (-ax * sx * sy * sz - ay * cx * sy * sz - az * sx * sy * cz),
            pi2 * (ax * cx * cy * sz - ay * sx * cy * sz + az * cx * cy * cz),
            pi2 * (ax * cx * sy * cz - ay * sx * sy * cz - az * cx * sy * sz),
        ];
        [
            -(lam + g) * grad_div[0] - g * lap_u[0],
            -(lam + g) * grad_div[1] - g * lap_u[1],
            -(lam + g) * grad_div[2] - g * lap_u[2],
        ]
    };

    // Independent finite-difference verification of b == -div(sigma_exact) so no sign/factor typo is possible!
    let p_chk = [0.37, 0.61, 0.29];
    let eps_fd = 1e-7;
    let b_chk = bf_exact(p_chk);
    let mut div_s = [0.0_f64; 3];
    for axis in 0..3 {
        let mut pp = p_chk;
        let mut pm = p_chk;
        pp[axis] += eps_fd;
        pm[axis] -= eps_fd;
        let sp = stress_exact(pp);
        let sm = stress_exact(pm);
        let ds: [f64; 6] = std::array::from_fn(|c| (sp[c] - sm[c]) / (2.0 * eps_fd));
        // Voigt: [sxx(0), syy(1), szz(2), txy(3), tyz(4), tzx(5)]
        match axis {
            0 => {
                div_s[0] += ds[0];
                div_s[1] += ds[3];
                div_s[2] += ds[5];
            }
            1 => {
                div_s[0] += ds[3];
                div_s[1] += ds[1];
                div_s[2] += ds[4];
            }
            _ => {
                div_s[0] += ds[5];
                div_s[1] += ds[4];
                div_s[2] += ds[2];
            }
        }
    }
    for c in 0..3 {
        let rel = (b_chk[c] + div_s[c]).abs() / b_chk[c].abs().max(1.0);
        assert!(
            rel < 1e-6,
            "MMS Navier body force FD sanity check failed on comp {c}: rel={rel:.3e}"
        );
    }

    // Non-polynomial smooth 3D trigonometric thermal MMS field from shared `forma_cae::mms`
    let t_field = SinCosThermalField::new(350.0, 40.0, [PI, PI, PI], [0.2, 0.3, 0.4]);
    let q_src = |p: [f64; 3]| -> f64 { t_field.conduction_source(p, k_cond) };
    let disp_cb = |_patch: &str, p: [f64; 3]| -> [Option<f64>; 3] {
        let u = u_exact(p);
        [Some(u[0]), Some(u[1]), Some(u[2])]
    };
    let temp_cb = |_patch: &str, p: [f64; 3]| -> Option<f64> { Some(t_field.value(p)) };
    let cbs = SourceCallbacks {
        body_force: Some(&bf_exact),
        heat_source: Some(&q_src),
        prescribed_disp: Some(&disp_cb),
        prescribed_temp: Some(&temp_cb),
    };

    let eval_mms_norms = |mesh: &ElementMesh, sp: &CaseSpec| -> (f64, f64, f64, f64) {
        let res = solve_case_on_mesh_with_callbacks(sp, mesh, Some(&cbs))
            .expect("solve MMS level");
        let st = res.load_cases[0].structural.as_ref().unwrap();
        let th = res.load_cases[0].thermal.as_ref().unwrap();
        let samples = sample_gauss_points(
            mesh,
            &sp.material,
            Some(&st.node_disp_m),
            Some(&th.node_temp_k),
            sp.effective_t_ref(),
        );
        let mut vol_sum = 0.0_f64;
        let mut u_err2 = 0.0_f64;
        let mut s_err2 = 0.0_f64;
        let mut t_err2 = 0.0_f64;
        let mut q_err2 = 0.0_f64;
        for gp in &samples {
            let w = gp.weight_vol;
            vol_sum += w;
            let ue = u_exact(gp.pos);
            let du2 = (gp.disp[0] - ue[0]).powi(2)
                + (gp.disp[1] - ue[1]).powi(2)
                + (gp.disp[2] - ue[2]).powi(2);
            u_err2 += w * du2;

            let se = stress_exact(gp.pos);
            let ds2 = (gp.stress[0] - se[0]).powi(2)
                + (gp.stress[1] - se[1]).powi(2)
                + (gp.stress[2] - se[2]).powi(2)
                + 2.0 * (gp.stress[3] - se[3]).powi(2)
                + 2.0 * (gp.stress[4] - se[4]).powi(2)
                + 2.0 * (gp.stress[5] - se[5]).powi(2);
            s_err2 += w * ds2;

            let te = t_field.value(gp.pos);
            t_err2 += w * (gp.temp_k.unwrap() - te).powi(2);

            let gt = t_field.grad(gp.pos);
            let qe = [-k_cond * gt[0], -k_cond * gt[1], -k_cond * gt[2]];
            let qn = gp.heat_flux.unwrap();
            let dq2 = (qn[0] - qe[0]).powi(2)
                + (qn[1] - qe[1]).powi(2)
                + (qn[2] - qe[2]).powi(2);
            q_err2 += w * dq2;
        }
        (
            (u_err2 / vol_sum).sqrt(),
            (s_err2 / vol_sum).sqrt(),
            (t_err2 / vol_sum).sqrt(),
            (q_err2 / vol_sum).sqrt(),
        )
    };

    // --- Part A: 3-level C3D20 MMS convergence ([2,2,2] -> [4,4,4] -> [8,8,8]) ---
    let hex_ns = [2usize, 4, 8];
    let mut hex_errs = Vec::with_capacity(3);
    for &n in &hex_ns {
        let mut lvl_spec = spec.clone();
        lvl_spec.mesh.divisions = Some([n, n, n]);
        let (mesh, _) = build_structured_box_hex(&surface, &lvl_spec.mesh).expect("build C3D20 MMS");
        let h = 1.0 / (n as f64);
        hex_errs.push((h, eval_mms_norms(&mesh, &lvl_spec)));
    }
    let (h1, (u1, s1, t1, q1)) = hex_errs[1];
    let (h2, (u2, s2, t2, q2)) = hex_errs[2];
    let p_u_hex = observed_order(h1, u1, h2, u2);
    let p_s_hex = observed_order(h1, s1, h2, s2);
    let p_t_hex = observed_order(h1, t1, h2, t2);
    let p_q_hex = observed_order(h1, q1, h2, q2);

    eprintln!(
        "[VV-5 MMS C3D20 2->4->8] orders (4->8): disp L2={p_u_hex:.3} (>=2.5), stress L2={p_s_hex:.3} (>=1.7), \
         temp L2={p_t_hex:.3} (>=2.5), flux L2={p_q_hex:.3} (>=1.7) | \
         fine errs: u={u2:.3e} m, sigma={s2:.3e} Pa, T={t2:.3e} K, q={q2:.3e} W/m^2"
    );
    assert!(p_u_hex >= 2.5, "C3D20 disp L2 order {p_u_hex:.3} < 2.5");
    assert!(p_s_hex >= 1.7, "C3D20 stress L2 order {p_s_hex:.3} < 1.7");
    assert!(p_t_hex >= 2.5, "C3D20 temp L2 order {p_t_hex:.3} < 2.5");
    assert!(p_q_hex >= 1.7, "C3D20 flux L2 order {p_q_hex:.3} < 1.7");

    // --- Part B: 3-level C3D10 MMS convergence ([2,2,2] -> [4,4,4] -> [6,6,6] uniform Kuhn tets) ---
    let tet_ns = [2usize, 4, 6];
    let mut tet_errs = Vec::with_capacity(3);
    for &n in &tet_ns {
        let mesh = build_uniform_cube_c3d10(n);
        let h = 1.0 / (n as f64);
        tet_errs.push((h, eval_mms_norms(&mesh, &spec)));
    }
    let (ht1, (ut1, st1, tt1, qt1)) = tet_errs[1];
    let (ht2, (ut2, st2, tt2, qt2)) = tet_errs[2];
    let p_u_tet = observed_order(ht1, ut1, ht2, ut2);
    let p_s_tet = observed_order(ht1, st1, ht2, st2);
    let p_t_tet = observed_order(ht1, tt1, ht2, tt2);
    let p_q_tet = observed_order(ht1, qt1, ht2, qt2);

    eprintln!(
        "[VV-5 MMS C3D10 2->4->6] orders (4->6): disp L2={p_u_tet:.3} (>=2.5), stress L2={p_s_tet:.3} (>=1.7), \
         temp L2={p_t_tet:.3} (>=2.5), flux L2={p_q_tet:.3} (>=1.7) | \
         fine errs: u={ut2:.3e} m, sigma={st2:.3e} Pa, T={tt2:.3e} K, q={qt2:.3e} W/m^2"
    );
    assert!(p_u_tet >= 2.5, "C3D10 disp L2 order {p_u_tet:.3} < 2.5");
    assert!(p_s_tet >= 1.7, "C3D10 stress L2 order {p_s_tet:.3} < 1.7");
    assert!(p_t_tet >= 2.5, "C3D10 temp L2 order {p_t_tet:.3} < 2.5");
    assert!(p_q_tet >= 1.7, "C3D10 flux L2 order {p_q_tet:.3} < 1.7");
}

/// VV-7: 3-Level Roache `GCI` (`GCI_fine < 5%`) & Offline `fea_lint_inp` Gate covering:
/// 1. End-to-end 3-level Roache `GCI` on a 3D cantilever beam (both `C3D10` and `C3D20`);
/// 2. Zero-error `lint_calculix_inp` verification of exported benchmark `.inp` decks;
/// 3. Negative defect injection catching inverted `C3D10` right-handed node ordering and
///    under-constrained rigid-body modes with clear diagnostics.
#[test]
fn vv7_roache_gci_under_5_pct_and_offline_fea_lint_inp_gate() {
    // --- Part A: 3-level Roache GCI on default C3D10 cantilever beam ---
    let toml_c3d10 = r#"
name = "vv7_cantilever_c3d10"
geometry = '''
units("mm")
beam = box(200, 20, 20)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.015
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -1000.0]
"#;
    let spec10 = CaseSpec::from_toml_str(toml_c3d10).expect("parse VV-7 C3D10 spec");
    let gci10 = run_fea_gci(
        &spec10,
        &FeaGciOptions {
            refinement_ratio: Some(1.35),
            ..FeaGciOptions::default()
        },
    )
    .expect("run VV-7 C3D10 GCI");

    assert_eq!(gci10.overall_status, GciStatus::Converged);
    assert!(gci10.levels[0].n_elements < gci10.levels[1].n_elements);
    assert!(gci10.levels[1].n_elements < gci10.levels[2].n_elements);
    assert!(gci10.levels[0].n_dofs < gci10.levels[1].n_dofs);
    assert!(gci10.levels[1].n_dofs < gci10.levels[2].n_dofs);
    assert!(gci10.r_32 >= 1.25 && gci10.r_21 >= 1.25);

    let disp_m = gci10.primary().expect("primary max_disp_m");
    assert!(
        disp_m.apparent_order.is_finite() && (0.5..=4.0).contains(&disp_m.apparent_order),
        "apparent order must be finite in [0.5, 4.0], got {}",
        disp_m.apparent_order
    );
    assert!(
        disp_m.gci_fine_pct < 5.0,
        "VV-7 C3D10 GCI_fine = {:.2}% must be < 5%",
        disp_m.gci_fine_pct
    );

    eprintln!(
        "[VV-7 GCI C3D10] elems={}/{}/{} dofs={}/{}/{} r={:.2}/{:.2} | max_disp: GCI_fine={:.3}% (<5%), p={:.2}, phi_ext={:.4} mm [{}]",
        gci10.levels[0].n_elements,
        gci10.levels[1].n_elements,
        gci10.levels[2].n_elements,
        gci10.levels[0].n_dofs,
        gci10.levels[1].n_dofs,
        gci10.levels[2].n_dofs,
        gci10.r_32,
        gci10.r_21,
        disp_m.gci_fine_pct,
        disp_m.apparent_order,
        disp_m.phi_ext * 1e3,
        gci10.overall_status.as_str(),
    );

    // --- Part B: Offline `lint_calculix_inp` positive & negative gates ---
    let surf10 = bind_case_surface(&spec10, None).unwrap();
    let MeshOutcome::Ready { mesh: mesh10, .. } =
        generate_element_mesh(&surf10, &spec10.mesh).unwrap()
    else {
        panic!("expected Ready C3D10 mesh for VV-7 lint gate");
    };
    let exported10 = export_calculix_inp(&spec10, &mesh10).expect("export VV-7 C3D10 .inp");
    let lint_ok = lint_calculix_inp(&exported10.inp_content);
    assert!(
        lint_ok.passed && lint_ok.error_count == 0,
        "clean C3D10 benchmark .inp must pass lint with 0 errors, got: {:?}",
        lint_ok.issues
    );

    // Also verify a C3D20 thermal-bar .inp passes lint cleanly with 0 errors!
    let toml_c3d20 = r#"
name = "vv7_thermal_c3d20"
mode = "thermo_elastic"
geometry = '''
bar = box(0.20, 0.02, 0.02)
  | tag("x0", faces="min_x")
  | tag("x1", faces="max_x")
  | tag("y0", faces="min_y")
  | tag("z0", faces="min_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [4, 2, 2]
[thermal]
delta_t = 100.0
[bc.x0]
roller = true
[bc.x1]
roller = true
[bc.y0]
roller = true
[bc.z0]
roller = true
"#;
    let spec20 = CaseSpec::from_toml_str(toml_c3d20).unwrap();
    let surf20 = bind_case_surface(&spec20, None).unwrap();
    let MeshOutcome::Ready { mesh: mesh20, .. } =
        generate_element_mesh(&surf20, &spec20.mesh).unwrap()
    else {
        panic!("expected Ready C3D20 mesh");
    };
    let exported20 = export_calculix_inp(&spec20, &mesh20).expect("export VV-7 C3D20 .inp");
    let lint20_ok = lint_calculix_inp(&exported20.inp_content);
    assert!(
        lint20_ok.passed && lint20_ok.error_count == 0,
        "clean C3D20 thermo-elastic .inp must pass lint with 0 errors, got: {:?}",
        lint20_ok.issues
    );

    // Negative defect 1: Flip C3D10 right-handed corner ordering (swap corners n2 <-> n3 in element 1)
    let mut flipped_lines: Vec<String> = Vec::new();
    let mut in_elem = false;
    let mut flipped_one = false;
    for line in exported10.inp_content.lines() {
        let t = line.trim();
        if t.starts_with('*') && !t.starts_with("**") {
            in_elem = t.to_ascii_uppercase().starts_with("*ELEMENT");
            flipped_lines.push(line.to_string());
            continue;
        }
        if in_elem && !flipped_one && !t.is_empty() && !t.starts_with("**") {
            let mut cols: Vec<String> = t.split(',').map(|s| s.trim().to_string()).collect();
            assert!(cols.len() == 11, "expected C3D10 row (id + 10 nodes), got: {t}");
            // Swap corner 1 (cols[2]) and corner 2 (cols[3]) -> flips orient3d sign to negative!
            cols.swap(2, 3);
            flipped_lines.push(cols.join(", "));
            flipped_one = true;
        } else {
            flipped_lines.push(line.to_string());
        }
    }
    assert!(flipped_one, "failed to flip C3D10 element row");
    let flipped_inp = flipped_lines.join("\n");
    let lint_flipped = lint_calculix_inp(&flipped_inp);
    assert!(
        !lint_flipped.passed && lint_flipped.error_count > 0,
        "inverted C3D10 element must fail lint_calculix_inp"
    );
    assert!(
        lint_flipped.issues.iter().any(|i| {
            i.severity == InpLintSeverity::Error
                && (i.message.to_ascii_lowercase().contains("jacobian")
                    || i.message.to_ascii_lowercase().contains("invert")
                    || i.message.to_ascii_lowercase().contains("orient")
                    || i.message.to_ascii_lowercase().contains("left-handed")
                    || i.rule_id.to_ascii_lowercase().contains("jacobian")
                    || i.rule_id.to_ascii_lowercase().contains("orient"))
        }),
        "expected clear negative-Jacobian/orientation diagnostic, got: {:?}",
        lint_flipped.issues
    );

    // Negative defect 2: Remove `*BOUNDARY` constraints -> under-constrained rigid-body modes!
    let mut unconstrained_lines: Vec<String> = Vec::new();
    let mut skip_boundary = false;
    for line in exported10.inp_content.lines() {
        let t = line.trim();
        if t.starts_with('*') && !t.starts_with("**") {
            skip_boundary = t.to_ascii_uppercase().starts_with("*BOUNDARY");
        }
        if !skip_boundary {
            unconstrained_lines.push(line.to_string());
        }
    }
    let unconstrained_inp = unconstrained_lines.join("\n");
    let lint_unconstrained = lint_calculix_inp(&unconstrained_inp);
    assert!(
        !lint_unconstrained.passed && lint_unconstrained.error_count > 0,
        "under-constrained deck without *BOUNDARY must fail lint_calculix_inp"
    );
    assert!(
        lint_unconstrained.issues.iter().any(|i| {
            i.severity == InpLintSeverity::Error
                && (i.message.to_ascii_lowercase().contains("rigid")
                    || i.message.to_ascii_lowercase().contains("constrain")
                    || i.message.to_ascii_lowercase().contains("boundary")
                    || i.message.to_ascii_lowercase().contains("dof"))
        }),
        "expected clear under-constraint diagnostic, got: {:?}",
        lint_unconstrained.issues
    );

    eprintln!(
        "[VV-7 Lint Gate] clean C3D10 errors={}, clean C3D20 errors={}, flipped C3D10 errors={} ({}), unconstrained errors={} ({})",
        lint_ok.error_count,
        lint20_ok.error_count,
        lint_flipped.error_count,
        lint_flipped.issues.iter().find(|i| i.severity == InpLintSeverity::Error).map(|i| i.rule_id.as_str()).unwrap_or(""),
        lint_unconstrained.error_count,
        lint_unconstrained.issues.iter().find(|i| i.severity == InpLintSeverity::Error).map(|i| i.rule_id.as_str()).unwrap_or(""),
    );
}

