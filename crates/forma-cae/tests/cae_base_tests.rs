//! Workspace isolation and shared primitive unit/integration tests for `forma-cae`.

use forma_cae::bridge::{
    format_shell_token, make_step, single_quote_posix, ssh_transport_args, validate_ssh, SshConfig,
};
use forma_cae::canvas::{encode_rgba_png, nice_ticks, RgbaCanvas};
use forma_cae::colormap::{rgba_to_hex, sample_colormap, Colormap};
use forma_cae::error::CaeError;
use forma_cae::expr::{CompiledExpr, HookEvalContext};
use forma_cae::gci::{compute_roache_gci, GciStatus};
use forma_cae::mms::{
    compute_weighted_field_errors, observed_order, ExactScalarField, PolynomialField,
    SinCosThermalField,
};
use forma_cae::patches::{bind_surface_patches, eval_geometry_source, PatchQuery};
use forma_cae::schema::{GeometrySpec, LengthUnit, ScriptDialect, SlicePlane};
use forma_cae::slice::{
    render_slice_grid_2d_png, render_slice_grid_2d_svg, SliceGrid2D, SliceRenderOptions,
};
use forma_cae::sparse::{
    solve_sgs_bicgstab, solve_sgs_pcg, CsrPattern, LinearSolveConfig, LinearWorkspace,
};
use forma_cae::surface_index::{find_interior_point, SurfaceIndex};
use forma_cae::toml_lite::parse_toml;
use forma_cae::util::{fmt_compact_num, sanitize_slug};
use std::collections::BTreeMap;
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
fn forma_cae_is_isolated_from_default_members_core_crates_and_adds_zero_external_deps() {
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
        members.contains(&"crates/forma-cae"),
        "crates/forma-cae must be registered in workspace.members"
    );
    assert!(
        !default_members.contains(&"crates/forma-cae"),
        "crates/forma-cae MUST remain excluded from workspace.default-members"
    );

    for core_crate in ["forma-core", "forma-lang", "forma-cli", "forma-mcp", "forma-wasm"] {
        let manifest = std::fs::read_to_string(
            root.join("crates").join(core_crate).join("Cargo.toml"),
        )
        .expect("read core crate Cargo.toml");
        assert!(
            !manifest.contains("forma-cae"),
            "core crate '{core_crate}' must not depend on forma-cae"
        );
    }

    let cae_toml =
        std::fs::read_to_string(root.join("crates/forma-cae/Cargo.toml")).expect("read cae toml");
    let cae_parsed = parse_toml(&cae_toml).expect("parse forma-cae Cargo.toml");
    let deps = cae_parsed["dependencies"]
        .as_object()
        .expect("forma-cae dependencies table");
    let allowed = ["forma-core", "forma-lang", "serde", "serde_json", "thiserror"];
    for dep in deps.keys() {
        assert!(
            allowed.contains(&dep.as_str()),
            "forma-cae must not add external dependency '{dep}'"
        );
    }
}

#[test]
fn sparse_pcg_and_bicgstab_solve_spd_and_nonsymmetric_systems() {
    // 4x4 SPD tridiagonal matrix: diag = 4, off-diag = -1.
    let mut rows = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
    let pat = CsrPattern::from_adjacency(4, &mut rows);
    let mut vals = vec![0.0; pat.nnz()];
    for i in 0..4 {
        vals[pat.diag_pos[i]] = 4.0;
        if i > 0 {
            vals[pat.entry_pos(i, i - 1).expect("lower")] = -1.0;
        }
        if i + 1 < 4 {
            vals[pat.entry_pos(i, i + 1).expect("upper")] = -1.0;
        }
    }
    let exact = [1.0, 2.0, 3.0, 4.0];
    let mut b = [0.0; 4];
    pat.matvec(&vals, &exact, &mut b);

    let mut x = [0.0; 4];
    let mut ws = LinearWorkspace::new(4);
    let cfg = LinearSolveConfig {
        max_iters: 100,
        rel_tol: 1e-12,
        abs_tol: 1e-14,
    };
    let stats = solve_sgs_pcg(&pat, &vals, &b, &mut x, &mut ws, cfg);
    assert!(stats.converged, "PCG must converge: {stats:?}");
    for i in 0..4 {
        assert!((x[i] - exact[i]).abs() < 1e-10);
    }

    // Perturb into non-symmetric diagonally dominant matrix and solve via BiCGSTAB.
    vals[pat.entry_pos(0, 1).expect("u01")] = -0.5;
    vals[pat.entry_pos(1, 0).expect("l10")] = -1.5;
    pat.matvec(&vals, &exact, &mut b);
    let mut x2 = [0.0; 4];
    let stats2 = solve_sgs_bicgstab(&pat, &vals, &b, &mut x2, &mut ws, cfg);
    assert!(stats2.converged, "BiCGSTAB must converge: {stats2:?}");
    for i in 0..4 {
        assert!((x2[i] - exact[i]).abs() < 1e-10);
    }
}

#[test]
fn gci_mms_expr_slice_canvas_and_bridge_primitives_work_end_to_end() {
    // Roache GCI on exact 2nd-order convergence phi(h) = 10 + 2*h^2.
    let h = [0.4, 0.2, 0.1];
    let phi = [10.0 + 2.0 * 0.16, 10.0 + 2.0 * 0.04, 10.0 + 2.0 * 0.01];
    let m = compute_roache_gci(h, phi, 5.0);
    assert_eq!(m.status, GciStatus::Converged);
    assert!((m.apparent_order - 2.0).abs() < 1e-6);
    assert!((m.phi_ext - 10.0).abs() < 1e-6);

    // MMS weighted norms + observed order.
    let f = SinCosThermalField::new(300.0, 10.0, [1.5, 1.0, 0.5], [0.0, 0.0, 0.0]);
    let pts = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]];
    let wts = [1.0, 2.0];
    let num = [f.value(pts[0]) + 0.01, f.value(pts[1]) - 0.02];
    let norms = compute_weighted_field_errors(&pts, &wts, &num, &f);
    assert!((norms.linf - 0.02).abs() < 1e-12);
    assert!((observed_order(0.2, 0.08, 0.1, 0.02) - 2.0).abs() < 1e-12);
    let _poly = PolynomialField::default();

    // Expression compilation & evaluation.
    let mut params = BTreeMap::new();
    params.insert("q0".to_string(), 5.0);
    let expr = CompiledExpr::parse_and_compile("q0 * (x + 2 * y)", &params).expect("compile");
    let val = expr
        .eval_checked(&HookEvalContext::from_position([1.0, 2.0, 0.0]))
        .expect("eval");
    assert!((val - 25.0).abs() < 1e-12);

    // Canvas / colormap / slice SVG & PNG rendering.
    let mut canvas = RgbaCanvas::new(64, 64, [255, 255, 255, 255]);
    canvas.fill_rect(4, 4, 20, 20, sample_colormap(0.5, Colormap::Turbo));
    let png = encode_rgba_png(64, 64, &canvas.pixels).expect("encode png");
    assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert!(rgba_to_hex(sample_colormap(0.0, Colormap::Viridis)).starts_with('#'));
    assert!(!nice_ticks(0.0, 10.0, 5).2.is_empty());

    let grid = SliceGrid2D {
        plane: SlicePlane::Xy,
        offset: 0.0,
        quantity_label: "Von Mises (MPa)".into(),
        quantity_short_name: "vm".into(),
        u_label: "X (m)".into(),
        v_label: "Y (m)".into(),
        u_bounds: (0.0, 0.1),
        v_bounds: (0.0, 0.05),
        nx: 4,
        ny: 2,
        values: vec![
            Some(10.0),
            Some(20.0),
            Some(30.0),
            None,
            Some(15.0),
            Some(25.0),
            Some(35.0),
            Some(40.0),
        ],
        min_value: 10.0,
        max_value: 40.0,
        covered_samples: 7,
        intersected_cells: 4,
    };
    let ropts = SliceRenderOptions {
        width: 320,
        height: 200,
        ..SliceRenderOptions::default()
    };
    let svg = render_slice_grid_2d_svg(&grid, &ropts).expect("svg");
    assert!(svg.contains("<svg") && svg.contains("Von Mises"));
    let slice_png = render_slice_grid_2d_png(&grid, &ropts).expect("png");
    assert_eq!(&slice_png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    // Bridge & util helpers.
    assert_eq!(sanitize_slug("", "fea_case"), "fea_case");
    assert_eq!(fmt_compact_num(12.3400), "12.34");
    assert_eq!(single_quote_posix("a'b"), "'a'\\''b'");
    assert_eq!(format_shell_token("ccx"), "ccx");
    let step = make_step("run", "ccx", vec!["-i".into(), "job".into()], None);
    assert_eq!(step.shell_preview, "ccx -i job");
    let ssh = SshConfig {
        host: "cluster.local".into(),
        user: Some("sim".into()),
        port: Some(2222),
        remote_dir: "/tmp/job".into(),
        identity_file: None,
    };
    validate_ssh(&ssh).expect("valid ssh");
    assert_eq!(ssh.destination(), "sim@cluster.local");
    assert_eq!(ssh_transport_args(&ssh, false), vec!["-p", "2222"]);
}

#[test]
fn surface_binding_bvh_ray_cast_and_multi_solid_stl_work_on_mm_part() {
    let geom = GeometrySpec {
        script: Some(
            r#"
units("mm")
part = box(20, 10, 4)
  | tag("base", faces="min_z")
  | tag("top", faces="max_z")
"#
            .into(),
        ),
        script_file: None,
        stl_file: None,
        dialect: ScriptDialect::Pipe,
        part: None,
    };
    let (mesh, unit) = eval_geometry_source(&geom, LengthUnit::Meter, None).expect("eval");
    assert_eq!(unit, LengthUnit::Millimeter);

    let queries = vec![
        PatchQuery {
            name: "base".into(),
            tag: None,
            selector: None,
        },
        PatchQuery {
            name: "top".into(),
            tag: None,
            selector: None,
        },
    ];
    let surf = bind_surface_patches(mesh, unit, &queries, "free").expect("bind");
    assert!((surf.volume_m3 - 8e-7).abs() < 1e-12);
    assert_eq!(surf.patches.len(), 3);

    // Multi-solid ASCII STL contains all three patch solids.
    let stl = String::from_utf8(surf.export_tagged_stl_bytes("free").expect("stl")).expect("utf8");
    assert!(stl.contains("solid base"));
    assert!(stl.contains("solid top"));
    assert!(stl.contains("solid free"));

    // BVH SurfaceIndex winding, distance, ray_cast, and interior point.
    let idx = SurfaceIndex::from_surface(&surf);
    let inside = find_interior_point(&idx);
    assert!(idx.winding_number(inside) > 0.99);
    assert!(idx.min_distance(inside) > 1e-3);
    let hit = idx
        .ray_cast([0.0, 0.0, 0.002 - 1e-7], [0.0, 0.0, -1.0], 1e-9)
        .expect("ray hits bottom");
    assert!((hit.dist - 0.004).abs() < 1e-5, "got dist={}", hit.dist);
    assert!((hit.normal[2] + 1.0).abs() < 1e-9);

    // BVH closest_point and closest_point_on_patch match exact box faces.
    let (cp_top, d_top, p_top) = idx.closest_point([0.0, 0.0, 0.005]).expect("closest_point");
    assert!((cp_top[2] - 0.002).abs() < 1e-9);
    assert!((d_top - 0.003).abs() < 1e-9);
    assert_eq!(surf.patches[p_top].name, "top");
    let base_idx = surf
        .patches
        .iter()
        .position(|p| p.name == "base")
        .expect("base patch");
    let (cp_base, d_base) = idx
        .closest_point_on_patch([0.0, 0.0, 0.005], base_idx)
        .expect("closest_point_on_patch");
    assert!((cp_base[2] + 0.002).abs() < 1e-9);
    assert!((d_base - 0.007).abs() < 1e-9);

    // Overlapping patches fail with CaeError::PatchOverlap.
    let (mesh2, unit2) = eval_geometry_source(&geom, LengthUnit::Meter, None).expect("eval2");
    let dup_queries = vec![
        PatchQuery {
            name: "a".into(),
            tag: None,
            selector: Some("min_z".into()),
        },
        PatchQuery {
            name: "b".into(),
            tag: None,
            selector: Some("min_z".into()),
        },
    ];
    let err = bind_surface_patches(mesh2, unit2, &dup_queries, "free")
        .expect_err("overlap must fail");
    assert!(matches!(err, CaeError::PatchOverlap { .. }));
}
