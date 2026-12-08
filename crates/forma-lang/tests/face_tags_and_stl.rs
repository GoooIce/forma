use forma_core::{
    export::write_stl_ascii_tagged_bytes,
    import::read_stl_bytes,
    invariants::MeshInvariants,
    Scene,
};
use forma_lang::{eval_script, Dialect};

fn parse_ascii_stl_solid_counts(stl: &str) -> Vec<(String, usize)> {
    let mut solids = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_tris = 0usize;
    for line in stl.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("endsolid") {
            let end_name = rest.trim();
            let start_name = cur_name.take().expect("endsolid without solid");
            assert_eq!(start_name, end_name, "solid/endsolid name mismatch");
            solids.push((start_name, cur_tris));
            cur_tris = 0;
        } else if let Some(rest) = l.strip_prefix("solid") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                assert!(cur_name.is_none(), "nested solid block");
                cur_name = Some(rest.trim().to_string());
                cur_tris = 0;
            }
        } else if l.starts_with("facet normal") {
            cur_tris += 1;
        }
    }
    assert!(cur_name.is_none(), "unterminated solid block");
    solids
}

#[test]
fn pipe_tag_and_multi_solid_ascii_stl_roundtrip() {
    let mut scene = Scene::new();
    let script = r#"
duct = cyl(0.05, 1.0, segs=32, axis="x")
  | tag("inlet", faces=min_x)
  | tag("outlet", faces="max_x")
"#;
    let obs = eval_script(&mut scene, Dialect::Pipe, script).expect("eval tagged duct");
    assert!(obs.text.contains("WT=ok"), "{}", obs.text);

    let mesh = scene.get_part("duct").expect("duct part");
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);

    let expected_tris: usize = mesh.faces.iter().map(|f| f.verts.len() - 2).sum();
    let bytes = write_stl_ascii_tagged_bytes(mesh, &["inlet", "outlet"], "wall")
        .expect("export multi-solid ASCII STL");
    let text = std::str::from_utf8(&bytes).expect("valid utf-8 ASCII STL");

    let solids = parse_ascii_stl_solid_counts(text);
    assert_eq!(solids.len(), 3, "expected inlet, outlet, wall solids: {solids:?}");
    assert_eq!(solids[0].0, "inlet");
    assert_eq!(solids[1].0, "outlet");
    assert_eq!(solids[2].0, "wall");
    assert_eq!(solids[0].1, 30, "32-gon end cap triangulates into 30 tris");
    assert_eq!(solids[1].1, 30, "32-gon end cap triangulates into 30 tris");
    assert_eq!(solids[2].1, 64, "32 quads on lateral wall triangulate into 64 tris");
    assert_eq!(solids.iter().map(|(_, n)| *n).sum::<usize>(), expected_tris);

    // Round-trip through Forma's own ASCII STL importer and verify watertightness + tags.
    let imported = read_stl_bytes(&bytes).expect("re-import multi-solid ASCII STL");
    let imp_inv = MeshInvariants::compute(&imported);
    assert!(
        imp_inv.watertight && imp_inv.non_manifold_edges == 0 && imp_inv.boundary_edges == 0,
        "re-imported ASCII STL must stay watertight: {imp_inv:?}"
    );
    let inlet_n = imported.faces.iter().filter(|f| f.has_tag("inlet")).count();
    let outlet_n = imported.faces.iter().filter(|f| f.has_tag("outlet")).count();
    let wall_n = imported.faces.iter().filter(|f| f.has_tag("wall")).count();
    assert_eq!((inlet_n, outlet_n, wall_n), (30, 30, 64));
}

#[test]
fn boolean_t_junction_preserves_patch_tags_in_ascii_stl() {
    let mut scene = Scene::new();
    let script = r#"
main_pipe = cyl(0.05, 1.0, segs=24, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
branch = cyl(0.03, 0.4, segs=24, axis="z")
  | move(0, 0, 0.2)
  | tag("branch_inlet", faces="max_z")
tee = main_pipe | add(branch)
"#;
    let obs = eval_script(&mut scene, Dialect::Pipe, script).expect("eval T-junction");
    assert!(obs.text.contains("WT=ok"), "{}", obs.text);

    let mesh = scene.get_part("tee").expect("tee part");
    let bytes = write_stl_ascii_tagged_bytes(mesh, &["inlet", "outlet", "branch_inlet"], "wall")
        .expect("export T-junction ASCII STL");
    let text = std::str::from_utf8(&bytes).expect("valid utf-8 ASCII STL");
    let solids = parse_ascii_stl_solid_counts(text);
    let names: Vec<&str> = solids.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["inlet", "outlet", "branch_inlet", "wall"]);
    for (name, count) in &solids {
        assert!(*count > 0, "solid '{name}' must have triangles");
    }

    let imported = read_stl_bytes(&bytes).expect("re-import T-junction ASCII STL");
    let imp_inv = MeshInvariants::compute(&imported);
    assert!(imp_inv.watertight && imp_inv.non_manifold_edges == 0 && imp_inv.boundary_edges == 0);
}

#[test]
fn overlapping_patch_tags_are_rejected_and_zero_match_fails() {
    let mut scene = Scene::new();
    let err = eval_script(
        &mut scene,
        Dialect::Pipe,
        r#"b = box(1, 1, 1) | tag("ghost", faces="z>10")"#,
    )
    .expect_err("zero-match selector must fail");
    assert!(err.contains("matched 0 faces"), "unexpected error: {err}");

    eval_script(
        &mut scene,
        Dialect::Pipe,
        r#"b = box(1, 1, 1) | tag("inlet", faces="min_x") | tag("outlet", faces="min_x")"#,
    )
    .expect("eval overlapping tags");
    let mesh = scene.get_part("b").expect("box part");
    let stl_err = write_stl_ascii_tagged_bytes(mesh, &["inlet", "outlet"], "wall")
        .expect_err("overlapping patch tags must error");
    assert!(stl_err.contains("overlapping patch tags"), "unexpected error: {stl_err}");
}

#[test]
fn tag_replace_and_auto_partition_mode() {
    let mut scene = Scene::new();
    eval_script(
        &mut scene,
        Dialect::Pipe,
        r#"
b = box(2, 1, 1)
  | tag("inlet", faces="min_x", replace=true)
  | tag("outlet", faces="max_x", replace=true)
"#,
    )
    .expect("eval replace tags");
    let mesh = scene.get_part("b").expect("box part");
    let inlet_faces: Vec<_> = mesh.faces.iter().filter(|f| f.has_tag("inlet")).collect();
    assert_eq!(inlet_faces.len(), 1);
    assert_eq!(inlet_faces[0].tags.as_slice(), &["inlet".to_string()]);

    let bytes = write_stl_ascii_tagged_bytes(mesh, &[], "default")
        .expect("auto-partition ASCII STL");
    let text = std::str::from_utf8(&bytes).expect("utf-8");
    let solids = parse_ascii_stl_solid_counts(text);
    let names: Vec<&str> = solids.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"inlet"));
    assert!(names.contains(&"outlet"));
    assert_eq!(solids.iter().map(|(_, n)| *n).sum::<usize>(), 12);
}
