use forma_cfd::{CellKind, CfdError, MeshPatch, PatchKind, VolumeMesh};

/// Build a canonical 2-hex-cell mesh along +X:
/// Cell 0 = [0, 1] x [0, 0.5] x [0, 0.25]  (V = 0.125)
/// Cell 1 = [1, 2] x [0, 0.5] x [0, 0.25]  (V = 0.125)
/// Internal face 0 at x=1 (owner=0, neighbour=1, normal=+X).
/// Boundary faces:
///   inlet  (x=0): face 1
///   outlet (x=2): face 2
///   wall   (y=0, y=0.5, z=0, z=0.25 on both cells): faces 3..11 (8 faces)
fn make_two_hex_mesh() -> VolumeMesh {
    let ly = 0.5;
    let lz = 0.25;
    // 3 x-planes (x = 0, 1, 2), each with 4 corners: (y=0,z=0), (y=ly,z=0), (y=ly,z=lz), (y=0,z=lz)
    let points = vec![
        // x = 0 (indices 0..4)
        [0.0, 0.0, 0.0],
        [0.0, ly, 0.0],
        [0.0, ly, lz],
        [0.0, 0.0, lz],
        // x = 1 (indices 4..8)
        [1.0, 0.0, 0.0],
        [1.0, ly, 0.0],
        [1.0, ly, lz],
        [1.0, 0.0, lz],
        // x = 2 (indices 8..12)
        [2.0, 0.0, 0.0],
        [2.0, ly, 0.0],
        [2.0, ly, lz],
        [2.0, 0.0, lz],
    ];

    // Right-hand-rule outward normals:
    // +X normal: [p00, p10, p11, p01] => (0,ly,0) x (0,0,lz) = (+ly*lz, 0, 0)
    // -X normal: [p00, p01, p11, p10] => (-ly*lz, 0, 0)
    // -Y normal (z=0->lz, x=0->1): [0, 4, 7, 3] => (1,0,0) x (0,0,lz) = (0, -lz, 0)
    // +Y normal: [1, 2, 6, 5] => (0,0,lz) x (1,0,0) = (0, +lz, 0)
    // -Z normal: [0, 1, 5, 4] => (0,ly,0) x (1,0,0) = (0, 0, -ly)
    // +Z normal: [3, 7, 6, 2] => (1,0,0) x (0,ly,0) = (0, 0, +ly)
    let faces = vec![
        // Internal face 0: x = 1, owner=0 -> neighbour=1 (+X)
        vec![4, 5, 6, 7],
        // Patch 0: inlet (x = 0, -X)
        vec![0, 3, 2, 1],
        // Patch 1: outlet (x = 2, +X)
        vec![8, 9, 10, 11],
        // Patch 2: wall (8 faces: 4 on cell 0, 4 on cell 1)
        vec![0, 4, 7, 3],   // cell 0, y=0 (-Y)
        vec![1, 2, 6, 5],   // cell 0, y=ly (+Y)
        vec![0, 1, 5, 4],   // cell 0, z=0 (-Z)
        vec![3, 7, 6, 2],   // cell 0, z=lz (+Z)
        vec![4, 8, 11, 7],  // cell 1, y=0 (-Y)
        vec![5, 6, 10, 9],  // cell 1, y=ly (+Y)
        vec![4, 5, 9, 8],   // cell 1, z=0 (-Z)
        vec![7, 11, 10, 6], // cell 1, z=lz (+Z)
    ];

    let owner = vec![0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1];
    let neighbour = vec![1];
    let cell_kinds = vec![CellKind::Hex, CellKind::Hex];
    let patches = vec![
        MeshPatch {
            name: "inlet".into(),
            kind: PatchKind::Inlet,
            start_face: 1,
            n_faces: 1,
            area: 0.0,
        },
        MeshPatch {
            name: "outlet".into(),
            kind: PatchKind::Outlet,
            start_face: 2,
            n_faces: 1,
            area: 0.0,
        },
        MeshPatch {
            name: "wall".into(),
            kind: PatchKind::Wall,
            start_face: 3,
            n_faces: 8,
            area: 0.0,
        },
    ];

    VolumeMesh::from_topology(points, faces, owner, neighbour, 2, cell_kinds, patches)
        .expect("construct two-hex mesh")
}

#[test]
fn two_hex_mesh_computes_exact_geometry_and_passes_validation() {
    let mesh = make_two_hex_mesh();
    let rep = mesh.validate().expect("valid two-hex mesh must validate");

    assert_eq!(rep.n_points, 12);
    assert_eq!(rep.n_cells, 2);
    assert_eq!(rep.n_internal_faces, 1);
    assert_eq!(rep.n_boundary_faces, 10);
    assert_eq!(rep.n_patches, 3);
    assert!((rep.total_volume - 0.25).abs() < 1e-12);
    assert!((rep.min_cell_volume - 0.125).abs() < 1e-12);
    assert!((rep.max_cell_volume - 0.125).abs() < 1e-12);
    assert!(rep.max_cell_divergence_ratio < 1e-12);
    assert!(rep.max_non_orthogonality_deg < 1e-9);

    // Exact cell centroids
    assert!((mesh.cell_centroids[0][0] - 0.5).abs() < 1e-12);
    assert!((mesh.cell_centroids[0][1] - 0.25).abs() < 1e-12);
    assert!((mesh.cell_centroids[0][2] - 0.125).abs() < 1e-12);
    assert!((mesh.cell_centroids[1][0] - 1.5).abs() < 1e-12);

    // Internal face area vector Sf = (+0.125, 0, 0)
    assert!((mesh.face_area_vectors[0][0] - 0.125).abs() < 1e-12);
    assert!(mesh.face_area_vectors[0][1].abs() < 1e-12);
    assert!(mesh.face_area_vectors[0][2].abs() < 1e-12);

    // Patch areas: inlet = 0.125, outlet = 0.125, wall = 2*(2*0.25 + 2*0.5) = 3.0
    assert!((mesh.patches[0].area - 0.125).abs() < 1e-12);
    assert!((mesh.patches[1].area - 0.125).abs() < 1e-12);
    assert!((mesh.patches[2].area - 3.0).abs() < 1e-12);
    assert_eq!(mesh.face_patch_index(0), None);
    assert_eq!(mesh.face_patch_index(1), Some(0));
    assert_eq!(mesh.face_patch_index(10), Some(2));
}

#[test]
fn single_tetrahedron_computes_exact_volume_and_centroid() {
    let points = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    // Outward winding:
    // z=0 face (-Z): [0, 2, 1] -> (0,1,0)x(1,0,0) = (0,0,-1)
    // y=0 face (-Y): [0, 1, 3] -> (1,0,0)x(0,0,1) = (0,-1,0)
    // x=0 face (-X): [0, 3, 2] -> (0,0,1)x(0,1,0) = (-1,0,0)
    // sloped face (+1,+1,+1): [1, 2, 3] -> (-1,1,0)x(-1,0,1) = (1,1,1)
    let faces = vec![vec![0, 2, 1], vec![0, 1, 3], vec![0, 3, 2], vec![1, 2, 3]];
    let owner = vec![0, 0, 0, 0];
    let neighbour = vec![];
    let patches = vec![MeshPatch {
        name: "wall".into(),
        kind: PatchKind::Wall,
        start_face: 0,
        n_faces: 4,
        area: 0.0,
    }];

    let mesh = VolumeMesh::from_topology_validated(
        points,
        faces,
        owner,
        neighbour,
        1,
        vec![CellKind::Tet],
        patches,
    )
    .expect("valid tet mesh");

    assert!((mesh.cell_volumes[0] - (1.0 / 6.0)).abs() < 1e-12);
    for &coord in &mesh.cell_centroids[0] {
        assert!((coord - 0.25).abs() < 1e-12);
    }
    assert_eq!(CellKind::Tet.fluent_cell_type(), 2);
    assert_eq!(CellKind::Hex.fluent_cell_type(), 4);
}

#[test]
fn validator_catches_open_cell_reversed_normals_negative_volume_and_bad_patches() {
    // 1. Reversed internal face normal (flips Sf to point neighbour -> owner)
    let mut rev_internal = make_two_hex_mesh();
    rev_internal.faces[0].reverse();
    rev_internal.recompute_geometry();
    let err = rev_internal
        .validate()
        .expect_err("reversed internal face must fail");
    assert!(matches!(err, CfdError::MeshTopology(_)), "err={err:?}");

    // 2. Reversed boundary face normal
    let mut rev_boundary = make_two_hex_mesh();
    rev_boundary.faces[1].reverse();
    rev_boundary.recompute_geometry();
    let err = rev_boundary
        .validate()
        .expect_err("reversed boundary face must fail");
    assert!(matches!(err, CfdError::MeshTopology(_)), "err={err:?}");

    // 3. Inverted cell (all faces reversed -> negative volume)
    let mut inverted = make_two_hex_mesh();
    for f in &mut inverted.faces {
        f.reverse();
    }
    inverted.recompute_geometry();
    let err = inverted
        .validate()
        .expect_err("inverted cells with negative volume must fail");
    assert!(
        matches!(err, CfdError::MeshTopology(_)) && err.to_string().contains("volume"),
        "expected volume error, got {err:?}"
    );

    // 4. Open cell (drop one boundary face from wall patch)
    let mut open = make_two_hex_mesh();
    open.faces.pop();
    open.owner.pop();
    open.patches[2].n_faces -= 1;
    let open = VolumeMesh::from_topology(
        open.points,
        open.faces,
        open.owner,
        open.neighbour,
        open.n_cells,
        open.cell_kinds,
        open.patches,
    )
    .expect("construct open mesh for validation test");
    let err = open.validate().expect_err("open cell must fail validation");
    assert!(
        matches!(err, CfdError::MeshTopology(_)) && err.to_string().contains("divergence"),
        "expected divergence error, got {err:?}"
    );

    // 5. Invalid patch face range (gap between outlet and wall)
    let mut gap_patch = make_two_hex_mesh();
    gap_patch.patches[2].start_face = 4;
    gap_patch.patches[2].n_faces = 7;
    let err = gap_patch
        .validate()
        .expect_err("gapped patch slice must fail");
    assert!(
        matches!(err, CfdError::MeshTopology(_)) && err.to_string().contains("patch"),
        "expected patch slice error, got {err:?}"
    );

    // 6. Violated owner < neighbour invariant on internal face
    let mut bad_ord = make_two_hex_mesh();
    bad_ord.owner[0] = 1;
    bad_ord.neighbour[0] = 0;
    let err = bad_ord
        .validate()
        .expect_err("owner >= neighbour must fail");
    assert!(
        matches!(err, CfdError::MeshTopology(_)) && err.to_string().contains("owner"),
        "expected owner < neighbour error, got {err:?}"
    );
}
