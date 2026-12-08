//! Pure-Rust 3D Delaunay tetrahedral `VolumeMesh` adapter built on `forma-cae::mesher::tet`.

use crate::case_spec::MeshConfig;
use crate::error::{CfdError, Result};
use crate::patches::BoundGeometry;
use crate::volume_mesh::{CellKind, MeshPatch, VolumeMesh};
use forma_cae::mesher::tet::{generate_raw_tet_mesh, RawTetMesh, TetMeshConfig, TetMeshMode};
use std::collections::HashMap;

/// Outward-oriented face vertex indices for a positively oriented tet `[v0, v1, v2, v3]`.
const TET_OUTWARD_FACES: [[usize; 3]; 4] = [
    [1, 2, 3], // opposite v0
    [0, 3, 2], // opposite v1
    [0, 1, 3], // opposite v2
    [0, 2, 1], // opposite v3
];

/// Generate an unstructured 3D tetrahedral `VolumeMesh` (`CellKind::Tet`) from any
/// watertight `BoundGeometry`.
pub fn mesh_unstructured_tet(bound: &BoundGeometry, cfg: &MeshConfig) -> Result<VolumeMesh> {
    let surface = bound.to_bound_surface();
    let tet_cfg = TetMeshConfig {
        target_edge_length: cfg.target_edge_length,
        max_cells: cfg.max_cells,
        mode: TetMeshMode::CfdFvm,
    };
    let raw = generate_raw_tet_mesh(&surface, &tet_cfg)?;
    assemble_tet_volume_mesh(bound, raw)
}

fn assemble_tet_volume_mesh(bound: &BoundGeometry, raw: RawTetMesh) -> Result<VolumeMesh> {
    let n_cells = raw.tets.len();
    let mut face_map: HashMap<[usize; 3], Vec<(usize, [usize; 3])>> =
        HashMap::with_capacity(n_cells * 2);

    for (ci, &tet) in raw.tets.iter().enumerate() {
        for f in TET_OUTWARD_FACES {
            let tri = [tet[f[0]], tet[f[1]], tet[f[2]]];
            let key = sorted3(tri[0], tri[1], tri[2]);
            face_map.entry(key).or_default().push((ci, tri));
        }
    }

    let mut internal_faces: Vec<(usize, usize, [usize; 3])> = Vec::with_capacity(n_cells * 2);
    for entries in face_map.into_values() {
        match entries.as_slice() {
            [(c0, tri0), (c1, tri1)] => {
                if c0 < c1 {
                    internal_faces.push((*c0, *c1, *tri0));
                } else {
                    internal_faces.push((*c1, *c0, *tri1));
                }
            }
            [(_c0, _tri0)] => {}
            _ => {
                return Err(CfdError::MeshTopology(
                    "non-manifold face (>2 adjacent tets) detected during VolumeMesh assembly"
                        .into(),
                ));
            }
        }
    }

    internal_faces.sort_unstable_by_key(|&(o, n, _)| (o, n));

    let n_internal = internal_faces.len();
    let n_boundary = raw.boundary_tris.len();
    let mut faces: Vec<Vec<usize>> = Vec::with_capacity(n_internal + n_boundary);
    let mut owner: Vec<usize> = Vec::with_capacity(n_internal + n_boundary);
    let mut neighbour: Vec<usize> = Vec::with_capacity(n_internal);

    for (oc, nc, tri) in internal_faces {
        faces.push(vec![tri[0], tri[1], tri[2]]);
        owner.push(oc);
        neighbour.push(nc);
    }

    let mut patch_buckets: Vec<Vec<(Vec<usize>, usize)>> = vec![Vec::new(); bound.patches.len()];
    for bt in raw.boundary_tris {
        patch_buckets[bt.patch_idx].push((vec![bt.verts[0], bt.verts[1], bt.verts[2]], bt.owner_tet));
    }

    let mut patches = Vec::with_capacity(bound.patches.len());
    for (pi, bucket) in patch_buckets.into_iter().enumerate() {
        let start_face = faces.len();
        let n_faces = bucket.len();
        for (fverts, oc) in bucket {
            faces.push(fverts);
            owner.push(oc);
        }
        patches.push(MeshPatch {
            name: bound.patches[pi].name.clone(),
            kind: bound.patches[pi].kind,
            start_face,
            n_faces,
            area: 0.0,
        });
    }

    let cell_kinds = vec![CellKind::Tet; n_cells];
    VolumeMesh::from_topology_validated(
        raw.points, faces, owner, neighbour, n_cells, cell_kinds, patches,
    )
}

#[inline]
fn sorted3(a: usize, b: usize, c: usize) -> [usize; 3] {
    let mut s = [a, b, c];
    if s[0] > s[1] {
        s.swap(0, 1);
    }
    if s[1] > s[2] {
        s.swap(1, 2);
    }
    if s[0] > s[1] {
        s.swap(0, 1);
    }
    s
}
