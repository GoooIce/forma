//! $O(E)$ promotion of raw `forma-cae` tetrahedra into right-handed 10-node quadratic
//! `C3D10` `ElementMesh` instances (with positive-Jacobian-guarded curved mid-node
//! projection onto `SurfaceIndex`) and explicit opt-in diagnostic `C3D4` conversion.

use crate::element_mesh::shape::{
    c3d10_jacobian_det, element_jacobian_stats, facet_area_normal_centroid, C3D10_EDGE_CORNERS,
    C3D10_NODE_NAT, C3D10_OUTWARD_FACES, C3D4_OUTWARD_FACES, TET_GAUSS_4,
};
use crate::element_mesh::{
    assemble_patch_groups, compute_bbox, ElementKind, ElementMesh, FacetKind, SurfaceFacet,
};
use crate::error::{FeaError, Result};
use forma_cae::mesher::{orient3d, RawTetMesh};
use forma_cae::surface_index::SurfaceIndex;
use forma_cae::vec3::{add3, norm3, scale3, sub3};
use std::collections::{BTreeSet, HashMap};

#[inline]
fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline]
fn sorted3(a: usize, b: usize, c: usize) -> [usize; 3] {
    let mut s = [a, b, c];
    s.sort_unstable();
    s
}

/// Promote a [`RawTetMesh`] in $O(E)$ time (via shared edge-midpoint deduplication) to a
/// canonical right-handed 10-node quadratic **`C3D10`** [`ElementMesh`].
///
/// Exact CalculiX / Abaqus node ordering per element:
/// - Corners `0..4`: strictly right-handed (`orient3d(x0, x1, x2, x3) > 0`).
/// - Mid-edge nodes `4..10`: `4:(0,1)`, `5:(1,2)`, `6:(2,0)`, `7:(0,3)`, `8:(1,3)`, `9:(2,3)`.
///
/// When `curved_midnodes` is `true` and `surface` is provided, boundary mid-edge nodes are
/// projected onto the exact CAD `SurfaceIndex` **only when every incident `C3D10` element
/// retains strictly positive Gauss-point and corner Jacobians** (otherwise reverting that
/// individual edge back to its straight edge midpoint).
pub fn promote_raw_tets_to_c3d10(
    raw: &RawTetMesh,
    patch_names: &[String],
    default_free_patch: &str,
    surface: Option<&SurfaceIndex>,
    curved_midnodes: bool,
) -> Result<ElementMesh> {
    if raw.points.is_empty() || raw.tets.is_empty() {
        return Err(FeaError::MeshTopology(
            "cannot promote an empty RawTetMesh to C3D10".into(),
        ));
    }

    let n_corner_nodes = raw.points.len();
    let mut nodes: Vec<[f64; 3]> = raw.points.clone();
    let mut edge_to_mid: HashMap<(usize, usize), usize> =
        HashMap::with_capacity(raw.tets.len().saturating_mul(2));
    let mut elements: Vec<Vec<usize>> = Vec::with_capacity(raw.tets.len());
    let mut mid_incident_elems: HashMap<usize, Vec<usize>> = HashMap::new();

    for (ei, &raw_tet) in raw.tets.iter().enumerate() {
        let mut corners = raw_tet;
        let o = orient3d(
            nodes[corners[0]],
            nodes[corners[1]],
            nodes[corners[2]],
            nodes[corners[3]],
        );
        if !o.is_finite() || o == 0.0 {
            return Err(FeaError::MeshTopology(format!(
                "raw tetrahedron {ei} is degenerate (orient3d = {o})"
            )));
        }
        if o < 0.0 {
            corners.swap(1, 2);
        }

        let mut conn = Vec::with_capacity(10);
        conn.extend_from_slice(&corners);

        for (la, lb) in C3D10_EDGE_CORNERS {
            let ga = corners[la];
            let gb = corners[lb];
            let key = edge_key(ga, gb);
            let mid_idx = *edge_to_mid.entry(key).or_insert_with(|| {
                let idx = nodes.len();
                nodes.push(scale3(add3(nodes[ga], nodes[gb]), 0.5));
                idx
            });
            conn.push(mid_idx);
            mid_incident_elems.entry(mid_idx).or_default().push(ei);
        }
        elements.push(conn);
    }

    // Optional curved boundary mid-node projection with strict positive-Jacobian rollback guard.
    let mut curved_midnodes_projected = 0usize;
    let mut curved_midnodes_reverted = 0usize;

    if curved_midnodes {
        if let Some(surf) = surface {
            // Collect unique boundary edges along with the set of patches touching each edge.
            let mut boundary_edge_patches: HashMap<(usize, usize), BTreeSet<usize>> = HashMap::new();
            for bt in &raw.boundary_tris {
                for (a, b) in [
                    (bt.verts[0], bt.verts[1]),
                    (bt.verts[1], bt.verts[2]),
                    (bt.verts[2], bt.verts[0]),
                ] {
                    boundary_edge_patches
                        .entry(edge_key(a, b))
                        .or_default()
                        .insert(bt.patch_idx);
                }
            }

            // Deterministic iteration order across boundary edges.
            let mut boundary_edges: Vec<((usize, usize), BTreeSet<usize>)> =
                boundary_edge_patches.into_iter().collect();
            boundary_edges.sort_unstable_by_key(|(k, _)| *k);

            for ((ga, gb), touching_patches) in boundary_edges {
                let Some(&mid_idx) = edge_to_mid.get(&(ga, gb)) else {
                    continue;
                };
                let straight_mid = nodes[mid_idx];
                let edge_len = norm3(sub3(nodes[gb], nodes[ga]));
                if edge_len <= 1e-15 {
                    continue;
                }

                // Project onto the owning patch when strictly interior to one patch, or onto the
                // full surface when on a patch seam (keeping seam edges within tight proximity).
                let cand = if touching_patches.len() == 1 {
                    let only_patch = *touching_patches.iter().next().unwrap_or(&0);
                    surf.closest_point_on_patch(straight_mid, only_patch)
                } else {
                    surf.closest_point(straight_mid).map(|(p, d, _)| (p, d))
                };

                let Some((proj_pt, shift_dist)) = cand else {
                    continue;
                };
                // Skip planar edges already lying on the surface, and block snapping across thin walls.
                if shift_dist <= 1e-11 * edge_len {
                    continue;
                }
                if shift_dist >= 0.25 * edge_len {
                    curved_midnodes_reverted += 1;
                    continue;
                }

                // Evaluate candidate projection on EVERY incident C3D10 element.
                let Some(inc_elems) = mid_incident_elems.get(&mid_idx) else {
                    continue;
                };

                // Record baseline straight-edge positive Jacobian for each incident element.
                let mut baseline_min_jacs = Vec::with_capacity(inc_elems.len());
                for &ei in inc_elems {
                    let (min_j, _, _) =
                        element_jacobian_stats(ElementKind::C3D10, &nodes, &elements[ei]);
                    baseline_min_jacs.push(min_j);
                }

                nodes[mid_idx] = proj_pt;
                let mut all_valid = true;
                for (k, &ei) in inc_elems.iter().enumerate() {
                    if !c3d10_element_has_positive_jacobian(&nodes, &elements[ei], baseline_min_jacs[k])
                    {
                        all_valid = false;
                        break;
                    }
                }

                if all_valid {
                    curved_midnodes_projected += 1;
                } else {
                    nodes[mid_idx] = straight_mid;
                    curved_midnodes_reverted += 1;
                }
            }
        }
    }

    // Build outward-oriented 6-node quadratic boundary facets matching exact CalculiX face IDs.
    let mut boundary_facets = Vec::with_capacity(raw.boundary_tris.len());
    for bt in &raw.boundary_tris {
        let elem = &elements[bt.owner_tet];
        let target_key = sorted3(bt.verts[0], bt.verts[1], bt.verts[2]);
        let mut matched: Option<(Vec<usize>, u8)> = None;
        for &(local_nodes, ccx_face_id) in &C3D10_OUTWARD_FACES {
            let fkey = sorted3(elem[local_nodes[0]], elem[local_nodes[1]], elem[local_nodes[2]]);
            if fkey == target_key {
                let global_nodes = local_nodes.iter().map(|&li| elem[li]).collect();
                matched = Some((global_nodes, ccx_face_id));
                break;
            }
        }
        let (f_nodes, local_face) = matched.ok_or_else(|| {
            FeaError::MeshTopology(format!(
                "boundary triangle {:?} does not match any face of owner C3D10 element {}",
                bt.verts, bt.owner_tet
            ))
        })?;
        let (area_m2, normal, centroid) =
            facet_area_normal_centroid(FacetKind::Tri6, &nodes, &f_nodes);
        boundary_facets.push(SurfaceFacet {
            kind: FacetKind::Tri6,
            nodes: f_nodes,
            element: bt.owner_tet,
            local_face,
            patch_idx: bt.patch_idx,
            normal,
            area_m2,
            centroid,
        });
    }

    let patches = assemble_patch_groups(
        patch_names,
        default_free_patch,
        &boundary_facets,
        n_corner_nodes,
    );

    let mut total_volume_m3 = 0.0_f64;
    for elem in &elements {
        let (_, _, vol) = element_jacobian_stats(ElementKind::C3D10, &nodes, elem);
        total_volume_m3 += vol;
    }
    let (bbox_min, bbox_max) = compute_bbox(&nodes);

    Ok(ElementMesh {
        kind: ElementKind::C3D10,
        nodes,
        elements,
        n_corner_nodes,
        boundary_facets,
        patches,
        total_volume_m3,
        bbox_min,
        bbox_max,
        curved_midnodes_projected,
        curved_midnodes_reverted,
    })
}

/// Guard check for a single `C3D10` element after candidate mid-node projection.
/// Requires strictly positive Jacobian at all 4 Gauss points AND all 4 corners,
/// and preserves at least 10% of the straight-sided baseline minimum Jacobian.
pub(crate) fn c3d10_element_has_positive_jacobian(
    nodes: &[[f64; 3]],
    elem: &[usize],
    baseline_min_jac: f64,
) -> bool {
    let mut coords = [[0.0; 3]; 10];
    for (k, &ni) in elem.iter().enumerate().take(10) {
        coords[k] = nodes[ni];
    }
    let min_allowed = (0.10 * baseline_min_jac).max(0.0);
    for &(rst, _) in &TET_GAUSS_4 {
        let j = c3d10_jacobian_det(&coords, rst);
        if !j.is_finite() || j <= min_allowed {
            return false;
        }
    }
    for &corner_rst in &C3D10_NODE_NAT[..4] {
        let j = c3d10_jacobian_det(&coords, corner_rst);
        if !j.is_finite() || j <= min_allowed {
            return false;
        }
    }
    true
}

/// Convert a [`RawTetMesh`] into a linear 4-node **`C3D4`** [`ElementMesh`].
///
/// Strictly for explicit opt-in diagnostic / negative shear-locking V&V contrast testing;
/// never used as the default FEA mesh element.
pub fn raw_tets_to_c3d4(
    raw: &RawTetMesh,
    patch_names: &[String],
    default_free_patch: &str,
) -> Result<ElementMesh> {
    if raw.points.is_empty() || raw.tets.is_empty() {
        return Err(FeaError::MeshTopology(
            "cannot build C3D4 mesh from an empty RawTetMesh".into(),
        ));
    }

    let nodes = raw.points.clone();
    let n_corner_nodes = nodes.len();
    let mut elements = Vec::with_capacity(raw.tets.len());
    let mut total_volume_m3 = 0.0_f64;

    for (ei, &raw_tet) in raw.tets.iter().enumerate() {
        let mut corners = raw_tet;
        let o = orient3d(
            nodes[corners[0]],
            nodes[corners[1]],
            nodes[corners[2]],
            nodes[corners[3]],
        );
        if !o.is_finite() || o == 0.0 {
            return Err(FeaError::MeshTopology(format!(
                "raw tetrahedron {ei} is degenerate (orient3d = {o})"
            )));
        }
        if o < 0.0 {
            corners.swap(1, 2);
        }
        total_volume_m3 += o.abs() / 6.0;
        elements.push(corners.to_vec());
    }

    let mut boundary_facets = Vec::with_capacity(raw.boundary_tris.len());
    for bt in &raw.boundary_tris {
        let elem = &elements[bt.owner_tet];
        let target_key = sorted3(bt.verts[0], bt.verts[1], bt.verts[2]);
        let mut matched: Option<(Vec<usize>, u8)> = None;
        for &(local_nodes, ccx_face_id) in &C3D4_OUTWARD_FACES {
            let fkey = sorted3(elem[local_nodes[0]], elem[local_nodes[1]], elem[local_nodes[2]]);
            if fkey == target_key {
                let global_nodes = local_nodes.iter().map(|&li| elem[li]).collect();
                matched = Some((global_nodes, ccx_face_id));
                break;
            }
        }
        let (f_nodes, local_face) = matched.ok_or_else(|| {
            FeaError::MeshTopology(format!(
                "boundary triangle {:?} does not match any face of owner C3D4 element {}",
                bt.verts, bt.owner_tet
            ))
        })?;
        let (area_m2, normal, centroid) =
            facet_area_normal_centroid(FacetKind::Tri3, &nodes, &f_nodes);
        boundary_facets.push(SurfaceFacet {
            kind: FacetKind::Tri3,
            nodes: f_nodes,
            element: bt.owner_tet,
            local_face,
            patch_idx: bt.patch_idx,
            normal,
            area_m2,
            centroid,
        });
    }

    let patches = assemble_patch_groups(
        patch_names,
        default_free_patch,
        &boundary_facets,
        n_corner_nodes,
    );
    let (bbox_min, bbox_max) = compute_bbox(&nodes);

    Ok(ElementMesh {
        kind: ElementKind::C3D4,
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
    })
}
