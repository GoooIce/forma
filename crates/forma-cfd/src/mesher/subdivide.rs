//! Watertight surface long-edge pre-subdivision delegated to `forma-cae::mesher::subdivide`.

use crate::error::Result;
use crate::patches::{BoundGeometry, BoundPatch};
use forma_cae::mesher::subdivide::subdivide_surface_long_edges;

/// Subdivide long edges on a bound watertight surface mesh down to `target_edge_len` (metres)
/// while preserving watertightness, manifold topology, enclosed volume, and 100% of
/// `Boundary Patch` assignments and areas.
pub fn subdivide_long_edges(
    bound: &BoundGeometry,
    target_edge_len: f64,
) -> Result<BoundGeometry> {
    let surface = bound.to_bound_surface();
    let sub = subdivide_surface_long_edges(&surface, target_edge_len)?;

    let patches: Vec<BoundPatch> = sub
        .patches
        .into_iter()
        .zip(bound.patches.iter())
        .map(|(sp, orig)| BoundPatch {
            name: sp.name,
            kind: orig.kind,
            face_indices: sp.face_indices,
            area_m2: sp.area_m2,
            area_fraction: sp.area_fraction,
            is_default_fallback: sp.is_default_fallback,
            spec: orig.spec.clone(),
        })
        .collect();

    Ok(BoundGeometry {
        mesh: sub.mesh,
        source_unit: sub.source_unit,
        scale_to_meters: sub.scale_to_meters,
        volume_m3: sub.volume_m3,
        total_surface_area_m2: sub.total_surface_area_m2,
        patches,
        face_patch: sub.face_patch,
        untagged_fallback_faces: sub.untagged_fallback_faces,
        untagged_fallback_area_m2: sub.untagged_fallback_area_m2,
        untagged_fallback_area_fraction: sub.untagged_fallback_area_fraction,
    })
}
