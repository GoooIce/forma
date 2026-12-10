//! FEA `Boundary Patch` binding, `Forma-Pipe` unit inheritance, overlap rejection,
//! and untagged traction-free adiabatic surface routing.

use crate::case_spec::CaseSpec;
use crate::error::Result;
use crate::handoff::verify_handoff_mesh_extent;
pub use forma_cae::patches::{
    bind_surface_patches, eval_geometry_source, parse_face_selector, BoundSurface,
    BoundSurfacePatch, PatchQuery,
};
use std::path::Path;

/// Default `Boundary Patch` name assigned to untagged exterior faces (traction-free, adiabatic).
pub const DEFAULT_FREE_PATCH_NAME: &str = "free";

/// Evaluate the `CaseSpec` geometry (inheriting `Forma-Pipe` `units(...)` when present,
/// or using `spec.unit`, defaulting to SI metres), bind all declared non-overlapping
/// `Boundary Patches`, scale coordinates to SI metres, and route all unmatched exterior
/// faces to `spec.default_free_patch` (traction-free adiabatic).
pub fn bind_case_surface(spec: &CaseSpec, base_dir: Option<&Path>) -> Result<BoundSurface> {
    spec.validate()?;
    let (mesh, effective_unit) = eval_geometry_source(&spec.geometry, spec.unit, base_dir)?;
    if spec.geometry.stl_file.is_some() {
        if let Some(ref handoff) = spec.print_handoff {
            verify_handoff_mesh_extent(&mesh, effective_unit, handoff)?;
        }
    }
    let queries: Vec<PatchQuery> = spec
        .patches
        .iter()
        .map(|p| PatchQuery {
            name: p.name.clone(),
            tag: p.tag.clone(),
            selector: p.selector.clone(),
        })
        .collect();
    let surface = bind_surface_patches(mesh, effective_unit, &queries, &spec.default_free_patch)?;
    Ok(surface)
}
