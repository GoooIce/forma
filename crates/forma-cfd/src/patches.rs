//! `Forma-Pipe` geometry evaluation, `Boundary Patch` resolution, overlap checking,
//! default `wall` fallback with area reporting, and multi-solid ASCII STL export,
//! delegated to `forma-cae::patches`.

use crate::case_spec::{BoundaryPatchSpec, CaseSpec, LengthUnit, PatchKind};
use crate::error::{CfdError, Result};
use forma_cae::patches::{
    bind_surface_patches, eval_geometry_source, BoundSurface, BoundSurfacePatch, PatchQuery,
};
use forma_core::export::write_stl_ascii_tagged_bytes;
use forma_core::{FaceSelector, PolyMesh};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A resolved `Boundary Patch` mapped onto surface mesh faces in SI metres.
#[derive(Debug, Clone)]
pub struct BoundPatch {
    pub name: String,
    pub kind: PatchKind,
    pub face_indices: Vec<usize>,
    pub area_m2: f64,
    pub area_fraction: f64,
    pub is_default_fallback: bool,
    pub spec: BoundaryPatchSpec,
}

/// Compact serializable summary of a single resolved `Boundary Patch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchSummary {
    pub name: String,
    pub kind: PatchKind,
    pub face_count: usize,
    pub area_m2: f64,
    pub area_fraction: f64,
    pub is_default_fallback: bool,
}

/// Compact serializable summary of geometry & `Boundary Patch` binding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchBindingSummary {
    pub source_unit: LengthUnit,
    pub scale_to_meters: f64,
    pub vertex_count: usize,
    pub face_count: usize,
    pub volume_m3: f64,
    pub total_surface_area_m2: f64,
    pub bbox_min_m: [f64; 3],
    pub bbox_max_m: [f64; 3],
    pub patches: Vec<PatchSummary>,
    pub untagged_fallback_faces: usize,
    pub untagged_fallback_area_m2: f64,
    pub untagged_fallback_area_fraction: f64,
}

/// Watertight SI-metre surface mesh bound to non-overlapping `Boundary Patches`.
#[derive(Debug, Clone)]
pub struct BoundGeometry {
    pub mesh: PolyMesh,
    pub source_unit: LengthUnit,
    pub scale_to_meters: f64,
    pub volume_m3: f64,
    pub total_surface_area_m2: f64,
    pub patches: Vec<BoundPatch>,
    pub face_patch: Vec<usize>,
    pub untagged_fallback_faces: usize,
    pub untagged_fallback_area_m2: f64,
    pub untagged_fallback_area_fraction: f64,
}

impl BoundGeometry {
    /// Convert into domain-neutral [`BoundSurface`] for shared `forma-cae` mesher routines.
    pub(crate) fn to_bound_surface(&self) -> BoundSurface {
        BoundSurface {
            mesh: self.mesh.clone(),
            source_unit: self.source_unit,
            scale_to_meters: self.scale_to_meters,
            volume_m3: self.volume_m3,
            total_surface_area_m2: self.total_surface_area_m2,
            patches: self
                .patches
                .iter()
                .map(|p| BoundSurfacePatch {
                    name: p.name.clone(),
                    face_indices: p.face_indices.clone(),
                    area_m2: p.area_m2,
                    area_fraction: p.area_fraction,
                    is_default_fallback: p.is_default_fallback,
                })
                .collect(),
            face_patch: self.face_patch.clone(),
            untagged_fallback_faces: self.untagged_fallback_faces,
            untagged_fallback_area_m2: self.untagged_fallback_area_m2,
            untagged_fallback_area_fraction: self.untagged_fallback_area_fraction,
        }
    }

    /// Build a compact serializable summary of the bound geometry and patch areas.
    pub fn summary(&self) -> PatchBindingSummary {
        let bb = self.mesh.aabb();
        PatchBindingSummary {
            source_unit: self.source_unit,
            scale_to_meters: self.scale_to_meters,
            vertex_count: self.mesh.verts.len(),
            face_count: self.mesh.faces.len(),
            volume_m3: self.volume_m3,
            total_surface_area_m2: self.total_surface_area_m2,
            bbox_min_m: [bb.min.x, bb.min.y, bb.min.z],
            bbox_max_m: [bb.max.x, bb.max.y, bb.max.z],
            patches: self
                .patches
                .iter()
                .map(|p| PatchSummary {
                    name: p.name.clone(),
                    kind: p.kind,
                    face_count: p.face_indices.len(),
                    area_m2: p.area_m2,
                    area_fraction: p.area_fraction,
                    is_default_fallback: p.is_default_fallback,
                })
                .collect(),
            untagged_fallback_faces: self.untagged_fallback_faces,
            untagged_fallback_area_m2: self.untagged_fallback_area_m2,
            untagged_fallback_area_fraction: self.untagged_fallback_area_fraction,
        }
    }

    /// Look up a resolved `Boundary Patch` by name.
    pub fn patch_by_name(&self, name: &str) -> Option<&BoundPatch> {
        self.patches.iter().find(|p| p.name == name)
    }

    /// Export the SI-metre surface mesh as multi-solid ASCII STL grouped by `Boundary Patch`.
    pub fn export_tagged_stl_bytes(&self) -> Result<Vec<u8>> {
        let patch_names: Vec<&str> = self.patches.iter().map(|p| p.name.as_str()).collect();
        let default_wall = self
            .patches
            .iter()
            .find(|p| p.is_default_fallback)
            .map(|p| p.name.as_str())
            .unwrap_or("wall");
        write_stl_ascii_tagged_bytes(&self.mesh, &patch_names, default_wall)
            .map_err(CfdError::Export)
    }

    /// Write multi-solid ASCII STL grouped by `Boundary Patch` to a file.
    pub fn export_tagged_stl(&self, path: &Path) -> Result<()> {
        let bytes = self.export_tagged_stl_bytes()?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

/// Parse a `FaceSelector` expression supporting `FaceSelector::parse_simple` plus
/// `|` (OR), `&` (AND), and leading `!` (NOT) combinators.
pub fn parse_face_selector(expr: &str) -> Result<FaceSelector> {
    forma_cae::patches::parse_face_selector(expr).map_err(CfdError::from)
}

/// Evaluate a `CaseSpec`'s geometry source and bind all `Boundary Patches`.
pub fn bind_case_geometry(spec: &CaseSpec, base_dir: Option<&Path>) -> Result<BoundGeometry> {
    spec.validate()?;
    let (mesh, effective_unit) = eval_geometry_source(&spec.geometry, spec.unit, base_dir)?;
    bind_mesh_patches(mesh, effective_unit, spec)
}

/// Bind `Boundary Patches` onto an already-constructed `PolyMesh` in the given coordinate unit.
pub fn bind_mesh_patches(
    mesh: PolyMesh,
    unit: LengthUnit,
    spec: &CaseSpec,
) -> Result<BoundGeometry> {
    spec.validate()?;

    let queries: Vec<PatchQuery> = spec
        .patches
        .iter()
        .map(|p| PatchQuery {
            name: p.name.clone(),
            tag: p.tag.clone(),
            selector: p.selector.clone(),
        })
        .collect();

    let surface = bind_surface_patches(mesh, unit, &queries, &spec.default_wall_patch)?;

    // Preserve CFD invariant: if an explicit patch shares `default_wall_patch`'s name and
    // received untagged fallback faces, its kind must be `PatchKind::Wall`.
    if surface.untagged_fallback_faces > 0 {
        if let Some(existing) = spec
            .patches
            .iter()
            .find(|p| p.name == spec.default_wall_patch)
        {
            if existing.kind != PatchKind::Wall {
                return Err(CfdError::PatchBinding(format!(
                    "default fallback patch '{}' is declared with kind {:?}, expected wall",
                    spec.default_wall_patch, existing.kind
                )));
            }
        }
    }

    let bound_patches: Vec<BoundPatch> = surface
        .patches
        .into_iter()
        .enumerate()
        .map(|(pi, sp)| {
            if let Some(pspec) = spec.patches.get(pi) {
                BoundPatch {
                    name: sp.name,
                    kind: pspec.kind,
                    face_indices: sp.face_indices,
                    area_m2: sp.area_m2,
                    area_fraction: sp.area_fraction,
                    is_default_fallback: sp.is_default_fallback,
                    spec: pspec.clone(),
                }
            } else {
                let fallback_name = sp.name.clone();
                BoundPatch {
                    name: sp.name,
                    kind: PatchKind::Wall,
                    face_indices: sp.face_indices,
                    area_m2: sp.area_m2,
                    area_fraction: sp.area_fraction,
                    is_default_fallback: sp.is_default_fallback,
                    spec: BoundaryPatchSpec {
                        name: fallback_name,
                        kind: PatchKind::Wall,
                        tag: None,
                        selector: None,
                        velocity: None,
                        velocity_magnitude: None,
                        pressure: None,
                        temperature: None,
                        heat_flux: None,
                        slip: false,
                        hook: None,
                    },
                }
            }
        })
        .collect();

    Ok(BoundGeometry {
        mesh: surface.mesh,
        source_unit: surface.source_unit,
        scale_to_meters: surface.scale_to_meters,
        volume_m3: surface.volume_m3,
        total_surface_area_m2: surface.total_surface_area_m2,
        patches: bound_patches,
        face_patch: surface.face_patch,
        untagged_fallback_faces: surface.untagged_fallback_faces,
        untagged_fallback_area_m2: surface.untagged_fallback_area_m2,
        untagged_fallback_area_fraction: surface.untagged_fallback_area_fraction,
    })
}
