//! `Forma-Pipe` geometry evaluation, `Boundary Patch` resolution, overlap checking,
//! default `wall` fallback with area reporting, and multi-solid ASCII STL export.

use crate::case_spec::{BoundaryPatchSpec, CaseSpec, LengthUnit, PatchKind};
use crate::error::{CfdError, Result};
use forma_core::export::write_stl_ascii_tagged_bytes;
use forma_core::import::import_mesh_with_opts;
use forma_core::invariants::MeshInvariants;
use forma_core::{FaceSelector, PolyMesh, Scene};
use forma_lang::eval_script;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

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
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err(CfdError::PatchBinding(
            "empty FaceSelector expression".into(),
        ));
    }
    let mut or_parts = Vec::new();
    for raw_or in trimmed.split('|') {
        let mut and_parts = Vec::new();
        for raw_and in raw_or.split('&') {
            let term = raw_and.trim();
            if term.is_empty() {
                return Err(CfdError::PatchBinding(format!(
                    "malformed FaceSelector expression '{expr}'"
                )));
            }
            let sel = if let Some(neg) = term.strip_prefix('!') {
                let inner = neg.trim();
                if inner.is_empty() {
                    return Err(CfdError::PatchBinding(format!(
                        "malformed negated FaceSelector '{expr}'"
                    )));
                }
                let parsed = FaceSelector::parse_simple(inner).map_err(|e| {
                    CfdError::PatchBinding(format!("invalid selector '{inner}': {e}"))
                })?;
                FaceSelector::Not(Box::new(parsed))
            } else {
                FaceSelector::parse_simple(term).map_err(|e| {
                    CfdError::PatchBinding(format!("invalid selector '{term}': {e}"))
                })?
            };
            and_parts.push(sel);
        }
        let combined_and = and_parts
            .into_iter()
            .reduce(|a, b| FaceSelector::And(Box::new(a), Box::new(b)))
            .ok_or_else(|| {
                CfdError::PatchBinding(format!("empty FaceSelector clause in '{expr}'"))
            })?;
        or_parts.push(combined_and);
    }
    or_parts
        .into_iter()
        .reduce(|a, b| FaceSelector::Or(Box::new(a), Box::new(b)))
        .ok_or_else(|| CfdError::PatchBinding(format!("empty FaceSelector '{expr}'")))
}

fn resolve_path(raw: &str, base_dir: Option<&Path>) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_relative() {
        if let Some(dir) = base_dir {
            return dir.join(p);
        }
    }
    p
}

/// Evaluate a `CaseSpec`'s geometry source and bind all `Boundary Patches`.
pub fn bind_case_geometry(spec: &CaseSpec, base_dir: Option<&Path>) -> Result<BoundGeometry> {
    spec.validate()?;

    if let Some(ref stl_rel) = spec.geometry.stl_file {
        let path = resolve_path(stl_rel, base_dir);
        let mesh = import_mesh_with_opts(&path, None).map_err(|e| {
            CfdError::GeometryEval(format!("failed to import '{}': {e}", path.display()))
        })?;
        return bind_mesh_patches(mesh, spec.unit, spec);
    }

    let script_src = if let Some(ref inline) = spec.geometry.script {
        inline.clone()
    } else if let Some(ref script_rel) = spec.geometry.script_file {
        let path = resolve_path(script_rel, base_dir);
        std::fs::read_to_string(&path).map_err(|e| {
            CfdError::GeometryEval(format!("failed to read '{}': {e}", path.display()))
        })?
    } else {
        return Err(CfdError::InvalidCaseSpec(
            "no geometry source specified".into(),
        ));
    };

    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene.unit = spec.unit.to_forma_unit();
    if let Some(dir) = base_dir {
        scene.fs_import_root = Some(dir.to_path_buf());
    }

    eval_script(&mut scene, spec.geometry.dialect.to_forma_dialect(), &script_src)
        .map_err(CfdError::GeometryEval)?;

    let part_name = match spec.geometry.part.as_deref() {
        Some(name) => name.to_string(),
        None => scene
            .last_part_name()
            .ok_or_else(|| {
                CfdError::GeometryEval("geometry script produced no named parts".into())
            })?
            .to_string(),
    };

    let mesh_ref = scene.get_part(&part_name).map_err(|e| {
        CfdError::GeometryEval(format!(
            "requested geometry part '{part_name}' not found in evaluated scene: {e}"
        ))
    })?;
    let mesh = (**mesh_ref).clone();

    let effective_unit = LengthUnit::from_forma_unit(scene.unit);
    bind_mesh_patches(mesh, effective_unit, spec)
}

/// Bind `Boundary Patches` onto an already-constructed `PolyMesh` in the given coordinate unit.
pub fn bind_mesh_patches(
    mut mesh: PolyMesh,
    unit: LengthUnit,
    spec: &CaseSpec,
) -> Result<BoundGeometry> {
    spec.validate()?;

    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err(CfdError::InvalidMesh(
            "surface mesh is empty (0 vertices or 0 faces)".into(),
        ));
    }

    let inv = MeshInvariants::compute(&mesh);
    if !inv.watertight || inv.non_manifold_edges > 0 || inv.boundary_edges > 0 {
        return Err(CfdError::InvalidMesh(format!(
            "CFD domain surface mesh must be watertight and manifold (watertight={}, non_manifold_edges={}, boundary_edges={})",
            inv.watertight, inv.non_manifold_edges, inv.boundary_edges
        )));
    }
    if !inv.volume.is_finite() || inv.volume <= 0.0 {
        return Err(CfdError::InvalidMesh(format!(
            "CFD domain surface mesh must have positive enclosed volume, got {}",
            inv.volume
        )));
    }

    // Resolve face matches in model coordinates (before scaling to SI metres)
    // so coordinate-based FaceSelectors (e.g. `x>40`) match model units cleanly.
    let n_faces = mesh.faces.len();
    let mut owner_patch: Vec<Option<usize>> = vec![None; n_faces];
    let mut matched_lists: Vec<Vec<usize>> = Vec::with_capacity(spec.patches.len());

    for (pi, pspec) in spec.patches.iter().enumerate() {
        let mut faces = resolve_patch_faces(&mesh, pspec)?;
        faces.sort_unstable();
        faces.dedup();
        for &fi in &faces {
            if let Some(prev_pi) = owner_patch[fi] {
                return Err(CfdError::PatchOverlap {
                    face_index: fi,
                    first_patch: spec.patches[prev_pi].name.clone(),
                    second_patch: pspec.name.clone(),
                });
            }
            owner_patch[fi] = Some(pi);
        }
        matched_lists.push(faces);
    }

    let mut bound_patches: Vec<BoundPatch> = spec
        .patches
        .iter()
        .zip(matched_lists)
        .map(|(pspec, face_indices)| BoundPatch {
            name: pspec.name.clone(),
            kind: pspec.kind,
            face_indices,
            area_m2: 0.0,
            area_fraction: 0.0,
            is_default_fallback: false,
            spec: pspec.clone(),
        })
        .collect();

    // Route untagged/unmatched faces to the default wall patch with explicit reporting.
    let unassigned: Vec<usize> = (0..n_faces)
        .filter(|&fi| owner_patch[fi].is_none())
        .collect();
    let untagged_fallback_faces = unassigned.len();

    if !unassigned.is_empty() {
        if let Some(wi) = bound_patches
            .iter()
            .position(|p| p.name == spec.default_wall_patch)
        {
            if bound_patches[wi].kind != PatchKind::Wall {
                return Err(CfdError::PatchBinding(format!(
                    "default fallback patch '{}' is declared with kind {:?}, expected wall",
                    spec.default_wall_patch, bound_patches[wi].kind
                )));
            }
            for &fi in &unassigned {
                owner_patch[fi] = Some(wi);
            }
            bound_patches[wi].face_indices.extend(unassigned.iter().copied());
            bound_patches[wi].face_indices.sort_unstable();
            bound_patches[wi].is_default_fallback = true;
        } else {
            let new_idx = bound_patches.len();
            for &fi in &unassigned {
                owner_patch[fi] = Some(new_idx);
            }
            bound_patches.push(BoundPatch {
                name: spec.default_wall_patch.clone(),
                kind: PatchKind::Wall,
                face_indices: unassigned.clone(),
                area_m2: 0.0,
                area_fraction: 0.0,
                is_default_fallback: true,
                spec: BoundaryPatchSpec {
                    name: spec.default_wall_patch.clone(),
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
            });
        }
    }

    for patch in &bound_patches {
        if patch.face_indices.is_empty() {
            return Err(CfdError::PatchBinding(format!(
                "Boundary Patch '{}' matched 0 faces (checked tag/selector)",
                patch.name
            )));
        }
    }

    // Scale coordinates to SI metres.
    let scale_to_meters = unit.meters_per_unit();
    if (scale_to_meters - 1.0).abs() > 1e-15 {
        for v in &mut mesh.verts {
            *v = *v * scale_to_meters;
        }
    }

    // Stamp canonical resolved patch tags onto faces so multi-solid ASCII STL
    // matches the exact bound partition (including FaceSelector-bound patches).
    let mut face_patch = Vec::with_capacity(n_faces);
    for (fi, opt_pi) in owner_patch.into_iter().enumerate() {
        let pi = opt_pi.ok_or_else(|| {
            CfdError::PatchBinding(format!("internal error: face {fi} remained unassigned"))
        })?;
        face_patch.push(pi);
        mesh.faces[fi].tags.clear();
        mesh.faces[fi].add_tag(&bound_patches[pi].name);
    }

    // Compute exact SI surface areas & fallback area share.
    let face_areas: Vec<f64> = (0..n_faces).map(|fi| mesh.face_area(fi)).collect();
    let total_surface_area_m2: f64 = face_areas.iter().sum();
    if !total_surface_area_m2.is_finite() || total_surface_area_m2 <= 0.0 {
        return Err(CfdError::InvalidMesh(
            "surface mesh has non-positive total area".into(),
        ));
    }

    for patch in &mut bound_patches {
        let area: f64 = patch.face_indices.iter().map(|&fi| face_areas[fi]).sum();
        patch.area_m2 = area;
        patch.area_fraction = area / total_surface_area_m2;
    }

    let untagged_fallback_area_m2: f64 = unassigned.iter().map(|&fi| face_areas[fi]).sum();
    let untagged_fallback_area_fraction = untagged_fallback_area_m2 / total_surface_area_m2;
    let volume_m3 = inv.volume * scale_to_meters.powi(3);

    Ok(BoundGeometry {
        mesh,
        source_unit: unit,
        scale_to_meters,
        volume_m3,
        total_surface_area_m2,
        patches: bound_patches,
        face_patch,
        untagged_fallback_faces,
        untagged_fallback_area_m2,
        untagged_fallback_area_fraction,
    })
}

fn resolve_patch_faces(mesh: &PolyMesh, pspec: &BoundaryPatchSpec) -> Result<Vec<usize>> {
    if let Some(ref tag) = pspec.tag {
        let by_tag: Vec<usize> = (0..mesh.faces.len())
            .filter(|&fi| mesh.faces[fi].has_tag(tag))
            .collect();
        if !by_tag.is_empty() {
            return Ok(by_tag);
        }
        if let Some(ref sel_str) = pspec.selector {
            let sel = parse_face_selector(sel_str)?;
            return Ok(sel.select(mesh));
        }
        return Ok(by_tag);
    }

    if let Some(ref sel_str) = pspec.selector {
        let sel = parse_face_selector(sel_str)?;
        return Ok(sel.select(mesh));
    }

    Ok((0..mesh.faces.len())
        .filter(|&fi| mesh.faces[fi].has_tag(&pspec.name))
        .collect())
}
