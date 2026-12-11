//! Domain-neutral `Forma-Pipe` geometry evaluation, `Boundary Patch` binding,
//! overlap validation, default fallback routing, and multi-solid ASCII STL export.

use crate::error::{CaeError, Result};
use crate::schema::{GeometrySpec, LengthUnit};
use forma_core::export::write_stl_ascii_tagged_bytes;
use forma_core::import::import_mesh_with_opts;
use forma_core::invariants::MeshInvariants;
use forma_core::{FaceSelector, PolyMesh, Scene};
use forma_lang::eval_script;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Declarative patch selection query for binding surface faces to a named `Boundary Patch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchQuery {
    pub name: String,
    pub tag: Option<String>,
    pub selector: Option<String>,
}

/// A resolved domain-neutral `Boundary Patch` mapped onto surface mesh faces in SI metres.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundSurfacePatch {
    pub name: String,
    pub face_indices: Vec<usize>,
    pub area_m2: f64,
    pub area_fraction: f64,
    pub is_default_fallback: bool,
}

/// Watertight SI-metre surface mesh partitioned into non-overlapping `Boundary Patches`.
#[derive(Debug, Clone)]
pub struct BoundSurface {
    pub mesh: PolyMesh,
    pub source_unit: LengthUnit,
    pub scale_to_meters: f64,
    pub volume_m3: f64,
    pub total_surface_area_m2: f64,
    pub patches: Vec<BoundSurfacePatch>,
    pub face_patch: Vec<usize>,
    pub untagged_fallback_faces: usize,
    pub untagged_fallback_area_m2: f64,
    pub untagged_fallback_area_fraction: f64,
}

impl BoundSurface {
    /// Look up a resolved `Boundary Patch` by name.
    pub fn patch_by_name(&self, name: &str) -> Option<&BoundSurfacePatch> {
        self.patches.iter().find(|p| p.name == name)
    }

    /// Export the SI-metre surface mesh as multi-solid ASCII STL grouped by `Boundary Patch`.
    pub fn export_tagged_stl_bytes(&self, fallback_name: &str) -> Result<Vec<u8>> {
        let patch_names: Vec<&str> = self.patches.iter().map(|p| p.name.as_str()).collect();
        let default_name = self
            .patches
            .iter()
            .find(|p| p.is_default_fallback)
            .map(|p| p.name.as_str())
            .unwrap_or(fallback_name);
        write_stl_ascii_tagged_bytes(&self.mesh, &patch_names, default_name)
            .map_err(CaeError::Export)
    }

    /// Write multi-solid ASCII STL grouped by `Boundary Patch` to a file.
    pub fn export_tagged_stl(&self, path: &Path, fallback_name: &str) -> Result<()> {
        let bytes = self.export_tagged_stl_bytes(fallback_name)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

/// Parse a `FaceSelector` expression supporting `FaceSelector::parse_simple` plus
/// `|` (OR), `&` (AND), and leading `!` (NOT) combinators.
pub fn parse_face_selector(expr: &str) -> Result<FaceSelector> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err(CaeError::PatchBinding(
            "empty FaceSelector expression".into(),
        ));
    }
    let mut or_parts = Vec::new();
    for raw_or in trimmed.split('|') {
        let mut and_parts = Vec::new();
        for raw_and in raw_or.split('&') {
            let term = raw_and.trim();
            if term.is_empty() {
                return Err(CaeError::PatchBinding(format!(
                    "malformed FaceSelector expression '{expr}'"
                )));
            }
            let sel = if let Some(neg) = term.strip_prefix('!') {
                let inner = neg.trim();
                if inner.is_empty() {
                    return Err(CaeError::PatchBinding(format!(
                        "malformed negated FaceSelector '{expr}'"
                    )));
                }
                let parsed = FaceSelector::parse_simple(inner).map_err(|e| {
                    CaeError::PatchBinding(format!("invalid selector '{inner}': {e}"))
                })?;
                FaceSelector::Not(Box::new(parsed))
            } else {
                FaceSelector::parse_simple(term).map_err(|e| {
                    CaeError::PatchBinding(format!("invalid selector '{term}': {e}"))
                })?
            };
            and_parts.push(sel);
        }
        let combined_and = and_parts
            .into_iter()
            .reduce(|a, b| FaceSelector::And(Box::new(a), Box::new(b)))
            .ok_or_else(|| {
                CaeError::PatchBinding(format!("empty FaceSelector clause in '{expr}'"))
            })?;
        or_parts.push(combined_and);
    }
    or_parts
        .into_iter()
        .reduce(|a, b| FaceSelector::Or(Box::new(a), Box::new(b)))
        .ok_or_else(|| CaeError::PatchBinding(format!("empty FaceSelector '{expr}'")))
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

/// Evaluate a [`GeometrySpec`] (inline `Forma-Pipe`/`Forma-DSL` script, script file, or STL file)
/// and return the resulting `PolyMesh` together with its effective [`LengthUnit`].
pub fn eval_geometry_source(
    geom: &GeometrySpec,
    declared_unit: LengthUnit,
    base_dir: Option<&Path>,
) -> Result<(PolyMesh, LengthUnit)> {
    if let Some(ref stl_rel) = geom.stl_file {
        let path = resolve_path(stl_rel, base_dir);
        let mut mesh = import_mesh_with_opts(&path, None).map_err(|e| {
            CaeError::GeometryEval(format!("failed to import '{}': {e}", path.display()))
        })?;
        // glTF 2.0 `.glb` vertex positions are physically defined in metres; rescale into
        // `declared_unit` so coordinate-based FaceSelector predicates evaluate consistently
        // in model units before `bind_surface_patches` scales back to SI metres.
        let is_glb = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("glb"));
        if is_glb && declared_unit != LengthUnit::Meter {
            let meters_to_declared = 1.0 / declared_unit.meters_per_unit();
            for v in &mut mesh.verts {
                *v = *v * meters_to_declared;
            }
        }
        return Ok((mesh, declared_unit));
    }

    let script_src = if let Some(ref inline) = geom.script {
        inline.clone()
    } else if let Some(ref script_rel) = geom.script_file {
        let path = resolve_path(script_rel, base_dir);
        std::fs::read_to_string(&path).map_err(|e| {
            CaeError::GeometryEval(format!("failed to read '{}': {e}", path.display()))
        })?
    } else {
        return Err(CaeError::InvalidSpec(
            "no geometry source specified".into(),
        ));
    };

    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene.unit = declared_unit.to_forma_unit();
    if let Some(dir) = base_dir {
        scene.fs_import_root = Some(dir.to_path_buf());
    }

    eval_script(&mut scene, geom.dialect.to_forma_dialect(), &script_src)
        .map_err(CaeError::GeometryEval)?;

    let part_name = match geom.part.as_deref() {
        Some(name) => name.to_string(),
        None => scene
            .last_part_name()
            .ok_or_else(|| {
                CaeError::GeometryEval("geometry script produced no named parts".into())
            })?
            .to_string(),
    };

    let mesh_ref = scene.get_part(&part_name).map_err(|e| {
        CaeError::GeometryEval(format!(
            "requested geometry part '{part_name}' not found in evaluated scene: {e}"
        ))
    })?;
    let mesh = (**mesh_ref).clone();
    let effective_unit = LengthUnit::from_forma_unit(scene.unit);
    Ok((mesh, effective_unit))
}

/// Bind non-overlapping `Boundary Patches` onto a watertight `PolyMesh`, resolving selectors
/// in model units before scaling coordinates to SI metres and routing unmatched exterior faces
/// into `default_fallback_name`.
pub fn bind_surface_patches(
    mut mesh: PolyMesh,
    unit: LengthUnit,
    queries: &[PatchQuery],
    default_fallback_name: &str,
) -> Result<BoundSurface> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err(CaeError::InvalidMesh(
            "surface mesh is empty (0 vertices or 0 faces)".into(),
        ));
    }

    let inv = MeshInvariants::compute(&mesh);
    if !inv.watertight || inv.non_manifold_edges > 0 || inv.boundary_edges > 0 {
        return Err(CaeError::InvalidMesh(format!(
            "domain surface mesh must be watertight and manifold (watertight={}, non_manifold_edges={}, boundary_edges={})",
            inv.watertight, inv.non_manifold_edges, inv.boundary_edges
        )));
    }
    if !inv.volume.is_finite() || inv.volume <= 0.0 {
        return Err(CaeError::InvalidMesh(format!(
            "domain surface mesh must have positive enclosed volume, got {}",
            inv.volume
        )));
    }

    // Resolve face matches in model coordinates (before scaling to SI metres)
    // so coordinate-based FaceSelectors (e.g. `x>40`) match model units cleanly.
    let n_faces = mesh.faces.len();
    let mut owner_patch: Vec<Option<usize>> = vec![None; n_faces];
    let mut matched_lists: Vec<Vec<usize>> = Vec::with_capacity(queries.len());

    for (pi, query) in queries.iter().enumerate() {
        let mut faces = resolve_query_faces(&mesh, query)?;
        faces.sort_unstable();
        faces.dedup();
        for &fi in &faces {
            if let Some(prev_pi) = owner_patch[fi] {
                return Err(CaeError::PatchOverlap {
                    face_index: fi,
                    first_patch: queries[prev_pi].name.clone(),
                    second_patch: query.name.clone(),
                });
            }
            owner_patch[fi] = Some(pi);
        }
        matched_lists.push(faces);
    }

    let mut bound_patches: Vec<BoundSurfacePatch> = queries
        .iter()
        .zip(matched_lists)
        .map(|(q, face_indices)| BoundSurfacePatch {
            name: q.name.clone(),
            face_indices,
            area_m2: 0.0,
            area_fraction: 0.0,
            is_default_fallback: false,
        })
        .collect();

    let unassigned: Vec<usize> = (0..n_faces)
        .filter(|&fi| owner_patch[fi].is_none())
        .collect();
    let untagged_fallback_faces = unassigned.len();

    if !unassigned.is_empty() {
        if let Some(wi) = bound_patches
            .iter()
            .position(|p| p.name == default_fallback_name)
        {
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
            bound_patches.push(BoundSurfacePatch {
                name: default_fallback_name.to_string(),
                face_indices: unassigned.clone(),
                area_m2: 0.0,
                area_fraction: 0.0,
                is_default_fallback: true,
            });
        }
    }

    for patch in &bound_patches {
        if patch.face_indices.is_empty() {
            return Err(CaeError::PatchBinding(format!(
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
            CaeError::PatchBinding(format!("internal error: face {fi} remained unassigned"))
        })?;
        face_patch.push(pi);
        mesh.faces[fi].tags.clear();
        mesh.faces[fi].add_tag(&bound_patches[pi].name);
    }

    let face_areas: Vec<f64> = (0..n_faces).map(|fi| mesh.face_area(fi)).collect();
    let total_surface_area_m2: f64 = face_areas.iter().sum();
    if !total_surface_area_m2.is_finite() || total_surface_area_m2 <= 0.0 {
        return Err(CaeError::InvalidMesh(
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

    Ok(BoundSurface {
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

fn resolve_query_faces(mesh: &PolyMesh, query: &PatchQuery) -> Result<Vec<usize>> {
    if let Some(ref tag) = query.tag {
        let by_tag: Vec<usize> = (0..mesh.faces.len())
            .filter(|&fi| mesh.faces[fi].has_tag(tag))
            .collect();
        if !by_tag.is_empty() {
            return Ok(by_tag);
        }
        if let Some(ref sel_str) = query.selector {
            let sel = parse_face_selector(sel_str)?;
            return Ok(sel.select(mesh));
        }
        return Ok(by_tag);
    }

    if let Some(ref sel_str) = query.selector {
        let sel = parse_face_selector(sel_str)?;
        return Ok(sel.select(mesh));
    }

    Ok((0..mesh.faces.len())
        .filter(|&fi| mesh.faces[fi].has_tag(&query.name))
        .collect())
}
