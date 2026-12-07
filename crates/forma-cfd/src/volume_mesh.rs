//! Canonical face-based `Volume Mesh` IR shared across the Screening Solver,
//! pure-Rust meshers, field slicers, and ANSYS Fluent / OpenFOAM Reference Solver exporters.
//!
//! Layout invariant (identical to OpenFOAM `polyMesh` and Fluent `.msh` face zones):
//! - Internal faces occupy `0..neighbour.len()` with `owner[f] < neighbour[f]` and
//!   face area vector `Sf` pointing from `owner[f]` to `neighbour[f]`.
//! - Boundary faces occupy `neighbour.len()..faces.len()`, grouped contiguously by
//!   `MeshPatch`, with `Sf` pointing outward from `owner[f]`.

use crate::case_spec::PatchKind;
use crate::error::{CfdError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::ops::Range;

/// Element topology kind for each cell (used by Fluent `.msh` cell zone emission).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellKind {
    Tet,
    Hex,
    Prism,
    Pyramid,
    Polyhedron,
}

impl CellKind {
    /// ANSYS Fluent legacy `.msh` cell type code (`(12 ...)`).
    pub fn fluent_cell_type(self) -> u8 {
        match self {
            Self::Tet => 2,
            Self::Hex => 4,
            Self::Pyramid => 5,
            Self::Prism => 6,
            Self::Polyhedron => 7,
        }
    }
}

/// Contiguous boundary face slice belonging to a single `Boundary Patch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshPatch {
    pub name: String,
    pub kind: PatchKind,
    pub start_face: usize,
    pub n_faces: usize,
    pub area: f64,
}

/// Summary metrics returned by `VolumeMesh::validate()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshValidationReport {
    pub n_points: usize,
    pub n_cells: usize,
    pub n_internal_faces: usize,
    pub n_boundary_faces: usize,
    pub n_patches: usize,
    pub total_volume: f64,
    pub min_cell_volume: f64,
    pub max_cell_volume: f64,
    pub max_cell_divergence_ratio: f64,
    pub max_non_orthogonality_deg: f64,
}

/// Canonical face-based unstructured/structured `Volume Mesh` in SI metres.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolumeMesh {
    pub points: Vec<[f64; 3]>,
    pub faces: Vec<Vec<usize>>,
    pub owner: Vec<usize>,
    pub neighbour: Vec<usize>,
    pub n_cells: usize,
    pub cell_kinds: Vec<CellKind>,
    pub patches: Vec<MeshPatch>,
    pub cell_volumes: Vec<f64>,
    pub cell_centroids: Vec<[f64; 3]>,
    pub face_centers: Vec<[f64; 3]>,
    pub face_area_vectors: Vec<[f64; 3]>,
    pub face_areas: Vec<f64>,
    pub cell_faces: Vec<Vec<usize>>,
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn is_finite3(a: [f64; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

fn compute_face_geometry(points: &[[f64; 3]], verts: &[usize]) -> ([f64; 3], [f64; 3], f64) {
    let k = verts.len();
    if k < 3 {
        return ([0.0; 3], [0.0; 3], 0.0);
    }
    if k == 3 {
        let p0 = points[verts[0]];
        let p1 = points[verts[1]];
        let p2 = points[verts[2]];
        let center = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
        let sf = scale3(cross3(sub3(p1, p0), sub3(p2, p0)), 0.5);
        return (center, sf, norm3(sf));
    }

    let mut avg = [0.0; 3];
    for &vi in verts {
        avg = add3(avg, points[vi]);
    }
    avg = scale3(avg, 1.0 / (k as f64));

    let mut sf = [0.0; 3];
    let mut area_sum = 0.0;
    let mut weighted_c = [0.0; 3];
    for i in 0..k {
        let pa = points[verts[i]];
        let pb = points[verts[(i + 1) % k]];
        let tri_sf = scale3(cross3(sub3(pa, avg), sub3(pb, avg)), 0.5);
        let tri_a = norm3(tri_sf);
        let tri_c = scale3(add3(add3(avg, pa), pb), 1.0 / 3.0);
        sf = add3(sf, tri_sf);
        area_sum += tri_a;
        weighted_c = add3(weighted_c, scale3(tri_c, tri_a));
    }
    let center = if area_sum > 0.0 {
        scale3(weighted_c, 1.0 / area_sum)
    } else {
        avg
    };
    (center, sf, norm3(sf))
}

impl VolumeMesh {
    /// Construct a `VolumeMesh` from raw face-based topology and precompute all FVM geometry.
    pub fn from_topology(
        points: Vec<[f64; 3]>,
        faces: Vec<Vec<usize>>,
        owner: Vec<usize>,
        neighbour: Vec<usize>,
        n_cells: usize,
        cell_kinds: Vec<CellKind>,
        patches: Vec<MeshPatch>,
    ) -> Result<Self> {
        if owner.len() != faces.len() {
            return Err(CfdError::MeshTopology(format!(
                "owner length ({}) must equal faces length ({})",
                owner.len(),
                faces.len()
            )));
        }
        if neighbour.len() > faces.len() {
            return Err(CfdError::MeshTopology(format!(
                "neighbour length ({}) exceeds faces length ({})",
                neighbour.len(),
                faces.len()
            )));
        }
        if cell_kinds.len() != n_cells {
            return Err(CfdError::MeshTopology(format!(
                "cell_kinds length ({}) must equal n_cells ({n_cells})",
                cell_kinds.len()
            )));
        }
        for (fi, f) in faces.iter().enumerate() {
            for &vi in f {
                if vi >= points.len() {
                    return Err(CfdError::MeshTopology(format!(
                        "face {fi} references out-of-bounds point index {vi} (n_points={})",
                        points.len()
                    )));
                }
            }
        }
        for (fi, &oc) in owner.iter().enumerate() {
            if oc >= n_cells {
                return Err(CfdError::MeshTopology(format!(
                    "face {fi} owner cell {oc} out of bounds (n_cells={n_cells})"
                )));
            }
        }
        for (fi, &nc) in neighbour.iter().enumerate() {
            if nc >= n_cells {
                return Err(CfdError::MeshTopology(format!(
                    "internal face {fi} neighbour cell {nc} out of bounds (n_cells={n_cells})"
                )));
            }
        }

        let mut mesh = Self {
            points,
            faces,
            owner,
            neighbour,
            n_cells,
            cell_kinds,
            patches,
            cell_volumes: Vec::new(),
            cell_centroids: Vec::new(),
            face_centers: Vec::new(),
            face_area_vectors: Vec::new(),
            face_areas: Vec::new(),
            cell_faces: Vec::new(),
        };
        mesh.recompute_geometry();
        Ok(mesh)
    }

    /// Construct a `VolumeMesh` and enforce full topological & geometric validation.
    pub fn from_topology_validated(
        points: Vec<[f64; 3]>,
        faces: Vec<Vec<usize>>,
        owner: Vec<usize>,
        neighbour: Vec<usize>,
        n_cells: usize,
        cell_kinds: Vec<CellKind>,
        patches: Vec<MeshPatch>,
    ) -> Result<Self> {
        let mesh = Self::from_topology(
            points, faces, owner, neighbour, n_cells, cell_kinds, patches,
        )?;
        mesh.validate()?;
        Ok(mesh)
    }

    /// Recompute `cell_faces`, face centers, face area vectors `Sf`, face areas,
    /// cell volumes, cell centroids, and patch areas from the stored topology.
    pub fn recompute_geometry(&mut self) {
        let n_faces = self.faces.len();
        let n_cells = self.n_cells;

        self.cell_faces = vec![Vec::new(); n_cells];
        for (fi, &oc) in self.owner.iter().enumerate() {
            if oc < n_cells {
                self.cell_faces[oc].push(fi);
            }
        }
        for (fi, &nc) in self.neighbour.iter().enumerate() {
            if nc < n_cells {
                self.cell_faces[nc].push(fi);
            }
        }

        self.face_centers = Vec::with_capacity(n_faces);
        self.face_area_vectors = Vec::with_capacity(n_faces);
        self.face_areas = Vec::with_capacity(n_faces);
        for verts in &self.faces {
            let valid = verts.iter().all(|&vi| vi < self.points.len());
            let (c, sf, a) = if valid {
                compute_face_geometry(&self.points, verts)
            } else {
                ([0.0; 3], [0.0; 3], 0.0)
            };
            self.face_centers.push(c);
            self.face_area_vectors.push(sf);
            self.face_areas.push(a);
        }

        self.cell_volumes = vec![0.0; n_cells];
        self.cell_centroids = vec![[0.0; 3]; n_cells];
        for c in 0..n_cells {
            let cf = &self.cell_faces[c];
            if cf.is_empty() {
                continue;
            }
            let mut c_est = [0.0; 3];
            for &fi in cf {
                c_est = add3(c_est, self.face_centers[fi]);
            }
            c_est = scale3(c_est, 1.0 / (cf.len() as f64));

            let mut vol = 0.0;
            let mut vol_c = [0.0; 3];
            for &fi in cf {
                let sign = if self.owner[fi] == c { 1.0 } else { -1.0 };
                let verts = &self.faces[fi];
                if verts.len() == 3 {
                    let sf_out = scale3(self.face_area_vectors[fi], sign);
                    let fc = self.face_centers[fi];
                    let pyr_v = dot3(sub3(fc, c_est), sf_out) / 3.0;
                    let pyr_c = add3(scale3(fc, 0.75), scale3(c_est, 0.25));
                    vol += pyr_v;
                    vol_c = add3(vol_c, scale3(pyr_c, pyr_v));
                } else if verts.len() >= 4 && verts.iter().all(|&vi| vi < self.points.len()) {
                    let fc = self.face_centers[fi];
                    let k = verts.len();
                    for i in 0..k {
                        let pa = self.points[verts[i]];
                        let pb = self.points[verts[(i + 1) % k]];
                        let tri_sf = scale3(cross3(sub3(pa, fc), sub3(pb, fc)), 0.5 * sign);
                        let tri_c = scale3(add3(add3(fc, pa), pb), 1.0 / 3.0);
                        let pyr_v = dot3(sub3(tri_c, c_est), tri_sf) / 3.0;
                        let pyr_c = add3(scale3(tri_c, 0.75), scale3(c_est, 0.25));
                        vol += pyr_v;
                        vol_c = add3(vol_c, scale3(pyr_c, pyr_v));
                    }
                }
            }
            self.cell_volumes[c] = vol;
            self.cell_centroids[c] = if vol.abs() > 1e-30 {
                scale3(vol_c, 1.0 / vol)
            } else {
                c_est
            };
        }

        for patch in &mut self.patches {
            let start = patch.start_face.min(n_faces);
            let end = patch.start_face.saturating_add(patch.n_faces).min(n_faces);
            patch.area = self.face_areas[start..end].iter().sum();
        }
    }

    /// Strictly validate topology, patch slicing, positive cell volumes,
    /// closed cell divergence identity, and outward/owner->neighbour orientation.
    pub fn validate(&self) -> Result<MeshValidationReport> {
        if self.n_cells == 0 || self.points.is_empty() || self.faces.is_empty() {
            return Err(CfdError::MeshTopology(
                "Volume Mesh must have at least 1 cell, 1 point, and 1 face".into(),
            ));
        }
        let n_faces = self.faces.len();
        let n_internal = self.neighbour.len();

        if self.owner.len() != n_faces {
            return Err(CfdError::MeshTopology(format!(
                "owner length ({}) != faces length ({n_faces})",
                self.owner.len()
            )));
        }
        if n_internal > n_faces {
            return Err(CfdError::MeshTopology(format!(
                "neighbour length ({n_internal}) > faces length ({n_faces})"
            )));
        }
        if self.cell_kinds.len() != self.n_cells
            || self.cell_volumes.len() != self.n_cells
            || self.cell_centroids.len() != self.n_cells
            || self.cell_faces.len() != self.n_cells
        {
            return Err(CfdError::MeshTopology(
                "precomputed cell geometry arrays do not match n_cells (call recompute_geometry)"
                    .into(),
            ));
        }
        if self.face_centers.len() != n_faces
            || self.face_area_vectors.len() != n_faces
            || self.face_areas.len() != n_faces
        {
            return Err(CfdError::MeshTopology(
                "precomputed face geometry arrays do not match faces.len() (call recompute_geometry)"
                    .into(),
            ));
        }

        for (pi, &pt) in self.points.iter().enumerate() {
            if !is_finite3(pt) {
                return Err(CfdError::MeshTopology(format!(
                    "point {pi} has non-finite coordinates {pt:?}"
                )));
            }
        }

        // Validate faces & owner/neighbour indexing.
        for (fi, verts) in self.faces.iter().enumerate() {
            if verts.len() < 3 {
                return Err(CfdError::MeshTopology(format!(
                    "face {fi} has fewer than 3 vertices ({})",
                    verts.len()
                )));
            }
            let mut seen = BTreeSet::new();
            for &vi in verts {
                if vi >= self.points.len() {
                    return Err(CfdError::MeshTopology(format!(
                        "face {fi} vertex {vi} out of bounds (n_points={})",
                        self.points.len()
                    )));
                }
                if !seen.insert(vi) {
                    return Err(CfdError::MeshTopology(format!(
                        "face {fi} contains duplicate vertex index {vi}"
                    )));
                }
            }
            if !self.face_areas[fi].is_finite() || self.face_areas[fi] <= 1e-18 {
                return Err(CfdError::MeshTopology(format!(
                    "face {fi} has degenerate or non-finite area {}",
                    self.face_areas[fi]
                )));
            }
            if !is_finite3(self.face_centers[fi]) || !is_finite3(self.face_area_vectors[fi]) {
                return Err(CfdError::MeshTopology(format!(
                    "face {fi} has non-finite center or area vector"
                )));
            }
            if self.owner[fi] >= self.n_cells {
                return Err(CfdError::MeshTopology(format!(
                    "face {fi} owner {} out of bounds (n_cells={})",
                    self.owner[fi], self.n_cells
                )));
            }
        }

        for fi in 0..n_internal {
            let oc = self.owner[fi];
            let nc = self.neighbour[fi];
            if nc >= self.n_cells {
                return Err(CfdError::MeshTopology(format!(
                    "internal face {fi} neighbour {nc} out of bounds (n_cells={})",
                    self.n_cells
                )));
            }
            if oc >= nc {
                return Err(CfdError::MeshTopology(format!(
                    "internal face {fi} violates canonical ordering owner ({oc}) < neighbour ({nc})"
                )));
            }
        }

        // Validate contiguous patch slices over n_internal..n_faces.
        let mut cursor = n_internal;
        let mut patch_names = BTreeSet::new();
        for patch in &self.patches {
            if patch.name.trim().is_empty() {
                return Err(CfdError::MeshTopology(
                    "patch has empty name".into(),
                ));
            }
            if !patch_names.insert(patch.name.as_str()) {
                return Err(CfdError::MeshTopology(format!(
                    "duplicate patch name '{}'",
                    patch.name
                )));
            }
            if patch.start_face != cursor {
                return Err(CfdError::MeshTopology(format!(
                    "patch '{}' start_face {} is not contiguous (expected {cursor})",
                    patch.name, patch.start_face
                )));
            }
            let Some(end) = patch.start_face.checked_add(patch.n_faces) else {
                return Err(CfdError::MeshTopology(format!(
                    "patch '{}' face range overflows usize",
                    patch.name
                )));
            };
            if end > n_faces {
                return Err(CfdError::MeshTopology(format!(
                    "patch '{}' face range {}..{end} exceeds total face count {n_faces}",
                    patch.name, patch.start_face
                )));
            }
            let area_sum: f64 = self.face_areas[cursor..end].iter().sum();
            let tol = 1e-5 * area_sum.max(1e-12);
            if !patch.area.is_finite() || (patch.area - area_sum).abs() > tol {
                return Err(CfdError::MeshTopology(format!(
                    "patch '{}' stored area {} disagrees with face area sum {area_sum}",
                    patch.name, patch.area
                )));
            }
            cursor = end;
        }
        if cursor != n_faces {
            return Err(CfdError::MeshTopology(format!(
                "boundary patches cover faces {n_internal}..{cursor}, expected {n_internal}..{n_faces}"
            )));
        }

        // Validate cell closure, positive volumes, and divergence identity.
        let mut div_vec = vec![[0.0; 3]; self.n_cells];
        let mut area_sum_cell = vec![0.0; self.n_cells];
        let mut face_count_cell = vec![0usize; self.n_cells];
        for fi in 0..n_faces {
            let oc = self.owner[fi];
            let sf = self.face_area_vectors[fi];
            let a = self.face_areas[fi];
            div_vec[oc] = add3(div_vec[oc], sf);
            area_sum_cell[oc] += a;
            face_count_cell[oc] += 1;
            if fi < n_internal {
                let nc = self.neighbour[fi];
                div_vec[nc] = sub3(div_vec[nc], sf);
                area_sum_cell[nc] += a;
                face_count_cell[nc] += 1;
            }
        }

        let mut min_vol = f64::INFINITY;
        let mut max_vol = 0.0_f64;
        let mut total_vol = 0.0;
        let mut max_div_ratio = 0.0_f64;

        for c in 0..self.n_cells {
            if face_count_cell[c] < 4 {
                return Err(CfdError::MeshTopology(format!(
                    "cell {c} has only {} faces (minimum 4 for a closed 3D cell)",
                    face_count_cell[c]
                )));
            }
            let v = self.cell_volumes[c];
            if !v.is_finite() || v <= 0.0 {
                return Err(CfdError::MeshTopology(format!(
                    "cell {c} has non-positive or non-finite volume {v}"
                )));
            }
            if !is_finite3(self.cell_centroids[c]) {
                return Err(CfdError::MeshTopology(format!(
                    "cell {c} has non-finite centroid {:?}",
                    self.cell_centroids[c]
                )));
            }
            let div_ratio = if area_sum_cell[c] > 0.0 {
                norm3(div_vec[c]) / area_sum_cell[c]
            } else {
                f64::INFINITY
            };
            if !div_ratio.is_finite() || div_ratio > 1e-6 {
                return Err(CfdError::MeshTopology(format!(
                    "cell {c} fails closed-cell divergence identity (|sum Sf|/sum |Sf| = {div_ratio:.3e} > 1e-6)"
                )));
            }
            min_vol = min_vol.min(v);
            max_vol = max_vol.max(v);
            total_vol += v;
            max_div_ratio = max_div_ratio.max(div_ratio);
        }

        // Validate face orientation (Sf · d > 0) and compute max internal non-orthogonality.
        let mut max_non_ortho_deg = 0.0_f64;
        for fi in 0..n_internal {
            let oc = self.owner[fi];
            let nc = self.neighbour[fi];
            let d = sub3(self.cell_centroids[nc], self.cell_centroids[oc]);
            let d_len = norm3(d);
            let sf = self.face_area_vectors[fi];
            let proj = dot3(sf, d);
            if d_len <= 1e-18 || proj <= 0.0 {
                return Err(CfdError::MeshTopology(format!(
                    "internal face {fi} (owner={oc}, neighbour={nc}) has reversed normal (Sf · d = {proj:.3e} <= 0)"
                )));
            }
            let cos_theta = (proj / (self.face_areas[fi] * d_len)).clamp(-1.0, 1.0);
            let angle_deg = cos_theta.acos().to_degrees();
            max_non_ortho_deg = max_non_ortho_deg.max(angle_deg);
        }
        for fi in n_internal..n_faces {
            let oc = self.owner[fi];
            let d = sub3(self.face_centers[fi], self.cell_centroids[oc]);
            let proj = dot3(self.face_area_vectors[fi], d);
            if proj <= 0.0 {
                return Err(CfdError::MeshTopology(format!(
                    "boundary face {fi} (owner={oc}) has inward normal (Sf · (Cf - Co) = {proj:.3e} <= 0)"
                )));
            }
        }

        Ok(MeshValidationReport {
            n_points: self.points.len(),
            n_cells: self.n_cells,
            n_internal_faces: n_internal,
            n_boundary_faces: n_faces - n_internal,
            n_patches: self.patches.len(),
            total_volume: total_vol,
            min_cell_volume: min_vol,
            max_cell_volume: max_vol,
            max_cell_divergence_ratio: max_div_ratio,
            max_non_orthogonality_deg: max_non_ortho_deg,
        })
    }

    pub fn n_internal_faces(&self) -> usize {
        self.neighbour.len()
    }

    pub fn n_boundary_faces(&self) -> usize {
        self.faces.len().saturating_sub(self.neighbour.len())
    }

    pub fn is_internal_face(&self, face_idx: usize) -> bool {
        face_idx < self.neighbour.len()
    }

    pub fn patch_face_range(&self, patch_idx: usize) -> Range<usize> {
        let p = &self.patches[patch_idx];
        p.start_face..p.start_face + p.n_faces
    }

    pub fn find_patch(&self, name: &str) -> Option<(usize, &MeshPatch)> {
        self.patches
            .iter()
            .enumerate()
            .find(|(_, p)| p.name == name)
    }

    pub fn face_patch_index(&self, face_idx: usize) -> Option<usize> {
        if face_idx < self.neighbour.len() {
            return None;
        }
        self.patches
            .iter()
            .position(|p| face_idx >= p.start_face && face_idx < p.start_face + p.n_faces)
    }

    pub fn total_volume(&self) -> f64 {
        self.cell_volumes.iter().sum()
    }

    pub fn aabb(&self) -> ([f64; 3], [f64; 3]) {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for p in &self.points {
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        (min, max)
    }
}
