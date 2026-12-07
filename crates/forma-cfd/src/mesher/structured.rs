//! Pure-Rust body-fitted structured `VolumeMesh` generators for canonical internal flow
//! geometries: axis-aligned rectangular ducts (`mesh_structured_duct`) and circular
//! straight pipes using a 5-block O-grid hex mesh (`mesh_structured_pipe`).

use crate::case_spec::MeshConfig;
use crate::error::{CfdError, Result};
use crate::patches::BoundGeometry;
use crate::volume_mesh::{CellKind, MeshPatch, VolumeMesh};
use std::collections::{BTreeSet, HashMap};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

/// Detected axis-aligned rectangular box domain in SI metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanonicalBox {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

/// Detected axis-aligned circular straight pipe domain in SI metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanonicalPipe {
    /// Principal pipe axis index (`0` = X, `1` = Y, `2` = Z).
    pub axis: usize,
    /// Cross-section center in the `(u, v)` plane orthogonal to `axis`.
    pub center_uv: [f64; 2],
    pub w_min: f64,
    pub w_max: f64,
    pub radius: f64,
    pub length: f64,
}

/// Pre-triangulated surface face carrying its `Boundary Patch` index for boundary projection.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SurfaceTri {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub c: [f64; 3],
    pub normal: [f64; 3],
    pub patch_idx: usize,
}

/// Spatial surface triangle index for fast nearest-normal-aligned `Boundary Patch` mapping
/// and exact generalized winding-number queries.
#[derive(Debug, Clone)]
pub(crate) struct SurfaceIndex {
    pub tris: Vec<SurfaceTri>,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
}

impl SurfaceIndex {
    pub(crate) fn from_bound(bound: &BoundGeometry) -> Self {
        let mut tris = Vec::with_capacity(bound.mesh.faces.len() * 2);
        for fi in 0..bound.mesh.faces.len() {
            let patch_idx = bound.face_patch[fi];
            let fn_v = bound.mesh.face_normal(fi);
            let fallback_n = [fn_v.x, fn_v.y, fn_v.z];
            for [i0, i1, i2] in bound.mesh.triangulate_face(fi) {
                let va = bound.mesh.verts[i0];
                let vb = bound.mesh.verts[i1];
                let vc = bound.mesh.verts[i2];
                let a = [va.x, va.y, va.z];
                let b = [vb.x, vb.y, vb.z];
                let c = [vc.x, vc.y, vc.z];
                let n = cross3(sub3(b, a), sub3(c, a));
                let len = norm3(n);
                let normal = if len > 1e-18 {
                    scale3(n, 1.0 / len)
                } else {
                    fallback_n
                };
                tris.push(SurfaceTri {
                    a,
                    b,
                    c,
                    normal,
                    patch_idx,
                });
            }
        }
        let bb = bound.mesh.aabb();
        Self {
            tris,
            bbox_min: [bb.min.x, bb.min.y, bb.min.z],
            bbox_max: [bb.max.x, bb.max.y, bb.max.z],
        }
    }

    /// Classify a boundary face by finding the nearest surface triangle with aligned normal.
    pub(crate) fn classify_patch(&self, point: [f64; 3], outward_normal: [f64; 3]) -> usize {
        let mut best_aligned_dist = f64::INFINITY;
        let mut best_aligned_patch: Option<usize> = None;
        let mut best_any_dist = f64::INFINITY;
        let mut best_any_dot = f64::NEG_INFINITY;
        let mut best_any_patch = 0usize;

        for tri in &self.tris {
            let d2 = point_triangle_dist_sq(point, tri.a, tri.b, tri.c);
            let align = dot3(tri.normal, outward_normal);
            if align > 0.35 && d2 < best_aligned_dist {
                best_aligned_dist = d2;
                best_aligned_patch = Some(tri.patch_idx);
            }
            if d2 < best_any_dist - 1e-18 || ((d2 - best_any_dist).abs() <= 1e-18 && align > best_any_dot)
            {
                best_any_dist = d2;
                best_any_dot = align;
                best_any_patch = tri.patch_idx;
            }
        }

        best_aligned_patch.unwrap_or(best_any_patch)
    }

    /// Exact Van Oosterom & Strackee solid-angle generalized winding number W(q) / (4*pi).
    /// Returns ~1.0 strictly inside a closed outward-oriented surface and ~0.0 outside.
    pub(crate) fn winding_number(&self, q: [f64; 3]) -> f64 {
        let mut omega_sum = 0.0_f64;
        for tri in &self.tris {
            let a = sub3(tri.a, q);
            let b = sub3(tri.b, q);
            let c = sub3(tri.c, q);
            let la = norm3(a);
            let lb = norm3(b);
            let lc = norm3(c);
            if la <= 1e-15 || lb <= 1e-15 || lc <= 1e-15 {
                return 0.5;
            }
            let num = dot3(a, cross3(b, c));
            let den = la * lb * lc + dot3(a, b) * lc + dot3(b, c) * la + dot3(c, a) * lb;
            omega_sum += 2.0 * num.atan2(den);
        }
        omega_sum / (4.0 * std::f64::consts::PI)
    }

    /// Minimum Euclidean distance from `q` to the triangulated boundary surface.
    pub(crate) fn min_distance(&self, q: [f64; 3]) -> f64 {
        let mut best = f64::INFINITY;
        for tri in &self.tris {
            let d2 = point_triangle_dist_sq(q, tri.a, tri.b, tri.c);
            if d2 < best {
                best = d2;
            }
        }
        best.sqrt()
    }
}

/// Detect whether `bound` is a canonical axis-aligned rectangular box duct.
pub fn detect_canonical_box(bound: &BoundGeometry) -> Option<CanonicalBox> {
    if bound.mesh.faces.len() < 6 {
        return None;
    }
    let bb = bound.mesh.aabb();
    let min = [bb.min.x, bb.min.y, bb.min.z];
    let max = [bb.max.x, bb.max.y, bb.max.z];
    let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    let min_dim = size[0].min(size[1]).min(size[2]);
    if !min_dim.is_finite() || min_dim <= 1e-12 {
        return None;
    }

    let box_vol = size[0] * size[1] * size[2];
    let box_area = 2.0 * (size[0] * size[1] + size[1] * size[2] + size[2] * size[0]);
    if (bound.volume_m3 - box_vol).abs() > 1e-3 * box_vol {
        return None;
    }
    if (bound.total_surface_area_m2 - box_area).abs() > 1e-3 * box_area {
        return None;
    }

    let plane_tol = 1e-4 * min_dim;
    for fi in 0..bound.mesh.faces.len() {
        let n = bound.mesh.face_normal(fi);
        let nv = [n.x, n.y, n.z];
        let mut axis = 0usize;
        let mut best = nv[0].abs();
        for (k, &comp) in nv.iter().enumerate().skip(1) {
            if comp.abs() > best {
                best = comp.abs();
                axis = k;
            }
        }
        if best < 0.999 {
            return None;
        }
        let target_coord = if nv[axis] > 0.0 { max[axis] } else { min[axis] };
        for &vi in &bound.mesh.faces[fi].verts {
            let v = bound.mesh.verts[vi];
            let coords = [v.x, v.y, v.z];
            if (coords[axis] - target_coord).abs() > plane_tol {
                return None;
            }
        }
    }

    Some(CanonicalBox { min, max })
}

/// Generate a structured body-fitted hexahedral `VolumeMesh` for a canonical
/// axis-aligned rectangular duct / channel `BoundGeometry`.
pub fn mesh_structured_duct(bound: &BoundGeometry, cfg: &MeshConfig) -> Result<VolumeMesh> {
    let cbox = detect_canonical_box(bound).ok_or_else(|| {
        CfdError::MeshTopology(
            "geometry is not a canonical axis-aligned rectangular box duct".into(),
        )
    })?;

    let size = [
        cbox.max[0] - cbox.min[0],
        cbox.max[1] - cbox.min[1],
        cbox.max[2] - cbox.min[2],
    ];
    let [nx, ny, nz] = resolve_duct_divisions(size, cfg)?;
    let n_cells = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| CfdError::MeshTopology("duct cell count overflow".into()))?;
    if n_cells > cfg.max_cells {
        return Err(CfdError::MeshTopology(format!(
            "structured duct requires {n_cells} cells, exceeding max_cells ({})",
            cfg.max_cells
        )));
    }

    let dx = size[0] / (nx as f64);
    let dy = size[1] / (ny as f64);
    let dz = size[2] / (nz as f64);

    let pt_idx = |i: usize, j: usize, k: usize| -> usize {
        (k * (ny + 1) + j) * (nx + 1) + i
    };
    let cell_idx = |i: usize, j: usize, k: usize| -> usize { (k * ny + j) * nx + i };

    let mut points = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for k in 0..=nz {
        let z = cbox.min[2] + (k as f64) * dz;
        for j in 0..=ny {
            let y = cbox.min[1] + (j as f64) * dy;
            for i in 0..=nx {
                let x = cbox.min[0] + (i as f64) * dx;
                points.push([x, y, z]);
            }
        }
    }

    let n_internal = (nx - 1) * ny * nz + nx * (ny - 1) * nz + nx * ny * (nz - 1);
    let n_boundary = 2 * (ny * nz + nx * nz + nx * ny);
    let mut faces: Vec<Vec<usize>> = Vec::with_capacity(n_internal + n_boundary);
    let mut owner: Vec<usize> = Vec::with_capacity(n_internal + n_boundary);
    let mut neighbour: Vec<usize> = Vec::with_capacity(n_internal);

    // Internal faces ordered first with owner < neighbour and Sf pointing owner -> neighbour.
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..(nx - 1) {
                faces.push(vec![
                    pt_idx(i + 1, j, k),
                    pt_idx(i + 1, j + 1, k),
                    pt_idx(i + 1, j + 1, k + 1),
                    pt_idx(i + 1, j, k + 1),
                ]);
                owner.push(cell_idx(i, j, k));
                neighbour.push(cell_idx(i + 1, j, k));
            }
        }
    }
    for k in 0..nz {
        for j in 0..(ny - 1) {
            for i in 0..nx {
                faces.push(vec![
                    pt_idx(i, j + 1, k),
                    pt_idx(i, j + 1, k + 1),
                    pt_idx(i + 1, j + 1, k + 1),
                    pt_idx(i + 1, j + 1, k),
                ]);
                owner.push(cell_idx(i, j, k));
                neighbour.push(cell_idx(i, j + 1, k));
            }
        }
    }
    for k in 0..(nz - 1) {
        for j in 0..ny {
            for i in 0..nx {
                faces.push(vec![
                    pt_idx(i, j, k + 1),
                    pt_idx(i + 1, j, k + 1),
                    pt_idx(i + 1, j + 1, k + 1),
                    pt_idx(i, j + 1, k + 1),
                ]);
                owner.push(cell_idx(i, j, k));
                neighbour.push(cell_idx(i, j, k + 1));
            }
        }
    }

    // Collect boundary faces and bin them by exact BoundGeometry patch projection.
    let surf = SurfaceIndex::from_bound(bound);
    let mut patch_buckets: Vec<Vec<(Vec<usize>, usize)>> = vec![Vec::new(); bound.patches.len()];

    let mut push_bface = |verts: Vec<usize>, oc: usize, normal: [f64; 3]| {
        let mut c = [0.0; 3];
        for &vi in &verts {
            c = add3(c, points[vi]);
        }
        c = scale3(c, 1.0 / (verts.len() as f64));
        let pi = surf.classify_patch(c, normal);
        patch_buckets[pi].push((verts, oc));
    };

    // -X and +X faces
    for k in 0..nz {
        for j in 0..ny {
            push_bface(
                vec![
                    pt_idx(0, j, k),
                    pt_idx(0, j, k + 1),
                    pt_idx(0, j + 1, k + 1),
                    pt_idx(0, j + 1, k),
                ],
                cell_idx(0, j, k),
                [-1.0, 0.0, 0.0],
            );
            push_bface(
                vec![
                    pt_idx(nx, j, k),
                    pt_idx(nx, j + 1, k),
                    pt_idx(nx, j + 1, k + 1),
                    pt_idx(nx, j, k + 1),
                ],
                cell_idx(nx - 1, j, k),
                [1.0, 0.0, 0.0],
            );
        }
    }
    // -Y and +Y faces
    for k in 0..nz {
        for i in 0..nx {
            push_bface(
                vec![
                    pt_idx(i, 0, k),
                    pt_idx(i + 1, 0, k),
                    pt_idx(i + 1, 0, k + 1),
                    pt_idx(i, 0, k + 1),
                ],
                cell_idx(i, 0, k),
                [0.0, -1.0, 0.0],
            );
            push_bface(
                vec![
                    pt_idx(i, ny, k),
                    pt_idx(i, ny, k + 1),
                    pt_idx(i + 1, ny, k + 1),
                    pt_idx(i + 1, ny, k),
                ],
                cell_idx(i, ny - 1, k),
                [0.0, 1.0, 0.0],
            );
        }
    }
    // -Z and +Z faces
    for j in 0..ny {
        for i in 0..nx {
            push_bface(
                vec![
                    pt_idx(i, j, 0),
                    pt_idx(i, j + 1, 0),
                    pt_idx(i + 1, j + 1, 0),
                    pt_idx(i + 1, j, 0),
                ],
                cell_idx(i, j, 0),
                [0.0, 0.0, -1.0],
            );
            push_bface(
                vec![
                    pt_idx(i, j, nz),
                    pt_idx(i + 1, j, nz),
                    pt_idx(i + 1, j + 1, nz),
                    pt_idx(i, j + 1, nz),
                ],
                cell_idx(i, j, nz - 1),
                [0.0, 0.0, 1.0],
            );
        }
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

    let cell_kinds = vec![CellKind::Hex; n_cells];
    VolumeMesh::from_topology_validated(
        points, faces, owner, neighbour, n_cells, cell_kinds, patches,
    )
}

/// Detect whether `bound` is a canonical axis-aligned circular straight pipe.
pub fn detect_canonical_pipe(bound: &BoundGeometry) -> Option<CanonicalPipe> {
    if bound.mesh.faces.len() < 10 || detect_canonical_box(bound).is_some() {
        return None;
    }
    let bb = bound.mesh.aabb();
    let min = [bb.min.x, bb.min.y, bb.min.z];
    let max = [bb.max.x, bb.max.y, bb.max.z];

    for axis in 0..3 {
        let (u_i, v_i) = axis_uv_indices(axis);
        let w_min = min[axis];
        let w_max = max[axis];
        let length = w_max - w_min;
        let du = max[u_i] - min[u_i];
        let dv = max[v_i] - min[v_i];
        if !length.is_finite() || length <= 1e-12 || du <= 1e-12 || dv <= 1e-12 {
            continue;
        }
        if (du - dv).abs() > 0.05 * du.max(dv) {
            continue;
        }

        let cu = 0.5 * (min[u_i] + max[u_i]);
        let cv = 0.5 * (min[v_i] + max[v_i]);
        let r_nom = 0.25 * (du + dv);
        let cap_tol = 1e-4 * length.max(r_nom);

        let mut valid_axis = true;
        let mut has_min_cap = false;
        let mut has_max_cap = false;
        let mut radial_bins: BTreeSet<i32> = BTreeSet::new();

        for fi in 0..bound.mesh.faces.len() {
            let n = bound.mesh.face_normal(fi);
            let nv = [n.x, n.y, n.z];
            let nw = nv[axis];

            if nw.abs() > 0.999 {
                let target_w = if nw > 0.0 {
                    has_max_cap = true;
                    w_max
                } else {
                    has_min_cap = true;
                    w_min
                };
                for &vi in &bound.mesh.faces[fi].verts {
                    let pt = bound.mesh.verts[vi];
                    let c = [pt.x, pt.y, pt.z];
                    let r = ((c[u_i] - cu).powi(2) + (c[v_i] - cv).powi(2)).sqrt();
                    if (c[axis] - target_w).abs() > cap_tol || r > r_nom * 1.05 {
                        valid_axis = false;
                        break;
                    }
                }
            } else if nw.abs() < 1e-2 {
                let ang_deg = nv[v_i].atan2(nv[u_i]).to_degrees();
                let bin = (ang_deg / 5.0).round() as i32;
                radial_bins.insert(bin);
                for &vi in &bound.mesh.faces[fi].verts {
                    let pt = bound.mesh.verts[vi];
                    let c = [pt.x, pt.y, pt.z];
                    let r = ((c[u_i] - cu).powi(2) + (c[v_i] - cv).powi(2)).sqrt();
                    if (r - r_nom).abs() > 0.08 * r_nom {
                        valid_axis = false;
                        break;
                    }
                }
            } else {
                valid_axis = false;
            }

            if !valid_axis {
                break;
            }
        }

        if !valid_axis || !has_min_cap || !has_max_cap || radial_bins.len() < 8 {
            continue;
        }

        let cyl_vol = PI * r_nom * r_nom * length;
        let cyl_area = 2.0 * PI * r_nom * (r_nom + length);
        if (bound.volume_m3 - cyl_vol).abs() > 0.08 * cyl_vol {
            continue;
        }
        if (bound.total_surface_area_m2 - cyl_area).abs() > 0.08 * cyl_area {
            continue;
        }

        return Some(CanonicalPipe {
            axis,
            center_uv: [cu, cv],
            w_min,
            w_max,
            radius: r_nom,
            length,
        });
    }

    None
}

/// Generate a structured body-fitted 5-block O-grid (butterfly) hexahedral `VolumeMesh`
/// for a canonical circular straight pipe `BoundGeometry` (zero polar singularity).
pub fn mesh_structured_pipe(bound: &BoundGeometry, cfg: &MeshConfig) -> Result<VolumeMesh> {
    let pipe = detect_canonical_pipe(bound).ok_or_else(|| {
        CfdError::MeshTopology(
            "geometry is not a canonical axis-aligned circular straight pipe".into(),
        )
    })?;

    let (n_c, n_r, n_a) = resolve_pipe_divisions(&pipe, cfg)?;
    let quads_per_slice = n_c
        .checked_mul(n_c)
        .and_then(|c2| c2.checked_add(4usize.saturating_mul(n_c).saturating_mul(n_r)))
        .ok_or_else(|| CfdError::MeshTopology("pipe O-grid slice cell count overflow".into()))?;
    let n_cells = quads_per_slice
        .checked_mul(n_a)
        .ok_or_else(|| CfdError::MeshTopology("pipe O-grid total cell count overflow".into()))?;
    if n_cells > cfg.max_cells {
        return Err(CfdError::MeshTopology(format!(
            "structured pipe O-grid requires {n_cells} cells, exceeding max_cells ({})",
            cfg.max_cells
        )));
    }

    // Calibrate the inscribed M-gon outer radius so cross-sectional area (and total volume)
    // matches the Forma bound geometry to ~0.00% while wall area stays within < 0.3%.
    let m_circ = 4 * n_c;
    let target_cap_area = bound.volume_m3 / pipe.length;
    let poly_factor = 0.5 * (m_circ as f64) * (TAU / (m_circ as f64)).sin();
    let r_grid = (target_cap_area / poly_factor).sqrt();

    let (pts_2d, quads_2d) = build_ogrid_2d(r_grid, n_c, n_r);
    extrude_2d_quads_to_hex(bound, &pipe, &pts_2d, &quads_2d, n_a)
}

#[inline]
fn axis_uv_indices(axis: usize) -> (usize, usize) {
    match axis {
        0 => (1, 2), // w=+X, u=+Y, v=+Z (Y x Z = +X)
        1 => (2, 0), // w=+Y, u=+Z, v=+X (Z x X = +Y)
        _ => (0, 1), // w=+Z, u=+X, v=+Y (X x Y = +Z)
    }
}

fn resolve_pipe_divisions(pipe: &CanonicalPipe, cfg: &MeshConfig) -> Result<(usize, usize, usize)> {
    if let Some(h) = cfg.target_edge_length {
        if !h.is_finite() || h <= 0.0 {
            return Err(CfdError::InvalidCaseSpec(format!(
                "mesh.target_edge_length must be finite and > 0, got {h}"
            )));
        }
    }

    let n_c = if let Some(nc_tot) = cfg.circumferential_divisions {
        if nc_tot < 4 {
            return Err(CfdError::InvalidCaseSpec(format!(
                "mesh.circumferential_divisions must be >= 4, got {nc_tot}"
            )));
        }
        (nc_tot / 4).max(2)
    } else if let Some(h) = cfg.target_edge_length {
        let circ_segs = (TAU * pipe.radius / h).round().max(16.0) as usize;
        (circ_segs / 4).max(4)
    } else {
        6 // 24 circumferential segments -> 0.00% volume/cap err, ~0.28% wall area err
    };

    let n_r = if let Some(nr) = cfg.radial_divisions {
        if nr == 0 {
            return Err(CfdError::InvalidCaseSpec(
                "mesh.radial_divisions must be >= 1".into(),
            ));
        }
        nr
    } else if let Some(h) = cfg.target_edge_length {
        ((0.5 * pipe.radius) / h).round().max(2.0) as usize
    } else {
        4
    };

    let n_a = if let Some(na) = cfg.axial_divisions {
        if na == 0 {
            return Err(CfdError::InvalidCaseSpec(
                "mesh.axial_divisions must be >= 1".into(),
            ));
        }
        na
    } else if let Some(h) = cfg.target_edge_length {
        (pipe.length / h).round().max(1.0) as usize
    } else {
        ((pipe.length / (2.0 * pipe.radius)).round() as usize).clamp(8, 40)
    };

    // Scale down automatic heuristics cleanly if they exceed max_cells.
    let explicit = cfg.circumferential_divisions.is_some()
        || cfg.radial_divisions.is_some()
        || cfg.axial_divisions.is_some()
        || cfg.target_edge_length.is_some();
    if !explicit && cfg.max_cells > 0 {
        let mut nc_adj = n_c;
        let mut nr_adj = n_r;
        let mut na_adj = n_a;
        while (nc_adj * nc_adj + 4 * nc_adj * nr_adj) * na_adj > cfg.max_cells {
            if na_adj > 4 {
                na_adj = (na_adj * 3) / 4;
            } else if nc_adj > 2 {
                nc_adj -= 1;
            } else if nr_adj > 1 {
                nr_adj -= 1;
            } else {
                break;
            }
        }
        return Ok((nc_adj, nr_adj, na_adj));
    }

    Ok((n_c, n_r, n_a))
}

/// Build a 5-block butterfly O-grid 2D quad mesh on a disk of radius `radius`:
/// central `n_c x n_c` pillowed core surrounded by `n_r` radial layers across `4 * n_c`
/// circumferential segments, followed by interior harmonic smoothing for minimal non-orthogonality.
fn build_ogrid_2d(radius: f64, n_c: usize, n_r: usize) -> (Vec<[f64; 2]>, Vec<[usize; 4]>) {
    let m_circ = 4 * n_c;
    let n_core_pts = (n_c + 1) * (n_c + 1);
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(n_core_pts + n_r * m_circ);

    // Block 0: central pillowed core (n_c + 1) x (n_c + 1).
    let alpha = 0.50;
    let beta = 0.55;
    let mut core = vec![vec![0usize; n_c + 1]; n_c + 1];
    for (j, row) in core.iter_mut().enumerate().take(n_c + 1) {
        let eta = -1.0 + 2.0 * (j as f64) / (n_c as f64);
        for (i, slot) in row.iter_mut().enumerate().take(n_c + 1) {
            let xi = -1.0 + 2.0 * (i as f64) / (n_c as f64);
            let dk_x = xi * (1.0 - 0.5 * eta * eta).sqrt();
            let dk_y = eta * (1.0 - 0.5 * xi * xi).sqrt();
            let x = radius * alpha * ((1.0 - beta) * xi + beta * dk_x);
            let y = radius * alpha * ((1.0 - beta) * eta + beta * dk_y);
            let idx = pts.len();
            pts.push([x, y]);
            *slot = idx;
        }
    }

    let mut quads: Vec<[usize; 4]> = Vec::with_capacity(n_c * n_c + n_r * m_circ);
    for j in 0..n_c {
        for i in 0..n_c {
            quads.push([core[j][i], core[j][i + 1], core[j + 1][i + 1], core[j + 1][i]]);
        }
    }

    // Collect core perimeter nodes in strict CCW order starting at (+1, -1) (theta = -pi/4).
    let mut ring: Vec<Vec<usize>> = Vec::with_capacity(n_r + 1);
    let mut inner_ring = Vec::with_capacity(m_circ);
    for row in core.iter().take(n_c) {
        inner_ring.push(row[n_c]);
    }
    for s in 0..n_c {
        inner_ring.push(core[n_c][n_c - s]);
    }
    for s in 0..n_c {
        inner_ring.push(core[n_c - s][0]);
    }
    inner_ring.extend_from_slice(&core[0][..n_c]);
    ring.push(inner_ring);

    // Allocate radial ring layers r = 1..=n_r interpolating from core boundary to outer circle.
    for r in 1..=n_r {
        let frac = (r as f64) / (n_r as f64);
        let mut layer = Vec::with_capacity(m_circ);
        for t in 0..m_circ {
            let theta = -FRAC_PI_4 + TAU * (t as f64) / (m_circ as f64);
            let (sin_t, cos_t) = theta.sin_cos();
            let p_out = [radius * cos_t, radius * sin_t];
            let p_in = pts[ring[0][t]];
            let p = [
                (1.0 - frac) * p_in[0] + frac * p_out[0],
                (1.0 - frac) * p_in[1] + frac * p_out[1],
            ];
            let idx = pts.len();
            pts.push(p);
            layer.push(idx);
        }
        ring.push(layer);
    }

    // Emit strictly CCW ring quads: [inner(t), outer(t), outer(t+1), inner(t+1)].
    for r in 0..n_r {
        for t in 0..m_circ {
            let tn = (t + 1) % m_circ;
            quads.push([ring[r][t], ring[r + 1][t], ring[r + 1][tn], ring[r][tn]]);
        }
    }

    // Harmonic Laplacian smoothing on strictly interior 2D nodes (outer circle fixed).
    let mut is_outer = vec![false; pts.len()];
    for &vi in &ring[n_r] {
        is_outer[vi] = true;
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); pts.len()];
    for &[a, b, c, d] in &quads {
        for (u, v) in [(a, b), (b, c), (c, d), (d, a)] {
            if !adj[u].contains(&v) {
                adj[u].push(v);
            }
            if !adj[v].contains(&u) {
                adj[v].push(u);
            }
        }
    }
    let mut next_pts = pts.clone();
    for _ in 0..16 {
        for i in 0..pts.len() {
            if is_outer[i] || adj[i].is_empty() {
                continue;
            }
            let mut sx = 0.0;
            let mut sy = 0.0;
            for &nb in &adj[i] {
                sx += pts[nb][0];
                sy += pts[nb][1];
            }
            let inv = 1.0 / (adj[i].len() as f64);
            next_pts[i] = [sx * inv, sy * inv];
        }
        pts.copy_from_slice(&next_pts);
    }

    (pts, quads)
}

fn extrude_2d_quads_to_hex(
    bound: &BoundGeometry,
    pipe: &CanonicalPipe,
    pts_2d: &[[f64; 2]],
    quads_2d: &[[usize; 4]],
    n_a: usize,
) -> Result<VolumeMesh> {
    let n_pts_2d = pts_2d.len();
    let n_quads_2d = quads_2d.len();
    let n_cells = n_quads_2d * n_a;
    let (u_i, v_i) = axis_uv_indices(pipe.axis);
    let dw = pipe.length / (n_a as f64);

    let mut points = Vec::with_capacity((n_a + 1) * n_pts_2d);
    for k in 0..=n_a {
        let w = pipe.w_min + (k as f64) * dw;
        for &[u, v] in pts_2d {
            let mut pt = [0.0; 3];
            pt[pipe.axis] = w;
            pt[u_i] = pipe.center_uv[0] + u;
            pt[v_i] = pipe.center_uv[1] + v;
            points.push(pt);
        }
    }

    let pt3 = |k: usize, p2: usize| -> usize { k * n_pts_2d + p2 };
    let cell3 = |k: usize, q2: usize| -> usize { k * n_quads_2d + q2 };

    // Map every undirected 2D edge to its 1 (boundary) or 2 (internal) incident quads,
    // retaining the directed CCW edge `(a, b)` of the lowest-index owning quad.
    type QuadEdgeIncidence = (usize, usize, usize);
    let mut edge_map: HashMap<(usize, usize), Vec<QuadEdgeIncidence>> = HashMap::new();
    for (qi, &[q0, q1, q2, q3]) in quads_2d.iter().enumerate() {
        for (a, b) in [(q0, q1), (q1, q2), (q2, q3), (q3, q0)] {
            let key = if a < b { (a, b) } else { (b, a) };
            edge_map.entry(key).or_default().push((qi, a, b));
        }
    }

    let mut internal_edges: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut boundary_edges: Vec<(usize, usize, usize)> = Vec::new();
    for entries in edge_map.into_values() {
        match entries.as_slice() {
            [(q0, a0, b0), (q1, a1, b1)] => {
                if q0 < q1 {
                    internal_edges.push((*q0, *q1, *a0, *b0));
                } else {
                    internal_edges.push((*q1, *q0, *a1, *b1));
                }
            }
            [(q0, a0, b0)] => {
                boundary_edges.push((*q0, *a0, *b0));
            }
            _ => {
                return Err(CfdError::MeshTopology(
                    "non-manifold 2D edge encountered while extruding O-grid pipe".into(),
                ));
            }
        }
    }
    // Sort edges deterministically for reproducible face ordering.
    internal_edges.sort_unstable();
    boundary_edges.sort_unstable();

    let n_internal = n_a * internal_edges.len() + (n_a - 1) * n_quads_2d;
    let n_boundary = 2 * n_quads_2d + n_a * boundary_edges.len();
    let mut faces: Vec<Vec<usize>> = Vec::with_capacity(n_internal + n_boundary);
    let mut owner: Vec<usize> = Vec::with_capacity(n_internal + n_boundary);
    let mut neighbour: Vec<usize> = Vec::with_capacity(n_internal);

    // 1a. Lateral internal faces within each axial slice (owner < neighbour guaranteed).
    for k in 0..n_a {
        for &(q_own, q_nei, a, b) in &internal_edges {
            faces.push(vec![
                pt3(k, a),
                pt3(k, b),
                pt3(k + 1, b),
                pt3(k + 1, a),
            ]);
            owner.push(cell3(k, q_own));
            neighbour.push(cell3(k, q_nei));
        }
    }

    // 1b. Axial internal faces between slices k and k+1 (normal = +w_axis, owner < neighbour).
    for k in 0..(n_a - 1) {
        for (qi, &[q0, q1, q2, q3]) in quads_2d.iter().enumerate() {
            faces.push(vec![
                pt3(k + 1, q0),
                pt3(k + 1, q1),
                pt3(k + 1, q2),
                pt3(k + 1, q3),
            ]);
            owner.push(cell3(k, qi));
            neighbour.push(cell3(k + 1, qi));
        }
    }

    // 2. Boundary faces binned by exact BoundGeometry patch projection.
    let surf = SurfaceIndex::from_bound(bound);
    let mut patch_buckets: Vec<Vec<(Vec<usize>, usize)>> = vec![Vec::new(); bound.patches.len()];

    let mut w_pos = [0.0; 3];
    w_pos[pipe.axis] = 1.0;
    let mut w_neg = [0.0; 3];
    w_neg[pipe.axis] = -1.0;

    let mut push_bface = |verts: Vec<usize>, oc: usize, normal: [f64; 3]| {
        let mut c = [0.0; 3];
        for &vi in &verts {
            c = add3(c, points[vi]);
        }
        c = scale3(c, 1.0 / (verts.len() as f64));
        let pi = surf.classify_patch(c, normal);
        patch_buckets[pi].push((verts, oc));
    };

    // Bottom cap (w = w_min, outward normal = -w_axis -> reversed quad winding)
    for (qi, &[q0, q1, q2, q3]) in quads_2d.iter().enumerate() {
        push_bface(
            vec![pt3(0, q0), pt3(0, q3), pt3(0, q2), pt3(0, q1)],
            cell3(0, qi),
            w_neg,
        );
    }
    // Top cap (w = w_max, outward normal = +w_axis -> CCW quad winding)
    for (qi, &[q0, q1, q2, q3]) in quads_2d.iter().enumerate() {
        push_bface(
            vec![pt3(n_a, q0), pt3(n_a, q1), pt3(n_a, q2), pt3(n_a, q3)],
            cell3(n_a - 1, qi),
            w_pos,
        );
    }
    // Outer cylindrical wall
    for k in 0..n_a {
        for &(q_own, a, b) in &boundary_edges {
            let v0 = pt3(k, a);
            let v1 = pt3(k, b);
            let v2 = pt3(k + 1, b);
            let v3 = pt3(k + 1, a);
            let e1 = sub3(points[v1], points[v0]);
            let e2 = sub3(points[v3], points[v0]);
            let n_raw = cross3(e1, e2);
            let n_len = norm3(n_raw).max(1e-18);
            push_bface(vec![v0, v1, v2, v3], cell3(k, q_own), scale3(n_raw, 1.0 / n_len));
        }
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

    let cell_kinds = vec![CellKind::Hex; n_cells];
    VolumeMesh::from_topology_validated(
        points, faces, owner, neighbour, n_cells, cell_kinds, patches,
    )
}

fn resolve_duct_divisions(size: [f64; 3], cfg: &MeshConfig) -> Result<[usize; 3]> {
    if let Some([nx, ny, nz]) = cfg.divisions {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(CfdError::InvalidCaseSpec(format!(
                "mesh.divisions must all be >= 1, got [{nx}, {ny}, {nz}]"
            )));
        }
        return Ok([nx, ny, nz]);
    }

    let h = if let Some(target_h) = cfg.target_edge_length {
        if !target_h.is_finite() || target_h <= 0.0 {
            return Err(CfdError::InvalidCaseSpec(format!(
                "mesh.target_edge_length must be finite and > 0, got {target_h}"
            )));
        }
        target_h
    } else {
        let min_dim = size[0].min(size[1]).min(size[2]);
        (min_dim / 6.0).max(1e-9)
    };

    let mut divs = [
        (size[0] / h).round().max(1.0) as usize,
        (size[1] / h).round().max(1.0) as usize,
        (size[2] / h).round().max(1.0) as usize,
    ];

    // If default heuristic exceeds max_cells, scale down proportionally so Auto stays valid.
    if cfg.target_edge_length.is_none() {
        let total = divs[0].saturating_mul(divs[1]).saturating_mul(divs[2]);
        if total > cfg.max_cells && cfg.max_cells > 0 {
            let factor = ((cfg.max_cells as f64) / (total as f64)).cbrt() * 0.95;
            for d in &mut divs {
                *d = ((*d as f64) * factor).floor().max(1.0) as usize;
            }
        }
    }

    Ok(divs)
}

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Exact closest-point squared distance from `p` to 3D triangle `(a, b, c)` (Ericson, RTCD 5.1.5).
pub(crate) fn point_triangle_dist_sq(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dot3(ap, ap);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dot3(bp, bp);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let proj = add3(a, scale3(ab, v));
        let d = sub3(p, proj);
        return dot3(d, d);
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dot3(cp, cp);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let proj = add3(a, scale3(ac, w));
        let d = sub3(p, proj);
        return dot3(d, d);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let proj = add3(b, scale3(sub3(c, b), w));
        let d = sub3(p, proj);
        return dot3(d, d);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let proj = add3(a, add3(scale3(ab, v), scale3(ac, w)));
    let d = sub3(p, proj);
    dot3(d, d)
}
