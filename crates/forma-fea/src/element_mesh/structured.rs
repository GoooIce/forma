//! Canonical structured hexahedral (`C3D8` / `C3D20`) `ElementMesh` generators for
//! axis-aligned rectangular boxes and circular (solid O-grid & hollow concentric) cylinders.

use crate::case_spec::MeshConfig;
use crate::element_mesh::shape::{
    element_jacobian_stats, facet_area_normal_centroid, C3D20_EDGE_CORNERS, C3D20_OUTWARD_FACES,
    C3D8_OUTWARD_FACES,
};
use crate::element_mesh::{
    assemble_patch_groups, compute_bbox, ElementKind, ElementMesh, FacetKind, SurfaceFacet,
};
use crate::error::{FeaError, Result};
use forma_cae::mesher::ThroughThicknessReport;
use forma_cae::patches::BoundSurface;
use forma_cae::surface_index::SurfaceIndex;
use forma_cae::vec3::{add3, norm3, scale3, sub3};
use std::collections::{BTreeSet, HashMap};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

/// Detected axis-aligned rectangular box domain in SI metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanonicalBox {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

/// Detected axis-aligned circular cylinder (solid or hollow thick-walled annulus) in SI metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanonicalCylinder {
    /// Principal cylinder axis (`0` = X, `1` = Y, `2` = Z).
    pub axis: usize,
    /// Cross-section center in the `(u, v)` plane orthogonal to `axis`.
    pub center_uv: [f64; 2],
    pub w_min: f64,
    pub w_max: f64,
    /// `Some(r_inner)` for a hollow thick-walled tube / Lamé cylinder; `None` for a solid cylinder.
    pub inner_radius: Option<f64>,
    pub outer_radius: f64,
    pub length: f64,
}

#[inline]
fn axis_uv_indices(axis: usize) -> (usize, usize) {
    match axis {
        0 => (1, 2), // w=+X, u=+Y, v=+Z (Y x Z = +X)
        1 => (2, 0), // w=+Y, u=+Z, v=+X (Z x X = +Y)
        _ => (0, 1), // w=+Z, u=+X, v=+Y (X x Y = +Z)
    }
}

#[inline]
fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Detect whether `surface` is a canonical axis-aligned rectangular box.
pub fn detect_canonical_box(surface: &BoundSurface) -> Option<CanonicalBox> {
    if surface.mesh.faces.len() < 6 {
        return None;
    }
    let bb = surface.mesh.aabb();
    let min = [bb.min.x, bb.min.y, bb.min.z];
    let max = [bb.max.x, bb.max.y, bb.max.z];
    let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    let min_dim = size[0].min(size[1]).min(size[2]);
    if !min_dim.is_finite() || min_dim <= 1e-12 {
        return None;
    }

    let box_vol = size[0] * size[1] * size[2];
    let box_area = 2.0 * (size[0] * size[1] + size[1] * size[2] + size[2] * size[0]);
    if (surface.volume_m3 - box_vol).abs() > 1e-3 * box_vol {
        return None;
    }
    if (surface.total_surface_area_m2 - box_area).abs() > 1e-3 * box_area {
        return None;
    }

    let plane_tol = 1e-4 * min_dim;
    for fi in 0..surface.mesh.faces.len() {
        let n = surface.mesh.face_normal(fi);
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
        for &vi in &surface.mesh.faces[fi].verts {
            let v = surface.mesh.verts[vi];
            let coords = [v.x, v.y, v.z];
            if (coords[axis] - target_coord).abs() > plane_tol {
                return None;
            }
        }
    }

    Some(CanonicalBox { min, max })
}

/// Detect whether `surface` is a canonical axis-aligned solid or hollow thick-walled circular cylinder.
pub fn detect_canonical_cylinder(surface: &BoundSurface) -> Option<CanonicalCylinder> {
    if surface.mesh.faces.len() < 10 || detect_canonical_box(surface).is_some() {
        return None;
    }
    let bb = surface.mesh.aabb();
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
        let r_outer_nom = 0.25 * (du + dv);
        let cap_tol = 1e-4 * length.max(r_outer_nom);

        let mut valid_axis = true;
        let mut has_min_cap = false;
        let mut has_max_cap = false;
        let mut outer_bins: BTreeSet<i32> = BTreeSet::new();
        let mut inner_bins: BTreeSet<i32> = BTreeSet::new();
        let mut inner_r_sum = 0.0_f64;
        let mut inner_r_cnt = 0usize;
        let mut outer_r_sum = 0.0_f64;
        let mut outer_r_cnt = 0usize;
        let mut radial_radii: Vec<(f64, bool)> = Vec::new(); // (r, is_inward)

        for fi in 0..surface.mesh.faces.len() {
            let n = surface.mesh.face_normal(fi);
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
                for &vi in &surface.mesh.faces[fi].verts {
                    let pt = surface.mesh.verts[vi];
                    let c = [pt.x, pt.y, pt.z];
                    let r = (c[u_i] - cu).hypot(c[v_i] - cv);
                    if (c[axis] - target_w).abs() > cap_tol || r > r_outer_nom * 1.05 {
                        valid_axis = false;
                        break;
                    }
                }
            } else if nw.abs() < 1e-2 {
                let fc = surface.mesh.face_centroid(fi);
                let fc_arr = [fc.x, fc.y, fc.z];
                let ru = fc_arr[u_i] - cu;
                let rv = fc_arr[v_i] - cv;
                let r_fc = ru.hypot(rv);
                if r_fc <= 1e-12 {
                    valid_axis = false;
                    break;
                }
                let radial_dot = (ru * nv[u_i] + rv * nv[v_i]) / r_fc;
                if radial_dot.abs() < 0.85 {
                    valid_axis = false;
                    break;
                }
                let is_inward = radial_dot < 0.0;
                let ang_deg = rv.atan2(ru).to_degrees();
                let bin = (ang_deg / 5.0).round() as i32;
                if is_inward {
                    inner_bins.insert(bin);
                } else {
                    outer_bins.insert(bin);
                }
                for &vi in &surface.mesh.faces[fi].verts {
                    let pt = surface.mesh.verts[vi];
                    let c = [pt.x, pt.y, pt.z];
                    let r = (c[u_i] - cu).hypot(c[v_i] - cv);
                    radial_radii.push((r, is_inward));
                    if is_inward {
                        inner_r_sum += r;
                        inner_r_cnt += 1;
                    } else {
                        outer_r_sum += r;
                        outer_r_cnt += 1;
                    }
                }
            } else {
                valid_axis = false;
            }

            if !valid_axis {
                break;
            }
        }

        if !valid_axis || !has_min_cap || !has_max_cap || outer_bins.len() < 8 || outer_r_cnt == 0 {
            continue;
        }

        let r_outer = outer_r_sum / (outer_r_cnt as f64);
        let inner_radius = if inner_r_cnt > 0 {
            if inner_bins.len() < 8 {
                continue;
            }
            let r_in = inner_r_sum / (inner_r_cnt as f64);
            if r_in <= 0.02 * r_outer || r_in >= 0.98 * r_outer {
                continue;
            }
            Some(r_in)
        } else {
            None
        };

        // Verify all radial vertices sit tightly on either r_inner or r_outer.
        let mut radii_ok = true;
        for (r, is_inward) in radial_radii {
            let target_r = if is_inward {
                inner_radius.unwrap_or(r_outer)
            } else {
                r_outer
            };
            if (r - target_r).abs() > 0.08 * target_r {
                radii_ok = false;
                break;
            }
        }
        if !radii_ok {
            continue;
        }

        let (cyl_vol, cyl_area) = if let Some(ri) = inner_radius {
            let v = PI * (r_outer * r_outer - ri * ri) * length;
            let a = 2.0 * PI * (r_outer * r_outer - ri * ri) + 2.0 * PI * (r_outer + ri) * length;
            (v, a)
        } else {
            let v = PI * r_outer * r_outer * length;
            let a = 2.0 * PI * r_outer * (r_outer + length);
            (v, a)
        };

        if (surface.volume_m3 - cyl_vol).abs() > 0.08 * cyl_vol {
            continue;
        }
        if (surface.total_surface_area_m2 - cyl_area).abs() > 0.08 * cyl_area {
            continue;
        }

        return Some(CanonicalCylinder {
            axis,
            center_uv: [cu, cv],
            w_min,
            w_max,
            inner_radius,
            outer_radius: r_outer,
            length,
        });
    }

    None
}

/// Build a structured hexahedral (`C3D8` or `C3D20`) [`ElementMesh`] for a canonical
/// axis-aligned rectangular box [`BoundSurface`].
pub fn build_structured_box_hex(
    surface: &BoundSurface,
    cfg: &MeshConfig,
) -> Result<(ElementMesh, ThroughThicknessReport)> {
    let cbox = detect_canonical_box(surface).ok_or_else(|| {
        FeaError::MeshTopology("geometry is not a canonical axis-aligned rectangular box".into())
    })?;

    let size = [
        cbox.max[0] - cbox.min[0],
        cbox.max[1] - cbox.min[1],
        cbox.max[2] - cbox.min[2],
    ];
    let [nx, ny, nz] = resolve_box_divisions(size, cfg)?;
    let n_elems = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| FeaError::MeshTopology("structured box element count overflow".into()))?;
    if n_elems > cfg.max_elements {
        return Err(FeaError::MeshTopology(format!(
            "structured box requires {n_elems} elements, exceeding max_elements ({})",
            cfg.max_elements
        )));
    }

    let dx = size[0] / (nx as f64);
    let dy = size[1] / (ny as f64);
    let dz = size[2] / (nz as f64);
    let pt_idx = |i: usize, j: usize, k: usize| -> usize { (k * (ny + 1) + j) * (nx + 1) + i };
    let elem_idx = |i: usize, j: usize, k: usize| -> usize { (k * ny + j) * nx + i };

    let mut corner_nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for k in 0..=nz {
        let z = cbox.min[2] + (k as f64) * dz;
        for j in 0..=ny {
            let y = cbox.min[1] + (j as f64) * dy;
            for i in 0..=nx {
                let x = cbox.min[0] + (i as f64) * dx;
                corner_nodes.push([x, y, z]);
            }
        }
    }

    let mut hex8_elems = Vec::with_capacity(n_elems);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                hex8_elems.push([
                    pt_idx(i, j, k),
                    pt_idx(i + 1, j, k),
                    pt_idx(i + 1, j + 1, k),
                    pt_idx(i, j + 1, k),
                    pt_idx(i, j, k + 1),
                    pt_idx(i + 1, j, k + 1),
                    pt_idx(i + 1, j + 1, k + 1),
                    pt_idx(i, j + 1, k + 1),
                ]);
            }
        }
    }

    // Collect exterior faces `(elem_idx, local_face_1based)` directly on all 6 box sides:
    // S1: k=0 (-Z), S2: k=nz-1 (+Z), S3: j=0 (-Y), S4: i=nx-1 (+X), S5: j=ny-1 (+Y), S6: i=0 (-X)
    let mut bface_refs: Vec<(usize, u8)> = Vec::with_capacity(2 * (nx * ny + ny * nz + nx * nz));
    for j in 0..ny {
        for i in 0..nx {
            bface_refs.push((elem_idx(i, j, 0), 1));
            bface_refs.push((elem_idx(i, j, nz - 1), 2));
        }
    }
    for k in 0..nz {
        for i in 0..nx {
            bface_refs.push((elem_idx(i, 0, k), 3));
            bface_refs.push((elem_idx(i, ny - 1, k), 5));
        }
    }
    for k in 0..nz {
        for j in 0..ny {
            bface_refs.push((elem_idx(nx - 1, j, k), 4));
            bface_refs.push((elem_idx(0, j, k), 6));
        }
    }

    let hex_kind = cfg.resolved_hex_kind();
    let mesh = finalize_structured_hex(
        surface,
        hex_kind,
        corner_nodes,
        hex8_elems,
        &bface_refs,
        None,
        false,
    )?;

    let min_layers = nx.min(ny).min(nz);
    let min_wall_m = size[0].min(size[1]).min(size[2]);
    let mean_layers = (nx + ny + nz) as f64 / 3.0;
    let tt = make_structured_through_thickness(min_layers, mean_layers, min_wall_m);
    Ok((mesh, tt))
}

/// Build a structured hexahedral (`C3D8` or `C3D20`) [`ElementMesh`] for a canonical
/// axis-aligned circular cylinder — supporting both **solid cylinders** (5-block O-grid,
/// zero polar singularity) and **hollow thick-walled cylinders** (concentric radial-ring grid
/// suited to Lamé pressurized cylinder analysis).
///
/// For `C3D20` with `curved_midnodes = true`, circumferential mid-edge nodes on curved
/// cylindrical walls are placed directly on the analytical circular arcs (`r = R_outer` and,
/// when hollow, `r = R_inner`) with positive Gauss-point Jacobian verification.
pub fn build_structured_cylinder_hex(
    surface: &BoundSurface,
    cfg: &MeshConfig,
) -> Result<(ElementMesh, ThroughThicknessReport)> {
    let cyl = detect_canonical_cylinder(surface).ok_or_else(|| {
        FeaError::MeshTopology(
            "geometry is not a canonical axis-aligned solid or hollow circular cylinder".into(),
        )
    })?;

    let hex_kind = cfg.resolved_hex_kind();
    let (pts_2d, quads_2d, radial_layers, n_a, exact_r_outer, exact_r_inner) =
        if let Some(ri_raw) = cyl.inner_radius {
            let (n_c, n_r, n_a) = resolve_hollow_cyl_divisions(&cyl, ri_raw, cfg)?;
            let n_elems = n_c
                .checked_mul(n_r)
                .and_then(|v| v.checked_mul(n_a))
                .ok_or_else(|| {
                    FeaError::MeshTopology("hollow cylinder element count overflow".into())
                })?;
            if n_elems > cfg.max_elements {
                return Err(FeaError::MeshTopology(format!(
                    "structured hollow cylinder requires {n_elems} elements, exceeding max_elements ({})",
                    cfg.max_elements
                )));
            }
            let (pts_2d, quads_2d) = build_annular_2d(ri_raw, cyl.outer_radius, n_c, n_r);
            (pts_2d, quads_2d, n_r, n_a, cyl.outer_radius, Some(ri_raw))
        } else {
            let (n_c_side, n_r, n_a) = resolve_solid_cyl_divisions(&cyl, cfg)?;
            let quads_per_slice = n_c_side * n_c_side + 4 * n_c_side * n_r;
            let n_elems = quads_per_slice.checked_mul(n_a).ok_or_else(|| {
                FeaError::MeshTopology("solid cylinder element count overflow".into())
            })?;
            if n_elems > cfg.max_elements {
                return Err(FeaError::MeshTopology(format!(
                    "structured solid cylinder requires {n_elems} elements, exceeding max_elements ({})",
                    cfg.max_elements
                )));
            }
            let r_outer = if hex_kind == ElementKind::C3D20 && cfg.curved_midnodes {
                cyl.outer_radius
            } else {
                let m_circ = 4 * n_c_side;
                let target_cap_area = surface.volume_m3 / cyl.length;
                let poly_factor = 0.5 * (m_circ as f64) * (TAU / (m_circ as f64)).sin();
                (target_cap_area / poly_factor).sqrt()
            };
            let (pts_2d, quads_2d) = build_ogrid_2d(r_outer, n_c_side, n_r);
            (pts_2d, quads_2d, n_c_side + 2 * n_r, n_a, r_outer, None)
        };

    let n_pts_2d = pts_2d.len();
    let n_quads_2d = quads_2d.len();
    let (u_i, v_i) = axis_uv_indices(cyl.axis);
    let dw = cyl.length / (n_a as f64);

    let mut corner_nodes = Vec::with_capacity((n_a + 1) * n_pts_2d);
    for k in 0..=n_a {
        let w = cyl.w_min + (k as f64) * dw;
        for &[u, v] in &pts_2d {
            let mut pt = [0.0; 3];
            pt[cyl.axis] = w;
            pt[u_i] = cyl.center_uv[0] + u;
            pt[v_i] = cyl.center_uv[1] + v;
            corner_nodes.push(pt);
        }
    }

    let pt3 = |k: usize, p2: usize| -> usize { k * n_pts_2d + p2 };
    let elem3 = |k: usize, q2: usize| -> usize { k * n_quads_2d + q2 };

    let mut hex8_elems = Vec::with_capacity(n_a * n_quads_2d);
    for k in 0..n_a {
        for &[q0, q1, q2, q3] in &quads_2d {
            hex8_elems.push([
                pt3(k, q0),
                pt3(k, q1),
                pt3(k, q2),
                pt3(k, q3),
                pt3(k + 1, q0),
                pt3(k + 1, q1),
                pt3(k + 1, q2),
                pt3(k + 1, q3),
            ]);
        }
    }

    // Identify 2D boundary edges to map directly onto hex lateral CalculiX local faces:
    // Quad local edge 0:(0,1)->S3, 1:(1,2)->S4, 2:(2,3)->S5, 3:(3,0)->S6.
    let mut edge_count: HashMap<(usize, usize), usize> = HashMap::new();
    for &[q0, q1, q2, q3] in &quads_2d {
        for (a, b) in [(q0, q1), (q1, q2), (q2, q3), (q3, q0)] {
            *edge_count.entry(edge_key(a, b)).or_insert(0) += 1;
        }
    }

    let mut bface_refs: Vec<(usize, u8)> = Vec::new();
    // Bottom cap (S1) and top cap (S2).
    for q2 in 0..n_quads_2d {
        bface_refs.push((elem3(0, q2), 1));
        bface_refs.push((elem3(n_a - 1, q2), 2));
    }
    // Lateral boundary faces (inner and/or outer cylindrical walls).
    let edge_to_ccx_face: [u8; 4] = [3, 4, 5, 6];
    for k in 0..n_a {
        for (q2, &[n0, n1, n2, n3]) in quads_2d.iter().enumerate() {
            let edges = [(n0, n1), (n1, n2), (n2, n3), (n3, n0)];
            for (ei, (a, b)) in edges.into_iter().enumerate() {
                if edge_count.get(&edge_key(a, b)).copied().unwrap_or(0) == 1 {
                    bface_refs.push((elem3(k, q2), edge_to_ccx_face[ei]));
                }
            }
        }
    }

    let arc_spec = CylinderArcProjection {
        axis: cyl.axis,
        center_uv: cyl.center_uv,
        outer_radius: exact_r_outer,
        inner_radius: exact_r_inner,
    };

    let mesh = finalize_structured_hex(
        surface,
        hex_kind,
        corner_nodes,
        hex8_elems,
        &bface_refs,
        Some(&arc_spec),
        cfg.curved_midnodes,
    )?;

    let wall_thickness_m = if let Some(ri) = cyl.inner_radius {
        (cyl.outer_radius - ri).min(cyl.length)
    } else {
        (2.0 * cyl.outer_radius).min(cyl.length)
    };
    let min_layers = radial_layers.min(n_a);
    let mean_layers = 0.5 * ((radial_layers + n_a) as f64);
    let tt = make_structured_through_thickness(min_layers, mean_layers, wall_thickness_m);
    Ok((mesh, tt))
}

#[derive(Debug, Clone, Copy)]
struct CylinderArcProjection {
    axis: usize,
    center_uv: [f64; 2],
    outer_radius: f64,
    inner_radius: Option<f64>,
}

fn finalize_structured_hex(
    surface: &BoundSurface,
    hex_kind: ElementKind,
    corner_nodes: Vec<[f64; 3]>,
    hex8_elems: Vec<[usize; 8]>,
    bface_refs: &[(usize, u8)],
    arc_proj: Option<&CylinderArcProjection>,
    curved_midnodes: bool,
) -> Result<ElementMesh> {
    let n_corner_nodes = corner_nodes.len();
    let patch_names: Vec<String> = surface.patches.iter().map(|p| p.name.clone()).collect();
    let default_free = surface
        .patches
        .iter()
        .find(|p| p.is_default_fallback)
        .map(|p| p.name.as_str())
        .unwrap_or("free");
    let surf_idx = SurfaceIndex::from_surface(surface);

    let (nodes, elements, curved_projected, curved_reverted) = match hex_kind {
        ElementKind::C3D8 => {
            let elems: Vec<Vec<usize>> = hex8_elems.into_iter().map(|e| e.to_vec()).collect();
            (corner_nodes, elems, 0usize, 0usize)
        }
        ElementKind::C3D20 => {
            let mut nodes = corner_nodes;
            let mut edge_to_mid: HashMap<(usize, usize), usize> =
                HashMap::with_capacity(hex8_elems.len() * 4);
            let mut mid_incident: HashMap<usize, Vec<usize>> = HashMap::new();
            let mut elems = Vec::with_capacity(hex8_elems.len());

            for (ei, corners) in hex8_elems.into_iter().enumerate() {
                let mut conn = Vec::with_capacity(20);
                conn.extend_from_slice(&corners);
                for (la, lb) in C3D20_EDGE_CORNERS {
                    let ga = corners[la];
                    let gb = corners[lb];
                    let key = edge_key(ga, gb);
                    let mid = *edge_to_mid.entry(key).or_insert_with(|| {
                        let idx = nodes.len();
                        nodes.push(scale3(add3(nodes[ga], nodes[gb]), 0.5));
                        idx
                    });
                    conn.push(mid);
                    mid_incident.entry(mid).or_default().push(ei);
                }
                elems.push(conn);
            }

            let mut projected = 0usize;
            let mut reverted = 0usize;
            if curved_midnodes {
                if let Some(arc) = arc_proj {
                    let (u_i, v_i) = axis_uv_indices(arc.axis);
                    let mut sorted_edges: Vec<((usize, usize), usize)> =
                        edge_to_mid.into_iter().collect();
                    sorted_edges.sort_unstable_by_key(|(k, _)| *k);

                    for ((ga, gb), mid_idx) in sorted_edges {
                        let pa = nodes[ga];
                        let pb = nodes[gb];
                        // Only curve circumferential edges lying on the same axial slice.
                        if (pa[arc.axis] - pb[arc.axis]).abs() > 1e-9 {
                            continue;
                        }
                        let ra = (pa[u_i] - arc.center_uv[0]).hypot(pa[v_i] - arc.center_uv[1]);
                        let rb = (pb[u_i] - arc.center_uv[0]).hypot(pb[v_i] - arc.center_uv[1]);
                        let target_r = if (ra - arc.outer_radius).abs() < 1e-3 * arc.outer_radius
                            && (rb - arc.outer_radius).abs() < 1e-3 * arc.outer_radius
                        {
                            Some(arc.outer_radius)
                        } else {
                            arc.inner_radius.filter(|&ri| {
                                (ra - ri).abs() < 1e-3 * ri && (rb - ri).abs() < 1e-3 * ri
                            })
                        };

                        let Some(r_target) = target_r else {
                            continue;
                        };
                        let straight = nodes[mid_idx];
                        let du = straight[u_i] - arc.center_uv[0];
                        let dv = straight[v_i] - arc.center_uv[1];
                        let r_mid = du.hypot(dv);
                        if r_mid <= 1e-12 || (r_target - r_mid).abs() <= 1e-12 * r_target {
                            continue;
                        }
                        let mut cand = straight;
                        cand[u_i] = arc.center_uv[0] + du * (r_target / r_mid);
                        cand[v_i] = arc.center_uv[1] + dv * (r_target / r_mid);

                        if let Some(inc) = mid_incident.get(&mid_idx) {
                            nodes[mid_idx] = cand;
                            let ok = inc.iter().all(|&ei| {
                                let (min_j, _, _) =
                                    element_jacobian_stats(ElementKind::C3D20, &nodes, &elems[ei]);
                                min_j.is_finite() && min_j > 0.0
                            });
                            if ok {
                                projected += 1;
                            } else {
                                nodes[mid_idx] = straight;
                                reverted += 1;
                            }
                        }
                    }
                }
            }

            (nodes, elems, projected, reverted)
        }
        other => {
            return Err(FeaError::MeshTopology(format!(
                "finalize_structured_hex expected C3D8 or C3D20, got {other:?}"
            )));
        }
    };

    let facet_kind = if hex_kind == ElementKind::C3D20 {
        FacetKind::Quad8
    } else {
        FacetKind::Quad4
    };

    let mut boundary_facets = Vec::with_capacity(bface_refs.len());
    for &(ei, local_face) in bface_refs {
        let elem = &elements[ei];
        let f_nodes: Vec<usize> = if hex_kind == ElementKind::C3D20 {
            let (local, _) = C3D20_OUTWARD_FACES[(local_face as usize) - 1];
            local.iter().map(|&li| elem[li]).collect()
        } else {
            let (local, _) = C3D8_OUTWARD_FACES[(local_face as usize) - 1];
            local.iter().map(|&li| elem[li]).collect()
        };
        let (area_m2, normal, centroid) = facet_area_normal_centroid(facet_kind, &nodes, &f_nodes);
        let patch_idx = surf_idx.classify_patch(centroid, normal);
        boundary_facets.push(SurfaceFacet {
            kind: facet_kind,
            nodes: f_nodes,
            element: ei,
            local_face,
            patch_idx,
            normal,
            area_m2,
            centroid,
        });
    }

    let patches = assemble_patch_groups(
        &patch_names,
        default_free,
        &boundary_facets,
        n_corner_nodes,
    );

    let mut total_volume_m3 = 0.0_f64;
    for elem in &elements {
        let (_, _, vol) = element_jacobian_stats(hex_kind, &nodes, elem);
        total_volume_m3 += vol;
    }
    let (bbox_min, bbox_max) = compute_bbox(&nodes);

    Ok(ElementMesh {
        kind: hex_kind,
        nodes,
        elements,
        n_corner_nodes,
        boundary_facets,
        patches,
        total_volume_m3,
        bbox_min,
        bbox_max,
        curved_midnodes_projected: curved_projected,
        curved_midnodes_reverted: curved_reverted,
    })
}

fn make_structured_through_thickness(
    min_layers: usize,
    mean_layers: f64,
    min_wall_thickness_m: f64,
) -> ThroughThicknessReport {
    let passed = min_layers >= 2;
    let warning = if passed {
        None
    } else {
        Some(format!(
            "thin-wall resolution warning: minimum {min_layers} element layer(s) across wall thickness ({:.3} mm); recommend >= 2 elements through thickness for accurate bending stresses",
            min_wall_thickness_m * 1e3
        ))
    };
    ThroughThicknessReport {
        min_elements_across_wall: min_layers,
        mean_elements_across_wall: mean_layers,
        min_wall_thickness_m,
        under_resolved_chords: usize::from(!passed),
        total_chords: 1,
        under_resolved_fraction: if passed { 0.0 } else { 1.0 },
        passed,
        warning,
    }
}

fn resolve_box_divisions(size: [f64; 3], cfg: &MeshConfig) -> Result<[usize; 3]> {
    if let Some([nx, ny, nz]) = cfg.divisions {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(FeaError::InvalidCaseSpec(format!(
                "mesh.divisions must all be >= 1, got [{nx}, {ny}, {nz}]"
            )));
        }
        return Ok([nx, ny, nz]);
    }
    let h = if let Some(target_h) = cfg.target_edge_length {
        if !target_h.is_finite() || target_h <= 0.0 {
            return Err(FeaError::InvalidCaseSpec(format!(
                "mesh.target_edge_length must be finite and > 0, got {target_h}"
            )));
        }
        target_h
    } else {
        let min_dim = size[0].min(size[1]).min(size[2]);
        // Default to >= 2 elements across the thinnest box dimension.
        (min_dim / 3.0).max(1e-9)
    };
    let mut divs = [
        (size[0] / h).round().max(1.0) as usize,
        (size[1] / h).round().max(1.0) as usize,
        (size[2] / h).round().max(1.0) as usize,
    ];
    if cfg.target_edge_length.is_none() {
        for d in &mut divs {
            *d = (*d).max(2);
        }
        let total = divs[0].saturating_mul(divs[1]).saturating_mul(divs[2]);
        if total > cfg.max_elements && cfg.max_elements > 0 {
            let factor = ((cfg.max_elements as f64) / (total as f64)).cbrt() * 0.95;
            for d in &mut divs {
                *d = ((*d as f64) * factor).floor().max(1.0) as usize;
            }
        }
    }
    Ok(divs)
}

fn resolve_solid_cyl_divisions(
    cyl: &CanonicalCylinder,
    cfg: &MeshConfig,
) -> Result<(usize, usize, usize)> {
    let n_c = if let Some(nc_tot) = cfg.circumferential_divisions {
        (nc_tot / 4).max(2)
    } else if let Some(h) = cfg.target_edge_length {
        let circ_segs = (TAU * cyl.outer_radius / h).round().max(12.0) as usize;
        (circ_segs / 4).max(3)
    } else {
        4 // 16 circumferential segments
    };
    let n_r = if let Some(nr) = cfg.radial_divisions {
        nr.max(1)
    } else if let Some(h) = cfg.target_edge_length {
        ((0.5 * cyl.outer_radius) / h).round().max(1.0) as usize
    } else {
        2
    };
    let n_a = if let Some(na) = cfg.axial_divisions {
        na.max(1)
    } else if let Some(h) = cfg.target_edge_length {
        (cyl.length / h).round().max(1.0) as usize
    } else {
        ((cyl.length / cyl.outer_radius).round() as usize).clamp(2, 24)
    };
    Ok((n_c, n_r, n_a))
}

fn resolve_hollow_cyl_divisions(
    cyl: &CanonicalCylinder,
    r_inner: f64,
    cfg: &MeshConfig,
) -> Result<(usize, usize, usize)> {
    let wall_t = (cyl.outer_radius - r_inner).max(1e-9);
    let n_c = if let Some(nc) = cfg.circumferential_divisions {
        nc.max(8)
    } else if let Some(h) = cfg.target_edge_length {
        (TAU * cyl.outer_radius / h).round().max(16.0) as usize
    } else {
        24
    };
    let n_r = if let Some(nr) = cfg.radial_divisions {
        nr.max(1)
    } else if let Some(h) = cfg.target_edge_length {
        (wall_t / h).round().max(1.0) as usize
    } else {
        3
    };
    let n_a = if let Some(na) = cfg.axial_divisions {
        na.max(1)
    } else if let Some(h) = cfg.target_edge_length {
        (cyl.length / h).round().max(1.0) as usize
    } else {
        (cyl.length / wall_t).round().clamp(2.0, 20.0) as usize
    };
    Ok((n_c, n_r, n_a))
}

/// Build strictly CCW 2D concentric annular quad mesh for a hollow cylinder cross-section.
fn build_annular_2d(
    r_inner: f64,
    r_outer: f64,
    n_c: usize,
    n_r: usize,
) -> (Vec<[f64; 2]>, Vec<[usize; 4]>) {
    let mut pts = Vec::with_capacity((n_r + 1) * n_c);
    for ir in 0..=n_r {
        let frac = (ir as f64) / (n_r as f64);
        let r = r_inner + frac * (r_outer - r_inner);
        for ic in 0..n_c {
            let theta = TAU * (ic as f64) / (n_c as f64);
            let (sin_t, cos_t) = theta.sin_cos();
            pts.push([r * cos_t, r * sin_t]);
        }
    }
    let idx = |ir: usize, ic: usize| -> usize { ir * n_c + (ic % n_c) };
    let mut quads = Vec::with_capacity(n_r * n_c);
    for ir in 0..n_r {
        for ic in 0..n_c {
            let icn = (ic + 1) % n_c;
            // CCW in (u, v): (r_in, t) -> (r_out, t) -> (r_out, t+1) -> (r_in, t+1)
            quads.push([idx(ir, ic), idx(ir + 1, ic), idx(ir + 1, icn), idx(ir, icn)]);
        }
    }
    (pts, quads)
}

/// Build a strictly CCW 5-block butterfly O-grid 2D quad mesh on a disk of radius `radius`.
fn build_ogrid_2d(radius: f64, n_c: usize, n_r: usize) -> (Vec<[f64; 2]>, Vec<[usize; 4]>) {
    let m_circ = 4 * n_c;
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity((n_c + 1) * (n_c + 1) + n_r * m_circ);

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
            quads.push([
                core[j][i],
                core[j][i + 1],
                core[j + 1][i + 1],
                core[j + 1][i],
            ]);
        }
    }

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

    for r in 0..n_r {
        for t in 0..m_circ {
            let tn = (t + 1) % m_circ;
            quads.push([ring[r][t], ring[r + 1][t], ring[r + 1][tn], ring[r][tn]]);
        }
    }

    // Harmonic interior smoothing (outer circle fixed).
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

    let _ = (add3, norm3, sub3);
    (pts, quads)
}
