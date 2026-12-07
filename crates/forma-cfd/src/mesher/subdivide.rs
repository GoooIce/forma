//! Watertight surface long-edge pre-subdivision preserving 100% of `Boundary Patch` tags.

use crate::error::{CfdError, Result};
use crate::patches::{BoundGeometry, BoundPatch};
use forma_core::invariants::MeshInvariants;
use forma_core::mesh::edge_key;
use forma_core::math::Vec3;
use forma_core::PolyMesh;
use std::collections::{BTreeMap, HashMap};

const MAX_EDGE_SEGMENTS: usize = 1024;
const MAX_SURFACE_TRIS: usize = 400_000;
const MAX_REFINEMENT_PASSES: usize = 24;

struct TriAccum {
    verts: Vec<Vec3>,
    tris: Vec<[usize; 3]>,
    patches: Vec<usize>,
}

impl TriAccum {
    fn emit_quad_pair(&mut self, quad: [usize; 4], patch_idx: usize) {
        let [a, b, c, d] = quad;
        let d_ac = (self.verts[a] - self.verts[c]).len_sq();
        let d_bd = (self.verts[b] - self.verts[d]).len_sq();
        if d_ac <= d_bd {
            self.tris.push([a, b, c]);
            self.tris.push([a, c, d]);
        } else {
            self.tris.push([a, b, d]);
            self.tris.push([b, c, d]);
        }
        self.patches.push(patch_idx);
        self.patches.push(patch_idx);
    }

    /// Split triangle `(a, b, c)` where `(a, b)` has midpoint `m_ab` and `(c, a)` has midpoint
    /// `m_ca` while `(b, c)` is unsplit.
    fn split_two_edges(&mut self, tri: [usize; 3], m_ab: usize, m_ca: usize, patch_idx: usize) {
        let [a, b, c] = tri;
        self.tris.push([a, m_ab, m_ca]);
        self.patches.push(patch_idx);
        self.emit_quad_pair([m_ab, b, c, m_ca], patch_idx);
    }
}

/// Subdivide long edges on a bound watertight surface mesh down to `target_edge_len` (metres)
/// while preserving watertightness, manifold topology, enclosed volume, and 100% of
/// `Boundary Patch` assignments and areas.
pub fn subdivide_long_edges(
    bound: &BoundGeometry,
    target_edge_len: f64,
) -> Result<BoundGeometry> {
    if !target_edge_len.is_finite() || target_edge_len <= 0.0 {
        return Err(CfdError::InvalidMesh(format!(
            "target_edge_len must be finite and > 0, got {target_edge_len}"
        )));
    }
    if bound.mesh.verts.is_empty() || bound.mesh.faces.is_empty() {
        return Err(CfdError::InvalidMesh(
            "cannot subdivide an empty surface mesh".into(),
        ));
    }
    if bound.face_patch.len() != bound.mesh.faces.len() {
        return Err(CfdError::InvalidMesh(format!(
            "BoundGeometry face_patch length ({}) does not match face count ({})",
            bound.face_patch.len(),
            bound.mesh.faces.len()
        )));
    }

    // Pass 0: recover coplanar convex quads from triangulated planar strips (e.g. CSG
    // boolean output on cylinder walls) so long strips subdivide as clean grids instead of
    // recursively bisecting skinny diagonals into micro-slivers.
    let working_faces = recover_coplanar_quads(&bound.mesh, &bound.face_patch);

    let mut verts: Vec<Vec3> = bound.mesh.verts.clone();
    let mut edge_chains: HashMap<(usize, usize), Vec<usize>> = HashMap::new();

    // Pass 1a: identify quads whose opposite edges need identical subdivision counts, and
    // only pre-split edges where EVERY incident face is such a quad (prevents collinear
    // multi-vertex fan explosions on high-aspect-ratio CSG boolean triangles).
    let mut edge_incidents: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (fi, (fverts, _)) in working_faces.iter().enumerate() {
        let k = fverts.len();
        for i in 0..k {
            let u = fverts[i];
            let v = fverts[(i + 1) % k];
            if u != v {
                edge_incidents.entry(edge_key(u, v)).or_default().push(fi);
            }
        }
    }

    let edge_desired_segs = |u: usize, v: usize, pts: &[Vec3]| -> usize {
        let len = (pts[v] - pts[u]).len();
        (len / target_edge_len).ceil().max(1.0) as usize
    };

    let mut is_structured_quad = vec![false; working_faces.len()];
    for (fi, (fverts, _)) in working_faces.iter().enumerate() {
        if fverts.len() == 4 {
            let [v0, v1, v2, v3] = [fverts[0], fverts[1], fverts[2], fverts[3]];
            let nu0 = edge_desired_segs(v0, v1, &verts);
            let nu1 = edge_desired_segs(v3, v2, &verts);
            let nv0 = edge_desired_segs(v0, v3, &verts);
            let nv1 = edge_desired_segs(v1, v2, &verts);
            if nu0 == nu1 && nv0 == nv1 && (nu0 > 1 || nv0 > 1) {
                is_structured_quad[fi] = true;
            }
        }
    }

    // Only pre-split an edge if every face incident to it is a matching structured quad
    // (or the edge itself needs only 1 segment).
    for (key, inc_faces) in &edge_incidents {
        let (a, b) = *key;
        let all_quads = inc_faces.iter().all(|&fi| is_structured_quad[fi]);
        let segs = if all_quads {
            edge_desired_segs(a, b, &verts)
        } else {
            1
        };
        if segs > MAX_EDGE_SEGMENTS {
            let len = (verts[b] - verts[a]).len();
            return Err(CfdError::InvalidMesh(format!(
                "target_edge_len {target_edge_len:.3e} m requires {segs} segments on edge of length {len:.3e} m (limit {MAX_EDGE_SEGMENTS})"
            )));
        }
        let pa = verts[a];
        let pb = verts[b];
        let mut chain = Vec::with_capacity(segs + 1);
        chain.push(a);
        for s in 1..segs {
            let t = (s as f64) / (segs as f64);
            let idx = verts.len();
            verts.push(pa + (pb - pa) * t);
            chain.push(idx);
        }
        chain.push(b);
        edge_chains.insert(*key, chain);
    }

    // Pass 1b: decompose each working face into conformal triangles.
    // Matching-subdivision quads become clean bilinear grids; convex planar n-gons
    // become symmetric centroid fans; general/concave polygons use planar ear-clipping.
    let mut acc = TriAccum {
        verts,
        tris: Vec::with_capacity(working_faces.len() * 2),
        patches: Vec::with_capacity(working_faces.len() * 2),
    };

    for (fverts, patch_idx) in &working_faces {
        let patch_idx = *patch_idx;
        let k = fverts.len();
        if k < 3 {
            continue;
        }

        if k == 4 {
            let quad = [fverts[0], fverts[1], fverts[2], fverts[3]];
            let nu = edge_segments(&edge_chains, quad[0], quad[1]);
            let nu_opp = edge_segments(&edge_chains, quad[3], quad[2]);
            let nv = edge_segments(&edge_chains, quad[0], quad[3]);
            let nv_opp = edge_segments(&edge_chains, quad[1], quad[2]);
            if nu == nu_opp && nv == nv_opp && (nu > 1 || nv > 1) {
                let added = nu.saturating_mul(nv).saturating_mul(2);
                if acc.tris.len().saturating_add(added) > MAX_SURFACE_TRIS {
                    return Err(CfdError::InvalidMesh(format!(
                        "surface pre-subdivision exceeded limit of {MAX_SURFACE_TRIS} triangles"
                    )));
                }
                subdivide_quad_grid(quad, nu, nv, &edge_chains, &mut acc, patch_idx)?;
                continue;
            }
        }

        let loop_verts = build_subdivided_loop(fverts, &edge_chains)?;
        let m = loop_verts.len();
        if m < 3 {
            continue;
        }
        if m == 3 {
            acc.tris.push([loop_verts[0], loop_verts[1], loop_verts[2]]);
            acc.patches.push(patch_idx);
            continue;
        }
        if m == 4 {
            acc.emit_quad_pair(
                [loop_verts[0], loop_verts[1], loop_verts[2], loop_verts[3]],
                patch_idx,
            );
            continue;
        }

        if is_planar_convex(&loop_verts, &acc.verts) {
            // Centroid of original polygon vertices is strictly interior and symmetric
            // even if individual boundary edges received different subdivision counts.
            let mut center = Vec3::ZERO;
            for &vi in fverts {
                center += acc.verts[vi];
            }
            center = center / (fverts.len() as f64);
            let c_idx = acc.verts.len();
            acc.verts.push(center);
            for i in 0..m {
                acc.tris.push([c_idx, loop_verts[i], loop_verts[(i + 1) % m]]);
                acc.patches.push(patch_idx);
            }
        } else {
            let clipped = ear_clip_polygon(&loop_verts, &acc.verts);
            for tri in clipped {
                acc.tris.push(tri);
                acc.patches.push(patch_idx);
            }
        }

        if acc.tris.len() > MAX_SURFACE_TRIS {
            return Err(CfdError::InvalidMesh(format!(
                "surface pre-subdivision exceeded limit of {MAX_SURFACE_TRIS} triangles"
            )));
        }
    }

    // Pass 2: iterative conformal 1-to-2 / 1-to-3 / 1-to-4 midpoint refinement until
    // all triangle edges (including interior cap spokes and diagonals) are <= target_edge_len.
    let threshold_sq = (target_edge_len * 1.0001).powi(2);
    for _pass in 0..MAX_REFINEMENT_PASSES {
        let mut edge_mid: HashMap<(usize, usize), usize> = HashMap::new();
        for &[a, b, c] in &acc.tris {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = edge_key(u, v);
                if edge_mid.contains_key(&key) {
                    continue;
                }
                if (acc.verts[key.1] - acc.verts[key.0]).len_sq() > threshold_sq {
                    let mid = (acc.verts[key.0] + acc.verts[key.1]) * 0.5;
                    let idx = acc.verts.len();
                    acc.verts.push(mid);
                    edge_mid.insert(key, idx);
                }
            }
        }
        if edge_mid.is_empty() {
            break;
        }

        let old_tris = std::mem::take(&mut acc.tris);
        let old_patches = std::mem::take(&mut acc.patches);
        acc.tris.reserve(old_tris.len() + edge_mid.len() * 2);
        acc.patches.reserve(old_tris.len() + edge_mid.len() * 2);

        for (ti, &[a, b, c]) in old_tris.iter().enumerate() {
            let p = old_patches[ti];
            let mab = edge_mid.get(&edge_key(a, b)).copied();
            let mbc = edge_mid.get(&edge_key(b, c)).copied();
            let mca = edge_mid.get(&edge_key(c, a)).copied();

            match (mab, mbc, mca) {
                (None, None, None) => {
                    acc.tris.push([a, b, c]);
                    acc.patches.push(p);
                }
                (Some(m), None, None) => {
                    acc.tris.push([a, m, c]);
                    acc.tris.push([m, b, c]);
                    acc.patches.extend_from_slice(&[p, p]);
                }
                (None, Some(m), None) => {
                    acc.tris.push([b, m, a]);
                    acc.tris.push([m, c, a]);
                    acc.patches.extend_from_slice(&[p, p]);
                }
                (None, None, Some(m)) => {
                    acc.tris.push([c, m, b]);
                    acc.tris.push([m, a, b]);
                    acc.patches.extend_from_slice(&[p, p]);
                }
                (Some(m1), None, Some(m2)) => {
                    acc.split_two_edges([a, b, c], m1, m2, p);
                }
                (Some(m1), Some(m2), None) => {
                    acc.split_two_edges([b, c, a], m2, m1, p);
                }
                (None, Some(m1), Some(m2)) => {
                    acc.split_two_edges([c, a, b], m2, m1, p);
                }
                (Some(m_ab), Some(m_bc), Some(m_ca)) => {
                    acc.tris.push([a, m_ab, m_ca]);
                    acc.tris.push([m_ab, b, m_bc]);
                    acc.tris.push([m_ca, m_bc, c]);
                    acc.tris.push([m_ab, m_bc, m_ca]);
                    acc.patches.extend_from_slice(&[p, p, p, p]);
                }
            }
        }

        if acc.tris.len() > MAX_SURFACE_TRIS {
            return Err(CfdError::InvalidMesh(format!(
                "surface pre-subdivision exceeded limit of {MAX_SURFACE_TRIS} triangles"
            )));
        }
    }

    // Pass 3: coplanar same-patch Lawson edge flips to eliminate skinny diagonals while
    // keeping 100% identical geometry, watertightness, volume, and Boundary Patch areas.
    lawson_flip_coplanar_tris(&acc.verts, &mut acc.tris, &acc.patches);

    rebuild_bound_geometry(bound, acc.verts, acc.tris, acc.patches)
}

fn lawson_flip_coplanar_tris(verts: &[Vec3], tris: &mut [[usize; 3]], patches: &[usize]) {
    for _pass in 0..3 {
        let mut edge_adj: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                edge_adj.entry(edge_key(u, v)).or_default().push(ti);
            }
        }
        let mut touched = vec![false; tris.len()];
        let mut flips = 0usize;

        for (&(u, v), inc) in &edge_adj {
            if inc.len() != 2 {
                continue;
            }
            let t0 = inc[0];
            let t1 = inc[1];
            if touched[t0] || touched[t1] || patches[t0] != patches[t1] {
                continue;
            }
            let n0 = tri_normal(verts, tris[t0]);
            let n1 = tri_normal(verts, tris[t1]);
            if n0.len_sq() < 1e-18 || n1.len_sq() < 1e-18 || n0.dot(n1) < 0.9999 {
                continue;
            }
            let Some([a, opp1, b, opp0]) =
                merge_tri_pair_into_quad(&tris[t0], &tris[t1], u, v)
            else {
                continue;
            };
            // Only flip if the opposite diagonal (opp0, opp1) forms strictly positive same-normal
            // triangles and strictly improves minimum triangle quality.
            let cand0 = [a, opp1, opp0];
            let cand1 = [opp1, b, opp0];
            let cn0 = tri_normal(verts, cand0);
            let cn1 = tri_normal(verts, cand1);
            if cn0.dot(n0) < 0.999 || cn1.dot(n0) < 0.999 {
                continue;
            }
            let old_q = tri_min_quality(verts, tris[t0]).min(tri_min_quality(verts, tris[t1]));
            let new_q = tri_min_quality(verts, cand0).min(tri_min_quality(verts, cand1));
            if new_q > old_q + 1e-3 {
                tris[t0] = cand0;
                tris[t1] = cand1;
                touched[t0] = true;
                touched[t1] = true;
                flips += 1;
            }
        }
        if flips == 0 {
            break;
        }
    }
}

fn tri_normal(verts: &[Vec3], tri: [usize; 3]) -> Vec3 {
    let e1 = verts[tri[1]] - verts[tri[0]];
    let e2 = verts[tri[2]] - verts[tri[0]];
    e1.cross(e2).normalized()
}

fn tri_min_quality(verts: &[Vec3], tri: [usize; 3]) -> f64 {
    let a = verts[tri[0]];
    let b = verts[tri[1]];
    let c = verts[tri[2]];
    let area2 = (b - a).cross(c - a).len();
    let perim_sq = (b - a).len_sq() + (c - b).len_sq() + (a - c).len_sq();
    if perim_sq <= 1e-24 {
        0.0
    } else {
        area2 / perim_sq
    }
}

/// Pair strictly coplanar, same-patch adjacent triangles whose shared diagonal is the
/// longest edge of both triangles back into convex quads (recovers clean lateral strips
/// after CSG triangulation).
fn recover_coplanar_quads(mesh: &PolyMesh, face_patch: &[usize]) -> Vec<(Vec<usize>, usize)> {
    let nf = mesh.faces.len();
    let normals: Vec<Vec3> = (0..nf).map(|fi| mesh.face_normal(fi)).collect();
    let mut tri_edge_map: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();

    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() != 3 {
            continue;
        }
        for i in 0..3 {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % 3];
            tri_edge_map.entry(edge_key(u, v)).or_default().push(fi);
        }
    }

    // Score candidate coplanar pairs by shared diagonal length (longest strips first).
    let mut candidates: Vec<(f64, usize, usize, [usize; 4])> = Vec::new();
    for (&(u, v), inc) in &tri_edge_map {
        if inc.len() != 2 {
            continue;
        }
        let f0 = inc[0];
        let f1 = inc[1];
        if face_patch[f0] != face_patch[f1] {
            continue;
        }
        if normals[f0].dot(normals[f1]) < 0.9999 {
            continue;
        }
        let Some(quad) = merge_tri_pair_into_quad(&mesh.faces[f0].verts, &mesh.faces[f1].verts, u, v)
        else {
            continue;
        };
        let diag_sq = (mesh.verts[u] - mesh.verts[v]).len_sq();
        let max_side_sq = [
            (quad[0], quad[1]),
            (quad[1], quad[2]),
            (quad[2], quad[3]),
            (quad[3], quad[0]),
        ]
        .into_iter()
        .map(|(a, b)| (mesh.verts[a] - mesh.verts[b]).len_sq())
        .fold(0.0_f64, f64::max);
        // Only merge when the shared edge is genuinely a quad diagonal (longer than sides)
        // and the resulting quad is strictly planar & convex.
        if diag_sq <= max_side_sq * (1.0 + 1e-9) {
            continue;
        }
        if !is_planar_convex(&quad, &mesh.verts) {
            continue;
        }
        candidates.push((diag_sq, f0, f1, quad));
    }

    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut consumed = vec![false; nf];
    let mut out: Vec<(Vec<usize>, usize)> = Vec::with_capacity(nf);
    for (_, f0, f1, quad) in candidates {
        if consumed[f0] || consumed[f1] {
            continue;
        }
        consumed[f0] = true;
        consumed[f1] = true;
        out.push((quad.to_vec(), face_patch[f0]));
    }
    for (fi, f) in mesh.faces.iter().enumerate() {
        if !consumed[fi] {
            out.push((f.verts.iter().copied().collect(), face_patch[fi]));
        }
    }
    out
}

fn merge_tri_pair_into_quad(
    t0: &[usize],
    t1: &[usize],
    u: usize,
    v: usize,
) -> Option<[usize; 4]> {
    if t0.len() != 3 || t1.len() != 3 {
        return None;
    }
    // Locate directed edge (a -> b) in t0 matching {u, v}, with third vertex opp0.
    let mut edge_t0 = None;
    for i in 0..3 {
        let a = t0[i];
        let b = t0[(i + 1) % 3];
        if (a == u && b == v) || (a == v && b == u) {
            let opp0 = t0[(i + 2) % 3];
            edge_t0 = Some((a, b, opp0));
            break;
        }
    }
    let (a, b, opp0) = edge_t0?;
    // t1 must carry the reversed directed edge (b -> a) with third vertex opp1.
    let mut opp1 = None;
    for i in 0..3 {
        if t1[i] == b && t1[(i + 1) % 3] == a {
            opp1 = Some(t1[(i + 2) % 3]);
            break;
        }
    }
    let opp1 = opp1?;
    if opp0 == opp1 {
        return None;
    }
    // Preserves exact CCW winding: t0 = (a, b, opp0), t1 = (b, a, opp1) -> quad = (a, opp1, b, opp0).
    Some([a, opp1, b, opp0])
}

fn edge_segments(chains: &HashMap<(usize, usize), Vec<usize>>, u: usize, v: usize) -> usize {
    chains
        .get(&edge_key(u, v))
        .map_or(1, |c| c.len().saturating_sub(1).max(1))
}

fn oriented_chain(
    chains: &HashMap<(usize, usize), Vec<usize>>,
    u: usize,
    v: usize,
) -> Result<Vec<usize>> {
    let key = edge_key(u, v);
    let chain = chains.get(&key).ok_or_else(|| {
        CfdError::InvalidMesh(format!("missing edge chain for ({u}, {v}) during subdivision"))
    })?;
    if u <= v {
        Ok(chain.clone())
    } else {
        Ok(chain.iter().rev().copied().collect())
    }
}

fn build_subdivided_loop(
    face_verts: &[usize],
    chains: &HashMap<(usize, usize), Vec<usize>>,
) -> Result<Vec<usize>> {
    let k = face_verts.len();
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let u = face_verts[i];
        let v = face_verts[(i + 1) % k];
        if u == v {
            continue;
        }
        let chain = oriented_chain(chains, u, v)?;
        // Exclude last vertex (v) because the next edge starts with v.
        out.extend_from_slice(&chain[..chain.len() - 1]);
    }
    Ok(out)
}

fn subdivide_quad_grid(
    quad: [usize; 4],
    nu: usize,
    nv: usize,
    chains: &HashMap<(usize, usize), Vec<usize>>,
    acc: &mut TriAccum,
    patch_idx: usize,
) -> Result<()> {
    let [v0, v1, v2, v3] = quad;
    let bot = oriented_chain(chains, v0, v1)?;
    let top = oriented_chain(chains, v3, v2)?;
    let left = oriented_chain(chains, v0, v3)?;
    let right = oriented_chain(chains, v1, v2)?;

    let mut grid = vec![vec![0usize; nu + 1]; nv + 1];
    grid[0][..=nu].copy_from_slice(&bot[..=nu]);
    grid[nv][..=nu].copy_from_slice(&top[..=nu]);
    for j in 0..=nv {
        grid[j][0] = left[j];
        grid[j][nu] = right[j];
    }

    let p00 = acc.verts[v0];
    let p10 = acc.verts[v1];
    let p11 = acc.verts[v2];
    let p01 = acc.verts[v3];

    for (j, row) in grid.iter_mut().enumerate().take(nv).skip(1) {
        let s = (j as f64) / (nv as f64);
        for (i, cell) in row.iter_mut().enumerate().take(nu).skip(1) {
            let t = (i as f64) / (nu as f64);
            let p = p00 * ((1.0 - t) * (1.0 - s))
                + p10 * (t * (1.0 - s))
                + p11 * (t * s)
                + p01 * ((1.0 - t) * s);
            let idx = acc.verts.len();
            acc.verts.push(p);
            *cell = idx;
        }
    }

    for j in 0..nv {
        for i in 0..nu {
            acc.emit_quad_pair(
                [
                    grid[j][i],
                    grid[j][i + 1],
                    grid[j + 1][i + 1],
                    grid[j + 1][i],
                ],
                patch_idx,
            );
        }
    }
    Ok(())
}

fn newell_normal(loop_verts: &[usize], verts: &[Vec3]) -> Vec3 {
    let n = loop_verts.len();
    if n < 3 {
        return Vec3::ZERO;
    }
    let origin = verts[loop_verts[0]];
    let mut acc = Vec3::ZERO;
    for i in 0..n {
        let a = verts[loop_verts[i]] - origin;
        let b = verts[loop_verts[(i + 1) % n]] - origin;
        acc.x += (a.y - b.y) * (a.z + b.z);
        acc.y += (a.z - b.z) * (a.x + b.x);
        acc.z += (a.x - b.x) * (a.y + b.y);
    }
    acc.normalized()
}

fn is_planar_convex(loop_verts: &[usize], verts: &[Vec3]) -> bool {
    let n = loop_verts.len();
    if n < 3 {
        return false;
    }
    let normal = newell_normal(loop_verts, verts);
    if normal.len_sq() < 1e-18 {
        return false;
    }
    let origin = verts[loop_verts[0]];
    let mut max_dist_sq = 0.0_f64;
    for &vi in loop_verts {
        max_dist_sq = max_dist_sq.max((verts[vi] - origin).len_sq());
    }
    let scale = max_dist_sq.sqrt().max(1e-12);
    let plane_tol = 1e-6 * scale;
    for &vi in loop_verts {
        if (verts[vi] - origin).dot(normal).abs() > plane_tol {
            return false;
        }
    }

    let turn_tol = 1e-9 * scale * scale;
    let mut positive_turns = 0usize;
    for i in 0..n {
        let prev = verts[loop_verts[(i + n - 1) % n]];
        let curr = verts[loop_verts[i]];
        let next = verts[loop_verts[(i + 1) % n]];
        let turn = (curr - prev).cross(next - curr).dot(normal);
        if turn < -turn_tol {
            return false;
        }
        if turn > turn_tol {
            positive_turns += 1;
        }
    }
    positive_turns >= 3
}

fn point_in_tri_2d_inclusive(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let cross = |o: (f64, f64), u: (f64, f64), v: (f64, f64)| -> f64 {
        (u.0 - o.0) * (v.1 - o.1) - (u.1 - o.1) * (v.0 - o.0)
    };
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, a, p);
    c1 >= -1e-12 && c2 >= -1e-12 && c3 >= -1e-12
}

fn ear_clip_polygon(loop_verts: &[usize], verts: &[Vec3]) -> Vec<[usize; 3]> {
    let mut out = Vec::with_capacity(loop_verts.len().saturating_sub(2));
    if loop_verts.len() < 3 {
        return out;
    }
    let normal = newell_normal(loop_verts, verts);
    if normal.len_sq() < 1e-18 {
        for i in 1..(loop_verts.len() - 1) {
            out.push([loop_verts[0], loop_verts[i], loop_verts[i + 1]]);
        }
        return out;
    }
    let u_axis = if normal.x.abs() < 0.9 {
        normal.cross(Vec3::X).normalized()
    } else {
        normal.cross(Vec3::Y).normalized()
    };
    let v_axis = normal.cross(u_axis).normalized();
    let origin = verts[loop_verts[0]];
    let proj = |vi: usize| -> (f64, f64) {
        let d = verts[vi] - origin;
        (d.dot(u_axis), d.dot(v_axis))
    };

    let mut poly: Vec<usize> = loop_verts.to_vec();
    let mut guard = poly.len() * poly.len() + 16;
    while poly.len() > 3 && guard > 0 {
        guard -= 1;
        let m = poly.len();
        let mut clipped = false;
        for tol in [1e-12, 0.0] {
            for i in 0..m {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                let a = proj(prev);
                let b = proj(curr);
                let c = proj(next);
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= tol {
                    continue;
                }
                let mut blocked = false;
                for &vj in &poly {
                    if vj == prev || vj == curr || vj == next {
                        continue;
                    }
                    if point_in_tri_2d_inclusive(proj(vj), a, b, c) {
                        blocked = true;
                        break;
                    }
                }
                if !blocked {
                    out.push([prev, curr, next]);
                    poly.remove(i);
                    clipped = true;
                    break;
                }
            }
            if clipped {
                break;
            }
        }
        if !clipped {
            for i in 1..(poly.len() - 1) {
                out.push([poly[0], poly[i], poly[i + 1]]);
            }
            return out;
        }
    }
    if poly.len() == 3 {
        out.push([poly[0], poly[1], poly[2]]);
    }
    out
}

fn rebuild_bound_geometry(
    orig: &BoundGeometry,
    verts: Vec<Vec3>,
    tris: Vec<[usize; 3]>,
    tri_patches: Vec<usize>,
) -> Result<BoundGeometry> {
    let mut mesh = PolyMesh::new();
    mesh.verts = verts;
    let n_patches = orig.patches.len();
    let mut patch_face_lists: Vec<Vec<usize>> = vec![Vec::new(); n_patches];

    for (fi, (&[a, b, c], &pi)) in tris.iter().zip(&tri_patches).enumerate() {
        let pname = &orig.patches[pi].name;
        mesh.add_face(vec![a, b, c], 0, Some(pname.as_str()));
        patch_face_lists[pi].push(fi);
    }

    let inv = MeshInvariants::compute(&mesh);
    if !inv.watertight || inv.non_manifold_edges > 0 || inv.boundary_edges > 0 {
        return Err(CfdError::InvalidMesh(format!(
            "subdivided surface mesh failed watertight/manifold invariant (watertight={}, non_manifold_edges={}, boundary_edges={})",
            inv.watertight, inv.non_manifold_edges, inv.boundary_edges
        )));
    }
    if !inv.volume.is_finite() || inv.volume <= 0.0 {
        return Err(CfdError::InvalidMesh(format!(
            "subdivided surface mesh has non-positive volume {}",
            inv.volume
        )));
    }

    let face_areas: Vec<f64> = (0..mesh.faces.len()).map(|fi| mesh.face_area(fi)).collect();
    let total_surface_area_m2: f64 = face_areas.iter().sum();
    if !total_surface_area_m2.is_finite() || total_surface_area_m2 <= 0.0 {
        return Err(CfdError::InvalidMesh(
            "subdivided surface mesh has non-positive total surface area".into(),
        ));
    }

    let mut patches: Vec<BoundPatch> = Vec::with_capacity(n_patches);
    let mut untagged_fallback_faces = 0usize;
    let mut untagged_fallback_area_m2 = 0.0_f64;

    for (pi, orig_patch) in orig.patches.iter().enumerate() {
        let face_indices = std::mem::take(&mut patch_face_lists[pi]);
        let area_m2: f64 = face_indices.iter().map(|&fi| face_areas[fi]).sum();
        if orig_patch.is_default_fallback {
            untagged_fallback_faces += face_indices.len();
            untagged_fallback_area_m2 += area_m2;
        }
        patches.push(BoundPatch {
            name: orig_patch.name.clone(),
            kind: orig_patch.kind,
            face_indices,
            area_m2,
            area_fraction: area_m2 / total_surface_area_m2,
            is_default_fallback: orig_patch.is_default_fallback,
            spec: orig_patch.spec.clone(),
        });
    }

    Ok(BoundGeometry {
        mesh,
        source_unit: orig.source_unit,
        scale_to_meters: orig.scale_to_meters,
        volume_m3: inv.volume,
        total_surface_area_m2,
        patches,
        face_patch: tri_patches,
        untagged_fallback_faces,
        untagged_fallback_area_m2,
        untagged_fallback_area_fraction: untagged_fallback_area_m2 / total_surface_area_m2,
    })
}
