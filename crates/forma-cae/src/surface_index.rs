//! BVH-accelerated surface triangle index for fast nearest-normal-aligned `Boundary Patch`
//! classification, exact distance queries, Möller-Trumbore ray casting, and generalized
//! solid-angle winding-number queries.

use crate::patches::BoundSurface;
use crate::vec3::{add3, cross3, dot3, norm3, scale3, sub3};
use forma_core::PolyMesh;

const BVH_LEAF_SIZE: usize = 8;
const WINDING_BVH_THRESHOLD: usize = 256;

/// Pre-triangulated surface face carrying its `Boundary Patch` index for boundary projection.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceTri {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub c: [f64; 3],
    pub normal: [f64; 3],
    pub patch_idx: usize,
}

/// Result of a ray-surface intersection query against [`SurfaceIndex`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceRayHit {
    pub dist: f64,
    pub tri_idx: usize,
    pub normal: [f64; 3],
    pub patch_idx: usize,
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
    area_vec: [f64; 3],
    centroid: [f64; 3],
    radius: f64,
    /// For leaves: start index in `tri_order`; for internal nodes: left child index.
    left: u32,
    /// For leaves: triangle count; for internal nodes: right child index.
    right: u32,
    is_leaf: bool,
}

/// Spatial surface triangle index with AABB BVH acceleration.
#[derive(Debug, Clone)]
pub struct SurfaceIndex {
    pub tris: Vec<SurfaceTri>,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    nodes: Vec<BvhNode>,
    tri_order: Vec<usize>,
}

impl SurfaceIndex {
    /// Build a [`SurfaceIndex`] from a [`BoundSurface`].
    pub fn from_surface(surface: &BoundSurface) -> Self {
        Self::from_mesh(&surface.mesh, &surface.face_patch)
    }

    /// Build a [`SurfaceIndex`] from any watertight `PolyMesh` and per-face patch indices.
    pub fn from_mesh(mesh: &PolyMesh, face_patch: &[usize]) -> Self {
        let mut tris = Vec::with_capacity(mesh.faces.len() * 2);
        for (fi, &patch_idx) in face_patch.iter().enumerate().take(mesh.faces.len()) {
            let fn_v = mesh.face_normal(fi);
            let fallback_n = [fn_v.x, fn_v.y, fn_v.z];
            for [i0, i1, i2] in mesh.triangulate_face(fi) {
                let va = mesh.verts[i0];
                let vb = mesh.verts[i1];
                let vc = mesh.verts[i2];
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
        let bb = mesh.aabb();
        let bbox_min = [bb.min.x, bb.min.y, bb.min.z];
        let bbox_max = [bb.max.x, bb.max.y, bb.max.z];

        let mut tri_order: Vec<usize> = (0..tris.len()).collect();
        let mut nodes = Vec::new();
        if !tris.is_empty() {
            nodes.reserve(tris.len() / 2 + 1);
            build_bvh_node(&tris, &mut tri_order, 0, tris.len(), &mut nodes);
        }

        Self {
            tris,
            bbox_min,
            bbox_max,
            nodes,
            tri_order,
        }
    }

    /// Classify a boundary face by finding the nearest surface triangle with aligned normal.
    pub fn classify_patch(&self, point: [f64; 3], outward_normal: [f64; 3]) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let mut best_aligned_dist = f64::INFINITY;
        let mut best_aligned_patch: Option<usize> = None;
        let mut best_any_dist = f64::INFINITY;
        let mut best_any_dot = f64::NEG_INFINITY;
        let mut best_any_patch = 0usize;

        let mut stack = [0usize; 128];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            let box_d2 = aabb_dist_sq(point, node.bbox_min, node.bbox_max);
            if best_aligned_patch.is_some() && box_d2 > best_aligned_dist {
                continue;
            }
            if node.is_leaf {
                let start = node.left as usize;
                let end = start + node.right as usize;
                for &ti in &self.tri_order[start..end] {
                    let tri = &self.tris[ti];
                    let d2 = point_triangle_dist_sq(point, tri.a, tri.b, tri.c);
                    let align = dot3(tri.normal, outward_normal);
                    if align > 0.35 && d2 < best_aligned_dist {
                        best_aligned_dist = d2;
                        best_aligned_patch = Some(tri.patch_idx);
                    }
                    if d2 < best_any_dist - 1e-18
                        || ((d2 - best_any_dist).abs() <= 1e-18 && align > best_any_dot)
                    {
                        best_any_dist = d2;
                        best_any_dot = align;
                        best_any_patch = tri.patch_idx;
                    }
                }
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                let dl = aabb_dist_sq(point, self.nodes[l].bbox_min, self.nodes[l].bbox_max);
                let dr = aabb_dist_sq(point, self.nodes[r].bbox_min, self.nodes[r].bbox_max);
                // Push farther child first so nearer child is popped first.
                if dl <= dr {
                    if sp + 2 <= stack.len() {
                        stack[sp] = r;
                        stack[sp + 1] = l;
                        sp += 2;
                    }
                } else if sp + 2 <= stack.len() {
                    stack[sp] = l;
                    stack[sp + 1] = r;
                    sp += 2;
                }
            }
        }

        best_aligned_patch.unwrap_or(best_any_patch)
    }

    /// Exact Van Oosterom & Strackee solid-angle generalized winding number `W(q) / (4*pi)`.
    /// Returns ~`1.0` strictly inside a closed outward-oriented surface and ~`0.0` outside.
    pub fn winding_number(&self, q: [f64; 3]) -> f64 {
        if self.tris.is_empty() {
            return 0.0;
        }
        let diag = norm3(sub3(self.bbox_max, self.bbox_min)).max(1e-12);
        let pad = 1e-9 * diag;
        if q[0] < self.bbox_min[0] - pad
            || q[0] > self.bbox_max[0] + pad
            || q[1] < self.bbox_min[1] - pad
            || q[1] > self.bbox_max[1] + pad
            || q[2] < self.bbox_min[2] - pad
            || q[2] > self.bbox_max[2] + pad
        {
            return 0.0;
        }

        if self.tris.len() <= WINDING_BVH_THRESHOLD || self.nodes.is_empty() {
            return self.winding_number_exact(q);
        }

        // Far-field BVH dipole approximation with exact fallback near surface ambiguity.
        let mut omega_sum = 0.0_f64;
        let mut stack = [0usize; 128];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            let delta = sub3(node.centroid, q);
            let dist_sq = dot3(delta, delta);
            let far_thresh = 3.5 * node.radius;
            if !node.is_leaf && dist_sq > far_thresh * far_thresh && dist_sq > 1e-24 {
                let dist = dist_sq.sqrt();
                omega_sum += dot3(delta, node.area_vec) / (dist_sq * dist);
                continue;
            }
            if node.is_leaf {
                let start = node.left as usize;
                let end = start + node.right as usize;
                for &ti in &self.tri_order[start..end] {
                    let tri = &self.tris[ti];
                    let Some(w) = tri_solid_angle(tri, q) else {
                        return 0.5;
                    };
                    omega_sum += w;
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left as usize;
                stack[sp + 1] = node.right as usize;
                sp += 2;
            }
        }

        let w = omega_sum / (4.0 * std::f64::consts::PI);
        if (w - 0.5).abs() < 0.15 {
            self.winding_number_exact(q)
        } else {
            w
        }
    }

    fn winding_number_exact(&self, q: [f64; 3]) -> f64 {
        let mut omega_sum = 0.0_f64;
        for tri in &self.tris {
            let Some(w) = tri_solid_angle(tri, q) else {
                return 0.5;
            };
            omega_sum += w;
        }
        omega_sum / (4.0 * std::f64::consts::PI)
    }

    /// Return the closest point on the triangulated surface to `q`, together with Euclidean
    /// distance and owning `Boundary Patch` index.
    pub fn closest_point(&self, q: [f64; 3]) -> Option<([f64; 3], f64, usize)> {
        self.closest_point_filtered(q, None)
    }

    /// Return the closest point on the subset of surface triangles belonging to `patch_idx`.
    pub fn closest_point_on_patch(&self, q: [f64; 3], patch_idx: usize) -> Option<([f64; 3], f64)> {
        let (pt, dist, _) = self.closest_point_filtered(q, Some(patch_idx))?;
        Some((pt, dist))
    }

    fn closest_point_filtered(
        &self,
        q: [f64; 3],
        required_patch: Option<usize>,
    ) -> Option<([f64; 3], f64, usize)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best_sq = f64::INFINITY;
        let mut best_pt = q;
        let mut best_patch = 0usize;
        let mut found = false;

        let mut stack = [0usize; 128];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            if aabb_dist_sq(q, node.bbox_min, node.bbox_max) >= best_sq {
                continue;
            }
            if node.is_leaf {
                let start = node.left as usize;
                let end = start + node.right as usize;
                for &ti in &self.tri_order[start..end] {
                    let tri = &self.tris[ti];
                    if let Some(req) = required_patch {
                        if tri.patch_idx != req {
                            continue;
                        }
                    }
                    let (pt, d2) = point_triangle_closest(q, tri.a, tri.b, tri.c);
                    if d2 < best_sq {
                        best_sq = d2;
                        best_pt = pt;
                        best_patch = tri.patch_idx;
                        found = true;
                    }
                }
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                let dl = aabb_dist_sq(q, self.nodes[l].bbox_min, self.nodes[l].bbox_max);
                let dr = aabb_dist_sq(q, self.nodes[r].bbox_min, self.nodes[r].bbox_max);
                if dl <= dr {
                    if dr < best_sq && sp < stack.len() {
                        stack[sp] = r;
                        sp += 1;
                    }
                    if dl < best_sq && sp < stack.len() {
                        stack[sp] = l;
                        sp += 1;
                    }
                } else {
                    if dl < best_sq && sp < stack.len() {
                        stack[sp] = l;
                        sp += 1;
                    }
                    if dr < best_sq && sp < stack.len() {
                        stack[sp] = r;
                        sp += 1;
                    }
                }
            }
        }
        if found {
            Some((best_pt, best_sq.sqrt(), best_patch))
        } else {
            None
        }
    }

    /// Minimum Euclidean distance from `q` to the triangulated boundary surface.
    pub fn min_distance(&self, q: [f64; 3]) -> f64 {
        if self.nodes.is_empty() {
            return f64::INFINITY;
        }
        let mut best_sq = f64::INFINITY;
        let mut stack = [0usize; 128];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            if aabb_dist_sq(q, node.bbox_min, node.bbox_max) >= best_sq {
                continue;
            }
            if node.is_leaf {
                let start = node.left as usize;
                let end = start + node.right as usize;
                for &ti in &self.tri_order[start..end] {
                    let tri = &self.tris[ti];
                    let d2 = point_triangle_dist_sq(q, tri.a, tri.b, tri.c);
                    if d2 < best_sq {
                        best_sq = d2;
                    }
                }
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                let dl = aabb_dist_sq(q, self.nodes[l].bbox_min, self.nodes[l].bbox_max);
                let dr = aabb_dist_sq(q, self.nodes[r].bbox_min, self.nodes[r].bbox_max);
                if dl <= dr {
                    if dr < best_sq && sp < stack.len() {
                        stack[sp] = r;
                        sp += 1;
                    }
                    if dl < best_sq && sp < stack.len() {
                        stack[sp] = l;
                        sp += 1;
                    }
                } else {
                    if dl < best_sq && sp < stack.len() {
                        stack[sp] = l;
                        sp += 1;
                    }
                    if dr < best_sq && sp < stack.len() {
                        stack[sp] = r;
                        sp += 1;
                    }
                }
            }
        }
        best_sq.sqrt()
    }

    /// Cast a ray `origin + t * dir` (with `t >= t_min`) and return the closest surface hit.
    pub fn ray_cast(&self, origin: [f64; 3], dir: [f64; 3], t_min: f64) -> Option<SurfaceRayHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let dir_len = norm3(dir);
        if !dir_len.is_finite() || dir_len <= 1e-18 {
            return None;
        }
        let unit_dir = scale3(dir, 1.0 / dir_len);

        let mut best_t = f64::INFINITY;
        let mut best_hit: Option<SurfaceRayHit> = None;

        let mut stack = [0usize; 128];
        let mut sp = 0usize;
        ray_aabb_tmin(
            origin,
            unit_dir,
            self.nodes[0].bbox_min,
            self.nodes[0].bbox_max,
            best_t,
        )?;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            if ray_aabb_tmin(origin, unit_dir, node.bbox_min, node.bbox_max, best_t).is_none() {
                continue;
            }
            if node.is_leaf {
                let start = node.left as usize;
                let end = start + node.right as usize;
                for &ti in &self.tri_order[start..end] {
                    let tri = &self.tris[ti];
                    if let Some(t) =
                        ray_triangle_hit(origin, unit_dir, tri.a, tri.b, tri.c, t_min, best_t)
                    {
                        if t < best_t {
                            best_t = t;
                            best_hit = Some(SurfaceRayHit {
                                dist: t,
                                tri_idx: ti,
                                normal: tri.normal,
                                patch_idx: tri.patch_idx,
                            });
                        }
                    }
                }
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                let tl = ray_aabb_tmin(
                    origin,
                    unit_dir,
                    self.nodes[l].bbox_min,
                    self.nodes[l].bbox_max,
                    best_t,
                );
                let tr = ray_aabb_tmin(
                    origin,
                    unit_dir,
                    self.nodes[r].bbox_min,
                    self.nodes[r].bbox_max,
                    best_t,
                );
                match (tl, tr) {
                    (Some(dl), Some(dr)) => {
                        if dl <= dr {
                            if sp + 2 <= stack.len() {
                                stack[sp] = r;
                                stack[sp + 1] = l;
                                sp += 2;
                            }
                        } else if sp + 2 <= stack.len() {
                            stack[sp] = l;
                            stack[sp + 1] = r;
                            sp += 2;
                        }
                    }
                    (Some(_), None) => {
                        if sp < stack.len() {
                            stack[sp] = l;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < stack.len() {
                            stack[sp] = r;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        best_hit
    }
}

/// Locate a deep strictly interior point inside `surf` using a deterministic 7x7x7 lattice search.
pub fn find_interior_point(surf: &SurfaceIndex) -> [f64; 3] {
    let bmin = surf.bbox_min;
    let bmax = surf.bbox_max;
    let center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];

    let mut best_pt = center;
    let mut best_dist = if surf.winding_number(center) > 0.5 {
        surf.min_distance(center)
    } else {
        -1.0
    };

    let n = 7usize;
    for k in 1..=n {
        let fz = (k as f64) / ((n + 1) as f64);
        let z = bmin[2] + fz * (bmax[2] - bmin[2]);
        for j in 1..=n {
            let fy = (j as f64) / ((n + 1) as f64);
            let y = bmin[1] + fy * (bmax[1] - bmin[1]);
            for i in 1..=n {
                let fx = (i as f64) / ((n + 1) as f64);
                let x = bmin[0] + fx * (bmax[0] - bmin[0]);
                let cand = [x, y, z];
                if surf.winding_number(cand) > 0.5 {
                    let d = surf.min_distance(cand);
                    if d > best_dist {
                        best_dist = d;
                        best_pt = cand;
                    }
                }
            }
        }
    }

    best_pt
}

/// Exact closest point and squared distance from `p` to 3D triangle `(a, b, c)` (Ericson, RTCD 5.1.5).
pub fn point_triangle_closest(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> ([f64; 3], f64) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, dot3(ap, ap));
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, dot3(bp, bp));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let proj = add3(a, scale3(ab, v));
        let d = sub3(p, proj);
        return (proj, dot3(d, d));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, dot3(cp, cp));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let proj = add3(a, scale3(ac, w));
        let d = sub3(p, proj);
        return (proj, dot3(d, d));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let proj = add3(b, scale3(sub3(c, b), w));
        let d = sub3(p, proj);
        return (proj, dot3(d, d));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let proj = add3(a, add3(scale3(ab, v), scale3(ac, w)));
    let d = sub3(p, proj);
    (proj, dot3(d, d))
}

/// Exact closest-point squared distance from `p` to 3D triangle `(a, b, c)` (Ericson, RTCD 5.1.5).
pub fn point_triangle_dist_sq(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    point_triangle_closest(p, a, b, c).1
}

#[inline]
fn tri_solid_angle(tri: &SurfaceTri, q: [f64; 3]) -> Option<f64> {
    let a = sub3(tri.a, q);
    let b = sub3(tri.b, q);
    let c = sub3(tri.c, q);
    let la = norm3(a);
    let lb = norm3(b);
    let lc = norm3(c);
    if la <= 1e-15 || lb <= 1e-15 || lc <= 1e-15 {
        return None;
    }
    let num = dot3(a, cross3(b, c));
    let den = la * lb * lc + dot3(a, b) * lc + dot3(b, c) * la + dot3(c, a) * lb;
    Some(2.0 * num.atan2(den))
}

fn build_bvh_node(
    tris: &[SurfaceTri],
    order: &mut [usize],
    start: usize,
    end: usize,
    nodes: &mut Vec<BvhNode>,
) -> usize {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut area_vec = [0.0; 3];
    let mut weighted_c = [0.0; 3];
    let mut area_sum = 0.0_f64;

    for &ti in &order[start..end] {
        let tri = &tris[ti];
        for p in [tri.a, tri.b, tri.c] {
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
        }
        let av = scale3(cross3(sub3(tri.b, tri.a), sub3(tri.c, tri.a)), 0.5);
        let area = norm3(av);
        area_vec = add3(area_vec, av);
        let tc = scale3(add3(add3(tri.a, tri.b), tri.c), 1.0 / 3.0);
        weighted_c = add3(weighted_c, scale3(tc, area));
        area_sum += area;
    }

    let centroid = if area_sum > 1e-24 {
        scale3(weighted_c, 1.0 / area_sum)
    } else {
        scale3(add3(bmin, bmax), 0.5)
    };
    let mut max_r2 = 0.0_f64;
    for cx in [bmin[0], bmax[0]] {
        for cy in [bmin[1], bmax[1]] {
            for cz in [bmin[2], bmax[2]] {
                let d = sub3([cx, cy, cz], centroid);
                max_r2 = max_r2.max(dot3(d, d));
            }
        }
    }
    let radius = max_r2.sqrt();

    let node_idx = nodes.len();
    let count = end - start;
    if count <= BVH_LEAF_SIZE {
        nodes.push(BvhNode {
            bbox_min: bmin,
            bbox_max: bmax,
            area_vec,
            centroid,
            radius,
            left: start as u32,
            right: count as u32,
            is_leaf: true,
        });
        return node_idx;
    }

    let extent = sub3(bmax, bmin);
    let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
        0
    } else if extent[1] >= extent[2] {
        1
    } else {
        2
    };

    let mid = start + count / 2;
    order[start..end].select_nth_unstable_by(mid - start, |&ia, &ib| {
        let ca = (tris[ia].a[axis] + tris[ia].b[axis] + tris[ia].c[axis]) * (1.0 / 3.0);
        let cb = (tris[ib].a[axis] + tris[ib].b[axis] + tris[ib].c[axis]) * (1.0 / 3.0);
        ca.total_cmp(&cb)
    });

    nodes.push(BvhNode {
        bbox_min: bmin,
        bbox_max: bmax,
        area_vec,
        centroid,
        radius,
        left: 0,
        right: 0,
        is_leaf: false,
    });
    let left_idx = build_bvh_node(tris, order, start, mid, nodes);
    let right_idx = build_bvh_node(tris, order, mid, end, nodes);
    nodes[node_idx].left = left_idx as u32;
    nodes[node_idx].right = right_idx as u32;
    node_idx
}

#[inline]
fn aabb_dist_sq(p: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        if p[k] < bmin[k] {
            let d = bmin[k] - p[k];
            d2 += d * d;
        } else if p[k] > bmax[k] {
            let d = p[k] - bmax[k];
            d2 += d * d;
        }
    }
    d2
}

#[inline]
fn ray_aabb_tmin(
    origin: [f64; 3],
    dir: [f64; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
    t_max: f64,
) -> Option<f64> {
    let mut tmin = 0.0_f64;
    let mut tmax = t_max;
    for k in 0..3 {
        let d = dir[k];
        if d.abs() <= 1e-18 {
            if origin[k] < bmin[k] || origin[k] > bmax[k] {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (bmin[k] - origin[k]) * inv;
            let mut t1 = (bmax[k] - origin[k]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    Some(tmin)
}

#[inline]
fn ray_triangle_hit(
    origin: [f64; 3],
    dir: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    t_min: f64,
    t_max: f64,
) -> Option<f64> {
    let e1 = sub3(b, a);
    let e2 = sub3(c, a);
    let h = cross3(dir, e2);
    let det = dot3(e1, h);
    if det.abs() <= 1e-18 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = sub3(origin, a);
    let u = inv_det * dot3(s, h);
    let eps = 1e-9;
    if !(-eps..=1.0 + eps).contains(&u) {
        return None;
    }
    let q = cross3(s, e1);
    let v = inv_det * dot3(dir, q);
    if v < -eps || u + v > 1.0 + eps {
        return None;
    }
    let t = inv_det * dot3(e2, q);
    if t >= t_min && t <= t_max {
        Some(t)
    } else {
        None
    }
}
