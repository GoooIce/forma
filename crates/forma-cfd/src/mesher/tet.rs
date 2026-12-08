//! Pure-Rust 3D Bowyer-Watson Delaunay tetrahedral volume mesher operating on
//! arbitrary watertight `BoundGeometry` (with automatic surface long-edge pre-subdivision,
//! BCC interior point seeding, generalized winding-number interior filtering, and
//! 3-tier `Boundary Patch` projection).

use crate::case_spec::MeshConfig;
use crate::error::{CfdError, Result};
use crate::mesher::structured::SurfaceIndex;
use crate::mesher::subdivide::subdivide_long_edges;
use crate::patches::BoundGeometry;
use crate::vec3::{add3, cross3, dot3, norm3, scale3, sub3};
use crate::volume_mesh::{CellKind, MeshPatch, VolumeMesh};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

/// Inward-oriented face vertex indices for a positively oriented tet `[v0, v1, v2, v3]`
/// (`orient3d(v0, v1, v2, v3) > 0`): for face `k` opposite `v[k]`,
/// `orient3d(f0, f1, f2, v[k]) > 0`.
const TET_INWARD_FACES: [[usize; 3]; 4] = [
    [1, 3, 2], // opposite v0
    [0, 2, 3], // opposite v1
    [0, 3, 1], // opposite v2
    [0, 1, 2], // opposite v3
];

/// Outward-oriented face vertex indices for a positively oriented tet `[v0, v1, v2, v3]`.
const TET_OUTWARD_FACES: [[usize; 3]; 4] = [
    [1, 2, 3], // opposite v0
    [0, 3, 2], // opposite v1
    [0, 1, 3], // opposite v2
    [0, 2, 1], // opposite v3
];

#[derive(Debug, Clone)]
struct DtTet {
    v: [usize; 4],
    adj: [Option<usize>; 4],
    alive: bool,
}

/// Generate an unstructured 3D tetrahedral `VolumeMesh` (`CellKind::Tet`) from any
/// watertight `BoundGeometry`.
pub fn mesh_unstructured_tet(bound: &BoundGeometry, cfg: &MeshConfig) -> Result<VolumeMesh> {
    if bound.mesh.verts.is_empty() || bound.mesh.faces.is_empty() {
        return Err(CfdError::MeshTopology(
            "cannot tetrahedralize an empty surface mesh".into(),
        ));
    }

    let bb = bound.mesh.aabb();
    let bmin = [bb.min.x, bb.min.y, bb.min.z];
    let bmax = [bb.max.x, bb.max.y, bb.max.z];
    let size = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
    let diag = norm3(size);
    if !diag.is_finite() || diag <= 1e-12 {
        return Err(CfdError::MeshTopology(
            "surface mesh has degenerate bounding box".into(),
        ));
    }

    let target_h = resolve_tet_spacing(bound, size, cfg)?;

    // Step 1: pre-subdivide long high-aspect-ratio surface edges while preserving all patches.
    // Keep the spatial winding/distance index on the original coarse surface `bound` because
    // subdivision is strictly in-plane: identical exact geometry with 25-100x fewer triangles.
    let sub = subdivide_long_edges(bound, target_h)?;
    let surf = SurfaceIndex::from_bound(bound);

    // Step 2: collect well-spaced surface vertices using feature-prioritized Poisson-disk
    // conditioning so micro-edges on CSG boolean intersections or dense polygon rings do not
    // force degenerate boundary sliver tetrahedra.
    let ConditionedSurface {
        mut points,
        exact_tri_patch,
        vert_patches,
    } = collect_conditioned_surface_points(&sub, target_h, diag);
    let n_surface_pts = points.len();

    // Step 3: seed well-spaced interior BCC lattice points strictly inside the domain.
    seed_bcc_interior_points(&surf, bmin, bmax, target_h, &mut points);

    // Step 4: 3D Bowyer-Watson Delaunay tetrahedralization.
    let raw_tets = bowyer_watson_3d(&points, bmin, bmax, diag)?;
    if raw_tets.is_empty() {
        return Err(CfdError::MeshTopology(
            "3D Delaunay tetrahedralization produced 0 tetrahedra".into(),
        ));
    }

    // Step 5: exact winding-number interior classification & degenerate boundary sliver peel.
    let vol_eps = 1e-13 * diag.powi(3);
    let mut kept_tets = filter_interior_tets(&raw_tets, &points, &surf, bmin, bmax, vol_eps);
    if kept_tets.is_empty() {
        return Err(CfdError::MeshTopology(
            "no interior tetrahedra survived winding-number domain classification".into(),
        ));
    }
    kept_tets = peel_surface_skin_slivers(kept_tets, &points, n_surface_pts);
    kept_tets = keep_largest_face_connected_component(kept_tets);

    // Step 5b: up to 2 targeted Steiner refinement passes shattering remaining wall/interior slivers.
    for _ref_pass in 0..2 {
        if let Some(refined) = refine_bad_tets_once(
            &mut points,
            &kept_tets,
            &surf,
            bmin,
            bmax,
            diag,
            target_h,
            n_surface_pts,
            vol_eps,
            cfg.max_cells,
        )? {
            kept_tets = refined;
        } else {
            break;
        }
    }

    if kept_tets.is_empty() {
        return Err(CfdError::MeshTopology(
            "no connected interior tetrahedra remained after cleanup".into(),
        ));
    }
    if kept_tets.len() > cfg.max_cells {
        return Err(CfdError::MeshTopology(format!(
            "unstructured tetrahedral mesh produced {} cells, exceeding max_cells ({})",
            kept_tets.len(),
            cfg.max_cells
        )));
    }

    // Step 6: compact used points, apply non-orthogonality-reducing 2-3 / 3-2 bistellar flips,
    // constrained interior vertex smoothing, and curved-wall boundary cap sliver peeling.
    let (mut compact_pts, mut compact_tets, compact_to_orig) = compact_tet_mesh(&points, &kept_tets);
    for _opt_round in 0..2 {
        flip_bad_non_ortho_tets(&compact_pts, &mut compact_tets, vol_eps);
        smooth_interior_vertices(&mut compact_pts, &compact_tets);
    }
    flip_bad_non_ortho_tets(&compact_pts, &mut compact_tets, vol_eps);
    compact_tets = peel_non_ortho_boundary_caps(compact_tets, &compact_pts);
    compact_tets = keep_largest_face_connected_component(compact_tets);
    flip_bad_non_ortho_tets(&compact_pts, &mut compact_tets, vol_eps);
    smooth_interior_vertices(&mut compact_pts, &compact_tets);

    // Re-compact points in case boundary cap peeling dropped unused vertices.
    let (compact_pts, mut compact_tets, recomp_map) = compact_tet_mesh(&compact_pts, &compact_tets);
    let compact_to_orig: Vec<usize> = recomp_map.into_iter().map(|i| compact_to_orig[i]).collect();

    // Ensure every tet still has strictly positive orientation after smoothing.
    for tet in &mut compact_tets {
        let o = orient3d(
            compact_pts[tet[0]],
            compact_pts[tet[1]],
            compact_pts[tet[2]],
            compact_pts[tet[3]],
        );
        if o < 0.0 {
            tet.swap(1, 2);
        }
    }

    // Step 7: build canonical face-based VolumeMesh with 3-tier Boundary Patch projection.
    assemble_tet_volume_mesh(
        bound,
        &surf,
        compact_pts,
        compact_tets,
        &compact_to_orig,
        n_surface_pts,
        &exact_tri_patch,
        &vert_patches,
    )
}

struct ConditionedSurface {
    points: Vec<[f64; 3]>,
    exact_tri_patch: HashMap<[usize; 3], usize>,
    vert_patches: Vec<BTreeSet<usize>>,
}

fn collect_conditioned_surface_points(
    sub: &BoundGeometry,
    target_h: f64,
    diag: f64,
) -> ConditionedSurface {
    let n_raw = sub.mesh.verts.len();
    let mut raw_patches: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_raw];
    let mut raw_normals: Vec<Vec<[f64; 3]>> = vec![Vec::new(); n_raw];

    for (fi, f) in sub.mesh.faces.iter().enumerate() {
        let pi = sub.face_patch[fi];
        let fn_v = sub.mesh.face_normal(fi);
        let n = [fn_v.x, fn_v.y, fn_v.z];
        for &vi in &f.verts {
            raw_patches[vi].insert(pi);
            if !raw_normals[vi].iter().any(|&ex| dot3(ex, n) > 0.96) {
                raw_normals[vi].push(n);
            }
        }
    }

    // Classify vertices into 3 geometric tiers:
    // 0: sharp corners (>= 3 patches or >= 3 distinct normal planes) -> keep tightly
    // 1: feature creases / patch rims (>= 2 patches or >= 2 distinct normal planes > 25 deg)
    // 2: smooth patch interior vertices
    let mut tier: Vec<u8> = vec![2; n_raw];
    for vi in 0..n_raw {
        let n_p = raw_patches[vi].len();
        let n_d = raw_normals[vi].len();
        let has_sharp = raw_normals[vi]
            .iter()
            .enumerate()
            .any(|(i, &ni)| raw_normals[vi][i + 1..].iter().any(|&nj| dot3(ni, nj) < 0.85));
        if n_p >= 3 || (n_d >= 3 && has_sharp) {
            tier[vi] = 0;
        } else if n_p >= 2 || has_sharp {
            tier[vi] = 1;
        }
    }

    let mut order: Vec<usize> = (0..n_raw).collect();
    order.sort_by_key(|&vi| (tier[vi], vi));

    let corner_sep = (0.12 * target_h).max(1e-8 * diag);
    let crease_sep = (0.28 * target_h).max(1e-8 * diag);
    let interior_sep = (0.34 * target_h).max(1e-8 * diag);
    let cell_size = interior_sep.max(1e-9);
    let inv_cell = 1.0 / cell_size;

    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let mut points: Vec<[f64; 3]> = Vec::with_capacity(n_raw);
    let mut old_to_new: Vec<usize> = vec![0; n_raw];

    for vi in order {
        let v = sub.mesh.verts[vi];
        let pt = [v.x, v.y, v.z];
        let min_sep = match tier[vi] {
            0 => corner_sep,
            1 => crease_sep,
            _ => interior_sep,
        };
        let min_sep_sq = min_sep * min_sep;
        let key = quantize(pt, inv_cell);
        let mut nearest: Option<(f64, usize)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(key.0 + dx, key.1 + dy, key.2 + dz)) {
                        for &cand in bucket {
                            let d2 = dist_sq3(points[cand], pt);
                            if d2 < min_sep_sq
                                && nearest.is_none_or(|(best_d2, _)| d2 < best_d2)
                            {
                                nearest = Some((d2, cand));
                            }
                        }
                    }
                }
            }
        }
        let mapped = if let Some((_, existing)) = nearest {
            existing
        } else {
            let ni = points.len();
            points.push(pt);
            grid.entry(key).or_default().push(ni);
            ni
        };
        old_to_new[vi] = mapped;
    }

    let mut exact_tri_patch: HashMap<[usize; 3], usize> =
        HashMap::with_capacity(sub.mesh.faces.len());
    let mut vert_patches: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); points.len()];
    for (fi, f) in sub.mesh.faces.iter().enumerate() {
        let pi = sub.face_patch[fi];
        if f.verts.len() == 3 {
            let a = old_to_new[f.verts[0]];
            let b = old_to_new[f.verts[1]];
            let c = old_to_new[f.verts[2]];
            if a != b && b != c && c != a {
                exact_tri_patch.insert(sorted3(a, b, c), pi);
                vert_patches[a].insert(pi);
                vert_patches[b].insert(pi);
                vert_patches[c].insert(pi);
            }
        }
    }

    ConditionedSurface {
        points,
        exact_tri_patch,
        vert_patches,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "targeted interior Steiner refinement pass reusing Delaunay domain context"
)]
fn refine_bad_tets_once(
    points: &mut Vec<[f64; 3]>,
    kept_tets: &[[usize; 4]],
    surf: &SurfaceIndex,
    bmin: [f64; 3],
    bmax: [f64; 3],
    diag: f64,
    target_h: f64,
    n_surface_pts: usize,
    vol_eps: f64,
    max_cells: usize,
) -> Result<Option<Vec<[usize; 4]>>> {
    // Identify internal faces with non-orthogonality > 62 deg (sorted worst-first for
    // deterministic Steiner insertion) and seed interior points to shatter wall/interior slivers.
    let mut face_tets: BTreeMap<[usize; 3], Vec<usize>> = BTreeMap::new();
    let mut centroids: Vec<[f64; 3]> = Vec::with_capacity(kept_tets.len());
    for (ti, &tet) in kept_tets.iter().enumerate() {
        centroids.push(scale3(
            add3(
                add3(points[tet[0]], points[tet[1]]),
                add3(points[tet[2]], points[tet[3]]),
            ),
            0.25,
        ));
        for f in TET_OUTWARD_FACES {
            let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
            face_tets.entry(key).or_default().push(ti);
        }
    }

    let min_sep = target_h * 0.34;
    let min_sep_sq = min_sep * min_sep;
    let wall_clear = target_h * 0.22;
    let mut added: Vec<[f64; 3]> = Vec::new();
    let cos_thresh = 60.0_f64.to_radians().cos();

    let mut bad_pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (tri, owners) in &face_tets {
        if owners.len() != 2 {
            continue;
        }
        let t0 = owners[0];
        let t1 = owners[1];
        let c0 = centroids[t0];
        let c1 = centroids[t1];
        let d = sub3(c1, c0);
        let d_len = norm3(d);
        if d_len <= 1e-18 {
            continue;
        }
        let n_raw = cross3(
            sub3(points[tri[1]], points[tri[0]]),
            sub3(points[tri[2]], points[tri[0]]),
        );
        let n_len = norm3(n_raw);
        if n_len <= 1e-18 {
            continue;
        }
        let cos_ang = (dot3(n_raw, d).abs() / (n_len * d_len)).clamp(0.0, 1.0);
        if cos_ang < cos_thresh {
            bad_pairs.push((cos_ang, t0, t1));
        }
    }
    bad_pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));

    for (_, t0, t1) in bad_pairs {
        let c0 = centroids[t0];
        let c1 = centroids[t1];
        let d0 = surf.min_distance(c0);
        let d1 = surf.min_distance(c1);
        let (c_shallow, c_deep) = if d0 < d1 { (c0, c1) } else { (c1, c0) };
        let inward_dir = sub3(c_deep, c_shallow);
        let in_len = norm3(inward_dir).max(1e-18);
        let in_unit = scale3(inward_dir, 1.0 / in_len);

        let candidates = [
            scale3(add3(c0, c1), 0.5),
            c_deep,
            add3(c_shallow, scale3(in_unit, target_h * 0.36)),
        ];

        for cand in candidates {
            if surf.winding_number(cand) <= 0.5 || surf.min_distance(cand) < wall_clear {
                continue;
            }
            if points.iter().any(|&ex| dist_sq3(ex, cand) < min_sep_sq)
                || added.iter().any(|&ex| dist_sq3(ex, cand) < min_sep_sq)
            {
                continue;
            }
            added.push(cand);
            break;
        }
        if added.len() >= 384 {
            break;
        }
    }

    if added.is_empty() || kept_tets.len() + added.len() * 6 > max_cells {
        return Ok(None);
    }

    points.extend_from_slice(&added);
    let raw = bowyer_watson_3d(points, bmin, bmax, diag)?;
    let mut next = filter_interior_tets(&raw, points, surf, bmin, bmax, vol_eps);
    next = peel_surface_skin_slivers(next, points, n_surface_pts);
    next = keep_largest_face_connected_component(next);
    if next.is_empty() {
        Ok(None)
    } else {
        Ok(Some(next))
    }
}

fn resolve_tet_spacing(bound: &BoundGeometry, size: [f64; 3], cfg: &MeshConfig) -> Result<f64> {
    if let Some(h) = cfg.target_edge_length {
        if !h.is_finite() || h <= 0.0 {
            return Err(CfdError::InvalidCaseSpec(format!(
                "mesh.target_edge_length must be finite and > 0, got {h}"
            )));
        }
        return Ok(h);
    }

    let min_dim = size[0].min(size[1]).min(size[2]);
    let d_char = (6.0 * bound.volume_m3 / bound.total_surface_area_m2).min(min_dim);
    let mut h = (d_char / 2.2).max(min_dim / 6.0).max(1e-9);

    // Keep automatic default comfortably within max_cells budget.
    if cfg.max_cells > 0 {
        let target_cells = (cfg.max_cells as f64 * 0.35).max(64.0);
        let min_h_for_budget = (6.0 * bound.volume_m3 / target_cells).cbrt();
        h = h.max(min_h_for_budget);
    }
    Ok(h)
}

fn seed_bcc_interior_points(
    surf: &SurfaceIndex,
    bmin: [f64; 3],
    bmax: [f64; 3],
    target_h: f64,
    points: &mut Vec<[f64; 3]>,
) {
    let spacing = target_h * 0.88;
    let clearance = target_h * 0.32;
    let jitter_amp = target_h * 0.025;

    let nx = ((bmax[0] - bmin[0]) / spacing).floor().max(0.0) as usize;
    let ny = ((bmax[1] - bmin[1]) / spacing).floor().max(0.0) as usize;
    let nz = ((bmax[2] - bmin[2]) / spacing).floor().max(0.0) as usize;

    // Guard against huge empty bounding boxes on ultra-thin shells.
    if nx.saturating_mul(ny).saturating_mul(nz) > 250_000 {
        return;
    }

    let mut hash_state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_jitter = || -> f64 {
        hash_state = hash_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((hash_state >> 11) as f64) / ((1u64 << 53) as f64);
        (2.0 * u - 1.0) * jitter_amp
    };

    for lattice in 0..2 {
        let off = if lattice == 0 { 0.5 } else { 1.0 };
        for k in 0..=nz {
            let z = bmin[2] + (k as f64 + off) * spacing;
            if z <= bmin[2] + clearance * 0.5 || z >= bmax[2] - clearance * 0.5 {
                continue;
            }
            for j in 0..=ny {
                let y = bmin[1] + (j as f64 + off) * spacing;
                if y <= bmin[1] + clearance * 0.5 || y >= bmax[1] - clearance * 0.5 {
                    continue;
                }
                for i in 0..=nx {
                    let x = bmin[0] + (i as f64 + off) * spacing;
                    if x <= bmin[0] + clearance * 0.5 || x >= bmax[0] - clearance * 0.5 {
                        continue;
                    }
                    let cand = [x + next_jitter(), y + next_jitter(), z + next_jitter()];
                    if surf.winding_number(cand) > 0.5 && surf.min_distance(cand) >= clearance {
                        points.push(cand);
                    }
                }
            }
        }
    }
}

fn bowyer_watson_3d(
    points: &[[f64; 3]],
    bmin: [f64; 3],
    bmax: [f64; 3],
    diag: f64,
) -> Result<Vec<[usize; 4]>> {
    if points.len() < 4 {
        return Err(CfdError::MeshTopology(
            "need at least 4 points for 3D Delaunay tetrahedralization".into(),
        ));
    }

    let center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];
    let m = diag * 25.0;

    // Super-tetrahedron vertices at indices 0..4 with orient3d(s0, s1, s2, s3) > 0.
    let mut dt_pts: Vec<[f64; 3]> = Vec::with_capacity(points.len() + 4);
    dt_pts.push([center[0] - m, center[1] - m, center[2] - m]);
    dt_pts.push([center[0] + 3.0 * m, center[1] - m, center[2] - m]);
    dt_pts.push([center[0] - m, center[1] + 3.0 * m, center[2] - m]);
    dt_pts.push([center[0] - m, center[1] - m, center[2] + 3.0 * m]);
    dt_pts.extend_from_slice(points);

    let mut tets: Vec<DtTet> = Vec::with_capacity(points.len() * 7);
    tets.push(DtTet {
        v: [0, 1, 2, 3],
        adj: [None; 4],
        alive: true,
    });

    // Sort real points by 3D spatial Morton code so visibility walks stay O(1).
    let mut order: Vec<usize> = (0..points.len()).collect();
    let inv_span = [
        1.0 / (bmax[0] - bmin[0]).max(1e-12),
        1.0 / (bmax[1] - bmin[1]).max(1e-12),
        1.0 / (bmax[2] - bmin[2]).max(1e-12),
    ];
    order.sort_by_cached_key(|&i| {
        let p = points[i];
        let qx = (((p[0] - bmin[0]) * inv_span[0]).clamp(0.0, 1.0) * 1023.0) as u32;
        let qy = (((p[1] - bmin[1]) * inv_span[1]).clamp(0.0, 1.0) * 1023.0) as u32;
        let qz = (((p[2] - bmin[2]) * inv_span[2]).clamp(0.0, 1.0) * 1023.0) as u32;
        morton3d(qx, qy, qz)
    });

    let vol_eps = 1e-15 * diag.powi(3);
    let insphere_eps = 1e-14 * diag.powi(5);
    let mut last_alive = 0usize;
    let mut cav_stamp: Vec<u32> = vec![0; points.len() * 8 + 64];
    let mut gen: u32 = 1;
    let mut cavity: Vec<usize> = Vec::with_capacity(64);
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(64);
    let mut edge_stitch: HashMap<(usize, usize), (usize, usize)> = HashMap::with_capacity(128);

    for &real_idx in &order {
        let p_idx = real_idx + 4;
        let p = dt_pts[p_idx];

        let Some(start_tet) = locate_containing_tet(&tets, &dt_pts, p, last_alive, vol_eps) else {
            continue;
        };

        gen = gen.wrapping_add(1);
        if gen == 0 {
            cav_stamp.fill(0);
            gen = 1;
        }
        if cav_stamp.len() < tets.len() {
            cav_stamp.resize(tets.len().next_power_of_two(), 0);
        }

        // BFS circumsphere cavity discovery.
        cavity.clear();
        queue.clear();
        cav_stamp[start_tet] = gen;
        cavity.push(start_tet);
        queue.push_back(start_tet);

        while let Some(tid) = queue.pop_front() {
            let adj = tets[tid].adj;
            for nb_opt in adj {
                let Some(nb) = nb_opt else { continue };
                if !tets[nb].alive || cav_stamp[nb] == gen {
                    continue;
                }
                let tv = tets[nb].v;
                // Strictly negative insphere determinant => p lies inside circumsphere.
                let ins = insphere(dt_pts[tv[0]], dt_pts[tv[1]], dt_pts[tv[2]], dt_pts[tv[3]], p);
                if ins < insphere_eps {
                    cav_stamp[nb] = gen;
                    cavity.push(nb);
                    queue.push_back(nb);
                }
            }
        }

        // Star-shaped cavity repair: guarantees EVERY created tet has orient3d > vol_eps.
        let star_ok = repair_star_shaped_cavity(
            &tets,
            &dt_pts,
            p,
            start_tet,
            vol_eps,
            &mut cavity,
            &mut cav_stamp,
            gen,
        );
        if !star_ok {
            continue;
        }

        // Extract oriented boundary faces of the repaired cavity.
        let mut bfaces: Vec<(Option<usize>, usize, [usize; 3])> = Vec::with_capacity(cavity.len() * 2);
        for &tid in &cavity {
            let tv = tets[tid].v;
            let tadj = tets[tid].adj;
            for k in 0..4 {
                let is_outer = match tadj[k] {
                    None => true,
                    Some(nb) => cav_stamp[nb] != gen,
                };
                if is_outer {
                    let f = TET_INWARD_FACES[k];
                    let face_v = [tv[f[0]], tv[f[1]], tv[f[2]]];
                    let outer_k = if let Some(nb) = tadj[k] {
                        find_adj_slot(&tets[nb], tid).unwrap_or(0)
                    } else {
                        0
                    };
                    bfaces.push((tadj[k], outer_k, face_v));
                }
            }
        }

        // Deactivate cavity tets.
        for &tid in &cavity {
            tets[tid].alive = false;
        }

        // Create new star tets and stitch all internal & external adjacencies in O(cavity).
        edge_stitch.clear();
        for (outer_opt, outer_k, [a, b, c]) in bfaces {
            let new_id = tets.len();
            let mut new_adj = [None; 4];
            new_adj[3] = outer_opt;
            tets.push(DtTet {
                v: [a, b, c, p_idx],
                adj: new_adj,
                alive: true,
            });
            if let Some(outer_t) = outer_opt {
                tets[outer_t].adj[outer_k] = Some(new_id);
            }

            // Internal faces of [a, b, c, p_idx]:
            // slot 0 (opp a) -> edge (b, c), slot 1 (opp b) -> edge (c, a), slot 2 (opp c) -> edge (a, b).
            for (slot, (u, v)) in [(0usize, (b, c)), (1usize, (c, a)), (2usize, (a, b))] {
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some((other_t, other_slot)) = edge_stitch.remove(&key) {
                    tets[new_id].adj[slot] = Some(other_t);
                    tets[other_t].adj[other_slot] = Some(new_id);
                } else {
                    edge_stitch.insert(key, (new_id, slot));
                }
            }
            last_alive = new_id;
        }
    }

    let mut out = Vec::with_capacity(tets.len() / 2);
    for t in &tets {
        if !t.alive {
            continue;
        }
        if t.v[0] < 4 || t.v[1] < 4 || t.v[2] < 4 || t.v[3] < 4 {
            continue;
        }
        out.push([t.v[0] - 4, t.v[1] - 4, t.v[2] - 4, t.v[3] - 4]);
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "in-place Bowyer-Watson star-shaped cavity repair reuses preallocated stamp buffers"
)]
fn repair_star_shaped_cavity(
    tets: &[DtTet],
    dt_pts: &[[f64; 3]],
    p: [f64; 3],
    start_tet: usize,
    vol_eps: f64,
    cavity: &mut Vec<usize>,
    cav_stamp: &mut Vec<u32>,
    gen: u32,
) -> bool {
    let mut expansions = 0usize;
    for _iter in 0..256 {
        let mut bad_expand: Option<usize> = None;
        let mut bad_shrink: Option<usize> = None;

        for &tid in cavity.iter() {
            if cav_stamp[tid] != gen {
                continue;
            }
            let tv = tets[tid].v;
            let tadj = tets[tid].adj;
            for k in 0..4 {
                let is_outer = match tadj[k] {
                    None => true,
                    Some(nb) => cav_stamp[nb] != gen,
                };
                if !is_outer {
                    continue;
                }
                let f = TET_INWARD_FACES[k];
                let o = orient3d(dt_pts[tv[f[0]]], dt_pts[tv[f[1]]], dt_pts[tv[f[2]]], p);
                if o <= vol_eps {
                    if tid == start_tet {
                        // Point lies on or very near a face of start_tet: absorb the
                        // adjacent tet so the coplanar face becomes internal.
                        if let Some(nb) = tadj[k] {
                            if tets[nb].alive && expansions < 64 {
                                bad_expand = Some(nb);
                                break;
                            }
                        }
                        return false;
                    }
                    bad_shrink = Some(tid);
                    break;
                }
            }
            if bad_expand.is_some() || bad_shrink.is_some() {
                break;
            }
        }

        if let Some(nb) = bad_expand {
            if cav_stamp.len() <= nb {
                cav_stamp.resize((nb + 1).next_power_of_two(), 0);
            }
            cav_stamp[nb] = gen;
            cavity.push(nb);
            expansions += 1;
            continue;
        }

        if let Some(rem) = bad_shrink {
            cav_stamp[rem] = 0;
            // Re-prune cavity to the single face-connected component containing start_tet.
            let mut visited: Vec<usize> = Vec::with_capacity(cavity.len());
            let mut q = VecDeque::new();
            let mut keep_set: BTreeSet<usize> = BTreeSet::new();
            keep_set.insert(start_tet);
            q.push_back(start_tet);
            while let Some(curr) = q.pop_front() {
                visited.push(curr);
                for nb in tets[curr].adj.into_iter().flatten() {
                    if cav_stamp[nb] == gen && keep_set.insert(nb) {
                        q.push_back(nb);
                    }
                }
            }
            for &tid in cavity.iter() {
                if !keep_set.contains(&tid) {
                    cav_stamp[tid] = 0;
                }
            }
            *cavity = visited;
            continue;
        }

        return !cavity.is_empty();
    }
    false
}

fn locate_containing_tet(
    tets: &[DtTet],
    dt_pts: &[[f64; 3]],
    p: [f64; 3],
    seed: usize,
    vol_eps: f64,
) -> Option<usize> {
    let mut cur = if seed < tets.len() && tets[seed].alive {
        seed
    } else {
        tets.iter().position(|t| t.alive)?
    };

    // Fast visibility walk.
    for _step in 0..512 {
        let tv = tets[cur].v;
        let mut worst_k = None;
        let mut worst_o = -vol_eps;
        for (k, f) in TET_INWARD_FACES.iter().enumerate() {
            let o = orient3d(dt_pts[tv[f[0]]], dt_pts[tv[f[1]]], dt_pts[tv[f[2]]], p);
            if o < worst_o {
                worst_o = o;
                worst_k = Some(k);
            }
        }
        match worst_k {
            None => return Some(cur),
            Some(k) => match tets[cur].adj[k] {
                Some(next) if tets[next].alive => cur = next,
                _ => break,
            },
        }
    }

    // Exact linear fallback if visibility walk hit a coplanar tie or boundary.
    let mut best_tet = None;
    let mut best_min_o = f64::NEG_INFINITY;
    for (tid, t) in tets.iter().enumerate() {
        if !t.alive {
            continue;
        }
        let mut min_o = f64::INFINITY;
        for f in TET_INWARD_FACES {
            let o = orient3d(
                dt_pts[t.v[f[0]]],
                dt_pts[t.v[f[1]]],
                dt_pts[t.v[f[2]]],
                p,
            );
            min_o = min_o.min(o);
        }
        if min_o >= -vol_eps && min_o > best_min_o {
            best_min_o = min_o;
            best_tet = Some(tid);
        }
    }
    best_tet
}

fn find_adj_slot(tet: &DtTet, target: usize) -> Option<usize> {
    tet.adj.iter().position(|&a| a == Some(target))
}

fn filter_interior_tets(
    raw_tets: &[[usize; 4]],
    points: &[[f64; 3]],
    surf: &SurfaceIndex,
    bmin: [f64; 3],
    bmax: [f64; 3],
    vol_eps: f64,
) -> Vec<[usize; 4]> {
    let mut kept = Vec::with_capacity(raw_tets.len());
    let pad = 1e-6 * norm3(sub3(bmax, bmin));

    for &tet in raw_tets {
        let p0 = points[tet[0]];
        let p1 = points[tet[1]];
        let p2 = points[tet[2]];
        let p3 = points[tet[3]];
        let o = orient3d(p0, p1, p2, p3);
        if o <= vol_eps {
            continue;
        }
        let c = scale3(add3(add3(p0, p1), add3(p2, p3)), 0.25);
        if c[0] < bmin[0] - pad
            || c[0] > bmax[0] + pad
            || c[1] < bmin[1] - pad
            || c[1] > bmax[1] + pad
            || c[2] < bmin[2] - pad
            || c[2] > bmax[2] + pad
        {
            continue;
        }

        let w = surf.winding_number(c);
        let inside = if (w - 0.5).abs() < 0.08 {
            // Near-surface ambiguity check: average winding at 4 shrunk interior samples.
            let mut sum = w;
            for pt in [p0, p1, p2, p3] {
                let q = add3(scale3(c, 0.8), scale3(pt, 0.2));
                sum += surf.winding_number(q);
            }
            sum / 5.0 > 0.5
        } else {
            w > 0.5
        };

        if inside {
            kept.push(tet);
        }
    }
    kept
}

/// Peel flat boundary cap slivers (all 4 vertices on boundary, >= 2 exposed boundary faces,
/// low quality ratio, and causing an internal face > 67 deg non-orthogonality). Removing such
/// a cap sliver is topologically equivalent to flipping the diagonal of a slightly bowed
/// boundary quad from the outer to the inner chord — staying 100% manifold and watertight.
fn peel_non_ortho_boundary_caps(
    mut tets: Vec<[usize; 4]>,
    points: &[[f64; 3]],
) -> Vec<[usize; 4]> {
    let cos_limit = 65.0_f64.to_radians().cos();
    for _pass in 0..8 {
        let mut face_owners: BTreeMap<[usize; 3], Vec<usize>> = BTreeMap::new();
        for (ti, &tet) in tets.iter().enumerate() {
            for f in TET_OUTWARD_FACES {
                let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
                face_owners.entry(key).or_default().push(ti);
            }
        }
        let mut is_bvert = vec![false; points.len()];
        for (tri, owners) in &face_owners {
            if owners.len() == 1 {
                is_bvert[tri[0]] = true;
                is_bvert[tri[1]] = true;
                is_bvert[tri[2]] = true;
            }
        }

        // Peel at most one tet per internal face per pass so two adjacent slivers never
        // disappear simultaneously and create a dent.
        let mut dead = vec![false; tets.len()];
        let mut locked = vec![false; tets.len()];
        let mut removed = 0usize;

        for (ti, &tet) in tets.iter().enumerate() {
            if dead[ti] || locked[ti] {
                continue;
            }
            if !tet.iter().all(|&vi| is_bvert[vi]) {
                continue;
            }
            let q = tet_quality_ratio(points, tet);
            if q > 0.35 {
                continue;
            }
            let mut exposed = 0usize;
            let mut worst_cos = 1.0_f64;
            let mut neighbors = Vec::new();
            for f in TET_OUTWARD_FACES {
                let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
                if let Some(owners) = face_owners.get(&key) {
                    if owners.len() == 1 {
                        exposed += 1;
                    } else if owners.len() == 2 {
                        let nb = if owners[0] == ti { owners[1] } else { owners[0] };
                        neighbors.push(nb);
                        worst_cos =
                            worst_cos.min(face_cos_non_ortho(points, key, tet, tets[nb]));
                    }
                }
            }
            if exposed >= 2 && (worst_cos < cos_limit || q < 0.02) {
                dead[ti] = true;
                for nb in neighbors {
                    locked[nb] = true;
                }
                removed += 1;
            }
        }

        if removed == 0 {
            break;
        }
        let mut next = Vec::with_capacity(tets.len() - removed);
        for (ti, &tet) in tets.iter().enumerate() {
            if !dead[ti] {
                next.push(tet);
            }
        }
        if next.is_empty() {
            break;
        }
        tets = next;
    }
    tets
}

/// Peel flat all-surface sliver tetrahedra clinging to the exterior boundary skin.
fn peel_surface_skin_slivers(
    mut tets: Vec<[usize; 4]>,
    points: &[[f64; 3]],
    n_surface_pts: usize,
) -> Vec<[usize; 4]> {
    for _pass in 0..4 {
        let mut face_counts: HashMap<[usize; 3], usize> = HashMap::with_capacity(tets.len() * 2);
        for &tet in &tets {
            for f in TET_OUTWARD_FACES {
                let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
                *face_counts.entry(key).or_insert(0) += 1;
            }
        }
        let prev_len = tets.len();
        tets.retain(|&tet| {
            let all_surf = tet.iter().all(|&vi| vi < n_surface_pts);
            if !all_surf {
                return true;
            }
            let exposed = TET_OUTWARD_FACES
                .iter()
                .filter(|f| {
                    let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
                    face_counts.get(&key).copied().unwrap_or(0) == 1
                })
                .count();
            if exposed < 2 {
                return true;
            }
            let q = tet_quality_ratio(points, tet);
            q >= 1e-3
        });
        if tets.len() == prev_len {
            break;
        }
    }
    tets
}

fn keep_largest_face_connected_component(tets: Vec<[usize; 4]>) -> Vec<[usize; 4]> {
    if tets.len() <= 1 {
        return tets;
    }
    let mut face_owner: HashMap<[usize; 3], Vec<usize>> = HashMap::with_capacity(tets.len() * 2);
    for (ti, &tet) in tets.iter().enumerate() {
        for f in TET_OUTWARD_FACES {
            let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
            face_owner.entry(key).or_default().push(ti);
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); tets.len()];
    for owners in face_owner.values() {
        if owners.len() == 2 {
            let a = owners[0];
            let b = owners[1];
            adj[a].push(b);
            adj[b].push(a);
        }
    }

    let mut visited = vec![false; tets.len()];
    let mut best_comp: Vec<usize> = Vec::new();
    let mut q = VecDeque::new();

    for start in 0..tets.len() {
        if visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        visited[start] = true;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &nb in &adj[u] {
                if !visited[nb] {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        if comp.len() > best_comp.len() {
            best_comp = comp;
        }
    }

    best_comp.sort_unstable();
    best_comp.into_iter().map(|i| tets[i]).collect()
}

fn compact_tet_mesh(
    points: &[[f64; 3]],
    tets: &[[usize; 4]],
) -> (Vec<[f64; 3]>, Vec<[usize; 4]>, Vec<usize>) {
    let mut remap: HashMap<usize, usize> = HashMap::new();
    let mut new_pts: Vec<[f64; 3]> = Vec::new();
    let mut compact_to_orig: Vec<usize> = Vec::new();
    let mut new_tets: Vec<[usize; 4]> = Vec::with_capacity(tets.len());

    for &tet in tets {
        let mut mapped = [0usize; 4];
        for (slot, &vi) in tet.iter().enumerate() {
            let ni = *remap.entry(vi).or_insert_with(|| {
                let idx = new_pts.len();
                new_pts.push(points[vi]);
                compact_to_orig.push(vi);
                idx
            });
            mapped[slot] = ni;
        }
        new_tets.push(mapped);
    }

    (new_pts, new_tets, compact_to_orig)
}

/// Perform strictly non-orthogonality-reducing 2-to-3 and 3-to-2 bistellar topological flips
/// on interior faces/edges without altering any boundary face or vertex coordinate.
fn flip_bad_non_ortho_tets(points: &[[f64; 3]], tets: &mut Vec<[usize; 4]>, vol_eps: f64) {
    let cos_trigger = 60.0_f64.to_radians().cos();

    for _pass in 0..4 {
        let mut flipped_any = false;

        // Pass A: 3-to-2 flips removing sliver rings around interior edges shared by exactly 3 tets.
        let mut edge_tets: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        let mut face_tets: BTreeMap<[usize; 3], Vec<usize>> = BTreeMap::new();
        for (ti, &tet) in tets.iter().enumerate() {
            for f in TET_OUTWARD_FACES {
                face_tets
                    .entry(sorted3(tet[f[0]], tet[f[1]], tet[f[2]]))
                    .or_default()
                    .push(ti);
            }
            for &(i, j) in &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
                let u = tet[i];
                let v = tet[j];
                let key = if u < v { (u, v) } else { (v, u) };
                edge_tets.entry(key).or_default().push(ti);
            }
        }

        let mut dead = vec![false; tets.len()];
        let mut additions: Vec<[usize; 4]> = Vec::new();

        for (&(d, e), inc) in &edge_tets {
            if inc.len() != 3 || inc.iter().any(|&ti| dead[ti]) {
                continue;
            }
            // Collect the 3 cyclic rim vertices (a, b, c) opposite edge (d, e).
            let mut rim: Vec<usize> = Vec::with_capacity(3);
            for &ti in inc {
                for &vi in &tets[ti] {
                    if vi != d && vi != e && !rim.contains(&vi) {
                        rim.push(vi);
                    }
                }
            }
            if rim.len() != 3 {
                continue;
            }
            let [a, b, c] = [rim[0], rim[1], rim[2]];
            // Ensure edge (d, e) is strictly interior: all 3 faces sharing (d, e) must have 2 tets.
            let f_ab = face_tets.get(&sorted3(d, e, a)).map_or(0, Vec::len);
            let f_bc = face_tets.get(&sorted3(d, e, b)).map_or(0, Vec::len);
            let f_ca = face_tets.get(&sorted3(d, e, c)).map_or(0, Vec::len);
            if f_ab != 2 || f_bc != 2 || f_ca != 2 {
                continue;
            }
            // Check if any face of these 3 tets is worse than trigger.
            let old_min_cos = cluster_min_cos(points, tets, inc, &face_tets);
            if old_min_cos >= cos_trigger {
                continue;
            }

            // Build the 2 candidate replacement tets [a, b, c, d] and [a, c, b, e] oriented positively.
            let Some(nt0) = orient_tet_positive(points, [a, b, c, d], vol_eps) else {
                continue;
            };
            let Some(nt1) = orient_tet_positive(points, [a, b, c, e], vol_eps) else {
                continue;
            };
            // Verify d and e lie on opposite sides of plane (a, b, c) (strictly convex bipyramid).
            let o_d = orient3d(points[a], points[b], points[c], points[d]);
            let o_e = orient3d(points[a], points[b], points[c], points[e]);
            if o_d * o_e >= 0.0 {
                continue;
            }
            // Reject if face (a, b, c) already exists in the mesh.
            if face_tets.contains_key(&sorted3(a, b, c)) {
                continue;
            }

            let new_min_cos =
                replacement_min_cos(points, tets, inc, &[nt0, nt1], &face_tets);
            if new_min_cos > old_min_cos + 1e-3 {
                for &ti in inc {
                    dead[ti] = true;
                }
                additions.push(nt0);
                additions.push(nt1);
                flipped_any = true;
            }
        }

        // Pass B: 2-to-3 flips splitting a bad internal face (a, b, c) into 3 tets around (d, e).
        for (&tri, owners) in &face_tets {
            if owners.len() != 2 {
                continue;
            }
            let t0 = owners[0];
            let t1 = owners[1];
            if dead[t0] || dead[t1] {
                continue;
            }
            let old_min_cos = cluster_min_cos(points, tets, &[t0, t1], &face_tets);
            if old_min_cos >= cos_trigger {
                continue;
            }
            let Some(d) = tets[t0].into_iter().find(|v| !tri.contains(v)) else {
                continue;
            };
            let Some(e) = tets[t1].into_iter().find(|v| !tri.contains(v)) else {
                continue;
            };
            if d == e {
                continue;
            }
            let ekey = if d < e { (d, e) } else { (e, d) };
            if edge_tets.contains_key(&ekey) {
                continue;
            }
            // Check convexity: orient triangle (a, b, c) so d is on + side, e is on - side.
            let [a, b, c] = if orient3d(points[tri[0]], points[tri[1]], points[tri[2]], points[d])
                > 0.0
            {
                tri
            } else {
                [tri[0], tri[2], tri[1]]
            };
            // Segment d->e pierces strictly inside triangle (a, b, c) iff all 3 new tets have
            // identical positive orientation around directed edge (e -> d).
            let o0 = orient3d(points[a], points[b], points[e], points[d]);
            let o1 = orient3d(points[b], points[c], points[e], points[d]);
            let o2 = orient3d(points[c], points[a], points[e], points[d]);
            if o0 <= vol_eps || o1 <= vol_eps || o2 <= vol_eps {
                continue;
            }
            let cand = [[a, b, e, d], [b, c, e, d], [c, a, e, d]];
            let new_min_cos = replacement_min_cos(points, tets, &[t0, t1], &cand, &face_tets);
            if new_min_cos > old_min_cos + 1e-3 {
                dead[t0] = true;
                dead[t1] = true;
                additions.extend_from_slice(&cand);
                flipped_any = true;
            }
        }

        if !flipped_any {
            break;
        }
        let mut next: Vec<[usize; 4]> = Vec::with_capacity(tets.len() + additions.len());
        for (ti, &tet) in tets.iter().enumerate() {
            if !dead[ti] {
                next.push(tet);
            }
        }
        next.extend_from_slice(&additions);
        *tets = next;
    }
}

fn orient_tet_positive(
    points: &[[f64; 3]],
    mut tet: [usize; 4],
    vol_eps: f64,
) -> Option<[usize; 4]> {
    let o = orient3d(points[tet[0]], points[tet[1]], points[tet[2]], points[tet[3]]);
    if o > vol_eps {
        Some(tet)
    } else if o < -vol_eps {
        tet.swap(1, 2);
        Some(tet)
    } else {
        None
    }
}

fn face_cos_non_ortho(
    points: &[[f64; 3]],
    tri: [usize; 3],
    t0: [usize; 4],
    t1: [usize; 4],
) -> f64 {
    let c0 = scale3(
        add3(
            add3(points[t0[0]], points[t0[1]]),
            add3(points[t0[2]], points[t0[3]]),
        ),
        0.25,
    );
    let c1 = scale3(
        add3(
            add3(points[t1[0]], points[t1[1]]),
            add3(points[t1[2]], points[t1[3]]),
        ),
        0.25,
    );
    let d = sub3(c1, c0);
    let d_len = norm3(d);
    let n = cross3(
        sub3(points[tri[1]], points[tri[0]]),
        sub3(points[tri[2]], points[tri[0]]),
    );
    let n_len = norm3(n);
    if d_len <= 1e-18 || n_len <= 1e-18 {
        return 0.0;
    }
    (dot3(n, d).abs() / (n_len * d_len)).clamp(0.0, 1.0)
}

fn cluster_min_cos(
    points: &[[f64; 3]],
    tets: &[[usize; 4]],
    cluster: &[usize],
    face_tets: &BTreeMap<[usize; 3], Vec<usize>>,
) -> f64 {
    let mut min_cos = 1.0_f64;
    for &ti in cluster {
        let tet = tets[ti];
        for f in TET_OUTWARD_FACES {
            let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
            if let Some(owners) = face_tets.get(&key) {
                if owners.len() == 2 {
                    let other = if owners[0] == ti { owners[1] } else { owners[0] };
                    min_cos = min_cos.min(face_cos_non_ortho(points, key, tet, tets[other]));
                }
            }
        }
    }
    min_cos
}

fn replacement_min_cos(
    points: &[[f64; 3]],
    tets: &[[usize; 4]],
    old_cluster: &[usize],
    new_tets: &[[usize; 4]],
    face_tets: &BTreeMap<[usize; 3], Vec<usize>>,
) -> f64 {
    let mut min_cos = 1.0_f64;
    let mut inner_faces: HashMap<[usize; 3], usize> = HashMap::new();
    for (ni, &nt) in new_tets.iter().enumerate() {
        for f in TET_OUTWARD_FACES {
            let key = sorted3(nt[f[0]], nt[f[1]], nt[f[2]]);
            if let Some(&prev) = inner_faces.get(&key) {
                min_cos = min_cos.min(face_cos_non_ortho(points, key, nt, new_tets[prev]));
            } else {
                inner_faces.insert(key, ni);
                // Check external neighbor across outer cavity face if any.
                if let Some(owners) = face_tets.get(&key) {
                    if let Some(&ext_ti) = owners.iter().find(|o| !old_cluster.contains(o)) {
                        min_cos = min_cos.min(face_cos_non_ortho(points, key, nt, tets[ext_ti]));
                    }
                }
            }
        }
    }
    min_cos
}

/// Strictly quality- & non-orthogonality-improving interior vertex smoothing
/// (keeps all boundary vertices fixed).
fn smooth_interior_vertices(points: &mut [[f64; 3]], tets: &[[usize; 4]]) {
    let n_pts = points.len();
    let mut face_tets: BTreeMap<[usize; 3], Vec<usize>> = BTreeMap::new();
    let mut vert_tets: Vec<Vec<usize>> = vec![Vec::new(); n_pts];
    let mut vert_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_pts];

    for (ti, &tet) in tets.iter().enumerate() {
        for f in TET_OUTWARD_FACES {
            let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
            face_tets.entry(key).or_default().push(ti);
        }
        for &u in &tet {
            vert_tets[u].push(ti);
            for &v in &tet {
                if u != v && !vert_nbrs[u].contains(&v) {
                    vert_nbrs[u].push(v);
                }
            }
        }
    }

    // Build per-tet neighbor tet list across shared faces for local non-orthogonality checks.
    let mut tet_faces_adj: Vec<Vec<([usize; 3], usize)>> = vec![Vec::new(); tets.len()];
    let mut is_boundary = vec![false; n_pts];
    for (tri, owners) in &face_tets {
        if owners.len() == 1 {
            is_boundary[tri[0]] = true;
            is_boundary[tri[1]] = true;
            is_boundary[tri[2]] = true;
        } else if owners.len() == 2 {
            tet_faces_adj[owners[0]].push((*tri, owners[1]));
            tet_faces_adj[owners[1]].push((*tri, owners[0]));
        }
    }

    let local_score = |pts: &[[f64; 3]], vtets: &[usize]| -> Option<(f64, f64)> {
        let mut min_q = f64::INFINITY;
        let mut min_cos = 1.0_f64;
        for &ti in vtets {
            let tet = tets[ti];
            if orient3d(pts[tet[0]], pts[tet[1]], pts[tet[2]], pts[tet[3]]) <= 0.0 {
                return None;
            }
            min_q = min_q.min(tet_quality_ratio(pts, tet));
            let c0 = scale3(
                add3(add3(pts[tet[0]], pts[tet[1]]), add3(pts[tet[2]], pts[tet[3]])),
                0.25,
            );
            for &(tri, nb) in &tet_faces_adj[ti] {
                let nt = tets[nb];
                let c1 = scale3(
                    add3(add3(pts[nt[0]], pts[nt[1]]), add3(pts[nt[2]], pts[nt[3]])),
                    0.25,
                );
                let d = sub3(c1, c0);
                let d_len = norm3(d);
                let n = cross3(sub3(pts[tri[1]], pts[tri[0]]), sub3(pts[tri[2]], pts[tri[0]]));
                let n_len = norm3(n);
                if d_len > 1e-18 && n_len > 1e-18 {
                    let cos_a = (dot3(n, d).abs() / (n_len * d_len)).clamp(0.0, 1.0);
                    min_cos = min_cos.min(cos_a);
                }
            }
        }
        Some((min_cos, min_q))
    };

    for _pass in 0..8 {
        for vi in 0..n_pts {
            if is_boundary[vi] || vert_nbrs[vi].is_empty() {
                continue;
            }
            let Some((old_cos, old_q)) = local_score(points, &vert_tets[vi]) else {
                continue;
            };
            let old_p = points[vi];
            let mut avg = [0.0; 3];
            for &nb in &vert_nbrs[vi] {
                avg = add3(avg, points[nb]);
            }
            avg = scale3(avg, 1.0 / (vert_nbrs[vi].len() as f64));

            let mut best_p = old_p;
            let mut best_cos = old_cos;
            let mut best_q = old_q;

            // Also test small coordinate-axis steps when a local face exceeds 60 deg
            // (directly relaxes non-orthogonality when Laplacian average overshoots).
            let mut candidates: Vec<[f64; 3]> = vec![
                add3(scale3(old_p, 0.5), scale3(avg, 0.5)),
                add3(scale3(old_p, 0.75), scale3(avg, 0.25)),
                add3(scale3(old_p, 0.25), scale3(avg, 0.75)),
            ];
            let step_h = norm3(sub3(avg, old_p)).max(1e-4);
            if best_cos < 60.0_f64.to_radians().cos() {
                for axis in 0..3 {
                    for sign in [-1.0_f64, 1.0_f64] {
                        let mut c = old_p;
                        c[axis] += sign * step_h * 0.5;
                        candidates.push(c);
                    }
                }
            }
            for cand in candidates {
                points[vi] = cand;
                if let Some((new_cos, new_q)) = local_score(points, &vert_tets[vi]) {
                    let improves = new_cos > best_cos + 1e-4
                        || (new_cos >= best_cos - 1e-4 && new_q > best_q + 1e-4);
                    if improves {
                        best_p = cand;
                        best_cos = new_cos;
                        best_q = new_q;
                    }
                }
            }
            points[vi] = best_p;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "assembles canonical VolumeMesh using precomputed surface patch indices"
)]
fn assemble_tet_volume_mesh(
    bound: &BoundGeometry,
    surf: &SurfaceIndex,
    points: Vec<[f64; 3]>,
    tets: Vec<[usize; 4]>,
    compact_to_orig: &[usize],
    n_surface_pts: usize,
    exact_tri_patch: &HashMap<[usize; 3], usize>,
    vert_patches: &[BTreeSet<usize>],
) -> Result<VolumeMesh> {
    let n_cells = tets.len();
    let mut face_map: HashMap<[usize; 3], Vec<(usize, [usize; 3])>> =
        HashMap::with_capacity(n_cells * 2);

    for (ci, &tet) in tets.iter().enumerate() {
        for f in TET_OUTWARD_FACES {
            let tri = [tet[f[0]], tet[f[1]], tet[f[2]]];
            let key = sorted3(tri[0], tri[1], tri[2]);
            face_map.entry(key).or_default().push((ci, tri));
        }
    }

    let mut internal_faces: Vec<(usize, usize, [usize; 3])> = Vec::with_capacity(n_cells * 2);
    let mut boundary_raw: Vec<(usize, [usize; 3])> = Vec::new();

    for entries in face_map.into_values() {
        match entries.as_slice() {
            [(c0, tri0), (c1, tri1)] => {
                if c0 < c1 {
                    internal_faces.push((*c0, *c1, *tri0));
                } else {
                    internal_faces.push((*c1, *c0, *tri1));
                }
            }
            [(c0, tri0)] => {
                boundary_raw.push((*c0, *tri0));
            }
            _ => {
                return Err(CfdError::MeshTopology(
                    "non-manifold face (>2 adjacent tets) detected during VolumeMesh assembly"
                        .into(),
                ));
            }
        }
    }

    // Sort internal faces deterministically by (owner, neighbour).
    internal_faces.sort_unstable_by_key(|&(o, n, _)| (o, n));
    boundary_raw.sort_unstable_by_key(|&(o, tri)| (o, tri));

    let n_internal = internal_faces.len();
    let n_boundary = boundary_raw.len();
    let mut faces: Vec<Vec<usize>> = Vec::with_capacity(n_internal + n_boundary);
    let mut owner: Vec<usize> = Vec::with_capacity(n_internal + n_boundary);
    let mut neighbour: Vec<usize> = Vec::with_capacity(n_internal);

    for (oc, nc, tri) in internal_faces {
        faces.push(vec![tri[0], tri[1], tri[2]]);
        owner.push(oc);
        neighbour.push(nc);
    }

    let mut patch_buckets: Vec<Vec<(Vec<usize>, usize)>> = vec![Vec::new(); bound.patches.len()];

    for (oc, tri) in boundary_raw {
        let oa = compact_to_orig[tri[0]];
        let ob = compact_to_orig[tri[1]];
        let oc_v = compact_to_orig[tri[2]];

        let patch_idx = if oa < n_surface_pts && ob < n_surface_pts && oc_v < n_surface_pts {
            if let Some(&pi) = exact_tri_patch.get(&sorted3(oa, ob, oc_v)) {
                pi
            } else if let Some(pi) = common_unique_patch(
                &vert_patches[oa],
                &vert_patches[ob],
                &vert_patches[oc_v],
            ) {
                pi
            } else {
                classify_tri_geom(surf, &points, tri)
            }
        } else {
            classify_tri_geom(surf, &points, tri)
        };

        patch_buckets[patch_idx].push((vec![tri[0], tri[1], tri[2]], oc));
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

    let cell_kinds = vec![CellKind::Tet; n_cells];
    VolumeMesh::from_topology_validated(
        points, faces, owner, neighbour, n_cells, cell_kinds, patches,
    )
}

fn common_unique_patch(
    a: &BTreeSet<usize>,
    b: &BTreeSet<usize>,
    c: &BTreeSet<usize>,
) -> Option<usize> {
    let mut found = None;
    for &pi in a {
        if b.contains(&pi) && c.contains(&pi) {
            if found.is_some() {
                return None;
            }
            found = Some(pi);
        }
    }
    found
}

fn classify_tri_geom(surf: &SurfaceIndex, points: &[[f64; 3]], tri: [usize; 3]) -> usize {
    let p0 = points[tri[0]];
    let p1 = points[tri[1]];
    let p2 = points[tri[2]];
    let center = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
    let n = cross3(sub3(p1, p0), sub3(p2, p0));
    let len = norm3(n).max(1e-18);
    surf.classify_patch(center, scale3(n, 1.0 / len))
}

/// Dimensionless mean-ratio quality metric `12 * (3 * V)^(2/3) / sum(edge_len^2)` in `[0, 1]`.
fn tet_quality_ratio(points: &[[f64; 3]], tet: [usize; 4]) -> f64 {
    let p0 = points[tet[0]];
    let p1 = points[tet[1]];
    let p2 = points[tet[2]];
    let p3 = points[tet[3]];
    let vol = orient3d(p0, p1, p2, p3) / 6.0;
    if vol <= 0.0 {
        return 0.0;
    }
    let e_sq = dist_sq3(p0, p1)
        + dist_sq3(p0, p2)
        + dist_sq3(p0, p3)
        + dist_sq3(p1, p2)
        + dist_sq3(p1, p3)
        + dist_sq3(p2, p3);
    if e_sq <= 1e-30 {
        return 0.0;
    }
    12.0 * (3.0 * vol).cbrt().powi(2) / e_sq
}

/// Positive when `d` lies on the `+((b-a) x (c-a))` side of triangle `(a, b, c)`.
#[inline]
fn orient3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    dot3(cross3(sub3(b, a), sub3(c, a)), sub3(d, a))
}

/// 4x4 insphere determinant translated to `p`.
/// For `orient3d(a, b, c, d) > 0`, returns `< 0` strictly inside the circumsphere,
/// `> 0` outside, and `0` on the circumsphere.
#[inline]
fn insphere(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], p: [f64; 3]) -> f64 {
    let pa = sub3(a, p);
    let pb = sub3(b, p);
    let pc = sub3(c, p);
    let pd = sub3(d, p);

    let la = dot3(pa, pa);
    let lb = dot3(pb, pb);
    let lc = dot3(pc, pc);
    let ld = dot3(pd, pd);

    let det_bcd = dot3(pb, cross3(pc, pd));
    let det_acd = dot3(pa, cross3(pc, pd));
    let det_abd = dot3(pa, cross3(pb, pd));
    let det_abc = dot3(pa, cross3(pb, pc));

    -la * det_bcd + lb * det_acd - lc * det_abd + ld * det_abc
}

#[inline]
fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[inline]
fn sorted3(a: usize, b: usize, c: usize) -> [usize; 3] {
    let mut s = [a, b, c];
    if s[0] > s[1] {
        s.swap(0, 1);
    }
    if s[1] > s[2] {
        s.swap(1, 2);
    }
    if s[0] > s[1] {
        s.swap(0, 1);
    }
    s
}

#[inline]
fn quantize(p: [f64; 3], inv_cell: f64) -> (i64, i64, i64) {
    (
        (p[0] * inv_cell).round() as i64,
        (p[1] * inv_cell).round() as i64,
        (p[2] * inv_cell).round() as i64,
    )
}

#[inline]
fn part1_by_2(mut x: u32) -> u32 {
    x &= 0x0000_03ff;
    x = (x ^ (x << 16)) & 0x0300_00ff;
    x = (x ^ (x << 8)) & 0x0300_f00f;
    x = (x ^ (x << 4)) & 0x030c_30c3;
    x = (x ^ (x << 2)) & 0x0924_9249;
    x
}

#[inline]
fn morton3d(x: u32, y: u32, z: u32) -> u32 {
    part1_by_2(x) | (part1_by_2(y) << 1) | (part1_by_2(z) << 2)
}
