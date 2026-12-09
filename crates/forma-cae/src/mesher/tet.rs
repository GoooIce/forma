//! Pure-Rust 3D Bowyer-Watson Delaunay tetrahedral volume mesher operating on
//! arbitrary watertight [`BoundSurface`] geometry with automatic surface long-edge
//! pre-subdivision, interior point seeding, generalized winding-number interior
//! filtering, 3-tier `Boundary Patch` projection, and quality / through-thickness diagnostics.

use crate::error::{CaeError, Result};
use crate::mesher::subdivide::subdivide_surface_long_edges;
use crate::patches::BoundSurface;
use crate::surface_index::SurfaceIndex;
use crate::vec3::{add3, cross3, dot3, norm3, scale3, sub3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

/// Tetrahedralization optimization and boundary-preservation policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TetMeshMode {
    /// FVM non-orthogonality-driven tetrahedralization (bit-for-bit `forma-cfd` parity).
    #[default]
    CfdFvm,
    /// Solid-mechanics / thin-wall tetrahedralization preserving sharp edges, circular bores,
    /// `Boundary Patch` boundaries, and positive-Jacobian quality for FEA screening.
    FeaSolid,
}

/// Configuration for [`generate_raw_tet_mesh`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TetMeshConfig {
    pub target_edge_length: Option<f64>,
    pub max_cells: usize,
    #[serde(default)]
    pub mode: TetMeshMode,
}

impl Default for TetMeshConfig {
    fn default() -> Self {
        Self {
            target_edge_length: None,
            max_cells: 200_000,
            mode: TetMeshMode::CfdFvm,
        }
    }
}

/// Outward-oriented exterior triangle on a [`RawTetMesh`] bound to a [`BoundSurface`] patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryTri {
    pub verts: [usize; 3],
    pub owner_tet: usize,
    pub patch_idx: usize,
}

/// Canonical raw 3D tetrahedral mesh shared by FVM `Volume Mesh` assembly and FEA `Element Mesh` promotion.
#[derive(Debug, Clone)]
pub struct RawTetMesh {
    pub points: Vec<[f64; 3]>,
    /// Every tetrahedron is strictly positively oriented (`orient3d > 0`).
    pub tets: Vec<[usize; 4]>,
    /// Deterministic outward-oriented boundary triangles sorted by `(owner_tet, verts)`.
    pub boundary_tris: Vec<BoundaryTri>,
    /// Number of surface points present prior to interior seeding/compaction.
    pub n_surface_pts: usize,
    /// Resolved target edge length in SI metres.
    pub target_edge_length_m: f64,
}

/// Geometric quality summary for a [`RawTetMesh`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TetQualitySummary {
    pub n_nodes: usize,
    pub n_tets: usize,
    pub n_boundary_tris: usize,
    pub volume_m3: f64,
    pub min_signed_volume_m3: f64,
    pub min_jacobian: f64,
    pub inverted_tets: usize,
    pub min_quality_ratio: f64,
    pub mean_quality_ratio: f64,
    pub min_dihedral_deg: f64,
    pub max_dihedral_deg: f64,
    /// Normalized tetrahedral aspect ratio `max_edge / (2 * sqrt(6) * r_in)` (`1.0` for regular tet).
    pub max_aspect_ratio: f64,
    pub patch_areas_m2: Vec<f64>,
}

/// Through-thickness element-resolution diagnostic report for thin-walled solids.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThroughThicknessReport {
    pub min_elements_across_wall: usize,
    pub mean_elements_across_wall: f64,
    pub min_wall_thickness_m: f64,
    pub under_resolved_chords: usize,
    pub total_chords: usize,
    pub under_resolved_fraction: f64,
    pub passed: bool,
    pub warning: Option<String>,
}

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

/// Generate a raw 3D tetrahedral mesh from any watertight [`BoundSurface`].
pub fn generate_raw_tet_mesh(surface: &BoundSurface, cfg: &TetMeshConfig) -> Result<RawTetMesh> {
    if surface.mesh.verts.is_empty() || surface.mesh.faces.is_empty() {
        return Err(CaeError::MeshTopology(
            "cannot tetrahedralize an empty surface mesh".into(),
        ));
    }

    let bb = surface.mesh.aabb();
    let bmin = [bb.min.x, bb.min.y, bb.min.z];
    let bmax = [bb.max.x, bb.max.y, bb.max.z];
    let size = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
    let diag = norm3(size);
    if !diag.is_finite() || diag <= 1e-12 {
        return Err(CaeError::MeshTopology(
            "surface mesh has degenerate bounding box".into(),
        ));
    }

    let surf = SurfaceIndex::from_surface(surface);
    let target_h = match cfg.mode {
        TetMeshMode::CfdFvm => resolve_tet_spacing(surface, size, cfg)?,
        TetMeshMode::FeaSolid => resolve_tet_spacing_fea(surface, &surf, diag, cfg)?,
    };

    // Step 1: pre-subdivide long high-aspect-ratio surface edges while preserving all patches.
    let sub = subdivide_surface_long_edges(surface, target_h)?;

    // Step 2: collect conditioned surface vertices.
    let ConditionedSurface {
        mut points,
        exact_tri_patch,
        vert_patches,
    } = match cfg.mode {
        TetMeshMode::CfdFvm => collect_conditioned_surface_points(&sub, target_h, diag),
        TetMeshMode::FeaSolid => collect_conditioned_surface_points_fea(&sub, target_h, diag),
    };
    let n_surface_pts = points.len();

    // Step 3: seed interior points strictly inside the domain.
    match cfg.mode {
        TetMeshMode::CfdFvm => seed_bcc_interior_points(&surf, bmin, bmax, target_h, &mut points),
        TetMeshMode::FeaSolid => {
            seed_interior_points_fea(&sub, &surf, bmin, bmax, diag, target_h, cfg.max_cells, &mut points)
        }
    }

    // Step 4: 3D Bowyer-Watson Delaunay tetrahedralization.
    let raw_tets = bowyer_watson_3d(&points, bmin, bmax, diag)?;
    if raw_tets.is_empty() {
        return Err(CaeError::MeshTopology(
            "3D Delaunay tetrahedralization produced 0 tetrahedra".into(),
        ));
    }

    // Step 5: exact winding-number interior classification & degenerate boundary sliver peel.
    let vol_eps = 1e-13 * diag.powi(3);
    let mut kept_tets = filter_interior_tets(&raw_tets, &points, &surf, bmin, bmax, vol_eps);
    if kept_tets.is_empty() {
        return Err(CaeError::MeshTopology(
            "no interior tetrahedra survived winding-number domain classification".into(),
        ));
    }
    kept_tets = peel_surface_skin_slivers(kept_tets, &points, n_surface_pts);
    kept_tets = keep_largest_face_connected_component(kept_tets);

    // Step 5b: up to 2 targeted Steiner refinement passes shattering remaining slivers.
    for _ref_pass in 0..2 {
        let refined_opt = match cfg.mode {
            TetMeshMode::CfdFvm => refine_bad_tets_once(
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
            )?,
            TetMeshMode::FeaSolid => refine_low_quality_tets_once(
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
            )?,
        };
        if let Some(refined) = refined_opt {
            kept_tets = refined;
        } else {
            break;
        }
    }

    if kept_tets.is_empty() {
        return Err(CaeError::MeshTopology(
            "no connected interior tetrahedra remained after cleanup".into(),
        ));
    }
    if kept_tets.len() > cfg.max_cells {
        return Err(CaeError::MeshTopology(format!(
            "unstructured tetrahedral mesh produced {} cells, exceeding max_cells ({})",
            kept_tets.len(),
            cfg.max_cells
        )));
    }

    // Step 6: compact used points, apply mode-appropriate topological flips, constrained
    // interior smoothing, and boundary cap sliver cleanup.
    let (mut compact_pts, mut compact_tets, compact_to_orig) = compact_tet_mesh(&points, &kept_tets);
    match cfg.mode {
        TetMeshMode::CfdFvm => {
            for _opt_round in 0..2 {
                flip_bad_non_ortho_tets(&compact_pts, &mut compact_tets, vol_eps);
                smooth_interior_vertices(&mut compact_pts, &compact_tets);
            }
            flip_bad_non_ortho_tets(&compact_pts, &mut compact_tets, vol_eps);
            compact_tets = peel_non_ortho_boundary_caps(compact_tets, &compact_pts);
            compact_tets = keep_largest_face_connected_component(compact_tets);
            flip_bad_non_ortho_tets(&compact_pts, &mut compact_tets, vol_eps);
            smooth_interior_vertices(&mut compact_pts, &compact_tets);
        }
        TetMeshMode::FeaSolid => {
            for _opt_round in 0..2 {
                flip_low_quality_tets(&compact_pts, &mut compact_tets, vol_eps);
                smooth_interior_vertices_fea(&mut compact_pts, &compact_tets, vol_eps);
            }
            flip_low_quality_tets(&compact_pts, &mut compact_tets, vol_eps);
            // Never peel valid structural boundary caps in FeaSolid mode.
        }
    }

    // Re-compact points in case cleanup dropped unused vertices.
    let (compact_pts, mut compact_tets, recomp_map) = compact_tet_mesh(&compact_pts, &compact_tets);
    let compact_to_orig: Vec<usize> = recomp_map.into_iter().map(|i| compact_to_orig[i]).collect();

    // Ensure every tet has strictly positive orientation after smoothing.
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

    // Step 7: extract boundary triangles with deterministic 3-tier Boundary Patch classification.
    let boundary_tris = extract_boundary_tris(
        &surf,
        &compact_pts,
        &compact_tets,
        &compact_to_orig,
        n_surface_pts,
        &exact_tri_patch,
        &vert_patches,
        cfg.mode,
    )?;

    Ok(RawTetMesh {
        points: compact_pts,
        tets: compact_tets,
        boundary_tris,
        n_surface_pts,
        target_edge_length_m: target_h,
    })
}

/// Evaluate geometric quality, signed Jacobian, dihedral angle, aspect ratio, and per-patch
/// boundary areas for a [`RawTetMesh`].
pub fn evaluate_tet_quality(mesh: &RawTetMesh, n_patches: usize) -> TetQualitySummary {
    let mut volume_m3 = 0.0_f64;
    let mut min_signed_volume_m3 = f64::INFINITY;
    let mut min_jacobian = f64::INFINITY;
    let mut inverted_tets = 0usize;
    let mut min_quality_ratio = f64::INFINITY;
    let mut quality_sum = 0.0_f64;
    let mut min_dihedral_deg = f64::INFINITY;
    let mut max_dihedral_deg = 0.0_f64;
    let mut max_aspect_ratio = 0.0_f64;

    for &tet in &mesh.tets {
        let p0 = mesh.points[tet[0]];
        let p1 = mesh.points[tet[1]];
        let p2 = mesh.points[tet[2]];
        let p3 = mesh.points[tet[3]];
        let jac = orient3d(p0, p1, p2, p3);
        let vol = jac / 6.0;
        if jac <= 0.0 || !jac.is_finite() {
            inverted_tets += 1;
        }
        volume_m3 += vol;
        min_jacobian = min_jacobian.min(jac);
        min_signed_volume_m3 = min_signed_volume_m3.min(vol);

        let q = tet_quality_ratio(&mesh.points, tet);
        min_quality_ratio = min_quality_ratio.min(q);
        quality_sum += q;

        let (d_min, d_max) = tet_dihedral_angles_deg(&mesh.points, tet);
        min_dihedral_deg = min_dihedral_deg.min(d_min);
        max_dihedral_deg = max_dihedral_deg.max(d_max);

        let ar = tet_aspect_ratio(&mesh.points, tet);
        if ar.is_finite() {
            max_aspect_ratio = max_aspect_ratio.max(ar);
        } else {
            max_aspect_ratio = f64::INFINITY;
        }
    }

    if mesh.tets.is_empty() {
        min_signed_volume_m3 = 0.0;
        min_jacobian = 0.0;
        min_quality_ratio = 0.0;
        min_dihedral_deg = 0.0;
    }

    let mut patch_areas_m2 = vec![0.0_f64; n_patches];
    for bt in &mesh.boundary_tris {
        let a = mesh.points[bt.verts[0]];
        let b = mesh.points[bt.verts[1]];
        let c = mesh.points[bt.verts[2]];
        let area = 0.5 * norm3(cross3(sub3(b, a), sub3(c, a)));
        if bt.patch_idx < patch_areas_m2.len() {
            patch_areas_m2[bt.patch_idx] += area;
        }
    }

    TetQualitySummary {
        n_nodes: mesh.points.len(),
        n_tets: mesh.tets.len(),
        n_boundary_tris: mesh.boundary_tris.len(),
        volume_m3,
        min_signed_volume_m3,
        min_jacobian,
        inverted_tets,
        min_quality_ratio,
        mean_quality_ratio: if mesh.tets.is_empty() {
            0.0
        } else {
            quality_sum / (mesh.tets.len() as f64)
        },
        min_dihedral_deg,
        max_dihedral_deg,
        max_aspect_ratio,
        patch_areas_m2,
    }
}

/// Diagnose through-thickness tetrahedral element counts across opposing walls via exact
/// inward face-normal tet-to-tet ray stepping. Emits a mandatory warning when any wall
/// chord is spanned by fewer than 2 elements.
pub fn diagnose_through_thickness(mesh: &RawTetMesh) -> ThroughThicknessReport {
    if mesh.tets.is_empty() || mesh.boundary_tris.is_empty() {
        return ThroughThicknessReport {
            min_elements_across_wall: 0,
            mean_elements_across_wall: 0.0,
            min_wall_thickness_m: 0.0,
            under_resolved_chords: 0,
            total_chords: 0,
            under_resolved_fraction: 0.0,
            passed: false,
            warning: Some("cannot diagnose through-thickness resolution on an empty mesh".into()),
        };
    }

    // Build tet-to-tet face adjacency table: for each tet, neighbor across each local face 0..4.
    let n_tets = mesh.tets.len();
    let mut face_owner: HashMap<[usize; 3], (usize, usize)> = HashMap::with_capacity(n_tets * 2);
    let mut adj: Vec<[Option<usize>; 4]> = vec![[None; 4]; n_tets];
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        for (fk, f) in TET_OUTWARD_FACES.iter().enumerate() {
            let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
            if let Some((other_t, other_fk)) = face_owner.remove(&key) {
                adj[ti][fk] = Some(other_t);
                adj[other_t][other_fk] = Some(ti);
            } else {
                face_owner.insert(key, (ti, fk));
            }
        }
    }

    // Deterministically sample up to 800 boundary triangles evenly across all boundary faces.
    let n_b = mesh.boundary_tris.len();
    let stride = (n_b / 800).max(1);

    let mut min_elems = usize::MAX;
    let mut sum_elems = 0usize;
    let mut min_wall_t = f64::INFINITY;
    let mut under_resolved = 0usize;
    let mut total_chords = 0usize;

    for bi in (0..n_b).step_by(stride) {
        let bt = mesh.boundary_tris[bi];
        let a = mesh.points[bt.verts[0]];
        let b = mesh.points[bt.verts[1]];
        let c = mesh.points[bt.verts[2]];
        let raw_n = cross3(sub3(b, a), sub3(c, a));
        let n_len = norm3(raw_n);
        if n_len <= 1e-18 {
            continue;
        }
        let n_out = scale3(raw_n, 1.0 / n_len);
        let dir = scale3(n_out, -1.0);
        // Slightly asymmetric barycentric interior point avoids hitting shared diagonals on structured faces.
        let origin = add3(
            add3(scale3(a, 0.37), scale3(b, 0.33)),
            scale3(c, 0.30),
        );

        let entry_key = sorted3(bt.verts[0], bt.verts[1], bt.verts[2]);
        let Some(entry_fk) = find_local_face(mesh.tets[bt.owner_tet], entry_key) else {
            continue;
        };

        if let Some((t_total, elems)) = walk_tet_chord(
            &mesh.points,
            &mesh.tets,
            &adj,
            bt.owner_tet,
            entry_fk,
            origin,
            dir,
            n_out,
        ) {
            total_chords += 1;
            min_wall_t = min_wall_t.min(t_total);
            min_elems = min_elems.min(elems);
            sum_elems += elems;
            if elems < 2 {
                under_resolved += 1;
            }
        }
    }

    if total_chords == 0 {
        return ThroughThicknessReport {
            min_elements_across_wall: 0,
            mean_elements_across_wall: 0.0,
            min_wall_thickness_m: 0.0,
            under_resolved_chords: 0,
            total_chords: 0,
            under_resolved_fraction: 0.0,
            passed: false,
            warning: Some(
                "no opposing-wall through-thickness chords were resolved on the tetrahedral mesh"
                    .into(),
            ),
        };
    }

    let mean_elems = (sum_elems as f64) / (total_chords as f64);
    let under_frac = (under_resolved as f64) / (total_chords as f64);
    let passed = under_resolved == 0 && min_elems >= 2;
    let warning = if passed {
        None
    } else {
        Some(format!(
            "thin wall under-resolved (< 2 elements across thickness): min_elements={min_elems}, under_resolved_chords={under_resolved}/{total_chords} ({:.1}%), min_wall_thickness={:.3} mm — refine target_edge_length to <= {:.3} mm",
            under_frac * 100.0,
            min_wall_t * 1e3,
            min_wall_t * 0.5 * 1e3
        ))
    };

    ThroughThicknessReport {
        min_elements_across_wall: min_elems,
        mean_elements_across_wall: mean_elems,
        min_wall_thickness_m: min_wall_t,
        under_resolved_chords: under_resolved,
        total_chords,
        under_resolved_fraction: under_frac,
        passed,
        warning,
    }
}

fn find_local_face(tet: [usize; 4], key: [usize; 3]) -> Option<usize> {
    for (fk, f) in TET_OUTWARD_FACES.iter().enumerate() {
        if sorted3(tet[f[0]], tet[f[1]], tet[f[2]]) == key {
            return Some(fk);
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "tet-to-tet inward ray walk tracks mesh geometry, adjacency, and starting face ray"
)]
fn walk_tet_chord(
    points: &[[f64; 3]],
    tets: &[[usize; 4]],
    adj: &[[Option<usize>; 4]],
    start_tet: usize,
    start_entry_fk: usize,
    origin: [f64; 3],
    dir: [f64; 3],
    n_start_out: [f64; 3],
) -> Option<(f64, usize)> {
    let mut cur_tet = start_tet;
    let mut entry_fk = start_entry_fk;
    let mut t_cur = 0.0_f64;
    let mut steps: Vec<(f64, f64)> = Vec::with_capacity(16); // (seg_len, tet_span_along_n)

    for _ in 0..512 {
        let tet = tets[cur_tet];
        let mut best_fk = None;
        let mut best_t = f64::INFINITY;
        let mut best_n_out = [0.0; 3];

        for (fk, f) in TET_OUTWARD_FACES.iter().enumerate() {
            if fk == entry_fk {
                continue;
            }
            let p0 = points[tet[f[0]]];
            let p1 = points[tet[f[1]]];
            let p2 = points[tet[f[2]]];
            let fn_raw = cross3(sub3(p1, p0), sub3(p2, p0));
            let fn_len = norm3(fn_raw);
            if fn_len <= 1e-20 {
                continue;
            }
            let fn_out = scale3(fn_raw, 1.0 / fn_len);
            let denom = dot3(fn_out, dir);
            if denom <= 1e-12 {
                continue;
            }
            let t_hit = dot3(sub3(p0, origin), fn_out) / denom;
            if t_hit >= t_cur - 1e-12 && t_hit < best_t {
                best_t = t_hit;
                best_fk = Some(fk);
                best_n_out = fn_out;
            }
        }

        let fk_exit = best_fk?;
        let t_next = best_t.max(t_cur);
        let seg_len = t_next - t_cur;

        let mut proj_min = f64::INFINITY;
        let mut proj_max = f64::NEG_INFINITY;
        for &vi in &tet {
            let p = dot3(points[vi], n_start_out);
            proj_min = proj_min.min(p);
            proj_max = proj_max.max(p);
        }
        steps.push((seg_len, proj_max - proj_min));
        t_cur = t_next;

        match adj[cur_tet][fk_exit] {
            Some(next_tet) => {
                let f = TET_OUTWARD_FACES[fk_exit];
                let shared_key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
                entry_fk = find_local_face(tets[next_tet], shared_key)?;
                cur_tet = next_tet;
            }
            None => {
                // Exited through an exterior boundary face.
                if t_cur <= 1e-12 {
                    return None;
                }
                // Only count chords connecting opposing parallel wall faces.
                if dot3(best_n_out, n_start_out) > -0.75 {
                    return None;
                }
                let max_span_frac = steps
                    .iter()
                    .map(|&(_, span)| span / t_cur)
                    .fold(0.0_f64, f64::max);
                let avg_seg = t_cur / (steps.len().max(1) as f64);
                let sig_tets = steps
                    .iter()
                    .filter(|&&(seg, _)| seg > 0.05 * avg_seg)
                    .count()
                    .max(1);
                let effective_elems = if max_span_frac >= 0.88 {
                    1
                } else {
                    sig_tets
                };
                return Some((t_cur, effective_elems));
            }
        }
    }
    None
}

struct ConditionedSurface {
    points: Vec<[f64; 3]>,
    exact_tri_patch: HashMap<[usize; 3], usize>,
    vert_patches: Vec<BTreeSet<usize>>,
}

fn collect_conditioned_surface_points(
    sub: &BoundSurface,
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

fn resolve_tet_spacing(surface: &BoundSurface, size: [f64; 3], cfg: &TetMeshConfig) -> Result<f64> {
    if let Some(h) = cfg.target_edge_length {
        if !h.is_finite() || h <= 0.0 {
            return Err(CaeError::InvalidSpec(format!(
                "mesh.target_edge_length must be finite and > 0, got {h}"
            )));
        }
        return Ok(h);
    }

    let min_dim = size[0].min(size[1]).min(size[2]);
    let d_char = (6.0 * surface.volume_m3 / surface.total_surface_area_m2).min(min_dim);
    let mut h = (d_char / 2.2).max(min_dim / 6.0).max(1e-9);

    if cfg.max_cells > 0 {
        let target_cells = (cfg.max_cells as f64 * 0.35).max(64.0);
        let min_h_for_budget = (6.0 * surface.volume_m3 / target_cells).cbrt();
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
        return Err(CaeError::MeshTopology(
            "need at least 4 points for 3D Delaunay tetrahedralization".into(),
        ));
    }

    let center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];
    let m = diag * 25.0;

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
                let ins = insphere(dt_pts[tv[0]], dt_pts[tv[1]], dt_pts[tv[2]], dt_pts[tv[3]], p);
                if ins < insphere_eps {
                    cav_stamp[nb] = gen;
                    cavity.push(nb);
                    queue.push_back(nb);
                }
            }
        }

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

        for &tid in &cavity {
            tets[tid].alive = false;
        }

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

fn flip_bad_non_ortho_tets(points: &[[f64; 3]], tets: &mut Vec<[usize; 4]>, vol_eps: f64) {
    let cos_trigger = 60.0_f64.to_radians().cos();

    for _pass in 0..4 {
        let mut flipped_any = false;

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
            let f_ab = face_tets.get(&sorted3(d, e, a)).map_or(0, Vec::len);
            let f_bc = face_tets.get(&sorted3(d, e, b)).map_or(0, Vec::len);
            let f_ca = face_tets.get(&sorted3(d, e, c)).map_or(0, Vec::len);
            if f_ab != 2 || f_bc != 2 || f_ca != 2 {
                continue;
            }
            let old_min_cos = cluster_min_cos(points, tets, inc, &face_tets);
            if old_min_cos >= cos_trigger {
                continue;
            }

            let Some(nt0) = orient_tet_positive(points, [a, b, c, d], vol_eps) else {
                continue;
            };
            let Some(nt1) = orient_tet_positive(points, [a, b, c, e], vol_eps) else {
                continue;
            };
            let o_d = orient3d(points[a], points[b], points[c], points[d]);
            let o_e = orient3d(points[a], points[b], points[c], points[e]);
            if o_d * o_e >= 0.0 {
                continue;
            }
            if face_tets.contains_key(&sorted3(a, b, c)) {
                continue;
            }

            let new_min_cos = replacement_min_cos(points, tets, inc, &[nt0, nt1], &face_tets);
            if new_min_cos > old_min_cos + 1e-3 {
                for &ti in inc {
                    dead[ti] = true;
                }
                additions.push(nt0);
                additions.push(nt1);
                flipped_any = true;
            }
        }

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
            let [a, b, c] = if orient3d(points[tri[0]], points[tri[1]], points[tri[2]], points[d])
                > 0.0
            {
                tri
            } else {
                [tri[0], tri[2], tri[1]]
            };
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
    reason = "extracts boundary triangles with 3-tier patch classification"
)]
fn extract_boundary_tris(
    surf: &SurfaceIndex,
    points: &[[f64; 3]],
    tets: &[[usize; 4]],
    compact_to_orig: &[usize],
    n_surface_pts: usize,
    exact_tri_patch: &HashMap<[usize; 3], usize>,
    vert_patches: &[BTreeSet<usize>],
    mode: TetMeshMode,
) -> Result<Vec<BoundaryTri>> {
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

    let mut boundary_raw: Vec<(usize, [usize; 3])> = Vec::new();
    for entries in face_map.into_values() {
        match entries.as_slice() {
            [_, _] => {}
            [(c0, tri0)] => boundary_raw.push((*c0, *tri0)),
            _ => {
                return Err(CaeError::MeshTopology(
                    "non-manifold face (>2 adjacent tets) detected during tetrahedral boundary extraction"
                        .into(),
                ));
            }
        }
    }

    boundary_raw.sort_unstable_by_key(|&(o, tri)| (o, tri));

    let mut out = Vec::with_capacity(boundary_raw.len());
    for (oc, tri) in boundary_raw {
        let oa = compact_to_orig[tri[0]];
        let ob = compact_to_orig[tri[1]];
        let oc_v = compact_to_orig[tri[2]];

        let patch_idx = if oa < n_surface_pts && ob < n_surface_pts && oc_v < n_surface_pts {
            if let Some(&pi) = exact_tri_patch.get(&sorted3(oa, ob, oc_v)) {
                pi
            } else if mode == TetMeshMode::FeaSolid {
                // In FeaSolid mode, avoid sharp-edge leakage on non-exact re-triangulated faces
                // by classifying via normal-aligned geometric projection onto the CAD surface.
                classify_tri_geom(surf, points, tri)
            } else if let Some(pi) = common_unique_patch(
                &vert_patches[oa],
                &vert_patches[ob],
                &vert_patches[oc_v],
            ) {
                pi
            } else {
                classify_tri_geom(surf, points, tri)
            }
        } else {
            classify_tri_geom(surf, points, tri)
        };

        out.push(BoundaryTri {
            verts: tri,
            owner_tet: oc,
            patch_idx,
        });
    }

    Ok(out)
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
pub fn tet_quality_ratio(points: &[[f64; 3]], tet: [usize; 4]) -> f64 {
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

fn tet_dihedral_angles_deg(points: &[[f64; 3]], tet: [usize; 4]) -> (f64, f64) {
    let mut normals = [[0.0; 3]; 4];
    for (k, f) in TET_OUTWARD_FACES.iter().enumerate() {
        let a = points[tet[f[0]]];
        let b = points[tet[f[1]]];
        let c = points[tet[f[2]]];
        let n = cross3(sub3(b, a), sub3(c, a));
        let len = norm3(n);
        if len <= 1e-24 {
            return (0.0, 180.0);
        }
        normals[k] = scale3(n, 1.0 / len);
    }
    let mut min_deg = f64::INFINITY;
    let mut max_deg = 0.0_f64;
    for i in 0..4 {
        for j in (i + 1)..4 {
            // Interior dihedral angle between outward unit normals n_i and n_j is acos(-n_i . n_j).
            let cos_ang = (-dot3(normals[i], normals[j])).clamp(-1.0, 1.0);
            let deg = cos_ang.acos().to_degrees();
            min_deg = min_deg.min(deg);
            max_deg = max_deg.max(deg);
        }
    }
    (min_deg, max_deg)
}

fn tet_aspect_ratio(points: &[[f64; 3]], tet: [usize; 4]) -> f64 {
    let p0 = points[tet[0]];
    let p1 = points[tet[1]];
    let p2 = points[tet[2]];
    let p3 = points[tet[3]];
    let vol = orient3d(p0, p1, p2, p3) / 6.0;
    if vol <= 0.0 {
        return f64::INFINITY;
    }
    let mut area_sum = 0.0_f64;
    for f in TET_OUTWARD_FACES {
        let a = points[tet[f[0]]];
        let b = points[tet[f[1]]];
        let c = points[tet[f[2]]];
        area_sum += 0.5 * norm3(cross3(sub3(b, a), sub3(c, a)));
    }
    if area_sum <= 1e-24 {
        return f64::INFINITY;
    }
    let r_in = 3.0 * vol / area_sum;
    let max_edge = dist_sq3(p0, p1)
        .max(dist_sq3(p0, p2))
        .max(dist_sq3(p0, p3))
        .max(dist_sq3(p1, p2))
        .max(dist_sq3(p1, p3))
        .max(dist_sq3(p2, p3))
        .sqrt();
    max_edge / (2.0 * 6.0_f64.sqrt() * r_in)
}

/// Positive when `d` lies on the `+((b-a) x (c-a))` side of triangle `(a, b, c)`.
#[inline]
pub fn orient3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    dot3(cross3(sub3(b, a), sub3(c, a)), sub3(d, a))
}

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

// ============================================================================
// TetMeshMode::FeaSolid — Thin-wall, sharp-edge, & bolt-hole hardened pipeline
// ============================================================================

/// Estimate automatic target edge length for thin-walled mechanical solids (Hazard 1 fix).
/// Probes opposing-wall thicknesses via inward BVH ray casts so thin flanges/fins drive
/// spacing instead of overall AABB `min_dim / 6`.
fn resolve_tet_spacing_fea(
    surface: &BoundSurface,
    surf: &SurfaceIndex,
    diag: f64,
    cfg: &TetMeshConfig,
) -> Result<f64> {
    if let Some(h) = cfg.target_edge_length {
        if !h.is_finite() || h <= 0.0 {
            return Err(CaeError::InvalidSpec(format!(
                "mesh.target_edge_length must be finite and > 0, got {h}"
            )));
        }
        return Ok(h);
    }

    let n_tris = surf.tris.len();
    let stride = (n_tris / 400).max(1);
    let ray_eps = 1e-6 * diag;
    let min_valid_wall = 1e-4 * diag;
    let mut wall_thicknesses: Vec<f64> = Vec::with_capacity(n_tris.min(400));

    for ti in (0..n_tris).step_by(stride) {
        let tri = &surf.tris[ti];
        let c = scale3(add3(add3(tri.a, tri.b), tri.c), 1.0 / 3.0);
        let dir = scale3(tri.normal, -1.0);
        let origin = add3(c, scale3(dir, ray_eps));
        if let Some(hit) = surf.ray_cast(origin, dir, ray_eps) {
            if dot3(hit.normal, tri.normal) < -0.75 && hit.dist >= min_valid_wall {
                wall_thicknesses.push(hit.dist + ray_eps);
            }
        }
    }

    let t_vol = (2.0 * surface.volume_m3 / surface.total_surface_area_m2).max(1e-9);
    let t_wall = if !wall_thicknesses.is_empty() {
        wall_thicknesses.sort_by(|a, b| a.total_cmp(b));
        // 5th-percentile robustly captures thinnest walls/fins while ignoring tiny corner artifacts.
        let idx = wall_thicknesses.len() / 20;
        wall_thicknesses[idx]
    } else {
        t_vol
    };

    // Use 0.58 * t_wall so thin walls subdivide into >= 2 edge segments across thickness
    // while keeping equilateral-like 2-layer aspect ratio (ideal 2-layer ratio ~= 0.61 * t).
    let h_wall = 0.58 * t_wall;
    let h_bulk = (6.0 * surface.volume_m3 / surface.total_surface_area_m2) / 2.4;
    let mut h = h_wall.min(h_bulk).max(1e-9);

    if cfg.max_cells > 0 {
        let target_cells = (cfg.max_cells as f64 * 0.45).max(64.0);
        let min_h_for_budget = (6.0 * surface.volume_m3 / target_cells).cbrt() * 1.1;
        h = h.max(min_h_for_budget);
    }
    Ok(h)
}

/// Normal-aware, patch-aware, corner-preserving surface vertex conditioning (Hazard 2 fix).
/// Prevents opposite sides of thin walls, distinct patches, sharp corners, and circular
/// bolt-hole rims from collapsing together.
fn collect_conditioned_surface_points_fea(
    sub: &BoundSurface,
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

    // Sharp corners are preserved verbatim; curved creases / bolt-hole rims keep tight
    // separation so circular profiles never decimate; collinear straight creases and smooth
    // face interiors clean up sub-h CSG micro-segments without crossing patches or opposite walls.
    let corner_sep = (1e-6 * diag).max(1e-12);
    let curved_crease_sep = (0.08 * target_h).max(1e-7 * diag);
    let straight_crease_sep = (0.50 * target_h).max(1e-7 * diag);
    let interior_sep = (0.62 * target_h).max(1e-7 * diag);
    let cell_size = interior_sep.max(1e-9);
    let inv_cell = 1.0 / cell_size;

    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let mut points: Vec<[f64; 3]> = Vec::with_capacity(n_raw);
    let mut kept_patches: Vec<BTreeSet<usize>> = Vec::with_capacity(n_raw);
    let mut kept_normals: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n_raw);
    let mut kept_tiers: Vec<u8> = Vec::with_capacity(n_raw);
    let mut old_to_new: Vec<usize> = vec![0; n_raw];

    let normals_match_tol = |a: &[[f64; 3]], b: &[[f64; 3]], cos_tol: f64| -> bool {
        if a.is_empty() || b.is_empty() {
            return true;
        }
        a.iter().all(|&na| b.iter().any(|&nb| dot3(na, nb) > cos_tol))
            && b.iter().all(|&nb| a.iter().any(|&na| dot3(na, nb) > cos_tol))
    };

    for vi in order {
        let v = sub.mesh.verts[vi];
        let pt = [v.x, v.y, v.z];
        let v_tier = tier[vi];
        let search_sep = match v_tier {
            0 => corner_sep,
            1 => straight_crease_sep,
            _ => interior_sep,
        };
        let search_sep_sq = search_sep * search_sep;
        let key = quantize(pt, inv_cell);
        let mut nearest: Option<(f64, usize)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(key.0 + dx, key.1 + dy, key.2 + dz)) {
                        for &cand in bucket {
                            let d2 = dist_sq3(points[cand], pt);
                            if d2 >= search_sep_sq {
                                continue;
                            }
                            let c_tier = kept_tiers[cand];
                            if c_tier > v_tier {
                                continue;
                            }
                            let allowed = match (v_tier, c_tier) {
                                (0, 0) => d2 < corner_sep * corner_sep,
                                (1, 0) => {
                                    // Crease vertex very close to a sharp corner sharing its patches & normals.
                                    raw_patches[vi].is_subset(&kept_patches[cand])
                                        && raw_normals[vi].iter().all(|&na| {
                                            kept_normals[cand]
                                                .iter()
                                                .any(|&nb| dot3(na, nb) > 0.99)
                                        })
                                        && d2 < straight_crease_sep * straight_crease_sep
                                }
                                (1, 1) => {
                                    if kept_patches[cand] != raw_patches[vi] {
                                        false
                                    } else if normals_match_tol(
                                        &raw_normals[vi],
                                        &kept_normals[cand],
                                        0.995,
                                    ) {
                                        // Same straight crease (identical normal planes).
                                        d2 < straight_crease_sep * straight_crease_sep
                                    } else if normals_match_tol(
                                        &raw_normals[vi],
                                        &kept_normals[cand],
                                        0.85,
                                    ) {
                                        // Curved bore/fillet rim: keep tight separation to preserve curvature.
                                        d2 < curved_crease_sep * curved_crease_sep
                                    } else {
                                        false
                                    }
                                }
                                (2, 0) | (2, 1) => {
                                    // Smooth face interior snapping onto a fixed corner/crease/bore rim
                                    // lying on the SAME patch and SAME planar face normal (never opposite wall).
                                    raw_patches[vi].is_subset(&kept_patches[cand])
                                        && raw_normals[vi].iter().all(|&na| {
                                            kept_normals[cand]
                                                .iter()
                                                .any(|&nb| dot3(na, nb) > 0.92)
                                        })
                                        && d2 < (0.48 * target_h).max(curved_crease_sep).powi(2)
                                }
                                (2, 2) => {
                                    kept_patches[cand] == raw_patches[vi]
                                        && normals_match_tol(
                                            &raw_normals[vi],
                                            &kept_normals[cand],
                                            0.90,
                                        )
                                        && d2 < interior_sep * interior_sep
                                }
                                _ => false,
                            };
                            if allowed && nearest.is_none_or(|(best_d2, _)| d2 < best_d2) {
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
            kept_patches.push(raw_patches[vi].clone());
            kept_normals.push(raw_normals[vi].clone());
            kept_tiers.push(v_tier);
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

/// Sparse-AABB block-culled BCC + thin-wall midplane interior seeding (Hazard 3 fix).
/// Never bails out on sparse L-bracket or heatsink AABBs, and populates midplanes of
/// resolved thin walls (`0.85 * target_h <= t_local <= 2.4 * target_h`) so every resolved
/// thin wall spans >= 2 tetrahedral layers.
#[expect(
    clippy::too_many_arguments,
    reason = "interior seeding requires surface geometry, domain bounds, target spacing, and cell budget"
)]
fn seed_interior_points_fea(
    sub: &BoundSurface,
    surf: &SurfaceIndex,
    bmin: [f64; 3],
    bmax: [f64; 3],
    diag: f64,
    target_h: f64,
    max_cells: usize,
    points: &mut Vec<[f64; 3]>,
) {
    let max_interior = (max_cells / 4).clamp(512, 40_000);
    let initial_pts = points.len();

    let cell_size = (target_h * 0.55).max(1e-9);
    let inv_cell = 1.0 / cell_size;
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(points.len() * 2);
    for (i, &p) in points.iter().enumerate() {
        grid.entry(quantize(p, inv_cell)).or_default().push(i);
    }

    let is_too_close = |cand: [f64; 3], min_sep_sq: f64, pts: &[[f64; 3]], g: &HashMap<(i64, i64, i64), Vec<usize>>| -> bool {
        let key = quantize(cand, inv_cell);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = g.get(&(key.0 + dx, key.1 + dy, key.2 + dz)) {
                        for &idx in bucket {
                            if dist_sq3(pts[idx], cand) < min_sep_sq {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    };

    // Pass A: seed exact midplane interior nodes inside thin walls resolved by target_h.
    let ray_eps = 1e-6 * diag;
    let min_wall = 0.85 * target_h;
    let max_wall = 2.4 * target_h;

    for (fi, f) in sub.mesh.faces.iter().enumerate() {
        if points.len() - initial_pts >= max_interior {
            break;
        }
        if f.verts.len() != 3 {
            continue;
        }
        let va = sub.mesh.verts[f.verts[0]];
        let vb = sub.mesh.verts[f.verts[1]];
        let vc = sub.mesh.verts[f.verts[2]];
        let a = [va.x, va.y, va.z];
        let b = [vb.x, vb.y, vb.z];
        let c = [vc.x, vc.y, vc.z];
        let fn_v = sub.mesh.face_normal(fi);
        let n = [fn_v.x, fn_v.y, fn_v.z];
        let dir = scale3(n, -1.0);
        let cent = scale3(add3(add3(a, b), c), 1.0 / 3.0);
        let origin = add3(cent, scale3(dir, ray_eps));

        if let Some(hit) = surf.ray_cast(origin, dir, ray_eps) {
            if dot3(hit.normal, n) < -0.75 {
                let t_local = hit.dist + ray_eps;
                if t_local >= min_wall && t_local <= max_wall {
                    let mid = add3(cent, scale3(dir, 0.5 * t_local));
                    let wall_clear = (0.20 * t_local).min(0.24 * target_h);
                    let mid_sep = (0.50 * target_h).min(0.45 * t_local);
                    if !is_too_close(mid, mid_sep * mid_sep, points, &grid)
                        && surf.winding_number(mid) > 0.5
                        && surf.min_distance(mid) >= wall_clear
                    {
                        let idx = points.len();
                        points.push(mid);
                        grid.entry(quantize(mid, inv_cell)).or_default().push(idx);
                    }
                }
            }
        }
    }

    // Pass B: coarse-block-culled BCC lattice seeding (immune to sparse AABB bounding boxes).
    let spacing = target_h * 0.88;
    let clearance = target_h * 0.24;
    let bcc_sep_sq = (target_h * 0.48).powi(2);
    let jitter_amp = target_h * 0.02;

    let nx = ((bmax[0] - bmin[0]) / spacing).floor().max(0.0) as usize;
    let ny = ((bmax[1] - bmin[1]) / spacing).floor().max(0.0) as usize;
    let nz = ((bmax[2] - bmin[2]) / spacing).floor().max(0.0) as usize;

    let block = 8usize;
    let bx_cnt = (nx / block) + 1;
    let by_cnt = (ny / block) + 1;
    let bz_cnt = (nz / block) + 1;
    // Safety guard only on extreme coarse-block counts (> 250k coarse blocks = > 128M cells).
    if bx_cnt.saturating_mul(by_cnt).saturating_mul(bz_cnt) > 250_000 {
        return;
    }

    let block_half_diag = 0.5 * (block as f64 + 1.5) * spacing * 3.0_f64.sqrt();

    let mut hash_state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_jitter = || -> f64 {
        hash_state = hash_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((hash_state >> 11) as f64) / ((1u64 << 53) as f64);
        (2.0 * u - 1.0) * jitter_amp
    };

    for bk in 0..bz_cnt {
        let k0 = bk * block;
        let k1 = (k0 + block - 1).min(nz);
        let cz = bmin[2] + (0.5 * ((k0 + k1) as f64) + 0.75) * spacing;
        for bj in 0..by_cnt {
            let j0 = bj * block;
            let j1 = (j0 + block - 1).min(ny);
            let cy = bmin[1] + (0.5 * ((j0 + j1) as f64) + 0.75) * spacing;
            for bi in 0..bx_cnt {
                if points.len() - initial_pts >= max_interior {
                    return;
                }
                let i0 = bi * block;
                let i1 = (i0 + block - 1).min(nx);
                let cx = bmin[0] + (0.5 * ((i0 + i1) as f64) + 0.75) * spacing;
                let block_center = [cx, cy, cz];
                // Entire 8x8x8 block lies strictly outside the solid -> skip 512 points in O(log N).
                if surf.winding_number(block_center) <= 0.5
                    && surf.min_distance(block_center) > block_half_diag
                {
                    continue;
                }

                for lattice in 0..2 {
                    let off = if lattice == 0 { 0.5 } else { 1.0 };
                    for k in k0..=k1 {
                        let z = bmin[2] + (k as f64 + off) * spacing;
                        if z <= bmin[2] + clearance * 0.5 || z >= bmax[2] - clearance * 0.5 {
                            continue;
                        }
                        for j in j0..=j1 {
                            let y = bmin[1] + (j as f64 + off) * spacing;
                            if y <= bmin[1] + clearance * 0.5 || y >= bmax[1] - clearance * 0.5 {
                                continue;
                            }
                            for i in i0..=i1 {
                                let x = bmin[0] + (i as f64 + off) * spacing;
                                if x <= bmin[0] + clearance * 0.5 || x >= bmax[0] - clearance * 0.5
                                {
                                    continue;
                                }
                                let cand =
                                    [x + next_jitter(), y + next_jitter(), z + next_jitter()];
                                if is_too_close(cand, bcc_sep_sq, points, &grid) {
                                    continue;
                                }
                                if surf.winding_number(cand) > 0.5
                                    && surf.min_distance(cand) >= clearance
                                {
                                    let idx = points.len();
                                    points.push(cand);
                                    grid.entry(quantize(cand, inv_cell)).or_default().push(idx);
                                    if points.len() - initial_pts >= max_interior {
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Quality- and through-thickness-driven Steiner refinement for `TetMeshMode::FeaSolid`.
/// 1. Shatters wall-spanning single-layer tets on walls resolved by `target_h` (`t_local >= 1.15 * target_h`)
///    by inserting exact chord midpoints strictly inside offending tets.
/// 2. Shatters remaining low-quality sliver tetrahedra (`tet_quality_ratio < 0.22`).
#[expect(
    clippy::too_many_arguments,
    reason = "FEA quality and through-thickness Steiner refinement pass reuses Delaunay domain context"
)]
fn refine_low_quality_tets_once(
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
    let min_sep = target_h * 0.38;
    let min_sep_sq = min_sep * min_sep;
    let wall_clear = target_h * 0.30;
    let inv_cell = 1.0 / min_sep.max(1e-9);
    let mut grid: HashMap<(i64, i64, i64), Vec<[f64; 3]>> =
        HashMap::with_capacity(points.len() * 2);
    for &p in points.iter() {
        grid.entry(quantize(p, inv_cell)).or_default().push(p);
    }

    let mut added: Vec<[f64; 3]> = Vec::new();
    let try_insert = |cand: [f64; 3],
                      sep_sq: f64,
                      clear: f64,
                      grid: &mut HashMap<(i64, i64, i64), Vec<[f64; 3]>>,
                      added: &mut Vec<[f64; 3]>|
     -> bool {
        if surf.winding_number(cand) <= 0.5 || surf.min_distance(cand) < clear {
            return false;
        }
        let key = quantize(cand, inv_cell);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(key.0 + dx, key.1 + dy, key.2 + dz)) {
                        for &ex in bucket {
                            if dist_sq3(ex, cand) < sep_sq {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        grid.entry(key).or_default().push(cand);
        added.push(cand);
        true
    };

    // Pass 1: find boundary-to-boundary wall chords spanned by < 2 tets where wall thickness
    // is resolved by `target_h` (t_local >= 1.15 * target_h), and insert chord midpoints.
    let n_tets = kept_tets.len();
    let mut face_owner: HashMap<[usize; 3], (usize, usize)> = HashMap::with_capacity(n_tets * 2);
    let mut adj: Vec<[Option<usize>; 4]> = vec![[None; 4]; n_tets];
    for (ti, &tet) in kept_tets.iter().enumerate() {
        for (fk, f) in TET_OUTWARD_FACES.iter().enumerate() {
            let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
            if let Some((other_t, other_fk)) = face_owner.remove(&key) {
                adj[ti][fk] = Some(other_t);
                adj[other_t][other_fk] = Some(ti);
            } else {
                face_owner.insert(key, (ti, fk));
            }
        }
    }
    let mut bfaces: Vec<(usize, usize, [usize; 3])> = Vec::new();
    for (ti, &tet) in kept_tets.iter().enumerate() {
        for (fk, f) in TET_OUTWARD_FACES.iter().enumerate() {
            if adj[ti][fk].is_none() {
                bfaces.push((ti, fk, [tet[f[0]], tet[f[1]], tet[f[2]]]));
            }
        }
    }
    let min_resolved_wall = 1.15 * target_h;
    for (ti, fk, tri) in bfaces {
        if added.len() >= 384 {
            break;
        }
        let a = points[tri[0]];
        let b = points[tri[1]];
        let c = points[tri[2]];
        let raw_n = cross3(sub3(b, a), sub3(c, a));
        let n_len = norm3(raw_n);
        if n_len <= 1e-18 {
            continue;
        }
        let n_out = scale3(raw_n, 1.0 / n_len);
        let dir = scale3(n_out, -1.0);
        let origin = add3(add3(scale3(a, 0.37), scale3(b, 0.33)), scale3(c, 0.30));
        if let Some((t_total, elems)) =
            walk_tet_chord(points, kept_tets, &adj, ti, fk, origin, dir, n_out)
        {
            if elems < 2 && t_total >= min_resolved_wall {
                let mid = add3(origin, scale3(dir, 0.5 * t_total));
                let local_clear = (0.22 * t_total).min(wall_clear);
                let local_sep_sq = (0.38 * target_h).min(0.40 * t_total).powi(2);
                try_insert(mid, local_sep_sq, local_clear, &mut grid, &mut added);
            }
        }
    }

    // Pass 2: shatter remaining low-quality sliver tetrahedra (q < 0.22).
    let mut bad_tets: Vec<(f64, usize)> = Vec::new();
    for (ti, &tet) in kept_tets.iter().enumerate() {
        let q = tet_quality_ratio(points, tet);
        if q < 0.22 {
            bad_tets.push((q, ti));
        }
    }
    bad_tets.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    for (_, ti) in bad_tets {
        if added.len() >= 512 {
            break;
        }
        let tet = kept_tets[ti];
        let c = scale3(
            add3(
                add3(points[tet[0]], points[tet[1]]),
                add3(points[tet[2]], points[tet[3]]),
            ),
            0.25,
        );
        if try_insert(c, min_sep_sq, wall_clear, &mut grid, &mut added) {
            continue;
        }
        // If sliver centroid lies close to a boundary face, push into the neighbor tet centroid.
        for nb in adj[ti].into_iter().flatten() {
            let nt = kept_tets[nb];
            let nc = scale3(
                add3(
                    add3(points[nt[0]], points[nt[1]]),
                    add3(points[nt[2]], points[nt[3]]),
                ),
                0.25,
            );
            let cand = scale3(add3(c, nc), 0.5);
            if try_insert(cand, min_sep_sq, wall_clear, &mut grid, &mut added) {
                break;
            }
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

/// Quality-maximizing 3-to-2 and 2-to-3 bistellar topological flips on strictly interior
/// edges/faces for `TetMeshMode::FeaSolid` (preserves 100% of boundary faces and vertices).
fn flip_low_quality_tets(points: &[[f64; 3]], tets: &mut Vec<[usize; 4]>, vol_eps: f64) {
    let q_trigger = 0.42;

    for _pass in 0..3 {
        let mut flipped_any = false;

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

        // Pass A: 3-to-2 flips around strictly interior 3-tet edges.
        for (&(d, e), inc) in &edge_tets {
            if inc.len() != 3 || inc.iter().any(|&ti| dead[ti]) {
                continue;
            }
            let old_min_q = inc
                .iter()
                .map(|&ti| tet_quality_ratio(points, tets[ti]))
                .fold(f64::INFINITY, f64::min);
            if old_min_q >= q_trigger {
                continue;
            }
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
            let f_ab = face_tets.get(&sorted3(d, e, a)).map_or(0, Vec::len);
            let f_bc = face_tets.get(&sorted3(d, e, b)).map_or(0, Vec::len);
            let f_ca = face_tets.get(&sorted3(d, e, c)).map_or(0, Vec::len);
            if f_ab != 2 || f_bc != 2 || f_ca != 2 {
                continue;
            }
            if face_tets.contains_key(&sorted3(a, b, c)) {
                continue;
            }
            let Some(nt0) = orient_tet_positive(points, [a, b, c, d], vol_eps) else {
                continue;
            };
            let Some(nt1) = orient_tet_positive(points, [a, b, c, e], vol_eps) else {
                continue;
            };
            let o_d = orient3d(points[a], points[b], points[c], points[d]);
            let o_e = orient3d(points[a], points[b], points[c], points[e]);
            if o_d * o_e >= 0.0 {
                continue;
            }

            let new_min_q = tet_quality_ratio(points, nt0).min(tet_quality_ratio(points, nt1));
            if new_min_q > old_min_q + 1e-3 {
                for &ti in inc {
                    dead[ti] = true;
                }
                additions.push(nt0);
                additions.push(nt1);
                flipped_any = true;
            }
        }

        // Pass B: 2-to-3 flips across strictly interior faces.
        for (&tri, owners) in &face_tets {
            if owners.len() != 2 {
                continue;
            }
            let t0 = owners[0];
            let t1 = owners[1];
            if dead[t0] || dead[t1] {
                continue;
            }
            let old_min_q =
                tet_quality_ratio(points, tets[t0]).min(tet_quality_ratio(points, tets[t1]));
            if old_min_q >= q_trigger {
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
            let [a, b, c] = if orient3d(points[tri[0]], points[tri[1]], points[tri[2]], points[d])
                > 0.0
            {
                tri
            } else {
                [tri[0], tri[2], tri[1]]
            };
            let o0 = orient3d(points[a], points[b], points[e], points[d]);
            let o1 = orient3d(points[b], points[c], points[e], points[d]);
            let o2 = orient3d(points[c], points[a], points[e], points[d]);
            if o0 <= vol_eps || o1 <= vol_eps || o2 <= vol_eps {
                continue;
            }
            let cand = [[a, b, e, d], [b, c, e, d], [c, a, e, d]];
            let new_min_q = cand
                .iter()
                .map(|&ct| tet_quality_ratio(points, ct))
                .fold(f64::INFINITY, f64::min);
            if new_min_q > old_min_q + 1e-3 {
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

/// Strictly quality-maximizing interior vertex smoothing for `TetMeshMode::FeaSolid`
/// (keeps all boundary vertices 100% fixed and preserves positive `orient3d > vol_eps`).
fn smooth_interior_vertices_fea(points: &mut [[f64; 3]], tets: &[[usize; 4]], vol_eps: f64) {
    let n_pts = points.len();
    let mut face_counts: HashMap<[usize; 3], usize> = HashMap::with_capacity(tets.len() * 2);
    let mut vert_tets: Vec<Vec<usize>> = vec![Vec::new(); n_pts];
    let mut vert_nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_pts];

    for (ti, &tet) in tets.iter().enumerate() {
        for f in TET_OUTWARD_FACES {
            let key = sorted3(tet[f[0]], tet[f[1]], tet[f[2]]);
            *face_counts.entry(key).or_insert(0) += 1;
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

    let mut is_boundary = vec![false; n_pts];
    for (tri, count) in face_counts {
        if count == 1 {
            is_boundary[tri[0]] = true;
            is_boundary[tri[1]] = true;
            is_boundary[tri[2]] = true;
        }
    }

    let local_min_q = |pts: &[[f64; 3]], vtets: &[usize]| -> Option<(f64, f64)> {
        let mut min_q = f64::INFINITY;
        let mut sum_q = 0.0_f64;
        for &ti in vtets {
            let tet = tets[ti];
            if orient3d(pts[tet[0]], pts[tet[1]], pts[tet[2]], pts[tet[3]]) <= vol_eps {
                return None;
            }
            let q = tet_quality_ratio(pts, tet);
            min_q = min_q.min(q);
            sum_q += q;
        }
        Some((min_q, sum_q / (vtets.len().max(1) as f64)))
    };

    for _pass in 0..8 {
        for vi in 0..n_pts {
            if is_boundary[vi] || vert_nbrs[vi].is_empty() {
                continue;
            }
            let Some((old_min, old_mean)) = local_min_q(points, &vert_tets[vi]) else {
                continue;
            };
            let old_p = points[vi];
            let mut avg = [0.0; 3];
            for &nb in &vert_nbrs[vi] {
                avg = add3(avg, points[nb]);
            }
            avg = scale3(avg, 1.0 / (vert_nbrs[vi].len() as f64));

            let mut best_p = old_p;
            let mut best_min = old_min;
            let mut best_mean = old_mean;

            let mut candidates: Vec<[f64; 3]> = vec![
                avg,
                add3(scale3(old_p, 0.5), scale3(avg, 0.5)),
                add3(scale3(old_p, 0.75), scale3(avg, 0.25)),
                add3(scale3(old_p, 0.25), scale3(avg, 0.75)),
            ];
            let step_h = norm3(sub3(avg, old_p)).max(1e-5);
            if best_min < 0.35 {
                for axis in 0..3 {
                    for sign in [-1.0_f64, 1.0_f64] {
                        let mut c = old_p;
                        c[axis] += sign * step_h * 0.4;
                        candidates.push(c);
                    }
                }
            }
            for cand in candidates {
                points[vi] = cand;
                if let Some((new_min, new_mean)) = local_min_q(points, &vert_tets[vi]) {
                    let improves = new_min > best_min + 1e-4
                        || (new_min >= best_min - 1e-5 && new_mean > best_mean + 1e-4);
                    if improves {
                        best_p = cand;
                        best_min = new_min;
                        best_mean = new_mean;
                    }
                }
            }
            points[vi] = best_p;
        }
    }
}
