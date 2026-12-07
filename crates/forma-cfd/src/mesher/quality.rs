//! Deterministic CFD `VolumeMesh` quality auditing, quality-gate enforcement, and
//! Reference Solver fallback bundle generation (multi-solid ASCII STL + OpenFOAM
//! `snappyHexMeshDict` + ANSYS Fluent Meshing `.jou`).

use crate::case_spec::{MeshConfig, PatchKind};
use crate::error::Result;
use crate::mesher::structured::SurfaceIndex;
use crate::patches::BoundGeometry;
use crate::vec3::{add3, dot3, norm3, scale3, sub3};
use crate::volume_mesh::VolumeMesh;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Per-patch area conservation report comparing `VolumeMesh` boundary area against `BoundGeometry`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchAreaReport {
    pub name: String,
    pub kind: PatchKind,
    pub n_faces: usize,
    pub mesh_area_m2: f64,
    pub geometry_area_m2: f64,
    pub area_error_pct: f64,
}

/// Configurable CFD quality-gate thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshQualityGate {
    pub max_non_orthogonality_deg: f64,
    pub max_skewness: f64,
    pub max_patch_area_error_pct: f64,
    pub max_volume_error_pct: f64,
    pub max_cells: usize,
}

impl MeshQualityGate {
    /// Construct a quality gate directly from a `CaseSpec`'s `MeshConfig`.
    pub fn from_config(cfg: &MeshConfig) -> Self {
        Self {
            max_non_orthogonality_deg: cfg.max_non_orthogonality_deg,
            max_skewness: cfg.max_skewness,
            max_patch_area_error_pct: cfg.max_patch_area_error_pct,
            max_volume_error_pct: cfg.max_patch_area_error_pct,
            max_cells: cfg.max_cells,
        }
    }
}

impl Default for MeshQualityGate {
    fn default() -> Self {
        Self::from_config(&MeshConfig::default())
    }
}

/// Deterministic CFD mesh quality report emitted for every generated `VolumeMesh`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshQualityReport {
    pub n_points: usize,
    pub n_cells: usize,
    pub n_internal_faces: usize,
    pub n_boundary_faces: usize,
    pub total_volume_m3: f64,
    pub geometry_volume_m3: f64,
    pub volume_error_pct: f64,
    pub min_cell_volume_m3: f64,
    pub max_cell_volume_m3: f64,
    pub max_cell_divergence_ratio: f64,
    pub mean_non_orthogonality_deg: f64,
    pub max_non_orthogonality_deg: f64,
    pub non_ortho_over_70_count: usize,
    pub mean_skewness: f64,
    pub max_skewness: f64,
    pub patch_reports: Vec<PatchAreaReport>,
    pub max_patch_area_error_pct: f64,
    pub passed_gate: bool,
    pub gate_violations: Vec<String>,
}

/// Ready-to-run external mesher fallback artifacts emitted when the pure-Rust quality gate
/// trips or when the requested strategy cannot mesh the geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FallbackBundle {
    pub stl_filename: String,
    pub stl_bytes: Vec<u8>,
    pub snappy_hex_mesh_dict: String,
    pub fluent_meshing_journal: String,
    pub location_in_mesh: [f64; 3],
    pub reason: String,
}

impl FallbackBundle {
    /// Persist `domain.stl`, `snappyHexMeshDict`, and `mesh_fallback.jou` into `dir`.
    pub fn write_to_dir(&self, dir: &Path) -> Result<Vec<PathBuf>> {
        std::fs::create_dir_all(dir)?;
        let stl_path = dir.join(&self.stl_filename);
        let snappy_path = dir.join("snappyHexMeshDict");
        let jou_path = dir.join("mesh_fallback.jou");

        std::fs::write(&stl_path, &self.stl_bytes)?;
        std::fs::write(&snappy_path, self.snappy_hex_mesh_dict.as_bytes())?;
        std::fs::write(&jou_path, self.fluent_meshing_journal.as_bytes())?;

        Ok(vec![stl_path, snappy_path, jou_path])
    }
}

/// Evaluate CFD quality metrics on a validated `VolumeMesh` against `bound` and `gate`.
pub fn evaluate_mesh_quality(
    mesh: &VolumeMesh,
    bound: &BoundGeometry,
    gate: &MeshQualityGate,
) -> Result<MeshQualityReport> {
    let val = mesh.validate()?;
    let n_internal = mesh.n_internal_faces();
    let n_faces = mesh.faces.len();

    let mut non_ortho_sum = 0.0_f64;
    let mut max_non_ortho_deg = 0.0_f64;
    let mut non_ortho_over_70_count = 0usize;

    let mut skew_sum = 0.0_f64;
    let mut max_skewness = 0.0_f64;

    for fi in 0..n_internal {
        let oc = mesh.owner[fi];
        let nc = mesh.neighbour[fi];
        let co = mesh.cell_centroids[oc];
        let cn = mesh.cell_centroids[nc];
        let cf = mesh.face_centers[fi];
        let sf = mesh.face_area_vectors[fi];
        let area = mesh.face_areas[fi].max(1e-18);
        let n = scale3(sf, 1.0 / area);

        let d = sub3(cn, co);
        let d_len = norm3(d).max(1e-18);
        let proj = dot3(sf, d);
        let cos_theta = (proj / (area * d_len)).clamp(-1.0, 1.0);
        let angle_deg = cos_theta.acos().to_degrees();

        non_ortho_sum += angle_deg;
        max_non_ortho_deg = max_non_ortho_deg.max(angle_deg);
        if angle_deg > 70.0 {
            non_ortho_over_70_count += 1;
        }

        let dn = dot3(d, n).max(1e-18);
        let t = dot3(sub3(cf, co), n) / dn;
        let intersect = add3(co, scale3(d, t));
        let skew = norm3(sub3(cf, intersect)) / (0.5 * d_len);
        skew_sum += skew;
        max_skewness = max_skewness.max(skew);
    }

    for fi in n_internal..n_faces {
        let oc = mesh.owner[fi];
        let co = mesh.cell_centroids[oc];
        let cf = mesh.face_centers[fi];
        let sf = mesh.face_area_vectors[fi];
        let area = mesh.face_areas[fi].max(1e-18);
        let n = scale3(sf, 1.0 / area);

        let d_b = sub3(cf, co);
        let d_b_len = norm3(d_b).max(1e-18);
        let proj_pt = add3(co, scale3(n, dot3(d_b, n)));
        let skew = norm3(sub3(cf, proj_pt)) / d_b_len;
        skew_sum += skew;
        max_skewness = max_skewness.max(skew);
    }

    let mean_non_orthogonality_deg = if n_internal > 0 {
        non_ortho_sum / (n_internal as f64)
    } else {
        0.0
    };
    let mean_skewness = if n_faces > 0 {
        skew_sum / (n_faces as f64)
    } else {
        0.0
    };

    let mut patch_reports = Vec::with_capacity(bound.patches.len());
    let mut max_patch_area_error_pct = 0.0_f64;
    let mut gate_violations: Vec<String> = Vec::new();

    for bp in &bound.patches {
        let (n_pfaces, mesh_area) = match mesh.find_patch(&bp.name) {
            Some((_, mp)) => (mp.n_faces, mp.area),
            None => (0, 0.0),
        };
        let err_pct = 100.0 * (mesh_area - bp.area_m2).abs() / bp.area_m2.max(1e-18);
        max_patch_area_error_pct = max_patch_area_error_pct.max(err_pct);
        if n_pfaces == 0 {
            gate_violations.push(format!(
                "Boundary Patch '{}' received 0 faces in Volume Mesh",
                bp.name
            ));
        }
        patch_reports.push(PatchAreaReport {
            name: bp.name.clone(),
            kind: bp.kind,
            n_faces: n_pfaces,
            mesh_area_m2: mesh_area,
            geometry_area_m2: bp.area_m2,
            area_error_pct: err_pct,
        });
    }

    let volume_error_pct =
        100.0 * (val.total_volume - bound.volume_m3).abs() / bound.volume_m3.max(1e-18);

    if mesh.n_cells > gate.max_cells {
        gate_violations.push(format!(
            "cell count {} exceeds max_cells limit {}",
            mesh.n_cells, gate.max_cells
        ));
    }
    if max_non_ortho_deg > gate.max_non_orthogonality_deg {
        gate_violations.push(format!(
            "max non-orthogonality {max_non_ortho_deg:.2} deg exceeds limit {:.2} deg ({non_ortho_over_70_count} faces > 70 deg)",
            gate.max_non_orthogonality_deg
        ));
    }
    if max_skewness > gate.max_skewness {
        gate_violations.push(format!(
            "max face skewness {max_skewness:.3} exceeds limit {:.3}",
            gate.max_skewness
        ));
    }
    if max_patch_area_error_pct > gate.max_patch_area_error_pct {
        gate_violations.push(format!(
            "max patch area conservation error {max_patch_area_error_pct:.2}% exceeds limit {:.2}%",
            gate.max_patch_area_error_pct
        ));
    }
    if volume_error_pct > gate.max_volume_error_pct {
        gate_violations.push(format!(
            "enclosed volume error {volume_error_pct:.2}% exceeds limit {:.2}%",
            gate.max_volume_error_pct
        ));
    }

    let passed_gate = gate_violations.is_empty();

    Ok(MeshQualityReport {
        n_points: val.n_points,
        n_cells: val.n_cells,
        n_internal_faces: val.n_internal_faces,
        n_boundary_faces: val.n_boundary_faces,
        total_volume_m3: val.total_volume,
        geometry_volume_m3: bound.volume_m3,
        volume_error_pct,
        min_cell_volume_m3: val.min_cell_volume,
        max_cell_volume_m3: val.max_cell_volume,
        max_cell_divergence_ratio: val.max_cell_divergence_ratio,
        mean_non_orthogonality_deg,
        max_non_orthogonality_deg: max_non_ortho_deg,
        non_ortho_over_70_count,
        mean_skewness,
        max_skewness,
        patch_reports,
        max_patch_area_error_pct,
        passed_gate,
        gate_violations,
    })
}

/// Build a ready-to-run multi-solid ASCII STL + OpenFOAM `snappyHexMeshDict` + ANSYS Fluent
/// Meshing `.jou` fallback bundle for `bound`.
pub fn build_fallback_bundle(
    bound: &BoundGeometry,
    cfg: &MeshConfig,
    reason: &str,
) -> Result<FallbackBundle> {
    let stl_filename = "domain.stl".to_string();
    let stl_bytes = bound.export_tagged_stl_bytes()?;
    let location_in_mesh = find_interior_point(bound);

    let bb = bound.mesh.aabb();
    let size = [
        bb.max.x - bb.min.x,
        bb.max.y - bb.min.y,
        bb.max.z - bb.min.z,
    ];
    let min_dim = size[0].min(size[1]).min(size[2]).max(1e-6);
    let target_h = cfg
        .target_edge_length
        .unwrap_or_else(|| (min_dim / 8.0).max(1e-5));

    let patches: Vec<(&str, PatchKind)> = bound
        .patches
        .iter()
        .map(|p| (p.name.as_str(), p.kind))
        .collect();
    let snappy_hex_mesh_dict = crate::export_openfoam::render_snappy_hex_mesh_dict_shared(
        &stl_filename,
        &patches,
        cfg,
        location_in_mesh,
        Some(reason),
    );
    let fluent_meshing_journal =
        render_fluent_meshing_journal(&stl_filename, bound, target_h, reason);

    Ok(FallbackBundle {
        stl_filename,
        stl_bytes,
        snappy_hex_mesh_dict,
        fluent_meshing_journal,
        location_in_mesh,
        reason: reason.to_string(),
    })
}

fn find_interior_point(bound: &BoundGeometry) -> [f64; 3] {
    let surf = SurfaceIndex::from_bound(bound);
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

    // Sample a 7x7x7 interior lattice to locate the deepest interior point even on
    // non-convex bends, manifolds, or T-junctions where the bbox center may lie outside.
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

fn render_fluent_meshing_journal(
    stl_filename: &str,
    bound: &BoundGeometry,
    target_h: f64,
    reason: &str,
) -> String {
    let min_h = (target_h * 0.35).max(1e-6);
    let max_h = (target_h * 1.5).max(min_h * 2.0);
    let mut s = String::with_capacity(1536);
    let _ = writeln!(
        s,
        "; ANSYS Fluent Meshing Watertight Geometry fallback journal"
    );
    let _ = writeln!(s, "; Generated by forma-cfd (SI metres)");
    let _ = writeln!(s, "; Fallback reason: {reason}");
    let _ = writeln!(
        s,
        "/file/set-tui-version \"24.1\""
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.InitializeWorkflow(WorkflowType='Watertight Geometry')\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Import Geometry'].Arguments.set_state({{'FileName': '{stl_filename}', 'LengthUnit': 'm'}})\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Import Geometry'].Execute()\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Generate the Surface Mesh'].Arguments.set_state({{'CFDSurfaceMeshControls': {{'MinSize': {min_h:.6e}, 'MaxSize': {max_h:.6e}, 'GrowthRate': 1.2}}}})\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Generate the Surface Mesh'].Execute()\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Describe Geometry'].Arguments.set_state({{'SetupType': 'The geometry consists of only fluid regions with no voids'}})\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Describe Geometry'].Execute()\")"
    );

    // Map all named Boundary Patch solids to their Fluent boundary condition types in one state update.
    let labels: Vec<String> = bound
        .patches
        .iter()
        .map(|p| format!("'{}'", p.name))
        .collect();
    let types: Vec<String> = bound
        .patches
        .iter()
        .map(|p| {
            let (_, ftype) =
                crate::export_fluent::fluent_bc_for_patch_spec(p.kind, Some(&p.spec), false);
            format!("'{ftype}'")
        })
        .collect();
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Update Boundaries'].Arguments.set_state({{'BoundaryLabelList': [{}], 'BoundaryLabelTypeList': [{}]}})\")",
        labels.join(", "),
        types.join(", ")
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Update Boundaries'].Execute()\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Update Regions'].Execute()\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Add Boundary Layers'].Arguments.set_state({{'AddChild': 'yes', 'NumberOfLayers': 3, 'TransitionRatio': 0.272, 'Rate': 1.2}})\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Add Boundary Layers'].AddChildAndUpdate()\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Generate the Volume Mesh'].Arguments.set_state({{'VolumeFill': 'poly-hexcore', 'VolumeFillControls': {{'HexMaxCellLength': {max_h:.6e}}}}})\")"
    );
    let _ = writeln!(
        s,
        "(%py-exec \"workflow.TaskObject['Generate the Volume Mesh'].Execute()\")"
    );
    let _ = writeln!(s, "/mesh/check-mesh");
    let _ = writeln!(s, "/file/write-mesh \"volume_mesh.msh\" yes");
    let _ = writeln!(s, "/exit yes");
    s
}
