//! Pure-Rust volume meshing, surface long-edge pre-subdivision, and CFD mesh quality gate.

pub mod quality;
pub mod structured;
pub mod subdivide;
pub mod tet;

use crate::case_spec::{MeshConfig, MeshStrategy};
use crate::error::{CfdError, Result};
use crate::patches::BoundGeometry;
use crate::volume_mesh::VolumeMesh;
use serde::{Deserialize, Serialize};

pub use quality::{
    build_fallback_bundle, evaluate_mesh_quality, FallbackBundle, MeshQualityGate,
    MeshQualityReport, PatchAreaReport,
};
pub use structured::{
    detect_canonical_box, detect_canonical_pipe, mesh_structured_duct, mesh_structured_pipe,
    CanonicalBox, CanonicalPipe,
};
pub use subdivide::subdivide_long_edges;
pub use tet::mesh_unstructured_tet;

/// Concrete mesher selected by `generate_volume_mesh`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MesherKind {
    StructuredDuct,
    StructuredPipeOGrid,
    UnstructuredTet,
}

/// Result of `generate_volume_mesh`: either a quality-gated canonical `VolumeMesh` ready
/// for the Screening Solver & Reference Solver exporters, or a Reference Solver fallback bundle.
#[derive(Debug, Clone)]
pub enum MeshOutcome {
    Ready {
        mesh: VolumeMesh,
        quality: MeshQualityReport,
        mesher_kind: MesherKind,
    },
    Fallback {
        quality: Option<MeshQualityReport>,
        reason: String,
        bundle: FallbackBundle,
    },
}

/// Unified volume meshing entrypoint with canonical geometry auto-detection and deterministic
/// CFD quality-gate enforcement.
pub fn generate_volume_mesh(bound: &BoundGeometry, cfg: &MeshConfig) -> Result<MeshOutcome> {
    validate_mesh_config(cfg)?;

    let (mesher_kind, mesh_res) = match cfg.strategy {
        MeshStrategy::Structured => {
            if detect_canonical_box(bound).is_some() {
                (MesherKind::StructuredDuct, mesh_structured_duct(bound, cfg))
            } else if detect_canonical_pipe(bound).is_some() {
                (
                    MesherKind::StructuredPipeOGrid,
                    mesh_structured_pipe(bound, cfg),
                )
            } else {
                let reason = "structured meshing requested, but geometry is neither a canonical axis-aligned box duct nor a circular straight pipe".to_string();
                let bundle = build_fallback_bundle(bound, cfg, &reason)?;
                return Ok(MeshOutcome::Fallback {
                    quality: None,
                    reason,
                    bundle,
                });
            }
        }
        MeshStrategy::Tet => (MesherKind::UnstructuredTet, mesh_unstructured_tet(bound, cfg)),
        MeshStrategy::Auto => {
            if detect_canonical_box(bound).is_some() {
                (MesherKind::StructuredDuct, mesh_structured_duct(bound, cfg))
            } else if detect_canonical_pipe(bound).is_some() {
                (
                    MesherKind::StructuredPipeOGrid,
                    mesh_structured_pipe(bound, cfg),
                )
            } else {
                (MesherKind::UnstructuredTet, mesh_unstructured_tet(bound, cfg))
            }
        }
    };

    let mesh = match mesh_res {
        Ok(m) => m,
        Err(CfdError::InvalidCaseSpec(msg)) => return Err(CfdError::InvalidCaseSpec(msg)),
        Err(err) => {
            let reason = format!("pure-Rust mesher ({mesher_kind:?}) failed: {err}");
            let bundle = build_fallback_bundle(bound, cfg, &reason)?;
            return Ok(MeshOutcome::Fallback {
                quality: None,
                reason,
                bundle,
            });
        }
    };

    let gate = MeshQualityGate::from_config(cfg);
    let quality = evaluate_mesh_quality(&mesh, bound, &gate)?;
    if quality.passed_gate {
        Ok(MeshOutcome::Ready {
            mesh,
            quality,
            mesher_kind,
        })
    } else {
        let reason = quality.gate_violations.join("; ");
        let bundle = build_fallback_bundle(bound, cfg, &reason)?;
        Ok(MeshOutcome::Fallback {
            quality: Some(quality),
            reason,
            bundle,
        })
    }
}

fn validate_mesh_config(cfg: &MeshConfig) -> Result<()> {
    if let Some(h) = cfg.target_edge_length {
        if !h.is_finite() || h <= 0.0 {
            return Err(CfdError::InvalidCaseSpec(format!(
                "mesh.target_edge_length must be finite and > 0, got {h}"
            )));
        }
    }
    if let Some([nx, ny, nz]) = cfg.divisions {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(CfdError::InvalidCaseSpec(format!(
                "mesh.divisions must all be >= 1, got [{nx}, {ny}, {nz}]"
            )));
        }
    }
    if cfg.max_cells == 0 {
        return Err(CfdError::InvalidCaseSpec(
            "mesh.max_cells must be >= 1".into(),
        ));
    }
    if !cfg.max_non_orthogonality_deg.is_finite()
        || cfg.max_non_orthogonality_deg <= 0.0
        || cfg.max_non_orthogonality_deg >= 90.0
    {
        return Err(CfdError::InvalidCaseSpec(format!(
            "mesh.max_non_orthogonality_deg must be in (0, 90), got {}",
            cfg.max_non_orthogonality_deg
        )));
    }
    if !cfg.max_skewness.is_finite() || cfg.max_skewness <= 0.0 {
        return Err(CfdError::InvalidCaseSpec(format!(
            "mesh.max_skewness must be finite and > 0, got {}",
            cfg.max_skewness
        )));
    }
    if !cfg.max_patch_area_error_pct.is_finite() || cfg.max_patch_area_error_pct <= 0.0 {
        return Err(CfdError::InvalidCaseSpec(format!(
            "mesh.max_patch_area_error_pct must be finite and > 0, got {}",
            cfg.max_patch_area_error_pct
        )));
    }
    Ok(())
}
