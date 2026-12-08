//! Structured error types for the `forma-fea` Optional Addon.

use thiserror::Error;

/// Unified error type across `forma-fea` subsystems.
#[derive(Debug, Error)]
pub enum FeaError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("TOML parse error at line {line}: {message}")]
    TomlParse { line: usize, message: String },

    #[error("JSON parse error: {0}")]
    JsonParse(#[from] serde_json::Error),

    #[error("invalid Case Spec: {0}")]
    InvalidCaseSpec(String),

    #[error("geometry evaluation failed: {0}")]
    GeometryEval(String),

    #[error("Boundary Patch binding error: {0}")]
    PatchBinding(String),

    #[error(
        "overlapping Boundary Patch assignment on face {face_index}: matched both '{first_patch}' and '{second_patch}'"
    )]
    PatchOverlap {
        face_index: usize,
        first_patch: String,
        second_patch: String,
    },

    #[error("invalid surface mesh: {0}")]
    InvalidMesh(String),

    #[error("Element Mesh topology/geometry invariant failed: {0}")]
    MeshTopology(String),

    #[error("Element Mesh quality gate failed: {0}")]
    MeshQuality(String),

    #[error("Physics Hook error: {0}")]
    PhysicsHook(String),

    #[error("under-constrained rigid-body mode detected: {0}")]
    UnderConstrained(String),

    #[error("Screening Solver error: {0}")]
    Solver(String),

    #[error("export error: {0}")]
    Export(String),

    #[error("post-processing error: {0}")]
    PostProcess(String),

    #[error("Reference Solver bridge error: {0}")]
    Bridge(String),
}

impl From<forma_cae::CaeError> for FeaError {
    fn from(err: forma_cae::CaeError) -> Self {
        match err {
            forma_cae::CaeError::Io(e) => Self::Io(e),
            forma_cae::CaeError::TomlParse { line, message } => Self::TomlParse { line, message },
            forma_cae::CaeError::JsonParse(e) => Self::JsonParse(e),
            forma_cae::CaeError::InvalidSpec(s) => Self::InvalidCaseSpec(s),
            forma_cae::CaeError::GeometryEval(s) => Self::GeometryEval(s),
            forma_cae::CaeError::PatchBinding(s) => Self::PatchBinding(s),
            forma_cae::CaeError::PatchOverlap {
                face_index,
                first_patch,
                second_patch,
            } => Self::PatchOverlap {
                face_index,
                first_patch,
                second_patch,
            },
            forma_cae::CaeError::InvalidMesh(s) => Self::InvalidMesh(s),
            forma_cae::CaeError::MeshTopology(s) => Self::MeshTopology(s),
            forma_cae::CaeError::Export(s) => Self::Export(s),
            forma_cae::CaeError::Expr(s) => Self::PhysicsHook(s),
            forma_cae::CaeError::Solver(s) => Self::Solver(s),
            forma_cae::CaeError::PostProcess(s) => Self::PostProcess(s),
            forma_cae::CaeError::Bridge(s) => Self::Bridge(s),
        }
    }
}

/// Crate-wide Result alias for `forma-fea`.
pub type Result<T> = std::result::Result<T, FeaError>;
