//! Structured error types for the `forma-cfd` Optional Addon.

use thiserror::Error;

/// Unified error type across `forma-cfd` subsystems.
#[derive(Debug, Error)]
pub enum CfdError {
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

    #[error("Volume Mesh topology/geometry invariant failed: {0}")]
    MeshTopology(String),

    #[error("export error: {0}")]
    Export(String),

    #[error("Physics Hook error: {0}")]
    PhysicsHook(String),

    #[error("Screening Solver error: {0}")]
    Solver(String),

    #[error("post-processing error: {0}")]
    PostProcess(String),

    #[error("Reference Solver bridge error: {0}")]
    Bridge(String),
}

impl From<forma_cae::CaeError> for CfdError {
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

/// Crate-wide Result alias.
pub type Result<T> = std::result::Result<T, CfdError>;
