//! Structured domain-neutral error types shared across Forma CAE physics addons.

use thiserror::Error;

/// Unified error type across shared `forma-cae` subsystems.
#[derive(Debug, Error)]
pub enum CaeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("TOML parse error at line {line}: {message}")]
    TomlParse { line: usize, message: String },

    #[error("JSON parse error: {0}")]
    JsonParse(#[from] serde_json::Error),

    #[error("invalid specification: {0}")]
    InvalidSpec(String),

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

    #[error("mesh topology/geometry invariant failed: {0}")]
    MeshTopology(String),

    #[error("export error: {0}")]
    Export(String),

    #[error("expression error: {0}")]
    Expr(String),

    #[error("solver error: {0}")]
    Solver(String),

    #[error("post-processing error: {0}")]
    PostProcess(String),

    #[error("Reference Solver bridge error: {0}")]
    Bridge(String),
}

/// Crate-wide Result alias for `forma-cae`.
pub type Result<T> = std::result::Result<T, CaeError>;
