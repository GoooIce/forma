//! forma-cfd: Pure-Rust CFD Optional Addon for Forma.
//!
//! Provides declarative TOML/JSON `CaseSpec` loading, `Forma-Pipe` `BoundaryPatch`
//! binding with multi-solid ASCII STL export, and the canonical face-based
//! `VolumeMesh` IR shared across the Screening Solver and Reference Solver exporters.

pub mod case_spec;
pub mod error;
pub mod patches;
pub mod toml_lite;
pub mod volume_mesh;

pub use case_spec::{
    BoundaryPatchSpec, CaseSpec, ChartFormat, ChartKind, ChartSpec, ExportConfig, FluidSpec,
    GeometrySpec, HookField, HookTarget, LengthUnit, MeshConfig, MeshStrategy, PatchKind,
    PhysicsHookSpec, ScriptDialect, SlicePlane, SolverConfig, ThermalSpec,
};
pub use error::{CfdError, Result};
pub use patches::{
    bind_case_geometry, bind_mesh_patches, parse_face_selector, BoundGeometry, BoundPatch,
    PatchBindingSummary, PatchSummary,
};
pub use volume_mesh::{CellKind, MeshPatch, MeshValidationReport, VolumeMesh};
