//! forma-cfd: Pure-Rust CFD Optional Addon for Forma.
//!
//! Provides declarative TOML/JSON `CaseSpec` loading, `Forma-Pipe` `BoundaryPatch`
//! binding with multi-solid ASCII STL export, and the canonical face-based
//! `VolumeMesh` IR shared across the Screening Solver and Reference Solver exporters.

pub mod case_spec;
pub mod charts;
pub mod error;
pub mod mesher;
pub mod patches;
pub mod physics_hook;
pub mod post;
pub mod slice;
pub mod toml_lite;
pub mod udf_codegen;
pub mod udf_lint;
pub mod volume_mesh;

pub use case_spec::{
    BoundaryPatchSpec, CaseSpec, ChartFormat, ChartKind, ChartSpec, ExportConfig, FluidSpec,
    GeometrySpec, HookField, HookTarget, LengthUnit, MeshConfig, MeshStrategy, PatchKind,
    PhysicsHookSpec, ScriptDialect, SlicePlane, SolverConfig, ThermalSpec,
};
pub use charts::{
    encode_rgba_png, render_comparison_png, render_comparison_svg, render_metric_comparison_png,
    render_metric_comparison_svg, render_residuals_png, render_residuals_svg, ChartOptions,
};
pub use error::{CfdError, Result};
pub use mesher::{
    build_fallback_bundle, detect_canonical_box, detect_canonical_pipe, evaluate_mesh_quality,
    generate_volume_mesh, mesh_structured_duct, mesh_structured_pipe, mesh_unstructured_tet,
    subdivide_long_edges, CanonicalBox, CanonicalPipe, FallbackBundle, MeshOutcome,
    MeshQualityGate, MeshQualityReport, MesherKind, PatchAreaReport,
};
pub use patches::{
    bind_case_geometry, bind_mesh_patches, parse_face_selector, BoundGeometry, BoundPatch,
    PatchBindingSummary, PatchSummary,
};
pub use physics_hook::{
    CompiledExpr, CompiledHook, CompiledHookSet, HookEvalContext, HookVar, HookVariant,
};
pub use post::{
    compare_runs, compare_series, format_comparison_compact, parse_csv_table,
    parse_external_table_file, parse_external_table_str, parse_fluent_out, parse_fluent_xy,
    parse_openfoam_table, ExternalSeries, FieldData, FieldQuantity, MetricDelta, ResidualHistory,
    RunSummary, SeriesDelta, VariantComparison,
};
pub use slice::{
    render_field_slice_png, render_field_slice_svg, render_slice_grid_png, render_slice_grid_svg,
    sample_colormap, sample_field_slice, Colormap, SliceGrid, SliceOptions,
};
pub use udf_codegen::{
    emit_fluent_udf, emit_fluent_udf_pair, emit_openfoam_coded_hooks,
    emit_openfoam_coded_hooks_pair, FluentUdfPair, FluentUdfSymbol, GeneratedFluentUdf,
    GeneratedOpenFoamHook, GeneratedOpenFoamHooks, OpenFoamHookKind, OpenFoamHookPair,
};
pub use udf_lint::{lint_fluent_udf, UdfLintIssue, UdfLintReport, UdfLintSeverity};
pub use volume_mesh::{CellKind, MeshPatch, MeshValidationReport, VolumeMesh};
