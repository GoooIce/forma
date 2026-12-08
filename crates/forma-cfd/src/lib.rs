//! forma-cfd: Pure-Rust CFD Optional Addon for Forma.
//!
//! Provides declarative TOML/JSON `CaseSpec` loading, `Forma-Pipe` `BoundaryPatch`
//! binding with multi-solid ASCII STL export, and the canonical face-based
//! `VolumeMesh` IR shared across the Screening Solver and Reference Solver exporters.

pub mod bridge;
pub mod case_spec;
pub mod charts;
pub mod error;
pub mod export_fluent;
pub mod export_openfoam;
pub mod gci;
pub mod mcp;
pub mod mesher;
pub mod mms;
pub mod patches;
pub mod physics_hook;
pub mod pipeline;
pub mod post;
pub mod presets;
pub mod slice;
pub mod solver;
pub mod spec_doc;
pub mod sweep;
pub mod toml_lite;
pub mod udf_codegen;
pub mod udf_lint;
pub mod vec3;
pub mod volume_mesh;

pub use bridge::{
    execute_verify, is_tool_available, plan_verify, BridgeMode, CommandStep, SshConfig, StepOutput,
    VerifyBackend, VerifyPlan, VerifyRequest, VerifyResult, DEFAULT_FLUENT_EXECUTABLE,
    DEFAULT_FLUENT_JOURNAL, DEFAULT_OPENFOAM_DOCKER_IMAGE, DEFAULT_OPENFOAM_SOLVER,
};
pub use case_spec::{
    BoundaryPatchSpec, CaseSpec, ChartFormat, ChartKind, ChartSpec, ExportConfig, FluidSpec,
    GciConfig, GeometrySpec, HookField, HookTarget, LengthUnit, MeshConfig, MeshStrategy,
    PatchKind, PhysicsHookSpec, ScriptDialect, SlicePlane, SolverConfig, SweepConfig, ThermalSpec,
};
pub use charts::{
    encode_rgba_png, render_comparison_png, render_comparison_svg, render_metric_comparison_png,
    render_metric_comparison_svg, render_residuals_png, render_residuals_svg, render_sweep_png,
    render_sweep_svg, ChartOptions,
};
pub use error::{CfdError, Result};
pub use export_fluent::{
    export_fluent_bundle, export_fluent_msh_string, export_fluent_msh_string_with_spec,
    validate_fluent_msh, FluentBundle, FluentMshSummary, FluentZoneSummary,
};
pub use export_openfoam::{
    export_openfoam_case, validate_openfoam_case, OpenFoamCase, OpenFoamCaseSummary,
    OpenFoamPatchSummary,
};
pub use gci::{
    compute_roache_gci, compute_roache_gci_named, run_gci, GciLevelSummary, GciMetric, GciOptions,
    GciReport, GciStatus, ROACHE_SAFETY_FACTOR,
};
pub use mesher::{
    build_fallback_bundle, detect_canonical_box, detect_canonical_pipe, evaluate_mesh_quality,
    generate_volume_mesh, mesh_structured_duct, mesh_structured_pipe, mesh_unstructured_tet,
    subdivide_long_edges, CanonicalBox, CanonicalPipe, FallbackBundle, MeshOutcome,
    MeshQualityGate, MeshQualityReport, MesherKind, PatchAreaReport,
};
pub use mms::{
    compute_field_errors, compute_nusselt_constant_flux, compute_nusselt_constant_temp,
    compute_nusselt_lmtd, observed_order, ExactScalarField, MmsErrorNorms, PolynomialField,
    SinCosThermalField, NU_CIRCULAR_PIPE_CONST_FLUX, NU_CIRCULAR_PIPE_CONST_TEMP,
    NU_PARALLEL_PLATES_CONST_FLUX, NU_PARALLEL_PLATES_CONST_TEMP,
};
pub use patches::{
    bind_case_geometry, bind_mesh_patches, parse_face_selector, BoundGeometry, BoundPatch,
    PatchBindingSummary, PatchSummary,
};
pub use physics_hook::{
    CompiledExpr, CompiledHook, CompiledHookSet, HookEvalContext, HookVar, HookVariant,
};
pub use pipeline::{
    compare_inputs, export_case, inspect_case, run_case, ArtifactKind, ArtifactRecord, CompareMode,
    CompareOptions, CompareReport, CompareSource, ExportOptions, ExportReport, ExportTarget,
    ExternalSeriesSummary, InspectOptions, InspectReport, MeshReportStatus, MeshReportSummary,
    PipelineReport, PipelineStatus, RunOptions, UdfLintStatus,
};
pub use post::{
    compare_runs, compare_series, format_comparison_compact, parse_csv_table,
    parse_external_table_file, parse_external_table_str, parse_fluent_out, parse_fluent_xy,
    parse_openfoam_table, ExternalSeries, FieldData, FieldQuantity, MetricDelta, ResidualHistory,
    RunSummary, SeriesDelta, VariantComparison,
};
pub use presets::{
    expand_profile_shorthand, fluid_preset, fluid_preset_names, list_fluid_presets,
    ExpandedProfile, FluidPreset, ParabolicHint,
};
pub use slice::{
    render_field_slice_png, render_field_slice_svg, render_slice_grid_png, render_slice_grid_svg,
    sample_colormap, sample_field_slice, Colormap, SliceGrid, SliceOptions,
};
pub use solver::{
    solve_both_variants, solve_screening, PatchFlowStats, SolveOutput, SolvePairOutput,
};
pub use spec_doc::SPEC_CFD;
pub use sweep::{
    run_sweep, SweepOptions, SweepParamTarget, SweepPointResult, SweepRankings, SweepReport,
};
pub use udf_codegen::{
    emit_fluent_udf, emit_fluent_udf_pair, emit_openfoam_coded_hooks,
    emit_openfoam_coded_hooks_pair, emit_openfoam_coded_hooks_pair_with_fluid,
    emit_openfoam_coded_hooks_with_fluid, FluentUdfPair, FluentUdfSymbol, GeneratedFluentUdf,
    GeneratedOpenFoamHook, GeneratedOpenFoamHooks, OpenFoamFluidProps, OpenFoamHookKind,
    OpenFoamHookPair,
};
pub use udf_lint::{lint_fluent_udf, UdfLintIssue, UdfLintReport, UdfLintSeverity};
pub use volume_mesh::{CellKind, MeshPatch, MeshValidationReport, VolumeMesh};

/// Sanitize a case, chart, or material name into a portable ASCII filename/identifier slug.
pub(crate) fn sanitize_slug(name: &str) -> String {
    let mut slug = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            slug.push(ch);
        } else {
            slug.push('_');
        }
    }
    if slug.is_empty() {
        "cfd_case".to_string()
    } else {
        slug
    }
}
