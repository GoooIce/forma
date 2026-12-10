//! forma-fea: Opt-in pure-Rust structural & solid-thermal FEA Optional Addon for Forma.
//!
//! Strictly excluded from workspace `default-members` with zero added external Cargo
//! dependencies so core `forma`, `forma-mcp`, and `WASM Distribution` builds remain untouched.

pub mod bridge;
pub mod case_spec;
pub mod compare;
pub mod element_mesh;
pub mod error;
pub mod export_calculix;
pub mod gci;
pub mod handoff;
pub mod linear_solver;
pub mod lint_inp;
pub mod mcp;
pub mod patches;
pub mod pipeline;
pub mod presets;
pub mod solver;
pub mod spec_doc;
pub mod sweep;
pub mod viz;

pub use bridge::{
    execute_calculix_verify, is_tool_available, plan_calculix_verify, BridgeMode, CommandStep,
    FeaVerifyPlan, FeaVerifyRequest, FeaVerifyResult, SshConfig, StepOutput,
    DEFAULT_CALCULIX_DOCKER_IMAGE, DEFAULT_CALCULIX_EXECUTABLE,
};
pub use compare::{
    compare_fea_files, compare_fea_runs, load_fea_metrics_file, parse_calculix_dat,
    parse_calculix_dat_file, parse_calculix_frd, parse_calculix_frd_file, percentile_of,
    render_compare_png, render_compare_svg, von_mises_stress, CalculixResult, FeaCompareReport,
    FeaCompareTolerance, FeaMetricDelta, FeaMetricStatus, FeaRunMetrics, NodeFieldDelta,
    PatchMetricDelta,
};
pub use export_calculix::{
    export_calculix_bundle, export_calculix_inp, CalculixBundle, CalculixExport,
    CalculixExportSummary,
};
pub use gci::{
    compute_roache_gci, compute_roache_gci_named, parse_gci_target, run_fea_gci,
    run_fea_gci_on_surface, FeaGciLevelSummary, FeaGciOptions, FeaGciReport, GciMetric, GciStatus,
    SingularityWarning, MIN_GCI_REFINEMENT_RATIO, ROACHE_SAFETY_FACTOR,
};
pub use handoff::{
    load_print_handoff, map_print_material_id, parse_handoff_print_axis,
    unsupported_print_material_error, validate_print_handoff_info, verify_handoff_mesh_extent,
    PrintHandoffInfo, ResolvedPrintHandoff, PRINT_HANDOFF_SCHEMA_V1, PRINT_HANDOFF_UNITS_MM,
};
pub use lint_inp::{
    lint_calculix_inp, lint_calculix_inp_file, InpDeckSummary, InpLintIssue, InpLintReport,
    InpLintSeverity,
};

pub use case_spec::{
    celsius_to_kelvin, kelvin_to_celsius, meters_to_mm, pa_to_mpa, AnalysisMode, BodyLoadSpec,
    BoundaryPatchSpec, CaseSpec, ChartFormat, ChartKind, ChartSpec, CompiledScalar, CompiledVec3,
    DisplayConventions, ElementOrder, ExportConfig, FeaHookField, GciConfig, GciTarget,
    GeometrySpec, LengthUnit, LinearSolverMode, LoadCaseSpec, MaterialSpec, MechanicalBc,
    MeshConfig, MeshStrategy, PhysicsHookSpec, ScalarExpr, ScriptDialect, SlicePlane, SolverConfig,
    SweepConfig, SweepValue, ThermalBc, ThermalConfig, Vec3Expr, ENGINEERING_DISPLAY_UNITS,
    SI_DISPLAY_UNITS,
};
pub use element_mesh::{
    build_fallback_bundle, build_structured_box_hex, build_structured_cylinder_hex,
    c3d10_jacobian_det, c3d10_shape_and_derivs, c3d20_jacobian_det, c3d20_shape_and_derivs,
    c3d4_jacobian_det, c3d4_shape_derivs, c3d8_jacobian_det, c3d8_shape_and_derivs,
    detect_canonical_box, detect_canonical_cylinder, element_jacobian_stats,
    evaluate_element_quality, facet_area_normal_centroid, generate_element_mesh,
    promote_raw_tets_to_c3d10, raw_tets_to_c3d4, CanonicalBox, CanonicalCylinder, ElementKind,
    ElementMesh, ElementPatchAreaReport, ElementQualityReport, FacetKind, FallbackBundle,
    MeshOutcome, MeshPatchGroup, SurfaceFacet, C3D10_EDGE_CORNERS, C3D10_NODE_NAT,
    C3D10_OUTWARD_FACES, C3D20_EDGE_CORNERS, C3D20_OUTWARD_FACES, C3D4_OUTWARD_FACES,
    C3D8_OUTWARD_FACES, GAUSS_1D_2, GAUSS_1D_3, HEX_CORNER_NAT, TET_GAUSS_4, TRI_GAUSS_3,
};
pub use error::{FeaError, Result};
pub use patches::{
    bind_case_surface, bind_surface_patches, eval_geometry_source, parse_face_selector,
    BoundSurface, BoundSurfacePatch, PatchQuery, DEFAULT_FREE_PATCH_NAME,
};
pub use pipeline::{
    compare_inputs, export_case, inspect_case, run_case, FeaArtifactKind, FeaArtifactRecord,
    FeaCompareOptions, FeaComparePipelineReport, FeaCompareSource, FeaExportOptions,
    FeaExportReport, FeaExportTarget, FeaInspectOptions, FeaInspectReport, FeaLoadCaseSummary,
    FeaMeshReportSummary, FeaMeshStatus, FeaPatchSummary, FeaPipelineReport, FeaPipelineStatus,
    FeaRunOptions, FeaSolveSummary, FeaSurfaceBindingSummary,
};
pub use presets::{list_solid_presets, solid_preset, solid_preset_names, PrintAxis, SolidPreset};
pub use linear_solver::{
    preview_rcm_skyline, reverse_cuthill_mckee, solve_block_ssor_pcg, solve_thermal_sgs_pcg,
    FactorizedSystem, LinearBackendUsed, LinearSolveReport, SparseSymMatrix,
    AUTO_MAX_SKYLINE_ENTRIES,
};
pub use solver::{
    principal_strains, principal_stresses, sample_gauss_points, solve_case, solve_case_on_mesh,
    solve_case_on_mesh_with_callbacks, DiagnosticKind, DiagnosticWarning, FeaSolveResult,
    GaussPointSample, LoadCaseResult, PatchHeatFlow, PatchReaction, PrescribedDispCallback,
    PrescribedTempCallback, SolveEnvelope, SourceCallbacks, StructuralFieldResult,
    ThermalFieldResult,
};
pub use spec_doc::SPEC_FEA;
pub use sweep::{
    run_fea_sweep, FeaSweepArtifact, FeaSweepConfig, FeaSweepOptions, FeaSweepParamTarget,
    FeaSweepPointResult, FeaSweepRankings, FeaSweepReport,
};
pub use viz::{
    decode_png_rgba, render_deformed_heatmap_png, render_fea_slice_png, render_fea_slice_svg,
    render_gci_chart_png, render_gci_chart_svg, render_sweep_chart_png, render_sweep_chart_svg,
    sample_fea_slice, DeformedHeatmapOptions, DeformedHeatmapOutput, FeaFieldKind, FeaSliceOptions,
    GciChartSeries,
};
