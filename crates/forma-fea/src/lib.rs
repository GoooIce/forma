//! forma-fea: Opt-in pure-Rust structural & solid-thermal FEA Optional Addon for Forma.
//!
//! Strictly excluded from workspace `default-members` with zero added external Cargo
//! dependencies so core `forma`, `forma-mcp`, and `WASM Distribution` builds remain untouched.

pub mod case_spec;
pub mod element_mesh;
pub mod error;
pub mod linear_solver;
pub mod patches;
pub mod presets;
pub mod solver;
pub mod spec_doc;

pub use case_spec::{
    celsius_to_kelvin, kelvin_to_celsius, meters_to_mm, pa_to_mpa, AnalysisMode, BodyLoadSpec,
    BoundaryPatchSpec, CaseSpec, ChartFormat, ChartKind, ChartSpec, CompiledScalar, CompiledVec3,
    DisplayConventions, ElementOrder, ExportConfig, FeaHookField, GciConfig, GciTarget,
    GeometrySpec, LengthUnit, LinearSolverMode, LoadCaseSpec, MaterialSpec, MechanicalBc,
    MeshConfig, MeshStrategy, PhysicsHookSpec, ScalarExpr, ScriptDialect, SlicePlane, SolverConfig,
    SweepConfig, ThermalBc, ThermalConfig, Vec3Expr, ENGINEERING_DISPLAY_UNITS,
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
pub use presets::{list_solid_presets, solid_preset, solid_preset_names, PrintAxis, SolidPreset};
pub use linear_solver::{
    preview_rcm_skyline, reverse_cuthill_mckee, solve_block_ssor_pcg, solve_thermal_sgs_pcg,
    FactorizedSystem, LinearBackendUsed, LinearSolveReport, SparseSymMatrix,
    AUTO_MAX_SKYLINE_ENTRIES,
};
pub use solver::{
    principal_strains, principal_stresses, sample_gauss_points, solve_case, solve_case_on_mesh,
    solve_case_on_mesh_with_callbacks, von_mises_stress, DiagnosticKind, DiagnosticWarning,
    FeaSolveResult, GaussPointSample, LoadCaseResult, PatchHeatFlow, PatchReaction,
    PrescribedDispCallback, PrescribedTempCallback, SolveEnvelope, SourceCallbacks,
    StructuralFieldResult, ThermalFieldResult,
};
pub use spec_doc::SPEC_FEA;
