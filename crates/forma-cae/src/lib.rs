//! forma-cae: Internal pure-Rust shared CAE foundation for Forma physics Optional Addons
//! (`forma-cfd`, `forma-fea`).
//!
//! Strictly excluded from workspace `default-members` with zero added external Cargo
//! dependencies so core `forma`, `forma-mcp`, and `WASM Distribution` builds remain untouched.

pub mod bridge;
pub mod canvas;
pub mod colormap;
pub mod error;
pub mod expr;
pub mod gci;
pub mod mesher;
pub mod mms;
pub mod patches;
pub mod schema;
pub mod script_rewrite;
pub mod slice;
pub mod sparse;
pub mod surface_index;
pub mod toml_lite;
pub mod util;
pub mod vec3;

pub use bridge::{
    execute_steps, format_shell_token, is_tool_available, make_step, single_quote_posix,
    ssh_transport_args, validate_ssh, BridgeMode, CommandStep, SshConfig, StepOutput,
};
pub use canvas::{
    encode_rgba_png, escape_xml, format_tick, glyph_5x7, nice_ticks, validate_dimensions,
    ChartOptions, RgbaCanvas, AXIS_COLOR, BG_COLOR, GRID_COLOR, MAX_CHART_DIM, MIN_CHART_DIM,
    MUTED_TEXT_COLOR, PALETTE, PLOT_BG_COLOR, TEXT_COLOR, TOL_COLOR,
};
pub use colormap::{rgba_to_hex, sample_colormap, Colormap};
pub use error::{CaeError, Result};
pub use expr::{
    is_reserved_name, is_valid_c_ident, is_valid_hook_name, validate_param, BinaryOp, BoolExpr,
    CompareOp, CompiledExpr, HookEvalContext, HookExpr, HookVar, HookVariant, LogicalOp, MathFn,
    UnaryOp,
};
pub use gci::{
    aggregate_status, compute_roache_gci, compute_roache_gci_named, GciMetric, GciStatus,
    MIN_GCI_REFINEMENT_RATIO, ROACHE_SAFETY_FACTOR,
};
pub use mesher::{
    diagnose_through_thickness, evaluate_tet_quality, generate_raw_tet_mesh, orient3d,
    subdivide_surface_long_edges, tet_quality_ratio, BoundaryTri, RawTetMesh, TetMeshConfig,
    TetMeshMode, TetQualitySummary, ThroughThicknessReport,
};
pub use mms::{
    compute_weighted_field_errors, observed_order, ExactScalarField, MmsErrorNorms,
    PolynomialField, SinCosThermalField,
};
pub use patches::{
    bind_surface_patches, eval_geometry_source, parse_face_selector, BoundSurface,
    BoundSurfacePatch, PatchQuery,
};
pub use schema::{ChartFormat, GeometrySpec, LengthUnit, ScriptDialect, SlicePlane};
pub use script_rewrite::{
    inject_geometry_scalar, is_top_level_assignment_for, is_valid_forma_ident,
    script_contains_identifier,
};
pub use slice::{
    convex_hull_ccw, plane_axes, point_in_convex_ccw, polygon_area_2d, push_unique_2d,
    render_slice_grid_2d_png, render_slice_grid_2d_svg, resolve_grid_dims, SliceGrid2D,
    SliceRenderOptions,
};
pub use sparse::{
    dot_slice, norm2_slice, solve_sgs_bicgstab, solve_sgs_pcg, CsrPattern, LinearSolveConfig,
    LinearSolveStats, LinearWorkspace,
};
pub use surface_index::{
    find_interior_point, point_triangle_closest, point_triangle_dist_sq, SurfaceIndex,
    SurfaceRayHit, SurfaceTri,
};
pub use toml_lite::{from_toml_str, parse_toml};
pub use util::{fmt_compact_num, sanitize_slug};
