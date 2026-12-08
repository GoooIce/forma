//! Shared surface pre-subdivision and 3D Delaunay tetrahedral meshing primitives.

pub mod subdivide;
pub mod tet;

pub use subdivide::subdivide_surface_long_edges;
pub use tet::{
    diagnose_through_thickness, evaluate_tet_quality, generate_raw_tet_mesh, orient3d,
    tet_quality_ratio, BoundaryTri, RawTetMesh, TetMeshConfig, TetMeshMode, TetQualitySummary,
    ThroughThicknessReport,
};
