//! Node-and-element 3D solid finite element mesh (`ElementMesh`) IR, $O(E)$ quadratic
//! `C3D10` promotion, canonical structured `C3D8`/`C3D20` hexahedral generators,
//! quality-gate auditing, and STL + Gmsh `.geo` fallback bundle generation.

pub mod promote;
pub mod quality;
pub mod shape;
pub mod structured;

use crate::case_spec::{MeshConfig, MeshStrategy};
use crate::error::{FeaError, Result};
use forma_cae::mesher::{
    diagnose_through_thickness, generate_raw_tet_mesh, TetMeshConfig, TetMeshMode,
};
use forma_cae::patches::BoundSurface;
use forma_cae::surface_index::SurfaceIndex;
use forma_cae::vec3::{add3, norm3, scale3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub use promote::{promote_raw_tets_to_c3d10, raw_tets_to_c3d4};
pub use quality::{
    build_fallback_bundle, evaluate_element_quality, ElementPatchAreaReport, ElementQualityReport,
    FallbackBundle,
};
pub use shape::{
    c3d10_jacobian_det, c3d10_shape_and_derivs, c3d20_jacobian_det, c3d20_shape_and_derivs,
    c3d4_jacobian_det, c3d4_shape_derivs, c3d8_jacobian_det, c3d8_shape_and_derivs,
    element_jacobian_stats, facet_area_normal_centroid, quad4_shape_and_derivs,
    quad8_shape_and_derivs, tri6_shape_and_derivs, C3D10_EDGE_CORNERS, C3D10_NODE_NAT,
    C3D10_OUTWARD_FACES, C3D20_EDGE_CORNERS, C3D20_OUTWARD_FACES, C3D4_OUTWARD_FACES,
    C3D8_OUTWARD_FACES, GAUSS_1D_2, GAUSS_1D_3, HEX_CORNER_NAT, TET_GAUSS_4, TRI_GAUSS_3,
};
pub use structured::{
    build_structured_box_hex, build_structured_cylinder_hex, detect_canonical_box,
    detect_canonical_cylinder, CanonicalBox, CanonicalCylinder,
};

/// Supported 3D solid continuum finite element topologies following exact CalculiX / Abaqus
/// right-handed node ordering conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ElementKind {
    /// 10-node quadratic tetrahedron (default FEA Screening Solver & CalculiX element).
    ///
    /// Right-handed corner nodes `0..4` (`orient3d(x0, x1, x2, x3) > 0`), followed by 6 mid-edge nodes:
    /// `4:(0,1)`, `5:(1,2)`, `6:(2,0)`, `7:(0,3)`, `8:(1,3)`, `9:(2,3)`.
    #[default]
    C3D10,
    /// 8-node linear hexahedron (canonical structured baseline).
    ///
    /// Bottom face (`zeta = -1`) CCW `0..4`, top face (`zeta = +1`) CCW `4..8`.
    C3D8,
    /// 20-node quadratic serendipity hexahedron (canonical high-order structured baseline).
    ///
    /// Corners `0..8`, bottom mid-edges `8..12`, top mid-edges `12..16`, vertical mid-edges `16..20`.
    C3D20,
    /// 4-node linear tetrahedron — strictly explicit opt-in ONLY for negative shear-locking
    /// contrast testing, NEVER default.
    C3D4,
}

impl ElementKind {
    /// Total number of nodes per element.
    pub const fn nodes_per_element(self) -> usize {
        match self {
            Self::C3D10 => 10,
            Self::C3D8 => 8,
            Self::C3D20 => 20,
            Self::C3D4 => 4,
        }
    }

    /// Number of corner (vertex) nodes per element.
    pub const fn corner_nodes_per_element(self) -> usize {
        match self {
            Self::C3D10 | Self::C3D4 => 4,
            Self::C3D8 | Self::C3D20 => 8,
        }
    }

    /// Number of nodes on each exterior boundary facet.
    pub const fn facet_nodes(self) -> usize {
        match self {
            Self::C3D10 => 6,
            Self::C3D8 => 4,
            Self::C3D20 => 8,
            Self::C3D4 => 3,
        }
    }

    /// True for second-order (quadratic) elements (`C3D10`, `C3D20`).
    pub const fn is_quadratic(self) -> bool {
        matches!(self, Self::C3D10 | Self::C3D20)
    }

    /// True for tetrahedral elements (`C3D10`, `C3D4`).
    pub const fn is_tet(self) -> bool {
        matches!(self, Self::C3D10 | Self::C3D4)
    }

    /// True for hexahedral elements (`C3D8`, `C3D20`).
    pub const fn is_hex(self) -> bool {
        matches!(self, Self::C3D8 | Self::C3D20)
    }

    /// Canonical CalculiX / Abaqus `*ELEMENT, TYPE=...` keyword string.
    pub const fn calculix_type(self) -> &'static str {
        match self {
            Self::C3D10 => "C3D10",
            Self::C3D8 => "C3D8",
            Self::C3D20 => "C3D20",
            Self::C3D4 => "C3D4",
        }
    }
}

/// Exterior boundary facet topology matching the parent solid element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FacetKind {
    /// 3-node linear triangle (`C3D4` exterior face).
    Tri3,
    /// 6-node quadratic triangle (`C3D10` exterior face): `[c0, c1, c2, m01, m12, m20]`.
    Tri6,
    /// 4-node linear quad (`C3D8` exterior face): `[c0, c1, c2, c3]`.
    Quad4,
    /// 8-node quadratic serendipity quad (`C3D20` exterior face): `[c0, c1, c2, c3, m01, m12, m23, m30]`.
    Quad8,
}

/// Outward-oriented exterior boundary facet of an [`ElementMesh`] belonging to a [`MeshPatchGroup`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceFacet {
    pub kind: FacetKind,
    /// Global node indices in outward-CCW order (corners first, then mid-edge nodes).
    pub nodes: Vec<usize>,
    /// Parent solid element index in `ElementMesh::elements`.
    pub element: usize,
    /// 1-based CalculiX / Abaqus local face ID (`1..=4` for tets, `1..=6` for hexes;
    /// maps directly to `S1..S6`, `P1..P6`, and `F1..F6`).
    pub local_face: u8,
    /// Owning `Boundary Patch` index in `ElementMesh::patches`.
    pub patch_idx: usize,
    /// Outward unit normal vector.
    pub normal: [f64; 3],
    /// Integrated surface area in SI m².
    pub area_m2: f64,
    /// Area-weighted centroid in SI metres.
    pub centroid: [f64; 3],
}

/// `Boundary Patch` group of exterior facets and unique nodes on an [`ElementMesh`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshPatchGroup {
    pub name: String,
    pub is_default_free: bool,
    /// Indices into `ElementMesh::boundary_facets`.
    pub facet_indices: Vec<usize>,
    /// Sorted unique global node indices (both corners and mid-edge nodes) on this patch.
    pub node_indices: Vec<usize>,
    /// Sorted unique corner-only global node indices on this patch.
    pub corner_node_indices: Vec<usize>,
    /// Total integrated patch area in SI m².
    pub area_m2: f64,
    /// Area-weighted average outward unit normal.
    pub avg_normal: [f64; 3],
}

/// Canonical node-and-element 3D solid finite element mesh in SI metres, shared across the
/// FEA `Screening Solver` (`#28`) and CalculiX `Reference Solver` exporter (`#29`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementMesh {
    pub kind: ElementKind,
    /// Global node coordinates in SI metres (`0..n_corner_nodes` are corners;
    /// `n_corner_nodes..nodes.len()` are quadratic mid-edge nodes).
    pub nodes: Vec<[f64; 3]>,
    /// Element connectivity table in exact right-handed CalculiX / Abaqus node ordering.
    pub elements: Vec<Vec<usize>>,
    /// Number of corner (vertex) nodes.
    pub n_corner_nodes: usize,
    /// Outward-oriented exterior boundary facets grouped by `Boundary Patch`.
    pub boundary_facets: Vec<SurfaceFacet>,
    /// `Boundary Patch` groups matching the bound surface partition 1:1.
    pub patches: Vec<MeshPatchGroup>,
    /// Total integrated solid volume in SI m³.
    pub total_volume_m3: f64,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    /// Count of quadratic boundary mid-edge nodes curved onto the CAD surface.
    pub curved_midnodes_projected: usize,
    /// Count of quadratic boundary mid-edge nodes reverted to straight edge midpoints
    /// to preserve strictly positive Gauss-point Jacobians.
    pub curved_midnodes_reverted: usize,
}

impl ElementMesh {
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn n_elements(&self) -> usize {
        self.elements.len()
    }

    pub fn n_dofs_structural(&self) -> usize {
        self.nodes.len() * 3
    }

    pub fn n_dofs_thermal(&self) -> usize {
        self.nodes.len()
    }

    pub fn patch_by_name(&self, name: &str) -> Option<&MeshPatchGroup> {
        self.patches.iter().find(|p| p.name == name)
    }

    pub fn patch_index_by_name(&self, name: &str) -> Option<usize> {
        self.patches.iter().position(|p| p.name == name)
    }

    /// Compute the arithmetic centroid of corner nodes for element `elem_idx`.
    pub fn element_centroid(&self, elem_idx: usize) -> [f64; 3] {
        let elem = &self.elements[elem_idx];
        let nc = self.kind.corner_nodes_per_element().min(elem.len());
        let mut sum = [0.0; 3];
        for &ni in elem.iter().take(nc) {
            sum = add3(sum, self.nodes[ni]);
        }
        scale3(sum, 1.0 / (nc.max(1) as f64))
    }

    /// Validate structural topology invariants and strictly positive Gauss-point Jacobians
    /// across all elements and boundary facets.
    pub fn validate(&self) -> Result<()> {
        if self.nodes.is_empty() || self.elements.is_empty() {
            return Err(FeaError::MeshTopology(
                "Element Mesh must have at least 1 node and 1 element".into(),
            ));
        }
        let expected_n = self.kind.nodes_per_element();
        for (ei, elem) in self.elements.iter().enumerate() {
            if elem.len() != expected_n {
                return Err(FeaError::MeshTopology(format!(
                    "element {ei} ({:?}) expected {expected_n} nodes, got {}",
                    self.kind,
                    elem.len()
                )));
            }
            for &ni in elem {
                if ni >= self.nodes.len() {
                    return Err(FeaError::MeshTopology(format!(
                        "element {ei} references out-of-bounds node index {ni} (n_nodes={})",
                        self.nodes.len()
                    )));
                }
            }
            let (min_j, _, vol) = element_jacobian_stats(self.kind, &self.nodes, elem);
            if !min_j.is_finite() || min_j <= 0.0 || !vol.is_finite() || vol <= 0.0 {
                return Err(FeaError::MeshQuality(format!(
                    "element {ei} ({:?}) has non-positive Jacobian/volume (min_j={min_j:.3e}, vol={vol:.3e})",
                    self.kind
                )));
            }
        }
        for (fi, facet) in self.boundary_facets.iter().enumerate() {
            if facet.element >= self.elements.len() {
                return Err(FeaError::MeshTopology(format!(
                    "boundary facet {fi} references invalid parent element {}",
                    facet.element
                )));
            }
            if facet.patch_idx >= self.patches.len() {
                return Err(FeaError::MeshTopology(format!(
                    "boundary facet {fi} references invalid patch index {}",
                    facet.patch_idx
                )));
            }
            if facet.nodes.len() != self.kind.facet_nodes() {
                return Err(FeaError::MeshTopology(format!(
                    "boundary facet {fi} expected {} nodes for {:?}, got {}",
                    self.kind.facet_nodes(),
                    self.kind,
                    facet.nodes.len()
                )));
            }
        }
        Ok(())
    }
}

/// Result of [`generate_element_mesh`]: either a quality-gated canonical [`ElementMesh`]
/// ready for solving and CalculiX export, or a clean multi-solid ASCII STL + Gmsh `.geo`
/// [`FallbackBundle`].
#[derive(Debug, Clone)]
pub enum MeshOutcome {
    Ready {
        mesh: ElementMesh,
        quality: ElementQualityReport,
    },
    Fallback {
        quality: Option<ElementQualityReport>,
        reason: String,
        bundle: FallbackBundle,
    },
}

/// Unified FEA `Element Mesh` generation entrypoint with default $O(E)$ quadratic `C3D10`
/// promotion, canonical `C3D8`/`C3D20` structured hex baselines, opt-in diagnostic `C3D4`,
/// mandatory `< 2` through-thickness warnings, and STL + Gmsh `.geo` fallback on quality-gate failure.
pub fn generate_element_mesh(surface: &BoundSurface, cfg: &MeshConfig) -> Result<MeshOutcome> {
    validate_mesh_config(cfg)?;

    let strategy = cfg.effective_strategy();
    let mesh_attempt: Result<(ElementMesh, forma_cae::mesher::ThroughThicknessReport)> =
        match strategy {
            MeshStrategy::StructuredHex => {
                if detect_canonical_box(surface).is_some() {
                    build_structured_box_hex(surface, cfg)
                } else if detect_canonical_cylinder(surface).is_some() {
                    build_structured_cylinder_hex(surface, cfg)
                } else {
                    let reason = "structured_hex meshing requested, but geometry is neither a canonical axis-aligned box nor a circular (solid/hollow) cylinder".to_string();
                    let bundle = build_fallback_bundle(surface, cfg, &reason)?;
                    return Ok(MeshOutcome::Fallback {
                        quality: None,
                        reason,
                        bundle,
                    });
                }
            }
            MeshStrategy::Auto => {
                if detect_canonical_box(surface).is_some() {
                    build_structured_box_hex(surface, cfg)
                } else if detect_canonical_cylinder(surface).is_some() {
                    build_structured_cylinder_hex(surface, cfg)
                } else {
                    generate_unstructured_tet_element_mesh(surface, cfg)
                }
            }
            MeshStrategy::Tet => generate_unstructured_tet_element_mesh(surface, cfg),
        };

    let (mesh, through_thickness) = match mesh_attempt {
        Ok(pair) => pair,
        Err(FeaError::InvalidCaseSpec(msg)) => return Err(FeaError::InvalidCaseSpec(msg)),
        Err(err) => {
            let reason = format!("pure-Rust FEA mesher ({strategy:?}) failed: {err}");
            let bundle = build_fallback_bundle(surface, cfg, &reason)?;
            return Ok(MeshOutcome::Fallback {
                quality: None,
                reason,
                bundle,
            });
        }
    };

    let quality = evaluate_element_quality(&mesh, surface, cfg, through_thickness);
    if quality.passed_gate {
        Ok(MeshOutcome::Ready { mesh, quality })
    } else {
        let reason = quality.gate_violations.join("; ");
        let bundle = build_fallback_bundle(surface, cfg, &reason)?;
        Ok(MeshOutcome::Fallback {
            quality: Some(quality),
            reason,
            bundle,
        })
    }
}

fn generate_unstructured_tet_element_mesh(
    surface: &BoundSurface,
    cfg: &MeshConfig,
) -> Result<(ElementMesh, forma_cae::mesher::ThroughThicknessReport)> {
    let tet_cfg = TetMeshConfig {
        target_edge_length: cfg.target_edge_length,
        max_cells: cfg.max_elements,
        mode: TetMeshMode::FeaSolid,
    };
    let raw = generate_raw_tet_mesh(surface, &tet_cfg)?;
    let through_thickness = diagnose_through_thickness(&raw);
    let patch_names: Vec<String> = surface.patches.iter().map(|p| p.name.clone()).collect();
    let default_free = surface
        .patches
        .iter()
        .find(|p| p.is_default_fallback)
        .map(|p| p.name.as_str())
        .unwrap_or("free");

    let mesh = match cfg.resolved_tet_kind() {
        ElementKind::C3D10 => {
            let surf_idx = if cfg.curved_midnodes {
                Some(SurfaceIndex::from_surface(surface))
            } else {
                None
            };
            promote_raw_tets_to_c3d10(
                &raw,
                &patch_names,
                default_free,
                surf_idx.as_ref(),
                cfg.curved_midnodes,
            )?
        }
        ElementKind::C3D4 => raw_tets_to_c3d4(&raw, &patch_names, default_free)?,
        other => {
            return Err(FeaError::MeshTopology(format!(
                "unstructured tet pipeline expected C3D10 or C3D4, got {other:?}"
            )));
        }
    };
    Ok((mesh, through_thickness))
}

fn validate_mesh_config(cfg: &MeshConfig) -> Result<()> {
    if let Some(h) = cfg.target_edge_length {
        if !h.is_finite() || h <= 0.0 {
            return Err(FeaError::InvalidCaseSpec(format!(
                "mesh.target_edge_length must be finite and > 0, got {h}"
            )));
        }
    }
    if cfg.max_elements == 0 {
        return Err(FeaError::InvalidCaseSpec(
            "mesh.max_elements must be >= 1".into(),
        ));
    }
    Ok(())
}

pub(crate) fn compute_bbox(nodes: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for p in nodes {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
    }
    if nodes.is_empty() {
        ([0.0; 3], [0.0; 3])
    } else {
        (bmin, bmax)
    }
}

pub(crate) fn assemble_patch_groups(
    patch_names: &[String],
    default_free_patch: &str,
    boundary_facets: &[SurfaceFacet],
    n_corner_nodes: usize,
) -> Vec<MeshPatchGroup> {
    let n_patches = patch_names.len();
    let mut facet_buckets: Vec<Vec<usize>> = vec![Vec::new(); n_patches];
    let mut node_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_patches];
    let mut corner_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_patches];
    let mut areas = vec![0.0_f64; n_patches];
    let mut normal_sums = vec![[0.0_f64; 3]; n_patches];

    for (fi, f) in boundary_facets.iter().enumerate() {
        if f.patch_idx >= n_patches {
            continue;
        }
        let pi = f.patch_idx;
        facet_buckets[pi].push(fi);
        areas[pi] += f.area_m2;
        normal_sums[pi] = add3(normal_sums[pi], scale3(f.normal, f.area_m2));
        for &ni in &f.nodes {
            node_sets[pi].insert(ni);
            if ni < n_corner_nodes {
                corner_sets[pi].insert(ni);
            }
        }
    }

    (0..n_patches)
        .map(|pi| {
            let n_len = norm3(normal_sums[pi]);
            let avg_normal = if n_len > 1e-18 {
                scale3(normal_sums[pi], 1.0 / n_len)
            } else {
                [0.0, 0.0, 1.0]
            };
            MeshPatchGroup {
                name: patch_names[pi].clone(),
                is_default_free: patch_names[pi] == default_free_patch,
                facet_indices: std::mem::take(&mut facet_buckets[pi]),
                node_indices: node_sets[pi].iter().copied().collect(),
                corner_node_indices: corner_sets[pi].iter().copied().collect(),
                area_m2: areas[pi],
                avg_normal,
            }
        })
        .collect()
}
