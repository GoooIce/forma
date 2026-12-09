//! FEA `ElementMesh` quality gate (Jacobians, volumes, aspect ratios, non-self-intersection,
//! through-thickness element count warning) and multi-solid ASCII STL + Gmsh `.geo`
//! fallback bundle generation.

use crate::case_spec::MeshConfig;
use crate::element_mesh::shape::element_jacobian_stats;
use crate::element_mesh::{ElementKind, ElementMesh, FacetKind};
use crate::error::Result;
use forma_cae::mesher::ThroughThicknessReport;
use forma_cae::patches::BoundSurface;
use forma_cae::vec3::{cross3, dot3, norm3, sub3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Per-patch area conservation entry comparing `ElementMesh` boundary facets against `BoundSurface`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementPatchAreaReport {
    pub name: String,
    pub n_facets: usize,
    pub n_nodes: usize,
    pub mesh_area_m2: f64,
    pub geometry_area_m2: f64,
    pub area_error_pct: f64,
}

/// Deterministic FEA `ElementMesh` quality, manifoldness, and through-thickness diagnostic report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementQualityReport {
    pub element_kind: ElementKind,
    pub n_nodes: usize,
    pub n_corner_nodes: usize,
    pub n_elements: usize,
    pub n_dofs_structural: usize,
    pub n_boundary_facets: usize,
    pub total_volume_m3: f64,
    pub geometry_volume_m3: f64,
    pub volume_error_pct: f64,
    pub min_jacobian: f64,
    pub min_jacobian_ratio: f64,
    pub min_element_volume_m3: f64,
    pub max_element_volume_m3: f64,
    pub inverted_elements: usize,
    pub zero_volume_elements: usize,
    pub max_aspect_ratio: f64,
    pub min_dihedral_deg: f64,
    pub max_dihedral_deg: f64,
    pub open_boundary_edges: usize,
    pub non_manifold_boundary_edges: usize,
    pub self_intersections_detected: usize,
    pub through_thickness: ThroughThicknessReport,
    pub patch_reports: Vec<ElementPatchAreaReport>,
    pub max_patch_area_error_pct: f64,
    pub warnings: Vec<String>,
    pub passed_gate: bool,
    pub gate_violations: Vec<String>,
}

/// Boundary-tagged multi-solid ASCII STL + Gmsh `.geo` fallback bundle emitted whenever
/// pure-Rust FEA meshing or quality gates fail cleanly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FallbackBundle {
    pub stl_filename: String,
    pub stl_bytes: Vec<u8>,
    pub gmsh_geo_filename: String,
    pub gmsh_geo: String,
    pub element_kind: ElementKind,
    pub target_edge_length_m: f64,
    pub patch_names: Vec<String>,
    pub reason: String,
}

impl FallbackBundle {
    /// Persist `domain.stl` and `mesh_fallback.geo` into `dir`.
    pub fn write_to_dir(&self, dir: &Path) -> Result<Vec<PathBuf>> {
        std::fs::create_dir_all(dir)?;
        let stl_path = dir.join(&self.stl_filename);
        let geo_path = dir.join(&self.gmsh_geo_filename);
        std::fs::write(&stl_path, &self.stl_bytes)?;
        std::fs::write(&geo_path, self.gmsh_geo.as_bytes())?;
        Ok(vec![stl_path, geo_path])
    }
}

/// Evaluate FEA mesh quality metrics, through-thickness warning, closed boundary manifoldness,
/// non-self-intersection, and hard quality-gate pass/fail status.
pub fn evaluate_element_quality(
    mesh: &ElementMesh,
    surface: &BoundSurface,
    cfg: &MeshConfig,
    through_thickness: ThroughThicknessReport,
) -> ElementQualityReport {
    let mut min_jacobian = f64::INFINITY;
    let mut min_jacobian_ratio = f64::INFINITY;
    let mut min_element_volume_m3 = f64::INFINITY;
    let mut max_element_volume_m3 = 0.0_f64;
    let mut total_volume_m3 = 0.0_f64;
    let mut inverted_elements = 0usize;
    let mut zero_volume_elements = 0usize;
    let mut max_aspect_ratio = 0.0_f64;
    let mut min_dihedral_deg = f64::INFINITY;
    let mut max_dihedral_deg = 0.0_f64;

    for elem in &mesh.elements {
        let (min_j, max_j, vol) = element_jacobian_stats(mesh.kind, &mesh.nodes, elem);
        if !min_j.is_finite() || min_j < 0.0 {
            inverted_elements += 1;
        }
        if !vol.is_finite() || vol <= 1e-24 {
            zero_volume_elements += 1;
        }
        min_jacobian = min_jacobian.min(min_j);
        let ratio = if max_j.is_finite() && max_j > 0.0 {
            min_j / max_j
        } else {
            0.0
        };
        min_jacobian_ratio = min_jacobian_ratio.min(ratio);
        min_element_volume_m3 = min_element_volume_m3.min(vol);
        max_element_volume_m3 = max_element_volume_m3.max(vol);
        total_volume_m3 += vol;

        let ar = element_aspect_ratio(mesh.kind, &mesh.nodes, elem, vol);
        if ar.is_finite() {
            max_aspect_ratio = max_aspect_ratio.max(ar);
        } else {
            max_aspect_ratio = f64::INFINITY;
        }

        if mesh.kind.is_tet() {
            let (dmin, dmax) = tet_dihedrals_deg(&mesh.nodes, elem);
            min_dihedral_deg = min_dihedral_deg.min(dmin);
            max_dihedral_deg = max_dihedral_deg.max(dmax);
        } else {
            min_dihedral_deg = min_dihedral_deg.min(90.0);
            max_dihedral_deg = max_dihedral_deg.max(90.0);
        }
    }

    if mesh.elements.is_empty() {
        min_jacobian = 0.0;
        min_jacobian_ratio = 0.0;
        min_element_volume_m3 = 0.0;
        min_dihedral_deg = 0.0;
    }

    let (open_boundary_edges, non_manifold_boundary_edges) = audit_boundary_manifoldness(mesh);
    let self_intersections_detected = count_boundary_self_intersections(mesh);

    let mut patch_reports = Vec::with_capacity(surface.patches.len());
    let mut max_patch_area_error_pct = 0.0_f64;
    let mut gate_violations = Vec::new();
    let mut warnings = Vec::new();

    for bp in &surface.patches {
        let (n_facets, n_nodes, mesh_area) = match mesh.patch_by_name(&bp.name) {
            Some(mp) => (mp.facet_indices.len(), mp.node_indices.len(), mp.area_m2),
            None => (0, 0, 0.0),
        };
        let err_pct = 100.0 * (mesh_area - bp.area_m2).abs() / bp.area_m2.max(1e-18);
        max_patch_area_error_pct = max_patch_area_error_pct.max(err_pct);
        if n_facets == 0 {
            gate_violations.push(format!(
                "Boundary Patch '{}' received 0 exterior facets in Element Mesh",
                bp.name
            ));
        }
        patch_reports.push(ElementPatchAreaReport {
            name: bp.name.clone(),
            n_facets,
            n_nodes,
            mesh_area_m2: mesh_area,
            geometry_area_m2: bp.area_m2,
            area_error_pct: err_pct,
        });
    }

    let volume_error_pct =
        100.0 * (total_volume_m3 - surface.volume_m3).abs() / surface.volume_m3.max(1e-18);

    if mesh.elements.is_empty() {
        gate_violations.push("Element Mesh contains 0 elements".into());
    }
    if mesh.elements.len() > cfg.max_elements {
        gate_violations.push(format!(
            "element count {} exceeds max_elements limit {}",
            mesh.elements.len(),
            cfg.max_elements
        ));
    }
    if inverted_elements > 0 || min_jacobian <= 0.0 || !min_jacobian.is_finite() {
        gate_violations.push(format!(
            "detected {inverted_elements} inverted/negative-Jacobian element(s) (min_jacobian = {min_jacobian:.3e})"
        ));
    }
    if zero_volume_elements > 0 {
        gate_violations.push(format!(
            "detected {zero_volume_elements} zero-volume or degenerate element(s)"
        ));
    }
    if !mesh.elements.is_empty() && min_jacobian_ratio < cfg.min_jacobian_ratio {
        gate_violations.push(format!(
            "minimum Gauss Jacobian ratio {min_jacobian_ratio:.4} is below limit {:.4}",
            cfg.min_jacobian_ratio
        ));
    }
    if open_boundary_edges > 0 || non_manifold_boundary_edges > 0 {
        gate_violations.push(format!(
            "exterior mesh surface is not closed manifold (open_edges={open_boundary_edges}, non_manifold_edges={non_manifold_boundary_edges})"
        ));
    }
    if self_intersections_detected > 0 {
        gate_violations.push(format!(
            "detected {self_intersections_detected} self-intersecting exterior boundary facet pair(s)"
        ));
    }
    if max_aspect_ratio > cfg.max_aspect_ratio {
        gate_violations.push(format!(
            "max element aspect ratio {max_aspect_ratio:.2} exceeds limit {:.2}",
            cfg.max_aspect_ratio
        ));
    }
    if volume_error_pct > cfg.max_volume_error_pct {
        gate_violations.push(format!(
            "solid volume conservation error {volume_error_pct:.2}% exceeds limit {:.2}%",
            cfg.max_volume_error_pct
        ));
    }
    if max_patch_area_error_pct > cfg.max_patch_area_error_pct {
        gate_violations.push(format!(
            "max Boundary Patch area conservation error {max_patch_area_error_pct:.2}% exceeds limit {:.2}%",
            cfg.max_patch_area_error_pct
        ));
    }

    // Mandatory through-thickness < 2 elements warning (never suppressed).
    if let Some(ref w) = through_thickness.warning {
        warnings.push(w.clone());
    } else if !through_thickness.passed || through_thickness.min_elements_across_wall < 2 {
        warnings.push(format!(
            "thin-wall resolution warning: minimum {} element(s) across wall thickness ({:.3} mm); recommend >= 2 elements through thickness",
            through_thickness.min_elements_across_wall,
            through_thickness.min_wall_thickness_m * 1e3
        ));
    }

    if mesh.kind == ElementKind::C3D4 {
        warnings.push(
            "diagnostic linear C3D4 elements selected: prone to severe shear/volumetric locking under bending; use default quadratic C3D10 for screening accuracy".into(),
        );
    }

    let passed_gate = gate_violations.is_empty();

    ElementQualityReport {
        element_kind: mesh.kind,
        n_nodes: mesh.nodes.len(),
        n_corner_nodes: mesh.n_corner_nodes,
        n_elements: mesh.elements.len(),
        n_dofs_structural: mesh.n_dofs_structural(),
        n_boundary_facets: mesh.boundary_facets.len(),
        total_volume_m3,
        geometry_volume_m3: surface.volume_m3,
        volume_error_pct,
        min_jacobian,
        min_jacobian_ratio,
        min_element_volume_m3,
        max_element_volume_m3,
        inverted_elements,
        zero_volume_elements,
        max_aspect_ratio,
        min_dihedral_deg,
        max_dihedral_deg,
        open_boundary_edges,
        non_manifold_boundary_edges,
        self_intersections_detected,
        through_thickness,
        patch_reports,
        max_patch_area_error_pct,
        warnings,
        passed_gate,
        gate_violations,
    }
}

/// Build a ready-to-run boundary-tagged multi-solid ASCII STL + Gmsh `.geo` fallback bundle
/// targeting Abaqus / CalculiX `.inp` solid mesh generation.
pub fn build_fallback_bundle(
    surface: &BoundSurface,
    cfg: &MeshConfig,
    reason: &str,
) -> Result<FallbackBundle> {
    let stl_filename = "domain.stl".to_string();
    let gmsh_geo_filename = "mesh_fallback.geo".to_string();
    let fallback_name = surface
        .patches
        .iter()
        .find(|p| p.is_default_fallback)
        .map(|p| p.name.as_str())
        .unwrap_or("free");
    let stl_bytes = surface.export_tagged_stl_bytes(fallback_name)?;

    let bb = surface.mesh.aabb();
    let size = [
        bb.max.x - bb.min.x,
        bb.max.y - bb.min.y,
        bb.max.z - bb.min.z,
    ];
    let min_dim = size[0].min(size[1]).min(size[2]).max(1e-6);
    let target_edge_length_m = cfg
        .target_edge_length
        .unwrap_or_else(|| (min_dim / 3.0).max(1e-5));

    let element_kind = match cfg.effective_strategy() {
        crate::case_spec::MeshStrategy::StructuredHex => cfg.resolved_hex_kind(),
        _ => cfg.resolved_tet_kind(),
    };
    let patch_names: Vec<String> = surface.patches.iter().map(|p| p.name.clone()).collect();
    let gmsh_geo = render_gmsh_geo(
        &stl_filename,
        &patch_names,
        element_kind,
        target_edge_length_m,
        reason,
    );

    Ok(FallbackBundle {
        stl_filename,
        stl_bytes,
        gmsh_geo_filename,
        gmsh_geo,
        element_kind,
        target_edge_length_m,
        patch_names,
        reason: reason.to_string(),
    })
}

fn render_gmsh_geo(
    stl_filename: &str,
    patch_names: &[String],
    element_kind: ElementKind,
    target_h: f64,
    reason: &str,
) -> String {
    let order = if element_kind.is_quadratic() { 2 } else { 1 };
    let h_min = (target_h * 0.4).max(1e-6);
    let h_max = (target_h * 1.25).max(h_min * 1.5);

    let mut s = String::with_capacity(1280);
    let _ = writeln!(s, "// Forma-FEA Gmsh fallback solid meshing script (SI metres)");
    let _ = writeln!(
        s,
        "// Target CalculiX element: {} (order = {order})",
        element_kind.calculix_type()
    );
    let _ = writeln!(s, "// Fallback reason: {}", reason.replace('\n', " "));
    let _ = writeln!(s, "// Boundary Patches in {stl_filename}: {}", patch_names.join(", "));
    let _ = writeln!(
        s,
        "// Run: gmsh -3 -order {order} -format inp mesh_fallback.geo -o domain.inp"
    );
    let _ = writeln!(s);
    let _ = writeln!(s, "SetFactory(\"Built-in\");");
    let _ = writeln!(s, "Merge \"{stl_filename}\";");
    let _ = writeln!(s);
    let _ = writeln!(s, "// Reconstruct sharp feature edges and classify surfaces from multi-solid STL");
    let _ = writeln!(s, "ClassifySurfaces{{40 * Pi / 180, 1, 1, 180 * Pi / 180}};");
    let _ = writeln!(s, "CreateGeometry;");
    let _ = writeln!(s);
    let _ = writeln!(s, "Surface Loop(1) = Surface{{:}};");
    let _ = writeln!(s, "Volume(1) = {{1}};");
    let _ = writeln!(s, "Physical Volume(\"SOLID\") = {{1}};");
    for (idx, pname) in patch_names.iter().enumerate() {
        let _ = writeln!(
            s,
            "// Patch #{}: \"{pname}\" (matches `solid {pname}` in {stl_filename})",
            idx + 1
        );
    }
    let _ = writeln!(s);
    let _ = writeln!(s, "Mesh.CharacteristicLengthMin = {h_min:.6e};");
    let _ = writeln!(s, "Mesh.CharacteristicLengthMax = {h_max:.6e};");
    let _ = writeln!(s, "Mesh.CharacteristicLengthFromCurvature = 1;");
    let _ = writeln!(s, "Mesh.Algorithm = 6;   // Frontal-Delaunay 2D");
    let _ = writeln!(s, "Mesh.Algorithm3D = 1; // Delaunay 3D");
    let _ = writeln!(s, "Mesh.ElementOrder = {order};");
    let _ = writeln!(s, "Mesh.SecondOrderIncomplete = 1; // Serendipity C3D10 / C3D20");
    let _ = writeln!(s, "Mesh.Optimize = 1;");
    let _ = writeln!(s, "Mesh.OptimizeNetgen = 1;");
    let _ = writeln!(s, "Mesh.SaveGroupsOfNodes = 1;");
    s
}

// ============================================================================
// Element Quality & Manifoldness Helpers
// ============================================================================

fn element_aspect_ratio(
    kind: ElementKind,
    nodes: &[[f64; 3]],
    elem: &[usize],
    vol: f64,
) -> f64 {
    if !vol.is_finite() || vol <= 1e-24 {
        return f64::INFINITY;
    }
    if kind.is_tet() {
        let p = [
            nodes[elem[0]],
            nodes[elem[1]],
            nodes[elem[2]],
            nodes[elem[3]],
        ];
        let edges = [
            norm3(sub3(p[1], p[0])),
            norm3(sub3(p[2], p[0])),
            norm3(sub3(p[3], p[0])),
            norm3(sub3(p[2], p[1])),
            norm3(sub3(p[3], p[1])),
            norm3(sub3(p[3], p[2])),
        ];
        let max_e = edges.into_iter().fold(0.0_f64, f64::max);
        let a0 = 0.5 * norm3(cross3(sub3(p[2], p[1]), sub3(p[3], p[1])));
        let a1 = 0.5 * norm3(cross3(sub3(p[2], p[0]), sub3(p[3], p[0])));
        let a2 = 0.5 * norm3(cross3(sub3(p[1], p[0]), sub3(p[3], p[0])));
        let a3 = 0.5 * norm3(cross3(sub3(p[1], p[0]), sub3(p[2], p[0])));
        let s_tot = a0 + a1 + a2 + a3;
        if s_tot <= 1e-24 {
            return f64::INFINITY;
        }
        let r_in = 3.0 * vol / s_tot;
        max_e / (2.0 * 6.0_f64.sqrt() * r_in)
    } else {
        // Hex edge length ratio max_edge / min_edge across all 12 corner edges.
        let mut min_e = f64::INFINITY;
        let mut max_e = 0.0_f64;
        for (a, b) in crate::element_mesh::shape::C3D20_EDGE_CORNERS {
            let len = norm3(sub3(nodes[elem[b]], nodes[elem[a]]));
            min_e = min_e.min(len);
            max_e = max_e.max(len);
        }
        if min_e <= 1e-18 {
            f64::INFINITY
        } else {
            max_e / min_e
        }
    }
}

fn tet_dihedrals_deg(nodes: &[[f64; 3]], elem: &[usize]) -> (f64, f64) {
    let p = [
        nodes[elem[0]],
        nodes[elem[1]],
        nodes[elem[2]],
        nodes[elem[3]],
    ];
    let faces = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];
    let mut normals = [[0.0; 3]; 4];
    for (k, &[a, b, c]) in faces.iter().enumerate() {
        let cr = cross3(sub3(p[b], p[a]), sub3(p[c], p[a]));
        let l = norm3(cr);
        if l > 1e-24 {
            normals[k] = [cr[0] / l, cr[1] / l, cr[2] / l];
        }
    }
    let mut dmin = f64::INFINITY;
    let mut dmax = 0.0_f64;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let cos_angle = (-dot3(normals[i], normals[j])).clamp(-1.0, 1.0);
            let deg = cos_angle.acos().to_degrees();
            dmin = dmin.min(deg);
            dmax = dmax.max(deg);
        }
    }
    (dmin, dmax)
}

/// Verify that the exterior corner-facet boundary is a closed 2-manifold (every undirected
/// corner edge shared by exactly 2 facets).
fn audit_boundary_manifoldness(mesh: &ElementMesh) -> (usize, usize) {
    let mut edge_counts: HashMap<(usize, usize), usize> =
        HashMap::with_capacity(mesh.boundary_facets.len() * 2);
    for facet in &mesh.boundary_facets {
        let n_corners = match facet.kind {
            FacetKind::Tri3 | FacetKind::Tri6 => 3,
            FacetKind::Quad4 | FacetKind::Quad8 => 4,
        };
        for i in 0..n_corners {
            let a = facet.nodes[i];
            let b = facet.nodes[(i + 1) % n_corners];
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut open = 0usize;
    let mut non_manifold = 0usize;
    for count in edge_counts.into_values() {
        if count == 1 {
            open += 1;
        } else if count > 2 {
            non_manifold += 1;
        }
    }
    (open, non_manifold)
}

struct BoundTriItem {
    verts: [usize; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
}

/// Detect non-adjacent exterior boundary triangle self-intersections via AABB-pruned
/// Möller triangle-triangle intersection checks.
fn count_boundary_self_intersections(mesh: &ElementMesh) -> usize {
    let mut tris: Vec<BoundTriItem> = Vec::with_capacity(mesh.boundary_facets.len());
    for f in &mesh.boundary_facets {
        match f.kind {
            FacetKind::Tri3 | FacetKind::Tri6 => {
                push_tri_item(&mut tris, &mesh.nodes, [f.nodes[0], f.nodes[1], f.nodes[2]]);
            }
            FacetKind::Quad4 | FacetKind::Quad8 => {
                push_tri_item(&mut tris, &mesh.nodes, [f.nodes[0], f.nodes[1], f.nodes[2]]);
                push_tri_item(&mut tris, &mesh.nodes, [f.nodes[0], f.nodes[2], f.nodes[3]]);
            }
        }
    }
    if tris.len() < 2 {
        return 0;
    }

    // Sort along X axis for fast sweep-and-prune broad phase (O(N log N) on normal meshes).
    tris.sort_unstable_by(|u, v| u.bmin[0].total_cmp(&v.bmin[0]));

    let mut intersections = 0usize;
    let eps = 1e-11;
    for i in 0..tris.len() {
        let ti = &tris[i];
        for tj in &tris[(i + 1)..] {
            if tj.bmin[0] > ti.bmax[0] + eps {
                break;
            }
            if tj.bmin[1] > ti.bmax[1] + eps
                || tj.bmax[1] < ti.bmin[1] - eps
                || tj.bmin[2] > ti.bmax[2] + eps
                || tj.bmax[2] < ti.bmin[2] - eps
            {
                continue;
            }
            if shares_any_vertex(ti.verts, tj.verts) {
                continue;
            }
            if triangles_strictly_intersect(ti.a, ti.b, ti.c, tj.a, tj.b, tj.c) {
                intersections += 1;
            }
        }
    }
    intersections
}

fn push_tri_item(out: &mut Vec<BoundTriItem>, nodes: &[[f64; 3]], verts: [usize; 3]) {
    let a = nodes[verts[0]];
    let b = nodes[verts[1]];
    let c = nodes[verts[2]];
    let bmin = [
        a[0].min(b[0]).min(c[0]),
        a[1].min(b[1]).min(c[1]),
        a[2].min(b[2]).min(c[2]),
    ];
    let bmax = [
        a[0].max(b[0]).max(c[0]),
        a[1].max(b[1]).max(c[1]),
        a[2].max(b[2]).max(c[2]),
    ];
    out.push(BoundTriItem {
        verts,
        a,
        b,
        c,
        bmin,
        bmax,
    });
}

#[inline]
fn shares_any_vertex(a: [usize; 3], b: [usize; 3]) -> bool {
    a[0] == b[0]
        || a[0] == b[1]
        || a[0] == b[2]
        || a[1] == b[0]
        || a[1] == b[1]
        || a[1] == b[2]
        || a[2] == b[0]
        || a[2] == b[1]
        || a[2] == b[2]
}

/// Exact edge-vs-triangle piercing test for disjoint 3D triangles `(a0,a1,a2)` and `(b0,b1,b2)`.
fn triangles_strictly_intersect(
    a0: [f64; 3],
    a1: [f64; 3],
    a2: [f64; 3],
    b0: [f64; 3],
    b1: [f64; 3],
    b2: [f64; 3],
) -> bool {
    let edges_a = [(a0, a1), (a1, a2), (a2, a0)];
    for (p, q) in edges_a {
        if segment_pierces_triangle(p, q, b0, b1, b2) {
            return true;
        }
    }
    let edges_b = [(b0, b1), (b1, b2), (b2, b0)];
    for (p, q) in edges_b {
        if segment_pierces_triangle(p, q, a0, a1, a2) {
            return true;
        }
    }
    false
}

fn segment_pierces_triangle(
    p: [f64; 3],
    q: [f64; 3],
    t0: [f64; 3],
    t1: [f64; 3],
    t2: [f64; 3],
) -> bool {
    let dir = sub3(q, p);
    let e1 = sub3(t1, t0);
    let e2 = sub3(t2, t0);
    let h = cross3(dir, e2);
    let det = dot3(e1, h);
    if det.abs() <= 1e-18 {
        return false;
    }
    let inv_det = 1.0 / det;
    let s = sub3(p, t0);
    let u = inv_det * dot3(s, h);
    let eps = 1e-9;
    if u < eps || u > 1.0 - eps {
        return false;
    }
    let qv = cross3(s, e1);
    let v = inv_det * dot3(dir, qv);
    if v < eps || u + v > 1.0 - eps {
        return false;
    }
    let t = inv_det * dot3(e2, qv);
    t > eps && t < 1.0 - eps
}
