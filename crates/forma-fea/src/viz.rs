//! Headless zero-GPU, zero-Python FEA visualization:
//! - Deformed 4-view (`Front / Right / Top / Iso`) stress & temperature heatmap PNGs via
//!   `forma-core::render` with quantized false-color `Material` buckets and embedded legend strip
//! - 2D cross-section field slices (`XY` / `XZ` / `YZ`) interpolated via exact `ElementMesh`
//!   shape functions and rendered via `forma_cae::slice`
//! - Pure-Rust SVG & PNG trend charts for `Grid Convergence Index (GCI)` and `Parametric Sweep`

use crate::case_spec::{kelvin_to_celsius, meters_to_mm, pa_to_mpa, ChartSpec, SlicePlane};
use crate::element_mesh::{
    c3d10_shape_and_derivs, c3d20_shape_and_derivs, c3d8_shape_and_derivs, quad8_shape_and_derivs,
    ElementKind, ElementMesh, FacetKind,
};
use crate::error::{FeaError, Result};
use crate::solver::{FeaSolveResult, LoadCaseResult};
use crate::sweep::{FeaSweepPointResult, FeaSweepReport, SweepValue};
use forma_cae::canvas::{
    escape_xml, format_tick, nice_ticks, validate_dimensions, ChartOptions, RgbaCanvas, AXIS_COLOR,
    BG_COLOR, GRID_COLOR, MUTED_TEXT_COLOR, PALETTE, PLOT_BG_COLOR, TEXT_COLOR, TOL_COLOR,
};
use forma_cae::colormap::{sample_colormap, Colormap};
use forma_cae::gci::GciMetric;
use forma_cae::slice::{
    plane_axes, render_slice_grid_2d_png, render_slice_grid_2d_svg, resolve_grid_dims, SliceGrid2D,
    SliceRenderOptions,
};
use forma_cae::vec3::{add3, cross3, dot3, norm3, scale3, sub3};
use forma_core::math::Vec3;
use forma_core::mesh::{Face, Material, PolyMesh};
use forma_core::render::{render_quad_png_bytes, render_view_png_bytes};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;

const HEATMAP_PALETTE_BUCKETS: usize = 64;
const SAFETY_FACTOR_DISPLAY_CAP: f64 = 10.0;
const LEGEND_STRIP_HEIGHT: usize = 64;

/// Physical FEA scalar field available for 3D deformed heatmaps and 2D cross-section slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeaFieldKind {
    /// Nodal/elemental von Mises equivalent stress in engineering MPa.
    #[default]
    VonMisesMpa,
    /// Nodal displacement vector magnitude `|u|` in engineering mm.
    DisplacementMm,
    /// Nodal temperature in engineering °C (`T_K - 273.15`).
    TemperatureC,
    /// Local nodal safety factor (`yield / sigma_vm`, capped for clear visual scaling).
    SafetyFactor,
    /// Thermal heat flux magnitude `|q|` in W/m².
    HeatFluxWm2,
}

impl FeaFieldKind {
    /// Parse a user/CLI/ChartSpec field name alias into a canonical [`FeaFieldKind`].
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "von_mises" | "von_mises_mpa" | "vm" | "stress" | "sigma_vm" => Ok(Self::VonMisesMpa),
            "disp" | "displacement" | "displacement_mm" | "u" | "u_mag" | "deflection" => {
                Ok(Self::DisplacementMm)
            }
            "temp" | "temperature" | "temperature_c" | "t" | "t_c" => Ok(Self::TemperatureC),
            "sf" | "safety_factor" | "fos" => Ok(Self::SafetyFactor),
            "heat_flux" | "heat_flux_wm2" | "flux" | "q" | "q_mag" => Ok(Self::HeatFluxWm2),
            other => Err(FeaError::PostProcess(format!(
                "unknown FEA visualization field '{other}' (expected von_mises_mpa|displacement_mm|temperature_c|safety_factor|heat_flux_wm2)"
            ))),
        }
    }

    /// Engineering display unit label (Unicode `°C` for SVG/metadata).
    pub const fn unit(self) -> &'static str {
        match self {
            Self::VonMisesMpa => "MPa",
            Self::DisplacementMm => "mm",
            Self::TemperatureC => "°C",
            Self::SafetyFactor => "SF",
            Self::HeatFluxWm2 => "W/m^2",
        }
    }

    /// ASCII-safe unit label for the 5x7 bitmap font on `RgbaCanvas`.
    pub const fn ascii_unit(self) -> &'static str {
        match self {
            Self::VonMisesMpa => "MPa",
            Self::DisplacementMm => "mm",
            Self::TemperatureC => "degC",
            Self::SafetyFactor => "SF",
            Self::HeatFluxWm2 => "W/m^2",
        }
    }

    /// Human-readable quantity label with unit for SVG titles and headers.
    pub const fn label(self) -> &'static str {
        match self {
            Self::VonMisesMpa => "Von Mises Stress (MPa)",
            Self::DisplacementMm => "Displacement Magnitude (mm)",
            Self::TemperatureC => "Temperature (°C)",
            Self::SafetyFactor => "Safety Factor (SF)",
            Self::HeatFluxWm2 => "Heat Flux Magnitude (W/m^2)",
        }
    }

    /// ASCII-safe label for `RgbaCanvas` 5x7 bitmap text rendering.
    pub const fn ascii_label(self) -> &'static str {
        match self {
            Self::VonMisesMpa => "Von Mises (MPa)",
            Self::DisplacementMm => "Disp |u| (mm)",
            Self::TemperatureC => "Temp (degC)",
            Self::SafetyFactor => "Safety Factor (SF)",
            Self::HeatFluxWm2 => "Heat Flux (W/m^2)",
        }
    }

    /// Short colorbar heading label.
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::VonMisesMpa => "VM (MPa)",
            Self::DisplacementMm => "|u| (mm)",
            Self::TemperatureC => "T (°C)",
            Self::SafetyFactor => "SF",
            Self::HeatFluxWm2 => "|q| (W/m^2)",
        }
    }

    /// True when the field is physically non-negative (used to clamp tiny quadratic overshoot).
    pub const fn is_non_negative(self) -> bool {
        matches!(
            self,
            Self::VonMisesMpa | Self::DisplacementMm | Self::SafetyFactor | Self::HeatFluxWm2
        )
    }

    /// True when the field requires a solved thermal field.
    pub const fn is_thermal(self) -> bool {
        matches!(self, Self::TemperatureC | Self::HeatFluxWm2)
    }
}

/// Configuration for [`render_deformed_heatmap_png`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeformedHeatmapOptions {
    /// Displacement magnification factor (`None` = auto-scale `max_disp` to ~10% of bbox diagonal;
    /// `Some(0.0)` = undeformed geometry).
    #[serde(default)]
    pub scale_factor: Option<f64>,
    /// Square size in pixels for the rendered 4-view (or single-view) 3D region (default `512`).
    #[serde(default = "default_heatmap_size")]
    pub size: u32,
    /// Scalar physical field used to color exterior facets.
    #[serde(default)]
    pub field: FeaFieldKind,
    /// Perceptual colormap palette (`Turbo` or `Viridis`).
    #[serde(default)]
    pub colormap: Colormap,
    /// Optional `Load Case` name (defaults to `result.envelope.governing_load_case` or first case).
    #[serde(default)]
    pub load_case: Option<String>,
    /// Render view passed to `forma_core::render` (`"quad"` default, or `"front"|"back"|"right"|"left"|"top"|"iso"`).
    #[serde(default = "default_quad_view")]
    pub view: String,
    /// Embed a horizontal colorbar & magnification legend strip below the 4-view render (default `true`).
    #[serde(default = "default_true")]
    pub show_legend: bool,
    /// Optional explicit color-scale clamp `(min, max)` in display engineering units.
    #[serde(default)]
    pub value_range: Option<(f64, f64)>,
    /// Optional legend header title override.
    #[serde(default)]
    pub title: Option<String>,
}

fn default_heatmap_size() -> u32 {
    512
}

fn default_quad_view() -> String {
    "quad".to_string()
}

fn default_true() -> bool {
    true
}

impl Default for DeformedHeatmapOptions {
    fn default() -> Self {
        Self {
            scale_factor: None,
            size: default_heatmap_size(),
            field: FeaFieldKind::VonMisesMpa,
            colormap: Colormap::Turbo,
            load_case: None,
            view: default_quad_view(),
            show_legend: true,
            value_range: None,
            title: None,
        }
    }
}

/// Output payload returned by [`render_deformed_heatmap_png`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeformedHeatmapOutput {
    pub png_bytes: Vec<u8>,
    pub scale_factor: f64,
    pub field: FeaFieldKind,
    pub unit: String,
    pub field_min: f64,
    pub field_max: f64,
    pub width: u32,
    pub height: u32,
    pub load_case: String,
}

fn resolve_load_case<'a>(
    result: &'a FeaSolveResult,
    requested: Option<&str>,
) -> Result<&'a LoadCaseResult> {
    if result.load_cases.is_empty() {
        return Err(FeaError::PostProcess(
            "cannot visualize FEA result with zero solved Load Cases".into(),
        ));
    }
    if let Some(name) = requested {
        return result
            .load_cases
            .iter()
            .find(|lc| lc.name == name)
            .ok_or_else(|| {
                let avail: Vec<&str> = result.load_cases.iter().map(|c| c.name.as_str()).collect();
                FeaError::PostProcess(format!(
                    "Load Case '{name}' not found in solve result (available: {})",
                    avail.join(", ")
                ))
            });
    }
    result
        .load_cases
        .iter()
        .find(|lc| lc.name == result.envelope.governing_load_case)
        .or_else(|| result.load_cases.first())
        .ok_or_else(|| FeaError::PostProcess("no Load Case available for visualization".into()))
}

fn extract_nodal_field(
    mesh: &ElementMesh,
    lc: &LoadCaseResult,
    field: FeaFieldKind,
) -> Result<Vec<f64>> {
    let n_nodes = mesh.n_nodes();
    let vals: Vec<f64> = match field {
        FeaFieldKind::VonMisesMpa => {
            let st = lc.structural.as_ref().ok_or_else(|| {
                FeaError::PostProcess(format!(
                    "Load Case '{}' has no structural stress field for {:?}",
                    lc.name, field
                ))
            })?;
            st.node_von_mises_pa.iter().map(|&v| pa_to_mpa(v)).collect()
        }
        FeaFieldKind::DisplacementMm => {
            let st = lc.structural.as_ref().ok_or_else(|| {
                FeaError::PostProcess(format!(
                    "Load Case '{}' has no structural displacement field for {:?}",
                    lc.name, field
                ))
            })?;
            st.node_disp_mag_m.iter().map(|&u| meters_to_mm(u)).collect()
        }
        FeaFieldKind::SafetyFactor => {
            let st = lc.structural.as_ref().ok_or_else(|| {
                FeaError::PostProcess(format!(
                    "Load Case '{}' has no structural field for {:?}",
                    lc.name, field
                ))
            })?;
            let eff_yield_pa =
                if st.max_von_mises_pa > 1e-12 && st.min_safety_factor.is_finite() {
                    Some(st.min_safety_factor * st.max_von_mises_pa)
                } else {
                    None
                };
            st.node_von_mises_pa
                .iter()
                .map(|&vm| match eff_yield_pa {
                    Some(y) if vm > 1e-12 => (y / vm).clamp(0.0, SAFETY_FACTOR_DISPLAY_CAP),
                    _ => SAFETY_FACTOR_DISPLAY_CAP,
                })
                .collect()
        }
        FeaFieldKind::TemperatureC => {
            let th = lc.thermal.as_ref().ok_or_else(|| {
                FeaError::PostProcess(format!(
                    "Load Case '{}' has no solved thermal field for {:?}",
                    lc.name, field
                ))
            })?;
            th.node_temp_k
                .iter()
                .map(|&t| kelvin_to_celsius(t))
                .collect()
        }
        FeaFieldKind::HeatFluxWm2 => {
            let th = lc.thermal.as_ref().ok_or_else(|| {
                FeaError::PostProcess(format!(
                    "Load Case '{}' has no solved thermal field for {:?}",
                    lc.name, field
                ))
            })?;
            th.node_heat_flux_w_m2.iter().map(|&q| norm3(q)).collect()
        }
    };

    if vals.len() != n_nodes {
        return Err(FeaError::PostProcess(format!(
            "nodal field length ({}) does not match ElementMesh node count ({n_nodes})",
            vals.len()
        )));
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(FeaError::PostProcess(format!(
            "nodal field {:?} contains non-finite values",
            field
        )));
    }
    Ok(vals)
}

fn resolve_displacement_scale(
    mesh: &ElementMesh,
    lc: &LoadCaseResult,
    requested: Option<f64>,
) -> Result<f64> {
    if let Some(sf) = requested {
        if !sf.is_finite() || sf < 0.0 {
            return Err(FeaError::PostProcess(format!(
                "deformed heatmap scale_factor must be finite and >= 0, got {sf}"
            )));
        }
        return Ok(sf);
    }

    let Some(ref st) = lc.structural else {
        return Ok(0.0);
    };
    let diag = norm3(sub3(mesh.bbox_max, mesh.bbox_min));
    if !diag.is_finite() || diag <= 1e-15 {
        return Ok(0.0);
    }
    let max_disp = st.max_disp_m;
    if !max_disp.is_finite() || max_disp <= 1e-15 * diag.max(1.0) {
        return Ok(0.0);
    }
    // Scale peak deflection to ~10% of the model bounding-box diagonal, capped cleanly.
    let target = 0.10 * diag;
    Ok((target / max_disp).clamp(0.05, 1.0e5))
}

fn build_colormap_materials(cmap: Colormap) -> Vec<Material> {
    (0..HEATMAP_PALETTE_BUCKETS)
        .map(|i| {
            let t = (i as f64) / ((HEATMAP_PALETTE_BUCKETS - 1) as f64);
            let rgba = sample_colormap(t, cmap);
            Material {
                name: format!("fea_cmap_{i:02}"),
                color: [
                    (rgba[0] as f32) / 255.0,
                    (rgba[1] as f32) / 255.0,
                    (rgba[2] as f32) / 255.0,
                    1.0,
                ],
                metallic: 0.05,
                roughness: 0.65,
                ..Default::default()
            }
        })
        .collect()
}

fn value_to_bucket(val: f64, lo: f64, hi: f64) -> u16 {
    let span = hi - lo;
    let t = if span.abs() <= 1e-15 * lo.abs().max(1.0) {
        0.5
    } else {
        ((val - lo) / span).clamp(0.0, 1.0)
    };
    (t * ((HEATMAP_PALETTE_BUCKETS - 1) as f64)).round() as u16
}

/// Build an exterior boundary `forma_core::PolyMesh` displaced by `scale_factor * u` and
/// colored into 64 quantized false-color material buckets.
fn build_deformed_surface_polymesh(
    mesh: &ElementMesh,
    node_disp_m: Option<&[[f64; 3]]>,
    node_field: &[f64],
    scale_factor: f64,
    v_lo: f64,
    v_hi: f64,
    colormap: Colormap,
) -> Result<PolyMesh> {
    if mesh.boundary_facets.is_empty() {
        return Err(FeaError::PostProcess(
            "cannot render deformed heatmap: ElementMesh has zero boundary facets".into(),
        ));
    }
    if let Some(disp) = node_disp_m {
        if disp.len() != mesh.nodes.len() {
            return Err(FeaError::PostProcess(format!(
                "displacement length ({}) does not match node count ({})",
                disp.len(),
                mesh.nodes.len()
            )));
        }
    }

    let mut poly = PolyMesh::new();
    poly.materials = build_colormap_materials(colormap);
    let mut node_to_vert: HashMap<usize, usize> = HashMap::new();
    let mut vert_field: Vec<f64> = Vec::new();

    let displaced_pos = |ni: usize| -> [f64; 3] {
        let p = mesh.nodes[ni];
        if scale_factor > 0.0 {
            if let Some(disp) = node_disp_m {
                return add3(p, scale3(disp[ni], scale_factor));
            }
        }
        p
    };

    let mut ensure_vert = |ni: usize, poly: &mut PolyMesh, vf: &mut Vec<f64>| -> usize {
        if let Some(&vi) = node_to_vert.get(&ni) {
            return vi;
        }
        let p = displaced_pos(ni);
        let vi = poly.verts.len();
        poly.verts.push(Vec3::new(p[0], p[1], p[2]));
        vf.push(node_field[ni]);
        node_to_vert.insert(ni, vi);
        vi
    };

    let mut lineage = 1u64;
    let mut push_tri = |a: usize, b: usize, c: usize, poly: &mut PolyMesh, vf: &[f64]| {
        let avg = (vf[a] + vf[b] + vf[c]) / 3.0;
        let mut face = Face::new([a, b, c].as_slice(), lineage, 0);
        face.mat_id = value_to_bucket(avg, v_lo, v_hi);
        poly.faces.push(face);
        lineage += 1;
    };

    for facet in &mesh.boundary_facets {
        match facet.kind {
            FacetKind::Tri3 => {
                let v0 = ensure_vert(facet.nodes[0], &mut poly, &mut vert_field);
                let v1 = ensure_vert(facet.nodes[1], &mut poly, &mut vert_field);
                let v2 = ensure_vert(facet.nodes[2], &mut poly, &mut vert_field);
                push_tri(v0, v1, v2, &mut poly, &vert_field);
            }
            FacetKind::Tri6 => {
                // Sub-triangulate 6-node quadratic triangle [c0, c1, c2, m01, m12, m20] into 4 CCW sub-triangles.
                let c0 = ensure_vert(facet.nodes[0], &mut poly, &mut vert_field);
                let c1 = ensure_vert(facet.nodes[1], &mut poly, &mut vert_field);
                let c2 = ensure_vert(facet.nodes[2], &mut poly, &mut vert_field);
                let m01 = ensure_vert(facet.nodes[3], &mut poly, &mut vert_field);
                let m12 = ensure_vert(facet.nodes[4], &mut poly, &mut vert_field);
                let m20 = ensure_vert(facet.nodes[5], &mut poly, &mut vert_field);
                push_tri(c0, m01, m20, &mut poly, &vert_field);
                push_tri(m01, c1, m12, &mut poly, &vert_field);
                push_tri(m20, m12, c2, &mut poly, &vert_field);
                push_tri(m01, m12, m20, &mut poly, &vert_field);
            }
            FacetKind::Quad4 => {
                let c0 = ensure_vert(facet.nodes[0], &mut poly, &mut vert_field);
                let c1 = ensure_vert(facet.nodes[1], &mut poly, &mut vert_field);
                let c2 = ensure_vert(facet.nodes[2], &mut poly, &mut vert_field);
                let c3 = ensure_vert(facet.nodes[3], &mut poly, &mut vert_field);
                push_tri(c0, c1, c2, &mut poly, &vert_field);
                push_tri(c0, c2, c3, &mut poly, &vert_field);
            }
            FacetKind::Quad8 => {
                // Evaluate center point at (xi=0, eta=0) via exact Quad8 serendipity basis
                // and fan into 8 outward-CCW sub-triangles for smooth curved quadratic shading.
                let (n8, _) = quad8_shape_and_derivs(0.0, 0.0);
                let mut center_pos = [0.0; 3];
                let mut center_val = 0.0;
                let mut v_idx = [0usize; 8];
                for k in 0..8 {
                    let ni = facet.nodes[k];
                    v_idx[k] = ensure_vert(ni, &mut poly, &mut vert_field);
                    let pk = displaced_pos(ni);
                    center_pos = add3(center_pos, scale3(pk, n8[k]));
                    center_val += n8[k] * node_field[ni];
                }
                let vc = poly.verts.len();
                poly.verts
                    .push(Vec3::new(center_pos[0], center_pos[1], center_pos[2]));
                vert_field.push(center_val);

                // Perimeter order: c0, m01, c1, m12, c2, m23, c3, m30
                let ring = [
                    v_idx[0], v_idx[4], v_idx[1], v_idx[5], v_idx[2], v_idx[6], v_idx[3], v_idx[7],
                ];
                for i in 0..8 {
                    push_tri(vc, ring[i], ring[(i + 1) % 8], &mut poly, &vert_field);
                }
            }
        }
    }

    if poly.verts.iter().any(|v| !v.is_finite()) {
        return Err(FeaError::PostProcess(
            "deformed PolyMesh contains non-finite coordinates".into(),
        ));
    }

    Ok(poly)
}

/// Render a headless zero-GPU deformed 4-view (`Front / Right / Top / Iso`) FEA stress,
/// displacement, safety factor, or temperature heatmap PNG with an optional embedded
/// colorbar & magnification legend strip.
pub fn render_deformed_heatmap_png(
    mesh: &ElementMesh,
    result: &FeaSolveResult,
    opts: &DeformedHeatmapOptions,
) -> Result<DeformedHeatmapOutput> {
    if opts.size == 0 {
        return Err(FeaError::PostProcess(
            "deformed heatmap size must be > 0".into(),
        ));
    }
    mesh.validate()?;

    let lc = resolve_load_case(result, opts.load_case.as_deref())?;
    let node_field = extract_nodal_field(mesh, lc, opts.field)?;
    let scale_factor = resolve_displacement_scale(mesh, lc, opts.scale_factor)?;

    let mut field_min = f64::INFINITY;
    let mut field_max = f64::NEG_INFINITY;
    for &v in &node_field {
        field_min = field_min.min(v);
        field_max = field_max.max(v);
    }
    let (v_lo, v_hi) = match opts.value_range {
        Some((lo, hi)) if lo.is_finite() && hi.is_finite() && hi >= lo => (lo, hi),
        _ => (field_min, field_max),
    };

    let node_disp = lc.structural.as_ref().map(|s| s.node_disp_m.as_slice());
    let poly = build_deformed_surface_polymesh(
        mesh,
        node_disp,
        &node_field,
        scale_factor,
        v_lo,
        v_hi,
        opts.colormap,
    )?;

    let clamped_size = (opts.size as usize).clamp(128, 2048);
    let raw_png = if opts.view.eq_ignore_ascii_case("quad") {
        render_quad_png_bytes(&poly, clamped_size)
    } else {
        render_view_png_bytes(&poly, clamped_size, &opts.view)
    }
    .map_err(FeaError::PostProcess)?;

    let (final_png, out_w, out_h) = if opts.show_legend {
        let (rw, rh, rgba) = decode_png_rgba(&raw_png)?;
        let composed = compose_heatmap_legend(
            RasterFrame {
                width: rw as usize,
                height: rh as usize,
                rgba: &rgba,
            },
            opts,
            &lc.name,
            scale_factor,
            (v_lo, v_hi),
        );
        let h_total = rh + (LEGEND_STRIP_HEIGHT as u32);
        (composed, rw, h_total)
    } else {
        let sz = clamped_size as u32;
        (raw_png, sz, sz)
    };

    Ok(DeformedHeatmapOutput {
        png_bytes: final_png,
        scale_factor,
        field: opts.field,
        unit: opts.field.unit().to_string(),
        field_min,
        field_max,
        width: out_w,
        height: out_h,
        load_case: lc.name.clone(),
    })
}

struct RasterFrame<'a> {
    width: usize,
    height: usize,
    rgba: &'a [u8],
}

fn compose_heatmap_legend(
    frame: RasterFrame<'_>,
    opts: &DeformedHeatmapOptions,
    load_case_name: &str,
    scale_factor: f64,
    value_range: (f64, f64),
) -> Vec<u8> {
    let (src_w, src_h, src_rgba) = (frame.width, frame.height, frame.rgba);
    let (v_lo, v_hi) = value_range;
    let total_h = src_h + LEGEND_STRIP_HEIGHT;
    let mut canvas = RgbaCanvas::new(src_w, total_h, BG_COLOR);

    // Copy 3D rendered pixels directly into top region [0..src_h].
    let copy_bytes = (src_w * src_h * 4).min(src_rgba.len());
    canvas.pixels[..copy_bytes].copy_from_slice(&src_rgba[..copy_bytes]);

    // Divider line between 4-view studio render and legend footer.
    canvas.fill_rect(0, src_h as i32, src_w as i32, 1, [203, 213, 225, 255]);

    let title_base = opts
        .title
        .as_deref()
        .map(sanitize_bitmap_text)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| opts.field.ascii_label().to_string());

    let scale_tag = if scale_factor <= 1e-12 {
        "UNDEFORMED".to_string()
    } else {
        format!("DEF {}X", format_tick(scale_factor))
    };

    let header = if src_w >= 340 {
        format!(
            "{title_base} | {scale_tag} | LC:{}",
            sanitize_bitmap_text(load_case_name)
        )
    } else {
        format!("{title_base} | {scale_tag}")
    };
    canvas.draw_text_center((src_w / 2) as i32, (src_h + 7) as i32, &header, 1, TEXT_COLOR);

    // Continuous horizontal colormap bar.
    let pad_x = (src_w / 10).clamp(16, 48) as i32;
    let bar_w = ((src_w as i32) - 2 * pad_x).max(40);
    let bar_y = (src_h + 22) as i32;
    let bar_h = 14i32;

    for dx in 0..bar_w {
        let t = (dx as f64) / ((bar_w - 1).max(1) as f64);
        let c = sample_colormap(t, opts.colormap);
        canvas.fill_rect(pad_x + dx, bar_y, 1, bar_h, c);
    }
    canvas.stroke_rect(pad_x, bar_y, bar_w, bar_h, AXIS_COLOR);

    // Non-overlapping horizontal tick labels under the colorbar.
    let steps = if src_w >= 360 { 4 } else { 2 };
    let mut prev_right = i32::MIN;
    let tick_y = bar_y + bar_h + 6;
    for s in 0..=steps {
        let frac = (s as f64) / (steps as f64);
        let tx = pad_x + ((frac * (bar_w as f64)).round() as i32);
        canvas.fill_rect(tx, bar_y + bar_h, 1, 3, AXIS_COLOR);

        let val = v_lo + frac * (v_hi - v_lo);
        let lbl = if s == steps {
            format!("{} {}", format_tick(val), opts.field.ascii_unit())
        } else {
            format_tick(val)
        };
        let lbl_w = (lbl.chars().count() as i32) * 6;
        let draw_x = if s == 0 {
            pad_x
        } else if s == steps {
            (pad_x + bar_w - lbl_w).max(prev_right + 6)
        } else {
            tx - lbl_w / 2
        };
        if draw_x >= prev_right + 6 && draw_x + lbl_w <= (src_w as i32) - 4 {
            canvas.draw_text(draw_x, tick_y, &lbl, 1, MUTED_TEXT_COLOR);
            prev_right = draw_x + lbl_w;
        }
    }

    canvas.encode_png()
}

fn sanitize_bitmap_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '°' => out.push_str("deg"),
            '²' => out.push_str("^2"),
            '³' => out.push_str("^3"),
            c if c.is_ascii() => out.push(c),
            _ => out.push(' '),
        }
    }
    out
}

// ============================================================================
// 2D Cross-Section Field Slices (`ElementMesh` -> `forma_cae::slice::SliceGrid2D`)
// ============================================================================

/// Configuration for 2D FEA cross-section field slicing and SVG/PNG rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaSliceOptions {
    pub plane: SlicePlane,
    /// Coordinate along the normal axis in SI metres (`None` uses mesh bounding-box midpoint).
    #[serde(default)]
    pub offset: Option<f64>,
    #[serde(default)]
    pub field: FeaFieldKind,
    /// Optional `Load Case` name (defaults to governing load case).
    #[serde(default)]
    pub load_case: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default = "default_slice_width")]
    pub width: usize,
    #[serde(default = "default_slice_height")]
    pub height: usize,
    /// Horizontal sample resolution (`0` = automatic aspect-proportional resolution).
    #[serde(default)]
    pub grid_nx: usize,
    /// Vertical sample resolution (`0` = automatic aspect-proportional resolution).
    #[serde(default)]
    pub grid_ny: usize,
    #[serde(default)]
    pub colormap: Colormap,
    /// Optional explicit color-scale clamp `(min, max)` in engineering display units.
    #[serde(default)]
    pub value_range: Option<(f64, f64)>,
}

fn default_slice_width() -> usize {
    800
}

fn default_slice_height() -> usize {
    500
}

impl Default for FeaSliceOptions {
    fn default() -> Self {
        Self {
            plane: SlicePlane::Xy,
            offset: None,
            field: FeaFieldKind::VonMisesMpa,
            load_case: None,
            title: None,
            width: default_slice_width(),
            height: default_slice_height(),
            grid_nx: 0,
            grid_ny: 0,
            colormap: Colormap::Turbo,
            value_range: None,
        }
    }
}

impl FeaSliceOptions {
    /// Construct [`FeaSliceOptions`] directly from a declarative [`ChartSpec`].
    pub fn from_chart_spec(spec: &ChartSpec) -> Result<Self> {
        let plane = spec.plane.ok_or_else(|| {
            FeaError::PostProcess(format!(
                "slice chart '{}' is missing required plane (xy, xz, or yz)",
                spec.name
            ))
        })?;
        let field = match spec.field.as_deref() {
            Some(name) => FeaFieldKind::from_name(name)?,
            None => FeaFieldKind::VonMisesMpa,
        };
        Ok(Self {
            plane,
            offset: spec.offset,
            field,
            title: Some(spec.name.clone()),
            width: spec.width,
            height: spec.height,
            ..Self::default()
        })
    }
}

struct SliceElemCand {
    elem_idx: usize,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
    scale: f64,
}

#[inline]
fn solve_3x3_cols(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let m0 = cross3(c1, c2);
    let det = dot3(c0, m0);
    if !det.is_finite() || det.abs() <= 1e-30 {
        return None;
    }
    let inv_det = 1.0 / det;
    let m1 = cross3(c2, c0);
    let m2 = cross3(c0, c1);
    Some([
        dot3(rhs, m0) * inv_det,
        dot3(rhs, m1) * inv_det,
        dot3(rhs, m2) * inv_det,
    ])
}

/// Evaluate `node_field` inside element `elem` at 3D point `p` using exact isoparametric
/// containment & shape-function interpolation (`C3D4`, `C3D10`, `C3D8`, `C3D20`).
fn eval_field_in_element(
    kind: ElementKind,
    nodes: &[[f64; 3]],
    elem: &[usize],
    node_field: &[f64],
    p: [f64; 3],
    elem_scale: f64,
) -> Option<f64> {
    const NAT_TOL: f64 = 1e-4;
    let res_tol = 1e-3 * elem_scale.max(1e-12);

    match kind {
        ElementKind::C3D4 => {
            let x0 = nodes[elem[0]];
            let c0 = sub3(nodes[elem[1]], x0);
            let c1 = sub3(nodes[elem[2]], x0);
            let c2 = sub3(nodes[elem[3]], x0);
            let [r, s, t] = solve_3x3_cols(c0, c1, c2, sub3(p, x0))?;
            let l0 = 1.0 - r - s - t;
            if l0.min(r).min(s).min(t) < -NAT_TOL {
                return None;
            }
            Some(
                l0 * node_field[elem[0]]
                    + r * node_field[elem[1]]
                    + s * node_field[elem[2]]
                    + t * node_field[elem[3]],
            )
        }
        ElementKind::C3D10 => {
            let x0 = nodes[elem[0]];
            let c0 = sub3(nodes[elem[1]], x0);
            let c1 = sub3(nodes[elem[2]], x0);
            let c2 = sub3(nodes[elem[3]], x0);
            let [mut r, mut s, mut t] = solve_3x3_cols(c0, c1, c2, sub3(p, x0))?;
            let l0_init = 1.0 - r - s - t;
            // Reject points well outside even strongly curved quadratic tets before Newton.
            if l0_init.min(r).min(s).min(t) < -0.25 {
                return None;
            }

            let mut last_err = f64::INFINITY;
            for _ in 0..6 {
                let (n, dn) = c3d10_shape_and_derivs(r, s, t);
                let mut x_cur = [0.0; 3];
                let mut jr = [0.0; 3];
                let mut js = [0.0; 3];
                let mut jt = [0.0; 3];
                for k in 0..10 {
                    let pk = nodes[elem[k]];
                    x_cur = add3(x_cur, scale3(pk, n[k]));
                    jr = add3(jr, scale3(pk, dn[k][0]));
                    js = add3(js, scale3(pk, dn[k][1]));
                    jt = add3(jt, scale3(pk, dn[k][2]));
                }
                let diff = sub3(p, x_cur);
                last_err = norm3(diff);
                if last_err <= 1e-10 * elem_scale.max(1e-12) {
                    break;
                }
                let delta = solve_3x3_cols(jr, js, jt, diff)?;
                r += delta[0];
                s += delta[1];
                t += delta[2];
                if !r.is_finite() || !s.is_finite() || !t.is_finite() {
                    return None;
                }
            }
            let l0 = 1.0 - r - s - t;
            if l0.min(r).min(s).min(t) < -NAT_TOL || last_err > res_tol {
                return None;
            }
            let (n, _) = c3d10_shape_and_derivs(r, s, t);
            let mut val = 0.0;
            for k in 0..10 {
                val += n[k] * node_field[elem[k]];
            }
            Some(val)
        }
        ElementKind::C3D8 => {
            let (mut xi, mut eta, mut zeta) = (0.0_f64, 0.0_f64, 0.0_f64);
            let mut last_err = f64::INFINITY;
            for _ in 0..8 {
                let (n, dn) = c3d8_shape_and_derivs(xi, eta, zeta);
                let mut x_cur = [0.0; 3];
                let mut j0 = [0.0; 3];
                let mut j1 = [0.0; 3];
                let mut j2 = [0.0; 3];
                for k in 0..8 {
                    let pk = nodes[elem[k]];
                    x_cur = add3(x_cur, scale3(pk, n[k]));
                    j0 = add3(j0, scale3(pk, dn[k][0]));
                    j1 = add3(j1, scale3(pk, dn[k][1]));
                    j2 = add3(j2, scale3(pk, dn[k][2]));
                }
                let diff = sub3(p, x_cur);
                last_err = norm3(diff);
                if last_err <= 1e-10 * elem_scale.max(1e-12) {
                    break;
                }
                let delta = solve_3x3_cols(j0, j1, j2, diff)?;
                xi += delta[0].clamp(-1.5, 1.5);
                eta += delta[1].clamp(-1.5, 1.5);
                zeta += delta[2].clamp(-1.5, 1.5);
                if xi.abs() > 3.0 || eta.abs() > 3.0 || zeta.abs() > 3.0 {
                    return None;
                }
            }
            if xi.abs() > 1.0 + NAT_TOL
                || eta.abs() > 1.0 + NAT_TOL
                || zeta.abs() > 1.0 + NAT_TOL
                || last_err > res_tol
            {
                return None;
            }
            let (n, _) = c3d8_shape_and_derivs(xi, eta, zeta);
            let mut val = 0.0;
            for k in 0..8 {
                val += n[k] * node_field[elem[k]];
            }
            Some(val)
        }
        ElementKind::C3D20 => {
            let (mut xi, mut eta, mut zeta) = (0.0_f64, 0.0_f64, 0.0_f64);
            let mut last_err = f64::INFINITY;
            for _ in 0..8 {
                let (n, dn) = c3d20_shape_and_derivs(xi, eta, zeta);
                let mut x_cur = [0.0; 3];
                let mut j0 = [0.0; 3];
                let mut j1 = [0.0; 3];
                let mut j2 = [0.0; 3];
                for k in 0..20 {
                    let pk = nodes[elem[k]];
                    x_cur = add3(x_cur, scale3(pk, n[k]));
                    j0 = add3(j0, scale3(pk, dn[k][0]));
                    j1 = add3(j1, scale3(pk, dn[k][1]));
                    j2 = add3(j2, scale3(pk, dn[k][2]));
                }
                let diff = sub3(p, x_cur);
                last_err = norm3(diff);
                if last_err <= 1e-10 * elem_scale.max(1e-12) {
                    break;
                }
                let delta = solve_3x3_cols(j0, j1, j2, diff)?;
                xi += delta[0].clamp(-1.5, 1.5);
                eta += delta[1].clamp(-1.5, 1.5);
                zeta += delta[2].clamp(-1.5, 1.5);
                if xi.abs() > 3.0 || eta.abs() > 3.0 || zeta.abs() > 3.0 {
                    return None;
                }
            }
            if xi.abs() > 1.0 + NAT_TOL
                || eta.abs() > 1.0 + NAT_TOL
                || zeta.abs() > 1.0 + NAT_TOL
                || last_err > res_tol
            {
                return None;
            }
            let (n, _) = c3d20_shape_and_derivs(xi, eta, zeta);
            let mut val = 0.0;
            for k in 0..20 {
                val += n[k] * node_field[elem[k]];
            }
            Some(val)
        }
    }
}

/// Sample a 3D FEA field from `mesh` and `result` onto an axis-aligned 2D cut plane,
/// accelerated by per-element AABB bounds and a 32x32 spatial bin grid.
pub fn sample_fea_slice(
    mesh: &ElementMesh,
    result: &FeaSolveResult,
    opts: &FeaSliceOptions,
) -> Result<SliceGrid2D> {
    mesh.validate()?;
    let lc = resolve_load_case(result, opts.load_case.as_deref())?;
    let node_field = extract_nodal_field(mesh, lc, opts.field)?;

    let (u_axis, v_axis, n_axis, u_lbl, v_lbl, n_name) = plane_axes(opts.plane);
    let n_lo = mesh.bbox_min[n_axis];
    let n_hi = mesh.bbox_max[n_axis];
    let n_span = (n_hi - n_lo).abs();
    let offset = opts.offset.unwrap_or(0.5 * (n_lo + n_hi));

    if !offset.is_finite() {
        return Err(FeaError::PostProcess(format!(
            "slice offset along {n_name} must be finite, got {offset}"
        )));
    }
    let plane_tol = 1e-6 * n_span.max(1.0);
    if offset < n_lo - plane_tol || offset > n_hi + plane_tol {
        return Err(FeaError::PostProcess(format!(
            "slice offset {n_name}={offset:.6} lies outside ElementMesh bounds [{n_lo:.6}, {n_hi:.6}]"
        )));
    }

    let u_lo = mesh.bbox_min[u_axis];
    let u_hi = mesh.bbox_max[u_axis];
    let v_lo = mesh.bbox_min[v_axis];
    let v_hi = mesh.bbox_max[v_axis];
    let u_span = (u_hi - u_lo).abs();
    let v_span = (v_hi - v_lo).abs();
    if u_span <= 1e-15 || v_span <= 1e-15 {
        return Err(FeaError::PostProcess(
            "ElementMesh cross-section has degenerate 2D bounding extent".into(),
        ));
    }

    // Collect elements whose 3D AABB straddles the cut plane (with small curve tolerance).
    let aabb_n_pad = 1e-4 * n_span.max(1e-6);
    let aabb_uv_pad = 1e-4 * u_span.max(v_span).max(1e-6);
    let mut cands: Vec<SliceElemCand> = Vec::new();
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let mut emin = [f64::INFINITY; 3];
        let mut emax = [f64::NEG_INFINITY; 3];
        for &ni in elem {
            let p = mesh.nodes[ni];
            for k in 0..3 {
                emin[k] = emin[k].min(p[k]);
                emax[k] = emax[k].max(p[k]);
            }
        }
        if offset < emin[n_axis] - aabb_n_pad || offset > emax[n_axis] + aabb_n_pad {
            continue;
        }
        let scale = norm3(sub3(emax, emin)).max(1e-12);
        cands.push(SliceElemCand {
            elem_idx: ei,
            u_min: emin[u_axis] - aabb_uv_pad,
            u_max: emax[u_axis] + aabb_uv_pad,
            v_min: emin[v_axis] - aabb_uv_pad,
            v_max: emax[v_axis] + aabb_uv_pad,
            scale,
        });
    }

    if cands.is_empty() {
        return Err(FeaError::PostProcess(format!(
            "slice plane {n_name}={offset:.6} intersected 0 elements"
        )));
    }

    const BIN_N: usize = 32;
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); BIN_N * BIN_N];
    for (ci, c) in cands.iter().enumerate() {
        let bx0 = (((c.u_min - u_lo) / u_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        let bx1 = (((c.u_max - u_lo) / u_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        let by0 = (((c.v_min - v_lo) / v_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        let by1 = (((c.v_max - v_lo) / v_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                bins[by * BIN_N + bx].push(ci);
            }
        }
    }

    let (nx, ny) = resolve_grid_dims(opts.grid_nx, opts.grid_ny, u_span, v_span);
    let mut values: Vec<Option<f64>> = vec![None; nx * ny];
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    let mut covered = 0usize;
    let mut hit_cand = vec![false; cands.len()];
    let clamp_non_neg = opts.field.is_non_negative();

    for iy in 0..ny {
        let pv = v_lo + ((iy as f64) + 0.5) / (ny as f64) * v_span;
        let by = (((pv - v_lo) / v_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        for ix in 0..nx {
            let pu = u_lo + ((ix as f64) + 0.5) / (nx as f64) * u_span;
            let bx = (((pu - u_lo) / u_span) * (BIN_N as f64))
                .floor()
                .clamp(0.0, (BIN_N - 1) as f64) as usize;

            let mut p = [0.0; 3];
            p[u_axis] = pu;
            p[v_axis] = pv;
            p[n_axis] = offset;

            for &ci in &bins[by * BIN_N + bx] {
                let c = &cands[ci];
                if pu < c.u_min || pu > c.u_max || pv < c.v_min || pv > c.v_max {
                    continue;
                }
                let elem = &mesh.elements[c.elem_idx];
                if let Some(mut v) =
                    eval_field_in_element(mesh.kind, &mesh.nodes, elem, &node_field, p, c.scale)
                {
                    if v.is_finite() {
                        if clamp_non_neg {
                            v = v.max(0.0);
                        }
                        values[iy * nx + ix] = Some(v);
                        min_val = min_val.min(v);
                        max_val = max_val.max(v);
                        covered += 1;
                        hit_cand[ci] = true;
                        break;
                    }
                }
            }
        }
    }

    if covered == 0 || !min_val.is_finite() || !max_val.is_finite() {
        return Err(FeaError::PostProcess(format!(
            "slice plane {n_name}={offset:.6} covered 0 valid solid samples"
        )));
    }
    let intersected_cells = hit_cand.iter().filter(|&&h| h).count();

    Ok(SliceGrid2D {
        plane: opts.plane,
        offset,
        quantity_label: opts.field.label().to_string(),
        quantity_short_name: opts.field.short_name().to_string(),
        u_label: u_lbl.to_string(),
        v_label: v_lbl.to_string(),
        u_bounds: (u_lo, u_hi),
        v_bounds: (v_lo, v_hi),
        nx,
        ny,
        values,
        min_value: min_val,
        max_value: max_val,
        covered_samples: covered,
        intersected_cells,
    })
}

/// Render a sampled FEA 2D cross-section [`SliceGrid2D`] to deterministic vector SVG with
/// colorbar, engineering units, and plane annotations via `forma_cae::slice`.
pub fn render_fea_slice_svg(grid: &SliceGrid2D, opts: &FeaSliceOptions) -> Result<String> {
    let render_opts = SliceRenderOptions {
        title: opts.title.clone(),
        width: opts.width,
        height: opts.height,
        colormap: opts.colormap,
        value_range: opts.value_range,
    };
    Ok(render_slice_grid_2d_svg(grid, &render_opts)?)
}

/// Render a sampled FEA 2D cross-section [`SliceGrid2D`] to deterministic RGBA PNG bytes
/// with colorbar, engineering units, and plane annotations via `forma_cae::slice`.
pub fn render_fea_slice_png(grid: &SliceGrid2D, opts: &FeaSliceOptions) -> Result<Vec<u8>> {
    // Sanitize Unicode degree symbol to ASCII `deg` for 5x7 bitmap font cleanliness.
    let mut ascii_grid = grid.clone();
    ascii_grid.quantity_label = sanitize_bitmap_text(&ascii_grid.quantity_label);
    ascii_grid.quantity_short_name = sanitize_bitmap_text(&ascii_grid.quantity_short_name);
    let render_opts = SliceRenderOptions {
        title: opts.title.as_deref().map(sanitize_bitmap_text),
        width: opts.width,
        height: opts.height,
        colormap: opts.colormap,
        value_range: opts.value_range,
    };
    Ok(render_slice_grid_2d_png(&ascii_grid, &render_opts)?)
}

// ============================================================================
// Shared Chart Drawing Primitives (Collision-Free Ticks, Legends, Polylines)
// ============================================================================

struct CurveSeries<'a> {
    label: String,
    rgba: [u8; 4],
    hex: &'a str,
    dashed: bool,
    points: Vec<(f64, f64)>,
}

fn filter_spaced_x_ticks<'a>(
    ticks: &'a [(f64, String)],
    map_x: impl Fn(f64) -> f64,
    char_px: f64,
    min_gap: f64,
) -> Vec<(f64, f64, &'a str)> {
    let mut kept: Vec<(f64, f64, &'a str)> = Vec::with_capacity(ticks.len());
    let mut prev_right = f64::NEG_INFINITY;
    for (xv, lbl) in ticks {
        let px = map_x(*xv);
        let half_w = (lbl.chars().count() as f64) * char_px * 0.5;
        let left = px - half_w;
        if left >= prev_right + min_gap {
            kept.push((*xv, px, lbl.as_str()));
            prev_right = px + half_w;
        }
    }
    kept
}

fn write_svg_curve_segments(
    svg: &mut String,
    points: &[(f64, f64)],
    map_x: impl Fn(f64) -> f64,
    map_y: impl Fn(f64) -> f64,
    color_hex: &str,
    dashed: bool,
) {
    let mut seg: Vec<(f64, f64)> = Vec::new();
    let flush = |svg: &mut String, seg: &mut Vec<(f64, f64)>| {
        if seg.len() >= 2 {
            let mut pts_str = String::with_capacity(seg.len() * 14);
            for (idx, &(px, py)) in seg.iter().enumerate() {
                if idx > 0 {
                    pts_str.push(' ');
                }
                let _ = write!(pts_str, "{px:.1},{py:.1}");
            }
            if dashed {
                let _ = writeln!(
                    svg,
                    "<polyline points=\"{pts_str}\" fill=\"none\" stroke=\"{color_hex}\" stroke-width=\"2.2\" stroke-dasharray=\"7,4\" stroke-linejoin=\"round\"/>"
                );
            } else {
                let _ = writeln!(
                    svg,
                    "<polyline points=\"{pts_str}\" fill=\"none\" stroke=\"{color_hex}\" stroke-width=\"2.2\" stroke-linejoin=\"round\"/>"
                );
            }
        } else if seg.len() == 1 {
            let (px, py) = seg[0];
            let _ = writeln!(
                svg,
                "<circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"3.5\" fill=\"{color_hex}\"/>"
            );
        }
        seg.clear();
    };
    for &(x, y) in points {
        if x.is_finite() && y.is_finite() {
            seg.push((map_x(x), map_y(y)));
        } else {
            flush(svg, &mut seg);
        }
    }
    flush(svg, &mut seg);
}

fn draw_canvas_curve(
    canvas: &mut RgbaCanvas,
    points: &[(f64, f64)],
    map_x: impl Fn(f64) -> f64,
    map_y: impl Fn(f64) -> f64,
    color: [u8; 4],
    dashed: bool,
    markers: bool,
) {
    let mut prev: Option<(f64, f64)> = None;
    for &(x, y) in points {
        if x.is_finite() && y.is_finite() {
            let cur = (map_x(x), map_y(y));
            if let Some((px, py)) = prev {
                if dashed {
                    canvas.draw_dashed_line((px, py), cur, 2, (7.0, 4.0), color);
                } else {
                    canvas.draw_line(px, py, cur.0, cur.1, 2, color);
                }
            }
            if markers {
                canvas.fill_circle(cur.0.round() as i32, cur.1.round() as i32, 3, color);
            }
            prev = Some(cur);
        } else {
            prev = None;
        }
    }
}

struct LegendItem<'a> {
    label: String,
    rgba: [u8; 4],
    hex: &'a str,
    dashed: bool,
    is_band: bool,
}

fn write_svg_inline_legend(
    svg: &mut String,
    chart_w: usize,
    ly: f64,
    font_size: f64,
    items: &[LegendItem<'_>],
) {
    if items.is_empty() {
        return;
    }
    let char_w = font_size * 0.62;
    let gap = 16.0;
    let item_widths: Vec<f64> = items
        .iter()
        .map(|it| 22.0 + (it.label.chars().count() as f64) * char_w)
        .collect();
    let total_w: f64 =
        item_widths.iter().sum::<f64>() + gap * ((items.len().saturating_sub(1)) as f64);
    let mut lx = ((chart_w as f64 - total_w) * 0.5).max(8.0);
    for (item, item_w) in items.iter().zip(item_widths) {
        let line_y = ly - font_size * 0.32;
        if item.is_band {
            let _ = writeln!(
                svg,
                "<rect x=\"{lx:.1}\" y=\"{:.1}\" width=\"16\" height=\"8\" fill=\"{}\" fill-opacity=\"0.25\" stroke=\"{}\" stroke-width=\"1\"/>",
                line_y - 4.0,
                item.hex,
                item.hex
            );
        } else if item.dashed {
            let _ = writeln!(
                svg,
                "<line x1=\"{lx:.1}\" y1=\"{line_y:.1}\" x2=\"{:.1}\" y2=\"{line_y:.1}\" stroke=\"{}\" stroke-width=\"2.2\" stroke-dasharray=\"5,3\"/>",
                lx + 16.0,
                item.hex
            );
        } else {
            let _ = writeln!(
                svg,
                "<line x1=\"{lx:.1}\" y1=\"{line_y:.1}\" x2=\"{:.1}\" y2=\"{line_y:.1}\" stroke=\"{}\" stroke-width=\"2.2\"/>",
                lx + 16.0,
                item.hex
            );
        }
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{ly:.1}\" font-family=\"monospace,sans-serif\" font-size=\"{font_size:.1}\" fill=\"#1e293b\">{}</text>",
            lx + 20.0,
            escape_xml(&item.label)
        );
        lx += item_w + gap;
    }
}

fn draw_canvas_inline_legend(
    canvas: &mut RgbaCanvas,
    chart_w: usize,
    y: i32,
    items: &[LegendItem<'_>],
) {
    if items.is_empty() {
        return;
    }
    let gap = 14;
    let labels: Vec<String> = items
        .iter()
        .map(|it| sanitize_bitmap_text(&it.label))
        .collect();
    let item_widths: Vec<i32> = labels
        .iter()
        .map(|l| 22 + (l.chars().count() as i32) * 6)
        .collect();
    let total_w: i32 = item_widths.iter().sum::<i32>() + gap * ((items.len() as i32) - 1).max(0);
    let mut lx = ((chart_w as i32 - total_w) / 2).max(8);
    for ((item, lbl), item_w) in items.iter().zip(labels.iter()).zip(item_widths) {
        let line_y = (y + 3) as f64;
        if item.is_band {
            let mut band_c = item.rgba;
            band_c[3] = 72;
            canvas.fill_rect(lx, y, 16, 7, band_c);
            canvas.stroke_rect(lx, y, 16, 7, item.rgba);
        } else if item.dashed {
            canvas.draw_dashed_line(
                (lx as f64, line_y),
                ((lx + 16) as f64, line_y),
                2,
                (5.0, 3.0),
                item.rgba,
            );
        } else {
            canvas.draw_line(lx as f64, line_y, (lx + 16) as f64, line_y, 2, item.rgba);
        }
        canvas.draw_text(lx + 20, y, lbl, 1, TEXT_COLOR);
        lx += item_w + gap;
    }
}

// ============================================================================
// GCI Mesh Refinement Convergence Charts (Zero Coupling to `forma_fea::gci`)
// ============================================================================

/// Generic mesh-refinement convergence series for headless GCI SVG & PNG charts.
///
/// Construct directly from level slices or via [`GciChartSeries::from_gci_metric`] using
/// `forma_cae::gci::GciMetric` (zero coupling to `forma_fea::gci`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GciChartSeries {
    pub name: String,
    pub unit: String,
    /// Characteristic mesh edge sizes `h` per refinement level (strictly positive).
    pub h_values: Vec<f64>,
    /// Optional DOF counts corresponding 1-to-1 with `h_values` (shown on level annotations).
    #[serde(default)]
    pub dof_counts: Vec<usize>,
    /// Primary FEA response values corresponding 1-to-1 with `h_values` (in display `unit`).
    pub metric_values: Vec<f64>,
    /// Richardson-extrapolated continuum estimate (`h -> 0`).
    pub extrapolated: f64,
    /// Fine-grid Grid Convergence Index (`GCI_fine`) in percent.
    pub gci_fine_pct: f64,
    /// Optional apparent order of accuracy `p` shown in legend/subtitle.
    #[serde(default)]
    pub apparent_order: Option<f64>,
    /// Optional target GCI percentage threshold.
    #[serde(default)]
    pub target_gci_pct: Option<f64>,
}

impl GciChartSeries {
    /// Construct a [`GciChartSeries`] directly from a [`forma_cae::gci::GciMetric`] and
    /// optional per-level DOF counts ordered `[coarse, medium, fine]`.
    pub fn from_gci_metric(metric: &GciMetric, dof_counts: Option<&[usize]>) -> Self {
        Self::from_gci_metric_scaled(metric, 1.0, &metric.unit, dof_counts)
    }

    /// Construct a [`GciChartSeries`] from a [`forma_cae::gci::GciMetric`] while scaling metric
    /// values and Richardson extrapolation into display engineering units (e.g. `m -> mm` with `1e3`).
    pub fn from_gci_metric_scaled(
        metric: &GciMetric,
        value_scale: f64,
        display_unit: &str,
        dof_counts: Option<&[usize]>,
    ) -> Self {
        Self {
            name: metric.name.clone(),
            unit: display_unit.to_string(),
            h_values: metric.grid_spacings.to_vec(),
            dof_counts: dof_counts.map(|s| s.to_vec()).unwrap_or_default(),
            metric_values: metric.values.iter().map(|&v| v * value_scale).collect(),
            extrapolated: metric.phi_ext * value_scale,
            gci_fine_pct: metric.gci_fine_pct,
            apparent_order: Some(metric.apparent_order),
            target_gci_pct: Some(metric.target_gci_pct),
        }
    }
}

struct PreparedGciChart {
    points: Vec<(f64, f64, Option<usize>)>,
    x_min: f64,
    x_max: f64,
    x_ticks: Vec<(f64, String)>,
    y_min: f64,
    y_max: f64,
    y_ticks: Vec<f64>,
    ext: f64,
    band_lo: f64,
    band_hi: f64,
    x_label: String,
    y_label: String,
    legend_items: Vec<LegendItem<'static>>,
}

fn prepare_gci_chart(series: &GciChartSeries, opts: &ChartOptions) -> Result<PreparedGciChart> {
    validate_dimensions(opts.width, opts.height)?;
    if series.h_values.is_empty() || series.h_values.len() != series.metric_values.len() {
        return Err(FeaError::PostProcess(format!(
            "GciChartSeries '{}' must have equal non-empty h_values ({}) and metric_values ({})",
            series.name,
            series.h_values.len(),
            series.metric_values.len()
        )));
    }
    if !series.extrapolated.is_finite()
        || !series.gci_fine_pct.is_finite()
        || series.gci_fine_pct < 0.0
    {
        return Err(FeaError::PostProcess(format!(
            "GciChartSeries '{}' has invalid extrapolated ({}) or gci_fine_pct ({})",
            series.name, series.extrapolated, series.gci_fine_pct
        )));
    }

    let mut points: Vec<(f64, f64, Option<usize>)> = Vec::with_capacity(series.h_values.len());
    for (idx, (&h, &v)) in series
        .h_values
        .iter()
        .zip(series.metric_values.iter())
        .enumerate()
    {
        if !h.is_finite() || h <= 0.0 || !v.is_finite() {
            return Err(FeaError::PostProcess(format!(
                "GciChartSeries '{}' contains invalid sample at index {idx}: h={h}, val={v}",
                series.name
            )));
        }
        let dofs = series.dof_counts.get(idx).copied();
        points.push((h, v, dofs));
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));

    let h_max = points.last().map(|p| p.0).unwrap_or(1.0);
    let (x_min, x_max, raw_x_ticks) = nice_ticks(0.0, h_max * 1.08, 5);
    let x_min = x_min.min(0.0);
    let x_ticks: Vec<(f64, String)> = raw_x_ticks
        .into_iter()
        .filter(|&t| t >= x_min - 1e-12 && t <= x_max + 1e-12)
        .map(|t| (t, format_tick(t)))
        .collect();

    let band_half = (series.gci_fine_pct / 100.0) * series.extrapolated.abs();
    let band_lo = series.extrapolated - band_half;
    let band_hi = series.extrapolated + band_half;

    let mut y_lo = series.extrapolated.min(band_lo);
    let mut y_hi = series.extrapolated.max(band_hi);
    for &(_, v, _) in &points {
        y_lo = y_lo.min(v);
        y_hi = y_hi.max(v);
    }
    let y_pad = (y_hi - y_lo).abs() * 0.12;
    let (y_min, y_max, y_ticks) = nice_ticks(y_lo - y_pad, y_hi + y_pad, 5);

    let y_label = opts.y_label.clone().unwrap_or_else(|| {
        if series.unit.is_empty() {
            series.name.clone()
        } else {
            format!("{} ({})", series.name, series.unit)
        }
    });
    let x_label = opts
        .x_label
        .clone()
        .unwrap_or_else(|| "Mesh Size h (m) [0 = continuum]".to_string());

    let ext_lbl = if let Some(p) = series.apparent_order {
        format!(
            "Richardson ext={} (p={:.2})",
            format_tick(series.extrapolated),
            p
        )
    } else {
        format!("Richardson ext={}", format_tick(series.extrapolated))
    };
    let band_lbl = format!("GCI_fine={:.2}%", series.gci_fine_pct);

    let legend_items = vec![
        LegendItem {
            label: series.name.clone(),
            rgba: PALETTE[0].0,
            hex: PALETTE[0].1,
            dashed: false,
            is_band: false,
        },
        LegendItem {
            label: ext_lbl,
            rgba: TOL_COLOR,
            hex: "#b45309",
            dashed: true,
            is_band: false,
        },
        LegendItem {
            label: band_lbl,
            rgba: PALETTE[5].0,
            hex: PALETTE[5].1,
            dashed: false,
            is_band: true,
        },
    ];

    Ok(PreparedGciChart {
        points,
        x_min,
        x_max: x_max.max(h_max * 1.05),
        x_ticks,
        y_min,
        y_max,
        y_ticks,
        ext: series.extrapolated,
        band_lo,
        band_hi,
        x_label,
        y_label,
        legend_items,
    })
}

/// Render a deterministic vector SVG mesh-refinement `Grid Convergence Index (GCI)` chart
/// showing mesh size `h` vs primary FEA metric, Richardson extrapolation (`h -> 0`), and GCI band.
pub fn render_gci_chart_svg(series: &GciChartSeries, opts: &ChartOptions) -> Result<String> {
    let prep = prepare_gci_chart(series, opts)?;
    let w = opts.width;
    let h = opts.height;
    let pad_l = 84.0_f64;
    let pad_r = 32.0_f64;
    let pad_t = if opts.show_legend { 56.0_f64 } else { 40.0_f64 };
    let pad_b = 56.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(24.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(24.0);

    let map_x = |x: f64| -> f64 {
        pad_l + ((x - prep.x_min) / (prep.x_max - prep.x_min).max(1e-12)) * plot_w
    };
    let map_y = |y: f64| -> f64 {
        pad_t + (1.0 - (y - prep.y_min) / (prep.y_max - prep.y_min).max(1e-12)) * plot_h
    };

    let mut svg = String::with_capacity(4096);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">"
    );
    let _ = writeln!(svg, "<rect width=\"{w}\" height=\"{h}\" fill=\"#fcfdff\"/>");
    let _ = writeln!(
        svg,
        "<rect x=\"{pad_l:.1}\" y=\"{pad_t:.1}\" width=\"{plot_w:.1}\" height=\"{plot_h:.1}\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>"
    );
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"22\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"14\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        w as f64 * 0.5,
        escape_xml(&opts.title)
    );
    if opts.show_legend {
        write_svg_inline_legend(&mut svg, w, 40.0, 10.0, &prep.legend_items);
    }

    // Y gridlines & ticks
    for &yt in &prep.y_ticks {
        let py = map_y(yt);
        if opts.show_grid {
            let _ = writeln!(
                svg,
                "<line x1=\"{pad_l:.1}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"#e2e8f0\" stroke-width=\"1\"/>",
                pad_l + plot_w
            );
        }
        let _ = writeln!(
            svg,
            "<line x1=\"{:.1}\" y1=\"{py:.1}\" x2=\"{pad_l:.1}\" y2=\"{py:.1}\" stroke=\"#475569\" stroke-width=\"1\"/>",
            pad_l - 5.0
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
            pad_l - 8.0,
            py + 3.5,
            escape_xml(&format_tick(yt))
        );
    }

    // X gridlines & collision-free ticks
    for (_, px, lbl) in filter_spaced_x_ticks(&prep.x_ticks, map_x, 6.4, 10.0) {
        if opts.show_grid {
            let _ = writeln!(
                svg,
                "<line x1=\"{px:.1}\" y1=\"{pad_t:.1}\" x2=\"{px:.1}\" y2=\"{:.1}\" stroke=\"#e2e8f0\" stroke-width=\"1\"/>",
                pad_t + plot_h
            );
        }
        let _ = writeln!(
            svg,
            "<line x1=\"{px:.1}\" y1=\"{:.1}\" x2=\"{px:.1}\" y2=\"{:.1}\" stroke=\"#475569\" stroke-width=\"1\"/>",
            pad_t + plot_h,
            pad_t + plot_h + 5.0
        );
        let _ = writeln!(
            svg,
            "<text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
            pad_t + plot_h + 17.0,
            escape_xml(lbl)
        );
    }

    // Shaded GCI uncertainty band around Richardson-extrapolated value
    let by_top = map_y(prep.band_hi).clamp(pad_t, pad_t + plot_h);
    let by_bot = map_y(prep.band_lo).clamp(pad_t, pad_t + plot_h);
    let band_h = (by_bot - by_top).max(1.5);
    let _ = writeln!(
        svg,
        "<rect x=\"{pad_l:.1}\" y=\"{by_top:.1}\" width=\"{plot_w:.1}\" height=\"{band_h:.1}\" fill=\"{}\" fill-opacity=\"0.16\"/>",
        PALETTE[5].1
    );

    // Horizontal dashed Richardson extrapolation line + continuum (h=0) diamond marker
    let ext_y = map_y(prep.ext);
    let x0 = map_x(0.0);
    let _ = writeln!(
        svg,
        "<line x1=\"{pad_l:.1}\" y1=\"{ext_y:.1}\" x2=\"{:.1}\" y2=\"{ext_y:.1}\" stroke=\"#b45309\" stroke-width=\"1.8\" stroke-dasharray=\"6,4\"/>",
        pad_l + plot_w
    );
    let _ = writeln!(
        svg,
        "<polygon points=\"{x0:.1},{:.1} {:.1},{ext_y:.1} {x0:.1},{:.1} {:.1},{ext_y:.1}\" fill=\"#b45309\"/>",
        ext_y - 4.5,
        x0 + 4.5,
        ext_y + 4.5,
        x0 - 4.5
    );

    // Refinement convergence curve + level markers & optional DOF annotations
    let xy_pts: Vec<(f64, f64)> = prep.points.iter().map(|&(hx, vy, _)| (hx, vy)).collect();
    write_svg_curve_segments(&mut svg, &xy_pts, map_x, map_y, PALETTE[0].1, false);
    for &(hx, vy, dofs) in &prep.points {
        let px = map_x(hx);
        let py = map_y(vy);
        let _ = writeln!(
            svg,
            "<circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"4\" fill=\"{}\" stroke=\"#ffffff\" stroke-width=\"1.2\"/>",
            PALETTE[0].1
        );
        if let Some(d) = dofs {
            let lbl_y = if py - 10.0 > pad_t + 10.0 {
                py - 9.0
            } else {
                py + 15.0
            };
            let _ = writeln!(
                svg,
                "<text x=\"{px:.1}\" y=\"{lbl_y:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"9\" fill=\"#334155\">{d} DOF</text>"
            );
        }
    }

    // Axes border & titles
    let _ = writeln!(
        svg,
        "<polyline points=\"{pad_l:.1},{pad_t:.1} {pad_l:.1},{:.1} {:.1},{:.1}\" fill=\"none\" stroke=\"#334155\" stroke-width=\"1.5\"/>",
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h
    );
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"11\" font-weight=\"600\" fill=\"#1e293b\">{}</text>",
        pad_l + plot_w * 0.5,
        h as f64 - 14.0,
        escape_xml(&prep.x_label)
    );
    let _ = writeln!(
        svg,
        "<text x=\"16\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"11\" font-weight=\"600\" fill=\"#1e293b\" transform=\"rotate(-90 16 {:.1})\">{}</text>",
        pad_t + plot_h * 0.5,
        pad_t + plot_h * 0.5,
        escape_xml(&prep.y_label)
    );
    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Render a deterministic raster PNG mesh-refinement `Grid Convergence Index (GCI)` chart.
pub fn render_gci_chart_png(series: &GciChartSeries, opts: &ChartOptions) -> Result<Vec<u8>> {
    let prep = prepare_gci_chart(series, opts)?;
    let w = opts.width;
    let h = opts.height;
    let mut canvas = RgbaCanvas::new(w, h, BG_COLOR);

    let pad_l = 84.0_f64;
    let pad_r = 32.0_f64;
    let pad_t = if opts.show_legend { 56.0_f64 } else { 40.0_f64 };
    let pad_b = 56.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(24.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(24.0);

    let map_x = |x: f64| -> f64 {
        pad_l + ((x - prep.x_min) / (prep.x_max - prep.x_min).max(1e-12)) * plot_w
    };
    let map_y = |y: f64| -> f64 {
        pad_t + (1.0 - (y - prep.y_min) / (prep.y_max - prep.y_min).max(1e-12)) * plot_h
    };

    canvas.fill_rect(
        pad_l.round() as i32,
        pad_t.round() as i32,
        plot_w.round() as i32,
        plot_h.round() as i32,
        PLOT_BG_COLOR,
    );
    canvas.draw_text_center(
        (w / 2) as i32,
        8,
        &sanitize_bitmap_text(&opts.title),
        2,
        TEXT_COLOR,
    );
    if opts.show_legend {
        draw_canvas_inline_legend(&mut canvas, w, 30, &prep.legend_items);
    }

    // Y gridlines & ticks
    for &yt in &prep.y_ticks {
        let py = map_y(yt);
        if opts.show_grid {
            canvas.draw_line(pad_l, py, pad_l + plot_w, py, 1, GRID_COLOR);
        }
        canvas.draw_line(pad_l - 4.0, py, pad_l, py, 1, AXIS_COLOR);
        canvas.draw_text_right(
            pad_l.round() as i32 - 8,
            py.round() as i32 - 3,
            &format_tick(yt),
            1,
            MUTED_TEXT_COLOR,
        );
    }

    // X gridlines & collision-free ticks
    for (_, px, lbl) in filter_spaced_x_ticks(&prep.x_ticks, map_x, 6.0, 10.0) {
        if opts.show_grid {
            canvas.draw_line(px, pad_t, px, pad_t + plot_h, 1, GRID_COLOR);
        }
        canvas.draw_line(px, pad_t + plot_h, px, pad_t + plot_h + 4.0, 1, AXIS_COLOR);
        canvas.draw_text_center(
            px.round() as i32,
            (pad_t + plot_h).round() as i32 + 10,
            lbl,
            1,
            MUTED_TEXT_COLOR,
        );
    }

    // Shaded GCI uncertainty band
    let by_top = map_y(prep.band_hi).clamp(pad_t, pad_t + plot_h).round() as i32;
    let by_bot = map_y(prep.band_lo).clamp(pad_t, pad_t + plot_h).round() as i32;
    let band_h = (by_bot - by_top).max(2);
    let mut band_c = PALETTE[5].0;
    band_c[3] = 48;
    canvas.fill_rect(pad_l.round() as i32, by_top, plot_w.round() as i32, band_h, band_c);

    // Dashed Richardson extrapolation line + continuum marker at h = 0
    let ext_y = map_y(prep.ext);
    canvas.draw_dashed_line(
        (pad_l, ext_y),
        (pad_l + plot_w, ext_y),
        2,
        (6.0, 4.0),
        TOL_COLOR,
    );
    canvas.fill_circle(map_x(0.0).round() as i32, ext_y.round() as i32, 4, TOL_COLOR);

    // Convergence curve & level dots
    let xy_pts: Vec<(f64, f64)> = prep.points.iter().map(|&(hx, vy, _)| (hx, vy)).collect();
    draw_canvas_curve(&mut canvas, &xy_pts, map_x, map_y, PALETTE[0].0, false, true);

    // Axes borders & labels
    canvas.draw_line(pad_l, pad_t, pad_l, pad_t + plot_h, 2, AXIS_COLOR);
    canvas.draw_line(
        pad_l,
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h,
        2,
        AXIS_COLOR,
    );
    canvas.draw_text_center(
        (pad_l + plot_w * 0.5).round() as i32,
        h as i32 - 18,
        &sanitize_bitmap_text(&prep.x_label),
        1,
        TEXT_COLOR,
    );
    canvas.draw_text_vertical(
        10,
        (pad_t + plot_h * 0.5).round() as i32,
        &sanitize_bitmap_text(&prep.y_label),
        1,
        TEXT_COLOR,
    );

    Ok(canvas.encode_png())
}

// ============================================================================
// Parametric Sweep Multi-Metric Trade-off Charts (SVG & PNG)
// ============================================================================

struct SweepPanelData {
    left_label: String,
    left_curves: Vec<CurveSeries<'static>>,
    y1_min: f64,
    y1_max: f64,
    y1_ticks: Vec<f64>,
    left_ref_line: Option<(f64, String)>,
    right_label: String,
    right_curves: Vec<CurveSeries<'static>>,
    y2_min: f64,
    y2_max: f64,
    y2_ticks: Vec<f64>,
}

struct PreparedSweepChart {
    x_min: f64,
    x_max: f64,
    x_ticks: Vec<(f64, String)>,
    x_label: String,
    panels: Vec<SweepPanelData>,
}

fn prepare_sweep_panel(
    left_label: String,
    left_curves: Vec<CurveSeries<'static>>,
    left_ref_line: Option<(f64, String)>,
    right_label: String,
    right_curves: Vec<CurveSeries<'static>>,
) -> SweepPanelData {
    let mut y1_lo = f64::INFINITY;
    let mut y1_hi = f64::NEG_INFINITY;
    for c in &left_curves {
        for &(_, y) in &c.points {
            if y.is_finite() {
                y1_lo = y1_lo.min(y);
                y1_hi = y1_hi.max(y);
            }
        }
    }
    if let Some((ref_v, _)) = left_ref_line {
        if ref_v.is_finite() {
            y1_lo = y1_lo.min(ref_v);
            y1_hi = y1_hi.max(ref_v);
        }
    }
    let (y1_min, y1_max, y1_ticks) = if y1_lo.is_finite() && y1_hi.is_finite() {
        let pad = (y1_hi - y1_lo).abs() * 0.08;
        let lo = if y1_lo >= 0.0 {
            (y1_lo - pad).max(0.0)
        } else {
            y1_lo - pad
        };
        nice_ticks(lo, y1_hi + pad, 4)
    } else {
        (0.0, 1.0, vec![0.0, 0.5, 1.0])
    };

    let mut y2_lo = f64::INFINITY;
    let mut y2_hi = f64::NEG_INFINITY;
    for c in &right_curves {
        for &(_, y) in &c.points {
            if y.is_finite() {
                y2_lo = y2_lo.min(y);
                y2_hi = y2_hi.max(y);
            }
        }
    }
    let (y2_min, y2_max, y2_ticks) = if y2_lo.is_finite() && y2_hi.is_finite() {
        let pad = (y2_hi - y2_lo).abs() * 0.08;
        let lo = if y2_lo >= 0.0 {
            (y2_lo - pad).max(0.0)
        } else {
            y2_lo - pad
        };
        nice_ticks(lo, y2_hi + pad, 4)
    } else {
        (0.0, 1.0, vec![0.0, 0.5, 1.0])
    };

    SweepPanelData {
        left_label,
        left_curves,
        y1_min,
        y1_max,
        y1_ticks,
        left_ref_line,
        right_label,
        right_curves,
        y2_min,
        y2_max,
        y2_ticks,
    }
}

fn prepare_sweep_chart(report: &FeaSweepReport, opts: &ChartOptions) -> Result<PreparedSweepChart> {
    validate_dimensions(opts.width, opts.height)?;
    if report.points.is_empty() || report.succeeded_points == 0 {
        return Err(FeaError::PostProcess(
            "cannot render FEA sweep chart with zero succeeded design points".into(),
        ));
    }

    let single_numeric_param: Option<&str> = if report.param_names.len() == 1 {
        let pname = report.param_names[0].as_str();
        if report
            .points
            .iter()
            .all(|pt| matches!(pt.params.get(pname), Some(SweepValue::Number(v)) if v.is_finite()))
        {
            Some(pname)
        } else {
            None
        }
    } else {
        None
    };

    let single_text_param: Option<&str> = if single_numeric_param.is_none()
        && report.param_names.len() == 1
    {
        Some(report.param_names[0].as_str())
    } else {
        None
    };

    let mut ordered: Vec<(f64, String, &FeaSweepPointResult)> =
        Vec::with_capacity(report.points.len());
    for pt in &report.points {
        if let Some(pname) = single_numeric_param {
            let x = pt
                .params
                .get(pname)
                .and_then(SweepValue::as_f64)
                .unwrap_or(pt.index as f64);
            ordered.push((x, format_tick(x), pt));
        } else if let Some(pname) = single_text_param {
            let x = pt.index as f64;
            let lbl = pt
                .params
                .get(pname)
                .map(SweepValue::display_compact)
                .unwrap_or_else(|| format!("#{}", pt.index));
            ordered.push((x, lbl, pt));
        } else {
            let x = pt.index as f64;
            ordered.push((x, format!("#{}", pt.index), pt));
        }
    }
    if single_numeric_param.is_some() {
        ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    let mut x_lo = ordered.first().map(|o| o.0).unwrap_or(0.0);
    let mut x_hi = ordered.last().map(|o| o.0).unwrap_or(1.0);
    if (x_hi - x_lo).abs() <= 1e-12 {
        x_lo -= 0.5;
        x_hi += 0.5;
    } else {
        let pad = (x_hi - x_lo) * 0.06;
        x_lo -= pad;
        x_hi += pad;
    }
    let x_ticks: Vec<(f64, String)> = ordered
        .iter()
        .map(|(x, lbl, _)| (*x, lbl.clone()))
        .collect();
    let default_x_label = if let Some(pname) = single_numeric_param.or(single_text_param) {
        pname.to_string()
    } else {
        format!("Design Point ({})", report.param_names.join(", "))
    };
    let x_label = opts.x_label.clone().unwrap_or(default_x_label);

    let extract_curve = |f: fn(&FeaSweepPointResult) -> Option<f64>| -> Vec<(f64, f64)> {
        ordered
            .iter()
            .map(|&(x, _, pt)| {
                if pt.succeeded {
                    match f(pt) {
                        Some(v) if v.is_finite() => (x, v),
                        _ => (x, f64::NAN),
                    }
                } else {
                    (x, f64::NAN)
                }
            })
            .collect()
    };

    let mut panels = Vec::new();
    if report.structural_active {
        // Panel 1: Stress (MPa) on left Y vs Max Displacement (mm) on right Y.
        let left_curves = vec![
            CurveSeries {
                label: "max_vm (MPa)".into(),
                rgba: PALETTE[0].0,
                hex: PALETTE[0].1,
                dashed: false,
                points: extract_curve(|p| p.max_vm_mpa),
            },
            CurveSeries {
                label: "p99_vm (MPa)".into(),
                rgba: PALETTE[2].0,
                hex: PALETTE[2].1,
                dashed: true,
                points: extract_curve(|p| p.p99_vm_mpa),
            },
        ];
        let right_curves = vec![CurveSeries {
            label: "max_disp (mm)".into(),
            rgba: PALETTE[1].0,
            hex: PALETTE[1].1,
            dashed: false,
            points: extract_curve(|p| p.max_disp_mm),
        }];
        panels.push(prepare_sweep_panel(
            opts.y_label
                .clone()
                .unwrap_or_else(|| "Stress (MPa)".into()),
            left_curves,
            None,
            "Disp (mm)".into(),
            right_curves,
        ));

        // Panel 2 (when tall enough): min_SF (+ target_sf line) vs Mass (kg) or Max Temp (°C).
        if opts.height >= 360 {
            let sf_curves = vec![CurveSeries {
                label: "min_SF".into(),
                rgba: PALETTE[3].0,
                hex: PALETTE[3].1,
                dashed: false,
                points: extract_curve(|p| p.min_sf),
            }];
            let ref_line = Some((
                report.rankings.target_sf,
                format!("target SF={}", format_tick(report.rankings.target_sf)),
            ));
            let mass_pts = extract_curve(|p| Some(p.mass_kg));
            let mass_vals: Vec<f64> = mass_pts
                .iter()
                .filter_map(|&(_, y)| y.is_finite().then_some(y))
                .collect();
            let mass_varies = mass_vals.len() >= 2
                && (mass_vals
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max)
                    - mass_vals.iter().copied().fold(f64::INFINITY, f64::min))
                .abs()
                    > 1e-9;

            let (r_lbl, r_curves) = if report.thermal_active && !mass_varies {
                (
                    "Max Temp (°C)".into(),
                    vec![CurveSeries {
                        label: "T_max (°C)".into(),
                        rgba: PALETTE[4].0,
                        hex: PALETTE[4].1,
                        dashed: false,
                        points: extract_curve(|p| p.max_temp_c),
                    }],
                )
            } else {
                (
                    "Mass (kg)".into(),
                    vec![CurveSeries {
                        label: "mass (kg)".into(),
                        rgba: PALETTE[4].0,
                        hex: PALETTE[4].1,
                        dashed: false,
                        points: mass_pts,
                    }],
                )
            };
            panels.push(prepare_sweep_panel(
                "Safety Factor".into(),
                sf_curves,
                ref_line,
                r_lbl,
                r_curves,
            ));
        }
    } else {
        // Pure thermal sweep: Max/Min Temp (°C) on left Y vs Mass (kg) on right Y.
        let left_curves = vec![
            CurveSeries {
                label: "T_max (°C)".into(),
                rgba: PALETTE[4].0,
                hex: PALETTE[4].1,
                dashed: false,
                points: extract_curve(|p| p.max_temp_c),
            },
            CurveSeries {
                label: "T_min (°C)".into(),
                rgba: PALETTE[2].0,
                hex: PALETTE[2].1,
                dashed: true,
                points: extract_curve(|p| p.min_temp_c),
            },
        ];
        let right_curves = vec![CurveSeries {
            label: "mass (kg)".into(),
            rgba: PALETTE[0].0,
            hex: PALETTE[0].1,
            dashed: false,
            points: extract_curve(|p| Some(p.mass_kg)),
        }];
        panels.push(prepare_sweep_panel(
            opts.y_label
                .clone()
                .unwrap_or_else(|| "Temperature (°C)".into()),
            left_curves,
            None,
            "Mass (kg)".into(),
            right_curves,
        ));
    }

    Ok(PreparedSweepChart {
        x_min: x_lo,
        x_max: x_hi,
        x_ticks,
        x_label,
        panels,
    })
}

fn panel_legend_items(panel: &SweepPanelData) -> Vec<LegendItem<'static>> {
    let mut items = Vec::new();
    for c in &panel.left_curves {
        items.push(LegendItem {
            label: c.label.clone(),
            rgba: c.rgba,
            hex: c.hex,
            dashed: c.dashed,
            is_band: false,
        });
    }
    if let Some((_, ref lbl)) = panel.left_ref_line {
        items.push(LegendItem {
            label: lbl.clone(),
            rgba: TOL_COLOR,
            hex: "#b45309",
            dashed: true,
            is_band: false,
        });
    }
    for c in &panel.right_curves {
        items.push(LegendItem {
            label: c.label.clone(),
            rgba: c.rgba,
            hex: c.hex,
            dashed: c.dashed,
            is_band: false,
        });
    }
    items
}

/// Render a deterministic vector SVG multi-metric trade-off chart for an [`FeaSweepReport`].
pub fn render_sweep_chart_svg(report: &FeaSweepReport, opts: &ChartOptions) -> Result<String> {
    let prep = prepare_sweep_chart(report, opts)?;
    let w = opts.width;
    let h = opts.height;
    let n_panels = prep.panels.len();
    let pad_l = 84.0_f64;
    let pad_r = 84.0_f64;
    let title_h = 30.0_f64;
    let pad_b = 50.0_f64;
    let panel_legend_h = if opts.show_legend { 20.0_f64 } else { 8.0_f64 };
    let panel_gap = 14.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(24.0);
    let avail_h = (h as f64 - title_h - pad_b - panel_gap * ((n_panels - 1) as f64)).max(40.0);
    let each_panel_h = avail_h / (n_panels as f64);

    let map_x = |x: f64| -> f64 {
        pad_l + ((x - prep.x_min) / (prep.x_max - prep.x_min).max(1e-12)) * plot_w
    };
    let spaced_x = filter_spaced_x_ticks(&prep.x_ticks, map_x, 6.2, 8.0);

    let mut svg = String::with_capacity(6144);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">"
    );
    let _ = writeln!(svg, "<rect width=\"{w}\" height=\"{h}\" fill=\"#fcfdff\"/>");
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"21\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"14\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        w as f64 * 0.5,
        escape_xml(&opts.title)
    );

    for (pi, panel) in prep.panels.iter().enumerate() {
        let p_top = title_h + (pi as f64) * (each_panel_h + panel_gap);
        let plot_y = p_top + panel_legend_h;
        let plot_h = (each_panel_h - panel_legend_h).max(24.0);
        let is_last = pi + 1 == n_panels;
        let has_right = !panel.right_curves.is_empty();

        if opts.show_legend {
            let items = panel_legend_items(panel);
            write_svg_inline_legend(&mut svg, w, p_top + 13.0, 9.5, &items);
        }

        let _ = writeln!(
            svg,
            "<rect x=\"{pad_l:.1}\" y=\"{plot_y:.1}\" width=\"{plot_w:.1}\" height=\"{plot_h:.1}\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>"
        );

        let map_y1 = |y: f64| -> f64 {
            plot_y + (1.0 - (y - panel.y1_min) / (panel.y1_max - panel.y1_min).max(1e-12)) * plot_h
        };
        let map_y2 = |y: f64| -> f64 {
            plot_y + (1.0 - (y - panel.y2_min) / (panel.y2_max - panel.y2_min).max(1e-12)) * plot_h
        };

        // Left Y ticks & horizontal gridlines
        let left_hex = panel.left_curves.first().map(|c| c.hex).unwrap_or("#334155");
        for &yt in &panel.y1_ticks {
            let py = map_y1(yt);
            if opts.show_grid {
                let _ = writeln!(
                    svg,
                    "<line x1=\"{pad_l:.1}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"#e2e8f0\" stroke-width=\"1\"/>",
                    pad_l + plot_w
                );
            }
            let _ = writeln!(
                svg,
                "<line x1=\"{:.1}\" y1=\"{py:.1}\" x2=\"{pad_l:.1}\" y2=\"{py:.1}\" stroke=\"{left_hex}\" stroke-width=\"1\"/>",
                pad_l - 5.0
            );
            let _ = writeln!(
                svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
                pad_l - 8.0,
                py + 3.5,
                escape_xml(&format_tick(yt))
            );
        }

        // Right Y ticks
        if has_right {
            let rx = pad_l + plot_w;
            let right_hex = panel.right_curves[0].hex;
            for &yt in &panel.y2_ticks {
                let py = map_y2(yt);
                let _ = writeln!(
                    svg,
                    "<line x1=\"{rx:.1}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"{right_hex}\" stroke-width=\"1\"/>",
                    rx + 5.0
                );
                let _ = writeln!(
                    svg,
                    "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"start\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
                    rx + 8.0,
                    py + 3.5,
                    escape_xml(&format_tick(yt))
                );
            }
        }

        // Vertical X gridlines (and labels on bottom panel)
        for &(_, px, lbl) in &spaced_x {
            if opts.show_grid {
                let _ = writeln!(
                    svg,
                    "<line x1=\"{px:.1}\" y1=\"{plot_y:.1}\" x2=\"{px:.1}\" y2=\"{:.1}\" stroke=\"#e2e8f0\" stroke-width=\"1\"/>",
                    plot_y + plot_h
                );
            }
            if is_last {
                let _ = writeln!(
                    svg,
                    "<line x1=\"{px:.1}\" y1=\"{:.1}\" x2=\"{px:.1}\" y2=\"{:.1}\" stroke=\"#475569\" stroke-width=\"1\"/>",
                    plot_y + plot_h,
                    plot_y + plot_h + 5.0
                );
                let _ = writeln!(
                    svg,
                    "<text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
                    plot_y + plot_h + 17.0,
                    escape_xml(lbl)
                );
            }
        }

        // Optional horizontal reference line (e.g., target_sf)
        if let Some((ref_v, _)) = panel.left_ref_line {
            let ry = map_y1(ref_v);
            if ry >= plot_y - 1.0 && ry <= plot_y + plot_h + 1.0 {
                let _ = writeln!(
                    svg,
                    "<line x1=\"{pad_l:.1}\" y1=\"{ry:.1}\" x2=\"{:.1}\" y2=\"{ry:.1}\" stroke=\"#b45309\" stroke-width=\"1.6\" stroke-dasharray=\"5,4\"/>",
                    pad_l + plot_w
                );
            }
        }

        // Left curves + circular markers
        for curve in &panel.left_curves {
            write_svg_curve_segments(&mut svg, &curve.points, map_x, map_y1, curve.hex, curve.dashed);
            for &(x, y) in &curve.points {
                if x.is_finite() && y.is_finite() {
                    let _ = writeln!(
                        svg,
                        "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3.5\" fill=\"{}\"/>",
                        map_x(x),
                        map_y1(y),
                        curve.hex
                    );
                }
            }
        }

        // Right curves + square markers
        for curve in &panel.right_curves {
            write_svg_curve_segments(&mut svg, &curve.points, map_x, map_y2, curve.hex, curve.dashed);
            for &(x, y) in &curve.points {
                if x.is_finite() && y.is_finite() {
                    let cx = map_x(x);
                    let cy = map_y2(y);
                    let _ = writeln!(
                        svg,
                        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"6\" height=\"6\" fill=\"{}\"/>",
                        cx - 3.0,
                        cy - 3.0,
                        curve.hex
                    );
                }
            }
        }

        // Panel axes borders & Y titles
        let _ = writeln!(
            svg,
            "<polyline points=\"{pad_l:.1},{plot_y:.1} {pad_l:.1},{:.1} {:.1},{:.1}\" fill=\"none\" stroke=\"#334155\" stroke-width=\"1.4\"/>",
            plot_y + plot_h,
            pad_l + plot_w,
            plot_y + plot_h
        );
        if has_right {
            let rx = pad_l + plot_w;
            let _ = writeln!(
                svg,
                "<line x1=\"{rx:.1}\" y1=\"{plot_y:.1}\" x2=\"{rx:.1}\" y2=\"{:.1}\" stroke=\"#334155\" stroke-width=\"1.4\"/>",
                plot_y + plot_h
            );
        }
        let _ = writeln!(
            svg,
            "<text x=\"16\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10.5\" font-weight=\"600\" fill=\"{left_hex}\" transform=\"rotate(-90 16 {:.1})\">{}</text>",
            plot_y + plot_h * 0.5,
            plot_y + plot_h * 0.5,
            escape_xml(&panel.left_label)
        );
        if has_right {
            let rx_title = w as f64 - 14.0;
            let _ = writeln!(
                svg,
                "<text x=\"{rx_title:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10.5\" font-weight=\"600\" fill=\"{}\" transform=\"rotate(-90 {rx_title:.1} {:.1})\">{}</text>",
                plot_y + plot_h * 0.5,
                panel.right_curves[0].hex,
                plot_y + plot_h * 0.5,
                escape_xml(&panel.right_label)
            );
        }
    }

    // Shared X-axis title
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"11\" font-weight=\"600\" fill=\"#1e293b\">{}</text>",
        pad_l + plot_w * 0.5,
        h as f64 - 12.0,
        escape_xml(&prep.x_label)
    );
    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Render a deterministic raster PNG multi-metric trade-off chart for an [`FeaSweepReport`].
pub fn render_sweep_chart_png(report: &FeaSweepReport, opts: &ChartOptions) -> Result<Vec<u8>> {
    let prep = prepare_sweep_chart(report, opts)?;
    let w = opts.width;
    let h = opts.height;
    let mut canvas = RgbaCanvas::new(w, h, BG_COLOR);

    let n_panels = prep.panels.len();
    let pad_l = 84.0_f64;
    let pad_r = 84.0_f64;
    let title_h = 30.0_f64;
    let pad_b = 50.0_f64;
    let panel_legend_h = if opts.show_legend { 20.0_f64 } else { 8.0_f64 };
    let panel_gap = 14.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(24.0);
    let avail_h = (h as f64 - title_h - pad_b - panel_gap * ((n_panels - 1) as f64)).max(40.0);
    let each_panel_h = avail_h / (n_panels as f64);

    let map_x = |x: f64| -> f64 {
        pad_l + ((x - prep.x_min) / (prep.x_max - prep.x_min).max(1e-12)) * plot_w
    };
    let spaced_x = filter_spaced_x_ticks(&prep.x_ticks, map_x, 6.0, 8.0);

    canvas.draw_text_center(
        (w / 2) as i32,
        7,
        &sanitize_bitmap_text(&opts.title),
        2,
        TEXT_COLOR,
    );

    for (pi, panel) in prep.panels.iter().enumerate() {
        let p_top = title_h + (pi as f64) * (each_panel_h + panel_gap);
        let plot_y = p_top + panel_legend_h;
        let plot_h = (each_panel_h - panel_legend_h).max(24.0);
        let is_last = pi + 1 == n_panels;
        let has_right = !panel.right_curves.is_empty();

        if opts.show_legend {
            let items = panel_legend_items(panel);
            draw_canvas_inline_legend(&mut canvas, w, (p_top + 4.0).round() as i32, &items);
        }

        canvas.fill_rect(
            pad_l.round() as i32,
            plot_y.round() as i32,
            plot_w.round() as i32,
            plot_h.round() as i32,
            PLOT_BG_COLOR,
        );

        let map_y1 = |y: f64| -> f64 {
            plot_y + (1.0 - (y - panel.y1_min) / (panel.y1_max - panel.y1_min).max(1e-12)) * plot_h
        };
        let map_y2 = |y: f64| -> f64 {
            plot_y + (1.0 - (y - panel.y2_min) / (panel.y2_max - panel.y2_min).max(1e-12)) * plot_h
        };

        let left_rgba = panel
            .left_curves
            .first()
            .map(|c| c.rgba)
            .unwrap_or(AXIS_COLOR);
        for &yt in &panel.y1_ticks {
            let py = map_y1(yt);
            if opts.show_grid {
                canvas.draw_line(pad_l, py, pad_l + plot_w, py, 1, GRID_COLOR);
            }
            canvas.draw_line(pad_l - 4.0, py, pad_l, py, 1, left_rgba);
            canvas.draw_text_right(
                pad_l.round() as i32 - 8,
                py.round() as i32 - 3,
                &format_tick(yt),
                1,
                MUTED_TEXT_COLOR,
            );
        }

        if has_right {
            let rx = pad_l + plot_w;
            let right_rgba = panel.right_curves[0].rgba;
            for &yt in &panel.y2_ticks {
                let py = map_y2(yt);
                canvas.draw_line(rx, py, rx + 4.0, py, 1, right_rgba);
                canvas.draw_text(
                    rx.round() as i32 + 8,
                    py.round() as i32 - 3,
                    &format_tick(yt),
                    1,
                    MUTED_TEXT_COLOR,
                );
            }
        }

        for &(_, px, lbl) in &spaced_x {
            if opts.show_grid {
                canvas.draw_line(px, plot_y, px, plot_y + plot_h, 1, GRID_COLOR);
            }
            if is_last {
                canvas.draw_line(px, plot_y + plot_h, px, plot_y + plot_h + 4.0, 1, AXIS_COLOR);
                canvas.draw_text_center(
                    px.round() as i32,
                    (plot_y + plot_h).round() as i32 + 10,
                    &sanitize_bitmap_text(lbl),
                    1,
                    MUTED_TEXT_COLOR,
                );
            }
        }

        if let Some((ref_v, _)) = panel.left_ref_line {
            let ry = map_y1(ref_v);
            if ry >= plot_y - 1.0 && ry <= plot_y + plot_h + 1.0 {
                canvas.draw_dashed_line((pad_l, ry), (pad_l + plot_w, ry), 2, (5.0, 4.0), TOL_COLOR);
            }
        }

        for curve in &panel.left_curves {
            draw_canvas_curve(
                &mut canvas,
                &curve.points,
                map_x,
                map_y1,
                curve.rgba,
                curve.dashed,
                true,
            );
        }
        for curve in &panel.right_curves {
            draw_canvas_curve(
                &mut canvas,
                &curve.points,
                map_x,
                map_y2,
                curve.rgba,
                curve.dashed,
                true,
            );
        }

        canvas.draw_line(pad_l, plot_y, pad_l, plot_y + plot_h, 2, AXIS_COLOR);
        canvas.draw_line(
            pad_l,
            plot_y + plot_h,
            pad_l + plot_w,
            plot_y + plot_h,
            2,
            AXIS_COLOR,
        );
        if has_right {
            canvas.draw_line(
                pad_l + plot_w,
                plot_y,
                pad_l + plot_w,
                plot_y + plot_h,
                2,
                AXIS_COLOR,
            );
        }

        canvas.draw_text_vertical(
            10,
            (plot_y + plot_h * 0.5).round() as i32,
            &sanitize_bitmap_text(&panel.left_label),
            1,
            left_rgba,
        );
        if has_right {
            canvas.draw_text_vertical(
                w as i32 - 16,
                (plot_y + plot_h * 0.5).round() as i32,
                &sanitize_bitmap_text(&panel.right_label),
                1,
                panel.right_curves[0].rgba,
            );
        }
    }

    canvas.draw_text_center(
        (pad_l + plot_w * 0.5).round() as i32,
        h as i32 - 16,
        &sanitize_bitmap_text(&prep.x_label),
        1,
        TEXT_COLOR,
    );

    Ok(canvas.encode_png())
}

// ============================================================================
// Pure-Rust PNG Decoder (RFC 1950/1951 Stored + Fixed-Huffman, RGB & RGBA)
// ============================================================================

/// Decode an 8-bit RGB or RGBA PNG produced by Forma's pure-Rust encoders into `(w, h, rgba)`.
pub fn decode_png_rgba(png: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if png.len() < 33 || &png[0..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(FeaError::PostProcess("invalid PNG header signature".into()));
    }
    if &png[12..16] != b"IHDR" {
        return Err(FeaError::PostProcess("PNG missing leading IHDR chunk".into()));
    }
    let width = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
    let height = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
    let bit_depth = png[24];
    let color_type = png[25];
    if width == 0 || height == 0 || bit_depth != 8 || (color_type != 2 && color_type != 6) {
        return Err(FeaError::PostProcess(format!(
            "unsupported PNG format ({width}x{height}, depth={bit_depth}, color_type={color_type})"
        )));
    }
    let bpp: usize = if color_type == 6 { 4 } else { 3 };

    let mut pos = 8usize;
    let mut idat = Vec::new();
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let ctype = &png[pos + 4..pos + 8];
        if pos + 12 + len > png.len() {
            return Err(FeaError::PostProcess("truncated PNG chunk".into()));
        }
        let data = &png[pos + 8..pos + 8 + len];
        if ctype == b"IDAT" {
            idat.extend_from_slice(data);
        } else if ctype == b"IEND" {
            break;
        }
        pos += 12 + len;
    }

    if idat.len() < 6 {
        return Err(FeaError::PostProcess("PNG IDAT zlib stream too short".into()));
    }
    let raw = inflate_fixed_or_stored(&idat[2..idat.len() - 4])?;

    let row_bytes = (width as usize) * bpp;
    let stride = 1 + row_bytes;
    let expected = (height as usize) * stride;
    if raw.len() != expected {
        return Err(FeaError::PostProcess(format!(
            "inflated PNG scanline length ({}) != expected ({expected})",
            raw.len()
        )));
    }

    let mut rgba = Vec::with_capacity((width as usize) * (height as usize) * 4);
    let mut prev_row = vec![0u8; row_bytes];
    let mut cur_row = vec![0u8; row_bytes];

    for y in 0..(height as usize) {
        let ftype = raw[y * stride];
        let src = &raw[y * stride + 1..(y + 1) * stride];
        match ftype {
            0 => cur_row.copy_from_slice(src),
            1 => {
                for x in 0..row_bytes {
                    let left = if x >= bpp { cur_row[x - bpp] } else { 0 };
                    cur_row[x] = src[x].wrapping_add(left);
                }
            }
            2 => {
                for x in 0..row_bytes {
                    cur_row[x] = src[x].wrapping_add(prev_row[x]);
                }
            }
            3 => {
                for x in 0..row_bytes {
                    let left = if x >= bpp { cur_row[x - bpp] as u16 } else { 0 };
                    let up = prev_row[x] as u16;
                    cur_row[x] = src[x].wrapping_add(((left + up) >> 1) as u8);
                }
            }
            4 => {
                for x in 0..row_bytes {
                    let a = if x >= bpp { cur_row[x - bpp] } else { 0 };
                    let b = prev_row[x];
                    let c = if x >= bpp { prev_row[x - bpp] } else { 0 };
                    cur_row[x] = src[x].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            other => {
                return Err(FeaError::PostProcess(format!(
                    "unsupported PNG filter type {other}"
                )));
            }
        }
        if bpp == 3 {
            for px in cur_row.chunks_exact(3) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        } else {
            rgba.extend_from_slice(&cur_row);
        }
        prev_row.copy_from_slice(&cur_row);
    }

    Ok((width, height, rgba))
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = i32::from(a);
    let bi = i32::from(b);
    let ci = i32::from(c);
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

struct LsbBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u8,
}

impl<'a> LsbBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn ensure_bits(&mut self, n: u8) -> bool {
        while self.bit_cnt < n && self.byte_pos < self.data.len() {
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
        self.bit_cnt >= n
    }

    fn read_bits(&mut self, n: u8) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if !self.ensure_bits(n) {
            return None;
        }
        let mask = (1u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Some(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt % 8;
        if drop > 0 {
            self.bit_buf >>= drop;
            self.bit_cnt -= drop;
        }
    }

    fn read_u16_le(&mut self) -> Option<u16> {
        self.read_bits(16).map(|v| v as u16)
    }
}

fn decode_fixed_lit_len(br: &mut LsbBitReader<'_>) -> Option<u16> {
    let mut code = 0u32;
    for bits in 1..=9 {
        code = (code << 1) | br.read_bits(1)?;
        if bits == 7 && code <= 0x17 {
            return Some((256 + code) as u16);
        }
        if bits == 8 {
            if (0x30..=0xBF).contains(&code) {
                return Some((code - 0x30) as u16);
            }
            if (0xC0..=0xC7).contains(&code) {
                return Some((280 + (code - 0xC0)) as u16);
            }
        }
        if bits == 9 && (0x190..=0x1FF).contains(&code) {
            return Some((144 + (code - 0x190)) as u16);
        }
    }
    None
}

fn inflate_fixed_or_stored(stream: &[u8]) -> Result<Vec<u8>> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut br = LsbBitReader::new(stream);
    let mut out = Vec::new();

    loop {
        let bfinal = br
            .read_bits(1)
            .ok_or_else(|| FeaError::PostProcess("unexpected EOF reading deflate BFINAL".into()))?;
        let btype = br
            .read_bits(2)
            .ok_or_else(|| FeaError::PostProcess("unexpected EOF reading deflate BTYPE".into()))?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_le().ok_or_else(|| {
                    FeaError::PostProcess("unexpected EOF reading stored block LEN".into())
                })?;
                let _nlen = br.read_u16_le().ok_or_else(|| {
                    FeaError::PostProcess("unexpected EOF reading stored block NLEN".into())
                })?;
                for _ in 0..len {
                    let b = br.read_bits(8).ok_or_else(|| {
                        FeaError::PostProcess("unexpected EOF in stored block data".into())
                    })?;
                    out.push(b as u8);
                }
            }
            1 => loop {
                let sym = decode_fixed_lit_len(&mut br).ok_or_else(|| {
                    FeaError::PostProcess("invalid fixed Huffman symbol in PNG stream".into())
                })?;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = (sym as usize).checked_sub(257).ok_or_else(|| {
                        FeaError::PostProcess("invalid deflate length symbol".into())
                    })?;
                    if li >= LEN_BASE.len() {
                        return Err(FeaError::PostProcess(
                            "out-of-range deflate length symbol".into(),
                        ));
                    }
                    let extra_l = br.read_bits(LEN_EXTRA[li]).ok_or_else(|| {
                        FeaError::PostProcess("unexpected EOF reading length extra bits".into())
                    })? as usize;
                    let match_len = LEN_BASE[li] + extra_l;

                    let mut dcode = 0u32;
                    for _ in 0..5 {
                        dcode = (dcode << 1)
                            | br.read_bits(1).ok_or_else(|| {
                                FeaError::PostProcess("unexpected EOF reading dist code".into())
                            })?;
                    }
                    let di = dcode as usize;
                    if di >= DIST_BASE.len() {
                        return Err(FeaError::PostProcess(
                            "out-of-range deflate distance symbol".into(),
                        ));
                    }
                    let extra_d = br.read_bits(DIST_EXTRA[di]).ok_or_else(|| {
                        FeaError::PostProcess("unexpected EOF reading dist extra bits".into())
                    })? as usize;
                    let dist = DIST_BASE[di] + extra_d;
                    if dist == 0 || dist > out.len() {
                        return Err(FeaError::PostProcess(
                            "invalid deflate back-reference distance".into(),
                        ));
                    }
                    for _ in 0..match_len {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            },
            other => {
                return Err(FeaError::PostProcess(format!(
                    "unsupported deflate block type {other} in internal PNG decoder"
                )));
            }
        }
        if bfinal == 1 {
            break;
        }
    }

    Ok(out)
}
