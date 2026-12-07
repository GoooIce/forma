//! 2D cross-section field contour/heatmap sampler and headless SVG/PNG renderer.
//!
//! Samples cell-centered 3D CFD fields (`|U|`, `u`, `v`, `w`, `p`, `T`) from a canonical
//! [`VolumeMesh`] onto an axis-aligned `XY`, `XZ`, or `YZ` slice plane, preserving empty
//! background outside non-rectangular geometries, and renders smooth Viridis/Turbo false-color
//! heatmaps with colorbars and min/max annotations in both SVG and PNG.

use crate::case_spec::{ChartSpec, SlicePlane};
use crate::charts::{escape_xml, format_tick, nice_ticks, validate_dimensions, RgbaCanvas};
use crate::error::{CfdError, Result};
use crate::post::{FieldData, FieldQuantity};
use crate::volume_mesh::VolumeMesh;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

const BG_COLOR: [u8; 4] = [252, 253, 255, 255];
const DOMAIN_EMPTY_COLOR: [u8; 4] = [241, 245, 249, 255];
const AXIS_COLOR: [u8; 4] = [71, 85, 105, 255];
const TEXT_COLOR: [u8; 4] = [15, 23, 42, 255];
const MUTED_TEXT_COLOR: [u8; 4] = [71, 85, 105, 255];

/// Perceptual false-color palette for 2D CFD contour heatmaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Colormap {
    #[default]
    Viridis,
    Turbo,
}

const VIRIDIS_STOPS: [[u8; 3]; 9] = [
    [68, 1, 84],
    [72, 40, 120],
    [62, 73, 137],
    [49, 104, 142],
    [38, 130, 142],
    [31, 158, 137],
    [53, 183, 121],
    [110, 206, 88],
    [253, 231, 37],
];

const TURBO_STOPS: [[u8; 3]; 9] = [
    [48, 18, 59],
    [70, 98, 215],
    [54, 170, 249],
    [26, 228, 182],
    [114, 254, 94],
    [200, 239, 52],
    [250, 186, 57],
    [246, 107, 25],
    [122, 4, 3],
];

/// Evaluate a smooth RGBA false-color stop for normalized `t` in `[0.0, 1.0]`.
pub fn sample_colormap(t: f64, cmap: Colormap) -> [u8; 4] {
    let stops = match cmap {
        Colormap::Viridis => &VIRIDIS_STOPS,
        Colormap::Turbo => &TURBO_STOPS,
    };
    let tc = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.5 };
    let scaled = tc * ((stops.len() - 1) as f64);
    let idx = (scaled.floor() as usize).min(stops.len() - 2);
    let frac = scaled - (idx as f64);
    let a = stops[idx];
    let b = stops[idx + 1];
    let lerp = |ca: u8, cb: u8| -> u8 {
        ((ca as f64) + frac * ((cb as f64) - (ca as f64)))
            .round()
            .clamp(0.0, 255.0) as u8
    };
    [lerp(a[0], b[0]), lerp(a[1], b[1]), lerp(a[2], b[2]), 255]
}

fn rgba_to_hex(c: [u8; 4]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

/// Configuration for 2D field-slice sampling and SVG/PNG heatmap rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceOptions {
    pub plane: SlicePlane,
    /// Coordinate along the normal axis (Z for XY, Y for XZ, X for YZ). `None` uses domain midpoint.
    #[serde(default)]
    pub offset: Option<f64>,
    pub quantity: FieldQuantity,
    #[serde(default)]
    pub title: Option<String>,
    pub width: usize,
    pub height: usize,
    /// Horizontal sample resolution (`0` = automatic proportional resolution).
    #[serde(default)]
    pub grid_nx: usize,
    /// Vertical sample resolution (`0` = automatic proportional resolution).
    #[serde(default)]
    pub grid_ny: usize,
    #[serde(default)]
    pub colormap: Colormap,
    /// Smooth local neighbor IDW interpolation inside the fluid domain (`false` = flat per-cell).
    #[serde(default = "default_true")]
    pub smooth: bool,
    /// Optional explicit color-scale clamp `(min, max)`. `None` uses sampled slice min/max.
    #[serde(default)]
    pub value_range: Option<(f64, f64)>,
}

fn default_true() -> bool {
    true
}

impl Default for SliceOptions {
    fn default() -> Self {
        Self {
            plane: SlicePlane::Xy,
            offset: None,
            quantity: FieldQuantity::VelocityMagnitude,
            title: None,
            width: 800,
            height: 500,
            grid_nx: 0,
            grid_ny: 0,
            colormap: Colormap::Viridis,
            smooth: true,
            value_range: None,
        }
    }
}

impl SliceOptions {
    /// Construct slice options directly from a [`ChartSpec`] declared in a `CaseSpec`.
    pub fn from_chart_spec(spec: &ChartSpec) -> Result<Self> {
        let plane = spec.plane.ok_or_else(|| {
            CfdError::PostProcess(format!(
                "slice chart '{}' is missing required plane (xy, xz, or yz)",
                spec.name
            ))
        })?;
        let quantity = match spec.field.as_deref() {
            Some(name) => FieldQuantity::from_name(name)?,
            None => FieldQuantity::VelocityMagnitude,
        };
        Ok(Self {
            plane,
            offset: spec.offset,
            quantity,
            title: Some(spec.name.clone()),
            width: spec.width,
            height: spec.height,
            ..Self::default()
        })
    }
}

/// Sampled 2D cross-section field grid on an `XY`, `XZ`, or `YZ` slice plane.
///
/// `values` is stored in row-major order (`iy * nx + ix`), where `iy = 0` corresponds to
/// `v_bounds.0` and `iy = ny - 1` corresponds to `v_bounds.1`. Entries outside the mesh geometry
/// are `None`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceGrid {
    pub plane: SlicePlane,
    pub offset: f64,
    pub quantity: FieldQuantity,
    pub u_label: String,
    pub v_label: String,
    pub u_bounds: (f64, f64),
    pub v_bounds: (f64, f64),
    pub nx: usize,
    pub ny: usize,
    pub values: Vec<Option<f64>>,
    pub min_value: f64,
    pub max_value: f64,
    pub covered_samples: usize,
    pub intersected_cells: usize,
}

fn plane_axes(plane: SlicePlane) -> (usize, usize, usize, &'static str, &'static str, &'static str) {
    match plane {
        SlicePlane::Xy => (0, 1, 2, "X (m)", "Y (m)", "Z"),
        SlicePlane::Xz => (0, 2, 1, "X (m)", "Z (m)", "Y"),
        SlicePlane::Yz => (1, 2, 0, "Y (m)", "Z (m)", "X"),
    }
}

struct CellSlicePoly {
    cell_idx: usize,
    poly: Vec<[f64; 2]>,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
}

/// Sample a cell-centered 3D [`FieldData`] quantity from `mesh` onto the requested 2D slice plane.
pub fn sample_field_slice(
    mesh: &VolumeMesh,
    field: &FieldData,
    opts: &SliceOptions,
) -> Result<SliceGrid> {
    if mesh.n_cells == 0 || mesh.points.is_empty() {
        return Err(CfdError::PostProcess(
            "cannot sample slice from an empty VolumeMesh".into(),
        ));
    }
    field.validate_len(mesh.n_cells)?;
    let cell_vals = field.scalar_values(opts.quantity)?;

    let (u_axis, v_axis, n_axis, u_lbl, v_lbl, n_name) = plane_axes(opts.plane);
    let (bb_min, bb_max) = mesh.aabb();
    let n_lo = bb_min[n_axis];
    let n_hi = bb_max[n_axis];
    let n_span = (n_hi - n_lo).abs();
    let offset = opts.offset.unwrap_or(0.5 * (n_lo + n_hi));

    if !offset.is_finite() {
        return Err(CfdError::PostProcess(format!(
            "slice offset along {n_name} must be finite, got {offset}"
        )));
    }
    let plane_tol = 1e-6 * n_span.max(1.0);
    if offset < n_lo - plane_tol || offset > n_hi + plane_tol {
        return Err(CfdError::PostProcess(format!(
            "slice offset {n_name}={offset:.6} lies outside mesh bounds [{n_lo:.6}, {n_hi:.6}]"
        )));
    }

    let u_lo = bb_min[u_axis];
    let u_hi = bb_max[u_axis];
    let v_lo = bb_min[v_axis];
    let v_hi = bb_max[v_axis];
    let u_span = (u_hi - u_lo).abs();
    let v_span = (v_hi - v_lo).abs();
    if u_span <= 1e-15 || v_span <= 1e-15 {
        return Err(CfdError::PostProcess(
            "mesh cross-section has degenerate 2D bounding extent".into(),
        ));
    }

    let dup_eps = 1e-9 * u_span.max(v_span).max(1.0);
    let edge_eps = 1e-9 * n_span.max(1.0);

    // Intersect every cell whose normal-axis span straddles `offset`.
    let mut cell_slices: Vec<CellSlicePoly> = Vec::new();
    let mut is_intersected = vec![false; mesh.n_cells];

    for (c, intersected_flag) in is_intersected.iter_mut().enumerate().take(mesh.n_cells) {
        let cf = &mesh.cell_faces[c];
        if cf.is_empty() {
            continue;
        }
        let mut c_n_min = f64::INFINITY;
        let mut c_n_max = f64::NEG_INFINITY;
        for &fi in cf {
            for &vi in &mesh.faces[fi] {
                let nc = mesh.points[vi][n_axis];
                c_n_min = c_n_min.min(nc);
                c_n_max = c_n_max.max(nc);
            }
        }
        if offset < c_n_min - edge_eps || offset > c_n_max + edge_eps {
            continue;
        }

        let mut pts_2d: Vec<[f64; 2]> = Vec::new();
        for &fi in cf {
            let verts = &mesh.faces[fi];
            let k = verts.len();
            for i in 0..k {
                let pa = mesh.points[verts[i]];
                let pb = mesh.points[verts[(i + 1) % k]];
                let da = pa[n_axis] - offset;
                let db = pb[n_axis] - offset;
                if da.abs() <= edge_eps {
                    push_unique_2d(&mut pts_2d, [pa[u_axis], pa[v_axis]], dup_eps);
                }
                if db.abs() <= edge_eps {
                    push_unique_2d(&mut pts_2d, [pb[u_axis], pb[v_axis]], dup_eps);
                }
                if (da < -edge_eps && db > edge_eps) || (da > edge_eps && db < -edge_eps) {
                    let t = da / (da - db);
                    let pu = pa[u_axis] + t * (pb[u_axis] - pa[u_axis]);
                    let pv = pa[v_axis] + t * (pb[v_axis] - pa[v_axis]);
                    push_unique_2d(&mut pts_2d, [pu, pv], dup_eps);
                }
            }
        }

        let hull = convex_hull_ccw(&mut pts_2d);
        if hull.len() >= 3 && polygon_area_2d(&hull) > 1e-18 * u_span * v_span {
            let mut pu_min = f64::INFINITY;
            let mut pu_max = f64::NEG_INFINITY;
            let mut pv_min = f64::INFINITY;
            let mut pv_max = f64::NEG_INFINITY;
            for &[pu, pv] in &hull {
                pu_min = pu_min.min(pu);
                pu_max = pu_max.max(pu);
                pv_min = pv_min.min(pv);
                pv_max = pv_max.max(pv);
            }
            *intersected_flag = true;
            cell_slices.push(CellSlicePoly {
                cell_idx: c,
                poly: hull,
                u_min: pu_min,
                u_max: pu_max,
                v_min: pv_min,
                v_max: pv_max,
            });
        }
    }

    if cell_slices.is_empty() {
        return Err(CfdError::PostProcess(format!(
            "slice plane {n_name}={offset:.6} intersected 0 cells"
        )));
    }

    // Build 2D acceleration bins over [u_lo..u_hi] x [v_lo..v_hi].
    const BIN_N: usize = 32;
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); BIN_N * BIN_N];
    for (si, cs) in cell_slices.iter().enumerate() {
        let bx0 = (((cs.u_min - u_lo) / u_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        let bx1 = (((cs.u_max - u_lo) / u_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        let by0 = (((cs.v_min - v_lo) / v_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        let by1 = (((cs.v_max - v_lo) / v_span) * (BIN_N as f64))
            .floor()
            .clamp(0.0, (BIN_N - 1) as f64) as usize;
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                bins[by * BIN_N + bx].push(si);
            }
        }
    }

    // Determine sampling grid resolution.
    let (nx, ny) = resolve_grid_dims(opts.grid_nx, opts.grid_ny, u_span, v_span);
    let poly_eps = 1e-9 * u_span.max(v_span);

    let mut values: Vec<Option<f64>> = vec![None; nx * ny];
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    let mut covered = 0usize;
    let mut hits: Vec<usize> = Vec::with_capacity(4);
    let mut candidates: Vec<usize> = Vec::with_capacity(16);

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

            hits.clear();
            for &si in &bins[by * BIN_N + bx] {
                let cs = &cell_slices[si];
                if pu >= cs.u_min - poly_eps
                    && pu <= cs.u_max + poly_eps
                    && pv >= cs.v_min - poly_eps
                    && pv <= cs.v_max + poly_eps
                    && point_in_convex_ccw(pu, pv, &cs.poly, poly_eps)
                {
                    hits.push(cs.cell_idx);
                }
            }
            if hits.is_empty() {
                continue;
            }

            let val = if !opts.smooth {
                let mut sum = 0.0;
                let mut cnt = 0usize;
                for &c in &hits {
                    let v = cell_vals[c];
                    if v.is_finite() {
                        sum += v;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    continue;
                }
                sum / (cnt as f64)
            } else {
                // Local topological neighbor IDW over hit cell(s) and their face-adjacent slice cells.
                let mut pt3 = [0.0; 3];
                pt3[u_axis] = pu;
                pt3[v_axis] = pv;
                pt3[n_axis] = offset;

                candidates.clear();
                for &c in &hits {
                    if !candidates.contains(&c) {
                        candidates.push(c);
                    }
                    for &fi in &mesh.cell_faces[c] {
                        if fi < mesh.neighbour.len() {
                            let nb = if mesh.owner[fi] == c {
                                mesh.neighbour[fi]
                            } else {
                                mesh.owner[fi]
                            };
                            if is_intersected[nb] && !candidates.contains(&nb) {
                                candidates.push(nb);
                            }
                        }
                    }
                }

                let mut w_sum = 0.0;
                let mut v_sum = 0.0;
                let mut exact = None;
                for &c in &candidates {
                    let v = cell_vals[c];
                    if !v.is_finite() {
                        continue;
                    }
                    let cc = mesh.cell_centroids[c];
                    let dx = pt3[0] - cc[0];
                    let dy = pt3[1] - cc[1];
                    let dz = pt3[2] - cc[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= 1e-24 {
                        exact = Some(v);
                        break;
                    }
                    let w = 1.0 / d2;
                    w_sum += w;
                    v_sum += w * v;
                }
                match exact {
                    Some(ev) => ev,
                    None if w_sum > 0.0 => v_sum / w_sum,
                    None => continue,
                }
            };

            values[iy * nx + ix] = Some(val);
            min_val = min_val.min(val);
            max_val = max_val.max(val);
            covered += 1;
        }
    }

    if covered == 0 || !min_val.is_finite() || !max_val.is_finite() {
        return Err(CfdError::PostProcess(format!(
            "slice plane {n_name}={offset:.6} produced 0 valid field samples"
        )));
    }

    Ok(SliceGrid {
        plane: opts.plane,
        offset,
        quantity: opts.quantity,
        u_label: u_lbl.into(),
        v_label: v_lbl.into(),
        u_bounds: (u_lo, u_hi),
        v_bounds: (v_lo, v_hi),
        nx,
        ny,
        values,
        min_value: min_val,
        max_value: max_val,
        covered_samples: covered,
        intersected_cells: cell_slices.len(),
    })
}

/// Sample and render a 2D field-slice contour heatmap directly to deterministic vector SVG.
pub fn render_field_slice_svg(
    mesh: &VolumeMesh,
    field: &FieldData,
    opts: &SliceOptions,
) -> Result<String> {
    validate_dimensions(opts.width, opts.height)?;
    let grid = sample_field_slice(mesh, field, opts)?;
    render_slice_grid_svg(&grid, opts)
}

/// Sample and render a 2D field-slice contour heatmap directly to deterministic RGBA PNG bytes.
pub fn render_field_slice_png(
    mesh: &VolumeMesh,
    field: &FieldData,
    opts: &SliceOptions,
) -> Result<Vec<u8>> {
    validate_dimensions(opts.width, opts.height)?;
    let grid = sample_field_slice(mesh, field, opts)?;
    render_slice_grid_png(&grid, opts)
}

struct SliceLayout {
    plot_x: f64,
    plot_y: f64,
    plot_w: f64,
    plot_h: f64,
    cb_x: f64,
    cb_y: f64,
    cb_w: f64,
    cb_h: f64,
}

fn compute_slice_layout(grid: &SliceGrid, width: usize, height: usize) -> SliceLayout {
    let pad_l = 74.0_f64;
    let pad_r = 118.0_f64;
    let pad_t = 48.0_f64;
    let pad_b = 58.0_f64;
    let avail_w = (width as f64 - pad_l - pad_r).max(24.0);
    let avail_h = (height as f64 - pad_t - pad_b).max(24.0);

    let u_span = (grid.u_bounds.1 - grid.u_bounds.0).abs().max(1e-12);
    let v_span = (grid.v_bounds.1 - grid.v_bounds.0).abs().max(1e-12);
    // Preserve physical aspect ratio up to 6:1 so thin pipes stay legible while regular ducts are true-to-scale.
    let aspect = (u_span / v_span).clamp(1.0 / 6.0, 6.0);
    let (plot_w, plot_h) = if avail_w / avail_h > aspect {
        (avail_h * aspect, avail_h)
    } else {
        (avail_w, avail_w / aspect)
    };
    let plot_x = pad_l + 0.5 * (avail_w - plot_w);
    let plot_y = pad_t + 0.5 * (avail_h - plot_h);

    let cb_w = 18.0;
    let cb_x = (width as f64) - pad_r + 20.0;
    let cb_y = pad_t + 6.0;
    let cb_h = (avail_h - 12.0).max(24.0);

    SliceLayout {
        plot_x,
        plot_y,
        plot_w,
        plot_h,
        cb_x,
        cb_y,
        cb_w,
        cb_h,
    }
}

fn slice_title(grid: &SliceGrid, opts: &SliceOptions) -> String {
    if let Some(ref t) = opts.title {
        if !t.trim().is_empty() {
            return t.clone();
        }
    }
    let (_, _, _, _, _, n_name) = plane_axes(grid.plane);
    format!(
        "{} Slice ({:?} at {n_name}={} m)",
        grid.quantity.label(),
        grid.plane,
        format_tick(grid.offset)
    )
}

fn value_scale(grid: &SliceGrid, opts: &SliceOptions) -> (f64, f64) {
    if let Some((lo, hi)) = opts.value_range {
        if lo.is_finite() && hi.is_finite() && hi >= lo {
            return (lo, hi);
        }
    }
    (grid.min_value, grid.max_value)
}

fn normalize_value(val: f64, lo: f64, hi: f64) -> f64 {
    let span = hi - lo;
    if span.abs() <= 1e-15 * lo.abs().max(1.0) {
        0.5
    } else {
        ((val - lo) / span).clamp(0.0, 1.0)
    }
}

/// Render a pre-sampled [`SliceGrid`] to deterministic vector SVG with colorbar and annotations.
pub fn render_slice_grid_svg(grid: &SliceGrid, opts: &SliceOptions) -> Result<String> {
    validate_dimensions(opts.width, opts.height)?;
    let w = opts.width;
    let h = opts.height;
    let lay = compute_slice_layout(grid, w, h);
    let (v_lo, v_hi) = value_scale(grid, opts);
    let title = slice_title(grid, opts);

    let mut svg = String::with_capacity(16384);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">"
    );

    // Colorbar gradient definition (top = max, bottom = min)
    svg.push_str("<defs><linearGradient id=\"cfd_cbar\" x1=\"0\" y1=\"1\" x2=\"0\" y2=\"0\">");
    for s in 0..=8 {
        let t = (s as f64) / 8.0;
        let hex = rgba_to_hex(sample_colormap(t, opts.colormap));
        let _ = write!(
            svg,
            "<stop offset=\"{:.1}%\" stop-color=\"{hex}\"/>",
            t * 100.0
        );
    }
    svg.push_str("</linearGradient></defs>\n");

    // Outer background & empty-domain viewport background
    let _ = writeln!(svg, "<rect width=\"{w}\" height=\"{h}\" fill=\"#fcfdff\"/>");
    let _ = writeln!(
        svg,
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"#f1f5f9\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>",
        lay.plot_x, lay.plot_y, lay.plot_w, lay.plot_h
    );

    // Title + min/max subtitle
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"22\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"14\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        (w as f64) * 0.5,
        escape_xml(&title)
    );
    let range_note = format!(
        "{}  min={}  max={}",
        grid.quantity.label(),
        format_tick(grid.min_value),
        format_tick(grid.max_value)
    );
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"39\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
        (w as f64) * 0.5,
        escape_xml(&range_note)
    );

    // Heatmap cells with horizontal same-color run-length merging
    let cell_w = lay.plot_w / (grid.nx as f64);
    let cell_h = lay.plot_h / (grid.ny as f64);
    for iy in 0..grid.ny {
        let py = lay.plot_y + ((grid.ny - 1 - iy) as f64) * cell_h;
        let mut ix = 0usize;
        while ix < grid.nx {
            let Some(val) = grid.values[iy * grid.nx + ix] else {
                ix += 1;
                continue;
            };
            let rgba = sample_colormap(normalize_value(val, v_lo, v_hi), opts.colormap);
            let mut run_end = ix + 1;
            while run_end < grid.nx {
                if let Some(next_val) = grid.values[iy * grid.nx + run_end] {
                    let next_rgba =
                        sample_colormap(normalize_value(next_val, v_lo, v_hi), opts.colormap);
                    if next_rgba == rgba {
                        run_end += 1;
                        continue;
                    }
                }
                break;
            }
            let px = lay.plot_x + (ix as f64) * cell_w;
            let rw = ((run_end - ix) as f64) * cell_w + 0.35;
            let rh = cell_h + 0.35;
            let _ = writeln!(
                svg,
                "<rect x=\"{px:.2}\" y=\"{py:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"{}\"/>",
                rgba_to_hex(rgba)
            );
            ix = run_end;
        }
    }

    // Plot frame & axis ticks
    let _ = writeln!(
        svg,
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"none\" stroke=\"#334155\" stroke-width=\"1.2\"/>",
        lay.plot_x, lay.plot_y, lay.plot_w, lay.plot_h
    );
    let (_, _, u_ticks) = nice_ticks(grid.u_bounds.0, grid.u_bounds.1, 5);
    let u_span = (grid.u_bounds.1 - grid.u_bounds.0).max(1e-12);
    for &ut in &u_ticks {
        if ut < grid.u_bounds.0 - 1e-9 * u_span || ut > grid.u_bounds.1 + 1e-9 * u_span {
            continue;
        }
        let px = lay.plot_x + ((ut - grid.u_bounds.0) / u_span) * lay.plot_w;
        let _ = writeln!(
            svg,
            "<line x1=\"{px:.1}\" y1=\"{:.1}\" x2=\"{px:.1}\" y2=\"{:.1}\" stroke=\"#475569\" stroke-width=\"1\"/>",
            lay.plot_y + lay.plot_h,
            lay.plot_y + lay.plot_h + 5.0
        );
        let _ = writeln!(
            svg,
            "<text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
            lay.plot_y + lay.plot_h + 17.0,
            escape_xml(&format_tick(ut))
        );
    }

    let (_, _, v_ticks) = nice_ticks(grid.v_bounds.0, grid.v_bounds.1, 5);
    let v_span = (grid.v_bounds.1 - grid.v_bounds.0).max(1e-12);
    for &vt in &v_ticks {
        if vt < grid.v_bounds.0 - 1e-9 * v_span || vt > grid.v_bounds.1 + 1e-9 * v_span {
            continue;
        }
        let py = lay.plot_y + (1.0 - (vt - grid.v_bounds.0) / v_span) * lay.plot_h;
        let _ = writeln!(
            svg,
            "<line x1=\"{:.1}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"#475569\" stroke-width=\"1\"/>",
            lay.plot_x - 5.0,
            lay.plot_x
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
            lay.plot_x - 8.0,
            py + 3.5,
            escape_xml(&format_tick(vt))
        );
    }

    // Axis labels
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#1e293b\">{}</text>",
        lay.plot_x + lay.plot_w * 0.5,
        h as f64 - 14.0,
        escape_xml(&grid.u_label)
    );
    let _ = writeln!(
        svg,
        "<text x=\"18\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#1e293b\" transform=\"rotate(-90 18 {:.1})\">{}</text>",
        lay.plot_y + lay.plot_h * 0.5,
        lay.plot_y + lay.plot_h * 0.5,
        escape_xml(&grid.v_label)
    );

    // Vertical colorbar + ticks + unit label
    let _ = writeln!(
        svg,
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"url(#cfd_cbar)\" stroke=\"#334155\" stroke-width=\"1\"/>",
        lay.cb_x, lay.cb_y, lay.cb_w, lay.cb_h
    );
    for step in 0..=4 {
        let frac = (step as f64) / 4.0;
        let py = lay.cb_y + (1.0 - frac) * lay.cb_h;
        let val = v_lo + frac * (v_hi - v_lo);
        let _ = writeln!(
            svg,
            "<line x1=\"{:.1}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"#475569\" stroke-width=\"1\"/>",
            lay.cb_x + lay.cb_w,
            lay.cb_x + lay.cb_w + 4.0
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#334155\">{}</text>",
            lay.cb_x + lay.cb_w + 7.0,
            py + 3.5,
            escape_xml(&format_tick(val))
        );
    }
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10\" font-weight=\"600\" fill=\"#1e293b\">{}</text>",
        lay.cb_x + lay.cb_w * 0.5,
        lay.cb_y - 8.0,
        escape_xml(grid.quantity.short_name())
    );

    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Render a pre-sampled [`SliceGrid`] to deterministic RGBA PNG bytes with colorbar and annotations.
pub fn render_slice_grid_png(grid: &SliceGrid, opts: &SliceOptions) -> Result<Vec<u8>> {
    validate_dimensions(opts.width, opts.height)?;
    let w = opts.width;
    let h = opts.height;
    let lay = compute_slice_layout(grid, w, h);
    let (v_lo, v_hi) = value_scale(grid, opts);
    let title = slice_title(grid, opts);

    let mut canvas = RgbaCanvas::new(w, h, BG_COLOR);

    let px0 = lay.plot_x.round() as i32;
    let py0 = lay.plot_y.round() as i32;
    let pw = (lay.plot_w.round() as i32).max(1);
    let ph = (lay.plot_h.round() as i32).max(1);

    // Fill empty domain background inside plot box
    canvas.fill_rect(px0, py0, pw, ph, DOMAIN_EMPTY_COLOR);

    // Blit sampled SliceGrid pixels inside plot box (preserving empty background where value is None)
    for dy in 0..ph {
        let vf = 1.0 - ((dy as f64) + 0.5) / (ph as f64);
        let iy = ((vf * (grid.ny as f64)).floor() as usize).min(grid.ny - 1);
        for dx in 0..pw {
            let uf = ((dx as f64) + 0.5) / (pw as f64);
            let ix = ((uf * (grid.nx as f64)).floor() as usize).min(grid.nx - 1);
            if let Some(val) = grid.values[iy * grid.nx + ix] {
                let c = sample_colormap(normalize_value(val, v_lo, v_hi), opts.colormap);
                canvas.set_pixel(px0 + dx, py0 + dy, c);
            }
        }
    }
    canvas.stroke_rect(px0, py0, pw, ph, AXIS_COLOR);

    // Title & min/max subtitle
    canvas.draw_text_center((w / 2) as i32, 10, &title, 2, TEXT_COLOR);
    let range_note = format!(
        "{} min={} max={}",
        grid.quantity.label(),
        format_tick(grid.min_value),
        format_tick(grid.max_value)
    );
    canvas.draw_text_center((w / 2) as i32, 30, &range_note, 1, MUTED_TEXT_COLOR);

    // X ticks
    let (_, _, u_ticks) = nice_ticks(grid.u_bounds.0, grid.u_bounds.1, 5);
    let u_span = (grid.u_bounds.1 - grid.u_bounds.0).max(1e-12);
    for &ut in &u_ticks {
        if ut < grid.u_bounds.0 - 1e-9 * u_span || ut > grid.u_bounds.1 + 1e-9 * u_span {
            continue;
        }
        let px = lay.plot_x + ((ut - grid.u_bounds.0) / u_span) * lay.plot_w;
        canvas.draw_line(px, lay.plot_y + lay.plot_h, px, lay.plot_y + lay.plot_h + 4.0, 1, AXIS_COLOR);
        canvas.draw_text_center(
            px.round() as i32,
            (lay.plot_y + lay.plot_h).round() as i32 + 9,
            &format_tick(ut),
            1,
            MUTED_TEXT_COLOR,
        );
    }

    // Y ticks
    let (_, _, v_ticks) = nice_ticks(grid.v_bounds.0, grid.v_bounds.1, 5);
    let v_span = (grid.v_bounds.1 - grid.v_bounds.0).max(1e-12);
    for &vt in &v_ticks {
        if vt < grid.v_bounds.0 - 1e-9 * v_span || vt > grid.v_bounds.1 + 1e-9 * v_span {
            continue;
        }
        let py = lay.plot_y + (1.0 - (vt - grid.v_bounds.0) / v_span) * lay.plot_h;
        canvas.draw_line(lay.plot_x - 4.0, py, lay.plot_x, py, 1, AXIS_COLOR);
        canvas.draw_text_right(
            lay.plot_x.round() as i32 - 8,
            py.round() as i32 - 3,
            &format_tick(vt),
            1,
            MUTED_TEXT_COLOR,
        );
    }

    // Axis titles
    canvas.draw_text_center(
        (lay.plot_x + lay.plot_w * 0.5).round() as i32,
        h as i32 - 18,
        &grid.u_label,
        1,
        TEXT_COLOR,
    );
    canvas.draw_text_vertical(
        12,
        (lay.plot_y + lay.plot_h * 0.5).round() as i32,
        &grid.v_label,
        1,
        TEXT_COLOR,
    );

    // Vertical colorbar
    let cbx = lay.cb_x.round() as i32;
    let cby = lay.cb_y.round() as i32;
    let cbw = (lay.cb_w.round() as i32).max(4);
    let cbh = (lay.cb_h.round() as i32).max(8);
    for dy in 0..cbh {
        let t = 1.0 - (dy as f64) / ((cbh - 1).max(1) as f64);
        let c = sample_colormap(t, opts.colormap);
        canvas.fill_rect(cbx, cby + dy, cbw, 1, c);
    }
    canvas.stroke_rect(cbx, cby, cbw, cbh, AXIS_COLOR);
    canvas.draw_text_center(cbx + cbw / 2, cby - 12, grid.quantity.short_name(), 1, TEXT_COLOR);

    for step in 0..=4 {
        let frac = (step as f64) / 4.0;
        let py = lay.cb_y + (1.0 - frac) * lay.cb_h;
        let val = v_lo + frac * (v_hi - v_lo);
        canvas.draw_line(
            (cbx + cbw) as f64,
            py,
            (cbx + cbw + 4) as f64,
            py,
            1,
            AXIS_COLOR,
        );
        canvas.draw_text(
            cbx + cbw + 7,
            py.round() as i32 - 3,
            &format_tick(val),
            1,
            TEXT_COLOR,
        );
    }

    Ok(canvas.encode_png())
}

// ---------- 2D Computational Geometry Helpers ----------

fn resolve_grid_dims(req_nx: usize, req_ny: usize, u_span: f64, v_span: f64) -> (usize, usize) {
    if req_nx > 0 && req_ny > 0 {
        return (req_nx.clamp(4, 512), req_ny.clamp(4, 512));
    }
    let aspect = (u_span / v_span).clamp(1.0 / 6.0, 6.0);
    let base = 96.0_f64;
    let (auto_nx, auto_ny) = if aspect >= 1.0 {
        (base.round() as usize, (base / aspect).round().max(24.0) as usize)
    } else {
        ((base * aspect).round().max(24.0) as usize, base.round() as usize)
    };
    let nx = if req_nx > 0 { req_nx } else { auto_nx };
    let ny = if req_ny > 0 { req_ny } else { auto_ny };
    (nx.clamp(4, 512), ny.clamp(4, 512))
}

fn push_unique_2d(pts: &mut Vec<[f64; 2]>, p: [f64; 2], eps: f64) {
    let eps2 = eps * eps;
    for q in pts.iter() {
        let du = q[0] - p[0];
        let dv = q[1] - p[1];
        if du * du + dv * dv <= eps2 {
            return;
        }
    }
    pts.push(p);
}

#[inline]
fn cross_2d(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Andrew's monotone chain 2D convex hull returning strictly CCW vertices.
fn convex_hull_ccw(pts: &mut [[f64; 2]]) -> Vec<[f64; 2]> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));

    let mut lower: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for &p in pts.iter() {
        while lower.len() >= 2 && cross_2d(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0
        {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross_2d(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0
        {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn polygon_area_2d(poly: &[[f64; 2]]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum.abs()
}

fn point_in_convex_ccw(px: f64, py: f64, poly: &[[f64; 2]], eps: f64) -> bool {
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let edge_len = ((b[0] - a[0]).hypot(b[1] - a[1])).max(1e-18);
        let c = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
        if c < -eps * edge_len {
            return false;
        }
    }
    true
}
