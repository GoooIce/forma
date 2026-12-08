//! Domain-neutral 2D cross-section field slice grid, SVG/PNG colorbar heatmap renderers,
//! and 2D convex-hull/polygon clipping utilities shared across Forma CAE addons.

use crate::canvas::{
    escape_xml, format_tick, nice_ticks, validate_dimensions, RgbaCanvas, AXIS_COLOR, BG_COLOR,
    MUTED_TEXT_COLOR, TEXT_COLOR,
};
use crate::colormap::{rgba_to_hex, sample_colormap, Colormap};
use crate::error::Result;
use crate::schema::SlicePlane;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

const DOMAIN_EMPTY_COLOR: [u8; 4] = [241, 245, 249, 255];

/// Axis mapping `(u_axis, v_axis, n_axis, u_label, v_label, normal_axis_name)` for a [`SlicePlane`].
pub fn plane_axes(plane: SlicePlane) -> (usize, usize, usize, &'static str, &'static str, &'static str) {
    match plane {
        SlicePlane::Xy => (0, 1, 2, "X (m)", "Y (m)", "Z"),
        SlicePlane::Xz => (0, 2, 1, "X (m)", "Z (m)", "Y"),
        SlicePlane::Yz => (1, 2, 0, "Y (m)", "Z (m)", "X"),
    }
}

/// Domain-neutral sampled 2D cross-section field grid.
///
/// `values` is stored in row-major order (`iy * nx + ix`), where `iy = 0` corresponds to
/// `v_bounds.0` and `iy = ny - 1` corresponds to `v_bounds.1`. Entries outside the geometry
/// are `None`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceGrid2D {
    pub plane: SlicePlane,
    pub offset: f64,
    pub quantity_label: String,
    pub quantity_short_name: String,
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

/// Rendering options for [`render_slice_grid_2d_svg`] and [`render_slice_grid_2d_png`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceRenderOptions {
    pub title: Option<String>,
    pub width: usize,
    pub height: usize,
    pub colormap: Colormap,
    pub value_range: Option<(f64, f64)>,
}

impl Default for SliceRenderOptions {
    fn default() -> Self {
        Self {
            title: None,
            width: 800,
            height: 500,
            colormap: Colormap::Viridis,
            value_range: None,
        }
    }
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

fn compute_slice_layout(grid: &SliceGrid2D, width: usize, height: usize) -> SliceLayout {
    let pad_l = 74.0_f64;
    let pad_r = 118.0_f64;
    let pad_t = 48.0_f64;
    let pad_b = 58.0_f64;
    let avail_w = (width as f64 - pad_l - pad_r).max(24.0);
    let avail_h = (height as f64 - pad_t - pad_b).max(24.0);

    let u_span = (grid.u_bounds.1 - grid.u_bounds.0).abs().max(1e-12);
    let v_span = (grid.v_bounds.1 - grid.v_bounds.0).abs().max(1e-12);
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

fn slice_title(grid: &SliceGrid2D, opts: &SliceRenderOptions) -> String {
    if let Some(ref t) = opts.title {
        if !t.trim().is_empty() {
            return t.clone();
        }
    }
    let (_, _, _, _, _, n_name) = plane_axes(grid.plane);
    format!(
        "{} Slice ({:?} at {n_name}={} m)",
        grid.quantity_label,
        grid.plane,
        format_tick(grid.offset)
    )
}

fn value_scale(grid: &SliceGrid2D, opts: &SliceRenderOptions) -> (f64, f64) {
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

/// Render a pre-sampled [`SliceGrid2D`] to deterministic vector SVG with colorbar and annotations.
pub fn render_slice_grid_2d_svg(grid: &SliceGrid2D, opts: &SliceRenderOptions) -> Result<String> {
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

    svg.push_str("<defs><linearGradient id=\"cae_cbar\" x1=\"0\" y1=\"1\" x2=\"0\" y2=\"0\">");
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

    let _ = writeln!(svg, "<rect width=\"{w}\" height=\"{h}\" fill=\"#fcfdff\"/>");
    let _ = writeln!(
        svg,
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"#f1f5f9\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>",
        lay.plot_x, lay.plot_y, lay.plot_w, lay.plot_h
    );

    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"22\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"14\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        (w as f64) * 0.5,
        escape_xml(&title)
    );
    let range_note = format!(
        "{}  min={}  max={}",
        grid.quantity_label,
        format_tick(grid.min_value),
        format_tick(grid.max_value)
    );
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"39\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
        (w as f64) * 0.5,
        escape_xml(&range_note)
    );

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

    let _ = writeln!(
        svg,
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"url(#cae_cbar)\" stroke=\"#334155\" stroke-width=\"1\"/>",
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
        escape_xml(&grid.quantity_short_name)
    );

    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Render a pre-sampled [`SliceGrid2D`] to deterministic RGBA PNG bytes with colorbar and annotations.
pub fn render_slice_grid_2d_png(grid: &SliceGrid2D, opts: &SliceRenderOptions) -> Result<Vec<u8>> {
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

    canvas.fill_rect(px0, py0, pw, ph, DOMAIN_EMPTY_COLOR);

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

    canvas.draw_text_center((w / 2) as i32, 10, &title, 2, TEXT_COLOR);
    let range_note = format!(
        "{} min={} max={}",
        grid.quantity_label,
        format_tick(grid.min_value),
        format_tick(grid.max_value)
    );
    canvas.draw_text_center((w / 2) as i32, 30, &range_note, 1, MUTED_TEXT_COLOR);

    let (_, _, u_ticks) = nice_ticks(grid.u_bounds.0, grid.u_bounds.1, 5);
    let u_span = (grid.u_bounds.1 - grid.u_bounds.0).max(1e-12);
    for &ut in &u_ticks {
        if ut < grid.u_bounds.0 - 1e-9 * u_span || ut > grid.u_bounds.1 + 1e-9 * u_span {
            continue;
        }
        let px = lay.plot_x + ((ut - grid.u_bounds.0) / u_span) * lay.plot_w;
        canvas.draw_line(
            px,
            lay.plot_y + lay.plot_h,
            px,
            lay.plot_y + lay.plot_h + 4.0,
            1,
            AXIS_COLOR,
        );
        canvas.draw_text_center(
            px.round() as i32,
            (lay.plot_y + lay.plot_h).round() as i32 + 9,
            &format_tick(ut),
            1,
            MUTED_TEXT_COLOR,
        );
    }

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
    canvas.draw_text_center(cbx + cbw / 2, cby - 12, &grid.quantity_short_name, 1, TEXT_COLOR);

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

/// Choose aspect-proportional 2D slice sampling grid dimensions within `[4, 512]`.
pub fn resolve_grid_dims(req_nx: usize, req_ny: usize, u_span: f64, v_span: f64) -> (usize, usize) {
    if req_nx > 0 && req_ny > 0 {
        return (req_nx.clamp(4, 512), req_ny.clamp(4, 512));
    }
    let aspect = (u_span / v_span).clamp(1.0 / 6.0, 6.0);
    let base = 96.0_f64;
    let (auto_nx, auto_ny) = if aspect >= 1.0 {
        (
            base.round() as usize,
            (base / aspect).round().max(24.0) as usize,
        )
    } else {
        (
            (base * aspect).round().max(24.0) as usize,
            base.round() as usize,
        )
    };
    let nx = if req_nx > 0 { req_nx } else { auto_nx };
    let ny = if req_ny > 0 { req_ny } else { auto_ny };
    (nx.clamp(4, 512), ny.clamp(4, 512))
}

/// Push `p` into `pts` if no existing point lies within Euclidean distance `eps`.
pub fn push_unique_2d(pts: &mut Vec<[f64; 2]>, p: [f64; 2], eps: f64) {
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
pub fn convex_hull_ccw(pts: &mut [[f64; 2]]) -> Vec<[f64; 2]> {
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

/// Unsigned area of a 2D simple polygon.
pub fn polygon_area_2d(poly: &[[f64; 2]]) -> f64 {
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

/// Point-in-convex-CCW-polygon test with edge tolerance `eps`.
pub fn point_in_convex_ccw(px: f64, py: f64, poly: &[[f64; 2]], eps: f64) -> bool {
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
