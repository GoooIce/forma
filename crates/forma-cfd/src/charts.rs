//! Deterministic headless pure-Rust SVG and PNG chart renderers (zero Python, zero GPU,
//! zero external image/font crates).
//!
//! Includes a self-contained RFC 1950/1951 RGBA PNG encoder, built-in 5x7 ASCII bitmap font,
//! log10 residual convergence plots, and dual-variant (`baseline` vs `variant`) profile and
//! metric comparison charts.

use crate::case_spec::ChartSpec;
use crate::error::{CfdError, Result};
use crate::post::{compare_series, ExternalSeries, ResidualHistory, VariantComparison};
use crate::sweep::SweepReport;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

const MIN_CHART_DIM: usize = 64;
const MAX_CHART_DIM: usize = 8192;
const LOG_FLOOR: f64 = 1e-16;

/// Shared visual configuration for SVG and PNG CFD charts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChartOptions {
    pub title: String,
    pub width: usize,
    pub height: usize,
    #[serde(default)]
    pub x_label: Option<String>,
    #[serde(default)]
    pub y_label: Option<String>,
    #[serde(default = "default_true")]
    pub show_grid: bool,
    #[serde(default = "default_true")]
    pub show_legend: bool,
    #[serde(default)]
    pub tolerance_line: Option<f64>,
}

fn default_true() -> bool {
    true
}

impl Default for ChartOptions {
    fn default() -> Self {
        Self {
            title: "CFD Chart".into(),
            width: 800,
            height: 500,
            x_label: None,
            y_label: None,
            show_grid: true,
            show_legend: true,
            tolerance_line: None,
        }
    }
}

impl ChartOptions {
    /// Construct chart options directly from a [`ChartSpec`] declared in a `CaseSpec`.
    pub fn from_chart_spec(spec: &ChartSpec) -> Self {
        Self {
            title: spec.name.clone(),
            width: spec.width,
            height: spec.height,
            ..Self::default()
        }
    }
}

/// Series color palette (colorblind-friendly high-contrast engineering colors).
const PALETTE: [([u8; 4], &str); 8] = [
    ([37, 99, 235, 255], "#2563eb"),  // blue (continuity / baseline)
    ([5, 150, 105, 255], "#059669"),  // emerald (ux)
    ([8, 145, 178, 255], "#0891b2"),  // cyan (uy)
    ([124, 58, 237, 255], "#7c3aed"), // violet (uz)
    ([220, 38, 38, 255], "#dc2626"),  // red (energy / variant)
    ([217, 119, 6, 255], "#d97706"),  // amber
    ([219, 39, 119, 255], "#db2777"), // pink
    ([71, 85, 105, 255], "#475569"),  // slate
];

const BG_COLOR: [u8; 4] = [252, 253, 255, 255];
const PLOT_BG_COLOR: [u8; 4] = [255, 255, 255, 255];
const GRID_COLOR: [u8; 4] = [226, 232, 240, 255];
const AXIS_COLOR: [u8; 4] = [71, 85, 105, 255];
const TEXT_COLOR: [u8; 4] = [15, 23, 42, 255];
const MUTED_TEXT_COLOR: [u8; 4] = [71, 85, 105, 255];
const TOL_COLOR: [u8; 4] = [180, 83, 9, 255];

pub(crate) fn validate_dimensions(width: usize, height: usize) -> Result<()> {
    if !(MIN_CHART_DIM..=MAX_CHART_DIM).contains(&width)
        || !(MIN_CHART_DIM..=MAX_CHART_DIM).contains(&height)
    {
        return Err(CfdError::PostProcess(format!(
            "chart dimensions must be within {MIN_CHART_DIM}..={MAX_CHART_DIM}, got {width}x{height}"
        )));
    }
    Ok(())
}

pub(crate) fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

pub(crate) fn format_tick(val: f64) -> String {
    if !val.is_finite() {
        return "0".into();
    }
    if val.abs() < 1e-15 {
        return "0".into();
    }
    let av = val.abs();
    if !(1e-3..1e5).contains(&av) {
        return format!("{val:.1e}");
    }
    let mut s = if av >= 100.0 {
        format!("{val:.1}")
    } else if av >= 1.0 {
        format!("{val:.2}")
    } else if av >= 0.01 {
        format!("{val:.3}")
    } else {
        format!("{val:.4}")
    };
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" {
        "0".into()
    } else {
        s
    }
}

pub(crate) fn nice_ticks(min_v: f64, max_v: f64, target_count: usize) -> (f64, f64, Vec<f64>) {
    let count = target_count.max(2);
    let mut lo = min_v;
    let mut hi = max_v;
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0, vec![0.0, 0.5, 1.0]);
    }
    if (hi - lo).abs() <= 1e-15 * lo.abs().max(1.0) {
        let pad = if lo.abs() > 1e-12 { lo.abs() * 0.1 } else { 1.0 };
        lo -= pad;
        hi += pad;
    }
    let range = hi - lo;
    let rough_step = range / (count as f64);
    let mag = 10.0_f64.powf(rough_step.log10().floor());
    let norm = rough_step / mag;
    let step = if norm <= 1.5 {
        1.0 * mag
    } else if norm <= 3.0 {
        2.0 * mag
    } else if norm <= 7.0 {
        5.0 * mag
    } else {
        10.0 * mag
    };

    let nice_lo = (lo / step).floor() * step;
    let nice_hi = (hi / step).ceil() * step;
    let mut ticks = Vec::new();
    let mut k = 0usize;
    while k < 32 {
        let v = nice_lo + (k as f64) * step;
        if v > nice_hi + step * 1e-6 {
            break;
        }
        let clean = if v.abs() < step * 1e-9 { 0.0 } else { v };
        ticks.push(clean);
        k += 1;
    }
    if ticks.len() < 2 {
        ticks = vec![nice_lo, nice_hi];
    }
    (nice_lo, nice_hi, ticks)
}

// ---------- Residual Convergence Charts ----------

struct PreparedCurve {
    label: String,
    rgba: [u8; 4],
    hex: &'static str,
    dashed: bool,
    points: Vec<(f64, f64)>,
}

struct PreparedResiduals {
    curves: Vec<PreparedCurve>,
    x_min: f64,
    x_max: f64,
    x_ticks: Vec<f64>,
    y_min_exp: i32,
    y_max_exp: i32,
    tol_exp: Option<f64>,
}

fn prepare_residuals(history: &ResidualHistory, opts: &ChartOptions) -> Result<PreparedResiduals> {
    validate_dimensions(opts.width, opts.height)?;
    if history.is_empty() {
        return Err(CfdError::PostProcess(
            "cannot render residual chart for empty ResidualHistory".into(),
        ));
    }

    let mut raw_series: Vec<(&str, &[f64], usize)> = Vec::new();
    if !history.continuity.is_empty() {
        raw_series.push(("continuity", &history.continuity, 0));
    }
    if !history.ux.is_empty() {
        raw_series.push(("u_x", &history.ux, 1));
    }
    if !history.uy.is_empty() {
        raw_series.push(("u_y", &history.uy, 2));
    }
    if !history.uz.is_empty() {
        raw_series.push(("u_z", &history.uz, 3));
    }
    if !history.energy.is_empty() {
        raw_series.push(("energy", &history.energy, 4));
    }
    for (idx, (k, v)) in history.extra.iter().enumerate() {
        if !v.is_empty() {
            raw_series.push((k.as_str(), v.as_slice(), 5 + idx));
        }
    }
    if raw_series.is_empty() {
        return Err(CfdError::PostProcess(
            "ResidualHistory has no populated residual curves".into(),
        ));
    }

    let mut min_log = f64::INFINITY;
    let mut max_log = f64::NEG_INFINITY;
    let mut x_lo = f64::INFINITY;
    let mut x_hi = f64::NEG_INFINITY;

    let mut curves = Vec::with_capacity(raw_series.len());
    for (label, vals, color_idx) in raw_series {
        let (rgba, hex) = PALETTE[color_idx % PALETTE.len()];
        let n = history.iterations.len().min(vals.len());
        let mut pts = Vec::with_capacity(n);
        for (&iter_num, &raw_v) in history.iterations.iter().zip(vals.iter()) {
            let x = iter_num as f64;
            if raw_v.is_finite() {
                let lv = raw_v.abs().max(LOG_FLOOR).log10();
                min_log = min_log.min(lv);
                max_log = max_log.max(lv);
                x_lo = x_lo.min(x);
                x_hi = x_hi.max(x);
                pts.push((x, lv));
            } else {
                pts.push((x, f64::NAN));
            }
        }
        if pts.iter().any(|(_, y)| y.is_finite()) {
            curves.push(PreparedCurve {
                label: label.to_string(),
                rgba,
                hex,
                dashed: false,
                points: pts,
            });
        }
    }

    if curves.is_empty() || !min_log.is_finite() || !max_log.is_finite() {
        return Err(CfdError::PostProcess(
            "ResidualHistory contains no finite residual values".into(),
        ));
    }

    let tol_exp = opts
        .tolerance_line
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.max(LOG_FLOOR).log10());
    if let Some(te) = tol_exp {
        min_log = min_log.min(te);
        max_log = max_log.max(te);
    }

    let mut y_min_exp = min_log.floor() as i32;
    let mut y_max_exp = max_log.ceil() as i32;
    if y_max_exp <= y_min_exp {
        y_max_exp = y_min_exp + 1;
        y_min_exp -= 1;
    }

    let (x_min, x_max, x_ticks) = nice_ticks(x_lo, x_hi, 6);
    Ok(PreparedResiduals {
        curves,
        x_min,
        x_max,
        x_ticks,
        y_min_exp,
        y_max_exp,
        tol_exp,
    })
}

/// Render a deterministic vector SVG log10 residual convergence chart.
pub fn render_residuals_svg(history: &ResidualHistory, opts: &ChartOptions) -> Result<String> {
    let prep = prepare_residuals(history, opts)?;
    let w = opts.width;
    let h = opts.height;
    let pad_l = 78.0_f64;
    let pad_r = 28.0_f64;
    let pad_t = 48.0_f64;
    let pad_b = 58.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(16.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(16.0);

    let map_x = |x: f64| -> f64 {
        pad_l + ((x - prep.x_min) / (prep.x_max - prep.x_min).max(1e-12)) * plot_w
    };
    let y_lo = prep.y_min_exp as f64;
    let y_hi = prep.y_max_exp as f64;
    let map_y = |ly: f64| -> f64 { pad_t + (1.0 - (ly - y_lo) / (y_hi - y_lo).max(1.0)) * plot_h };

    let mut svg = String::with_capacity(4096);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">"
    );
    let _ = writeln!(
        svg,
        "<rect width=\"{w}\" height=\"{h}\" fill=\"#fcfdff\"/>"
    );
    let _ = writeln!(
        svg,
        "<rect x=\"{pad_l:.1}\" y=\"{pad_t:.1}\" width=\"{plot_w:.1}\" height=\"{plot_h:.1}\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>"
    );

    // Title
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"28\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"15\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        w as f64 * 0.5,
        escape_xml(&opts.title)
    );

    // Gridlines & ticks (Y: log10 decades)
    let exp_span = (prep.y_max_exp - prep.y_min_exp).max(1);
    let exp_step = ((exp_span + 7) / 8).max(1);
    let mut e = prep.y_min_exp;
    while e <= prep.y_max_exp {
        let py = map_y(e as f64);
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
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace,sans-serif\" font-size=\"11\" fill=\"#475569\">1e{e}</text>",
            pad_l - 8.0,
            py + 4.0
        );
        e += exp_step;
    }

    // Gridlines & ticks (X: iterations)
    for &xt in &prep.x_ticks {
        let px = map_x(xt);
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
            "<text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"11\" fill=\"#475569\">{}</text>",
            pad_t + plot_h + 18.0,
            escape_xml(&format_tick(xt))
        );
    }

    // Optional convergence tolerance threshold line
    if let Some(te) = prep.tol_exp {
        let ty = map_y(te);
        let _ = writeln!(
            svg,
            "<line x1=\"{pad_l:.1}\" y1=\"{ty:.1}\" x2=\"{:.1}\" y2=\"{ty:.1}\" stroke=\"#b45309\" stroke-width=\"1.5\" stroke-dasharray=\"6,4\"/>",
            pad_l + plot_w
        );
        if let Some(tol_v) = opts.tolerance_line {
            let text_y = if ty - 4.0 < pad_t + 12.0 {
                ty + 12.0
            } else {
                ty - 4.0
            };
            let _ = writeln!(
                svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"start\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#b45309\">tol={tol_v:.1e}</text>",
                pad_l + 6.0,
                text_y
            );
        }
    }

    // Residual curves
    for curve in &prep.curves {
        write_svg_curve_segments(&mut svg, &curve.points, map_x, map_y, curve.hex, curve.dashed);
    }

    // Axes border
    let _ = writeln!(
        svg,
        "<polyline points=\"{pad_l:.1},{pad_t:.1} {pad_l:.1},{:.1} {:.1},{:.1}\" fill=\"none\" stroke=\"#334155\" stroke-width=\"1.5\"/>",
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h
    );

    // Axis titles
    let x_lbl = opts.x_label.as_deref().unwrap_or("Iteration");
    let y_lbl = opts.y_label.as_deref().unwrap_or("Residual (log10)");
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#1e293b\">{}</text>",
        pad_l + plot_w * 0.5,
        h as f64 - 14.0,
        escape_xml(x_lbl)
    );
    let _ = writeln!(
        svg,
        "<text x=\"18\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#1e293b\" transform=\"rotate(-90 18 {:.1})\">{}</text>",
        pad_t + plot_h * 0.5,
        pad_t + plot_h * 0.5,
        escape_xml(y_lbl)
    );

    // Legend (top-right inside plot)
    if opts.show_legend {
        write_svg_legend(&mut svg, &prep.curves, pad_l + plot_w - 12.0, pad_t + 12.0);
    }

    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Render a deterministic raster PNG log10 residual convergence chart.
pub fn render_residuals_png(history: &ResidualHistory, opts: &ChartOptions) -> Result<Vec<u8>> {
    let prep = prepare_residuals(history, opts)?;
    let w = opts.width;
    let h = opts.height;
    let mut canvas = RgbaCanvas::new(w, h, BG_COLOR);

    let pad_l = 78.0_f64;
    let pad_r = 28.0_f64;
    let pad_t = 48.0_f64;
    let pad_b = 58.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(16.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(16.0);

    canvas.fill_rect(
        pad_l as i32,
        pad_t as i32,
        plot_w as i32,
        plot_h as i32,
        PLOT_BG_COLOR,
    );
    canvas.stroke_rect(
        pad_l as i32,
        pad_t as i32,
        plot_w as i32,
        plot_h as i32,
        GRID_COLOR,
    );

    let map_x = |x: f64| -> f64 {
        pad_l + ((x - prep.x_min) / (prep.x_max - prep.x_min).max(1e-12)) * plot_w
    };
    let y_lo = prep.y_min_exp as f64;
    let y_hi = prep.y_max_exp as f64;
    let map_y = |ly: f64| -> f64 { pad_t + (1.0 - (ly - y_lo) / (y_hi - y_lo).max(1.0)) * plot_h };

    // Title
    canvas.draw_text_center((w / 2) as i32, 14, &opts.title, 2, TEXT_COLOR);

    // Y grid & decade ticks
    let exp_span = (prep.y_max_exp - prep.y_min_exp).max(1);
    let exp_step = ((exp_span + 7) / 8).max(1);
    let mut e = prep.y_min_exp;
    while e <= prep.y_max_exp {
        let py = map_y(e as f64);
        if opts.show_grid {
            canvas.draw_line(pad_l, py, pad_l + plot_w, py, 1, GRID_COLOR);
        }
        canvas.draw_line(pad_l - 4.0, py, pad_l, py, 1, AXIS_COLOR);
        let lbl = format!("1e{e}");
        canvas.draw_text_right(pad_l as i32 - 8, py as i32 - 3, &lbl, 1, MUTED_TEXT_COLOR);
        e += exp_step;
    }

    // X grid & ticks
    for &xt in &prep.x_ticks {
        let px = map_x(xt);
        if opts.show_grid {
            canvas.draw_line(px, pad_t, px, pad_t + plot_h, 1, GRID_COLOR);
        }
        canvas.draw_line(px, pad_t + plot_h, px, pad_t + plot_h + 4.0, 1, AXIS_COLOR);
        let lbl = format_tick(xt);
        canvas.draw_text_center(px as i32, (pad_t + plot_h) as i32 + 10, &lbl, 1, MUTED_TEXT_COLOR);
    }

    // Optional tolerance line
    if let Some(te) = prep.tol_exp {
        let ty = map_y(te);
        canvas.draw_dashed_line((pad_l, ty), (pad_l + plot_w, ty), 1, (6.0, 4.0), TOL_COLOR);
        if let Some(tol_v) = opts.tolerance_line {
            let lbl = format!("tol={tol_v:.1e}");
            let text_y = if ty - 11.0 < pad_t + 2.0 {
                ty as i32 + 4
            } else {
                ty as i32 - 11
            };
            canvas.draw_text(pad_l as i32 + 6, text_y, &lbl, 1, TOL_COLOR);
        }
    }

    // Curves
    for curve in &prep.curves {
        draw_canvas_curve(&mut canvas, &curve.points, map_x, map_y, curve.rgba, curve.dashed, false);
    }

    // Axes
    canvas.draw_line(pad_l, pad_t, pad_l, pad_t + plot_h, 2, AXIS_COLOR);
    canvas.draw_line(
        pad_l,
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h,
        2,
        AXIS_COLOR,
    );

    // Axis titles
    let x_lbl = opts.x_label.as_deref().unwrap_or("Iteration");
    let y_lbl = opts.y_label.as_deref().unwrap_or("Residual (log10)");
    canvas.draw_text_center(
        (pad_l + plot_w * 0.5) as i32,
        h as i32 - 18,
        x_lbl,
        1,
        TEXT_COLOR,
    );
    canvas.draw_text_vertical(12, (pad_t + plot_h * 0.5) as i32, y_lbl, 1, TEXT_COLOR);

    if opts.show_legend {
        draw_canvas_legend(
            &mut canvas,
            &prep.curves,
            (pad_l + plot_w) as i32 - 10,
            pad_t as i32 + 10,
        );
    }

    Ok(canvas.encode_png())
}

// ---------- Dual-Variant Profile Curve Comparison Charts ----------

struct PreparedComparison {
    curves: Vec<PreparedCurve>,
    x_min: f64,
    x_max: f64,
    x_ticks: Vec<f64>,
    y_min: f64,
    y_max: f64,
    y_ticks: Vec<f64>,
    x_label: String,
    y_label: String,
    subtitle: Option<String>,
}

fn prepare_comparison(
    baseline: &ExternalSeries,
    variant: &ExternalSeries,
    opts: &ChartOptions,
) -> Result<PreparedComparison> {
    validate_dimensions(opts.width, opts.height)?;
    if baseline.is_empty() || variant.is_empty() {
        return Err(CfdError::PostProcess(
            "cannot render comparison chart with empty series".into(),
        ));
    }

    let mut x_lo = f64::INFINITY;
    let mut x_hi = f64::NEG_INFINITY;
    let mut y_lo = f64::INFINITY;
    let mut y_hi = f64::NEG_INFINITY;

    let collect_pts = |s: &ExternalSeries,
                       x_lo: &mut f64,
                       x_hi: &mut f64,
                       y_lo: &mut f64,
                       y_hi: &mut f64|
     -> Vec<(f64, f64)> {
        s.x.iter()
            .copied()
            .zip(s.y.iter().copied())
            .map(|(x, y)| {
                if x.is_finite() && y.is_finite() {
                    *x_lo = x_lo.min(x);
                    *x_hi = x_hi.max(x);
                    *y_lo = y_lo.min(y);
                    *y_hi = y_hi.max(y);
                    (x, y)
                } else {
                    (x, f64::NAN)
                }
            })
            .collect()
    };

    let base_pts = collect_pts(baseline, &mut x_lo, &mut x_hi, &mut y_lo, &mut y_hi);
    let var_pts = collect_pts(variant, &mut x_lo, &mut x_hi, &mut y_lo, &mut y_hi);

    if !x_lo.is_finite() || !y_lo.is_finite() {
        return Err(CfdError::PostProcess(
            "comparison series contain no finite (x, y) data points".into(),
        ));
    }

    let (x_min, x_max, x_ticks) = nice_ticks(x_lo, x_hi, 6);
    let (y_min, y_max, y_ticks) = nice_ticks(y_lo, y_hi, 6);

    let subtitle = compare_series(baseline, variant).ok().map(|d| {
        if let Some(rel) = d.rel_l2_pct {
            format!(
                "RMSE={} | max|d|={} | relL2={rel:.2}%",
                format_tick(d.rmse),
                format_tick(d.max_abs_diff)
            )
        } else {
            format!(
                "RMSE={} | max|d|={}",
                format_tick(d.rmse),
                format_tick(d.max_abs_diff)
            )
        }
    });

    let curves = vec![
        PreparedCurve {
            label: baseline.name.clone(),
            rgba: PALETTE[0].0,
            hex: PALETTE[0].1,
            dashed: false,
            points: base_pts,
        },
        PreparedCurve {
            label: variant.name.clone(),
            rgba: PALETTE[4].0,
            hex: PALETTE[4].1,
            dashed: true,
            points: var_pts,
        },
    ];

    Ok(PreparedComparison {
        curves,
        x_min,
        x_max,
        x_ticks,
        y_min,
        y_max,
        y_ticks,
        x_label: opts
            .x_label
            .clone()
            .unwrap_or_else(|| baseline.x_label.clone()),
        y_label: opts
            .y_label
            .clone()
            .unwrap_or_else(|| baseline.y_label.clone()),
        subtitle,
    })
}

/// Render a deterministic vector SVG dual-variant (`baseline` vs `variant`) profile comparison chart.
pub fn render_comparison_svg(
    baseline: &ExternalSeries,
    variant: &ExternalSeries,
    opts: &ChartOptions,
) -> Result<String> {
    let prep = prepare_comparison(baseline, variant, opts)?;
    let w = opts.width;
    let h = opts.height;
    let pad_l = 82.0_f64;
    let pad_r = 28.0_f64;
    let pad_t = if prep.subtitle.is_some() { 58.0 } else { 46.0 };
    let pad_b = 58.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(16.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(16.0);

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
    let _ = writeln!(
        svg,
        "<rect width=\"{w}\" height=\"{h}\" fill=\"#fcfdff\"/>"
    );
    let _ = writeln!(
        svg,
        "<rect x=\"{pad_l:.1}\" y=\"{pad_t:.1}\" width=\"{plot_w:.1}\" height=\"{plot_h:.1}\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>"
    );

    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"26\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"15\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        w as f64 * 0.5,
        escape_xml(&opts.title)
    );
    if let Some(ref sub) = prep.subtitle {
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"44\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"11\" fill=\"#475569\">{}</text>",
            w as f64 * 0.5,
            escape_xml(sub)
        );
    }

    // Y grid & ticks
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
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace,sans-serif\" font-size=\"11\" fill=\"#475569\">{}</text>",
            pad_l - 8.0,
            py + 4.0,
            escape_xml(&format_tick(yt))
        );
    }

    // X grid & ticks
    for &xt in &prep.x_ticks {
        let px = map_x(xt);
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
            "<text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"11\" fill=\"#475569\">{}</text>",
            pad_t + plot_h + 18.0,
            escape_xml(&format_tick(xt))
        );
    }

    // Curves + markers
    for curve in &prep.curves {
        write_svg_curve_segments(&mut svg, &curve.points, map_x, map_y, curve.hex, curve.dashed);
        if curve.points.len() <= 64 {
            for &(x, y) in &curve.points {
                if x.is_finite() && y.is_finite() {
                    let _ = writeln!(
                        svg,
                        "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3\" fill=\"{}\"/>",
                        map_x(x),
                        map_y(y),
                        curve.hex
                    );
                }
            }
        }
    }

    // Axes border
    let _ = writeln!(
        svg,
        "<polyline points=\"{pad_l:.1},{pad_t:.1} {pad_l:.1},{:.1} {:.1},{:.1}\" fill=\"none\" stroke=\"#334155\" stroke-width=\"1.5\"/>",
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h
    );

    // Axis titles
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#1e293b\">{}</text>",
        pad_l + plot_w * 0.5,
        h as f64 - 14.0,
        escape_xml(&prep.x_label)
    );
    let _ = writeln!(
        svg,
        "<text x=\"18\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"12\" font-weight=\"600\" fill=\"#1e293b\" transform=\"rotate(-90 18 {:.1})\">{}</text>",
        pad_t + plot_h * 0.5,
        pad_t + plot_h * 0.5,
        escape_xml(&prep.y_label)
    );

    if opts.show_legend {
        write_svg_legend(&mut svg, &prep.curves, pad_l + plot_w - 12.0, pad_t + 12.0);
    }

    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Render a deterministic raster PNG dual-variant (`baseline` vs `variant`) profile comparison chart.
pub fn render_comparison_png(
    baseline: &ExternalSeries,
    variant: &ExternalSeries,
    opts: &ChartOptions,
) -> Result<Vec<u8>> {
    let prep = prepare_comparison(baseline, variant, opts)?;
    let w = opts.width;
    let h = opts.height;
    let mut canvas = RgbaCanvas::new(w, h, BG_COLOR);

    let pad_l = 82.0_f64;
    let pad_r = 28.0_f64;
    let pad_t = if prep.subtitle.is_some() { 58.0 } else { 46.0 };
    let pad_b = 58.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(16.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(16.0);

    canvas.fill_rect(
        pad_l as i32,
        pad_t as i32,
        plot_w as i32,
        plot_h as i32,
        PLOT_BG_COLOR,
    );

    let map_x = |x: f64| -> f64 {
        pad_l + ((x - prep.x_min) / (prep.x_max - prep.x_min).max(1e-12)) * plot_w
    };
    let map_y = |y: f64| -> f64 {
        pad_t + (1.0 - (y - prep.y_min) / (prep.y_max - prep.y_min).max(1e-12)) * plot_h
    };

    canvas.draw_text_center((w / 2) as i32, 12, &opts.title, 2, TEXT_COLOR);
    if let Some(ref sub) = prep.subtitle {
        canvas.draw_text_center((w / 2) as i32, 34, sub, 1, MUTED_TEXT_COLOR);
    }

    for &yt in &prep.y_ticks {
        let py = map_y(yt);
        if opts.show_grid {
            canvas.draw_line(pad_l, py, pad_l + plot_w, py, 1, GRID_COLOR);
        }
        canvas.draw_line(pad_l - 4.0, py, pad_l, py, 1, AXIS_COLOR);
        canvas.draw_text_right(
            pad_l as i32 - 8,
            py as i32 - 3,
            &format_tick(yt),
            1,
            MUTED_TEXT_COLOR,
        );
    }

    for &xt in &prep.x_ticks {
        let px = map_x(xt);
        if opts.show_grid {
            canvas.draw_line(px, pad_t, px, pad_t + plot_h, 1, GRID_COLOR);
        }
        canvas.draw_line(px, pad_t + plot_h, px, pad_t + plot_h + 4.0, 1, AXIS_COLOR);
        canvas.draw_text_center(
            px as i32,
            (pad_t + plot_h) as i32 + 10,
            &format_tick(xt),
            1,
            MUTED_TEXT_COLOR,
        );
    }

    for curve in &prep.curves {
        let markers = curve.points.len() <= 64;
        draw_canvas_curve(
            &mut canvas,
            &curve.points,
            map_x,
            map_y,
            curve.rgba,
            curve.dashed,
            markers,
        );
    }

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
        (pad_l + plot_w * 0.5) as i32,
        h as i32 - 18,
        &prep.x_label,
        1,
        TEXT_COLOR,
    );
    canvas.draw_text_vertical(12, (pad_t + plot_h * 0.5) as i32, &prep.y_label, 1, TEXT_COLOR);

    if opts.show_legend {
        draw_canvas_legend(
            &mut canvas,
            &prep.curves,
            (pad_l + plot_w) as i32 - 10,
            pad_t as i32 + 10,
        );
    }

    Ok(canvas.encode_png())
}

// ---------- Dual-Variant Metric Bar Comparison Charts ----------

fn metric_delta_badge(m: &crate::post::MetricDelta) -> String {
    if let Some(rel) = m.rel_delta_pct {
        let sign = if rel >= 0.0 { "+" } else { "" };
        format!("{sign}{rel:.1}%")
    } else {
        let sign = if m.abs_delta >= 0.0 { "+" } else { "" };
        format!("{sign}{}", format_tick(m.abs_delta))
    }
}

fn metric_value_pair(m: &crate::post::MetricDelta) -> String {
    format!("{}->{}", format_tick(m.baseline), format_tick(m.variant))
}

fn metric_right_annotation(m: &crate::post::MetricDelta, max_chars: usize) -> String {
    let badge = metric_delta_badge(m);
    let full = format!("{badge} ({})", metric_value_pair(m));
    if full.chars().count() <= max_chars {
        full
    } else if badge.chars().count() <= max_chars {
        badge
    } else {
        badge.chars().take(max_chars).collect()
    }
}

fn use_horizontal_metric_layout(cmp: &VariantComparison, width: usize) -> bool {
    let n = cmp.metrics.len();
    if n > 6 {
        return true;
    }
    let vert_plot_w = (width as f64 - 64.0 - 28.0).max(16.0);
    let group_w = vert_plot_w / (n.max(1) as f64);
    let max_label_px = cmp
        .metrics
        .iter()
        .map(|m| {
            let name_px = compact_bar_label(&m.name, 10).chars().count() as f64 * 6.4;
            let val_px = metric_value_pair(m).chars().count() as f64 * 6.0;
            let badge_px = metric_delta_badge(m).chars().count() as f64 * 6.4;
            name_px.max(val_px).max(badge_px)
        })
        .fold(0.0_f64, f64::max);
    max_label_px + 10.0 > group_w
}

fn write_svg_two_item_legend(
    svg: &mut String,
    chart_w: usize,
    ly: f64,
    font_size: f64,
    first: (&str, &str),
    second: (&str, &str),
) {
    let (first_label, first_hex) = first;
    let (second_label, second_hex) = second;
    let char_w = font_size * 0.62;
    let w1 = 16.0 + (first_label.chars().count() as f64) * char_w;
    let w2 = 16.0 + (second_label.chars().count() as f64) * char_w;
    let gap = 22.0;
    let total_w = w1 + gap + w2;
    let lx1 = ((chart_w as f64 - total_w) * 0.5).max(8.0);
    let lx2 = lx1 + w1 + gap;

    let _ = writeln!(
        svg,
        "<rect x=\"{lx1:.1}\" y=\"{:.1}\" width=\"12\" height=\"8\" fill=\"{first_hex}\"/>",
        ly - 7.0
    );
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{ly:.1}\" font-family=\"monospace,sans-serif\" font-size=\"{font_size:.1}\" fill=\"#1e293b\">{}</text>",
        lx1 + 16.0,
        escape_xml(first_label)
    );
    let _ = writeln!(
        svg,
        "<rect x=\"{lx2:.1}\" y=\"{:.1}\" width=\"12\" height=\"8\" fill=\"{second_hex}\"/>",
        ly - 7.0
    );
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{ly:.1}\" font-family=\"monospace,sans-serif\" font-size=\"{font_size:.1}\" fill=\"#1e293b\">{}</text>",
        lx2 + 16.0,
        escape_xml(second_label)
    );
}

fn draw_canvas_two_item_legend(
    canvas: &mut RgbaCanvas,
    chart_w: usize,
    y: i32,
    first_label: &str,
    first_rgba: [u8; 4],
    second_label: &str,
    second_rgba: [u8; 4],
) {
    let w1 = 16 + (first_label.chars().count() as i32) * 6;
    let w2 = 16 + (second_label.chars().count() as i32) * 6;
    let gap = 20;
    let total_w = w1 + gap + w2;
    let lx1 = ((chart_w as i32 - total_w) / 2).max(8);
    let lx2 = lx1 + w1 + gap;
    canvas.fill_rect(lx1, y, 12, 8, first_rgba);
    canvas.draw_text(lx1 + 16, y, first_label, 1, TEXT_COLOR);
    canvas.fill_rect(lx2, y, 12, 8, second_rgba);
    canvas.draw_text(lx2 + 16, y, second_label, 1, TEXT_COLOR);
}

fn render_metric_comparison_horizontal_svg(
    cmp: &VariantComparison,
    opts: &ChartOptions,
) -> Result<String> {
    let w = opts.width;
    let h = opts.height;
    let n = cmp.metrics.len();
    let pad_t = if opts.show_legend { 48.0_f64 } else { 36.0_f64 };
    let pad_b = 28.0_f64;
    let plot_h = (h as f64 - pad_t - pad_b).max(16.0);
    let row_h = plot_h / (n as f64);

    let label_font = (row_h * 0.52).clamp(6.5, 10.0);
    let val_font = (row_h * 0.48).clamp(6.0, 9.0);

    let left_labels: Vec<String> = cmp
        .metrics
        .iter()
        .map(|m| compact_bar_label(&m.name, 14))
        .collect();
    let max_left_chars = left_labels
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(6);
    let max_pad_l = (w as f64 * 0.28).max(72.0);
    let pad_l = ((max_left_chars as f64) * (label_font * 0.62) + 18.0).clamp(72.0, max_pad_l);

    let max_pad_r = (w as f64 * 0.32).clamp(96.0, 210.0);
    let max_right_chars = ((max_pad_r - 16.0) / (val_font * 0.62)).floor().max(8.0) as usize;
    let right_labels: Vec<String> = cmp
        .metrics
        .iter()
        .map(|m| metric_right_annotation(m, max_right_chars))
        .collect();
    let max_right_used = right_labels
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(8);
    let pad_r = ((max_right_used as f64) * (val_font * 0.62) + 16.0).clamp(76.0, max_pad_r);

    let plot_w = (w as f64 - pad_l - pad_r).max(32.0);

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
        write_svg_two_item_legend(
            &mut svg,
            w,
            39.0,
            10.0,
            (&cmp.baseline_label, PALETTE[0].1),
            (&cmp.variant_label, PALETTE[4].1),
        );
    }

    // Subtle alternating row bands
    for i in 0..n {
        if i % 2 == 1 {
            let ry = pad_t + (i as f64) * row_h;
            let _ = writeln!(
                svg,
                "<rect x=\"{:.1}\" y=\"{ry:.1}\" width=\"{:.1}\" height=\"{row_h:.1}\" fill=\"#f8fafc\"/>",
                pad_l + 0.5,
                (plot_w - 1.0).max(1.0)
            );
        }
    }

    // Vertical gridlines & bottom X-axis percentage ticks (0%..100%)
    let tick_y = pad_t + plot_h + 15.0;
    for pct in [0, 25, 50, 75, 100] {
        let frac = (pct as f64) / 100.0;
        let px = pad_l + frac * plot_w;
        if opts.show_grid {
            let _ = writeln!(
                svg,
                "<line x1=\"{px:.1}\" y1=\"{pad_t:.1}\" x2=\"{px:.1}\" y2=\"{:.1}\" stroke=\"#e2e8f0\" stroke-width=\"1\"/>",
                pad_t + plot_h
            );
        }
        let _ = writeln!(
            svg,
            "<text x=\"{px:.1}\" y=\"{tick_y:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"9\" fill=\"#475569\">{pct}%</text>"
        );
    }

    let bar_h = ((row_h - 5.0) * 0.45).clamp(2.0, 9.5);
    let bar_gap = (row_h * 0.06).clamp(0.8, 2.0);
    for (i, m) in cmp.metrics.iter().enumerate() {
        let cy = pad_t + (i as f64 + 0.5) * row_h;
        let base_abs = if m.baseline.is_finite() { m.baseline.abs() } else { 0.0 };
        let var_abs = if m.variant.is_finite() { m.variant.abs() } else { 0.0 };
        let scale = base_abs.max(var_abs).max(1e-12);
        let bw = (base_abs / scale) * plot_w * 0.96;
        let vw = (var_abs / scale) * plot_w * 0.96;

        let by = cy - bar_gap * 0.5 - bar_h;
        let vy = cy + bar_gap * 0.5;
        let _ = writeln!(
            svg,
            "<rect x=\"{pad_l:.1}\" y=\"{by:.1}\" width=\"{bw:.1}\" height=\"{bar_h:.1}\" fill=\"{}\" rx=\"1.5\"/>",
            PALETTE[0].1
        );
        let _ = writeln!(
            svg,
            "<rect x=\"{pad_l:.1}\" y=\"{vy:.1}\" width=\"{vw:.1}\" height=\"{bar_h:.1}\" fill=\"{}\" rx=\"1.5\"/>",
            PALETTE[4].1
        );

        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace,sans-serif\" font-size=\"{label_font:.1}\" fill=\"#1e293b\">{}</text>",
            pad_l - 8.0,
            cy + label_font * 0.30,
            escape_xml(&left_labels[i])
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"start\" font-family=\"monospace,sans-serif\" font-size=\"{val_font:.1}\" font-weight=\"600\" fill=\"#0f172a\">{}</text>",
            pad_l + plot_w + 8.0,
            cy + val_font * 0.30,
            escape_xml(&right_labels[i])
        );
    }

    // Axes border
    let _ = writeln!(
        svg,
        "<polyline points=\"{pad_l:.1},{pad_t:.1} {pad_l:.1},{:.1} {:.1},{:.1}\" fill=\"none\" stroke=\"#334155\" stroke-width=\"1.5\"/>",
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h
    );

    svg.push_str("</svg>\n");
    Ok(svg)
}

fn render_metric_comparison_horizontal_png(
    cmp: &VariantComparison,
    opts: &ChartOptions,
) -> Result<Vec<u8>> {
    let w = opts.width;
    let h = opts.height;
    let n = cmp.metrics.len();
    let mut canvas = RgbaCanvas::new(w, h, BG_COLOR);

    let pad_t = if opts.show_legend { 48.0_f64 } else { 36.0_f64 };
    let pad_b = 26.0_f64;
    let plot_h = (h as f64 - pad_t - pad_b).max(16.0);
    let row_h = plot_h / (n as f64);

    let left_labels: Vec<String> = cmp
        .metrics
        .iter()
        .map(|m| compact_bar_label(&m.name, 14))
        .collect();
    let max_left_chars = left_labels
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(6);
    let max_pad_l = (w as f64 * 0.28).max(72.0);
    let pad_l = ((max_left_chars as f64) * 6.0 + 18.0).clamp(72.0, max_pad_l);

    let max_pad_r = (w as f64 * 0.32).clamp(96.0, 210.0);
    let max_right_chars = ((max_pad_r - 16.0) / 6.0).floor().max(8.0) as usize;
    let right_labels: Vec<String> = cmp
        .metrics
        .iter()
        .map(|m| metric_right_annotation(m, max_right_chars))
        .collect();
    let max_right_used = right_labels
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(8);
    let pad_r = ((max_right_used as f64) * 6.0 + 16.0).clamp(76.0, max_pad_r);

    let plot_w = (w as f64 - pad_l - pad_r).max(32.0);

    canvas.fill_rect(
        pad_l as i32,
        pad_t as i32,
        plot_w as i32,
        plot_h as i32,
        PLOT_BG_COLOR,
    );
    canvas.draw_text_center((w / 2) as i32, 8, &opts.title, 2, TEXT_COLOR);

    if opts.show_legend {
        draw_canvas_two_item_legend(
            &mut canvas,
            w,
            30,
            &cmp.baseline_label,
            PALETTE[0].0,
            &cmp.variant_label,
            PALETTE[4].0,
        );
    }

    for i in 0..n {
        if i % 2 == 1 {
            let ry = (pad_t + (i as f64) * row_h).round() as i32;
            canvas.fill_rect(
                pad_l as i32 + 1,
                ry,
                (plot_w as i32 - 2).max(1),
                row_h.round().max(1.0) as i32,
                [248, 250, 252, 255],
            );
        }
    }

    let y_axis_bot = (pad_t + plot_h) as i32;
    for pct in [0, 25, 50, 75, 100] {
        let frac = (pct as f64) / 100.0;
        let px = pad_l + frac * plot_w;
        if opts.show_grid {
            canvas.draw_line(px, pad_t, px, pad_t + plot_h, 1, GRID_COLOR);
        }
        canvas.draw_text_center(
            px.round() as i32,
            y_axis_bot + 8,
            &format!("{pct}%"),
            1,
            MUTED_TEXT_COLOR,
        );
    }

    let bar_h = ((row_h - 5.0) * 0.45).clamp(2.0, 9.0).round().max(2.0) as i32;
    let bar_gap = (row_h * 0.06).clamp(1.0, 2.0).round() as i32;
    for (i, m) in cmp.metrics.iter().enumerate() {
        let cy = (pad_t + (i as f64 + 0.5) * row_h).round() as i32;
        let base_abs = if m.baseline.is_finite() { m.baseline.abs() } else { 0.0 };
        let var_abs = if m.variant.is_finite() { m.variant.abs() } else { 0.0 };
        let scale = base_abs.max(var_abs).max(1e-12);
        let bw = ((base_abs / scale) * plot_w * 0.96).round() as i32;
        let vw = ((var_abs / scale) * plot_w * 0.96).round() as i32;

        let by = cy - bar_gap / 2 - bar_h;
        let vy = cy + (bar_gap + 1) / 2;
        canvas.fill_rect(pad_l as i32, by, bw, bar_h, PALETTE[0].0);
        canvas.fill_rect(pad_l as i32, vy, vw, bar_h, PALETTE[4].0);

        canvas.draw_text_right(pad_l as i32 - 8, cy - 3, &left_labels[i], 1, TEXT_COLOR);
        canvas.draw_text(
            (pad_l + plot_w) as i32 + 8,
            cy - 3,
            &right_labels[i],
            1,
            TEXT_COLOR,
        );
    }

    canvas.draw_line(pad_l, pad_t, pad_l, pad_t + plot_h, 2, AXIS_COLOR);
    canvas.draw_line(
        pad_l,
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h,
        2,
        AXIS_COLOR,
    );

    Ok(canvas.encode_png())
}

/// Render a deterministic vector SVG grouped bar chart comparing [`VariantComparison`] metrics.
///
/// Automatically switches to a horizontal grouped bar layout whenever `metrics.len() > 6` or
/// vertical column labels would otherwise crowd, preventing text overlap at `640×380`.
pub fn render_metric_comparison_svg(
    cmp: &VariantComparison,
    opts: &ChartOptions,
) -> Result<String> {
    validate_dimensions(opts.width, opts.height)?;
    if cmp.metrics.is_empty() {
        return Err(CfdError::PostProcess(
            "cannot render metric comparison chart with 0 metrics".into(),
        ));
    }

    if use_horizontal_metric_layout(cmp, opts.width) {
        return render_metric_comparison_horizontal_svg(cmp, opts);
    }

    let w = opts.width;
    let h = opts.height;
    let pad_l = 64.0_f64;
    let pad_r = 28.0_f64;
    let pad_t = 58.0_f64;
    let pad_b = 76.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(16.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(16.0);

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
        "<text x=\"{:.1}\" y=\"26\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"15\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        w as f64 * 0.5,
        escape_xml(&opts.title)
    );

    // Normalized relative scale gridlines (0%..100% per metric max)
    for pct in [0, 25, 50, 75, 100] {
        let frac = (pct as f64) / 100.0;
        let py = pad_t + (1.0 - frac) * plot_h;
        if opts.show_grid {
            let _ = writeln!(
                svg,
                "<line x1=\"{pad_l:.1}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"#e2e8f0\" stroke-width=\"1\"/>",
                pad_l + plot_w
            );
        }
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{pct}%</text>",
            pad_l - 8.0,
            py + 3.0
        );
    }

    let n = cmp.metrics.len();
    let group_w = plot_w / (n as f64);
    let bar_w = (group_w * 0.30).clamp(6.0, 42.0);
    let gap = (bar_w * 0.25).max(3.0);

    for (i, m) in cmp.metrics.iter().enumerate() {
        let cx = pad_l + (i as f64 + 0.5) * group_w;
        let base_abs = if m.baseline.is_finite() { m.baseline.abs() } else { 0.0 };
        let var_abs = if m.variant.is_finite() { m.variant.abs() } else { 0.0 };
        let scale = base_abs.max(var_abs).max(1e-12);
        let bh = (base_abs / scale) * plot_h * 0.88;
        let vh = (var_abs / scale) * plot_h * 0.88;
        let y_base = pad_t + plot_h;

        let bx = cx - gap * 0.5 - bar_w;
        let vx = cx + gap * 0.5;
        let _ = writeln!(
            svg,
            "<rect x=\"{bx:.1}\" y=\"{:.1}\" width=\"{bar_w:.1}\" height=\"{bh:.1}\" fill=\"{}\" rx=\"2\"/>",
            y_base - bh,
            PALETTE[0].1
        );
        let _ = writeln!(
            svg,
            "<rect x=\"{vx:.1}\" y=\"{:.1}\" width=\"{bar_w:.1}\" height=\"{vh:.1}\" fill=\"{}\" rx=\"2\"/>",
            y_base - vh,
            PALETTE[4].1
        );

        let badge = metric_delta_badge(m);
        let top_y = (y_base - bh.max(vh) - 6.0).max(pad_t + 12.0);
        let _ = writeln!(
            svg,
            "<text x=\"{cx:.1}\" y=\"{top_y:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
            escape_xml(&badge)
        );

        let val_line = metric_value_pair(m);
        let _ = writeln!(
            svg,
            "<text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#334155\">{}</text>",
            y_base + 16.0,
            escape_xml(&compact_bar_label(&m.name, 10))
        );
        let _ = writeln!(
            svg,
            "<text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"9\" fill=\"#64748b\">{}</text>",
            y_base + 30.0,
            escape_xml(&val_line)
        );
    }

    // Axes border
    let _ = writeln!(
        svg,
        "<polyline points=\"{pad_l:.1},{pad_t:.1} {pad_l:.1},{:.1} {:.1},{:.1}\" fill=\"none\" stroke=\"#334155\" stroke-width=\"1.5\"/>",
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h
    );

    if opts.show_legend {
        write_svg_two_item_legend(
            &mut svg,
            w,
            43.0,
            11.0,
            (&cmp.baseline_label, PALETTE[0].1),
            (&cmp.variant_label, PALETTE[4].1),
        );
    }

    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Render a deterministic raster PNG grouped bar chart comparing [`VariantComparison`] metrics.
///
/// Automatically switches to a horizontal grouped bar layout whenever `metrics.len() > 6` or
/// vertical column labels would otherwise crowd, preventing text overlap at `640×380`.
pub fn render_metric_comparison_png(
    cmp: &VariantComparison,
    opts: &ChartOptions,
) -> Result<Vec<u8>> {
    validate_dimensions(opts.width, opts.height)?;
    if cmp.metrics.is_empty() {
        return Err(CfdError::PostProcess(
            "cannot render metric comparison chart with 0 metrics".into(),
        ));
    }

    if use_horizontal_metric_layout(cmp, opts.width) {
        return render_metric_comparison_horizontal_png(cmp, opts);
    }

    let w = opts.width;
    let h = opts.height;
    let mut canvas = RgbaCanvas::new(w, h, BG_COLOR);
    let pad_l = 64.0_f64;
    let pad_r = 28.0_f64;
    let pad_t = 58.0_f64;
    let pad_b = 76.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(16.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(16.0);

    canvas.fill_rect(
        pad_l as i32,
        pad_t as i32,
        plot_w as i32,
        plot_h as i32,
        PLOT_BG_COLOR,
    );
    canvas.draw_text_center((w / 2) as i32, 12, &opts.title, 2, TEXT_COLOR);

    if opts.show_legend {
        draw_canvas_two_item_legend(
            &mut canvas,
            w,
            36,
            &cmp.baseline_label,
            PALETTE[0].0,
            &cmp.variant_label,
            PALETTE[4].0,
        );
    }

    for pct in [0, 25, 50, 75, 100] {
        let frac = (pct as f64) / 100.0;
        let py = pad_t + (1.0 - frac) * plot_h;
        if opts.show_grid {
            canvas.draw_line(pad_l, py, pad_l + plot_w, py, 1, GRID_COLOR);
        }
        canvas.draw_text_right(
            pad_l as i32 - 8,
            py as i32 - 3,
            &format!("{pct}%"),
            1,
            MUTED_TEXT_COLOR,
        );
    }

    let n = cmp.metrics.len();
    let group_w = plot_w / (n as f64);
    let bar_w = (group_w * 0.30).clamp(6.0, 42.0);
    let gap = (bar_w * 0.25).max(3.0);
    let y_base = (pad_t + plot_h) as i32;

    for (i, m) in cmp.metrics.iter().enumerate() {
        let cx = pad_l + (i as f64 + 0.5) * group_w;
        let base_abs = if m.baseline.is_finite() { m.baseline.abs() } else { 0.0 };
        let var_abs = if m.variant.is_finite() { m.variant.abs() } else { 0.0 };
        let scale = base_abs.max(var_abs).max(1e-12);
        let bh = ((base_abs / scale) * plot_h * 0.88).round() as i32;
        let vh = ((var_abs / scale) * plot_h * 0.88).round() as i32;
        let bx = (cx - gap * 0.5 - bar_w).round() as i32;
        let vx = (cx + gap * 0.5).round() as i32;

        canvas.fill_rect(bx, y_base - bh, bar_w.round() as i32, bh, PALETTE[0].0);
        canvas.fill_rect(vx, y_base - vh, bar_w.round() as i32, vh, PALETTE[4].0);

        let badge = metric_delta_badge(m);
        let top_y = (y_base - bh.max(vh) - 12).max(pad_t as i32 + 4);
        canvas.draw_text_center(cx.round() as i32, top_y, &badge, 1, TEXT_COLOR);
        canvas.draw_text_center(
            cx.round() as i32,
            y_base + 10,
            &compact_bar_label(&m.name, 10),
            1,
            TEXT_COLOR,
        );
        let val_line = metric_value_pair(m);
        canvas.draw_text_center(cx.round() as i32, y_base + 24, &val_line, 1, MUTED_TEXT_COLOR);
    }

    canvas.draw_line(pad_l, pad_t, pad_l, pad_t + plot_h, 2, AXIS_COLOR);
    canvas.draw_line(
        pad_l,
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h,
        2,
        AXIS_COLOR,
    );

    Ok(canvas.encode_png())
}

fn compact_bar_label(name: &str, max_chars: usize) -> String {
    match name {
        "pressure_drop_pa" => "dP(Pa)".into(),
        "max_velocity_m_s" => "Umax".into(),
        "mass_imbalance_pct" => "m_err%".into(),
        "bulk_outlet_temp_k" => "T_out".into(),
        "max_temp_k" => "T_max".into(),
        "energy_imbalance_pct" => "Q_err%".into(),
        other => other.chars().take(max_chars).collect(),
    }
}

// ---------- Parametric Sweep Trend Charts ----------

struct PreparedSweep {
    primary: PreparedCurve,
    secondary: Vec<PreparedCurve>,
    x_min: f64,
    x_max: f64,
    x_ticks: Vec<(f64, String)>,
    y1_min: f64,
    y1_max: f64,
    y1_ticks: Vec<f64>,
    y2_min: f64,
    y2_max: f64,
    y2_ticks: Vec<f64>,
    x_label: String,
    y1_label: String,
    y2_label: String,
}

fn prepare_sweep(report: &SweepReport, opts: &ChartOptions) -> Result<PreparedSweep> {
    validate_dimensions(opts.width, opts.height)?;
    if report.points.is_empty() {
        return Err(CfdError::PostProcess(
            "cannot render sweep chart for empty SweepReport".into(),
        ));
    }

    let is_1d = report.param_names.len() == 1;
    let ordered: Vec<(f64, &crate::sweep::SweepPointResult)> = if is_1d {
        let key = &report.param_names[0];
        let mut pairs: Vec<(f64, &crate::sweep::SweepPointResult)> = report
            .points
            .iter()
            .map(|pt| {
                let xv = pt.params.get(key).copied().unwrap_or(pt.index as f64);
                (xv, pt)
            })
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        pairs
    } else {
        report
            .points
            .iter()
            .map(|pt| (pt.index as f64, pt))
            .collect()
    };

    if ordered.is_empty() {
        return Err(CfdError::PostProcess(
            "SweepReport contains no plottable points".into(),
        ));
    }

    let (x_min, x_max, x_ticks, default_x_label) = if is_1d {
        let x_lo = ordered
            .iter()
            .map(|(x, _)| *x)
            .filter(|x| x.is_finite())
            .fold(f64::INFINITY, f64::min);
        let x_hi = ordered
            .iter()
            .map(|(x, _)| *x)
            .filter(|x| x.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        if !x_lo.is_finite() || !x_hi.is_finite() {
            return Err(CfdError::PostProcess(
                "SweepReport X coordinates contain no finite values".into(),
            ));
        }
        let (lo, hi, ticks) = nice_ticks(x_lo, x_hi, 5);
        let labeled: Vec<(f64, String)> = ticks.into_iter().map(|t| (t, format_tick(t))).collect();
        (lo, hi, labeled, report.param_names[0].clone())
    } else {
        let n = ordered.len();
        let (lo, hi) = if n == 1 {
            (-0.5, 0.5)
        } else {
            (-0.3, (n - 1) as f64 + 0.3)
        };
        let step = n.div_ceil(8).max(1);
        let mut labeled = Vec::new();
        let mut i = 0usize;
        while i < n {
            labeled.push((ordered[i].0, format!("#{}", ordered[i].1.index)));
            i += step;
        }
        if let Some((last_x, last_pt)) = ordered.last() {
            if labeled
                .last()
                .is_none_or(|(prev_x, _)| (*prev_x - *last_x).abs() > 1e-9)
            {
                labeled.push((*last_x, format!("#{}", last_pt.index)));
            }
        }
        (lo, hi, labeled, "Design Point (#)".to_string())
    };

    // Primary curve: dP (Pa)
    let mut y1_lo = f64::INFINITY;
    let mut y1_hi = f64::NEG_INFINITY;
    let mut dp_pts = Vec::with_capacity(ordered.len());
    for &(x, pt) in &ordered {
        let y = pt.summary.pressure_drop_pa;
        if x.is_finite() && y.is_finite() {
            y1_lo = y1_lo.min(y);
            y1_hi = y1_hi.max(y);
            dp_pts.push((x, y));
        } else {
            dp_pts.push((x, f64::NAN));
        }
    }
    if !y1_lo.is_finite() || !y1_hi.is_finite() {
        return Err(CfdError::PostProcess(
            "SweepReport contains no finite pressure_drop_pa values".into(),
        ));
    }
    let (y1_min, y1_max, y1_ticks) = nice_ticks(y1_lo, y1_hi, 5);
    let primary = PreparedCurve {
        label: "dP (Pa)".into(),
        rgba: PALETTE[0].0,
        hex: PALETTE[0].1,
        dashed: false,
        points: dp_pts,
    };

    // Secondary curve(s): thermal T_out (+ T_max) or isothermal Umax
    let mut secondary = Vec::new();
    let mut y2_lo = f64::INFINITY;
    let mut y2_hi = f64::NEG_INFINITY;
    let y2_label: String;

    let has_tout = ordered
        .iter()
        .any(|(_, pt)| pt.summary.bulk_outlet_temp_k.is_some_and(f64::is_finite));
    let has_tmax = ordered
        .iter()
        .any(|(_, pt)| pt.summary.max_temp_k.is_some_and(f64::is_finite));

    if report.thermal_active && (has_tout || has_tmax) {
        y2_label = "Temperature (K)".into();
        if has_tout {
            let mut pts = Vec::with_capacity(ordered.len());
            for &(x, pt) in &ordered {
                if x.is_finite() {
                    if let Some(t) = pt.summary.bulk_outlet_temp_k.filter(|v| v.is_finite()) {
                        y2_lo = y2_lo.min(t);
                        y2_hi = y2_hi.max(t);
                        pts.push((x, t));
                        continue;
                    }
                }
                pts.push((x, f64::NAN));
            }
            secondary.push(PreparedCurve {
                label: "T_out (K)".into(),
                rgba: PALETTE[4].0,
                hex: PALETTE[4].1,
                dashed: true,
                points: pts,
            });
        }
        if has_tmax {
            let mut pts = Vec::with_capacity(ordered.len());
            for &(x, pt) in &ordered {
                if x.is_finite() {
                    if let Some(t) = pt.summary.max_temp_k.filter(|v| v.is_finite()) {
                        y2_lo = y2_lo.min(t);
                        y2_hi = y2_hi.max(t);
                        pts.push((x, t));
                        continue;
                    }
                }
                pts.push((x, f64::NAN));
            }
            secondary.push(PreparedCurve {
                label: "T_max (K)".into(),
                rgba: PALETTE[5].0,
                hex: PALETTE[5].1,
                dashed: true,
                points: pts,
            });
        }
    } else {
        y2_label = "Umax (m/s)".into();
        let mut pts = Vec::with_capacity(ordered.len());
        for &(x, pt) in &ordered {
            let u = pt.summary.max_velocity_m_s;
            if x.is_finite() && u.is_finite() {
                y2_lo = y2_lo.min(u);
                y2_hi = y2_hi.max(u);
                pts.push((x, u));
            } else {
                pts.push((x, f64::NAN));
            }
        }
        if y2_lo.is_finite() && y2_hi.is_finite() {
            secondary.push(PreparedCurve {
                label: "Umax (m/s)".into(),
                rgba: PALETTE[1].0,
                hex: PALETTE[1].1,
                dashed: true,
                points: pts,
            });
        }
    }

    let (y2_min, y2_max, y2_ticks) = if y2_lo.is_finite() && y2_hi.is_finite() {
        nice_ticks(y2_lo, y2_hi, 5)
    } else {
        (0.0, 1.0, vec![0.0, 0.5, 1.0])
    };

    Ok(PreparedSweep {
        primary,
        secondary,
        x_min,
        x_max,
        x_ticks,
        y1_min,
        y1_max,
        y1_ticks,
        y2_min,
        y2_max,
        y2_ticks,
        x_label: opts.x_label.clone().unwrap_or(default_x_label),
        y1_label: opts.y_label.clone().unwrap_or_else(|| "dP (Pa)".into()),
        y2_label,
    })
}

fn filter_spaced_x_ticks(
    ticks: &[(f64, String)],
    map_x: impl Fn(f64) -> f64,
    char_px: f64,
    min_gap: f64,
) -> Vec<(f64, f64, &str)> {
    let mut kept: Vec<(f64, f64, &str)> = Vec::with_capacity(ticks.len());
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

fn write_svg_inline_curve_legend(
    svg: &mut String,
    chart_w: usize,
    ly: f64,
    font_size: f64,
    curves: &[&PreparedCurve],
) {
    if curves.is_empty() {
        return;
    }
    let char_w = font_size * 0.62;
    let gap = 18.0;
    let item_widths: Vec<f64> = curves
        .iter()
        .map(|c| 22.0 + (c.label.chars().count() as f64) * char_w)
        .collect();
    let total_w: f64 =
        item_widths.iter().sum::<f64>() + gap * ((curves.len().saturating_sub(1)) as f64);
    let mut lx = ((chart_w as f64 - total_w) * 0.5).max(8.0);
    for (curve, item_w) in curves.iter().zip(item_widths) {
        let line_y = ly - font_size * 0.32;
        if curve.dashed {
            let _ = writeln!(
                svg,
                "<line x1=\"{lx:.1}\" y1=\"{line_y:.1}\" x2=\"{:.1}\" y2=\"{line_y:.1}\" stroke=\"{}\" stroke-width=\"2.2\" stroke-dasharray=\"5,3\"/>",
                lx + 16.0,
                curve.hex
            );
        } else {
            let _ = writeln!(
                svg,
                "<line x1=\"{lx:.1}\" y1=\"{line_y:.1}\" x2=\"{:.1}\" y2=\"{line_y:.1}\" stroke=\"{}\" stroke-width=\"2.2\"/>",
                lx + 16.0,
                curve.hex
            );
        }
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{ly:.1}\" font-family=\"monospace,sans-serif\" font-size=\"{font_size:.1}\" fill=\"#1e293b\">{}</text>",
            lx + 20.0,
            escape_xml(&curve.label)
        );
        lx += item_w + gap;
    }
}

fn draw_canvas_inline_curve_legend(
    canvas: &mut RgbaCanvas,
    chart_w: usize,
    y: i32,
    curves: &[&PreparedCurve],
) {
    if curves.is_empty() {
        return;
    }
    let gap = 16;
    let item_widths: Vec<i32> = curves
        .iter()
        .map(|c| 22 + (c.label.chars().count() as i32) * 6)
        .collect();
    let total_w: i32 = item_widths.iter().sum::<i32>() + gap * ((curves.len() as i32) - 1).max(0);
    let mut lx = ((chart_w as i32 - total_w) / 2).max(8);
    for (curve, item_w) in curves.iter().zip(item_widths) {
        let line_y = (y + 3) as f64;
        if curve.dashed {
            canvas.draw_dashed_line(
                (lx as f64, line_y),
                ((lx + 16) as f64, line_y),
                2,
                (5.0, 3.0),
                curve.rgba,
            );
        } else {
            canvas.draw_line(lx as f64, line_y, (lx + 16) as f64, line_y, 2, curve.rgba);
        }
        canvas.draw_text(lx + 20, y, &curve.label, 1, TEXT_COLOR);
        lx += item_w + gap;
    }
}

/// Render a deterministic vector SVG dual-axis trend chart for a [`SweepReport`].
///
/// Plots `dP (Pa)` on the left Y-axis and `T_out (K)` / `T_max (K)` (when thermal is active)
/// or `Umax (m/s)` (when isothermal) on the right Y-axis against the swept parameter (1D)
/// or design-point index `#0..#N` (multi-parameter).
pub fn render_sweep_svg(report: &SweepReport, opts: &ChartOptions) -> Result<String> {
    let prep = prepare_sweep(report, opts)?;
    let w = opts.width;
    let h = opts.height;
    let has_right = !prep.secondary.is_empty();
    let pad_l = 86.0_f64;
    let pad_r = if has_right { 86.0_f64 } else { 28.0_f64 };
    let pad_t = if opts.show_legend { 54.0_f64 } else { 40.0_f64 };
    let pad_b = 54.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(16.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(16.0);

    let map_x = |x: f64| -> f64 {
        pad_l + ((x - prep.x_min) / (prep.x_max - prep.x_min).max(1e-12)) * plot_w
    };
    let map_y1 = |y: f64| -> f64 {
        pad_t + (1.0 - (y - prep.y1_min) / (prep.y1_max - prep.y1_min).max(1e-12)) * plot_h
    };
    let map_y2 = |y: f64| -> f64 {
        pad_t + (1.0 - (y - prep.y2_min) / (prep.y2_max - prep.y2_min).max(1e-12)) * plot_h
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

    // Title & top centered legend (outside plot area so it never collides with data curves)
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"22\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"14\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        w as f64 * 0.5,
        escape_xml(&opts.title)
    );
    if opts.show_legend {
        let mut legend_curves: Vec<&PreparedCurve> = Vec::with_capacity(1 + prep.secondary.len());
        legend_curves.push(&prep.primary);
        for c in &prep.secondary {
            legend_curves.push(c);
        }
        write_svg_inline_curve_legend(&mut svg, w, 40.0, 10.0, &legend_curves);
    }

    // Left Y-axis (dP) grid & ticks
    for &yt in &prep.y1_ticks {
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
            "<line x1=\"{:.1}\" y1=\"{py:.1}\" x2=\"{pad_l:.1}\" y2=\"{py:.1}\" stroke=\"{}\" stroke-width=\"1\"/>",
            pad_l - 5.0,
            prep.primary.hex
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
            pad_l - 8.0,
            py + 3.5,
            escape_xml(&format_tick(yt))
        );
    }

    // Right Y-axis (secondary metric) ticks
    if has_right {
        let right_x = pad_l + plot_w;
        let sec_hex = prep.secondary[0].hex;
        for &yt in &prep.y2_ticks {
            let py = map_y2(yt);
            let _ = writeln!(
                svg,
                "<line x1=\"{right_x:.1}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"{sec_hex}\" stroke-width=\"1\"/>",
                right_x + 5.0
            );
            let _ = writeln!(
                svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"start\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#475569\">{}</text>",
                right_x + 8.0,
                py + 3.5,
                escape_xml(&format_tick(yt))
            );
        }
    }

    // X-axis grid & non-overlapping ticks
    let spaced_x = filter_spaced_x_ticks(&prep.x_ticks, map_x, 6.2, 8.0);
    for (_, px, lbl) in spaced_x {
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

    // Primary curve + markers
    write_svg_curve_segments(
        &mut svg,
        &prep.primary.points,
        map_x,
        map_y1,
        prep.primary.hex,
        prep.primary.dashed,
    );
    for &(x, y) in &prep.primary.points {
        if x.is_finite() && y.is_finite() {
            let _ = writeln!(
                svg,
                "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3.5\" fill=\"{}\"/>",
                map_x(x),
                map_y1(y),
                prep.primary.hex
            );
        }
    }

    // Secondary curve(s) + markers
    for curve in &prep.secondary {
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

    // Axes borders
    let _ = writeln!(
        svg,
        "<polyline points=\"{pad_l:.1},{pad_t:.1} {pad_l:.1},{:.1} {:.1},{:.1}\" fill=\"none\" stroke=\"#334155\" stroke-width=\"1.5\"/>",
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h
    );
    if has_right {
        let rx = pad_l + plot_w;
        let _ = writeln!(
            svg,
            "<line x1=\"{rx:.1}\" y1=\"{pad_t:.1}\" x2=\"{rx:.1}\" y2=\"{:.1}\" stroke=\"#334155\" stroke-width=\"1.5\"/>",
            pad_t + plot_h
        );
    }

    // Axis titles
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"11\" font-weight=\"600\" fill=\"#1e293b\">{}</text>",
        pad_l + plot_w * 0.5,
        h as f64 - 14.0,
        escape_xml(&prep.x_label)
    );
    let _ = writeln!(
        svg,
        "<text x=\"16\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"11\" font-weight=\"600\" fill=\"{}\" transform=\"rotate(-90 16 {:.1})\">{}</text>",
        pad_t + plot_h * 0.5,
        prep.primary.hex,
        pad_t + plot_h * 0.5,
        escape_xml(&prep.y1_label)
    );
    if has_right {
        let rx_title = w as f64 - 14.0;
        let _ = writeln!(
            svg,
            "<text x=\"{rx_title:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"11\" font-weight=\"600\" fill=\"{}\" transform=\"rotate(-90 {rx_title:.1} {:.1})\">{}</text>",
            pad_t + plot_h * 0.5,
            prep.secondary[0].hex,
            pad_t + plot_h * 0.5,
            escape_xml(&prep.y2_label)
        );
    }

    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Render a deterministic raster PNG dual-axis trend chart for a [`SweepReport`].
pub fn render_sweep_png(report: &SweepReport, opts: &ChartOptions) -> Result<Vec<u8>> {
    let prep = prepare_sweep(report, opts)?;
    let w = opts.width;
    let h = opts.height;
    let mut canvas = RgbaCanvas::new(w, h, BG_COLOR);

    let has_right = !prep.secondary.is_empty();
    let pad_l = 86.0_f64;
    let pad_r = if has_right { 86.0_f64 } else { 28.0_f64 };
    let pad_t = if opts.show_legend { 54.0_f64 } else { 40.0_f64 };
    let pad_b = 54.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(16.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(16.0);

    canvas.fill_rect(
        pad_l as i32,
        pad_t as i32,
        plot_w as i32,
        plot_h as i32,
        PLOT_BG_COLOR,
    );

    let map_x = |x: f64| -> f64 {
        pad_l + ((x - prep.x_min) / (prep.x_max - prep.x_min).max(1e-12)) * plot_w
    };
    let map_y1 = |y: f64| -> f64 {
        pad_t + (1.0 - (y - prep.y1_min) / (prep.y1_max - prep.y1_min).max(1e-12)) * plot_h
    };
    let map_y2 = |y: f64| -> f64 {
        pad_t + (1.0 - (y - prep.y2_min) / (prep.y2_max - prep.y2_min).max(1e-12)) * plot_h
    };

    canvas.draw_text_center((w / 2) as i32, 8, &opts.title, 2, TEXT_COLOR);
    if opts.show_legend {
        let mut legend_curves: Vec<&PreparedCurve> = Vec::with_capacity(1 + prep.secondary.len());
        legend_curves.push(&prep.primary);
        for c in &prep.secondary {
            legend_curves.push(c);
        }
        draw_canvas_inline_curve_legend(&mut canvas, w, 30, &legend_curves);
    }

    // Left Y ticks & horizontal grid
    for &yt in &prep.y1_ticks {
        let py = map_y1(yt);
        if opts.show_grid {
            canvas.draw_line(pad_l, py, pad_l + plot_w, py, 1, GRID_COLOR);
        }
        canvas.draw_line(pad_l - 4.0, py, pad_l, py, 1, prep.primary.rgba);
        canvas.draw_text_right(
            pad_l as i32 - 8,
            py as i32 - 3,
            &format_tick(yt),
            1,
            MUTED_TEXT_COLOR,
        );
    }

    // Right Y ticks
    if has_right {
        let rx = pad_l + plot_w;
        let sec_rgba = prep.secondary[0].rgba;
        for &yt in &prep.y2_ticks {
            let py = map_y2(yt);
            canvas.draw_line(rx, py, rx + 4.0, py, 1, sec_rgba);
            canvas.draw_text(
                rx as i32 + 8,
                py as i32 - 3,
                &format_tick(yt),
                1,
                MUTED_TEXT_COLOR,
            );
        }
    }

    // X grid & non-overlapping ticks
    let spaced_x = filter_spaced_x_ticks(&prep.x_ticks, map_x, 6.0, 8.0);
    for (_, px, lbl) in spaced_x {
        if opts.show_grid {
            canvas.draw_line(px, pad_t, px, pad_t + plot_h, 1, GRID_COLOR);
        }
        canvas.draw_line(px, pad_t + plot_h, px, pad_t + plot_h + 4.0, 1, AXIS_COLOR);
        canvas.draw_text_center(
            px.round() as i32,
            (pad_t + plot_h) as i32 + 10,
            lbl,
            1,
            MUTED_TEXT_COLOR,
        );
    }

    // Curves + markers
    draw_canvas_curve(
        &mut canvas,
        &prep.primary.points,
        map_x,
        map_y1,
        prep.primary.rgba,
        prep.primary.dashed,
        true,
    );
    for curve in &prep.secondary {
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

    // Axes border
    canvas.draw_line(pad_l, pad_t, pad_l, pad_t + plot_h, 2, AXIS_COLOR);
    canvas.draw_line(
        pad_l,
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h,
        2,
        AXIS_COLOR,
    );
    if has_right {
        canvas.draw_line(
            pad_l + plot_w,
            pad_t,
            pad_l + plot_w,
            pad_t + plot_h,
            2,
            AXIS_COLOR,
        );
    }

    // Axis titles
    canvas.draw_text_center(
        (pad_l + plot_w * 0.5) as i32,
        h as i32 - 18,
        &prep.x_label,
        1,
        TEXT_COLOR,
    );
    canvas.draw_text_vertical(
        10,
        (pad_t + plot_h * 0.5) as i32,
        &prep.y1_label,
        1,
        prep.primary.rgba,
    );
    if has_right {
        canvas.draw_text_vertical(
            w as i32 - 16,
            (pad_t + plot_h * 0.5) as i32,
            &prep.y2_label,
            1,
            prep.secondary[0].rgba,
        );
    }

    Ok(canvas.encode_png())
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
                "<circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"3\" fill=\"{color_hex}\"/>"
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

fn write_svg_legend(svg: &mut String, curves: &[PreparedCurve], right_x: f64, top_y: f64) {
    if curves.is_empty() {
        return;
    }
    let max_chars = curves.iter().map(|c| c.label.len()).max().unwrap_or(8);
    let box_w = (36.0 + (max_chars as f64) * 7.0).clamp(90.0, 220.0);
    let row_h = 17.0;
    let box_h = 10.0 + (curves.len() as f64) * row_h;
    let x0 = right_x - box_w;
    let _ = writeln!(
        svg,
        "<rect x=\"{x0:.1}\" y=\"{top_y:.1}\" width=\"{box_w:.1}\" height=\"{box_h:.1}\" fill=\"#ffffff\" fill-opacity=\"0.92\" stroke=\"#cbd5e1\" stroke-width=\"1\" rx=\"4\"/>"
    );
    for (i, c) in curves.iter().enumerate() {
        let cy = top_y + 13.0 + (i as f64) * row_h;
        if c.dashed {
            let _ = writeln!(
                svg,
                "<line x1=\"{:.1}\" y1=\"{cy:.1}\" x2=\"{:.1}\" y2=\"{cy:.1}\" stroke=\"{}\" stroke-width=\"2.5\" stroke-dasharray=\"5,3\"/>",
                x0 + 8.0,
                x0 + 24.0,
                c.hex
            );
        } else {
            let _ = writeln!(
                svg,
                "<line x1=\"{:.1}\" y1=\"{cy:.1}\" x2=\"{:.1}\" y2=\"{cy:.1}\" stroke=\"{}\" stroke-width=\"2.5\"/>",
                x0 + 8.0,
                x0 + 24.0,
                c.hex
            );
        }
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" font-family=\"monospace,sans-serif\" font-size=\"11\" fill=\"#0f172a\">{}</text>",
            x0 + 30.0,
            cy + 4.0,
            escape_xml(&c.label)
        );
    }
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

fn draw_canvas_legend(canvas: &mut RgbaCanvas, curves: &[PreparedCurve], right_x: i32, top_y: i32) {
    if curves.is_empty() {
        return;
    }
    let max_chars = curves.iter().map(|c| c.label.len()).max().unwrap_or(8);
    let box_w = (34 + (max_chars as i32) * 6).clamp(88, 220);
    let row_h = 15;
    let box_h = 10 + (curves.len() as i32) * row_h;
    let x0 = right_x - box_w;
    canvas.fill_rect(x0, top_y, box_w, box_h, [255, 255, 255, 235]);
    canvas.stroke_rect(x0, top_y, box_w, box_h, [203, 213, 225, 255]);
    for (i, c) in curves.iter().enumerate() {
        let cy = top_y + 10 + (i as i32) * row_h;
        if c.dashed {
            canvas.draw_dashed_line(
                ((x0 + 8) as f64, cy as f64),
                ((x0 + 24) as f64, cy as f64),
                2,
                (5.0, 3.0),
                c.rgba,
            );
        } else {
            canvas.draw_line(
                (x0 + 8) as f64,
                cy as f64,
                (x0 + 24) as f64,
                cy as f64,
                2,
                c.rgba,
            );
        }
        canvas.draw_text(x0 + 28, cy - 3, &c.label, 1, TEXT_COLOR);
    }
}

// ---------- Pure-Rust RGBA Software Canvas + 5x7 Bitmap Font ----------

pub(crate) struct RgbaCanvas {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) pixels: Vec<u8>,
}

impl RgbaCanvas {
    pub(crate) fn new(width: usize, height: usize, bg: [u8; 4]) -> Self {
        let mut pixels = vec![0u8; width * height * 4];
        for px in pixels.chunks_exact_mut(4) {
            px.copy_from_slice(&bg);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    #[inline]
    pub(crate) fn set_pixel(&mut self, x: i32, y: i32, color: [u8; 4]) {
        if x < 0 || y < 0 || (x as usize) >= self.width || (y as usize) >= self.height {
            return;
        }
        let off = ((y as usize) * self.width + (x as usize)) * 4;
        let a = color[3] as u32;
        if a == 255 {
            self.pixels[off..off + 4].copy_from_slice(&color);
        } else if a > 0 {
            let inv = 255 - a;
            self.pixels[off] = ((color[0] as u32 * a + self.pixels[off] as u32 * inv) / 255) as u8;
            self.pixels[off + 1] =
                ((color[1] as u32 * a + self.pixels[off + 1] as u32 * inv) / 255) as u8;
            self.pixels[off + 2] =
                ((color[2] as u32 * a + self.pixels[off + 2] as u32 * inv) / 255) as u8;
            self.pixels[off + 3] = 255;
        }
    }

    pub(crate) fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.set_pixel(px, py, color);
            }
        }
    }

    pub(crate) fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        self.fill_rect(x, y, w, 1, color);
        self.fill_rect(x, y + h - 1, w, 1, color);
        self.fill_rect(x, y, 1, h, color);
        self.fill_rect(x + w - 1, y, 1, h, color);
    }

    pub(crate) fn fill_circle(&mut self, cx: i32, cy: i32, r: i32, color: [u8; 4]) {
        let r2 = r * r;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r2 {
                    self.set_pixel(cx + dx, cy + dy, color);
                }
            }
        }
    }

    pub(crate) fn draw_line(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        thickness: i32,
        color: [u8; 4],
    ) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
        let rad = (thickness - 1).max(0) / 2;
        for s in 0..=steps {
            let t = (s as f64) / (steps as f64);
            let cx = (x0 + dx * t).round() as i32;
            let cy = (y0 + dy * t).round() as i32;
            if rad == 0 {
                self.set_pixel(cx, cy, color);
            } else {
                for oy in -rad..=rad {
                    for ox in -rad..=rad {
                        self.set_pixel(cx + ox, cy + oy, color);
                    }
                }
            }
        }
    }

    pub(crate) fn draw_dashed_line(
        &mut self,
        p0: (f64, f64),
        p1: (f64, f64),
        thickness: i32,
        dash: (f64, f64),
        color: [u8; 4],
    ) {
        let (x0, y0) = p0;
        let (x1, y1) = p1;
        let (dash_len, gap_len) = dash;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist <= 1e-6 {
            return;
        }
        let ux = dx / dist;
        let uy = dy / dist;
        let cycle = (dash_len + gap_len).max(1.0);
        let mut pos = 0.0;
        while pos < dist {
            let end = (pos + dash_len).min(dist);
            self.draw_line(
                x0 + ux * pos,
                y0 + uy * pos,
                x0 + ux * end,
                y0 + uy * end,
                thickness,
                color,
            );
            pos += cycle;
        }
    }

    pub(crate) fn draw_text(&mut self, x: i32, y: i32, text: &str, scale: i32, color: [u8; 4]) {
        let s = scale.max(1);
        let mut cursor_x = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch);
            for (row_idx, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        self.fill_rect(
                            cursor_x + col * s,
                            y + (row_idx as i32) * s,
                            s,
                            s,
                            color,
                        );
                    }
                }
            }
            cursor_x += 6 * s;
        }
    }

    pub(crate) fn draw_text_right(
        &mut self,
        right_x: i32,
        y: i32,
        text: &str,
        scale: i32,
        color: [u8; 4],
    ) {
        let s = scale.max(1);
        let w = (text.chars().count() as i32) * 6 * s - s;
        self.draw_text(right_x - w, y, text, s, color);
    }

    pub(crate) fn draw_text_center(
        &mut self,
        center_x: i32,
        y: i32,
        text: &str,
        scale: i32,
        color: [u8; 4],
    ) {
        let s = scale.max(1);
        let w = (text.chars().count() as i32) * 6 * s - s;
        self.draw_text(center_x - w / 2, y, text, s, color);
    }

    pub(crate) fn draw_text_vertical(
        &mut self,
        x: i32,
        center_y: i32,
        text: &str,
        scale: i32,
        color: [u8; 4],
    ) {
        let s = scale.max(1);
        let total_len = (text.chars().count() as i32) * 6 * s - s;
        let mut cursor_y = center_y + total_len / 2;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch);
            for (row_idx, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        // Rotated 90 deg CCW: col advances upward (-y), row advances rightward (+x).
                        self.fill_rect(
                            x + (row_idx as i32) * s,
                            cursor_y - col * s,
                            s,
                            s,
                            color,
                        );
                    }
                }
            }
            cursor_y -= 6 * s;
        }
    }

    pub(crate) fn encode_png(&self) -> Vec<u8> {
        encode_rgba_png_unchecked(self.width as u32, self.height as u32, &self.pixels)
    }
}

/// Built-in 5x7 ASCII bitmap font (each row is 5 bits, MSB on the left).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x00, 0x0E, 0x0A, 0x0A, 0x0E, 0x00, 0x00],
    }
}

// ---------- Pure-Rust Zero-Dependency RGBA -> PNG Encoder ----------

/// Encode an 8-bit RGBA pixel buffer (`width * height * 4` bytes) into a valid PNG byte stream.
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(CfdError::PostProcess(
            "PNG width and height must both be > 0".into(),
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| CfdError::PostProcess("PNG buffer size overflow".into()))?;
    if rgba.len() != expected {
        return Err(CfdError::PostProcess(format!(
            "RGBA buffer length ({}) != width*height*4 ({expected})",
            rgba.len()
        )));
    }
    Ok(encode_rgba_png_unchecked(width, height, rgba))
}

const fn rev_bits(val: u32, n: u8) -> u16 {
    let mut rev = 0u32;
    let mut i = 0u8;
    while i < n {
        if (val >> (n - 1 - i)) & 1 != 0 {
            rev |= 1 << i;
        }
        i += 1;
    }
    rev as u16
}

const FIXED_LIT_LUT: [(u16, u8); 288] = {
    let mut t = [(0u16, 0u8); 288];
    let mut s = 0usize;
    while s < 288 {
        let (code, bits) = if s <= 143 {
            (0x30 + s as u32, 8u8)
        } else if s <= 255 {
            (0x190 + (s - 144) as u32, 9u8)
        } else if s <= 279 {
            ((s - 256) as u32, 7u8)
        } else {
            (0xC0 + (s - 280) as u32, 8u8)
        };
        t[s] = (rev_bits(code, bits), bits);
        s += 1;
    }
    t
};

const FIXED_DIST5_LUT: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut d = 0usize;
    while d < 32 {
        t[d] = rev_bits(d as u32, 5);
        d += 1;
    }
    t
};

const FIXED_LEN_LUT: [(u16, u8, u8); 259] = {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
        115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let mut t = [(0u16, 0u8, 0u8); 259];
    let mut len = 3usize;
    while len <= 258 {
        let mut li = 0usize;
        while li + 1 < 29 && (LEN_BASE[li + 1] as usize) <= len {
            li += 1;
        }
        t[len] = (
            257 + li as u16,
            LEN_EXTRA[li],
            (len - LEN_BASE[li] as usize) as u8,
        );
        len += 1;
    }
    t
};

#[inline]
fn dist_code_fast(dist: usize) -> (u32, u8, u32) {
    let d = (dist - 1) as u32;
    if d < 4 {
        (d, 0, 0)
    } else {
        let msb = 31 - d.leading_zeros();
        let extra = (msb - 1) as u8;
        let code = (msb << 1) + ((d >> extra) & 1);
        let rem = d & ((1u32 << extra) - 1);
        (code, extra, rem)
    }
}

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bitcnt: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }

    #[inline]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        self.bitbuf |= (val as u64) << self.bitcnt;
        self.bitcnt += n;
        if self.bitcnt >= 32 {
            self.out.extend_from_slice(&(self.bitbuf as u32).to_le_bytes());
            self.bitbuf >>= 32;
            self.bitcnt -= 32;
        }
    }

    #[inline]
    fn write_bits_msb(&mut self, val: u32, n: u8) {
        if n == 5 && val < 32 {
            self.write_bits_lsb(FIXED_DIST5_LUT[val as usize] as u32, 5);
        } else {
            self.write_bits_lsb(rev_bits(val, n) as u32, n);
        }
    }

    #[inline]
    fn write_fixed_lit(&mut self, sym: u16) {
        let (code, bits) = FIXED_LIT_LUT[sym as usize];
        self.write_bits_lsb(code as u32, bits);
    }

    #[inline]
    fn write_match(&mut self, len: usize, dist: usize) {
        let (sym, l_extra, l_rem) = FIXED_LEN_LUT[len];
        self.write_fixed_lit(sym);
        if l_extra > 0 {
            self.write_bits_lsb(l_rem as u32, l_extra);
        }
        let (di, d_extra, d_rem) = dist_code_fast(dist);
        self.write_bits_msb(di, 5);
        if d_extra > 0 {
            self.write_bits_lsb(d_rem, d_extra);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
        }
        self.out
    }
}

fn encode_rgba_png_unchecked(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let row_len = (w as usize) * 4;
    let stride = 1 + row_len;
    let check_stride = stride <= 32768;

    let mut cur_row = vec![0u8; stride];
    let mut prev_row = vec![0u8; stride];

    let mut bw = BitWriter::new((h as usize) * stride / 8 + 64);
    bw.out.push(0x78); // zlib CMF (deflate, 32K window)
    bw.out.push(0x01); // zlib FLG (0x7801 % 31 == 0)
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    const ADLER_MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;

    for y in 0..(h as usize) {
        // PNG Sub filter (filter type 1, bpp = 4)
        cur_row[0] = 1u8;
        let src_row = &rgba[y * row_len..(y + 1) * row_len];
        cur_row[1..5].copy_from_slice(&src_row[0..4]);
        for ((d, &cur), &left) in cur_row[5..]
            .iter_mut()
            .zip(&src_row[4..])
            .zip(&src_row[..row_len - 4])
        {
            *d = cur.wrapping_sub(left);
        }

        // Incremental Adler-32 over filtered scanline
        for chunk in cur_row.chunks(5552) {
            for &b in chunk {
                s1 += b as u32;
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }

        // Fast Fixed-Huffman LZ77/RLE over scanline (dist=1 zero/repeat runs + dist=stride prev row)
        let has_prev = y > 0 && check_stride;
        let mut i = 0usize;
        while i < stride {
            let b0 = cur_row[i];
            let max_len = (stride - i).min(258);
            if max_len >= 3 {
                if i >= 1 && b0 == cur_row[i - 1] && b0 == cur_row[i + 1] && b0 == cur_row[i + 2] {
                    let mut l = 3usize;
                    while l < max_len && cur_row[i + l] == b0 {
                        l += 1;
                    }
                    bw.write_match(l, 1);
                    i += l;
                    continue;
                }
                if has_prev
                    && prev_row[i] == b0
                    && prev_row[i + 1] == cur_row[i + 1]
                    && prev_row[i + 2] == cur_row[i + 2]
                {
                    let mut l = 3usize;
                    while l < max_len && cur_row[i + l] == prev_row[i + l] {
                        l += 1;
                    }
                    bw.write_match(l, stride);
                    i += l;
                    continue;
                }
            }
            bw.write_fixed_lit(b0 as u16);
            i += 1;
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    bw.write_fixed_lit(256); // End of block
    let mut zlib = bw.finish();
    let adler = (s2 << 16) | s1;
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // color type 6 = RGBA
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}
