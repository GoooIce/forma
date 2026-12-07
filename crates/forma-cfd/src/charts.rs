//! Deterministic headless pure-Rust SVG and PNG chart renderers (zero Python, zero GPU,
//! zero external image/font crates).
//!
//! Includes a self-contained RFC 1950/1951 RGBA PNG encoder, built-in 5x7 ASCII bitmap font,
//! log10 residual convergence plots, and dual-variant (`baseline` vs `variant`) profile and
//! metric comparison charts.

use crate::case_spec::ChartSpec;
use crate::error::{CfdError, Result};
use crate::post::{compare_series, ExternalSeries, ResidualHistory, VariantComparison};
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
            let _ = writeln!(
                svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#b45309\">tol={tol_v:.1e}</text>",
                pad_l + plot_w - 6.0,
                ty - 4.0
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
            canvas.draw_text_right(
                (pad_l + plot_w) as i32 - 6,
                ty as i32 - 11,
                &lbl,
                1,
                TOL_COLOR,
            );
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

/// Render a deterministic vector SVG grouped bar chart comparing [`VariantComparison`] metrics.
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
        let scale = m.baseline.abs().max(m.variant.abs()).max(1e-12);
        let bh = (m.baseline.abs() / scale) * plot_h * 0.88;
        let vh = (m.variant.abs() / scale) * plot_h * 0.88;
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

        let badge = if let Some(rel) = m.rel_delta_pct {
            let sign = if rel >= 0.0 { "+" } else { "" };
            format!("{sign}{rel:.1}%")
        } else {
            let sign = if m.abs_delta >= 0.0 { "+" } else { "" };
            format!("{sign}{}", format_tick(m.abs_delta))
        };
        let top_y = (y_base - bh.max(vh) - 6.0).max(pad_t + 12.0);
        let _ = writeln!(
            svg,
            "<text x=\"{cx:.1}\" y=\"{top_y:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
            escape_xml(&badge)
        );

        let val_line = format!("{}->{}", format_tick(m.baseline), format_tick(m.variant));
        let _ = writeln!(
            svg,
            "<text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"10\" fill=\"#334155\">{}</text>",
            y_base + 16.0,
            escape_xml(&compact_bar_label(&m.name))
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
        let lx = pad_l + plot_w * 0.5 - 90.0;
        let ly = 42.0;
        let _ = writeln!(
            svg,
            "<rect x=\"{lx:.1}\" y=\"{:.1}\" width=\"12\" height=\"8\" fill=\"{}\"/>",
            ly - 7.0,
            PALETTE[0].1
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{ly:.1}\" font-family=\"monospace,sans-serif\" font-size=\"11\" fill=\"#1e293b\">{}</text>",
            lx + 16.0,
            escape_xml(&cmp.baseline_label)
        );
        let lx2 = lx + 110.0;
        let _ = writeln!(
            svg,
            "<rect x=\"{lx2:.1}\" y=\"{:.1}\" width=\"12\" height=\"8\" fill=\"{}\"/>",
            ly - 7.0,
            PALETTE[4].1
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{ly:.1}\" font-family=\"monospace,sans-serif\" font-size=\"11\" fill=\"#1e293b\">{}</text>",
            lx2 + 16.0,
            escape_xml(&cmp.variant_label)
        );
    }

    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Render a deterministic raster PNG grouped bar chart comparing [`VariantComparison`] metrics.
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
        let lx = (w / 2) as i32 - 100;
        canvas.fill_rect(lx, 36, 12, 8, PALETTE[0].0);
        canvas.draw_text(lx + 16, 36, &cmp.baseline_label, 1, TEXT_COLOR);
        canvas.fill_rect(lx + 110, 36, 12, 8, PALETTE[4].0);
        canvas.draw_text(lx + 126, 36, &cmp.variant_label, 1, TEXT_COLOR);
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
        let scale = m.baseline.abs().max(m.variant.abs()).max(1e-12);
        let bh = ((m.baseline.abs() / scale) * plot_h * 0.88).round() as i32;
        let vh = ((m.variant.abs() / scale) * plot_h * 0.88).round() as i32;
        let bx = (cx - gap * 0.5 - bar_w).round() as i32;
        let vx = (cx + gap * 0.5).round() as i32;

        canvas.fill_rect(bx, y_base - bh, bar_w.round() as i32, bh, PALETTE[0].0);
        canvas.fill_rect(vx, y_base - vh, bar_w.round() as i32, vh, PALETTE[4].0);

        let badge = if let Some(rel) = m.rel_delta_pct {
            let sign = if rel >= 0.0 { "+" } else { "" };
            format!("{sign}{rel:.1}%")
        } else {
            let sign = if m.abs_delta >= 0.0 { "+" } else { "" };
            format!("{sign}{}", format_tick(m.abs_delta))
        };
        let top_y = (y_base - bh.max(vh) - 12).max(pad_t as i32 + 4);
        canvas.draw_text_center(cx.round() as i32, top_y, &badge, 1, TEXT_COLOR);
        canvas.draw_text_center(
            cx.round() as i32,
            y_base + 10,
            &compact_bar_label(&m.name),
            1,
            TEXT_COLOR,
        );
        let val_line = format!("{}->{}", format_tick(m.baseline), format_tick(m.variant));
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

fn compact_bar_label(name: &str) -> String {
    match name {
        "pressure_drop_pa" => "dP(Pa)".into(),
        "max_velocity_m_s" => "Umax".into(),
        "mass_imbalance_pct" => "m_err%".into(),
        "bulk_outlet_temp_k" => "T_out".into(),
        "max_temp_k" => "T_max".into(),
        "energy_imbalance_pct" => "Q_err%".into(),
        other => other.chars().take(10).collect(),
    }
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
