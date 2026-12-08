//! TDD integration tests for single-turn Parametric Sweeps and headless chart label-layout polish (#21).

use forma_cfd::{
    render_metric_comparison_png, render_metric_comparison_svg, render_residuals_png,
    render_residuals_svg, render_sweep_png, render_sweep_svg, run_sweep, ArtifactKind, CaseSpec,
    CfdError, ChartOptions, MetricDelta, ResidualHistory, SweepConfig, SweepOptions,
    SweepParamTarget, SweepRankings, SweepReport, VariantComparison,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static SWEEP_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let id = SWEEP_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("{prefix}_{}_{}", std::process::id(), id));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ---------- Independent SVG & PNG Verification Helpers ----------

#[derive(Debug, Clone)]
struct TextBox {
    text: String,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

impl TextBox {
    fn intersects(&self, other: &Self) -> bool {
        self.x0 < other.x1 && other.x0 < self.x1 && self.y0 < other.y1 && other.y0 < self.y1
    }
}

#[derive(Debug, Clone)]
struct RectBox {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

impl RectBox {
    fn intersects_text(&self, tb: &TextBox) -> bool {
        self.x0 < tb.x1 && tb.x0 < self.x1 && self.y0 < tb.y1 && tb.y0 < self.y1
    }
}

fn extract_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let needle = format!("{attr}=\"");
    let idx = tag.find(&needle)?;
    let rest = &tag[idx + needle.len()..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn unescape_xml(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Parse all `<text ...>...</text>` elements in an SVG into conservative 2D bounding boxes.
fn parse_svg_text_boxes(svg: &str) -> Vec<TextBox> {
    let mut boxes = Vec::new();
    let mut rest = svg;
    while let Some(start) = rest.find("<text ") {
        let after_start = &rest[start..];
        let Some(gt) = after_start.find('>') else {
            break;
        };
        let open_tag = &after_start[..gt];
        let body_start = &after_start[gt + 1..];
        let Some(close) = body_start.find("</text>") else {
            break;
        };
        let raw_text = &body_start[..close];
        let text = unescape_xml(raw_text);

        if let (Some(xs), Some(ys)) = (extract_attr(open_tag, "x"), extract_attr(open_tag, "y")) {
            if let (Ok(x), Ok(y)) = (xs.parse::<f64>(), ys.parse::<f64>()) {
                let font_size = extract_attr(open_tag, "font-size")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(11.0);
                let anchor = extract_attr(open_tag, "text-anchor").unwrap_or("start");
                let rotated = extract_attr(open_tag, "transform")
                    .is_some_and(|t| t.contains("rotate(-90") || t.contains("rotate(90"));

                let n_chars = text.chars().count() as f64;
                let w = n_chars * font_size * 0.60;
                let h = font_size;

                let (x0, y0, x1, y1) = if rotated {
                    (x - h * 0.5, y - w * 0.5, x + h * 0.5, y + w * 0.5)
                } else {
                    let (lx, rx) = match anchor {
                        "middle" => (x - w * 0.5, x + w * 0.5),
                        "end" => (x - w, x),
                        _ => (x, x + w),
                    };
                    (lx, y - h * 0.80, rx, y + h * 0.20)
                };

                boxes.push(TextBox {
                    text,
                    x0,
                    y0,
                    x1,
                    y1,
                });
            }
        }
        rest = &body_start[close + "</text>".len()..];
    }
    boxes
}

/// Parse rounded legend `<rect ... rx="4"/>` boxes from an SVG.
fn parse_svg_legend_boxes(svg: &str) -> Vec<RectBox> {
    let mut rects = Vec::new();
    let mut rest = svg;
    while let Some(start) = rest.find("<rect ") {
        let after = &rest[start..];
        let Some(end) = after.find("/>") else {
            break;
        };
        let tag = &after[..end];
        if extract_attr(tag, "rx") == Some("4") {
            if let (Some(x), Some(y), Some(w), Some(h)) = (
                extract_attr(tag, "x").and_then(|s| s.parse::<f64>().ok()),
                extract_attr(tag, "y").and_then(|s| s.parse::<f64>().ok()),
                extract_attr(tag, "width").and_then(|s| s.parse::<f64>().ok()),
                extract_attr(tag, "height").and_then(|s| s.parse::<f64>().ok()),
            ) {
                rects.push(RectBox {
                    x0: x,
                    y0: y,
                    x1: x + w,
                    y1: y + h,
                });
            }
        }
        rest = &after[end + 2..];
    }
    rects
}

fn assert_valid_svg(svg: &str, expected_w: usize, expected_h: usize) {
    assert!(
        svg.trim_start().starts_with("<svg "),
        "SVG must start with <svg"
    );
    assert!(svg.contains("xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(svg.contains(&format!("viewBox=\"0 0 {expected_w} {expected_h}\"")));
    assert!(svg.trim_end().ends_with("</svg>"));
    assert!(
        !svg.contains("NaN") && !svg.contains("inf"),
        "SVG must not contain non-finite coordinates"
    );
}

fn assert_no_svg_text_collisions(svg: &str, context: &str) {
    let boxes = parse_svg_text_boxes(svg);
    assert!(
        boxes.len() >= 4,
        "{context}: expected parsed SVG text elements, got {}",
        boxes.len()
    );
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            assert!(
                !boxes[i].intersects(&boxes[j]),
                "{context}: SVG text collision between '{}' ({:.1},{:.1}..{:.1},{:.1}) and '{}' ({:.1},{:.1}..{:.1},{:.1})",
                boxes[i].text,
                boxes[i].x0,
                boxes[i].y0,
                boxes[i].x1,
                boxes[i].y1,
                boxes[j].text,
                boxes[j].x0,
                boxes[j].y0,
                boxes[j].x1,
                boxes[j].y1,
            );
        }
    }
}

fn verify_png_header_and_crcs(png: &[u8], expected_w: u32, expected_h: u32) {
    assert!(png.len() >= 33, "PNG too short: {} bytes", png.len());
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
    let mut pos = 8usize;
    let mut saw_ihdr = false;
    let mut saw_idat = false;
    let mut saw_iend = false;
    while pos < png.len() {
        assert!(pos + 12 <= png.len(), "truncated PNG chunk");
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let tag = &png[pos + 4..pos + 8];
        let data = &png[pos + 8..pos + 8 + len];
        let crc = u32::from_be_bytes([
            png[pos + 8 + len],
            png[pos + 9 + len],
            png[pos + 10 + len],
            png[pos + 11 + len],
        ]);
        assert_eq!(png_crc32(tag, data), crc, "PNG chunk CRC mismatch");
        pos += 12 + len;
        match tag {
            b"IHDR" => {
                let w = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let h = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                assert_eq!((w, h), (expected_w, expected_h), "PNG dimensions mismatch");
                saw_ihdr = true;
            }
            b"IDAT" => saw_idat = true,
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }
    assert!(saw_ihdr && saw_idat && saw_iend, "PNG missing required chunks");
}

fn png_crc32(tag: &[u8], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = 0xEDB8_8320 ^ (crc >> 1);
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

// ---------- Slice 1: Chart Layout Polish Tests ----------

#[test]
fn residual_chart_tolerance_label_stays_clear_of_top_right_legend() {
    let mut history = ResidualHistory::new();
    for iter in 1..=40 {
        let f = 10.0_f64.powf(-1.0 - (iter as f64) * 0.15);
        history.push(iter, f, f * 0.7, f * 0.4, f * 0.3, Some(f * 0.2));
    }
    // Place tolerance right in the upper band where the 5-series legend box sits at 640x380.
    let opts = ChartOptions {
        title: "Residual Convergence".into(),
        width: 640,
        height: 380,
        tolerance_line: Some(1e-2),
        ..ChartOptions::default()
    };

    let svg = render_residuals_svg(&history, &opts).expect("render residuals svg");
    assert_valid_svg(&svg, 640, 380);

    let text_boxes = parse_svg_text_boxes(&svg);
    let legend_boxes = parse_svg_legend_boxes(&svg);
    assert_eq!(legend_boxes.len(), 1, "expected exactly 1 legend box");
    let legend = &legend_boxes[0];

    let tol_box = text_boxes
        .iter()
        .find(|tb| tb.text.to_ascii_lowercase().starts_with("tol="))
        .expect("SVG must include tol= label");

    assert!(
        !legend.intersects_text(tol_box),
        "tol= label ({:.1},{:.1}..{:.1},{:.1}) collided with legend box ({:.1},{:.1}..{:.1},{:.1})",
        tol_box.x0,
        tol_box.y0,
        tol_box.x1,
        tol_box.y1,
        legend.x0,
        legend.y0,
        legend.x1,
        legend.y1,
    );
    assert!(
        tol_box.x1 < legend.x0 - 20.0,
        "tol= label right edge ({:.1}) must sit cleanly left of legend box ({:.1})",
        tol_box.x1,
        legend.x0
    );
    assert_no_svg_text_collisions(&svg, "residual chart");

    let png = render_residuals_png(&history, &opts).expect("render residuals png");
    verify_png_header_and_crcs(&png, 640, 380);
}

#[test]
fn metric_comparison_chart_with_12_metrics_has_zero_label_overlap_at_640x380() {
    let metrics = vec![
        MetricDelta::compute("pressure_drop_pa", "Pa", 22.4, 28.6),
        MetricDelta::compute("max_velocity_m_s", "m/s", 0.032, 0.041),
        MetricDelta::compute("mass_imbalance_pct", "%", 0.012, 0.015),
        MetricDelta::compute("bulk_outlet_temp_k", "K", 304.2, 306.8),
        MetricDelta::compute("max_temp_k", "K", 322.5, 331.0),
        MetricDelta::compute("energy_imbalance_pct", "%", 0.18, 0.21),
        MetricDelta::compute("reynolds_number", "", 540.0, 680.0),
        MetricDelta::compute("nusselt_avg", "", 4.12, 4.48),
        MetricDelta::compute("wall_shear_pa", "Pa", 0.14, 0.19),
        MetricDelta::compute("heat_transfer_w", "W", 240.0, 240.0),
        MetricDelta::compute("pumping_power_mw", "mW", 1.35, 2.15),
        MetricDelta::compute("thermal_resist_kw", "K/W", 0.094, 0.129),
    ];
    let cmp = VariantComparison {
        baseline_label: "baseline".into(),
        variant_label: "variant".into(),
        baseline_converged: true,
        variant_converged: true,
        metrics,
        warnings: vec![],
    };

    let opts = ChartOptions {
        title: "A/B Metrics (12-metric Stress)".into(),
        width: 640,
        height: 380,
        ..ChartOptions::default()
    };

    let svg = render_metric_comparison_svg(&cmp, &opts).expect("render 12-metric svg");
    assert_valid_svg(&svg, 640, 380);
    assert_no_svg_text_collisions(&svg, "12-metric comparison chart at 640x380");

    // Ensure all 12 metrics are represented cleanly in the SVG
    let boxes = parse_svg_text_boxes(&svg);
    let rendered_labels: BTreeSet<String> = boxes.iter().map(|b| b.text.clone()).collect();
    assert!(
        rendered_labels.iter().any(|s| s.contains("dP")),
        "expected dP label in rendered SVG"
    );
    assert!(
        rendered_labels.iter().any(|s| s.contains("+27.7%")),
        "expected +27.7% pressure drop delta badge in rendered SVG"
    );

    let png = render_metric_comparison_png(&cmp, &opts).expect("render 12-metric png");
    verify_png_header_and_crcs(&png, 640, 380);

    // Also verify 4-metric vertical mode and 8-metric horizontal mode have zero label collisions
    let cmp_4 = VariantComparison {
        metrics: cmp.metrics[..4].to_vec(),
        ..cmp.clone()
    };
    let svg_4 = render_metric_comparison_svg(&cmp_4, &opts).expect("render 4-metric svg");
    assert_valid_svg(&svg_4, 640, 380);
    assert_no_svg_text_collisions(&svg_4, "4-metric comparison chart at 640x380");

    let cmp_8 = VariantComparison {
        metrics: cmp.metrics[..8].to_vec(),
        ..cmp
    };
    let svg_8 = render_metric_comparison_svg(&cmp_8, &opts).expect("render 8-metric svg");
    assert_valid_svg(&svg_8, 640, 380);
    assert_no_svg_text_collisions(&svg_8, "8-metric comparison chart at 640x380");
}

// ---------- Slice 2: Geometry Scalar Parametric Sweep Tests ----------

#[test]
fn geometry_scalar_pipe_radius_sweep_follows_hagen_poiseuille_monotonic_trend() {
    let toml = r#"
name = "poiseuille_radius_sweep"
geometry = '''
r = 0.020
pipe = cyl(r, 0.40, segs=24, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.01)"
[bc.outlet]
p = 0.0
[mesh]
circumferential_divisions = 16
radial_divisions = 4
axial_divisions = 10
[sweep]
max_points = 8
chart = false
[sweep.params]
r = [0.015, 0.020, 0.025]
"#;

    let spec = CaseSpec::from_toml_str(toml).expect("parse pipe radius sweep case");
    let report = run_sweep(&spec, &SweepOptions::default()).expect("run pipe radius sweep");

    assert_eq!(report.case_name, "poiseuille_radius_sweep");
    assert_eq!(report.total_points, 3);
    assert_eq!(report.converged_points, 3);
    assert!(!report.thermal_active);
    assert_eq!(
        report.param_targets.get("r"),
        Some(&SweepParamTarget::GeometryScalar)
    );
    assert_eq!(report.points.len(), 3);

    for (idx, expected_r) in [0.015_f64, 0.020, 0.025].into_iter().enumerate() {
        let pt = &report.points[idx];
        assert_eq!(pt.index, idx);
        assert!((pt.params["r"] - expected_r).abs() < 1e-12);
        assert!(pt.mesh_cells > 0);
        assert!(pt.summary.converged, "point #{idx} must converge");
        assert!(
            pt.summary.mass_imbalance_pct < 1.0,
            "point #{idx} mass imbalance too high: {:.3}%",
            pt.summary.mass_imbalance_pct
        );
    }

    let dp0 = report.points[0].summary.pressure_drop_pa;
    let dp1 = report.points[1].summary.pressure_drop_pa;
    let dp2 = report.points[2].summary.pressure_drop_pa;
    assert!(
        dp0 > dp1 && dp1 > dp2 && dp2 > 0.0,
        "Hagen-Poiseuille pressure drop must decrease monotonically with radius: dP=[{dp0:.5}, {dp1:.5}, {dp2:.5}]"
    );

    // Verify Hagen-Poiseuille hydraulic resistance scaling: dP / m_dot ~ R^-4
    let r_hyd0 = dp0 / report.points[0].summary.mass_flow_in_kg_s;
    let r_hyd2 = dp2 / report.points[2].summary.mass_flow_in_kg_s;
    let expected_r4_ratio = (0.025_f64 / 0.015_f64).powi(4);
    let actual_r4_ratio = r_hyd0 / r_hyd2;
    let rel_err = (actual_r4_ratio - expected_r4_ratio).abs() / expected_r4_ratio;
    assert!(
        rel_err < 0.15,
        "hydraulic resistance ratio {actual_r4_ratio:.3} should match R^-4={expected_r4_ratio:.3} within 15%"
    );

    assert_eq!(report.rankings.best_min_delta_p, Some(2));
    assert_eq!(report.rankings.best_min_temp_max, None);
    assert_eq!(report.rankings.best_max_temp_out, None);

    let compact = report.format_compact();
    assert!(compact.contains("SWEEP OK"), "compact:\n{compact}");
    assert!(compact.contains("min_dP=#2"), "compact:\n{compact}");
    assert!(compact.contains("0.015"), "compact:\n{compact}");
    assert!(compact.contains("0.025"), "compact:\n{compact}");
    assert!(
        compact.len() <= 900,
        "compact sweep table should stay concise (~120 tokens), got {} bytes:\n{compact}",
        compact.len()
    );
}

// ---------- Slice 3: Boundary, Hook, Fluid & Multi-Parameter Sweep Tests ----------

#[test]
fn boundary_heat_flux_hook_fluid_and_cartesian_sweeps_follow_physics_and_conservation() {
    let base_toml = r#"
name = "heated_duct_sweep"
geometry = '''
duct = box(0.20, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.015)"
T = 300.0
[bc.outlet]
p = 0.0
[bc.heater]
q = 20000.0
[mesh]
divisions = [8, 5, 5]
[sweep]
max_points = 12
chart = false
[sweep.params]
"bc.heater.q" = [10000.0, 25000.0, 40000.0]
"#;

    let spec = CaseSpec::from_toml_str(base_toml).expect("parse heated duct sweep");

    // 1. Boundary heat-flux sweep: bc.heater.q = [10k, 25k, 40k] W/m^2
    let q_rep = run_sweep(&spec, &SweepOptions::default()).expect("run heat flux sweep");
    assert_eq!(q_rep.total_points, 3);
    assert_eq!(q_rep.converged_points, 3);
    assert!(q_rep.thermal_active);
    assert_eq!(
        q_rep.param_targets.get("bc.heater.q"),
        Some(&SweepParamTarget::BoundaryPatch)
    );
    for pt in &q_rep.points {
        assert!(pt.summary.converged);
        assert!(pt.summary.mass_imbalance_pct < 1.0);
        assert!(
            pt.summary.energy_imbalance_pct.expect("energy imbalance") < 1.0,
            "energy imbalance too high: {:?}",
            pt.summary.energy_imbalance_pct
        );
    }
    let t_out: Vec<f64> = q_rep
        .points
        .iter()
        .map(|p| p.summary.bulk_outlet_temp_k.expect("T_out"))
        .collect();
    let t_max: Vec<f64> = q_rep
        .points
        .iter()
        .map(|p| p.summary.max_temp_k.expect("T_max"))
        .collect();
    assert!(
        t_out[0] < t_out[1] && t_out[1] < t_out[2],
        "T_out must strictly increase with wall heat flux: {t_out:?}"
    );
    assert!(
        t_max[0] < t_max[1] && t_max[1] < t_max[2],
        "T_max must strictly increase with wall heat flux: {t_max:?}"
    );
    // Energy balance linearity: (T_out - T_in) proportional to q -> 40k / 10k == 4.0
    let dt_ratio = (t_out[2] - 300.0) / (t_out[0] - 300.0);
    assert!(
        (dt_ratio - 4.0).abs() / 4.0 < 0.05,
        "thermal rise ratio {dt_ratio:.3} should match 4.0 within 5%"
    );
    assert_eq!(q_rep.rankings.best_min_temp_max, Some(0));
    assert_eq!(q_rep.rankings.best_max_temp_out, Some(2));
    let q_compact = q_rep.format_compact();
    assert!(q_compact.contains("min_Tmax=#0"), "compact:\n{q_compact}");
    assert!(q_compact.contains("max_Tout=#2"), "compact:\n{q_compact}");

    // 2. Bare Physics Hook param sweep (`u_avg` matches generated `bc_inlet_vel` hook param)
    let mut u_params = BTreeMap::new();
    u_params.insert("u_avg".to_string(), vec![0.005, 0.010, 0.020]);
    let u_opts = SweepOptions {
        sweep: Some(SweepConfig {
            params: u_params,
            max_points: 8,
            chart: false,
        }),
        ..SweepOptions::default()
    };
    let u_rep = run_sweep(&spec, &u_opts).expect("run bare hook u_avg sweep");
    assert_eq!(
        u_rep.param_targets.get("u_avg"),
        Some(&SweepParamTarget::PhysicsHook)
    );
    assert_eq!(u_rep.converged_points, 3);
    let u_dp: Vec<f64> = u_rep.points.iter().map(|p| p.summary.pressure_drop_pa).collect();
    let u_max: Vec<f64> = u_rep.points.iter().map(|p| p.summary.max_velocity_m_s).collect();
    assert!(u_dp[0] < u_dp[1] && u_dp[1] < u_dp[2], "dP must increase with u_avg: {u_dp:?}");
    assert!(u_max[0] < u_max[1] && u_max[1] < u_max[2], "Umax must increase with u_avg: {u_max:?}");
    assert!(
        ((u_max[2] / u_max[0]) - 4.0).abs() / 4.0 < 0.05,
        "Umax should scale linearly with u_avg: ratio={:.3}",
        u_max[2] / u_max[0]
    );

    // 3. Fluid viscosity sweep via `fluid.viscosity`
    let mut mu_params = BTreeMap::new();
    mu_params.insert("fluid.viscosity".to_string(), vec![0.5e-3, 1.0e-3, 2.0e-3]);
    let mu_opts = SweepOptions {
        sweep: Some(SweepConfig {
            params: mu_params,
            max_points: 8,
            chart: false,
        }),
        ..SweepOptions::default()
    };
    let mu_rep = run_sweep(&spec, &mu_opts).expect("run fluid.viscosity sweep");
    assert_eq!(
        mu_rep.param_targets.get("fluid.viscosity"),
        Some(&SweepParamTarget::Fluid)
    );
    let mu_dp: Vec<f64> = mu_rep.points.iter().map(|p| p.summary.pressure_drop_pa).collect();
    assert!(
        mu_dp[0] < mu_dp[1] && mu_dp[1] < mu_dp[2],
        "laminar dP must increase monotonically with viscosity: {mu_dp:?}"
    );

    // 4. Explicit `hooks.<name>.<param>` sweep
    let hook_name = spec.hooks[0].name.clone();
    let hook_key = format!("hooks.{hook_name}.u_avg");
    let mut h_params = BTreeMap::new();
    h_params.insert(hook_key.clone(), vec![0.010, 0.020]);
    let h_opts = SweepOptions {
        sweep: Some(SweepConfig {
            params: h_params,
            max_points: 8,
            chart: false,
        }),
        ..SweepOptions::default()
    };
    let h_rep = run_sweep(&spec, &h_opts).expect("run explicit hooks.<name>.<param> sweep");
    assert_eq!(
        h_rep.param_targets.get(&hook_key),
        Some(&SweepParamTarget::PhysicsHook)
    );
    assert!(h_rep.points[1].summary.pressure_drop_pa > h_rep.points[0].summary.pressure_drop_pa);

    // 5. 2D Cartesian sweep: bc.inlet.u x bc.heater.q (4 points)
    let mut cart_params = BTreeMap::new();
    cart_params.insert("bc.inlet.u".to_string(), vec![0.010, 0.020]);
    cart_params.insert("bc.heater.q".to_string(), vec![10000.0, 30000.0]);
    let cart_opts = SweepOptions {
        sweep: Some(SweepConfig {
            params: cart_params,
            max_points: 8,
            chart: false,
        }),
        ..SweepOptions::default()
    };
    let cart_rep = run_sweep(&spec, &cart_opts).expect("run 2x2 Cartesian sweep");
    assert_eq!(cart_rep.total_points, 4);
    assert_eq!(cart_rep.converged_points, 4);
    assert_eq!(cart_rep.param_names, vec!["bc.heater.q", "bc.inlet.u"]);
    // At q=30000 (points #2 vs #3), doubling velocity from 0.01 -> 0.02 lowers T_out while raising dP.
    let p_slow_hot = &cart_rep.points[2];
    let p_fast_hot = &cart_rep.points[3];
    assert!(p_fast_hot.summary.pressure_drop_pa > p_slow_hot.summary.pressure_drop_pa);
    assert!(
        p_fast_hot.summary.bulk_outlet_temp_k.expect("T_out")
            < p_slow_hot.summary.bulk_outlet_temp_k.expect("T_out")
    );

    // 6. Explicit `geom.<var>` prepend when variable is not pre-declared in Forma-Pipe script
    let prepend_toml = r#"
name = "duct_height_sweep"
geometry = '''
duct = box(0.20, h, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.01)"
[bc.outlet]
p = 0.0
[mesh]
divisions = [8, 5, 5]
[sweep.params]
"geom.h" = [0.02, 0.04]
"#;
    let prepend_spec = CaseSpec::from_toml_str(prepend_toml).expect("parse geom.h sweep");
    let prepend_rep = run_sweep(&prepend_spec, &SweepOptions::default()).expect("run geom.h sweep");
    assert_eq!(
        prepend_rep.param_targets.get("geom.h"),
        Some(&SweepParamTarget::GeometryScalar)
    );
    assert!(
        prepend_rep.points[0].summary.pressure_drop_pa
            > prepend_rep.points[1].summary.pressure_drop_pa,
        "narrower channel (h=0.02) must have larger pressure drop than wider channel (h=0.04)"
    );
}

#[test]
fn sweep_enforces_max_points_cap_and_rejects_invalid_keys() {
    let base_toml = r#"
name = "cap_check"
geometry = '''
duct = box(0.20, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.01)"
[bc.outlet]
p = 0.0
[mesh]
divisions = [6, 4, 4]
"#;
    let spec = CaseSpec::from_toml_str(base_toml).expect("parse base case");

    // 1. Missing sweep config fails cleanly
    let err = run_sweep(&spec, &SweepOptions::default()).expect_err("missing sweep must fail");
    assert!(matches!(err, CfdError::InvalidCaseSpec(_)));

    // 2. Cartesian product 3 x 3 = 9 exceeds max_points = 4 -> rejected before solving
    let mut big_params = BTreeMap::new();
    big_params.insert("bc.inlet.u".to_string(), vec![0.005, 0.010, 0.015]);
    big_params.insert("fluid.viscosity".to_string(), vec![0.5e-3, 1.0e-3, 2.0e-3]);
    let cap_err = run_sweep(
        &spec,
        &SweepOptions {
            sweep: Some(SweepConfig {
                params: big_params,
                max_points: 4,
                chart: false,
            }),
            ..SweepOptions::default()
        },
    )
    .expect_err("exceeding max_points must fail");
    let cap_msg = cap_err.to_string();
    assert!(
        cap_msg.contains("9") && cap_msg.contains("4") && cap_msg.contains("max_points"),
        "expected actionable cap error, got: {cap_msg}"
    );

    // 3. Invalid parameter keys fail fast with actionable diagnostics
    for bad_key in [
        "fluid.bogus",
        "bc.missing_patch.u",
        "bc.inlet.bogus_field",
        "hooks.missing_hook.u_avg",
        "hooks.bc_inlet_vel.missing_param",
        "unknown_prefix.value",
    ] {
        let mut p = BTreeMap::new();
        p.insert(bad_key.to_string(), vec![1.0]);
        let err = run_sweep(
            &spec,
            &SweepOptions {
                sweep: Some(SweepConfig {
                    params: p,
                    max_points: 4,
                    chart: false,
                }),
                ..SweepOptions::default()
            },
        )
        .expect_err(&format!("invalid sweep key '{bad_key}' must fail"));
        assert!(
            matches!(err, CfdError::InvalidCaseSpec(_)),
            "expected InvalidCaseSpec for '{bad_key}', got {err:?}"
        );
    }
}

// ---------- Slice 4: Sweep Trend Charts & Artifact Persistence Tests ----------

#[test]
fn sweep_trend_charts_render_clean_svg_png_and_persist_artifacts() {
    let thermal_toml = r#"
name = "heated_sweep_chart"
geometry = '''
duct = box(0.20, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.015)"
T = 300.0
[bc.outlet]
p = 0.0
[bc.heater]
q = 20000.0
[mesh]
divisions = [8, 5, 5]
[sweep]
max_points = 8
chart = true
[sweep.params]
"bc.heater.q" = [10000.0, 25000.0, 40000.0]
"#;
    let spec = CaseSpec::from_toml_str(thermal_toml).expect("parse thermal sweep case");
    let tmp = TempDirGuard::new("sweep_chart_thermal");

    let rep = run_sweep(
        &spec,
        &SweepOptions {
            out_dir: Some(tmp.path.clone()),
            chart_size: Some((640, 380)),
            ..SweepOptions::default()
        },
    )
    .expect("run thermal sweep with chart output");

    assert!(rep.out_dir.is_some());
    assert!(
        rep.artifacts.iter().any(|a| a.kind == ArtifactKind::ChartSvg),
        "expected ChartSvg artifact"
    );
    assert!(
        rep.artifacts.iter().any(|a| a.kind == ArtifactKind::ChartPng),
        "expected ChartPng artifact"
    );
    assert!(
        rep.artifacts.iter().any(|a| a.kind == ArtifactKind::RunSummary),
        "expected RunSummary artifact"
    );

    let json_path = tmp.path.join("sweep_report.json");
    let svg_path = tmp.path.join("charts/sweep_trend.svg");
    let png_path = tmp.path.join("charts/sweep_trend.png");
    assert!(json_path.is_file(), "sweep_report.json missing");
    assert!(svg_path.is_file(), "charts/sweep_trend.svg missing");
    assert!(png_path.is_file(), "charts/sweep_trend.png missing");

    let json_text = std::fs::read_to_string(&json_path).expect("read sweep_report.json");
    let roundtrip: SweepReport =
        serde_json::from_str(&json_text).expect("deserialize sweep_report.json");
    assert_eq!(roundtrip.total_points, 3);
    assert_eq!(roundtrip.rankings, rep.rankings);

    let svg_text = std::fs::read_to_string(&svg_path).expect("read sweep_trend.svg");
    assert_valid_svg(&svg_text, 640, 380);
    assert_no_svg_text_collisions(&svg_text, "1D thermal sweep trend chart at 640x380");
    assert!(svg_text.contains("dP (Pa)"));
    assert!(svg_text.contains("T_out"));
    assert!(svg_text.contains("bc.heater.q"));

    let png_bytes = std::fs::read(&png_path).expect("read sweep_trend.png");
    verify_png_header_and_crcs(&png_bytes, 640, 380);

    // Multi-parameter 2D Cartesian sweep renders cleanly with #0..#3 X-axis labels
    let mut cart_params = BTreeMap::new();
    cart_params.insert("bc.inlet.u".to_string(), vec![0.010, 0.020]);
    cart_params.insert("bc.heater.q".to_string(), vec![10000.0, 30000.0]);
    let cart_rep = run_sweep(
        &spec,
        &SweepOptions {
            sweep: Some(SweepConfig {
                params: cart_params,
                max_points: 8,
                chart: false,
            }),
            ..SweepOptions::default()
        },
    )
    .expect("run 2D sweep for chart");

    let opts_640 = ChartOptions {
        title: "2D Sweep Trend".into(),
        width: 640,
        height: 380,
        ..ChartOptions::default()
    };
    let cart_svg = render_sweep_svg(&cart_rep, &opts_640).expect("render 2D sweep svg");
    assert_valid_svg(&cart_svg, 640, 380);
    assert_no_svg_text_collisions(&cart_svg, "2D thermal sweep trend chart at 640x380");
    assert!(cart_svg.contains("#0"));
    assert!(cart_svg.contains("#3"));

    let cart_png = render_sweep_png(&cart_rep, &opts_640).expect("render 2D sweep png");
    verify_png_header_and_crcs(&cart_png, 640, 380);

    // Isothermal 1D sweep renders dP + Umax cleanly
    let iso_toml = r#"
name = "iso_pipe_chart"
geometry = '''
r = 0.02
pipe = cyl(r, 0.30, segs=20, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.01)"
[bc.outlet]
p = 0.0
[mesh]
circumferential_divisions = 12
radial_divisions = 3
axial_divisions = 8
[sweep.params]
r = [0.015, 0.020, 0.025]
"#;
    let iso_spec = CaseSpec::from_toml_str(iso_toml).expect("parse iso sweep");
    let iso_rep = run_sweep(&iso_spec, &SweepOptions::default()).expect("run iso sweep");
    let iso_svg = render_sweep_svg(&iso_rep, &opts_640).expect("render iso sweep svg");
    assert_valid_svg(&iso_svg, 640, 380);
    assert_no_svg_text_collisions(&iso_svg, "1D isothermal sweep trend chart at 640x380");
    assert!(iso_svg.contains("dP (Pa)"));
    assert!(iso_svg.contains("Umax"));
    let iso_png = render_sweep_png(&iso_rep, &opts_640).expect("render iso sweep png");
    verify_png_header_and_crcs(&iso_png, 640, 380);

    // Suppressing charts when out_dir is set still persists sweep_report.json only
    let tmp_no_chart = TempDirGuard::new("sweep_no_chart");
    let no_chart_rep = run_sweep(
        &iso_spec,
        &SweepOptions {
            out_dir: Some(tmp_no_chart.path.clone()),
            render_charts: Some(false),
            ..SweepOptions::default()
        },
    )
    .expect("run sweep without charts");
    assert!(tmp_no_chart.path.join("sweep_report.json").is_file());
    assert!(!tmp_no_chart.path.join("charts/sweep_trend.svg").exists());
    assert_eq!(no_chart_rep.artifacts.len(), 1);

    // Empty SweepReport and tiny dimensions are cleanly rejected
    let empty_rep = SweepReport {
        case_name: "empty".into(),
        param_names: vec![],
        param_targets: BTreeMap::new(),
        total_points: 0,
        converged_points: 0,
        thermal_active: false,
        elapsed_ms: 0.0,
        points: vec![],
        rankings: SweepRankings::default(),
        out_dir: None,
        artifacts: vec![],
        warnings: vec![],
    };
    assert!(render_sweep_svg(&empty_rep, &opts_640).is_err());
    assert!(render_sweep_png(&empty_rep, &opts_640).is_err());
    let tiny = ChartOptions {
        width: 32,
        height: 32,
        ..opts_640
    };
    assert!(render_sweep_svg(&iso_rep, &tiny).is_err());
}

#[test]
fn sweep_safety_rejects_unreferenced_geom_preserves_semicolons_prevalidates_all_and_activates_thermal() {
    // 1. Unreferenced geometry scalar (typo or only inside comment/string) rejected with InvalidCaseSpec
    let pipe_toml = r#"
name = "geom_safety"
geometry = '''
# unused_comment_var = 0.05
r = 0.02; L = 0.30 # inline comment
pipe = cyl(r, L, segs=20, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.01)"
[bc.outlet]
p = 0.0
[mesh]
circumferential_divisions = 12
radial_divisions = 3
axial_divisions = 8
"#;
    let spec = CaseSpec::from_toml_str(pipe_toml).expect("parse pipe safety spec");

    for bad_geom_key in ["geom.raduis", "raduis", "geom.unused_comment_var", "geom.inlet"] {
        let mut params = BTreeMap::new();
        params.insert(bad_geom_key.to_string(), vec![0.015, 0.025]);
        let err = run_sweep(
            &spec,
            &SweepOptions {
                sweep: Some(SweepConfig {
                    params,
                    max_points: 4,
                    chart: false,
                }),
                ..SweepOptions::default()
            },
        )
        .expect_err(&format!("unreferenced geometry key '{bad_geom_key}' must fail"));
        assert!(
            matches!(err, CfdError::InvalidCaseSpec(_)),
            "expected InvalidCaseSpec for '{bad_geom_key}', got {err:?}"
        );
    }

    // 2. Semicolon-separated line `r = 0.02; L = 0.30` preserves `L = 0.30` when sweeping `r`
    let mut r_params = BTreeMap::new();
    r_params.insert("r".to_string(), vec![0.015, 0.025]);
    let r_rep = run_sweep(
        &spec,
        &SweepOptions {
            sweep: Some(SweepConfig {
                params: r_params,
                max_points: 4,
                chart: false,
            }),
            ..SweepOptions::default()
        },
    )
    .expect("semicolon-separated geometry scalar sweep must preserve L = 0.30");
    assert_eq!(r_rep.converged_points, 2);
    assert!(
        r_rep.points[0].summary.pressure_drop_pa > r_rep.points[1].summary.pressure_drop_pa,
        "smaller radius must have higher dP when L is preserved"
    );

    // 3. Pre-validation rejects invalid second sweep point BEFORE creating out_dir or solving point #0
    let tmp_preval = TempDirGuard::new("sweep_preval_reject");
    let nested_out = tmp_preval.path.join("must_not_be_created");
    let mut bad_second = BTreeMap::new();
    bad_second.insert("fluid.viscosity".to_string(), vec![1.0e-3, -1.0e-3]);
    let preval_err = run_sweep(
        &spec,
        &SweepOptions {
            out_dir: Some(nested_out.clone()),
            sweep: Some(SweepConfig {
                params: bad_second,
                max_points: 4,
                chart: false,
            }),
            ..SweepOptions::default()
        },
    )
    .expect_err("invalid second sweep point must fail in pre-validation");
    assert!(matches!(preval_err, CfdError::InvalidCaseSpec(_)));
    assert!(
        !nested_out.exists(),
        "out_dir must not be created when second sweep point fails pre-validation"
    );

    // 4. Negative inlet velocity on parabolic hook rejected cleanly
    let mut neg_u = BTreeMap::new();
    neg_u.insert("bc.inlet.u".to_string(), vec![0.01, -0.01]);
    let neg_err = run_sweep(
        &spec,
        &SweepOptions {
            sweep: Some(SweepConfig {
                params: neg_u,
                max_points: 4,
                chart: false,
            }),
            ..SweepOptions::default()
        },
    )
    .expect_err("negative inlet u_avg must be rejected");
    assert!(matches!(neg_err, CfdError::InvalidCaseSpec(_)));

    // 5. Sweeping thermal.initial_temperature on an isothermal (even explicitly disabled) case activates thermal
    let iso_disabled_toml = r#"
name = "init_temp_sweep"
geometry = '''
duct = box(0.20, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"
[thermal]
enabled = false
[bc.inlet]
u = "parabolic(0.01)"
[bc.outlet]
p = 0.0
[mesh]
divisions = [6, 4, 4]
[sweep.params]
"thermal.initial_temperature" = [300.0, 320.0]
"#;
    let t_spec = CaseSpec::from_toml_str(iso_disabled_toml).expect("parse init_temp sweep");
    assert!(!t_spec.thermal_active());
    let t_rep = run_sweep(&t_spec, &SweepOptions::default()).expect("run init_temp sweep");
    assert!(
        t_rep.thermal_active,
        "sweeping thermal.initial_temperature must activate thermal solve"
    );
    let t0 = t_rep.points[0].summary.bulk_outlet_temp_k.expect("pt0 T_out");
    let t1 = t_rep.points[1].summary.bulk_outlet_temp_k.expect("pt1 T_out");
    assert!((t0 - 300.0).abs() < 0.5 && (t1 - 320.0).abs() < 0.5, "got T_out=[{t0}, {t1}]");
}

#[test]
fn charts_handle_non_finite_metric_deltas_and_sweep_points_without_nan_svg() {
    let opts = ChartOptions {
        title: "Non-Finite Guard Check".into(),
        width: 640,
        height: 380,
        ..ChartOptions::default()
    };

    // Vertical mode (<= 4 metrics) and horizontal mode (> 5 metrics) with NaN / Inf values
    let mut metrics = vec![
        MetricDelta::compute("pressure_drop_pa", "Pa", f64::NAN, 0.12),
        MetricDelta::compute("max_velocity_m_s", "m/s", 0.02, f64::INFINITY),
        MetricDelta::compute("bulk_outlet_temp_k", "K", 305.0, 308.0),
    ];
    let cmp_vert = VariantComparison {
        baseline_label: "base".into(),
        variant_label: "var".into(),
        baseline_converged: true,
        variant_converged: true,
        metrics: metrics.clone(),
        warnings: vec![],
    };
    let svg_v = render_metric_comparison_svg(&cmp_vert, &opts).expect("vertical svg");
    assert_valid_svg(&svg_v, 640, 380);
    assert!(!svg_v.contains("width=\"NaN\""), "NaN width in vertical SVG:\n{svg_v}");
    assert!(!svg_v.contains("height=\"NaN\""), "NaN height in vertical SVG:\n{svg_v}");
    assert!(!svg_v.contains("y=\"NaN\""), "NaN y in vertical SVG:\n{svg_v}");
    let png_v = render_metric_comparison_png(&cmp_vert, &opts).expect("vertical png");
    verify_png_header_and_crcs(&png_v, 640, 380);

    for i in 0..4 {
        metrics.push(MetricDelta::compute(
            format!("extra_{i}"),
            "",
            1.0 + i as f64,
            1.5 + i as f64,
        ));
    }
    let cmp_horiz = VariantComparison {
        baseline_label: "base".into(),
        variant_label: "var".into(),
        baseline_converged: true,
        variant_converged: true,
        metrics,
        warnings: vec![],
    };
    let svg_h = render_metric_comparison_svg(&cmp_horiz, &opts).expect("horizontal svg");
    assert_valid_svg(&svg_h, 640, 380);
    assert!(!svg_h.contains("width=\"NaN\""), "NaN width in horizontal SVG:\n{svg_h}");
    let png_h = render_metric_comparison_png(&cmp_horiz, &opts).expect("horizontal png");
    verify_png_header_and_crcs(&png_h, 640, 380);

    // Thermal sweep chart with a non-finite x parameter value must skip that point safely
    let base_toml = r#"
name = "nan_x_chart"
geometry = '''
duct = box(0.20, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.015)"
T = 300.0
[bc.outlet]
p = 0.0
[bc.heater]
q = 10000.0
[mesh]
divisions = [6, 4, 4]
[sweep.params]
"bc.heater.q" = [10000.0, 20000.0]
"#;
    let spec = CaseSpec::from_toml_str(base_toml).expect("parse");
    let mut rep = run_sweep(&spec, &SweepOptions::default()).expect("run");
    rep.points[0].params.insert("bc.heater.q".to_string(), f64::NAN);
    let sw_svg = render_sweep_svg(&rep, &opts).expect("sweep svg with NaN x");
    assert_valid_svg(&sw_svg, 640, 380);
    assert!(!sw_svg.contains("NaN"), "sweep SVG leaked NaN coordinate:\n{sw_svg}");
}
