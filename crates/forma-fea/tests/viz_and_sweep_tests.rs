use forma_cae::canvas::ChartOptions;
use forma_cae::colormap::Colormap;
use forma_cae::gci::compute_roache_gci_named;
use forma_fea::case_spec::{CaseSpec, SlicePlane};
use forma_fea::solver::{solve_case, DiagnosticKind};
use forma_fea::sweep::{
    run_fea_sweep, FeaSweepConfig, FeaSweepOptions, FeaSweepParamTarget, SweepValue,
};
use forma_fea::viz::{
    decode_png_rgba, render_deformed_heatmap_png, render_fea_slice_png, render_fea_slice_svg,
    render_gci_chart_png, render_gci_chart_svg, render_sweep_chart_png, render_sweep_chart_svg,
    sample_fea_slice, DeformedHeatmapOptions, FeaFieldKind, FeaSliceOptions, GciChartSeries,
};

fn parse_png_ihdr(png: &[u8]) -> (u32, u32, u8, u8) {
    assert!(png.len() >= 33, "PNG too short: {} bytes", png.len());
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
    assert_eq!(&png[12..16], b"IHDR", "first chunk is not IHDR");
    let w = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
    let h = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
    let bit_depth = png[24];
    let color_type = png[25];
    (w, h, bit_depth, color_type)
}

#[test]
fn deformed_4view_von_mises_and_temperature_heatmaps_render_valid_graded_pngs() {
    // 1. Cantilever beam (C3D10) under tip load -> non-uniform bending stress + deflection.
    let beam_toml = r#"
name = "viz_cantilever"
geometry = '''
units("mm")
beam = box(100, 12, 10)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.008
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -400.0]
"#;
    let spec = CaseSpec::from_toml_str(beam_toml).expect("parse cantilever spec");
    let (mesh, _, result) = solve_case(&spec, None).expect("solve cantilever");

    let opts_auto = DeformedHeatmapOptions {
        scale_factor: None,
        size: 320,
        field: FeaFieldKind::VonMisesMpa,
        colormap: Colormap::Turbo,
        load_case: None,
        ..DeformedHeatmapOptions::default()
    };
    let out_auto = render_deformed_heatmap_png(&mesh, &result, &opts_auto)
        .expect("render auto-scaled deformed stress heatmap");

    let (w, h, bit_depth, color_type) = parse_png_ihdr(&out_auto.png_bytes);
    assert_eq!(w, out_auto.width);
    assert_eq!(h, out_auto.height);
    assert_eq!(bit_depth, 8);
    assert!(color_type == 2 || color_type == 6);
    assert_eq!(out_auto.width, 320);
    assert!(
        out_auto.height > 320,
        "embedded legend strip should expand height above 320, got {}",
        out_auto.height
    );
    assert!(
        out_auto.scale_factor > 1.0 && out_auto.scale_factor.is_finite(),
        "expected magnified auto scale factor > 1, got {}",
        out_auto.scale_factor
    );
    assert!(
        out_auto.field_max > out_auto.field_min && out_auto.field_max > 1.0,
        "expected non-trivial von Mises MPa gradient, got [{}, {}]",
        out_auto.field_min,
        out_auto.field_max
    );
    assert_eq!(out_auto.unit, "MPa");

    // Undeformed (scale_factor = 0) must differ visibly from magnified deformed render.
    let opts_undef = DeformedHeatmapOptions {
        scale_factor: Some(0.0),
        ..opts_auto.clone()
    };
    let out_undef = render_deformed_heatmap_png(&mesh, &result, &opts_undef)
        .expect("render undeformed stress heatmap");
    assert_eq!(out_undef.scale_factor, 0.0);
    assert_ne!(
        out_auto.png_bytes, out_undef.png_bytes,
        "auto-deformed PNG must visibly differ from undeformed PNG"
    );

    // Zero-load / zero-displacement safety check (must not produce NaN or panic).
    let zero_toml = r#"
name = "zero_disp_block"
geometry = '''
b = box(0.05, 0.05, 0.05)
  | tag("bot", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [2, 2, 2]
[bc.bot]
fixed = true
[bc.top]
force = [0.0, 0.0, 0.0]
"#;
    let zero_spec = CaseSpec::from_toml_str(zero_toml).expect("parse zero-load spec");
    let (zmesh, _, zres) = solve_case(&zero_spec, None).expect("solve zero-load");
    let zout = render_deformed_heatmap_png(&zmesh, &zres, &opts_auto)
        .expect("zero-displacement heatmap must succeed cleanly");
    assert_eq!(zout.scale_factor, 0.0);
    assert!(zout.field_min.is_finite() && zout.field_max.is_finite());

    // 2. Pure thermal 3D conduction block (C3D20) -> Temperature (°C) heatmap PNG.
    let therm_toml = r#"
name = "viz_thermal_bar"
geometry = '''
b = box(0.10, 0.04, 0.04)
  | tag("hot", faces="min_x")
  | tag("cold", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [4, 2, 2]
[bc.hot]
T = 373.15
[bc.cold]
T = 293.15
"#;
    let tspec = CaseSpec::from_toml_str(therm_toml).expect("parse thermal spec");
    let (tmesh, _, tres) = solve_case(&tspec, None).expect("solve thermal bar");
    let topts = DeformedHeatmapOptions {
        scale_factor: None,
        size: 256,
        field: FeaFieldKind::TemperatureC,
        colormap: Colormap::Viridis,
        load_case: None,
        ..DeformedHeatmapOptions::default()
    };
    let tout = render_deformed_heatmap_png(&tmesh, &tres, &topts)
        .expect("render thermal temperature heatmap");
    let (tw, th, _, _) = parse_png_ihdr(&tout.png_bytes);
    assert_eq!(tw, 256);
    assert_eq!(th, tout.height);
    assert_eq!(tout.unit, "°C");
    assert_eq!(tout.scale_factor, 0.0);
    assert!(
        (tout.field_min - 20.0).abs() < 0.2 && (tout.field_max - 100.0).abs() < 0.2,
        "expected temperature range [20, 100] °C, got [{:.2}, {:.2}]",
        tout.field_min,
        tout.field_max
    );

    // Verify decoded pixels in the 3D viewport contain genuine multi-color stress gradient (not flat/blank).
    let (dw, dh, rgba) = decode_png_rgba(&out_auto.png_bytes).expect("decode stress heatmap PNG");
    assert_eq!((dw, dh), (out_auto.width, out_auto.height));
    let mut distinct_colors = std::collections::BTreeSet::new();
    let mut chromatic_pixels = 0usize;
    for y in 0..320usize {
        for x in 0..320usize {
            let off = (y * (dw as usize) + x) * 4;
            let [r, g, b] = [rgba[off], rgba[off + 1], rgba[off + 2]];
            distinct_colors.insert((r / 16, g / 16, b / 16));
            let spread = r.max(g).max(b) - r.min(g).min(b);
            if spread >= 35 {
                chromatic_pixels += 1;
            }
        }
    }
    assert!(
        distinct_colors.len() >= 12 && chromatic_pixels >= 200,
        "expected rich false-color stress gradient in 4-view viewport, got {} quantized bins, {} chromatic pixels",
        distinct_colors.len(),
        chromatic_pixels
    );

    // DisplacementMm and SafetyFactor fields + show_legend=false raw 4-view mode.
    let disp_out = render_deformed_heatmap_png(
        &mesh,
        &result,
        &DeformedHeatmapOptions {
            size: 192,
            field: FeaFieldKind::DisplacementMm,
            show_legend: false,
            ..DeformedHeatmapOptions::default()
        },
    )
    .expect("render displacement heatmap");
    assert_eq!((disp_out.width, disp_out.height), (192, 192));
    assert_eq!(disp_out.unit, "mm");
    assert!(disp_out.field_max > 0.0);

    let sf_out = render_deformed_heatmap_png(
        &mesh,
        &result,
        &DeformedHeatmapOptions {
            size: 192,
            field: FeaFieldKind::SafetyFactor,
            ..DeformedHeatmapOptions::default()
        },
    )
    .expect("render safety factor heatmap");
    assert_eq!(sf_out.unit, "SF");
    assert!(sf_out.field_min > 0.0 && sf_out.field_max <= 10.0 + 1e-9);

    // Error guard: requesting thermal field on structural-only solve fails cleanly.
    let err = render_deformed_heatmap_png(
        &mesh,
        &result,
        &DeformedHeatmapOptions {
            field: FeaFieldKind::TemperatureC,
            ..DeformedHeatmapOptions::default()
        },
    );
    assert!(err.is_err(), "temperature heatmap on structural-only run must error");
}

#[test]
fn cross_section_2d_slices_interpolate_stress_disp_temp_flux_and_preserve_hole_voids() {
    // 1. Plate with circular center hole under tension (C3D10) -> XY midplane slice must leave hole empty (None)!
    let plate_toml = r#"
name = "slice_plate_hole"
geometry = '''
units("mm")
plate = box(80, 40, 8)
  | cut(cyl(8, 20))
  | tag("left", faces="min_x")
  | tag("right", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.007
[bc.left]
fixed = true
[bc.right]
traction = [20.0e6, 0.0, 0.0]
"#;
    let spec = CaseSpec::from_toml_str(plate_toml).expect("parse plate with hole");
    let (mesh, _, res) = solve_case(&spec, None).expect("solve plate with hole");

    let slice_opts = FeaSliceOptions {
        plane: SlicePlane::Xy,
        offset: None, // midpoint z = 0
        field: FeaFieldKind::VonMisesMpa,
        width: 640,
        height: 400,
        grid_nx: 48,
        grid_ny: 28,
        colormap: Colormap::Turbo,
        ..FeaSliceOptions::default()
    };
    let grid = sample_fea_slice(&mesh, &res, &slice_opts).expect("sample XY von Mises slice");
    assert_eq!((grid.nx, grid.ny), (48, 28));
    assert!(grid.covered_samples > 100);
    assert!(grid.intersected_cells > 0);
    assert!(grid.min_value.is_finite() && grid.max_value.is_finite());
    assert!(grid.max_value > 15.0, "expected stress > 15 MPa, got {}", grid.max_value);
    assert!(
        grid.values.iter().flatten().all(|v| v.is_finite() && *v >= 0.0),
        "slice must contain zero NaN or negative stress samples"
    );

    // Center sample (0, 0) lies strictly inside the circular hole -> MUST be None!
    let mid_ix = grid.nx / 2;
    let mid_iy = grid.ny / 2;
    assert!(
        grid.values[mid_iy * grid.nx + mid_ix].is_none(),
        "center of circular hole must be empty (None), got {:?}",
        grid.values[mid_iy * grid.nx + mid_ix]
    );

    let svg = render_fea_slice_svg(&grid, &slice_opts).expect("render stress slice SVG");
    assert!(svg.starts_with("<svg") && svg.contains("</svg>"));
    assert!(svg.contains("MPa"));
    assert!(!svg.contains("NaN"), "SVG must never contain NaN");

    let png = render_fea_slice_png(&grid, &slice_opts).expect("render stress slice PNG");
    let (pw, ph, _, _) = parse_png_ihdr(&png);
    assert_eq!((pw, ph), (640, 400));

    // Displacement slice along XZ plane
    let disp_opts = FeaSliceOptions {
        plane: SlicePlane::Xz,
        offset: Some(0.015), // solid ligament away from hole
        field: FeaFieldKind::DisplacementMm,
        width: 500,
        height: 300,
        grid_nx: 32,
        grid_ny: 12,
        ..FeaSliceOptions::default()
    };
    let disp_grid = sample_fea_slice(&mesh, &res, &disp_opts).expect("sample XZ disp slice");
    assert!(disp_grid.covered_samples > 50);
    assert!(disp_grid.max_value > 0.0);

    // 2. Thermal bar (C3D20) -> Temperature (°C) and HeatFlux (W/m^2) slices check exact linear profile.
    // Bar spans x in [-0.05, +0.05] m with T(-0.05) = 100 °C and T(+0.05) = 20 °C -> T(x=0) = 60 °C, |q| = k * 80 / 0.1 = 167 * 800 = 133600 W/m^2.
    let therm_toml = r#"
name = "slice_thermal_bar"
geometry = '''
b = box(0.10, 0.04, 0.04)
  | tag("hot", faces="min_x")
  | tag("cold", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [4, 2, 2]
[bc.hot]
T = 373.15
[bc.cold]
T = 293.15
"#;
    let tspec = CaseSpec::from_toml_str(therm_toml).expect("parse thermal spec");
    let (tmesh, _, tres) = solve_case(&tspec, None).expect("solve thermal bar");

    let temp_opts = FeaSliceOptions {
        plane: SlicePlane::Yz,
        offset: Some(0.0), // exact mid-length x = 0 -> T = 60 °C everywhere
        field: FeaFieldKind::TemperatureC,
        width: 480,
        height: 360,
        grid_nx: 16,
        grid_ny: 16,
        ..FeaSliceOptions::default()
    };
    let tgrid = sample_fea_slice(&tmesh, &tres, &temp_opts).expect("sample YZ thermal slice");
    assert!(tgrid.covered_samples > 100);
    assert!(
        (tgrid.min_value - 60.0).abs() < 0.2 && (tgrid.max_value - 60.0).abs() < 0.2,
        "midplane temperature should be ~60 °C, got [{:.3}, {:.3}]",
        tgrid.min_value,
        tgrid.max_value
    );
    let tsvg = render_fea_slice_svg(&tgrid, &temp_opts).expect("render temp slice SVG");
    assert!(tsvg.contains("°C"));
    let tpng = render_fea_slice_png(&tgrid, &temp_opts).expect("render temp slice PNG");
    let (tw, th, _, _) = parse_png_ihdr(&tpng);
    assert_eq!((tw, th), (480, 360));

    let flux_opts = FeaSliceOptions {
        plane: SlicePlane::Xy,
        offset: Some(0.0),
        field: FeaFieldKind::HeatFluxWm2,
        grid_nx: 20,
        grid_ny: 10,
        ..FeaSliceOptions::default()
    };
    let qgrid = sample_fea_slice(&tmesh, &tres, &flux_opts).expect("sample XY heat flux slice");
    assert!(
        (qgrid.min_value - 133_600.0).abs() / 133_600.0 < 0.02
            && (qgrid.max_value - 133_600.0).abs() / 133_600.0 < 0.02,
        "expected uniform heat flux ~133600 W/m^2, got [{:.1}, {:.1}]",
        qgrid.min_value,
        qgrid.max_value
    );

    // Out-of-bounds plane offset must return a clean error.
    let oob = sample_fea_slice(
        &tmesh,
        &tres,
        &FeaSliceOptions {
            plane: SlicePlane::Xy,
            offset: Some(5.0),
            field: FeaFieldKind::TemperatureC,
            ..FeaSliceOptions::default()
        },
    );
    assert!(oob.is_err(), "out-of-bounds slice offset must fail cleanly");
}

#[test]
fn gci_convergence_svg_and_png_charts_render_extrapolation_and_band_cleanly() {
    // Exact 2nd-order converging sequence: phi(h) = 1.25 - 40.0 * h^2 (mm), h in m.
    let h = [0.012, 0.008, 0.005];
    let phi = [
        1.25 - 40.0 * h[0] * h[0],
        1.25 - 40.0 * h[1] * h[1],
        1.25 - 40.0 * h[2] * h[2],
    ];
    let gci_metric = compute_roache_gci_named("max_disp_mm", "mm", h, phi, 5.0);
    let series = GciChartSeries::from_gci_metric(&gci_metric, Some(&[1_200, 3_600, 11_400]));
    assert_eq!(series.h_values.len(), 3);
    assert_eq!(series.metric_values.len(), 3);
    assert!((series.extrapolated - 1.25).abs() < 1e-4);
    assert!(series.gci_fine_pct < 1.0);

    let opts = ChartOptions {
        title: "Cantilever GCI Mesh Convergence".into(),
        width: 720,
        height: 440,
        ..ChartOptions::default()
    };
    let svg = render_gci_chart_svg(&series, &opts).expect("render GCI SVG");
    assert!(svg.starts_with("<svg") && svg.contains("</svg>"));
    assert!(svg.contains("Cantilever GCI Mesh Convergence"));
    assert!(svg.contains("Richardson"));
    assert!(svg.contains("GCI"));
    assert!(svg.contains("stroke-dasharray"), "expected dashed Richardson extrapolation line");
    assert!(!svg.contains("NaN"), "GCI SVG must never contain NaN");

    let png = render_gci_chart_png(&series, &opts).expect("render GCI PNG");
    let (pw, ph, _, _) = parse_png_ihdr(&png);
    assert_eq!((pw, ph), (720, 440));
    let (_, _, rgba) = decode_png_rgba(&png).expect("decode GCI PNG");
    // Verify non-blank multi-color pixels exist (plot curve + GCI band + text)
    let non_bg = rgba
        .chunks_exact(4)
        .filter(|px| px[0] < 245 || px[1] < 245 || px[2] < 245)
        .count();
    assert!(non_bg > 2000, "expected visible GCI plot elements, got {non_bg} non-bg pixels");

    // Scaled constructor converts SI meters -> engineering mm cleanly.
    let si_metric = compute_roache_gci_named(
        "max_disp_m",
        "m",
        [0.012, 0.008, 0.005],
        [phi[0] * 1e-3, phi[1] * 1e-3, phi[2] * 1e-3],
        5.0,
    );
    let scaled = GciChartSeries::from_gci_metric_scaled(&si_metric, 1.0e3, "mm", None);
    assert_eq!(scaled.unit, "mm");
    assert!((scaled.extrapolated - 1.25).abs() < 1e-4);

    // Invalid/NaN series must return a clean error rather than corrupting SVG/PNG.
    let bad = GciChartSeries {
        name: "bad".into(),
        unit: "MPa".into(),
        h_values: vec![0.01, f64::NAN],
        dof_counts: vec![],
        metric_values: vec![10.0, 12.0],
        extrapolated: 13.0,
        gci_fine_pct: 1.0,
        apparent_order: None,
        target_gci_pct: None,
    };
    assert!(render_gci_chart_svg(&bad, &opts).is_err());
    assert!(render_gci_chart_png(&bad, &opts).is_err());
}

#[test]
fn parametric_sweep_across_geometry_scalars_and_solid_presets_ranks_and_charts_cleanly() {
    // 1. Geometry scalar sweep: beam height h = 8, 12, 16 mm via [sweep.params] in CaseSpec TOML.
    let geom_toml = r#"
name = "beam_height_sweep"
geometry = '''
units("mm")
h = 10
beam = box(100, 10, h)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [6, 2, 2]
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -300.0]
[sweep]
max_points = 8
chart = true
[sweep.params]
"geom.h" = [8.0, 12.0, 16.0]
"#;
    let spec = CaseSpec::from_toml_str(geom_toml).expect("parse geometry sweep spec");
    let out_dir = std::env::temp_dir().join(format!(
        "forma_fea_sweep_geom_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&out_dir);

    let report = run_fea_sweep(
        &spec,
        &FeaSweepOptions {
            out_dir: Some(out_dir.clone()),
            target_sf_override: Some(1.5),
            ..FeaSweepOptions::default()
        },
    )
    .expect("run geometry scalar sweep");

    assert_eq!(report.total_points, 3);
    assert_eq!(report.succeeded_points, 3);
    assert_eq!(report.failed_points, 0);
    assert_eq!(
        report.param_targets.get("geom.h"),
        Some(&FeaSweepParamTarget::GeometryScalar)
    );

    // Physical monotonicity: taller beam => strictly heavier, stiffer (less disp), lower stress, higher SF.
    let p0 = &report.points[0];
    let p1 = &report.points[1];
    let p2 = &report.points[2];
    assert!(p0.mass_kg < p1.mass_kg && p1.mass_kg < p2.mass_kg);
    assert!(p0.max_disp_mm.expect("metric") > p1.max_disp_mm.expect("metric") && p1.max_disp_mm.expect("metric") > p2.max_disp_mm.expect("metric"));
    assert!(p0.max_vm_mpa.expect("metric") > p1.max_vm_mpa.expect("metric") && p1.max_vm_mpa.expect("metric") > p2.max_vm_mpa.expect("metric"));
    assert!(p0.min_sf.expect("metric") < p1.min_sf.expect("metric") && p1.min_sf.expect("metric") < p2.min_sf.expect("metric"));

    assert_eq!(report.rankings.stiffest, Some(2));
    assert_eq!(report.rankings.highest_sf, Some(2));
    assert_eq!(report.rankings.lowest_stress, Some(2));
    assert!(report.rankings.lightest_passing.is_some());

    // Markdown table, compact summary, JSON roundtrip, and auto-generated sweep.svg / sweep.png artifacts.
    let md = report.format_markdown_table();
    assert!(md.contains("geom.h") && md.contains("mass(kg)") && md.contains("max_vm(MPa)"));
    let compact = report.format_compact();
    assert!(compact.contains("SWEEP OK") && compact.contains("best:"));
    let json = report.to_json_pretty().expect("serialize sweep report");
    let roundtrip: forma_fea::sweep::FeaSweepReport =
        serde_json::from_str(&json).expect("deserialize sweep report");
    assert_eq!(roundtrip.points.len(), 3);

    assert!(out_dir.join("sweep.svg").is_file(), "expected sweep.svg artifact");
    assert!(out_dir.join("sweep.png").is_file(), "expected sweep.png artifact");
    assert!(out_dir.join("sweep_report.json").is_file(), "expected sweep_report.json artifact");
    let svg_disk = std::fs::read_to_string(out_dir.join("sweep.svg")).expect("read sweep.svg");
    assert!(svg_disk.starts_with("<svg") && !svg_disk.contains("NaN"));
    let png_disk = std::fs::read(out_dir.join("sweep.png")).expect("read sweep.png");
    let (sw, sh, _, _) = parse_png_ihdr(&png_disk);
    assert!(sw >= 400 && sh >= 300);
    let _ = std::fs::remove_dir_all(&out_dir);

    // 2. Solid Preset comparison sweep: al_6061_t6 vs steel_a36 vs petg_fdm.
    let preset_sweep = FeaSweepConfig::default()
        .with_text_param("material.preset", ["al_6061_t6", "steel_a36", "petg_fdm"]);
    let preset_report = run_fea_sweep(
        &spec,
        &FeaSweepOptions {
            sweep: Some(preset_sweep),
            target_sf_override: Some(1.5),
            ..FeaSweepOptions::default()
        },
    )
    .expect("run Solid Preset sweep");

    assert_eq!(preset_report.total_points, 3);
    assert_eq!(preset_report.succeeded_points, 3);
    assert_eq!(
        preset_report.param_targets.get("material.preset"),
        Some(&FeaSweepParamTarget::MaterialPreset)
    );
    // Steel (index 1, E=200 GPa) must be stiffest; PETG FDM (index 2) must carry FDM anisotropy & SF_z.
    assert_eq!(preset_report.rankings.stiffest, Some(1));
    let petg = &preset_report.points[2];
    assert!(petg.is_fdm);
    assert!(petg.min_sf_z.is_some(), "FDM sweep point must report SF_z");
    assert!(
        petg.min_sf.expect("metric") <= petg.min_sf_xy.expect("metric") + 1e-9
            && petg.min_sf.expect("metric") <= petg.min_sf_z.expect("metric") + 1e-9,
        "FDM governing SF must be min(SF_xy, SF_z)"
    );
    assert!(
        petg.warnings
            .iter()
            .any(|w| w.kind == DiagnosticKind::FdmAnisotropy),
        "FDM sweep point must propagate FdmAnisotropy warning"
    );
    // Aluminum (index 0) is lighter than Steel (index 1) and passes SF >= 1.5 under 300 N on 10x10mm beam -> check lightest_passing!
    assert_eq!(preset_report.rankings.lightest_passing, Some(0));

    // Render categorical sweep charts cleanly (both normal 2-panel and compact single-panel).
    let chart_opts = ChartOptions {
        title: "Solid Preset Trade-off".into(),
        width: 820,
        height: 520,
        ..ChartOptions::default()
    };
    let preset_svg = render_sweep_chart_svg(&preset_report, &chart_opts).expect("sweep SVG");
    assert!(preset_svg.contains("al_6061_t6") && preset_svg.contains("steel_a36") && preset_svg.contains("petg_fdm"));
    assert!(!preset_svg.contains("NaN"));
    let preset_png = render_sweep_chart_png(&preset_report, &chart_opts).expect("sweep PNG");
    let (pw, ph, _, _) = parse_png_ihdr(&preset_png);
    assert_eq!((pw, ph), (820, 520));

    let compact_opts = ChartOptions {
        title: "Compact Sweep".into(),
        width: 480,
        height: 280,
        ..ChartOptions::default()
    };
    let compact_svg = render_sweep_chart_svg(&preset_report, &compact_opts).expect("compact sweep SVG");
    assert!(compact_svg.starts_with("<svg") && !compact_svg.contains("NaN"));
    let compact_png = render_sweep_chart_png(&preset_report, &compact_opts).expect("compact sweep PNG");
    let (cw, ch, _, _) = parse_png_ihdr(&compact_png);
    assert_eq!((cw, ch), (480, 280));
}

#[test]
fn parametric_sweep_bc_loads_hooks_thermal_coolest_and_diagnostic_propagation() {
    // 1. Force magnitude sweep -> exact linear scaling + YieldExceeded & LargeStrain diagnostics on overload.
    let load_toml = r#"
name = "force_overload_sweep"
geometry = '''
units("mm")
beam = box(100, 10, 6)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "pla_fdm"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [6, 2, 2]
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -10.0]
"#;
    let load_spec = CaseSpec::from_toml_str(load_toml).expect("parse load sweep spec");
    let force_sweep = FeaSweepConfig::default()
        .with_numeric_param("bc.tip.force_z", [-10.0, -20.0, -250.0]);
    let load_report = run_fea_sweep(
        &load_spec,
        &FeaSweepOptions {
            sweep: Some(force_sweep),
            ..FeaSweepOptions::default()
        },
    )
    .expect("run force_z sweep");

    assert_eq!(load_report.succeeded_points, 3);
    assert_eq!(
        load_report.param_targets.get("bc.tip.force_z"),
        Some(&FeaSweepParamTarget::BoundaryCondition)
    );
    // Linear elasticity: doubling force from -10 N to -20 N doubles stress and deflection exactly.
    let d0 = load_report.points[0].max_disp_mm.expect("metric");
    let d1 = load_report.points[1].max_disp_mm.expect("metric");
    let s0 = load_report.points[0].max_vm_mpa.expect("metric");
    let s1 = load_report.points[1].max_vm_mpa.expect("metric");
    assert!(((d1 / d0) - 2.0).abs() < 1e-4, "expected 2x disp ratio, got {}", d1 / d0);
    assert!(((s1 / s0) - 2.0).abs() < 1e-4, "expected 2x stress ratio, got {}", s1 / s0);

    // Point #0 (-10 N): FDM anisotropy warning present, no YieldExceeded.
    assert!(
        load_report.points[0]
            .warnings
            .iter()
            .any(|w| w.kind == DiagnosticKind::FdmAnisotropy)
    );
    assert!(
        !load_report.points[0]
            .warnings
            .iter()
            .any(|w| w.kind == DiagnosticKind::YieldExceeded)
    );
    // Point #2 (-250 N on 6 mm PLA cantilever): must propagate YieldExceeded AND LargeStrain!
    assert!(
        load_report.points[2]
            .warnings
            .iter()
            .any(|w| w.kind == DiagnosticKind::YieldExceeded),
        "expected YieldExceeded on overloaded PLA cantilever, got {:?}",
        load_report.points[2].warnings
    );
    assert!(
        load_report.points[2]
            .warnings
            .iter()
            .any(|w| w.kind == DiagnosticKind::LargeStrain),
        "expected LargeStrain on overloaded PLA cantilever, got {:?}",
        load_report.points[2].warnings
    );

    // 2. Spatial Physics Hook parameter sweep (`hooks.ramp_p.p0`).
    let hook_toml = r#"
name = "hook_pressure_sweep"
geometry = '''
block = box(0.10, 0.04, 0.04)
  | tag("bot", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [3, 2, 2]
[bc.bot]
fixed = true
[[hooks]]
name = "ramp_p"
field = "pressure"
patch = "top"
expr = "p0 * (1.0 + 2.0 * x)"
params = { p0 = 1.0e6 }
"#;
    let hook_spec = CaseSpec::from_toml_str(hook_toml).expect("parse hook sweep spec");
    let hook_sweep = FeaSweepConfig::default()
        .with_numeric_param("hooks.ramp_p.p0", [1.0e6, 3.0e6]);
    let hook_report = run_fea_sweep(
        &hook_spec,
        &FeaSweepOptions {
            sweep: Some(hook_sweep),
            ..FeaSweepOptions::default()
        },
    )
    .expect("run Physics Hook sweep");
    assert_eq!(
        hook_report.param_targets.get("hooks.ramp_p.p0"),
        Some(&FeaSweepParamTarget::PhysicsHook)
    );
    let h_ratio =
        hook_report.points[1].max_disp_mm.expect("metric") / hook_report.points[0].max_disp_mm.expect("metric");
    assert!(
        (h_ratio - 3.0).abs() < 1e-4,
        "3x Physics Hook p0 must scale displacement by 3x, got {h_ratio}"
    );

    // 3. Thermal sweep across convection_h and thermal_conductivity -> verifies `coolest` ranking + thermal chart.
    let therm_toml = r#"
name = "heatsink_conv_sweep"
geometry = '''
b = box(0.08, 0.04, 0.04)
  | tag("heater", faces="min_x")
  | tag("sink", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [4, 2, 2]
[bc.heater]
q = 15000.0
[bc.sink]
h = 100.0
T_inf = 298.15
"#;
    let therm_spec = CaseSpec::from_toml_str(therm_toml).expect("parse thermal sweep spec");
    let therm_sweep = FeaSweepConfig::default()
        .with_numeric_param("bc.sink.convection_h", [50.0, 200.0, 800.0]);
    let therm_report = run_fea_sweep(
        &therm_spec,
        &FeaSweepOptions {
            sweep: Some(therm_sweep),
            ..FeaSweepOptions::default()
        },
    )
    .expect("run thermal convection sweep");
    assert!(therm_report.thermal_active && !therm_report.structural_active);
    assert_eq!(therm_report.succeeded_points, 3);
    // Higher convection_h => strictly cooler peak temperature!
    let t0 = therm_report.points[0].max_temp_c.expect("metric");
    let t1 = therm_report.points[1].max_temp_c.expect("metric");
    let t2 = therm_report.points[2].max_temp_c.expect("metric");
    assert!(t0 > t1 && t1 > t2, "expected T_max to drop with higher h: {t0}, {t1}, {t2}");
    assert_eq!(therm_report.rankings.coolest, Some(2));

    let t_svg = render_sweep_chart_svg(
        &therm_report,
        &ChartOptions {
            title: "Thermal Convection Sweep".into(),
            width: 720,
            height: 420,
            ..ChartOptions::default()
        },
    )
    .expect("render thermal sweep SVG");
    assert!(t_svg.contains("T_max") && !t_svg.contains("NaN"));
    let t_png = render_sweep_chart_png(
        &therm_report,
        &ChartOptions {
            title: "Thermal Convection Sweep".into(),
            width: 720,
            height: 420,
            ..ChartOptions::default()
        },
    )
    .expect("render thermal sweep PNG");
    let (tw, th, _, _) = parse_png_ihdr(&t_png);
    assert_eq!((tw, th), (720, 420));
}

#[test]
fn parametric_sweep_resilience_cartesian_grid_max_points_and_multiloadcase_viz() {
    // 1. Partial-failure resilience: point #0 has invalid negative thickness (-4 mm), points #1 & #2 succeed.
    let base_toml = r#"
name = "resilient_sweep"
geometry = '''
units("mm")
t = 10
beam = box(80, 10, t)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [4, 2, 2]
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -200.0]
"#;
    let spec = CaseSpec::from_toml_str(base_toml).expect("parse base spec");
    let resilient_cfg = FeaSweepConfig::default()
        .with_numeric_param("geom.t", [-4.0, 8.0, 12.0]);
    let report = run_fea_sweep(
        &spec,
        &FeaSweepOptions {
            sweep: Some(resilient_cfg),
            ..FeaSweepOptions::default()
        },
    )
    .expect("partial failure must not abort remaining sweep points");
    assert_eq!(report.total_points, 3);
    assert_eq!(report.succeeded_points, 2);
    assert_eq!(report.failed_points, 1);
    assert!(!report.points[0].succeeded && report.points[0].error.is_some());
    assert!(report.points[1].succeeded && report.points[2].succeeded);
    assert_eq!(report.rankings.stiffest, Some(2));
    assert!(report.format_markdown_table().contains("FAIL"));

    // Charting a sweep with a failed point must emit zero NaNs.
    let svg = render_sweep_chart_svg(&report, &ChartOptions::default())
        .expect("chart with partial failure must render cleanly");
    assert!(!svg.contains("NaN"));
    let png = render_sweep_chart_png(&report, &ChartOptions::default())
        .expect("PNG chart with partial failure must render cleanly");
    parse_png_ihdr(&png);

    // 2. 2D Cartesian product (2 x 2 = 4 points) + max_points cap guard.
    let grid_cfg = FeaSweepConfig::default()
        .with_numeric_param("geom.t", [8.0, 12.0])
        .with_text_param("material.preset", ["al_6061_t6", "steel_a36"]);
    let grid_report = run_fea_sweep(
        &spec,
        &FeaSweepOptions {
            sweep: Some(grid_cfg.clone()),
            ..FeaSweepOptions::default()
        },
    )
    .expect("run 2x2 Cartesian sweep");
    assert_eq!(grid_report.total_points, 4);
    assert_eq!(grid_report.succeeded_points, 4);

    // max_points cap guard (max_points = 3 < 4 points -> must fail fast with InvalidCaseSpec).
    let capped = run_fea_sweep(
        &spec,
        &FeaSweepOptions {
            sweep: Some(grid_cfg),
            max_points_override: Some(3),
            ..FeaSweepOptions::default()
        },
    );
    assert!(capped.is_err(), "exceeding max_points must error cleanly");

    // 3. Multi-Load Case visualization selection (`load_case: Some(...)`).
    let mlc_toml = r#"
name = "multi_lc_viz"
geometry = '''
units("mm")
beam = box(80, 10, 10)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [4, 2, 2]
[bc.root]
fixed = true
[load_case.light.bc.tip]
force = [0.0, 0.0, -100.0]
[load_case.heavy.bc.tip]
force = [0.0, 0.0, -500.0]
"#;
    let mlc_spec = CaseSpec::from_toml_str(mlc_toml).expect("parse multi-LC spec");
    let (mesh, _, res) = solve_case(&mlc_spec, None).expect("solve multi-LC");

    let light_hm = render_deformed_heatmap_png(
        &mesh,
        &res,
        &DeformedHeatmapOptions {
            size: 160,
            field: FeaFieldKind::VonMisesMpa,
            load_case: Some("light".into()),
            ..DeformedHeatmapOptions::default()
        },
    )
    .expect("render light LC heatmap");
    let heavy_hm = render_deformed_heatmap_png(
        &mesh,
        &res,
        &DeformedHeatmapOptions {
            size: 160,
            field: FeaFieldKind::VonMisesMpa,
            load_case: Some("heavy".into()),
            ..DeformedHeatmapOptions::default()
        },
    )
    .expect("render heavy LC heatmap");
    assert_eq!(light_hm.load_case, "light");
    assert_eq!(heavy_hm.load_case, "heavy");
    assert!(
        ((heavy_hm.field_max / light_hm.field_max) - 5.0).abs() < 1e-4,
        "heavy LC stress must be 5x light LC stress"
    );

    // 4. Thin-wall through-thickness warning propagation in sweep.
    let thin_toml = r#"
name = "thin_wall_sweep"
geometry = '''
units("mm")
t = 2.0
plate = box(60, 40, t)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.012
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -10.0]
"#;
    let thin_spec = CaseSpec::from_toml_str(thin_toml).expect("parse thin-wall spec");
    let thin_sweep = FeaSweepConfig::default().with_numeric_param("geom.t", [2.0, 3.0]);
    let thin_report = run_fea_sweep(
        &thin_spec,
        &FeaSweepOptions {
            sweep: Some(thin_sweep),
            ..FeaSweepOptions::default()
        },
    )
    .expect("run thin-wall sweep");
    assert_eq!(thin_report.succeeded_points, 2);
    assert!(
        thin_report.points[0]
            .warnings
            .iter()
            .any(|w| w.kind == DiagnosticKind::ThroughThickness),
        "expected ThroughThickness warning propagated on thin plate sweep point, got {:?}",
        thin_report.points[0].warnings
    );

    // SweepValue direct usage check
    let sv_num = SweepValue::from(42.0_f64);
    let sv_txt = SweepValue::from("steel_a36");
    assert_eq!(sv_num.as_f64(), Some(42.0));
    assert_eq!(sv_txt.as_str(), Some("steel_a36"));
}

#[test]
fn sweep_material_properties_and_all_element_kinds_viz_coverage() {
    // 1. Material Young's modulus sweep -> doubling E halves max_disp_mm exactly.
    let bar_toml = r#"
name = "modulus_sweep"
geometry = '''
bar = box(0.10, 0.02, 0.02)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "linear"
element = "c3d8"
divisions = [4, 2, 2]
[bc.root]
fixed = true
[bc.tip]
pressure = 10.0e6
"#;
    let spec = CaseSpec::from_toml_str(bar_toml).expect("parse c3d8 bar");
    let mod_sweep = FeaSweepConfig::default()
        .with_numeric_param("material.youngs_modulus", [100.0e9, 200.0e9]);
    let report = run_fea_sweep(
        &spec,
        &FeaSweepOptions {
            sweep: Some(mod_sweep),
            ..FeaSweepOptions::default()
        },
    )
    .expect("run Young's modulus sweep");
    assert_eq!(
        report.param_targets.get("material.youngs_modulus"),
        Some(&FeaSweepParamTarget::MaterialProperty)
    );
    let ratio = report.points[0].max_disp_mm.expect("metric") / report.points[1].max_disp_mm.expect("metric");
    assert!((ratio - 2.0).abs() < 1e-4, "2x E must halve displacement, got ratio {ratio}");

    // Verify C3D8 deformed heatmap + 2D slice work cleanly.
    let (c3d8_mesh, _, c3d8_res) = solve_case(&spec, None).expect("solve c3d8");
    let hm8 = render_deformed_heatmap_png(
        &c3d8_mesh,
        &c3d8_res,
        &DeformedHeatmapOptions {
            size: 160,
            field: FeaFieldKind::VonMisesMpa,
            view: "iso".into(),
            ..DeformedHeatmapOptions::default()
        },
    )
    .expect("render C3D8 iso heatmap");
    parse_png_ihdr(&hm8.png_bytes);
    let sl8 = sample_fea_slice(
        &c3d8_mesh,
        &c3d8_res,
        &FeaSliceOptions {
            plane: SlicePlane::Xy,
            field: FeaFieldKind::VonMisesMpa,
            grid_nx: 16,
            grid_ny: 8,
            ..FeaSliceOptions::default()
        },
    )
    .expect("sample C3D8 XY slice");
    assert!(sl8.covered_samples > 60);

    // 2. Material thermal conductivity sweep -> higher k produces cooler T_max.
    let k_toml = r#"
name = "k_sweep"
geometry = '''
b = box(0.08, 0.04, 0.04)
  | tag("hot", faces="min_x")
  | tag("cold", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "tet"
order = "linear"
element = "c3d4"
target_edge_length = 0.025
[bc.hot]
q = 20000.0
[bc.cold]
T = 300.0
"#;
    let k_spec = CaseSpec::from_toml_str(k_toml).expect("parse c3d4 thermal");
    let k_sweep = FeaSweepConfig::default()
        .with_numeric_param("material.thermal_conductivity", [50.0, 200.0]);
    let k_report = run_fea_sweep(
        &k_spec,
        &FeaSweepOptions {
            sweep: Some(k_sweep),
            ..FeaSweepOptions::default()
        },
    )
    .expect("run thermal_conductivity sweep");
    assert_eq!(k_report.rankings.coolest, Some(1));
    assert!(k_report.points[0].max_temp_c.expect("metric") > k_report.points[1].max_temp_c.expect("metric"));

    // Verify C3D4 deformed heatmap + 2D slice work cleanly.
    let (c3d4_mesh, _, c3d4_res) = solve_case(&k_spec, None).expect("solve c3d4");
    let hm4 = render_deformed_heatmap_png(
        &c3d4_mesh,
        &c3d4_res,
        &DeformedHeatmapOptions {
            size: 160,
            field: FeaFieldKind::TemperatureC,
            ..DeformedHeatmapOptions::default()
        },
    )
    .expect("render C3D4 temperature heatmap");
    parse_png_ihdr(&hm4.png_bytes);
    let sl4 = sample_fea_slice(
        &c3d4_mesh,
        &c3d4_res,
        &FeaSliceOptions {
            plane: SlicePlane::Xy,
            field: FeaFieldKind::TemperatureC,
            grid_nx: 16,
            grid_ny: 8,
            ..FeaSliceOptions::default()
        },
    )
    .expect("sample C3D4 XY slice");
    assert!(sl4.covered_samples > 60);
}
