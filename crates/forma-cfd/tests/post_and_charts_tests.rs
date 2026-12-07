use forma_cfd::charts::{
    render_comparison_png, render_comparison_svg, render_metric_comparison_png,
    render_metric_comparison_svg, render_residuals_png, render_residuals_svg, ChartOptions,
};
use forma_cfd::post::{
    compare_runs, compare_series, format_comparison_compact, parse_csv_table,
    parse_external_table_str, parse_fluent_out, parse_fluent_xy, parse_openfoam_table,
    ExternalSeries, FieldData, FieldQuantity, ResidualHistory, RunSummary,
};
use forma_cfd::slice::{
    render_field_slice_png, render_field_slice_svg, sample_field_slice, Colormap, SliceOptions,
};
use forma_cfd::{
    CellKind, ChartFormat, ChartKind, ChartSpec, MeshPatch, PatchKind, SlicePlane, VolumeMesh,
};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn run_summary_and_variant_comparison_compute_exact_deltas_and_compact_summary() {
    let mut history = ResidualHistory::new();
    history.push(1, 1.0, 4.2e-1, 1.1e-1, 9.0e-2, Some(2.5e-1));
    history.push(50, 3.2e-4, 1.5e-4, 8.0e-5, 7.5e-5, Some(6.0e-5));
    history.push(140, 4.1e-6, 3.2e-6, 1.9e-6, 2.1e-6, Some(1.8e-6));

    assert_eq!(history.len(), 3);
    assert!(!history.is_empty());
    assert!(history.converged_to(1e-5));
    assert!(!history.converged_to(1e-6));
    assert!((history.final_continuity().expect("continuity") - 4.1e-6).abs() < 1e-15);
    assert!((history.final_momentum().expect("momentum") - 3.2e-6).abs() < 1e-15);
    assert!((history.final_energy().expect("energy") - 1.8e-6).abs() < 1e-15);

    let field = FieldData {
        u: vec![0.0, 0.3, 0.6],
        v: vec![0.0, 0.4, 0.0],
        w: vec![0.0, 0.0, 0.8],
        p: vec![100.0, 50.0, 0.0],
        temp: Some(vec![300.0, 315.0, 330.0]),
    };
    field.validate_len(3).expect("valid 3-cell field");
    assert!(field.validate_len(4).is_err());

    let umag = field
        .scalar_values(FieldQuantity::from_name("|U|").expect("parse |U|"))
        .expect("umag");
    assert!((umag[0] - 0.0).abs() < 1e-12);
    assert!((umag[1] - 0.5).abs() < 1e-12);
    assert!((umag[2] - 1.0).abs() < 1e-12);

    let (t_min, t_max) = field
        .min_max(FieldQuantity::from_name("T").expect("parse T"))
        .expect("temp min/max");
    assert!((t_min - 300.0).abs() < 1e-12);
    assert!((t_max - 330.0).abs() < 1e-12);

    let baseline = RunSummary {
        case_name: "heated_duct".into(),
        label: "baseline".into(),
        solver: "screening_fvm".into(),
        converged: true,
        iterations: 140,
        n_cells: 2400,
        final_continuity_residual: 4.1e-6,
        final_momentum_residual: 3.2e-6,
        final_energy_residual: Some(1.8e-6),
        mass_flow_in_kg_s: 0.0500,
        mass_flow_out_kg_s: 0.04998,
        mass_imbalance_pct: 0.04,
        pressure_drop_pa: 20.0,
        max_velocity_m_s: 0.50,
        bulk_outlet_temp_k: Some(312.0),
        max_temp_k: Some(330.0),
        heat_input_w: Some(2500.0),
        heat_removed_w: Some(2492.0),
        energy_imbalance_pct: Some(0.32),
        reynolds_number: Some(850.0),
        warnings: vec![],
        extra_metrics: BTreeMap::from([("nusselt".into(), 4.36)]),
    };

    let variant = RunSummary {
        label: "variant".into(),
        iterations: 155,
        pressure_drop_pa: 22.5,
        max_velocity_m_s: 0.55,
        bulk_outlet_temp_k: Some(310.0),
        max_temp_k: Some(324.0),
        reynolds_number: Some(2650.0),
        warnings: vec!["Re=2650 > 2300: laminar limit exceeded".into()],
        extra_metrics: BTreeMap::from([("nusselt".into(), 5.20)]),
        ..baseline.clone()
    };

    let cmp = compare_runs(&baseline, &variant);
    assert_eq!(cmp.baseline_label, "baseline");
    assert_eq!(cmp.variant_label, "variant");
    assert!(cmp.baseline_converged && cmp.variant_converged);

    let dp = cmp
        .metric("pressure_drop_pa")
        .expect("pressure_drop_pa delta");
    assert!((dp.abs_delta - 2.5).abs() < 1e-12);
    assert!((dp.rel_delta_pct.expect("rel %") - 12.5).abs() < 1e-12);

    let tmax = cmp.metric("max_temp_k").expect("max_temp_k delta");
    assert!((tmax.abs_delta - (-6.0)).abs() < 1e-12);

    let nu = cmp.metric("nusselt").expect("extra metric delta");
    assert!((nu.abs_delta - 0.84).abs() < 1e-12);

    let single_compact = baseline.format_compact();
    assert!(single_compact.contains("heated_duct"));
    assert!(single_compact.contains("conv=yes"));
    assert!(single_compact.contains("dP=20"));
    assert!(single_compact.contains("m_err=0.04%"));
    assert!(single_compact.contains("Q_err=0.32%"));
    // Compact diagnostic stays concise (~100 tokens -> well under 600 chars)
    assert!(
        single_compact.len() < 400,
        "single compact summary too long ({} chars): {single_compact}",
        single_compact.len()
    );

    let pair_compact = format_comparison_compact(&baseline, &variant, &cmp);
    assert!(pair_compact.contains("variant"));
    assert!(pair_compact.contains("baseline"));
    assert!(pair_compact.contains("+12.5%"));
    assert!(pair_compact.contains("Re=2650 > 2300"));
    assert!(
        pair_compact.len() < 650,
        "comparison compact summary too long ({} chars): {pair_compact}",
        pair_compact.len()
    );

    let json = cmp.to_json_pretty().expect("serialize comparison json");
    let roundtrip: forma_cfd::post::VariantComparison =
        serde_json::from_str(&json).expect("deserialize comparison json");
    assert_eq!(roundtrip.baseline_label, cmp.baseline_label);
    assert_eq!(roundtrip.variant_label, cmp.variant_label);
    assert_eq!(roundtrip.metrics.len(), cmp.metrics.len());
    for (a, b) in roundtrip.metrics.iter().zip(&cmp.metrics) {
        assert_eq!(a.name, b.name);
        assert!((a.abs_delta - b.abs_delta).abs() < 1e-12);
    }
    assert_eq!(roundtrip.warnings, cmp.warnings);
}

#[test]
fn parse_fluent_out_monitor_and_residual_transcript() {
    // 1. Fluent report-file .out monitor format
    let monitor_out = r#"
"Pressure Drop Report"
"Iteration" "pressure-drop" "outlet-temp"
(title "Report File")
1 24.50 301.20
2 21.10 304.80
3 20.05 306.10
"#;
    let series = parse_fluent_out(monitor_out, "fluent_report").expect("parse fluent monitor .out");
    assert_eq!(series.source, "fluent_out");
    assert_eq!(series.len(), 3);
    assert_eq!(series.x_label, "Iteration");
    assert_eq!(series.y_label, "pressure-drop");
    assert!((series.x[2] - 3.0).abs() < 1e-12);
    assert!((series.y[2] - 20.05).abs() < 1e-12);
    let t_col = series.column("outlet-temp").expect("outlet-temp column");
    assert!((t_col[2] - 306.10).abs() < 1e-12);

    // 2. Fluent solver residual transcript (.out) with time/iter and status messages
    let transcript = r#"
  iter  continuity  x-velocity  y-velocity  z-velocity      energy     time/iter
     1  1.0000e+00  4.2000e-01  1.5000e-01  1.2000e-01  3.1000e-01  0:00:02   99
 Reversed flow on 2 faces (1.2% area) of pressure-outlet 5.
     2  2.8000e-01  1.1000e-01  4.2000e-02  3.8000e-02  8.5000e-02  0:00:01   98
     3  4.5000e-06  2.1000e-06  1.3000e-06  1.1000e-06  9.0000e-07  0:00:01   97
!   3 solution is converged
"#;
    let res_series =
        parse_fluent_out(transcript, "fluent_transcript").expect("parse fluent transcript");
    assert_eq!(res_series.len(), 3);
    let hist = res_series
        .to_residual_history()
        .expect("convert fluent transcript to ResidualHistory");
    assert_eq!(hist.iterations, vec![1, 2, 3]);
    assert!(hist.converged_to(1e-5));
    assert!((hist.final_continuity().expect("cont") - 4.5e-6).abs() < 1e-15);
    assert!((hist.final_momentum().expect("mom") - 2.1e-6).abs() < 1e-15);
    assert!((hist.final_energy().expect("energy") - 9.0e-7).abs() < 1e-15);
}

#[test]
fn parse_fluent_xy_multi_curve_and_compare_against_screening_profile() {
    let xy_data = r#"
(title "Axial Velocity Profile")
(labels "Radial Position (m)" "Velocity Magnitude (m/s)")

((xy/key/label "fluent-outlet")
0.000000e+00	0.000000e+00
2.500000e-03	1.500000e-01
5.000000e-03	2.000000e-01
7.500000e-03	1.500000e-01
1.000000e-02	0.000000e+00
)

((xy/key/label "fluent-inlet")
0.000000e+00	1.000000e-01
1.000000e-02	1.000000e-01
)
"#;
    let curves = parse_fluent_xy(xy_data).expect("parse fluent .xy");
    assert_eq!(curves.len(), 2);
    assert_eq!(curves[0].name, "fluent-outlet");
    assert_eq!(curves[0].x_label, "Radial Position (m)");
    assert_eq!(curves[0].y_label, "Velocity Magnitude (m/s)");
    assert_eq!(curves[0].len(), 5);
    assert!((curves[0].y[2] - 0.20).abs() < 1e-12);
    assert_eq!(curves[1].name, "fluent-inlet");

    // Screening solver profile evaluated on slightly shifted x-points (requires interpolation)
    let screening = ExternalSeries::new(
        "screening-outlet",
        "Radial Position (m)",
        "Velocity Magnitude (m/s)",
        vec![0.0, 0.0025, 0.005, 0.0075, 0.010],
        vec![0.0, 0.145, 0.196, 0.145, 0.0],
    )
    .expect("construct screening series");

    let delta = compare_series(&curves[0], &screening).expect("compare fluent vs screening");
    assert_eq!(delta.n_samples, 5);
    assert!((delta.max_abs_diff - 0.005).abs() < 1e-12);
    // RMSE = sqrt((0 + 0.005^2 + 0.004^2 + 0.005^2 + 0) / 5) = sqrt(0.000066 / 5)
    let expected_rmse = (0.000066_f64 / 5.0).sqrt();
    assert!((delta.rmse - expected_rmse).abs() < 1e-12);
    assert!(delta.rel_l2_pct.expect("rel_l2") < 4.0);
    assert!(delta.mean_signed_diff < 0.0);
}

#[test]
fn parse_csv_and_openfoam_postprocessing_tables() {
    // Fluent/OpenFOAM CSV with comments and quoted headers
    let csv = r#"
# Exported from Fluent
"x-coordinate","velocity-magnitude","static-pressure"
0.00, 0.10, 50.0
0.05, 0.22, 35.0
0.10, 0.20, 20.0
"#;
    let csv_series = parse_csv_table(csv, "centerline").expect("parse csv");
    assert_eq!(csv_series.len(), 3);
    assert_eq!(csv_series.x_label, "x-coordinate");
    assert_eq!(csv_series.y_label, "velocity-magnitude");
    let p_view = csv_series
        .select_y("static-pressure")
        .expect("select static-pressure");
    assert!((p_view.y[0] - 50.0).abs() < 1e-12);
    assert!((p_view.y[2] - 20.0).abs() < 1e-12);

    // OpenFOAM postProcessing/residuals/0/residuals.dat (with N/A on first step for T)
    let of_residuals = r#"
# Residuals
# Time        	Ux_initial    	Ux_final      	Uy_final      	Uz_final      	p_final       	T_final
1             	1.000000e+00  	2.000000e-01  	1.500000e-01  	1.200000e-01  	3.500000e-01  	N/A
2             	2.000000e-01  	4.000000e-02  	3.000000e-02  	2.500000e-02  	8.000000e-02  	5.000000e-02
3             	4.000000e-02  	3.000000e-06  	2.000000e-06  	1.000000e-06  	4.000000e-06  	2.500000e-06
"#;
    let of_series = parse_openfoam_table(of_residuals, "of_res").expect("parse openfoam residuals");
    assert_eq!(of_series.len(), 3);
    let hist = of_series
        .to_residual_history()
        .expect("convert openfoam residuals to ResidualHistory");
    assert!(hist.converged_to(1e-5));
    assert!((hist.final_continuity().expect("p_final") - 4.0e-6).abs() < 1e-15);
    assert!((hist.final_energy().expect("T_final") - 2.5e-6).abs() < 1e-15);

    // OpenFOAM postProcessing vector table with (vx vy vz) tuples
    let of_probe = r#"
# Probe 0 (0.05 0 0)
# Time          U
0.1             (0.30 0.40 0.00)
0.2             (0.60 0.80 0.00)
"#;
    let probe_series = parse_openfoam_table(of_probe, "of_probe").expect("parse openfoam vectors");
    assert_eq!(probe_series.len(), 2);
    let u_mag = probe_series.column("U_mag").expect("flattened U_mag");
    assert!((u_mag[0] - 0.5).abs() < 1e-12);
    assert!((u_mag[1] - 1.0).abs() < 1e-12);

    // Auto-detection dispatcher
    let auto_csv = parse_external_table_str(csv, "auto", Some("csv")).expect("auto csv");
    assert_eq!(auto_csv.len(), 1);
    assert_eq!(auto_csv[0].len(), 3);

    // Malformed / empty inputs return clean PostProcess errors
    assert!(parse_fluent_out("# only comments\n", "empty").is_err());
    assert!(parse_fluent_xy("no curves here").is_err());
    assert!(parse_csv_table("a,b\nnot,numbers\n", "bad").is_err());
    assert!(parse_openfoam_table("# header only\n", "empty_of").is_err());
}

// ---------- Independent PNG CRC32 + RFC 1950/1951 Inflate Verifier ----------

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

fn adler32_check(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    fn read_bits(&mut self, n: u8) -> u32 {
        let mut val = 0u32;
        for i in 0..n {
            let b = (self.data[self.byte_pos] >> self.bit_pos) & 1;
            val |= (b as u32) << i;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
        }
        val
    }

    fn align_byte(&mut self) {
        if self.bit_pos > 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    fn read_u16_le(&mut self) -> u16 {
        self.align_byte();
        let lo = self.data[self.byte_pos] as u16;
        let hi = self.data[self.byte_pos + 1] as u16;
        self.byte_pos += 2;
        lo | (hi << 8)
    }

    fn read_fixed_lit(&mut self) -> u16 {
        // RFC 1951 fixed Huffman codes read MSB-first from the LSB-first bit stream.
        let mut code = 0u32;
        for len in 1..=9u8 {
            code = (code << 1) | self.read_bits(1);
            if len == 7 && code <= 0b001_0111 {
                return (256 + code) as u16;
            }
            if len == 8 {
                if (0b0011_0000..=0b1011_1111).contains(&code) {
                    return (code - 0b0011_0000) as u16;
                }
                if (0b1100_0000..=0b1100_0111).contains(&code) {
                    return (280 + (code - 0b1100_0000)) as u16;
                }
            }
            if len == 9 && (0b1_1001_0000..=0b1_1111_1111).contains(&code) {
                return (144 + (code - 0b1_1001_0000)) as u16;
            }
        }
        panic!("invalid fixed Huffman literal code");
    }

    fn read_fixed_dist(&mut self) -> u16 {
        let mut code = 0u16;
        for _ in 0..5 {
            code = (code << 1) | (self.read_bits(1) as u16);
        }
        code
    }
}

fn inflate_zlib(zlib: &[u8]) -> Vec<u8> {
    assert!(zlib.len() >= 6, "zlib stream too short");
    let cmf = zlib[0] as u16;
    let flg = zlib[1] as u16;
    assert_eq!((cmf << 8 | flg) % 31, 0, "invalid zlib header checksum");
    assert_eq!(cmf & 0x0F, 8, "zlib compression method must be deflate (8)");

    let mut br = BitReader::new(&zlib[2..zlib.len() - 4]);
    let mut out = Vec::new();
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
        115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
        1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
        12, 13, 13,
    ];

    loop {
        let bfinal = br.read_bits(1);
        let btype = br.read_bits(2);
        match btype {
            0 => {
                let len = br.read_u16_le() as usize;
                let nlen = br.read_u16_le();
                assert_eq!(len as u16, !nlen, "corrupt stored deflate block");
                out.extend_from_slice(&br.data[br.byte_pos..br.byte_pos + len]);
                br.byte_pos += len;
            }
            1 => loop {
                let sym = br.read_fixed_lit();
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = (sym - 257) as usize;
                    let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li]) as usize;
                    let di = br.read_fixed_dist() as usize;
                    let dist = DIST_BASE[di] + br.read_bits(DIST_EXTRA[di]) as usize;
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            },
            other => panic!("unsupported deflate block type {other} in test verifier"),
        }
        if bfinal == 1 {
            break;
        }
    }

    let expected_adler = u32::from_be_bytes([
        zlib[zlib.len() - 4],
        zlib[zlib.len() - 3],
        zlib[zlib.len() - 2],
        zlib[zlib.len() - 1],
    ]);
    assert_eq!(adler32_check(&out), expected_adler, "Adler-32 mismatch");
    out
}

/// Decode and strictly validate PNG signature, chunk CRCs, IHDR, zlib stream, and RGBA pixels.
fn decode_and_verify_png(png: &[u8]) -> (u32, u32, Vec<[u8; 4]>) {
    assert!(png.len() >= 33, "PNG too short: {} bytes", png.len());
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");

    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    let mut saw_ihdr = false;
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
        assert_eq!(
            png_crc32(tag, data),
            crc,
            "PNG chunk CRC32 mismatch on {:?}",
            std::str::from_utf8(tag)
        );
        pos += 12 + len;

        match tag {
            b"IHDR" => {
                assert_eq!(len, 13);
                width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                assert_eq!(data[8], 8, "expected 8-bit PNG");
                color_type = data[9];
                assert!(color_type == 6 || color_type == 2, "unexpected color type {color_type}");
                saw_ihdr = true;
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }
    assert!(saw_ihdr, "missing IHDR");
    assert!(saw_iend, "missing IEND");

    let bpp = if color_type == 6 { 4usize } else { 3usize };
    let stride = 1 + (width as usize) * bpp;
    let raw = inflate_zlib(&idat);
    assert_eq!(raw.len(), (height as usize) * stride, "inflated scanline size mismatch");

    let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
    for y in 0..(height as usize) {
        let row = &raw[y * stride..(y + 1) * stride];
        let filter = row[0];
        let mut recon = vec![0u8; (width as usize) * bpp];
        match filter {
            0 => recon.copy_from_slice(&row[1..]),
            1 => {
                for i in 0..recon.len() {
                    let left = if i >= bpp { recon[i - bpp] } else { 0 };
                    recon[i] = row[1 + i].wrapping_add(left);
                }
            }
            other => panic!("unexpected PNG filter {other}"),
        }
        for x in 0..(width as usize) {
            let off = x * bpp;
            if bpp == 4 {
                pixels.push([recon[off], recon[off + 1], recon[off + 2], recon[off + 3]]);
            } else {
                pixels.push([recon[off], recon[off + 1], recon[off + 2], 255]);
            }
        }
    }
    (width, height, pixels)
}

fn assert_valid_svg(svg: &str, expected_w: usize, expected_h: usize) {
    assert!(
        svg.trim_start().starts_with("<svg ") || svg.trim_start().starts_with("<?xml"),
        "SVG must start with <svg or <?xml"
    );
    assert!(
        svg.contains("xmlns=\"http://www.w3.org/2000/svg\""),
        "SVG missing xmlns"
    );
    assert!(
        svg.contains(&format!("viewBox=\"0 0 {expected_w} {expected_h}\"")),
        "SVG missing viewBox 0 0 {expected_w} {expected_h}"
    );
    assert!(svg.trim_end().ends_with("</svg>"), "SVG must end with </svg>");
    assert!(
        !svg.contains("NaN") && !svg.contains("inf"),
        "SVG contains non-finite coordinates"
    );
}

#[test]
fn render_residuals_svg_and_png_with_log10_axes_and_tolerance() {
    let mut history = ResidualHistory::new();
    for iter in 1..=30 {
        let f = 10.0_f64.powf(-(iter as f64) * 0.2);
        history.push(
            iter,
            f,
            (f * 0.6).max(0.0),
            f * 0.3,
            f * 0.25,
            Some(f * 0.15),
        );
    }
    // Also exercise clamping of exact 0.0 residual without NaN
    history.push(31, 0.0, 1e-7, 1e-7, 1e-7, Some(1e-8));

    let opts = ChartOptions {
        title: "Residual Convergence <Pipe & Heater>".into(),
        width: 640,
        height: 400,
        tolerance_line: Some(1e-5),
        ..ChartOptions::default()
    };

    let svg = render_residuals_svg(&history, &opts).expect("render residuals svg");
    assert_valid_svg(&svg, 640, 400);
    // XML escaping check
    assert!(svg.contains("Residual Convergence &lt;Pipe &amp; Heater&gt;"));
    assert!(svg.contains("continuity"));
    assert!(svg.contains("energy"));
    assert!(svg.contains("<polyline"));

    let png = render_residuals_png(&history, &opts).expect("render residuals png");
    let (w, h, pixels) = decode_and_verify_png(&png);
    assert_eq!((w, h), (640, 400));
    let distinct_colors: BTreeSet<[u8; 4]> = pixels.iter().copied().collect();
    assert!(
        distinct_colors.len() >= 6,
        "residual PNG must contain background, grid, axes, text, and distinct curve colors (got {})",
        distinct_colors.len()
    );

    // Reject empty history and invalid tiny dimensions
    assert!(render_residuals_svg(&ResidualHistory::new(), &opts).is_err());
    let tiny = ChartOptions {
        width: 32,
        height: 32,
        ..opts
    };
    assert!(render_residuals_png(&history, &tiny).is_err());
}

#[test]
fn render_dual_variant_profile_and_metric_comparison_svg_and_png() {
    let baseline = ExternalSeries::new(
        "baseline",
        "Radial Position (m)",
        "Velocity |U| (m/s)",
        vec![0.0, 0.0025, 0.005, 0.0075, 0.010],
        vec![0.0, 0.15, 0.20, 0.15, 0.0],
    )
    .expect("baseline series");
    let variant = ExternalSeries::new(
        "variant",
        "Radial Position (m)",
        "Velocity |U| (m/s)",
        vec![0.0, 0.0025, 0.005, 0.0075, 0.010],
        vec![0.0, 0.18, 0.24, 0.18, 0.0],
    )
    .expect("variant series");

    let opts = ChartOptions {
        title: "Outlet Velocity Profile: Baseline vs Variant".into(),
        width: 640,
        height: 400,
        ..ChartOptions::default()
    };

    let svg = render_comparison_svg(&baseline, &variant, &opts).expect("render comparison svg");
    assert_valid_svg(&svg, 640, 400);
    assert!(svg.contains("baseline"));
    assert!(svg.contains("variant"));
    assert!(svg.contains("Radial Position (m)"));

    let png = render_comparison_png(&baseline, &variant, &opts).expect("render comparison png");
    let (w, h, pixels) = decode_and_verify_png(&png);
    assert_eq!((w, h), (640, 400));
    let distinct: BTreeSet<[u8; 4]> = pixels.iter().copied().collect();
    assert!(distinct.len() >= 5, "comparison PNG must render curves & annotations");

    // Metric bar chart comparison
    let run_a = RunSummary {
        case_name: "duct".into(),
        label: "baseline".into(),
        solver: "screening_fvm".into(),
        converged: true,
        iterations: 100,
        n_cells: 500,
        final_continuity_residual: 1e-6,
        final_momentum_residual: 1e-6,
        final_energy_residual: Some(1e-6),
        mass_flow_in_kg_s: 0.1,
        mass_flow_out_kg_s: 0.1,
        mass_imbalance_pct: 0.01,
        pressure_drop_pa: 20.0,
        max_velocity_m_s: 0.20,
        bulk_outlet_temp_k: Some(310.0),
        max_temp_k: Some(325.0),
        heat_input_w: Some(500.0),
        heat_removed_w: Some(499.0),
        energy_imbalance_pct: Some(0.2),
        reynolds_number: Some(400.0),
        warnings: vec![],
        extra_metrics: BTreeMap::new(),
    };
    let run_b = RunSummary {
        label: "variant".into(),
        pressure_drop_pa: 26.0,
        max_velocity_m_s: 0.24,
        bulk_outlet_temp_k: Some(308.0),
        max_temp_k: Some(319.0),
        ..run_a.clone()
    };
    let cmp = compare_runs(&run_a, &run_b);

    let bar_svg = render_metric_comparison_svg(&cmp, &opts).expect("render metric comparison svg");
    assert_valid_svg(&bar_svg, 640, 400);
    assert!(bar_svg.contains("+30.0%"));

    let bar_png = render_metric_comparison_png(&cmp, &opts).expect("render metric comparison png");
    let (bw, bh, bar_pixels) = decode_and_verify_png(&bar_png);
    assert_eq!((bw, bh), (640, 400));
    let bar_distinct: BTreeSet<[u8; 4]> = bar_pixels.iter().copied().collect();
    assert!(bar_distinct.len() >= 5, "metric comparison PNG must render bars & legend");
}

// ---------- Helper: Build Validated Structured Hex VolumeMesh for Slice Tests ----------

fn make_hex_subset_mesh(
    nx: usize,
    ny: usize,
    nz: usize,
    lx: f64,
    ly: f64,
    lz: f64,
    keep_cell: impl Fn(usize, usize, usize) -> bool,
) -> VolumeMesh {
    let mut points = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    let pt_idx = |ix: usize, iy: usize, iz: usize| -> usize {
        (iz * (ny + 1) + iy) * (nx + 1) + ix
    };
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                points.push([
                    lx * (ix as f64) / (nx as f64),
                    ly * (iy as f64) / (ny as f64),
                    lz * (iz as f64) / (nz as f64),
                ]);
            }
        }
    }

    let mut cell_id = vec![vec![vec![None::<usize>; nx]; ny]; nz];
    let mut n_cells = 0usize;
    for (iz, plane) in cell_id.iter_mut().enumerate() {
        for (iy, row) in plane.iter_mut().enumerate() {
            for (ix, slot) in row.iter_mut().enumerate() {
                if keep_cell(ix, iy, iz) {
                    *slot = Some(n_cells);
                    n_cells += 1;
                }
            }
        }
    }

    let mut int_faces: Vec<(Vec<usize>, usize, usize)> = Vec::new();
    let mut inlet_faces: Vec<(Vec<usize>, usize)> = Vec::new();
    let mut outlet_faces: Vec<(Vec<usize>, usize)> = Vec::new();
    let mut wall_faces: Vec<(Vec<usize>, usize)> = Vec::new();

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let Some(c) = cell_id[iz][iy][ix] else {
                    continue;
                };
                let p000 = pt_idx(ix, iy, iz);
                let p100 = pt_idx(ix + 1, iy, iz);
                let p110 = pt_idx(ix + 1, iy + 1, iz);
                let p010 = pt_idx(ix, iy + 1, iz);
                let p001 = pt_idx(ix, iy, iz + 1);
                let p101 = pt_idx(ix + 1, iy, iz + 1);
                let p111 = pt_idx(ix + 1, iy + 1, iz + 1);
                let p011 = pt_idx(ix, iy + 1, iz + 1);

                // +X face
                let fx_pos = vec![p100, p110, p111, p101];
                if ix + 1 < nx {
                    if let Some(nb) = cell_id[iz][iy][ix + 1] {
                        int_faces.push((fx_pos, c, nb));
                    } else {
                        wall_faces.push((fx_pos, c));
                    }
                } else {
                    outlet_faces.push((fx_pos, c));
                }

                // -X face (boundary only; internal handled by ix-1's +X)
                let fx_neg = vec![p000, p001, p011, p010];
                if ix == 0 {
                    inlet_faces.push((fx_neg, c));
                } else if cell_id[iz][iy][ix - 1].is_none() {
                    wall_faces.push((fx_neg, c));
                }

                // +Y face
                let fy_pos = vec![p010, p011, p111, p110];
                if iy + 1 < ny {
                    if let Some(nb) = cell_id[iz][iy + 1][ix] {
                        int_faces.push((fy_pos, c, nb));
                    } else {
                        wall_faces.push((fy_pos, c));
                    }
                } else {
                    wall_faces.push((fy_pos, c));
                }

                // -Y face
                let fy_neg = vec![p000, p100, p101, p001];
                if iy == 0 || cell_id[iz][iy - 1][ix].is_none() {
                    wall_faces.push((fy_neg, c));
                }

                // +Z face
                let fz_pos = vec![p001, p101, p111, p011];
                if iz + 1 < nz {
                    if let Some(nb) = cell_id[iz + 1][iy][ix] {
                        int_faces.push((fz_pos, c, nb));
                    } else {
                        wall_faces.push((fz_pos, c));
                    }
                } else {
                    wall_faces.push((fz_pos, c));
                }

                // -Z face
                let fz_neg = vec![p000, p010, p110, p100];
                if iz == 0 || cell_id[iz - 1][iy][ix].is_none() {
                    wall_faces.push((fz_neg, c));
                }
            }
        }
    }

    let mut faces = Vec::new();
    let mut owner = Vec::new();
    let mut neighbour = Vec::new();

    for (f, oc, nc) in int_faces {
        assert!(oc < nc);
        faces.push(f);
        owner.push(oc);
        neighbour.push(nc);
    }

    let mut patches = Vec::new();
    for (name, kind, list) in [
        ("inlet", PatchKind::Inlet, inlet_faces),
        ("outlet", PatchKind::Outlet, outlet_faces),
        ("wall", PatchKind::Wall, wall_faces),
    ] {
        let start = faces.len();
        let count = list.len();
        for (f, oc) in list {
            faces.push(f);
            owner.push(oc);
        }
        if count > 0 {
            patches.push(MeshPatch {
                name: name.into(),
                kind,
                start_face: start,
                n_faces: count,
                area: 0.0,
            });
        }
    }

    VolumeMesh::from_topology_validated(
        points,
        faces,
        owner,
        neighbour,
        n_cells,
        vec![CellKind::Hex; n_cells],
        patches,
    )
    .expect("construct validated hex mesh")
}

#[test]
fn field_slice_samples_xy_xz_yz_gradients_and_renders_valid_svg_and_png() {
    let lx = 0.6;
    let ly = 0.2;
    let lz = 0.2;
    let mesh = make_hex_subset_mesh(6, 5, 4, lx, ly, lz, |_, _, _| true);
    let n = mesh.n_cells;

    let mut u = vec![0.0; n];
    let v = vec![0.0; n];
    let w = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut temp = vec![0.0; n];

    for c in 0..n {
        let [x, y, z] = mesh.cell_centroids[c];
        let yn = (y - 0.5 * ly) / (0.5 * ly);
        let zn = (z - 0.5 * lz) / (0.5 * lz);
        u[c] = (0.8 * (1.0 - yn * yn) * (1.0 - zn * zn)).max(0.0);
        p[c] = 100.0 - 40.0 * (x / lx);
        // Hot bottom wall (y = 0 -> 360 K) vs cool top wall (y = ly -> 300 K)
        temp[c] = 360.0 - 60.0 * (y / ly);
    }

    let field = FieldData {
        u,
        v,
        w,
        p,
        temp: Some(temp),
    };

    // 1. XY midplane Temperature slice: hot bottom vs cool top
    let xy_opts = SliceOptions {
        plane: SlicePlane::Xy,
        offset: Some(0.5 * lz),
        quantity: FieldQuantity::Temperature,
        width: 560,
        height: 360,
        colormap: Colormap::Turbo,
        ..SliceOptions::default()
    };
    let xy_grid = sample_field_slice(&mesh, &field, &xy_opts).expect("sample XY temp slice");
    assert!(xy_grid.covered_samples > 0);
    assert!(xy_grid.max_value > xy_grid.min_value + 30.0);
    let bottom_row_avg: f64 = (0..xy_grid.nx)
        .filter_map(|ix| xy_grid.values[ix])
        .sum::<f64>()
        / (xy_grid.nx as f64);
    let top_row_avg: f64 = (0..xy_grid.nx)
        .filter_map(|ix| xy_grid.values[(xy_grid.ny - 1) * xy_grid.nx + ix])
        .sum::<f64>()
        / (xy_grid.nx as f64);
    assert!(
        bottom_row_avg > top_row_avg + 30.0,
        "bottom wall ({bottom_row_avg:.1} K) must be hotter than top bulk ({top_row_avg:.1} K)"
    );

    let xy_svg = render_field_slice_svg(&mesh, &field, &xy_opts).expect("render XY slice svg");
    assert_valid_svg(&xy_svg, 560, 360);
    assert!(xy_svg.contains("linearGradient"));
    assert!(xy_svg.contains("T (K)"));

    let xy_png = render_field_slice_png(&mesh, &field, &xy_opts).expect("render XY slice png");
    let (pw, ph, pixels) = decode_and_verify_png(&xy_png);
    assert_eq!((pw, ph), (560, 360));
    let distinct: BTreeSet<[u8; 4]> = pixels.iter().copied().collect();
    assert!(
        distinct.len() >= 20,
        "heatmap PNG must reflect smooth false-color gradient (got {} colors)",
        distinct.len()
    );
    // Verify spatial gradient directly in decoded PNG pixels: top of plot (y ~ 125, cool 300 K)
    // vs bottom of plot (y ~ 235, hot 360 K) at plot center x = 258 have clearly different RGB colors.
    let top_px = pixels[140 * (pw as usize) + 258];
    let bot_px = pixels[220 * (pw as usize) + 258];
    let rgb_diff = (top_px[0] as i32 - bot_px[0] as i32).abs()
        + (top_px[1] as i32 - bot_px[1] as i32).abs()
        + (top_px[2] as i32 - bot_px[2] as i32).abs();
    assert!(
        rgb_diff >= 80,
        "decoded PNG must show visible spatial gradient between cool top ({top_px:?}) and hot bottom ({bot_px:?})"
    );

    // 2. YZ midplane Velocity Magnitude slice: high centerline vs low wall/corner velocity
    let yz_opts = SliceOptions {
        plane: SlicePlane::Yz,
        offset: Some(0.5 * lx),
        quantity: FieldQuantity::VelocityMagnitude,
        width: 480,
        height: 400,
        colormap: Colormap::Viridis,
        ..SliceOptions::default()
    };
    let yz_grid = sample_field_slice(&mesh, &field, &yz_opts).expect("sample YZ |U| slice");
    let center_u = yz_grid.values[(yz_grid.ny / 2) * yz_grid.nx + (yz_grid.nx / 2)]
        .expect("centerline sample present");
    let corner_u = yz_grid.values[0].expect("corner sample present");
    assert!(
        center_u > 2.0 * corner_u,
        "centerline |U| ({center_u:.3}) must exceed wall/corner |U| ({corner_u:.3})"
    );
    let yz_png = render_field_slice_png(&mesh, &field, &yz_opts).expect("render YZ slice png");
    let (yw, yh, _) = decode_and_verify_png(&yz_png);
    assert_eq!((yw, yh), (480, 400));

    // 3. XZ midplane Pressure slice: inlet pressure > outlet pressure
    let xz_opts = SliceOptions {
        plane: SlicePlane::Xz,
        offset: None, // defaults to midpoint
        quantity: FieldQuantity::Pressure,
        width: 520,
        height: 360,
        ..SliceOptions::default()
    };
    let xz_grid = sample_field_slice(&mesh, &field, &xz_opts).expect("sample XZ pressure slice");
    let inlet_p = xz_grid.values[(xz_grid.ny / 2) * xz_grid.nx].expect("inlet sample");
    let outlet_p =
        xz_grid.values[(xz_grid.ny / 2) * xz_grid.nx + (xz_grid.nx - 1)].expect("outlet sample");
    assert!(
        inlet_p > outlet_p + 20.0,
        "inlet pressure ({inlet_p:.1} Pa) must exceed outlet pressure ({outlet_p:.1} Pa)"
    );
    let xz_svg = render_field_slice_svg(&mesh, &field, &xz_opts).expect("render XZ slice svg");
    assert_valid_svg(&xz_svg, 520, 360);

    // 4. CaseSpec ChartSpec conversion helper & error handling
    let chart_spec = ChartSpec {
        kind: ChartKind::Slice,
        name: "midplane_temp".into(),
        format: ChartFormat::Both,
        field: Some("T".into()),
        plane: Some(SlicePlane::Xy),
        offset: Some(0.1),
        width: 500,
        height: 320,
    };
    let from_spec = SliceOptions::from_chart_spec(&chart_spec).expect("slice options from spec");
    assert_eq!(from_spec.plane, SlicePlane::Xy);
    assert_eq!(from_spec.quantity, FieldQuantity::Temperature);
    assert_eq!(from_spec.width, 500);

    // Out-of-bounds offset fails cleanly
    let oob = SliceOptions {
        offset: Some(999.0),
        ..xy_opts.clone()
    };
    assert!(sample_field_slice(&mesh, &field, &oob).is_err());

    // Constant field renders cleanly without NaN
    let const_field = FieldData::zeros(n, true);
    let const_svg =
        render_field_slice_svg(&mesh, &const_field, &xy_opts).expect("constant field svg");
    assert_valid_svg(&const_svg, 560, 360);
    let const_png =
        render_field_slice_png(&mesh, &const_field, &xy_opts).expect("constant field png");
    let _ = decode_and_verify_png(&const_png);

    // Isothermal field queried for Temperature fails cleanly
    let iso_field = FieldData::zeros(n, false);
    assert!(sample_field_slice(&mesh, &iso_field, &xy_opts).is_err());
}

#[test]
fn field_slice_preserves_empty_background_outside_non_rectangular_geometry() {
    // L-shaped 3-cell mesh in [0, 2] x [0, 2] x [0, 1] missing top-right quadrant (ix=1, iy=1)
    let mesh = make_hex_subset_mesh(2, 2, 1, 2.0, 2.0, 1.0, |ix, iy, _| !(ix == 1 && iy == 1));
    assert_eq!(mesh.n_cells, 3);

    let field = FieldData {
        u: vec![0.2, 0.8, 0.5],
        v: vec![0.0; 3],
        w: vec![0.0; 3],
        p: vec![50.0, 10.0, 30.0],
        temp: Some(vec![300.0, 360.0, 330.0]),
    };

    let opts = SliceOptions {
        plane: SlicePlane::Xy,
        offset: Some(0.5),
        quantity: FieldQuantity::Temperature,
        width: 480,
        height: 400,
        grid_nx: 40,
        grid_ny: 40,
        smooth: false,
        ..SliceOptions::default()
    };

    let grid = sample_field_slice(&mesh, &field, &opts).expect("sample L-shaped XY slice");
    // Top-right sample (ix=35, iy=35 -> u ~ 1.75, v ~ 1.75) lies outside the L-shaped geometry
    assert!(
        grid.values[35 * grid.nx + 35].is_none(),
        "empty quadrant outside L-shaped geometry must remain None"
    );
    // Bottom-left, bottom-right, top-left samples lie inside the 3 cells
    let bl = grid.values[5 * grid.nx + 5].expect("bottom-left inside");
    let br = grid.values[5 * grid.nx + 35].expect("bottom-right inside");
    let tl = grid.values[35 * grid.nx + 5].expect("top-left inside");
    assert!((bl - 300.0).abs() < 1e-9);
    assert!((br - 360.0).abs() < 1e-9);
    assert!((tl - 330.0).abs() < 1e-9);
    // Covered samples should be roughly 3/4 of 1600 (~1200)
    assert!(
        (1100..=1300).contains(&grid.covered_samples),
        "expected ~75% coverage for L-shape, got {} / {}",
        grid.covered_samples,
        grid.nx * grid.ny
    );

    let svg = render_field_slice_svg(&mesh, &field, &opts).expect("render L-shaped svg");
    assert_valid_svg(&svg, 480, 400);
    let png = render_field_slice_png(&mesh, &field, &opts).expect("render L-shaped png");
    let (w, h, pixels) = decode_and_verify_png(&png);
    assert_eq!((w, h), (480, 400));
    let distinct: BTreeSet<[u8; 4]> = pixels.iter().copied().collect();
    assert!(distinct.len() >= 6);
    // Verify top-right quadrant inside the L-shape plot box stays clean empty-domain background
    // ([241, 245, 249, 255]) while bottom-left quadrant renders false-color Viridis fill.
    let empty_quad_px = pixels[100 * (w as usize) + 280];
    let filled_quad_px = pixels[280 * (w as usize) + 140];
    assert_eq!(
        empty_quad_px,
        [241, 245, 249, 255],
        "empty quadrant outside L-shape must preserve neutral background"
    );
    assert_ne!(
        filled_quad_px,
        [241, 245, 249, 255],
        "occupied quadrant inside L-shape must render false-color fill"
    );
}

#[test]
fn unstructured_tetrahedral_mesh_slice_and_png_encoder_validation() {
    // Build a validated 2-tetrahedron mesh sharing the diagonal face (0,1,2) in [0,1]^3.
    // Tet 0: (0,0,0), (1,0,0), (0,1,0), (0,0,1)
    // Tet 1: (1,1,1) mirrored across (1,0,0)-(0,1,0)-(0,0,1)
    let points = vec![
        [0.0, 0.0, 0.0], // 0
        [1.0, 0.0, 0.0], // 1
        [0.0, 1.0, 0.0], // 2
        [0.0, 0.0, 1.0], // 3
        [1.0, 1.0, 1.0], // 4
    ];
    // Right-hand-rule outward winding:
    // Shared internal face [1,2,3]: outward from tet 0 toward tet 1 (+1,+1,+1).
    // Tet 1 faces outward from centroid (0.5, 0.5, 0.5):
    // [1,2,4]: (2-1)x(4-1) = (1,1,-1); [1,4,3]: (1,-1,1); [2,3,4]: (-1,1,1).
    let faces = vec![
        vec![1, 2, 3],
        vec![0, 2, 1],
        vec![0, 1, 3],
        vec![0, 3, 2],
        vec![1, 2, 4],
        vec![1, 4, 3],
        vec![2, 3, 4],
    ];
    let owner = vec![0, 0, 0, 0, 1, 1, 1];
    let neighbour = vec![1];
    let patches = vec![MeshPatch {
        name: "wall".into(),
        kind: PatchKind::Wall,
        start_face: 1,
        n_faces: 6,
        area: 0.0,
    }];
    let tet_mesh = VolumeMesh::from_topology_validated(
        points,
        faces,
        owner,
        neighbour,
        2,
        vec![CellKind::Tet, CellKind::Tet],
        patches,
    )
    .expect("validated 2-tet mesh");

    let field = FieldData {
        u: vec![0.1, 0.9],
        v: vec![0.0, 0.0],
        w: vec![0.0, 0.0],
        p: vec![20.0, 80.0],
        temp: Some(vec![300.0, 350.0]),
    };

    let opts = SliceOptions {
        plane: SlicePlane::Xy,
        offset: Some(0.35),
        quantity: FieldQuantity::Pressure,
        width: 400,
        height: 320,
        grid_nx: 40,
        grid_ny: 40,
        ..SliceOptions::default()
    };
    let grid = sample_field_slice(&tet_mesh, &field, &opts).expect("sample tet mesh slice");
    assert_eq!(grid.intersected_cells, 2);
    assert!(grid.covered_samples > 0 && grid.covered_samples < grid.nx * grid.ny);
    assert!(grid.max_value > grid.min_value + 10.0);

    let png = render_field_slice_png(&tet_mesh, &field, &opts).expect("render tet slice png");
    let (w, h, _) = decode_and_verify_png(&png);
    assert_eq!((w, h), (400, 320));

    // Direct encode_rgba_png validation
    assert!(forma_cfd::encode_rgba_png(0, 10, &[]).is_err());
    assert!(forma_cfd::encode_rgba_png(2, 2, &[0u8; 8]).is_err());
    let tiny_png =
        forma_cfd::encode_rgba_png(2, 2, &[255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 10, 20, 30, 255])
            .expect("encode 2x2 rgba png");
    let (tw, th, tpx) = decode_and_verify_png(&tiny_png);
    assert_eq!((tw, th), (2, 2));
    assert_eq!(tpx[0], [255, 0, 0, 255]);
    assert_eq!(tpx[1], [0, 255, 0, 255]);
    assert_eq!(tpx[2], [0, 0, 255, 255]);
    assert_eq!(tpx[3], [10, 20, 30, 255]);
}



