use forma_cae::canvas::ChartOptions;
use forma_fea::bridge::{
    execute_calculix_verify, plan_calculix_verify, BridgeMode, FeaVerifyRequest, SshConfig,
    DEFAULT_CALCULIX_DOCKER_IMAGE,
};
use forma_fea::compare::{
    compare_fea_files, compare_fea_runs, load_fea_metrics_file, parse_calculix_dat,
    parse_calculix_frd, von_mises_stress, FeaCompareTolerance, FeaMetricStatus, FeaRunMetrics,
};
use std::path::PathBuf;

/// Construct a realistic fixed-width CalculiX ASCII `.frd` fixture including concatenated
/// negative 12-character scientific floats (no space between positive and following negative values).
fn sample_calculix_frd() -> String {
    // Node 1: u = (0, 0, 0), stress = (100e6, 0, 0, 0, 0, 0) -> vM = 100 MPa, T = 300 K, RF = (0, 0, 500)
    // Node 2: u = (1e-4, -2e-4, -1.5e-3), stress = (120e6, 20e6, -10e6, 30e6, 0, 0), T = 345.5 K, RF = (0, 0, 0)
    // Node 3: u = (0, 0, -5e-4), stress = (60e6, 0, 0, 0, 0, 0) -> vM = 60 MPa, T = 320 K, RF = (0, 0, 0)
    [
        "    1Ccantilever_test",
        "    1UDATE              08.december.2026",
        "    2C                  3                                     1",
        " -1         1 0.00000E+00 0.00000E+00 0.00000E+00",
        " -1         2 1.00000E-01-2.00000E-02 1.00000E-02",
        " -1         3 5.00000E-02 0.00000E+00-1.00000E-02",
        " -3",
        "    3C                  1                                     1",
        " -1         1    3    0    1",
        " -2         1         2         3",
        " -3",
        "  100CL  101 1.00000E+00           3                     0    1           1",
        " -4  DISP        4    1",
        " -5  D1          1    2    1    0",
        " -5  D2          1    2    2    0",
        " -5  D3          1    2    3    0",
        " -5  ALL         1    2    0    0    1ALL",
        " -1         1 0.00000E+00 0.00000E+00 0.00000E+00",
        " -1         2 1.00000E-04-2.00000E-04-1.50000E-03",
        " -1         3 0.00000E+00 0.00000E+00-5.00000E-04",
        " -3",
        "  100CL  101 1.00000E+00           3                     0    1           1",
        " -4  STRESS      6    1",
        " -5  SXX         1    4    1    1",
        " -5  SYY         1    4    2    2",
        " -5  SZZ         1    4    3    3",
        " -5  SXY         1    4    1    2",
        " -5  SYZ         1    4    2    3",
        " -5  SZX         1    4    3    1",
        " -1         1 1.00000E+08 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00",
        " -1         2 1.20000E+08 2.00000E+07-1.00000E+07 3.00000E+07 0.00000E+00 0.00000E+00",
        " -1         3 6.00000E+07 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00",
        " -3",
        "  100CL  101 1.00000E+00           3                     0    1           1",
        " -4  NDTEMP      1    1",
        " -5  T           1    1    0    0",
        " -1         1 3.00000E+02",
        " -1         2 3.45500E+02",
        " -1         3 3.20000E+02",
        " -3",
        "  100CL  101 1.00000E+00           3                     0    1           1",
        " -4  FORC        4    1",
        " -5  F1          1    2    1    0",
        " -5  F2          1    2    2    0",
        " -5  F3          1    2    3    0",
        " -5  ALL         1    2    0    0    1ALL",
        " -1         1 0.00000E+00 0.00000E+00 5.00000E+02",
        " -1         2 0.00000E+00 0.00000E+00 0.00000E+00",
        " -1         3 0.00000E+00 0.00000E+00 0.00000E+00",
        " -3",
        "  100CL  101 1.00000E+00           3                     0    1           1",
        " -4  TOSTRAIN    6    1",
        " -5  EXX         1    4    1    1",
        " -1         1 5.00000E-04-1.50000E-04-1.50000E-04 0.00000E+00 0.00000E+00 0.00000E+00",
        " -1         2 6.00000E-04-1.80000E-04-1.80000E-04 1.00000E-04 0.00000E+00 0.00000E+00",
        " -1         3 3.00000E-04-9.00000E-05-9.00000E-05 0.00000E+00 0.00000E+00 0.00000E+00",
        " -3",
        " 9999",
    ]
    .join("\n")
}

fn sample_calculix_dat() -> String {
    r#"
 displacements (vx,vy,vz) for set NALL and time  0.1000000E+01

         1   0.000000E+00   0.000000E+00   0.000000E+00
         2   1.000000E-04  -2.000000E-04  -1.500000E-03
         3   0.000000E+00   0.000000E+00  -5.000000E-04

 forces (fx,fy,fz) for set PATCH_ROOT and time  0.1000000E+01

         1   0.000000E+00   0.000000E+00   5.000000E+02

 total force (fx,fy,fz) for set PATCH_ROOT and time  0.1000000E+01

         0.000000E+00   0.000000E+00   5.000000E+02

 stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL and time  0.1000000E+01

         1   1   1.000000E+08   0.000000E+00   0.000000E+00   0.000000E+00   0.000000E+00   0.000000E+00
         1   2   1.200000E+08   2.000000E+07  -1.000000E+07   3.000000E+07   0.000000E+00   0.000000E+00
         1   3   6.000000E+07   0.000000E+00   0.000000E+00   0.000000E+00   0.000000E+00   0.000000E+00

 temperatures for set NALL and time  0.1000000E+01

         1   3.000000E+02
         2   3.455000E+02
         3   3.200000E+02
"#
    .to_string()
}

#[test]
fn parse_calculix_frd_extracts_fixed_width_fields_and_exact_von_mises() {
    let parsed = parse_calculix_frd(&sample_calculix_frd()).expect("parse .frd");
    assert_eq!(parsed.nodes.len(), 3);
    assert_eq!(parsed.displacements.len(), 3);
    assert_eq!(parsed.stresses.len(), 3);
    assert_eq!(parsed.temperatures.len(), 3);
    assert_eq!(parsed.reaction_forces.len(), 3);
    assert_eq!(parsed.strains.len(), 3);

    // Independent analytical displacement magnitude at node 2: sqrt(1e-4^2 + (-2e-4)^2 + (-1.5e-3)^2)
    let expected_disp = (1e-4_f64.powi(2) + 2e-4_f64.powi(2) + 1.5e-3_f64.powi(2)).sqrt();
    let max_disp = parsed.max_disp_m.expect("max_disp_m");
    assert!((max_disp - expected_disp).abs() < 1e-12);

    // Independent analytical von Mises at node 2:
    // sxx=120, syy=20, szz=-10, sxy=30 (MPa)
    // vm = sqrt(0.5 * ((120-20)^2 + (20-(-10))^2 + (-10-120)^2 + 6*30^2))
    //    = sqrt(0.5 * (10000 + 900 + 16900 + 5400)) = sqrt(16600) = 128.84098726725126 MPa
    let expected_vm = 16_600.0_f64.sqrt() * 1.0e6;
    assert!((von_mises_stress([120e6, 20e6, -10e6, 30e6, 0.0, 0.0]) - expected_vm).abs() < 1e-3);
    let max_vm = parsed.max_von_mises_pa.expect("max_von_mises_pa");
    assert!((max_vm - expected_vm).abs() < 1e-2);

    let p99_vm = parsed.p99_von_mises_pa.expect("p99_von_mises_pa");
    assert!(p99_vm <= max_vm + 1e-6 && p99_vm >= 100.0e6);

    assert!((parsed.min_temp_k.expect("min_temp_k") - 300.0).abs() < 1e-9);
    assert!((parsed.max_temp_k.expect("max_temp_k") - 345.5).abs() < 1e-9);
    let rf = parsed.total_reaction_force_n.expect("reaction force");
    assert!((rf[2] - 500.0).abs() < 1e-9);
}

#[test]
fn parse_calculix_dat_matches_frd_metrics_and_total_reaction_force() {
    let frd = parse_calculix_frd(&sample_calculix_frd()).expect("parse .frd");
    let dat = parse_calculix_dat(&sample_calculix_dat()).expect("parse .dat");

    assert!((dat.max_disp_m.unwrap() - frd.max_disp_m.unwrap()).abs() < 1e-12);
    assert!((dat.max_von_mises_pa.unwrap() - frd.max_von_mises_pa.unwrap()).abs() < 1e-2);
    assert!((dat.min_temp_k.unwrap() - 300.0).abs() < 1e-9);
    assert!((dat.max_temp_k.unwrap() - 345.5).abs() < 1e-9);
    assert!((dat.total_reaction_force_n.unwrap()[2] - 500.0).abs() < 1e-9);
}

#[test]
fn compare_fea_runs_computes_deltas_tolerances_charts_and_loads_mixed_files() {
    let frd = parse_calculix_frd(&sample_calculix_frd()).expect("parse .frd");
    let ref_metrics = FeaRunMetrics::from_calculix_result("calculix_ref", &frd, Some(276.0e6));

    // Screening solver within 1.2% of CalculiX -> PASS
    let mut screening_close = ref_metrics.clone();
    screening_close.label = "screening_c3d10".into();
    screening_close.solver = "forma-fea".into();
    screening_close.max_disp_m = ref_metrics.max_disp_m.map(|v| v * 1.012);
    screening_close.max_von_mises_pa = ref_metrics.max_von_mises_pa.map(|v| v * 0.992);
    screening_close.p99_von_mises_pa = ref_metrics.p99_von_mises_pa.map(|v| v * 0.995);
    screening_close.min_safety_factor = ref_metrics.min_safety_factor.map(|v| v / 0.992);

    let tol = FeaCompareTolerance::default(); // warn 2%, fail 5%
    let pass_report = compare_fea_runs(&ref_metrics, &screening_close, tol);
    assert!(pass_report.passed);
    assert!(pass_report
        .metrics
        .iter()
        .all(|m| m.status == FeaMetricStatus::Pass));
    let compact = pass_report.format_compact();
    assert!(compact.contains("PASS"));
    assert!(compact.contains("max_disp"));

    // Coarse C3D4 with 18% error -> FAIL
    let mut screening_coarse = ref_metrics.clone();
    screening_coarse.label = "coarse_c3d4".into();
    screening_coarse.max_disp_m = ref_metrics.max_disp_m.map(|v| v * 0.82);
    let fail_report = compare_fea_runs(&ref_metrics, &screening_coarse, tol);
    assert!(!fail_report.passed);
    assert_eq!(
        fail_report.metric("max_disp_m").unwrap().status,
        FeaMetricStatus::Fail
    );

    // Chart rendering (SVG + PNG via forma_cae::canvas)
    let opts = ChartOptions {
        title: "Screening vs CalculiX Delta".into(),
        width: 640,
        height: 400,
        ..ChartOptions::default()
    };
    let svg = forma_fea::compare::render_compare_svg(&fail_report, &opts).expect("render SVG");
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains("</svg>"));
    assert!(svg.contains("Screening vs CalculiX Delta"));

    let png = forma_fea::compare::render_compare_png(&fail_report, &opts).expect("render PNG");
    assert!(png.len() > 100);
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");

    // Mixed file comparison: JSON summary vs .frd on disk, plus CSV loader.
    let tmp_dir = std::env::temp_dir().join(format!("forma_fea_cmp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let frd_path = tmp_dir.join("ref.frd");
    let json_path = tmp_dir.join("screening.json");
    let csv_path = tmp_dir.join("summary.csv");
    std::fs::write(&frd_path, sample_calculix_frd()).unwrap();
    std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&screening_close).unwrap(),
    )
    .unwrap();
    std::fs::write(
        &csv_path,
        format!(
            "metric,value\nmax_disp_m,{}\nmax_von_mises_pa,{}\nmax_temp_k,345.5\n",
            ref_metrics.max_disp_m.unwrap(),
            ref_metrics.max_von_mises_pa.unwrap()
        ),
    )
    .unwrap();

    let file_cmp = compare_fea_files(&frd_path, &json_path, tol).expect("compare .frd vs .json");
    assert!(file_cmp.passed);

    let csv_metrics = load_fea_metrics_file(&csv_path).expect("load CSV metrics");
    assert!((csv_metrics.max_temp_k.unwrap() - 345.5).abs() < 1e-9);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn bridge_plans_dry_run_local_docker_ssh_and_validates_inputs() {
    // 1. Default DryRun succeeds completely offline (even for nonexistent case_dir) and strips .inp suffix.
    let dry_req = FeaVerifyRequest::dry_run("/tmp/nonexistent_fea_case", "cantilever.inp");
    assert_eq!(dry_req.mode, BridgeMode::DryRun);
    let dry_res = execute_calculix_verify(&dry_req).expect("dry-run should succeed offline");
    assert!(!dry_res.executed);
    assert!(dry_res.succeeded);
    assert!(dry_res.parsed_result.is_none());
    assert_eq!(dry_res.plan.case_stem, "cantilever");
    assert_eq!(dry_res.plan.steps.len(), 1);
    assert!(dry_res.plan.steps[0].shell_preview.contains("ccx -i cantilever"));
    assert_eq!(
        dry_res.plan.expected_artifacts,
        vec![
            "cantilever.frd".to_string(),
            "cantilever.dat".to_string(),
            "cantilever.sta".to_string()
        ]
    );

    // 2. Docker plan uses DEFAULT_CALCULIX_DOCKER_IMAGE and passes OMP_NUM_THREADS.
    let mut docker_req = FeaVerifyRequest::new(BridgeMode::Docker, "/work/bracket", "bracket");
    docker_req.omp_threads = 8;
    let docker_plan = plan_calculix_verify(&docker_req).expect("plan docker");
    assert_eq!(docker_plan.required_tools, vec!["docker"]);
    assert_eq!(docker_plan.steps.len(), 1);
    let preview = &docker_plan.steps[0].shell_preview;
    assert!(preview.contains(DEFAULT_CALCULIX_DOCKER_IMAGE));
    assert!(preview.contains("OMP_NUM_THREADS=8"));
    assert!(preview.contains("ccx -i bracket"));

    // 3. SSH plan emits 4 auditable steps (mkdir, upload, remote solve, download).
    let mut ssh_req = FeaVerifyRequest::new(BridgeMode::Ssh, "/work/bracket", "bracket");
    ssh_req.ssh = Some(SshConfig {
        host: "hpc.example.org".into(),
        user: Some("engineer".into()),
        port: Some(2222),
        remote_dir: "/scratch/fea/bracket".into(),
        identity_file: Some(PathBuf::from("/keys/id_ed25519")),
    });
    let ssh_plan = plan_calculix_verify(&ssh_req).expect("plan ssh");
    assert_eq!(ssh_plan.required_tools, vec!["ssh", "scp"]);
    assert_eq!(ssh_plan.steps.len(), 4);
    assert_eq!(ssh_plan.steps[0].label, "prepare_remote_dir");
    assert_eq!(ssh_plan.steps[1].label, "upload_case");
    assert_eq!(ssh_plan.steps[2].label, "remote_calculix_solve");
    assert_eq!(ssh_plan.steps[3].label, "download_results");
    assert!(ssh_plan.steps[2]
        .shell_preview
        .contains("ccx -i bracket"));

    // 4. Validation errors
    let mut bad_threads = FeaVerifyRequest::dry_run("/tmp/c", "case");
    bad_threads.omp_threads = 0;
    assert!(plan_calculix_verify(&bad_threads).is_err());

    let bad_stem = FeaVerifyRequest::dry_run("/tmp/c", "../escape");
    assert!(plan_calculix_verify(&bad_stem).is_err());

    let bad_ssh = FeaVerifyRequest::new(BridgeMode::Ssh, "/tmp/c", "case");
    assert!(plan_calculix_verify(&bad_ssh).is_err());
}

#[cfg(unix)]
#[test]
fn bridge_local_executes_mock_ccx_and_auto_ingests_frd_output() {
    use std::os::unix::fs::PermissionsExt;

    let tmp_dir = std::env::temp_dir().join(format!("forma_fea_bridge_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Missing executable gives clear Bridge error mentioning DryRun.
    let mut missing_req = FeaVerifyRequest::new(BridgeMode::Local, &tmp_dir, "demo");
    missing_req.ccx_executable = Some("nonexistent_ccx_binary_xyz".into());
    let err = execute_calculix_verify(&missing_req).expect_err("missing tool must fail");
    assert!(err.to_string().contains("DryRun"));

    // Mock ccx script that writes a valid .frd file matching `-i <stem>`.
    let fixture_frd = tmp_dir.join("fixture.frd");
    std::fs::write(&fixture_frd, sample_calculix_frd()).unwrap();
    let mock_ccx = tmp_dir.join("mock_ccx.sh");
    let script = format!(
        "#!/usr/bin/env sh\nset -eu\ncp '{}' \"$2.frd\"\necho 'Job finished'\n",
        fixture_frd.display()
    );
    std::fs::write(&mock_ccx, script).unwrap();
    let mut perms = std::fs::metadata(&mock_ccx).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&mock_ccx, perms).unwrap();

    let mut run_req = FeaVerifyRequest::new(BridgeMode::Local, &tmp_dir, "demo");
    run_req.ccx_executable = Some(mock_ccx.to_string_lossy().into_owned());
    let res = execute_calculix_verify(&run_req).expect("execute mock ccx");
    assert!(res.executed);
    assert!(res.succeeded);
    assert_eq!(res.step_outputs.len(), 1);
    assert!(res.step_outputs[0].stdout.contains("Job finished"));
    let parsed = res
        .parsed_result
        .expect("should auto-ingest demo.frd after execution");
    assert!(res.parse_warnings.is_empty());
    assert!(parsed.max_disp_m.unwrap() > 1e-3);
    assert!(parsed.max_von_mises_pa.unwrap() > 1.2e8);

    // 2. Malformed .frd + valid .dat fallback -> succeeds with parsed_result from .dat AND non-empty parse_warnings!
    let malformed_dir = tmp_dir.join("fallback_dat");
    std::fs::create_dir_all(&malformed_dir).unwrap();
    let fixture_dat = malformed_dir.join("fixture.dat");
    std::fs::write(&fixture_dat, sample_calculix_dat()).unwrap();
    let mock_ccx_fallback = malformed_dir.join("mock_ccx_fb.sh");
    let fb_script = format!(
        "#!/usr/bin/env sh\nset -eu\nprintf 'CORRUPT FRD GARBAGE\\n' > \"$2.frd\"\ncp '{}' \"$2.dat\"\n",
        fixture_dat.display()
    );
    std::fs::write(&mock_ccx_fallback, fb_script).unwrap();
    let mut perms_fb = std::fs::metadata(&mock_ccx_fallback).unwrap().permissions();
    perms_fb.set_mode(0o755);
    std::fs::set_permissions(&mock_ccx_fallback, perms_fb).unwrap();

    let mut fb_req = FeaVerifyRequest::new(BridgeMode::Local, &malformed_dir, "demo_fb");
    fb_req.ccx_executable = Some(mock_ccx_fallback.to_string_lossy().into_owned());
    let fb_res = execute_calculix_verify(&fb_req).expect("fallback to valid .dat must succeed");
    assert!(fb_res.executed && fb_res.succeeded);
    assert!(
        !fb_res.parse_warnings.is_empty(),
        "malformed .frd must record a parse_warning even when .dat fallback succeeds"
    );
    assert!(fb_res.parse_warnings[0].contains("demo_fb.frd"));
    let fb_parsed = fb_res.parsed_result.expect("parsed from fallback .dat");
    assert_eq!(fb_parsed.source_format, "calculix_dat");
    assert!(fb_parsed.patch_reactions.contains_key("PATCH_ROOT"));

    // 3. Malformed .frd ONLY (no .dat) -> MUST return Err(FeaError::Bridge), never silently swallow!
    let bad_only_dir = tmp_dir.join("bad_only");
    std::fs::create_dir_all(&bad_only_dir).unwrap();
    let mock_ccx_bad = bad_only_dir.join("mock_ccx_bad.sh");
    std::fs::write(
        &mock_ccx_bad,
        "#!/usr/bin/env sh\nset -eu\nprintf 'NOT A VALID FRD\\n' > \"$2.frd\"\n",
    )
    .unwrap();
    let mut perms_bad = std::fs::metadata(&mock_ccx_bad).unwrap().permissions();
    perms_bad.set_mode(0o755);
    std::fs::set_permissions(&mock_ccx_bad, perms_bad).unwrap();

    let mut bad_req = FeaVerifyRequest::new(BridgeMode::Local, &bad_only_dir, "demo_bad");
    bad_req.ccx_executable = Some(mock_ccx_bad.to_string_lossy().into_owned());
    let bad_err = execute_calculix_verify(&bad_req)
        .expect_err("malformed-only .frd must return an explicit parse error, not silent None");
    assert!(
        bad_err.to_string().contains("demo_bad.frd"),
        "expected error citing demo_bad.frd, got: {bad_err}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn compare_fea_runs_computes_per_node_rms_max_deltas_and_per_patch_deltas() {
    let frd = parse_calculix_frd(&sample_calculix_frd()).expect("parse .frd");
    let dat = parse_calculix_dat(&sample_calculix_dat()).expect("parse .dat");

    let mut baseline = FeaRunMetrics::from_calculix_result("ccx_frd", &frd, None);
    baseline.patch_reactions.insert("root".into(), [0.0, 0.0, 500.0]);
    baseline.patch_heat_flows.insert("hot".into(), 120.0);

    // Perturb node 2 displacement by +2% in Z, node 2 vM stress by +3%, node 2 temp by +1 K,
    // and match CalculiX `PATCH_ROOT` against canonical `root` with a +1% reaction shift.
    let mut variant = baseline.clone();
    variant.label = "screening".into();
    variant.solver = "forma-fea".into();
    variant.node_disp_m.insert(2, [1.0e-4, -2.0e-4, -1.53e-3]); // diff = 3e-5 m at node 2
    if let Some(vm2) = variant.node_von_mises_pa.get_mut(&2) {
        *vm2 *= 1.03;
    }
    variant.node_temp_k.insert(2, 346.5); // +1.0 K at node 2
    variant.patch_reactions.clear();
    variant.patch_reactions.insert("PATCH_ROOT".into(), [0.0, 0.0, 505.0]); // +1.0% vs 500 N
    variant.patch_heat_flows.insert("hot".into(), 123.6); // +3.0% vs 120 W

    let tol = FeaCompareTolerance::default(); // warn 2%, fail 5%
    let rep = compare_fea_runs(&baseline, &variant, tol);
    assert!(rep.passed, "small perturbations within 5% must pass: {}", rep.format_compact());

    // Node displacement delta: 3 nodes matched, max error 3e-5 m at node #2, RMS = 3e-5 / sqrt(3).
    let nd_disp = rep.node_delta("node_disp_m").expect("node_disp_m delta");
    assert_eq!(nd_disp.n_matched_nodes, 3);
    assert_eq!(nd_disp.max_delta_node_id, 2);
    assert!((nd_disp.max_abs_delta - 3.0e-5).abs() < 1e-12);
    assert!((nd_disp.rms_abs_delta - 3.0e-5 / 3.0_f64.sqrt()).abs() < 1e-12);

    // Node von Mises & node temperature deltas present too.
    let nd_vm = rep.node_delta("node_von_mises_pa").expect("node_von_mises_pa delta");
    assert_eq!(nd_vm.n_matched_nodes, 3);
    assert_eq!(nd_vm.max_delta_node_id, 2);
    let nd_t = rep.node_delta("node_temp_k").expect("node_temp_k delta");
    assert_eq!(nd_t.n_matched_nodes, 3);
    assert!((nd_t.max_abs_delta - 1.0).abs() < 1e-9);

    // Patch reaction (canonicalized `PATCH_ROOT` <-> `root`) and patch heat flow deltas!
    let pr = rep
        .patch_delta("root", "reaction_force_mag_n")
        .expect("patch reaction delta for root");
    assert!((pr.rel_delta_pct.unwrap() - 1.0).abs() < 1e-6);
    assert_eq!(pr.vector_abs_delta, Some([0.0, 0.0, 5.0]));
    assert_eq!(pr.status, FeaMetricStatus::Pass);

    let pq = rep
        .patch_delta("hot", "heat_flow_w")
        .expect("patch heat flow delta for hot");
    assert!((pq.rel_delta_pct.unwrap() - 3.0).abs() < 1e-6);
    assert_eq!(pq.status, FeaMetricStatus::Warn);

    // Compact output surfaces node and patch lines cleanly.
    let compact = rep.format_compact();
    assert!(compact.contains("nodes(node_disp_m"), "missing node line: {compact}");
    assert!(compact.contains("patch(root.reaction_F)"), "missing patch reaction: {compact}");
    assert!(compact.contains("patch(hot.heat_Q)"), "missing patch heat flow: {compact}");

    // Verify `.dat` parsed `PATCH_ROOT` total force automatically populates patch_reactions!
    let dat_metrics = FeaRunMetrics::from_calculix_result("ccx_dat", &dat, None);
    let dat_cmp = compare_fea_runs(&baseline, &dat_metrics, tol);
    assert!(dat_cmp.passed);
    assert!(dat_cmp.patch_delta("root", "reaction_force_mag_n").is_some());
    assert!(dat_cmp.node_delta("node_disp_m").is_some());

    // Large nodal deviation on full-matched mesh must fail `passed`!
    let mut bad_var = baseline.clone();
    bad_var.node_disp_m.insert(2, [1.0e-4, -2.0e-4, -2.5e-3]); // huge deviation
    let fail_rep = compare_fea_runs(&baseline, &bad_var, tol);
    assert!(!fail_rep.passed);
    assert_eq!(
        fail_rep.node_delta("node_disp_m").unwrap().status,
        FeaMetricStatus::Fail
    );
}

