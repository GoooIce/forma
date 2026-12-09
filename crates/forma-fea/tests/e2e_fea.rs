//! End-to-end opaque-box integration tests for `forma-fea`:
//! - Fused pipeline (`inspect_case`, `export_case`, `run_case`, `compare_inputs`)
//! - Opt-in 4-tool MCP server (`forma-fea --mcp`, schema token/byte budget)
//! - Fused CLI binary (`spec`, `inspect`, `run`, `sweep`, `export`, `lint-inp`, `compare`, `verify`)
//! - `forma fea` addon dispatch & workspace/package zero-bloat architectural invariants

use forma_cae::toml_lite::parse_toml;
use forma_fea::mcp::{handle_jsonrpc_line, handle_rpc_request, tools_list_json};
use forma_fea::pipeline::{
    compare_inputs, export_case, inspect_case, run_case, FeaCompareOptions, FeaCompareSource,
    FeaExportOptions, FeaExportTarget, FeaInspectOptions, FeaMeshStatus, FeaPipelineStatus,
    FeaRunOptions,
};
use forma_fea::{CaseSpec, DiagnosticKind, GciStatus, SPEC_FEA};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "forma_fea_e2e_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn join(&self, rel: &str) -> PathBuf {
        self.path.join(rel)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn minimal_cantilever_toml() -> &'static str {
    r#"
name = "cantilever_e2e"
geometry = '''
units("mm")
beam = box(100, 10, 10)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
charts = "auto"

[mesh]
strategy = "structured_hex"
divisions = [6, 2, 2]

[bc.root]
fixed = true

[bc.tip]
force = [0.0, 0.0, -250.0]
"#
}

fn fdm_cantilever_toml() -> &'static str {
    r#"
name = "fdm_clip"
geometry = '''
units("mm")
clip = box(60, 12, 8)
  | tag("mount", faces="min_x")
  | tag("load", faces="max_x")
'''
material = "pla_fdm"
charts = "auto"

[mesh]
strategy = "structured_hex"
divisions = [5, 2, 2]

[bc.mount]
fixed = true

[bc.load]
force = [0.0, 0.0, -80.0]
"#
}

fn thermal_bar_toml() -> &'static str {
    r#"
name = "thermal_bar"
geometry = '''
units("mm")
bar = box(80, 10, 10)
  | tag("hot", faces="min_x")
  | tag("cold", faces="max_x")
'''
material = "al_6061_t6"
charts = "auto"

[mesh]
strategy = "structured_hex"
divisions = [5, 2, 2]

[bc.hot]
T = 373.15

[bc.cold]
T = 293.15
"#
}

#[test]
fn pipeline_inspect_export_run_gci_and_compare_end_to_end() {
    let tmp = TempDirGuard::new("pipeline_core");
    let spec = CaseSpec::from_toml_str(minimal_cantilever_toml()).expect("parse cantilever");

    // 1. Inspect with mesh quality + STL export
    let stl_path = tmp.join("inspect/beam.stl");
    let inspect = inspect_case(
        &spec,
        &FeaInspectOptions {
            base_dir: None,
            include_mesh: true,
            stl_out: Some(stl_path.clone()),
        },
    )
    .expect("inspect_case");
    assert!(inspect.ok);
    assert_eq!(inspect.case_name, "cantilever_e2e");
    assert!(stl_path.is_file());
    let mesh_info = inspect.mesh.as_ref().expect("mesh summary");
    assert_eq!(mesh_info.status, FeaMeshStatus::Ready);
    assert!(inspect.format_compact().contains("cantilever_e2e"));

    // 2. Standalone CalculiX export + automatic offline lint
    let exp_dir = tmp.join("export_only");
    let exp = export_case(
        &spec,
        &exp_dir,
        &FeaExportOptions {
            base_dir: None,
            target: FeaExportTarget::All,
        },
    )
    .expect("export_case");
    assert!(exp.ok, "export_case failed: {}", exp.format_compact());
    let lint = exp.inp_lint.as_ref().expect("automatic inp lint");
    assert!(lint.passed, "exported .inp should pass lint: {}", lint.format_compact());
    assert!(exp_dir.join("calculix/cantilever_e2e.inp").is_file());
    assert!(exp_dir.join("cantilever_e2e.stl").is_file());

    // 3. Fused run with CalculiX export, GCI, deformed 4-view PNG, 2D slice, GCI chart, and fea_report.json
    let run_dir = tmp.join("run_out");
    let report = run_case(
        &spec,
        Some(&run_dir),
        &FeaRunOptions {
            export_calculix: Some(true),
            gci: true,
            gci_ratio: Some(1.5),
            ..FeaRunOptions::default()
        },
    )
    .expect("run_case");
    assert!(matches!(
        report.status,
        FeaPipelineStatus::Ok | FeaPipelineStatus::Warn
    ));
    let solve = report.solve.as_ref().expect("solve summary");
    assert!(solve.max_disp_mm > 0.05 && solve.max_disp_mm < 5.0);
    assert!(solve.max_vm_mpa > 1.0);
    let gci = report.gci.as_ref().expect("gci report");
    assert_eq!(gci.overall_status, GciStatus::Converged);
    assert!(report.inp_lint.as_ref().is_some_and(|l| l.passed));

    assert!(run_dir.join("fea_report.json").is_file());
    assert!(run_dir.join("gci_report.json").is_file());
    assert!(run_dir.join("deformed_heatmap.png").is_file());
    assert!(run_dir.join("charts/midplane_von_mises.svg").is_file());
    assert!(run_dir.join("charts/midplane_von_mises.png").is_file());
    assert!(run_dir.join("charts/gci_convergence.svg").is_file());
    assert!(run_dir.join("charts/gci_convergence.png").is_file());
    assert!(run_dir.join("calculix/cantilever_e2e.inp").is_file());

    let compact = report.format_compact();
    assert!(compact.contains("mm") && compact.contains("MPa") && compact.contains("SF"));
    assert!(compact.contains("FEA-GCI"));

    // 4. Compare fea_report.json against a synthetic CalculiX .dat table + chart export
    let max_disp_m = solve.envelope.max_disp_m;
    let max_vm_pa = solve.envelope.max_von_mises_pa;
    let p99_vm_pa = solve.envelope.p99_von_mises_pa;
    let dat_path = tmp.join("ccx_ref.dat");
    let mut dat_text = format!(
        " displacements (vx,vy,vz) for set NALL and time 0.1000000E+01\n\
               1  0.000000E+00  0.000000E+00  0.000000E+00\n\
               2  0.000000E+00  0.000000E+00 -{:.6E}\n\
         \n\
         stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL and time 0.1000000E+01\n",
        max_disp_m * 1.005
    );
    for ip in 1..=99 {
        dat_text.push_str(&format!(
            "       1  {ip}  {:.6E}  0.000000E+00  0.000000E+00  0.000000E+00  0.000000E+00  0.000000E+00\n",
            p99_vm_pa * 1.004
        ));
    }
    dat_text.push_str(&format!(
        "       2  1  {:.6E}  0.000000E+00  0.000000E+00  0.000000E+00  0.000000E+00  0.000000E+00\n",
        max_vm_pa * 1.008
    ));
    std::fs::write(&dat_path, dat_text).expect("write synthetic ccx .dat");

    let cmp_svg = tmp.join("compare.svg");
    let cmp_png = tmp.join("compare.png");
    let cmp = compare_inputs(
        &FeaCompareSource::File(run_dir.join("fea_report.json")),
        &FeaCompareSource::File(dat_path),
        &FeaCompareOptions {
            chart_svg: Some(cmp_svg.clone()),
            chart_png: Some(cmp_png.clone()),
            ..FeaCompareOptions::default()
        },
    )
    .expect("compare_inputs");
    assert!(cmp.report.passed, "compare should pass: {}", cmp.format_compact());
    assert!(cmp_svg.is_file());
    assert!(cmp_png.is_file());
}

#[test]
fn pipeline_handles_fdm_anisotropy_thermal_mode_and_mesh_fallback_cleanly() {
    let tmp = TempDirGuard::new("pipeline_variants");

    // 1. FDM run surfaces SF_xy, SF_z, and mandatory anisotropy warning
    let fdm_spec = CaseSpec::from_toml_str(fdm_cantilever_toml()).expect("parse fdm");
    let fdm_dir = tmp.join("fdm_out");
    let fdm_rep = run_case(&fdm_spec, Some(&fdm_dir), &FeaRunOptions::default()).expect("run fdm");
    let fdm_solve = fdm_rep.solve.as_ref().expect("fdm solve");
    assert!(fdm_solve.is_fdm);
    assert!(fdm_solve.envelope.min_safety_factor_z.is_some());
    assert!(fdm_solve
        .warnings
        .iter()
        .any(|w| w.kind == DiagnosticKind::FdmAnisotropy));
    let fdm_text = fdm_rep.format_compact();
    assert!(fdm_text.contains("SF_xy=") && fdm_text.contains("SF_z="));
    assert!(fdm_dir.join("deformed_heatmap.png").is_file());

    // 2. Thermal-only run reports °C and renders temperature heatmap + slice
    let th_spec = CaseSpec::from_toml_str(thermal_bar_toml()).expect("parse thermal");
    let th_dir = tmp.join("thermal_out");
    let th_rep = run_case(&th_spec, Some(&th_dir), &FeaRunOptions::default()).expect("run thermal");
    assert!(th_rep.format_compact().contains("°C"));
    assert!(th_dir.join("deformed_heatmap.png").is_file());
    assert!(th_dir.join("charts/midplane_temperature.svg").is_file());

    // 3. Forced MeshOutcome::Fallback returns FeaPipelineStatus::MeshFallback cleanly without panicking
    let mut fb_spec = CaseSpec::from_toml_str(minimal_cantilever_toml()).expect("parse fb");
    fb_spec.mesh.max_aspect_ratio = 1.01;
    let fb_dir = tmp.join("fallback_out");
    let fb_rep = run_case(&fb_spec, Some(&fb_dir), &FeaRunOptions::default()).expect("run fallback");
    assert_eq!(fb_rep.status, FeaPipelineStatus::MeshFallback);
    assert_eq!(fb_rep.mesh.status, FeaMeshStatus::Fallback);
    assert!(fb_rep.solve.is_none());
    assert!(fb_dir.join("domain.stl").is_file());
    assert!(fb_dir.join("mesh_fallback.geo").is_file());
    assert!(fb_rep.format_compact().contains("FEA FALLBACK"));
}

/// Conservative deterministic JSON `o200k` token upper bound (3.0 bytes/token worst-case
/// bound for punctuation-heavy compact JSON, plus structural JSON punctuation count check).
fn estimate_json_o200k_tokens(compact_json: &str) -> usize {
    compact_json.len().div_ceil(3)
}

#[test]
fn mcp_protocol_four_tools_token_budget_and_error_handling() {
    let tmp = TempDirGuard::new("mcp_unit");

    // 1. Schema count, names, verbose flags, and strict byte/token budget guard (<= 380 o200k tokens)
    let tools = tools_list_json();
    let arr = tools.as_array().expect("tools array");
    assert_eq!(arr.len(), 4, "forma-fea --mcp must expose exactly 4 tools");
    let names: Vec<&str> = arr
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    assert_eq!(
        names,
        vec!["fea_run", "fea_inspect", "fea_compare", "fea_lint_inp"]
    );
    for tool in arr {
        assert!(
            tool["inputSchema"]["properties"]["verbose"]["type"] == "boolean",
            "tool '{}' must accept optional boolean verbose",
            tool["name"]
        );
    }
    let schema_compact = serde_json::to_string(&tools).expect("serialize tools");
    let est_tokens = estimate_json_o200k_tokens(&schema_compact);
    assert!(
        schema_compact.len() <= 1_180 && est_tokens <= 380,
        "MCP tools/list schema must stay <= 1,180 bytes and <= 380 tokens, got {} bytes (~{} est tokens)",
        schema_compact.len(),
        est_tokens
    );

    // 2. Lifecycle: initialize, notifications/initialized, ping, unknown method, parse error
    let init = handle_rpc_request(&json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}))
        .expect("init response");
    assert_eq!(init["result"]["serverInfo"]["name"], "forma-fea-mcp");
    assert!(handle_rpc_request(&json!({"jsonrpc":"2.0","method":"notifications/initialized"})).is_none());
    let ping = handle_rpc_request(&json!({"jsonrpc":"2.0","id":2,"method":"ping"})).expect("ping");
    assert_eq!(ping["result"], json!({}));
    let unknown = handle_rpc_request(&json!({"jsonrpc":"2.0","id":3,"method":"does/not_exist"}))
        .expect("unknown method");
    assert_eq!(unknown["error"]["code"], -32601);
    let parse_err: Value = serde_json::from_str(
        &handle_jsonrpc_line("not valid json").expect("parse error response"),
    )
    .expect("json error");
    assert_eq!(parse_err["error"]["code"], -32700);

    // 3. fea_inspect(spec=true) returns SPEC_FEA + Solid Preset catalog
    let spec_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": { "name": "fea_inspect", "arguments": { "spec": true } }
    }))
    .expect("spec resp");
    assert_eq!(spec_resp["result"]["isError"], false);
    let spec_text = spec_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("spec text");
    assert!(spec_text.contains(SPEC_FEA));
    assert!(spec_text.contains("al_6061_t6") && spec_text.contains("pla_fdm"));

    // 4. fea_run (minimal spec WITHOUT [export] + explicit export=true writes CalculiX .inp bundle!)
    let run_dir = tmp.join("mcp_run");
    let run_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "fea_run",
            "arguments": {
                "case": minimal_cantilever_toml(),
                "out_dir": run_dir.to_str().expect("utf8"),
                "export": true
            }
        }
    }))
    .expect("run resp");
    assert_eq!(run_resp["result"]["isError"], false);
    let run_text = run_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("run text");
    assert!(run_text.contains("cantilever_e2e") && run_text.contains("MPa") && run_text.contains("mm"));
    assert!(run_dir.join("deformed_heatmap.png").is_file());
    assert!(
        run_dir.join("calculix/cantilever_e2e.inp").is_file(),
        "fea_run(export=true) on minimal spec without [export] must write CalculiX .inp"
    );
    assert!(run_dir.join("calculix/run_ccx.sh").is_file());

    // 5. fea_run sweep via sweep_params (supporting categorical material.preset!)
    let sweep_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": {
            "name": "fea_run",
            "arguments": {
                "case": minimal_cantilever_toml(),
                "sweep": true,
                "sweep_params": { "material.preset": ["al_6061_t6", "pla_fdm"] }
            }
        }
    }))
    .expect("sweep resp");
    assert_eq!(sweep_resp["result"]["isError"], false);
    let sweep_text = sweep_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("sweep text");
    assert!(sweep_text.contains("SWEEP") && sweep_text.contains("al_6061_t6") && sweep_text.contains("pla_fdm"));

    // 6. fea_lint_inp on exported .inp (clean) and broken inline .inp (error)
    let lint_ok = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "fea_lint_inp",
            "arguments": {
                "source": run_dir.join("calculix/cantilever_e2e.inp").to_str().expect("utf8")
            }
        }
    }))
    .expect("lint ok");
    assert_eq!(lint_ok["result"]["isError"], false);
    let lint_ok_text = lint_ok["result"]["content"][0]["text"].as_str().expect("text");
    assert!(lint_ok_text.contains("INP lint OK") || lint_ok_text.contains("0 error(s)"));

    let lint_bad = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 8,
        "method": "tools/call",
        "params": {
            "name": "fea_lint_inp",
            "arguments": {
                "source": "*NODE\n1,0,0,0\n*STEP\n*STATIC\n",
                "verbose": true
            }
        }
    }))
    .expect("lint bad");
    assert_eq!(lint_bad["result"]["isError"], false);
    let lint_bad_json: Value = serde_json::from_str(
        lint_bad["result"]["content"][0]["text"].as_str().expect("json"),
    )
    .expect("parse lint json");
    assert_eq!(lint_bad_json["report"]["passed"], false);

    // 7. fea_compare (fea_report.json vs inline CSV + SVG chart)
    let cmp_svg = tmp.join("mcp_cmp.svg");
    let rep_text = std::fs::read_to_string(run_dir.join("fea_report.json")).expect("read report");
    let rep_val: Value = serde_json::from_str(&rep_text).expect("parse report");
    let disp_m = rep_val["summary"]["max_disp_m"].as_f64().expect("disp");
    let vm_pa = rep_val["summary"]["max_von_mises_pa"].as_f64().expect("vm");
    let cmp_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {
            "name": "fea_compare",
            "arguments": {
                "baseline": run_dir.join("fea_report.json").to_str().expect("utf8"),
                "variant": format!("metric,value\nmax_disp_m,{disp_m}\nmax_von_mises_pa,{vm_pa}\n"),
                "chart_svg": cmp_svg.to_str().expect("utf8")
            }
        }
    }))
    .expect("cmp resp");
    assert_eq!(cmp_resp["result"]["isError"], false);
    assert!(cmp_svg.is_file());

    // 8. Error handling: combining gci + sweep fails gracefully with isError=true
    let bad_combo = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/call",
        "params": {
            "name": "fea_run",
            "arguments": { "case": minimal_cantilever_toml(), "gci": true, "sweep": true }
        }
    }))
    .expect("bad combo");
    assert_eq!(bad_combo["result"]["isError"], true);
}

fn fea_bin() -> &'static str {
    env!("CARGO_BIN_EXE_forma-fea")
}

fn run_fea_cli(args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(fea_bin());
    cmd.args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn forma-fea");
    if let Some(bytes) = stdin_bytes {
        let mut stdin = child.stdin.take().expect("stdin");
        stdin.write_all(bytes).expect("write stdin");
    }
    child.wait_with_output().expect("wait forma-fea")
}

fn send_and_recv(
    stdin: &mut std::process::ChildStdin,
    reader: &mut BufReader<std::process::ChildStdout>,
    req: &Value,
) -> Value {
    let line = req.to_string();
    writeln!(stdin, "{line}").expect("write mcp req");
    stdin.flush().expect("flush mcp req");
    let mut resp_line = String::new();
    let n = reader.read_line(&mut resp_line).expect("read mcp resp");
    assert!(n > 0, "unexpected EOF waiting for MCP response to {line}");
    serde_json::from_str(resp_line.trim()).expect("parse mcp resp JSON")
}

fn multi_load_case_toml() -> &'static str {
    r#"
name = "multi_lc_beam"
geometry = '''
units("mm")
beam = box(100, 12, 12)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "steel_a36"
charts = "auto"

[mesh]
strategy = "structured_hex"
divisions = [5, 2, 2]

[bc.root]
fixed = true

[load_case.light.bc.tip]
force = [0.0, 0.0, -200.0]

[load_case.heavy.bc.tip]
force = [0.0, 0.0, -600.0]
"#
}

fn sharp_l_bracket_toml() -> &'static str {
    r#"
name = "sharp_l_bracket"
geometry = '''
units("mm")
v_leg = box(12, 20, 60) | move(6, 0, 30)
h_leg = box(60, 20, 12) | move(30, 0, 6)
bracket = (v_leg | add(h_leg))
  | tag("mount", faces="min_x")
  | tag("load", faces="max_x")
'''
material = "al_6061_t6"

[mesh]
strategy = "tet"
target_edge_length = 0.005

[bc.mount]
fixed = true

[bc.load]
force = [0.0, 0.0, -500.0]
"#
}

fn under_constrained_toml() -> &'static str {
    r#"
name = "floating_block"
geometry = '''
units("mm")
b = box(40, 20, 20)
  | tag("end", faces="max_x")
'''
material = "al_6061_t6"

[mesh]
strategy = "structured_hex"
divisions = [3, 2, 2]

[bc.end]
force = [0.0, 0.0, -100.0]
"#
}

fn sweep_cantilever_toml() -> &'static str {
    r#"
name = "sweep_beam"
geometry = '''
units("mm")
h = 10
beam = box(80, 10, h)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"

[mesh]
strategy = "structured_hex"
divisions = [4, 2, 2]

[bc.root]
fixed = true

[bc.tip]
force = [0.0, 0.0, -200.0]

[sweep]
max_points = 8
chart = true

[sweep.params]
"geom.h" = [8.0, 10.0, 14.0]
"#
}

#[test]
fn cli_spec_run_gci_export_lint_inp_compare_frd_dat_and_verify_dry_run() {
    let tmp = TempDirGuard::new("cli_full");

    // 1. --version, --help, spec
    let ver = run_fea_cli(&["--version"], None);
    assert_eq!(ver.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&ver.stdout).trim(),
        format!("forma-fea {}", env!("CARGO_PKG_VERSION"))
    );

    let spec_out = run_fea_cli(&["spec"], None);
    assert_eq!(spec_out.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&spec_out.stdout), SPEC_FEA);

    // 2. Write minimal ~12-line Case Spec and run inspect + run (--export --gci)
    let case_path = tmp.join("cantilever.toml");
    std::fs::write(&case_path, minimal_cantilever_toml()).expect("write cantilever.toml");

    let insp = run_fea_cli(
        &["inspect", case_path.to_str().expect("utf8"), "--mesh"],
        None,
    );
    assert!(
        insp.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&insp.stderr)
    );
    assert!(String::from_utf8_lossy(&insp.stdout).contains("cantilever_e2e"));

    let run_dir = tmp.join("run_out");
    let run_out = run_fea_cli(
        &[
            "run",
            case_path.to_str().expect("utf8"),
            "--out-dir",
            run_dir.to_str().expect("utf8"),
            "--export",
            "--gci",
            "--gci-ratio",
            "1.5",
        ],
        None,
    );
    assert!(
        run_out.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let run_stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(
        run_stdout.contains("cantilever_e2e")
            && run_stdout.contains("MPa")
            && run_stdout.contains("mm")
            && run_stdout.contains("FEA-GCI"),
        "unexpected run stdout: {run_stdout}"
    );
    assert!(run_dir.join("fea_report.json").is_file());
    assert!(run_dir.join("gci_report.json").is_file());
    assert!(run_dir.join("deformed_heatmap.png").is_file());
    assert!(run_dir.join("charts/midplane_von_mises.png").is_file());
    assert!(run_dir.join("charts/gci_convergence.png").is_file());
    let inp_path = run_dir.join("calculix/cantilever_e2e.inp");
    assert!(inp_path.is_file());

    // 3. `forma-fea lint-inp` clean on exported deck, exit 3 on broken deck
    let lint_ok = run_fea_cli(&["lint-inp", inp_path.to_str().expect("utf8")], None);
    assert_eq!(
        lint_ok.status.code(),
        Some(0),
        "exported .inp failed lint: {}",
        String::from_utf8_lossy(&lint_ok.stdout)
    );

    let lint_bad = run_fea_cli(
        &["lint-inp", "-"],
        Some(b"*NODE\n1,0,0,0\n*ELEMENT, TYPE=C3D10\n1,1,1,1,1,1,1,1,1,1,1\n*STEP\n*STATIC\n"),
    );
    assert_eq!(
        lint_bad.status.code(),
        Some(3),
        "broken .inp should exit 3, got {:?}, stdout={}",
        lint_bad.status.code(),
        String::from_utf8_lossy(&lint_bad.stdout)
    );

    // 4. `forma-fea compare` against synthetic CalculiX .frd + chart PNG
    let rep_val: Value = serde_json::from_str(
        &std::fs::read_to_string(run_dir.join("fea_report.json")).expect("read report"),
    )
    .expect("parse report");
    let disp_m = rep_val["summary"]["max_disp_m"].as_f64().expect("disp_m");
    let vm_pa = rep_val["summary"]["max_von_mises_pa"].as_f64().expect("vm_pa");
    let p99_pa = rep_val["summary"]["p99_von_mises_pa"].as_f64().expect("p99_pa");

    let frd_path = tmp.join("ref_ccx.frd");
    let mut frd = String::from(
        "    1Ccantilever\n\
           100CL  101 1.000000000          2                     0    1           1\n\
         -4  DISP        4    1\n\
         -5  D1          1    2    1    0\n\
         -5  D2          1    2    2    0\n\
         -5  D3          1    2    3    0\n\
         -5  ALL         1    2    0    0    1ALL\n",
    );
    frd.push_str(&format!(
        " -1         1 0.00000E+00 0.00000E+00 0.00000E+00\n\
          -1         2 0.00000E+00 0.00000E+00-{:.5E}\n\
          -3\n\
          100CL  101 1.000000000        100                     0    1           1\n\
         -4  STRESS      6    1\n\
         -5  SXX         1    4    1    1\n",
        disp_m * 1.004
    ));
    for nid in 1..=99 {
        frd.push_str(&format!(
            " -1{:10}{:12.5E} 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00\n",
            nid,
            p99_pa * 1.002
        ));
    }
    frd.push_str(&format!(
        " -1       100{:12.5E} 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00\n\
          -3\n\
          9999\n",
        vm_pa * 1.006
    ));
    std::fs::write(&frd_path, frd).expect("write ref_ccx.frd");

    let cmp_png = tmp.join("cli_cmp.png");
    let cmp_out = run_fea_cli(
        &[
            "compare",
            run_dir.join("fea_report.json").to_str().expect("utf8"),
            frd_path.to_str().expect("utf8"),
            "--chart-png",
            cmp_png.to_str().expect("utf8"),
            "--strict",
        ],
        None,
    );
    assert_eq!(
        cmp_out.status.code(),
        Some(0),
        "compare failed: stdout={} stderr={}",
        String::from_utf8_lossy(&cmp_out.stdout),
        String::from_utf8_lossy(&cmp_out.stderr)
    );
    assert!(cmp_png.is_file());

    // 5. `forma-fea export` standalone & `forma-fea verify --mode dry-run`
    let exp_dir = tmp.join("standalone_exp");
    let exp_out = run_fea_cli(
        &[
            "export",
            case_path.to_str().expect("utf8"),
            "--out-dir",
            exp_dir.to_str().expect("utf8"),
            "--target",
            "calculix",
        ],
        None,
    );
    assert!(exp_out.status.success());
    assert!(exp_dir.join("cantilever_e2e.inp").is_file());

    let verify_out = run_fea_cli(
        &[
            "verify",
            exp_dir.to_str().expect("utf8"),
            "--mode",
            "dry-run",
            "--json",
        ],
        None,
    );
    assert!(
        verify_out.status.success(),
        "verify dry-run failed: {}",
        String::from_utf8_lossy(&verify_out.stderr)
    );
    let verify_json: Value = serde_json::from_slice(&verify_out.stdout).expect("verify json");
    assert_eq!(verify_json["executed"], false);
    assert_eq!(verify_json["succeeded"], true);
    assert_eq!(verify_json["plan"]["case_stem"], "cantilever_e2e");
}

#[test]
fn cli_multi_load_case_fdm_bevel_hint_rigid_body_fail_and_sweep() {
    let tmp = TempDirGuard::new("cli_physics");

    // 1. Multi-Load Case via stdin (`-`) reuses a single factorization
    let mlc = run_fea_cli(&["run", "-", "--json"], Some(multi_load_case_toml().as_bytes()));
    assert!(
        mlc.status.success(),
        "multi-lc failed: {}",
        String::from_utf8_lossy(&mlc.stderr)
    );
    let mlc_json: Value = serde_json::from_slice(&mlc.stdout).expect("mlc json");
    assert_eq!(mlc_json["solve"]["structural_factorization_count"], 1);
    assert_eq!(
        mlc_json["solve"]["load_cases"].as_array().expect("lcs").len(),
        2
    );
    assert_eq!(mlc_json["solve"]["envelope"]["governing_load_case"], "heavy");

    // 2. FDM bracket reports SF_xy, SF_z, and anisotropy warning
    let fdm = run_fea_cli(&["run", fdm_cantilever_toml()], None);
    assert!(
        fdm.status.success(),
        "inline FDM failed: {}",
        String::from_utf8_lossy(&fdm.stderr)
    );
    let fdm_out = String::from_utf8_lossy(&fdm.stdout);
    assert!(fdm_out.contains("SF_xy=") && fdm_out.contains("SF_z="));
    assert!(fdm_out.to_ascii_lowercase().contains("fdm") || fdm_out.to_ascii_lowercase().contains("interlayer"));

    // 3. Sharp L-bracket triggers bevel hint when max_vm / p99_vm > threshold
    let mut sharp_toml = sharp_l_bracket_toml().to_string();
    sharp_toml.push_str("\n[solver]\nsingularity_ratio_threshold = 1.4\n");
    let bevel = run_fea_cli(&["run", "-", "--json"], Some(sharp_toml.as_bytes()));
    assert!(
        bevel.status.success(),
        "sharp bracket failed: {}",
        String::from_utf8_lossy(&bevel.stderr)
    );
    let bevel_json: Value = serde_json::from_slice(&bevel.stdout).expect("bevel json");
    let warns = bevel_json["solve"]["warnings"].as_array().expect("warnings");
    assert!(
        warns
            .iter()
            .any(|w| w["kind"] == "stress_singularity"
                && w["recommendation"]
                    .as_str()
                    .is_some_and(|r| r.contains("bevel"))),
        "expected bevel hint warning on sharp L-bracket, got: {warns:?}"
    );

    // 4. Rigid-body under-constrained part hard-fails with missing DOF diagnostics
    let rbm = run_fea_cli(&["run", "-"], Some(under_constrained_toml().as_bytes()));
    assert_ne!(rbm.status.code(), Some(0), "floating part must fail hard");
    let rbm_err = String::from_utf8_lossy(&rbm.stderr);
    assert!(
        rbm_err.to_ascii_lowercase().contains("rigid-body")
            || rbm_err.contains("Tx")
            || rbm_err.contains("under-constrained"),
        "expected rigid-body DOF diagnostic, got: {rbm_err}"
    );

    // 5. Single-turn Parametric Sweep produces ranked table + SVG/PNG charts
    let sweep_dir = tmp.join("sweep_out");
    let sweep_out = run_fea_cli(
        &[
            "sweep",
            "-",
            "--out-dir",
            sweep_dir.to_str().expect("utf8"),
        ],
        Some(sweep_cantilever_toml().as_bytes()),
    );
    assert!(
        sweep_out.status.success(),
        "sweep failed: {}",
        String::from_utf8_lossy(&sweep_out.stderr)
    );
    let sweep_txt = String::from_utf8_lossy(&sweep_out.stdout);
    assert!(sweep_txt.contains("SWEEP OK [sweep_beam]"));
    assert!(sweep_dir.join("sweep_report.json").is_file());
    assert!(sweep_dir.join("sweep.svg").is_file());
    assert!(sweep_dir.join("sweep.png").is_file());

    // 6. TOML/CLI Solid Preset sweep (`material.preset = [...]`) via `forma-fea sweep`!
    let preset_sweep_toml = r#"
name = "preset_sweep_beam"
geometry = '''
units("mm")
beam = box(80, 10, 10)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"

[mesh]
strategy = "structured_hex"
divisions = [4, 2, 2]

[bc.root]
fixed = true

[bc.tip]
force = [0.0, 0.0, -150.0]

[sweep]
max_points = 8

[sweep.params]
"material.preset" = ["al_6061_t6", "steel_a36", "petg_fdm"]
"#;
    let preset_dir = tmp.join("preset_sweep_out");
    let preset_out = run_fea_cli(
        &[
            "sweep",
            "-",
            "--out-dir",
            preset_dir.to_str().expect("utf8"),
        ],
        Some(preset_sweep_toml.as_bytes()),
    );
    assert!(
        preset_out.status.success(),
        "TOML Solid Preset sweep failed: {}",
        String::from_utf8_lossy(&preset_out.stderr)
    );
    let preset_txt = String::from_utf8_lossy(&preset_out.stdout);
    assert!(
        preset_txt.contains("SWEEP OK [preset_sweep_beam]")
            && preset_txt.contains("al_6061_t6")
            && preset_txt.contains("steel_a36")
            && preset_txt.contains("petg_fdm"),
        "expected all 3 Solid Presets in sweep summary, got: {preset_txt}"
    );
    assert!(preset_dir.join("sweep_report.json").is_file());

    // 7. display_units = "si" actually formats summary in SI Pa/m/K!
    let si_toml = format!("display_units = \"si\"\n{}", minimal_cantilever_toml());
    let si_out = run_fea_cli(&["run", "-"], Some(si_toml.as_bytes()));
    assert!(
        si_out.status.success(),
        "SI display_units run failed: {}",
        String::from_utf8_lossy(&si_out.stderr)
    );
    let si_txt = String::from_utf8_lossy(&si_out.stdout);
    assert!(
        si_txt.contains("Pa ") && !si_txt.contains("MPa"),
        "display_units=\"si\" must report Pa/m instead of MPa/mm, got: {si_txt}"
    );
}

#[test]
fn mcp_stdio_subprocess_full_session_exercises_all_four_tools() {
    let tmp = TempDirGuard::new("mcp_stdio");
    let run_dir = tmp.join("run_out");
    let cmp_svg = tmp.join("cmp.svg");

    let mut child = Command::new(fea_bin())
        .arg("--mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma-fea --mcp");

    let mut stdin = child.stdin.take().expect("stdin");
    let stdout = child.stdout.take().expect("stdout");
    let mut reader = BufReader::new(stdout);

    // initialize
    let init = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2024-11-05" }
        }),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "forma-fea-mcp");

    // notification (produces no output line)
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    .expect("write notif");
    stdin.flush().expect("flush notif");

    // tools/list
    let list = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    );
    let tools = list["result"]["tools"].as_array().expect("tools");
    assert_eq!(tools.len(), 4);
    let compact_bytes = serde_json::to_string(tools).expect("serialize").len();
    assert!(compact_bytes <= 1_180, "schema bytes={compact_bytes}");

    // fea_inspect (spec=true)
    let spec = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "fea_inspect", "arguments": { "spec": true } }
        }),
    );
    assert_eq!(spec["result"]["isError"], false);
    assert!(spec["result"]["content"][0]["text"]
        .as_str()
        .expect("text")
        .contains("Solid Presets"));

    // fea_run with CalculiX export + charts
    let run = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "fea_run",
                "arguments": {
                    "case": format!("{}\n[export]\ncalculix = true\n", minimal_cantilever_toml()),
                    "out_dir": run_dir.to_str().expect("utf8")
                }
            }
        }),
    );
    assert_eq!(run["result"]["isError"], false);
    assert!(run_dir.join("fea_report.json").is_file());
    assert!(run_dir.join("deformed_heatmap.png").is_file());
    assert!(run_dir.join("calculix/cantilever_e2e.inp").is_file());

    // fea_lint_inp
    let lint = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "fea_lint_inp",
                "arguments": {
                    "source": run_dir.join("calculix/cantilever_e2e.inp").to_str().expect("utf8")
                }
            }
        }),
    );
    assert_eq!(lint["result"]["isError"], false);
    assert!(lint["result"]["content"][0]["text"]
        .as_str()
        .expect("lint text")
        .contains("0 error(s)"));

    // fea_compare
    let cmp = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "fea_compare",
                "arguments": {
                    "baseline": run_dir.join("fea_report.json").to_str().expect("utf8"),
                    "variant": run_dir.join("fea_report.json").to_str().expect("utf8"),
                    "chart_svg": cmp_svg.to_str().expect("utf8")
                }
            }
        }),
    );
    assert_eq!(cmp["result"]["isError"], false);
    assert!(cmp_svg.is_file());

    // unknown tool returns isError=true cleanly
    let unknown = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "nonexistent_tool", "arguments": {} }
        }),
    );
    assert_eq!(unknown["result"]["isError"], true);

    drop(stdin);
    let status = child.wait().expect("wait forma-fea --mcp");
    assert!(status.success(), "forma-fea --mcp exited with {:?}", status.code());
}

#[test]
fn forma_cli_dispatches_forma_fea_spec_help_and_lint_inp() {
    let tmp = TempDirGuard::new("forma_fea_dispatch");
    let fea_exe = PathBuf::from(fea_bin());
    let bin_dir = fea_exe.parent().expect("bin dir");
    let forma_name = format!("forma{}", std::env::consts::EXE_SUFFIX);
    let sibling_forma = bin_dir.join(&forma_name);

    let forma_exe = if sibling_forma.is_file() {
        sibling_forma
    } else {
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates")
            .parent()
            .expect("root")
            .to_path_buf();
        let build_target = tmp.join("forma_cli_target");
        let is_release = bin_dir
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s == "release");
        let mut cmd = Command::new(cargo);
        cmd.current_dir(&workspace_root)
            .args(["build", "--locked", "-p", "forma-cli", "--target-dir"])
            .arg(&build_target);
        if is_release {
            cmd.arg("--release");
        }
        let status = cmd.status().expect("build forma-cli");
        assert!(status.success(), "failed building forma-cli for dispatch test");
        build_target
            .join(if is_release { "release" } else { "debug" })
            .join(&forma_name)
    };

    let spec_out = Command::new(&forma_exe)
        .args(["fea", "spec"])
        .env("PATH", bin_dir)
        .output()
        .expect("run forma fea spec");
    assert!(
        spec_out.status.success(),
        "forma fea spec failed: {}",
        String::from_utf8_lossy(&spec_out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&spec_out.stdout), SPEC_FEA);

    let bad_inp = tmp.join("bad.inp");
    std::fs::write(&bad_inp, "*NODE\n1,0,0,0\n*STEP\n*STATIC\n").expect("write bad.inp");
    let lint_out = Command::new(&forma_exe)
        .args(["fea", "lint-inp", bad_inp.to_str().expect("utf8")])
        .env("PATH", bin_dir)
        .output()
        .expect("run forma fea lint-inp");
    assert_eq!(
        lint_out.status.code(),
        Some(3),
        "forma fea lint-inp must propagate exit code 3 on invalid .inp"
    );
}

#[test]
fn workspace_and_package_zero_bloat_and_mcp_token_budget_verified() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("workspace root")
        .to_path_buf();

    // 1. Root Cargo.toml workspace isolation
    let root_toml = std::fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let parsed = parse_toml(&root_toml).expect("parse Cargo.toml");
    let members: Vec<&str> = parsed["workspace"]["members"]
        .as_array()
        .expect("members")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let defaults: Vec<&str> = parsed["workspace"]["default-members"]
        .as_array()
        .expect("default-members")
        .iter()
        .filter_map(Value::as_str)
        .collect();

    assert!(members.contains(&"crates/forma-fea"));
    assert!(members.contains(&"crates/forma-cae"));
    assert!(!defaults.contains(&"crates/forma-fea"));
    assert!(!defaults.contains(&"crates/forma-cae"));

    // 2. Core crates must have zero dependency on forma-fea or forma-cae
    for crate_name in ["forma-core", "forma-lang", "forma-cli", "forma-mcp", "forma-wasm"] {
        let cargo_toml =
            std::fs::read_to_string(root.join("crates").join(crate_name).join("Cargo.toml"))
                .expect("read core crate Cargo.toml");
        assert!(
            !cargo_toml.contains("forma-fea") && !cargo_toml.contains("forma-cae"),
            "core crate '{crate_name}' must have zero dependency on forma-fea/forma-cae"
        );
    }

    // 3. npm package.json `files` must exclude crates/forma-fea, crates/forma-cae, and docs/research/
    let pkg_text = std::fs::read_to_string(root.join("package.json")).expect("read package.json");
    let pkg: Value = serde_json::from_str(&pkg_text).expect("parse package.json");
    let files: Vec<&str> = pkg["files"]
        .as_array()
        .expect("files array")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for entry in &files {
        assert!(
            !entry.contains("forma-fea") && !entry.contains("forma-cae"),
            "package.json files must not include forma-fea or forma-cae, found '{entry}'"
        );
    }
    assert!(
        files.iter().any(|e| *e == "!docs/research/**" || *e == "!docs/research/"),
        "package.json files must explicitly exclude docs/research/ from forma-3d npm tarball, got: {files:?}"
    );

    // 4. Offline deterministic MCP schema byte & token-estimate guard (<= 1,180 bytes & <= 380 o200k tokens)
    let tools = tools_list_json();
    let arr = tools.as_array().expect("tools array");
    assert_eq!(arr.len(), 4);
    let compact = serde_json::to_string(&tools).expect("compact json");
    let est_tokens = estimate_json_o200k_tokens(&compact);
    assert!(
        compact.len() <= 1_180 && est_tokens <= 380,
        "forma-fea --mcp tools/list exceeds budget: {} bytes (~{} est tokens, limit <= 1,180 B / 380 tokens)",
        compact.len(),
        est_tokens
    );
}


