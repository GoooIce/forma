//! End-to-end integration tests for `forma-cfd` fused pipeline, CLI, opt-in 4-tool MCP server,
//! `forma cfd` addon dispatch, and zero-bloat workspace isolation.

use forma_cfd::mcp::{handle_rpc_request, tools_list_json};
use forma_cfd::pipeline::{
    compare_inputs, inspect_case, run_case, CompareMode, CompareOptions, CompareSource,
    InspectOptions, MeshReportStatus, PipelineStatus, RunOptions,
};
use forma_cfd::spec_doc::SPEC_CFD;
use forma_cfd::toml_lite::parse_toml;
use forma_cfd::{lint_fluent_udf, validate_fluent_msh, CaseSpec};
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
    fn new(prefix: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("{prefix}_{}_{}", std::process::id(), id));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        Self { path: dir }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn assert_valid_png(bytes: &[u8]) {
    assert!(bytes.len() >= 33, "PNG too small: {} bytes", bytes.len());
    assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&bytes[12..16], b"IHDR");
    assert!(bytes.windows(4).any(|w| w == b"IDAT"));
    assert!(bytes.windows(4).any(|w| w == b"IEND"));
}

fn dual_variant_heated_duct_toml() -> &'static str {
    r#"
name = "e2e_heated_duct"

[geometry]
script = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
name = "water"
density = 998.2
viscosity = 1.002e-3
specific_heat = 4182.0
thermal_conductivity = 0.60
reference_temperature = 300.0

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
hook = "inlet_profile"
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[hooks]]
name = "inlet_profile"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "u_avg"
variant = "2.25 * u_avg * max(0.0, (1.0 - (y / half_w) * (y / half_w)) * (1.0 - (z / half_w) * (z / half_w)))"
[hooks.params]
u_avg = 0.015
half_w = 0.02

[[hooks]]
name = "core_heater"
target = "volumetric_source"
field = "heat_source"
baseline = "q_base"
variant = "q_base * boost"
[hooks.params]
q_base = 500000.0
boost = 1.0
[hooks.variant_params]
boost = 2.0

[mesh]
strategy = "structured"
divisions = [10, 6, 6]

[solver]
max_iterations = 400
residual_tolerance = 1e-5
relaxation_u = 0.7
relaxation_p = 0.3
relaxation_t = 0.85

[export]
stl = true
fluent = true
openfoam = true
mpi_ranks = 4

[[charts]]
kind = "residuals"
name = "residuals"
format = "both"
width = 640
height = 400

[[charts]]
kind = "comparison"
name = "ab_metrics"
format = "both"
width = 640
height = 400

[[charts]]
kind = "slice"
name = "midplane_temp"
format = "both"
field = "T"
plane = "xy"
width = 640
height = 400
"#
}

#[test]
fn pipeline_run_case_executes_dual_variant_heated_duct_and_emits_all_artifacts() {
    let tmp = TempDirGuard::new("pipeline_duct");
    let out_dir = tmp.join("out");
    let spec = CaseSpec::from_toml_str(dual_variant_heated_duct_toml()).expect("valid CaseSpec");

    let report = run_case(&spec, Some(&out_dir), &RunOptions::default()).expect("run_case ok");
    assert_eq!(report.status, PipelineStatus::Ok);
    assert_eq!(report.case_name, "e2e_heated_duct");
    assert_eq!(report.mesh.status, MeshReportStatus::Ready);
    assert!(report.mesh.quality.as_ref().expect("quality").passed_gate);

    let base = report.baseline.as_ref().expect("baseline summary");
    let var = report.variant.as_ref().expect("variant summary");
    assert!(base.converged);
    assert!(var.converged);

    let cmp = report.comparison.as_ref().expect("variant comparison");
    let dt = cmp
        .metric("bulk_outlet_temp_k")
        .expect("bulk_outlet_temp_k delta");
    assert!(
        dt.abs_delta > 0.3,
        "variant doubles heating so T_out must increase, got delta={}",
        dt.abs_delta
    );

    let udf_lint = report.udf_lint.as_ref().expect("udf lint status");
    assert!(udf_lint.baseline.is_clean());
    assert!(udf_lint.variant.as_ref().expect("variant lint").is_clean());

    // Multi-solid ASCII STL
    let stl = std::fs::read_to_string(out_dir.join("e2e_heated_duct.stl")).expect("read stl");
    assert!(stl.contains("solid inlet"));
    assert!(stl.contains("solid outlet"));
    assert!(stl.contains("solid wall"));

    // Fluent bundle (.msh, run.jou, dual parallel MPI C UDFs)
    let fluent_dir = out_dir.join("fluent");
    let msh = std::fs::read_to_string(fluent_dir.join("e2e_heated_duct.msh")).expect("read msh");
    let msh_summary = validate_fluent_msh(&msh).expect("valid fluent msh");
    assert_eq!(msh_summary.n_cells, 10 * 6 * 6);
    assert!(fluent_dir.join("run.jou").is_file());
    let base_udf = std::fs::read_to_string(fluent_dir.join("forma_hooks_baseline.c"))
        .expect("read baseline udf");
    let var_udf = std::fs::read_to_string(fluent_dir.join("forma_hooks_variant.c"))
        .expect("read variant udf");
    assert!(lint_fluent_udf(&base_udf).is_clean());
    assert!(lint_fluent_udf(&var_udf).is_clean());

    // OpenFOAM case (baseline + variant)
    let of_dir = out_dir.join("openfoam");
    for rel in [
        "constant/polyMesh/points",
        "constant/polyMesh/faces",
        "constant/polyMesh/owner",
        "constant/polyMesh/neighbour",
        "constant/polyMesh/boundary",
        "0/U",
        "0/p",
        "0/T",
        "constant/transportProperties",
        "system/controlDict",
        "system/fvSchemes",
        "system/fvSolution",
    ] {
        assert!(
            of_dir.join(rel).is_file(),
            "missing OpenFOAM file: {}",
            of_dir.join(rel).display()
        );
    }
    assert!(out_dir.join("openfoam_variant/0/U").is_file());

    // Headless SVG & PNG charts (residuals, comparison, 2D slice)
    let charts_dir = out_dir.join("charts");
    for stem in [
        "residuals",
        "residuals_variant",
        "ab_metrics",
        "midplane_temp",
        "midplane_temp_variant",
    ] {
        let svg = std::fs::read_to_string(charts_dir.join(format!("{stem}.svg")))
            .unwrap_or_else(|e| panic!("missing {stem}.svg: {e}"));
        assert!(svg.starts_with("<svg"), "{stem}.svg must start with <svg");
        let png = std::fs::read(charts_dir.join(format!("{stem}.png")))
            .unwrap_or_else(|e| panic!("missing {stem}.png: {e}"));
        assert_valid_png(&png);
    }

    // Compact summary fits comfortably in ~100-token budget
    let compact = report.format_compact();
    assert!(
        compact.len() < 750,
        "compact summary unexpectedly verbose ({} bytes):\n{compact}",
        compact.len()
    );
    assert!(compact.contains("e2e_heated_duct"));
    assert!(compact.contains("delta("));
}

#[test]
fn pipeline_run_case_handles_mesh_fallback_cleanly_without_panicking() {
    let tmp = TempDirGuard::new("pipeline_fallback");
    let out_dir = tmp.join("fallback_out");
    let toml = r#"
name = "fallback_case"

[geometry]
script = '''
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
density = 998.2
viscosity = 1.002e-3

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.01, 0.0, 0.0]

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[mesh]
strategy = "structured"
divisions = [6, 4, 4]
max_cells = 10
"#;
    let spec = CaseSpec::from_toml_str(toml).expect("valid spec");
    let report = run_case(&spec, Some(&out_dir), &RunOptions::default()).expect("fallback ok");
    assert_eq!(report.status, PipelineStatus::Fallback);
    assert_eq!(report.mesh.status, MeshReportStatus::Fallback);
    assert!(report.mesh.fallback_reason.is_some());
    assert!(report.baseline.is_none());
    assert!(out_dir.join("domain.stl").is_file());
    assert!(out_dir.join("snappyHexMeshDict").is_file());
    assert!(out_dir.join("mesh_fallback.jou").is_file());
    assert!(report.format_compact().contains("FALLBACK"));
}

#[test]
fn pipeline_inspect_and_compare_runs_and_external_tables() {
    let tmp = TempDirGuard::new("pipeline_inspect_cmp");
    let spec = CaseSpec::from_toml_str(dual_variant_heated_duct_toml()).expect("valid spec");
    let stl_out = tmp.join("inspected.stl");
    let insp = inspect_case(
        &spec,
        &InspectOptions {
            base_dir: None,
            include_mesh: true,
            stl_out: Some(stl_out.clone()),
        },
    )
    .expect("inspect_case ok");
    assert!(insp.ok);
    assert_eq!(insp.binding.patches.len(), 3);
    assert_eq!(insp.mesh.as_ref().expect("mesh").status, MeshReportStatus::Ready);
    assert!(stl_out.is_file());

    // Compare two external CSV profiles and write SVG + PNG charts
    let csv_a = "x,u\n0.0,0.0\n0.5,1.0\n1.0,0.0\n";
    let csv_b = "x,u\n0.0,0.0\n0.5,1.15\n1.0,0.0\n";
    let chart_svg = tmp.join("cmp.svg");
    let chart_png = tmp.join("cmp.png");
    let cmp_rep = compare_inputs(
        &CompareSource::Inline {
            name: "screening".into(),
            content: csv_a.into(),
            format_hint: Some("csv".into()),
        },
        Some(&CompareSource::Inline {
            name: "fluent_ref".into(),
            content: csv_b.into(),
            format_hint: Some("csv".into()),
        }),
        &CompareOptions {
            column: None,
            chart_svg: Some(chart_svg.clone()),
            chart_png: Some(chart_png.clone()),
        },
    )
    .expect("compare series ok");
    assert_eq!(cmp_rep.mode, CompareMode::Series);
    let delta = cmp_rep.series_delta.as_ref().expect("series_delta");
    assert!((delta.max_abs_diff - 0.15).abs() < 1e-9);
    assert!(std::fs::read_to_string(&chart_svg)
        .expect("svg")
        .starts_with("<svg"));
    assert_valid_png(&std::fs::read(&chart_png).expect("png"));
}

#[test]
fn mcp_tools_list_exposes_exact_4_compact_tools_and_handles_protocol_lifecycle() {
    let tools = tools_list_json();
    let arr = tools.as_array().expect("tools array");
    let names: Vec<&str> = arr
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    assert_eq!(
        names,
        vec!["cfd_run", "cfd_inspect", "cfd_lint_udf", "cfd_compare"]
    );

    let schema_bytes = serde_json::to_string(&tools).expect("serialize tools").len();
    assert!(
        schema_bytes < 1600,
        "MCP tool schema too large: {schema_bytes} bytes (~{} tokens)",
        schema_bytes / 4
    );
    for tool in arr {
        assert_eq!(
            tool["inputSchema"]["properties"]["verbose"]["type"], "boolean",
            "tool '{}' must expose optional boolean 'verbose' property",
            tool["name"]
        );
    }

    let init = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "protocolVersion": "2024-11-05" }
    }))
    .expect("initialize response");
    assert_eq!(init["result"]["serverInfo"]["name"], "forma-cfd-mcp");
    assert_eq!(
        init["result"]["serverInfo"]["version"],
        env!("CARGO_PKG_VERSION")
    );

    // Notifications must NOT produce a response
    assert!(handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }))
    .is_none());

    let ping = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "ping"
    }))
    .expect("ping response");
    assert_eq!(ping["result"], json!({}));

    let list = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/list"
    }))
    .expect("tools/list response");
    assert_eq!(
        list["result"]["tools"]
            .as_array()
            .expect("tools array")
            .len(),
        4
    );

    let unknown = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "no/such/method"
    }))
    .expect("unknown method error");
    assert_eq!(unknown["error"]["code"], -32601);
}

#[test]
fn mcp_in_process_calls_all_four_tools_end_to_end() {
    let tmp = TempDirGuard::new("mcp_inproc");
    let out_dir = tmp.join("run_out");

    // 1. cfd_inspect (compact default + opt-in verbose JSON)
    let insp_compact_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/call",
        "params": {
            "name": "cfd_inspect",
            "arguments": {
                "case": dual_variant_heated_duct_toml(),
                "mesh": true
            }
        }
    }))
    .expect("cfd_inspect compact response");
    assert_eq!(insp_compact_resp["result"]["isError"], false);
    let insp_compact_text = insp_compact_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("inspect compact text");
    assert!(
        !insp_compact_text.trim_start().starts_with('{'),
        "default cfd_inspect must return compact text, not JSON:\n{insp_compact_text}"
    );
    assert!(
        insp_compact_text.len() < 700,
        "default cfd_inspect too verbose ({} bytes):\n{insp_compact_text}",
        insp_compact_text.len()
    );
    assert!(insp_compact_text.contains("OK case=e2e_heated_duct"));
    assert!(insp_compact_text.contains("mesh=ready"));

    let insp_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 100,
        "method": "tools/call",
        "params": {
            "name": "cfd_inspect",
            "arguments": {
                "case": dual_variant_heated_duct_toml(),
                "mesh": true,
                "verbose": true
            }
        }
    }))
    .expect("cfd_inspect verbose response");
    assert_eq!(insp_resp["result"]["isError"], false);
    let insp_payload: Value = serde_json::from_str(
        insp_resp["result"]["content"][0]["text"]
            .as_str()
            .expect("inspect text"),
    )
    .expect("inspect json");
    assert_eq!(insp_payload["report"]["mesh"]["status"], "ready");
    assert_eq!(
        insp_payload["report"]["binding"]["patches"]
            .as_array()
            .expect("patches")
            .len(),
        3
    );

    // 2. cfd_run (compact default + opt-in verbose JSON)
    let run_compact_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 11,
        "method": "tools/call",
        "params": {
            "name": "cfd_run",
            "arguments": {
                "case": dual_variant_heated_duct_toml(),
                "out_dir": out_dir.to_str().expect("utf8")
            }
        }
    }))
    .expect("cfd_run compact response");
    assert_eq!(run_compact_resp["result"]["isError"], false);
    let run_compact_text = run_compact_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("run compact text");
    assert!(
        !run_compact_text.trim_start().starts_with('{'),
        "default cfd_run must return compact text, not JSON:\n{run_compact_text}"
    );
    assert!(
        run_compact_text.len() < 750,
        "default cfd_run response too large ({} bytes, ~{} tokens):\n{run_compact_text}",
        run_compact_text.len(),
        run_compact_text.len() / 4
    );
    assert!(run_compact_text.contains("CFD OK [e2e_heated_duct]"));
    assert!(run_compact_text.contains("delta(variant vs baseline):"));
    assert!(out_dir.join("baseline_summary.json").is_file());
    assert!(out_dir.join("variant_summary.json").is_file());

    let run_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 110,
        "method": "tools/call",
        "params": {
            "name": "cfd_run",
            "arguments": {
                "case": dual_variant_heated_duct_toml(),
                "out_dir": out_dir.to_str().expect("utf8"),
                "verbose": true
            }
        }
    }))
    .expect("cfd_run verbose response");
    assert_eq!(run_resp["result"]["isError"], false);
    let run_verbose_text = run_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("run verbose text");
    assert!(
        run_compact_text.len() * 3 < run_verbose_text.len(),
        "compact cfd_run ({}B) should be >3x smaller than verbose JSON ({}B)",
        run_compact_text.len(),
        run_verbose_text.len()
    );
    let run_payload: Value = serde_json::from_str(run_verbose_text).expect("run json");
    assert_eq!(run_payload["report"]["status"], "ok");

    // 3. cfd_lint_udf (bad MPI UDF: compact default + verbose JSON)
    let bad_udf = r#"
#include "udf.h"
DEFINE_EXECUTE_AT_END(bad_hook) {
    Domain *d = Get_Domain(1);
    Thread *t;
    cell_t c;
    FILE *fp = fopen("out.csv", "w");
    thread_loop_c(t, d) {
        begin_c_loop(c, t) {
            real vol = C_VOLUME(c, t);
            fprintf(fp, "%g\n", vol);
        } end_c_loop(c, t)
    }
    fclose(fp);
}
"#;
    let lint_compact_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 12,
        "method": "tools/call",
        "params": {
            "name": "cfd_lint_udf",
            "arguments": { "source": bad_udf }
        }
    }))
    .expect("cfd_lint_udf compact response");
    assert_eq!(lint_compact_resp["result"]["isError"], false);
    let lint_compact_text = lint_compact_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("lint compact text");
    assert!(!lint_compact_text.trim_start().starts_with('{'));
    assert!(
        lint_compact_text.len() < 750,
        "compact cfd_lint_udf too large ({} bytes):\n{lint_compact_text}",
        lint_compact_text.len()
    );
    assert!(lint_compact_text.contains("UDF lint FAIL"));
    assert!(lint_compact_text.contains("MPI-"));

    let lint_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 120,
        "method": "tools/call",
        "params": {
            "name": "cfd_lint_udf",
            "arguments": { "source": bad_udf, "verbose": true }
        }
    }))
    .expect("cfd_lint_udf verbose response");
    assert_eq!(lint_resp["result"]["isError"], false);
    let lint_payload: Value = serde_json::from_str(
        lint_resp["result"]["content"][0]["text"]
            .as_str()
            .expect("lint text"),
    )
    .expect("lint json");
    assert_eq!(lint_payload["report"]["passed"], false);
    assert!(lint_payload["report"]["error_count"].as_u64().expect("u64") >= 2);

    // 4. cfd_compare (compact default + verbose JSON + external Fluent .out)
    let chart_svg = tmp.join("mcp_cmp.svg");
    let chart_png = tmp.join("mcp_cmp.png");
    let cmp_compact_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 13,
        "method": "tools/call",
        "params": {
            "name": "cfd_compare",
            "arguments": {
                "baseline": out_dir.join("baseline_summary.json").to_str().expect("utf8"),
                "variant": out_dir.join("variant_summary.json").to_str().expect("utf8"),
                "chart_svg": chart_svg.to_str().expect("utf8"),
                "chart_png": chart_png.to_str().expect("utf8")
            }
        }
    }))
    .expect("cfd_compare compact response");
    assert_eq!(cmp_compact_resp["result"]["isError"], false);
    let cmp_compact_text = cmp_compact_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("cmp compact text");
    assert!(!cmp_compact_text.trim_start().starts_with('{'));
    assert!(
        cmp_compact_text.len() < 750,
        "compact cfd_compare too large ({} bytes):\n{cmp_compact_text}",
        cmp_compact_text.len()
    );
    assert!(cmp_compact_text.contains("chart_svg:"));
    assert!(std::fs::read_to_string(&chart_svg)
        .expect("svg")
        .starts_with("<svg"));
    assert_valid_png(&std::fs::read(&chart_png).expect("png"));

    let cmp_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 130,
        "method": "tools/call",
        "params": {
            "name": "cfd_compare",
            "arguments": {
                "baseline": out_dir.join("baseline_summary.json").to_str().expect("utf8"),
                "variant": out_dir.join("variant_summary.json").to_str().expect("utf8"),
                "verbose": true
            }
        }
    }))
    .expect("cfd_compare verbose response");
    assert_eq!(cmp_resp["result"]["isError"], false);
    let cmp_payload: Value = serde_json::from_str(
        cmp_resp["result"]["content"][0]["text"]
            .as_str()
            .expect("cmp text"),
    )
    .expect("cmp json");
    assert_eq!(cmp_payload["report"]["mode"], "runs");

    // Also test Screening RunSummary vs external Fluent .out table (verbose JSON)
    let fluent_out = "iter continuity x-velocity y-velocity z-velocity energy\n\
                      1 1.0e-1 2.0e-1 1.0e-1 1.0e-1 5.0e-2\n\
                      50 4.0e-6 2.5e-6 1.5e-6 1.2e-6 8.0e-7\n";
    let ext_cmp_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 14,
        "method": "tools/call",
        "params": {
            "name": "cfd_compare",
            "arguments": {
                "baseline": out_dir.join("baseline_summary.json").to_str().expect("utf8"),
                "variant": fluent_out,
                "verbose": true
            }
        }
    }))
    .expect("external cfd_compare response");
    assert_eq!(ext_cmp_resp["result"]["isError"], false);
    let ext_payload: Value = serde_json::from_str(
        ext_cmp_resp["result"]["content"][0]["text"]
            .as_str()
            .expect("ext text"),
    )
    .expect("ext json");
    assert_eq!(ext_payload["report"]["mode"], "run_vs_external");
}

fn cfd_bin() -> &'static str {
    env!("CARGO_BIN_EXE_forma-cfd")
}

fn run_cfd_cli(args: &[&str], stdin_data: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(cfd_bin());
    cmd.args(args);
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn forma-cfd");
    if let Some(bytes) = stdin_data {
        let mut stdin = child.stdin.take().expect("open stdin");
        stdin.write_all(bytes).expect("write stdin");
    }
    child.wait_with_output().expect("wait forma-cfd")
}

#[test]
fn cli_run_single_turn_dual_variant_case_produces_all_artifacts_and_compact_summary() {
    let tmp = TempDirGuard::new("cli_run_e2e");
    let case_path = tmp.join("heated_duct.toml");
    let out_dir = tmp.join("out_compact");
    let out_json_dir = tmp.join("out_json");
    std::fs::write(&case_path, dual_variant_heated_duct_toml()).expect("write case.toml");

    // 1. Compact text mode from file path
    let out = run_cfd_cli(
        &[
            "run",
            case_path.to_str().expect("utf8"),
            "--out-dir",
            out_dir.to_str().expect("utf8"),
        ],
        None,
    );
    assert!(
        out.status.success(),
        "forma-cfd run failed (code={:?}): stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("CFD OK [e2e_heated_duct]"));
    assert!(stdout.contains("delta(variant vs baseline):"));

    // Verify all written artifacts on disk
    let stl = std::fs::read_to_string(out_dir.join("e2e_heated_duct.stl")).expect("stl");
    assert!(stl.contains("solid inlet") && stl.contains("solid outlet") && stl.contains("solid wall"));

    let msh = std::fs::read_to_string(out_dir.join("fluent/e2e_heated_duct.msh")).expect("msh");
    assert_eq!(validate_fluent_msh(&msh).expect("valid msh").n_cells, 360);
    assert!(out_dir.join("fluent/run.jou").is_file());
    let udf_b = std::fs::read_to_string(out_dir.join("fluent/forma_hooks_baseline.c")).expect("udf b");
    let udf_v = std::fs::read_to_string(out_dir.join("fluent/forma_hooks_variant.c")).expect("udf v");
    assert!(lint_fluent_udf(&udf_b).is_clean());
    assert!(lint_fluent_udf(&udf_v).is_clean());

    assert!(out_dir.join("openfoam/constant/polyMesh/boundary").is_file());
    assert!(out_dir.join("openfoam/0/U").is_file());
    assert!(out_dir.join("openfoam/0/T").is_file());
    assert!(out_dir.join("openfoam/system/controlDict").is_file());

    assert!(std::fs::read_to_string(out_dir.join("charts/residuals.svg"))
        .expect("res svg")
        .starts_with("<svg"));
    assert_valid_png(&std::fs::read(out_dir.join("charts/residuals.png")).expect("res png"));
    assert!(std::fs::read_to_string(out_dir.join("charts/ab_metrics.svg"))
        .expect("cmp svg")
        .starts_with("<svg"));
    assert_valid_png(&std::fs::read(out_dir.join("charts/ab_metrics.png")).expect("cmp png"));
    assert!(std::fs::read_to_string(out_dir.join("charts/midplane_temp.svg"))
        .expect("slice svg")
        .starts_with("<svg"));
    assert_valid_png(&std::fs::read(out_dir.join("charts/midplane_temp.png")).expect("slice png"));

    // 2. Stdin (`-`) + `--no-solve --no-charts --json`
    let out_j = run_cfd_cli(
        &[
            "run",
            "-",
            "--out-dir",
            out_json_dir.to_str().expect("utf8"),
            "--no-solve",
            "--no-charts",
            "--json",
        ],
        Some(dual_variant_heated_duct_toml().as_bytes()),
    );
    assert!(
        out_j.status.success(),
        "stdin run failed: {}",
        String::from_utf8_lossy(&out_j.stderr)
    );
    let parsed: Value = serde_json::from_slice(&out_j.stdout).expect("valid JSON");
    assert_eq!(parsed["status"], "ok");
    assert!(parsed["baseline"].is_null());
    assert!(out_json_dir.join("fluent/run.jou").is_file());
    assert!(!out_json_dir.join("charts").exists());
}

#[test]
fn cli_inspect_lint_udf_compare_export_and_verify_subcommands() {
    let tmp = TempDirGuard::new("cli_subcmds");
    let case_path = tmp.join("case.toml");
    std::fs::write(&case_path, dual_variant_heated_duct_toml()).expect("write case.toml");

    // 1. inspect --mesh --stl --json
    let stl_out = tmp.join("insp.stl");
    let insp = run_cfd_cli(
        &[
            "inspect",
            case_path.to_str().expect("utf8"),
            "--mesh",
            "--stl",
            stl_out.to_str().expect("utf8"),
            "--json",
        ],
        None,
    );
    assert!(insp.status.success());
    let insp_json: Value = serde_json::from_slice(&insp.stdout).expect("inspect json");
    assert_eq!(insp_json["mesh"]["status"], "ready");
    assert!(stl_out.is_file());

    // 2. lint-udf (clean -> exit 0, buggy -> non-zero exit code)
    let clean_c = r#"
#include "udf.h"
DEFINE_PROFILE(inlet_vel, t, i) {
#if !RP_HOST
    face_t f;
    begin_f_loop(f, t) {
        F_PROFILE(f, t, i) = 0.02;
    } end_f_loop(f, t)
#endif
}
"#;
    let bad_c = r#"
#include "udf.h"
DEFINE_EXECUTE_AT_END(bad_hook) {
    Domain *d = Get_Domain(1);
    Thread *t;
    cell_t c;
    FILE *fp = fopen("bad.csv", "w");
    thread_loop_c(t, d) {
        begin_c_loop(c, t) {
            fprintf(fp, "%g\n", C_VOLUME(c, t));
        } end_c_loop(c, t)
    }
    fclose(fp);
}
"#;
    let clean_path = tmp.join("clean.c");
    let bad_path = tmp.join("bad.c");
    std::fs::write(&clean_path, clean_c).expect("write clean.c");
    std::fs::write(&bad_path, bad_c).expect("write bad.c");

    let lint_ok = run_cfd_cli(&["lint-udf", clean_path.to_str().expect("utf8")], None);
    assert_eq!(lint_ok.status.code(), Some(0));

    let lint_fail = run_cfd_cli(&["lint-udf", bad_path.to_str().expect("utf8"), "--json"], None);
    assert_ne!(
        lint_fail.status.code(),
        Some(0),
        "lint-udf MUST exit non-zero on lint errors"
    );
    let lint_json: Value = serde_json::from_slice(&lint_fail.stdout).expect("lint json");
    assert_eq!(lint_json["passed"], false);

    let lint_stdin = run_cfd_cli(&["lint-udf", "-"], Some(clean_c.as_bytes()));
    assert_eq!(lint_stdin.status.code(), Some(0));

    // 3. export --target fluent & openfoam
    let exp_of = tmp.join("exp_openfoam");
    let exp_out = run_cfd_cli(
        &[
            "export",
            case_path.to_str().expect("utf8"),
            "--out-dir",
            exp_of.to_str().expect("utf8"),
            "--target",
            "openfoam",
            "--variant",
            "variant",
            "--json",
        ],
        None,
    );
    assert!(
        exp_out.status.success(),
        "export failed: {}",
        String::from_utf8_lossy(&exp_out.stderr)
    );
    assert!(exp_of.join("constant/polyMesh/points").is_file());
    assert!(exp_of.join("0/U").is_file());

    // 4. verify --backend openfoam --mode dry-run & fluent --ssh-host
    let ver_of = run_cfd_cli(
        &[
            "verify",
            exp_of.to_str().expect("utf8"),
            "--backend",
            "openfoam",
            "--mode",
            "dry-run",
            "--json",
        ],
        None,
    );
    assert!(
        ver_of.status.success(),
        "verify dry-run failed: {}",
        String::from_utf8_lossy(&ver_of.stderr)
    );
    let ver_json: Value = serde_json::from_slice(&ver_of.stdout).expect("verify json");
    assert_eq!(ver_json["executed"], false);
    assert_eq!(ver_json["succeeded"], true);

    let ver_ssh = run_cfd_cli(
        &[
            "verify",
            exp_of.to_str().expect("utf8"),
            "--backend",
            "fluent",
            "--mode",
            "dry-run",
            "--ssh-host",
            "hpc.example.org",
            "--json",
        ],
        None,
    );
    assert!(ver_ssh.status.success());
    let ver_ssh_json: Value = serde_json::from_slice(&ver_ssh.stdout).expect("verify ssh json");
    assert!(ver_ssh_json["plan"]["required_tools"]
        .as_array()
        .expect("tools")
        .iter()
        .any(|v| v == "ssh"));

    // 5. compare on two CSVs with chart output
    let csv_a = tmp.join("a.csv");
    let csv_b = tmp.join("b.csv");
    std::fs::write(&csv_a, "x,u\n0,0\n0.5,1.0\n1,0\n").expect("write a.csv");
    std::fs::write(&csv_b, "x,u\n0,0\n0.5,1.2\n1,0\n").expect("write b.csv");
    let cmp_svg = tmp.join("cli_cmp.svg");
    let cmp_png = tmp.join("cli_cmp.png");
    let cmp_out = run_cfd_cli(
        &[
            "compare",
            csv_a.to_str().expect("utf8"),
            csv_b.to_str().expect("utf8"),
            "--chart-svg",
            cmp_svg.to_str().expect("utf8"),
            "--chart-png",
            cmp_png.to_str().expect("utf8"),
            "--json",
        ],
        None,
    );
    assert!(cmp_out.status.success());
    let cmp_json: Value = serde_json::from_slice(&cmp_out.stdout).expect("cmp json");
    assert_eq!(cmp_json["mode"], "series");
    assert!(cmp_svg.is_file());
    assert_valid_png(&std::fs::read(&cmp_png).expect("cmp png"));
}

#[test]
fn mcp_live_stdio_subprocess_runs_initialize_list_and_all_four_tools() {
    let tmp = TempDirGuard::new("mcp_stdio");
    let out_dir = tmp.join("stdio_run_out");
    let cmp_svg = tmp.join("stdio_cmp.svg");

    let mut child = Command::new(cfd_bin())
        .arg("--mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma-cfd --mcp");

    let mut stdin = child.stdin.take().expect("mcp stdin");
    let stdout = child.stdout.take().expect("mcp stdout");
    let mut reader = BufReader::new(stdout);

    let send_and_recv = |stdin: &mut std::process::ChildStdin,
                         reader: &mut BufReader<std::process::ChildStdout>,
                         req: &Value|
     -> Value {
        let line = serde_json::to_string(req).expect("serialize req");
        writeln!(stdin, "{line}").expect("write req");
        stdin.flush().expect("flush req");
        let mut resp_line = String::new();
        let n = reader.read_line(&mut resp_line).expect("read resp line");
        assert!(n > 0, "unexpected EOF from forma-cfd --mcp");
        serde_json::from_str(resp_line.trim()).expect("parse resp json")
    };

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
    assert_eq!(init["result"]["serverInfo"]["name"], "forma-cfd-mcp");

    // notifications/initialized (no response expected)
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    .expect("write notification");
    stdin.flush().expect("flush notification");

    // tools/list
    let list = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
    );
    let tools = list["result"]["tools"].as_array().expect("tools array");
    let tool_names: Vec<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().expect("name"))
        .collect();
    assert_eq!(
        tool_names,
        vec!["cfd_run", "cfd_inspect", "cfd_lint_udf", "cfd_compare"]
    );
    let schema_bytes = serde_json::to_string(&list["result"]["tools"])
        .expect("serialize tools")
        .len();
    assert!(schema_bytes < 1600, "schema bytes too large: {schema_bytes}");

    // tools/call: cfd_inspect(spec=true) over live stdio
    let spec_call = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 25,
            "method": "tools/call",
            "params": {
                "name": "cfd_inspect",
                "arguments": { "spec": true }
            }
        }),
    );
    assert_eq!(spec_call["result"]["isError"], false);
    assert_eq!(
        spec_call["result"]["content"][0]["text"].as_str().expect("spec text"),
        SPEC_CFD
    );

    // tools/call: cfd_inspect (compact default)
    let insp = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "cfd_inspect",
                "arguments": { "case": dual_variant_heated_duct_toml(), "mesh": true }
            }
        }),
    );
    assert_eq!(insp["result"]["isError"], false);
    let insp_text = insp["result"]["content"][0]["text"].as_str().expect("text");
    assert!(insp_text.contains("OK case=e2e_heated_duct") && insp_text.len() < 700);

    // tools/call: cfd_run (compact default)
    let run = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "cfd_run",
                "arguments": {
                    "case": dual_variant_heated_duct_toml(),
                    "out_dir": out_dir.to_str().expect("utf8")
                }
            }
        }),
    );
    assert_eq!(run["result"]["isError"], false);
    let run_text = run["result"]["content"][0]["text"].as_str().expect("text");
    assert!(run_text.contains("CFD OK [e2e_heated_duct]") && run_text.len() < 750);
    assert!(out_dir.join("fluent/forma_hooks_baseline.c").is_file());

    // tools/call: cfd_lint_udf (compact default + verbose JSON on generated Fluent UDF file)
    let lint_compact = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "cfd_lint_udf",
                "arguments": {
                    "source": out_dir.join("fluent/forma_hooks_baseline.c").to_str().expect("utf8")
                }
            }
        }),
    );
    assert_eq!(lint_compact["result"]["isError"], false);
    let lint_text = lint_compact["result"]["content"][0]["text"]
        .as_str()
        .expect("lint compact text");
    assert!(lint_text.contains("UDF lint OK: 0 errors, 0 warnings") && lint_text.len() < 300);

    let lint = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 50,
            "method": "tools/call",
            "params": {
                "name": "cfd_lint_udf",
                "arguments": {
                    "source": out_dir.join("fluent/forma_hooks_baseline.c").to_str().expect("utf8"),
                    "verbose": true
                }
            }
        }),
    );
    assert_eq!(lint["result"]["isError"], false);
    let lint_json: Value = serde_json::from_str(
        lint["result"]["content"][0]["text"]
            .as_str()
            .expect("lint text"),
    )
    .expect("lint payload");
    assert_eq!(lint_json["report"]["passed"], true);
    assert_eq!(lint_json["report"]["error_count"], 0);

    // tools/call: cfd_compare
    let cmp = send_and_recv(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "cfd_compare",
                "arguments": {
                    "baseline": out_dir.join("baseline_summary.json").to_str().expect("utf8"),
                    "variant": out_dir.join("variant_summary.json").to_str().expect("utf8"),
                    "chart_svg": cmp_svg.to_str().expect("utf8")
                }
            }
        }),
    );
    assert_eq!(cmp["result"]["isError"], false);
    assert!(cmp_svg.is_file());

    drop(stdin);
    let status = child.wait().expect("wait forma-cfd --mcp");
    assert!(status.success(), "forma-cfd --mcp exited with {:?}", status.code());
}

#[test]
fn forma_cli_dispatches_forma_cfd_help_and_lint_udf() {
    let tmp = TempDirGuard::new("forma_dispatch");
    let cfd_exe = PathBuf::from(cfd_bin());
    let bin_dir = cfd_exe.parent().expect("bin dir");
    let forma_name = format!("forma{}", std::env::consts::EXE_SUFFIX);
    let sibling_forma = bin_dir.join(&forma_name);

    let forma_exe = if sibling_forma.is_file() {
        sibling_forma
    } else {
        // Build `forma-cli` into an isolated target dir if not already present alongside `forma-cfd`.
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

    // Place `forma-cfd` directory on PATH so `forma cfd ...` resolves our exact built binary.
    let help_out = Command::new(&forma_exe)
        .args(["cfd", "--help"])
        .env("PATH", bin_dir)
        .output()
        .expect("run forma cfd --help");
    assert!(
        help_out.status.success(),
        "forma cfd --help failed: stderr={}",
        String::from_utf8_lossy(&help_out.stderr)
    );
    let help_text = String::from_utf8_lossy(&help_out.stdout);
    assert!(help_text.contains("forma-cfd") && help_text.contains("lint-udf"));

    // Dispatch `forma cfd spec` and verify it emits the compact zero-shot Case Spec guide.
    let spec_out = Command::new(&forma_exe)
        .args(["cfd", "spec"])
        .env("PATH", bin_dir)
        .output()
        .expect("run forma cfd spec");
    assert!(
        spec_out.status.success(),
        "forma cfd spec failed: stderr={}",
        String::from_utf8_lossy(&spec_out.stderr)
    );
    let spec_text = String::from_utf8_lossy(&spec_out.stdout);
    assert_eq!(spec_text, SPEC_CFD);
    assert!(spec_text.contains("fluid =") && spec_text.contains("[bc.") && spec_text.contains("parabolic("));

    // Dispatch `forma cfd sweep` on a minimal sweep Case Spec.
    let sweep_path = tmp.join("dispatch_sweep.toml");
    std::fs::write(&sweep_path, minimal_sweep_duct_toml()).expect("write dispatch_sweep.toml");
    let sweep_out = Command::new(&forma_exe)
        .args(["cfd", "sweep", sweep_path.to_str().expect("utf8"), "--no-chart"])
        .env("PATH", bin_dir)
        .output()
        .expect("run forma cfd sweep");
    assert!(
        sweep_out.status.success(),
        "forma cfd sweep failed: stderr={}",
        String::from_utf8_lossy(&sweep_out.stderr)
    );
    let sweep_text = String::from_utf8_lossy(&sweep_out.stdout);
    assert!(sweep_text.contains("SWEEP OK [min_sweep_duct]"));

    // Dispatch `forma cfd lint-udf` on a buggy UDF and verify non-zero exit propagation.
    let bad_path = tmp.join("dispatch_bad.c");
    std::fs::write(
        &bad_path,
        "#include \"udf.h\"\nDEFINE_EXECUTE_AT_END(x){FILE *f=fopen(\"a\",\"w\");fclose(f);}\n",
    )
    .expect("write bad udf");
    let lint_out = Command::new(&forma_exe)
        .args(["cfd", "lint-udf", bad_path.to_str().expect("utf8")])
        .env("PATH", bin_dir)
        .output()
        .expect("run forma cfd lint-udf");
    assert_ne!(
        lint_out.status.code(),
        Some(0),
        "forma cfd lint-udf must propagate non-zero exit code on lint error"
    );
}

#[test]
fn workspace_zero_bloat_isolation_verified() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("workspace root")
        .to_path_buf();

    let root_toml = std::fs::read_to_string(root.join("Cargo.toml")).expect("read root Cargo.toml");
    let parsed = parse_toml(&root_toml).expect("parse root Cargo.toml");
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

    assert!(members.contains(&"crates/forma-cfd"));
    assert!(!defaults.contains(&"crates/forma-cfd"));

    for crate_name in ["forma-core", "forma-lang", "forma-cli", "forma-mcp", "forma-wasm"] {
        let cargo_toml =
            std::fs::read_to_string(root.join("crates").join(crate_name).join("Cargo.toml"))
                .expect("read core crate Cargo.toml");
        assert!(
            !cargo_toml.contains("forma-cfd"),
            "core crate '{crate_name}' must have zero dependency on forma-cfd"
        );
    }
}

#[test]
fn cli_version_openfoam_table_compare_and_mcp_subcommand_alias() {
    let tmp = TempDirGuard::new("cli_edges");

    // --version matches Cargo package version
    let ver = run_cfd_cli(&["--version"], None);
    assert_eq!(ver.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&ver.stdout).trim(),
        format!("forma-cfd {}", env!("CARGO_PKG_VERSION"))
    );

    // Run once to get PipelineReport JSON and baseline_summary.json
    let case_path = tmp.join("case.toml");
    let run_dir = tmp.join("run_out");
    std::fs::write(&case_path, dual_variant_heated_duct_toml()).expect("write case");
    let run_out = run_cfd_cli(
        &[
            "run",
            case_path.to_str().expect("utf8"),
            "--out-dir",
            run_dir.to_str().expect("utf8"),
            "--no-export",
            "--no-charts",
            "--json",
        ],
        None,
    );
    assert!(run_out.status.success());
    let report_path = tmp.join("pipeline_report.json");
    std::fs::write(&report_path, &run_out.stdout).expect("write report json");

    // Single-file PipelineReport comparison
    let single_cmp = run_cfd_cli(
        &["compare", report_path.to_str().expect("utf8"), "--json"],
        None,
    );
    assert!(single_cmp.status.success());
    let single_json: Value = serde_json::from_slice(&single_cmp.stdout).expect("single cmp json");
    assert_eq!(single_json["mode"], "runs");

    // OpenFOAM postProcessing residuals.dat vs Screening Solver RunSummary JSON
    let of_table = tmp.join("residuals.dat");
    std::fs::write(
        &of_table,
        "# Residuals\n# Time p_final Ux_final Uy_final Uz_final T_final\n10 1.0e-3 2.0e-3 1.0e-3 1.0e-3 5.0e-4\n50 2.0e-6 1.5e-6 1.0e-6 1.0e-6 8.0e-7\n",
    )
    .expect("write residuals.dat");
    let of_cmp_svg = tmp.join("of_cmp.svg");
    let of_cmp = run_cfd_cli(
        &[
            "compare",
            run_dir.join("baseline_summary.json").to_str().expect("utf8"),
            of_table.to_str().expect("utf8"),
            "--chart-svg",
            of_cmp_svg.to_str().expect("utf8"),
            "--json",
        ],
        None,
    );
    assert!(
        of_cmp.status.success(),
        "OpenFOAM compare failed: {}",
        String::from_utf8_lossy(&of_cmp.stderr)
    );
    let of_json: Value = serde_json::from_slice(&of_cmp.stdout).expect("of cmp json");
    assert_eq!(of_json["mode"], "run_vs_external");
    assert!(of_cmp_svg.is_file());

    // `forma-cfd mcp` alias + JSON-RPC parse error (-32700)
    let mcp_out = run_cfd_cli(
        &["mcp"],
        Some(b"not-valid-json\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n"),
    );
    assert!(mcp_out.status.success());
    let lines: Vec<&str> = std::str::from_utf8(&mcp_out.stdout)
        .expect("utf8")
        .lines()
        .collect();
    assert_eq!(lines.len(), 2);
    let err_resp: Value = serde_json::from_str(lines[0]).expect("parse err resp");
    assert_eq!(err_resp["error"]["code"], -32700);
    let ping_resp: Value = serde_json::from_str(lines[1]).expect("ping resp");
    assert_eq!(ping_resp["result"], json!({}));
}

#[test]
fn cli_spec_prints_zero_shot_reference_and_rejects_extra_args() {
    let out = run_cfd_cli(&["spec"], None);
    assert_eq!(
        out.status.code(),
        Some(0),
        "forma-cfd spec failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout, SPEC_CFD);
    assert!(stdout.contains("fluid ="));
    assert!(stdout.contains("[bc."));
    assert!(stdout.contains("parabolic("));
    assert!(stdout.len() <= 2000);

    let bad = run_cfd_cli(&["spec", "--unexpected"], None);
    assert_eq!(bad.status.code(), Some(2));
}

fn minimal_heated_duct_toml() -> &'static str {
    r#"name = "min_heated_duct"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''
fluid = "water"
charts = "auto"
[bc.inlet]
u = "parabolic(0.002)"
T = 300.0
[bc.outlet]
p = 0.0
[bc.heater]
q = 2500.0
"#
}

#[test]
fn cli_run_with_gci_emits_compact_summary_json_field_and_persisted_report() {
    let tmp = TempDirGuard::new("cli_run_gci");
    let case_path = tmp.join("min_duct.toml");
    let out_dir = tmp.join("gci_out");
    std::fs::write(&case_path, minimal_heated_duct_toml()).expect("write min_duct.toml");

    // 1. Compact text mode with --gci and --out-dir persists gci_report.json
    let out = run_cfd_cli(
        &[
            "run",
            case_path.to_str().expect("utf8"),
            "--out-dir",
            out_dir.to_str().expect("utf8"),
            "--no-export",
            "--no-charts",
            "--gci",
        ],
        None,
    );
    assert!(
        out.status.success(),
        "forma-cfd run --gci failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("CFD OK [min_heated_duct]") || stdout.contains("CFD WARN [min_heated_duct]"),
        "missing run summary header:\n{stdout}"
    );
    assert!(stdout.contains("GCI "), "missing GCI summary:\n{stdout}");
    assert!(stdout.contains("dP:"), "missing GCI dP metric:\n{stdout}");
    assert!(stdout.contains("T_out:"), "missing GCI T_out metric:\n{stdout}");

    let gci_file = out_dir.join("gci_report.json");
    assert!(gci_file.is_file(), "expected gci_report.json in out_dir");
    let gci_persisted: Value =
        serde_json::from_str(&std::fs::read_to_string(&gci_file).expect("read gci_report.json"))
            .expect("valid gci_report.json");
    assert_eq!(gci_persisted["case_name"], "min_heated_duct");
    assert_eq!(gci_persisted["levels"].as_array().expect("levels").len(), 3);

    // 2. JSON mode with explicit --gci-ratio and --gci-target overrides
    let out_j = run_cfd_cli(
        &[
            "run",
            "-",
            "--no-export",
            "--no-charts",
            "--gci",
            "--gci-ratio",
            "1.35",
            "--gci-target",
            "4.0",
            "--json",
        ],
        Some(minimal_heated_duct_toml().as_bytes()),
    );
    assert!(
        out_j.status.success(),
        "forma-cfd run --gci --json failed: stderr={}",
        String::from_utf8_lossy(&out_j.stderr)
    );
    let rep_j: Value = serde_json::from_slice(&out_j.stdout).expect("parse run --gci json");
    let gci_obj = rep_j.get("gci").expect("json must include gci field");
    assert!((gci_obj["requested_refinement_ratio"].as_f64().expect("ratio") - 1.35).abs() < 1e-9);
    assert!((gci_obj["target_gci_pct"].as_f64().expect("target") - 4.0).abs() < 1e-9);
    assert_eq!(gci_obj["levels"].as_array().expect("levels").len(), 3);
    assert!(gci_obj["metrics"].as_array().expect("metrics").len() >= 3);

    // 3. Honors [gci] defaults in CaseSpec when --gci is passed without overrides
    let with_gci_cfg = format!(
        "{}\n[gci]\nrefinement_ratio = 1.4\ntarget_gci_pct = 3.5\n",
        minimal_heated_duct_toml()
    );
    let out_cfg = run_cfd_cli(
        &["run", "-", "--no-export", "--no-charts", "--gci", "--json"],
        Some(with_gci_cfg.as_bytes()),
    );
    assert!(out_cfg.status.success());
    let rep_cfg: Value = serde_json::from_slice(&out_cfg.stdout).expect("parse gci cfg json");
    assert!(
        (rep_cfg["gci"]["requested_refinement_ratio"]
            .as_f64()
            .expect("ratio")
            - 1.4)
            .abs()
            < 1e-9
    );
    assert!(
        (rep_cfg["gci"]["target_gci_pct"].as_f64().expect("target") - 3.5).abs() < 1e-9
    );

    // 4. Omitting --gci leaves `gci` absent from JSON (100% backward compatible)
    let out_no_gci = run_cfd_cli(
        &["run", "-", "--no-export", "--no-charts", "--json"],
        Some(with_gci_cfg.as_bytes()),
    );
    assert!(out_no_gci.status.success());
    let rep_no_gci: Value = serde_json::from_slice(&out_no_gci.stdout).expect("parse no-gci json");
    assert!(
        rep_no_gci.get("gci").is_none(),
        "gci field must be omitted when --gci is not passed"
    );
}

fn minimal_sweep_duct_toml() -> &'static str {
    r#"name = "min_sweep_duct"
geometry = '''
duct = box(0.20, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
  | tag("heater", faces="min_z")
'''
fluid = "water"
[bc.inlet]
u = "parabolic(0.005)"
T = 300.0
[bc.outlet]
p = 0.0
[bc.heater]
q = 10000.0
[mesh]
divisions = [8, 5, 5]
[sweep]
max_points = 8
[sweep.params]
"bc.heater.q" = [10000.0, 20000.0, 30000.0]
"#
}

#[test]
fn cli_sweep_runs_parametric_table_charts_json_and_max_points_cap() {
    let tmp = TempDirGuard::new("cli_sweep");
    let case_path = tmp.join("sweep_duct.toml");
    let out_dir = tmp.join("sweep_out");
    let out_no_chart = tmp.join("sweep_no_chart");
    std::fs::write(&case_path, minimal_sweep_duct_toml()).expect("write sweep_duct.toml");

    // 1. Default compact Markdown output + persisted JSON + SVG/PNG trend charts
    let out = run_cfd_cli(
        &[
            "sweep",
            case_path.to_str().expect("utf8"),
            "--out-dir",
            out_dir.to_str().expect("utf8"),
        ],
        None,
    );
    assert!(
        out.status.success(),
        "forma-cfd sweep failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("SWEEP OK [min_sweep_duct]"), "stdout:\n{stdout}");
    assert!(stdout.contains("| # |"), "missing Markdown table:\n{stdout}");
    assert!(stdout.contains("best:"), "missing rankings line:\n{stdout}");
    assert!(stdout.contains("sweep_report.json"), "missing artifact path:\n{stdout}");

    assert!(out_dir.join("sweep_report.json").is_file());
    let svg = std::fs::read_to_string(out_dir.join("charts/sweep_trend.svg")).expect("read svg");
    assert!(svg.starts_with("<svg"));
    assert_valid_png(&std::fs::read(out_dir.join("charts/sweep_trend.png")).expect("read png"));

    // 2. Stdin (`-`) + `--no-chart` + `--max-points 4` + `--json`
    let out_j = run_cfd_cli(
        &[
            "sweep",
            "-",
            "--out-dir",
            out_no_chart.to_str().expect("utf8"),
            "--max-points",
            "4",
            "--no-chart",
            "--json",
        ],
        Some(minimal_sweep_duct_toml().as_bytes()),
    );
    assert!(
        out_j.status.success(),
        "forma-cfd sweep --json failed: stderr={}",
        String::from_utf8_lossy(&out_j.stderr)
    );
    let rep: Value = serde_json::from_slice(&out_j.stdout).expect("valid SweepReport JSON");
    assert_eq!(rep["case_name"], "min_sweep_duct");
    assert_eq!(rep["total_points"], 3);
    assert_eq!(rep["converged_points"], 3);
    assert_eq!(rep["points"].as_array().expect("points").len(), 3);
    assert!(rep["rankings"]["best_max_temp_out"].is_u64());
    assert!(out_no_chart.join("sweep_report.json").is_file());
    assert!(!out_no_chart.join("charts").exists());

    // 3. Exceeding --max-points fails cleanly
    let capped = run_cfd_cli(
        &["sweep", "-", "--max-points", "2"],
        Some(minimal_sweep_duct_toml().as_bytes()),
    );
    assert!(!capped.status.success());
    let err_msg = String::from_utf8_lossy(&capped.stderr);
    assert!(err_msg.contains("max_points"), "stderr={err_msg}");
}

#[test]
fn mcp_v2_supports_spec_lookup_gci_and_sweep_within_4_compact_tools() {
    let tmp = TempDirGuard::new("mcp_v2");
    let gci_dir = tmp.join("mcp_gci");
    let sweep_dir = tmp.join("mcp_sweep");

    // 1. tools/list stays at exact 4 compact tools with new optional properties
    let tools = tools_list_json();
    let arr = tools.as_array().expect("tools array");
    let names: Vec<&str> = arr
        .iter()
        .map(|t| t["name"].as_str().expect("name"))
        .collect();
    assert_eq!(
        names,
        vec!["cfd_run", "cfd_inspect", "cfd_lint_udf", "cfd_compare"]
    );
    let schema_bytes = serde_json::to_string(&tools).expect("serialize").len();
    assert!(
        schema_bytes < 1600,
        "MCP v2 tool schema too large: {schema_bytes} bytes (~{} tokens)",
        schema_bytes / 4
    );
    assert_eq!(arr[0]["inputSchema"]["properties"]["gci"]["type"], "boolean");
    assert_eq!(arr[0]["inputSchema"]["properties"]["sweep"]["type"], "boolean");
    assert_eq!(
        arr[0]["inputSchema"]["properties"]["sweep_params"]["type"],
        "object"
    );
    assert_eq!(arr[1]["inputSchema"]["properties"]["spec"]["type"], "boolean");

    // 2. cfd_inspect(spec=true) returns SPEC_CFD without requiring `case`
    let spec_resp = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 201,
        "method": "tools/call",
        "params": {
            "name": "cfd_inspect",
            "arguments": { "spec": true }
        }
    }))
    .expect("cfd_inspect spec response");
    assert_eq!(spec_resp["result"]["isError"], false);
    let spec_text = spec_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("spec text");
    assert_eq!(spec_text, SPEC_CFD);

    // 3. cfd_run with minimal case + gci=true (compact + persisted gci_report.json + verbose JSON)
    let fast_gci_case = format!("{}\n[mesh]\ndivisions = [8, 5, 5]\n", minimal_heated_duct_toml());
    let gci_compact = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 202,
        "method": "tools/call",
        "params": {
            "name": "cfd_run",
            "arguments": {
                "case": fast_gci_case,
                "out_dir": gci_dir.to_str().expect("utf8"),
                "export": false,
                "charts": false,
                "gci": true,
                "gci_ratio": 1.4,
                "gci_target": 5.0
            }
        }
    }))
    .expect("cfd_run gci compact response");
    assert_eq!(gci_compact["result"]["isError"], false);
    let gci_text = gci_compact["result"]["content"][0]["text"]
        .as_str()
        .expect("gci compact text");
    assert!(!gci_text.trim_start().starts_with('{'));
    assert!(gci_text.contains("CFD "), "missing run summary:\n{gci_text}");
    assert!(gci_text.contains("GCI "), "missing GCI summary:\n{gci_text}");
    assert!(gci_dir.join("gci_report.json").is_file());

    let gci_verbose = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 203,
        "method": "tools/call",
        "params": {
            "name": "cfd_run",
            "arguments": {
                "case": fast_gci_case,
                "export": false,
                "charts": false,
                "gci": true,
                "gci_ratio": 1.4,
                "verbose": true
            }
        }
    }))
    .expect("cfd_run gci verbose response");
    assert_eq!(gci_verbose["result"]["isError"], false);
    let gci_payload: Value = serde_json::from_str(
        gci_verbose["result"]["content"][0]["text"]
            .as_str()
            .expect("gci verbose text"),
    )
    .expect("gci verbose json");
    assert_eq!(
        gci_payload["report"]["gci"]["levels"]
            .as_array()
            .expect("levels")
            .len(),
        3
    );

    // 4. cfd_run with sweep=true (using [sweep.params] in Case Spec)
    let sweep_compact = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 204,
        "method": "tools/call",
        "params": {
            "name": "cfd_run",
            "arguments": {
                "case": minimal_sweep_duct_toml(),
                "out_dir": sweep_dir.to_str().expect("utf8"),
                "sweep": true
            }
        }
    }))
    .expect("cfd_run sweep compact response");
    assert_eq!(sweep_compact["result"]["isError"], false);
    let sweep_text = sweep_compact["result"]["content"][0]["text"]
        .as_str()
        .expect("sweep compact text");
    assert!(!sweep_text.trim_start().starts_with('{'));
    assert!(sweep_text.contains("SWEEP OK [min_sweep_duct]"), "text:\n{sweep_text}");
    assert!(sweep_text.contains("| # |"), "missing Markdown table:\n{sweep_text}");
    assert!(sweep_dir.join("sweep_report.json").is_file());
    assert!(sweep_dir.join("charts/sweep_trend.svg").is_file());

    // 5. cfd_run with ad-hoc sweep_params + verbose=true
    let adhoc_sweep = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 205,
        "method": "tools/call",
        "params": {
            "name": "cfd_run",
            "arguments": {
                "case": fast_gci_case,
                "sweep_params": { "bc.heater.q": [5000.0, 15000.0] },
                "max_points": 4,
                "charts": false,
                "verbose": true
            }
        }
    }))
    .expect("cfd_run adhoc sweep verbose response");
    assert_eq!(adhoc_sweep["result"]["isError"], false);
    let adhoc_payload: Value = serde_json::from_str(
        adhoc_sweep["result"]["content"][0]["text"]
            .as_str()
            .expect("adhoc sweep text"),
    )
    .expect("adhoc sweep json");
    assert_eq!(adhoc_payload["report"]["total_points"], 2);
    assert_eq!(adhoc_payload["report"]["converged_points"], 2);
    assert_eq!(
        adhoc_payload["report"]["points"]
            .as_array()
            .expect("points")
            .len(),
        2
    );

    // 6. Combining gci=true and sweep=true returns clean error
    let conflict = handle_rpc_request(&json!({
        "jsonrpc": "2.0",
        "id": 206,
        "method": "tools/call",
        "params": {
            "name": "cfd_run",
            "arguments": {
                "case": minimal_sweep_duct_toml(),
                "gci": true,
                "sweep": true
            }
        }
    }))
    .expect("conflict response");
    assert_eq!(conflict["result"]["isError"], true);

    // 7. Combining cfd_inspect(spec=true) with case / case_path / mesh / stl_out returns clean error
    for (id, bad_args) in [
        (207, json!({ "spec": true, "case": minimal_heated_duct_toml() })),
        (208, json!({ "spec": true, "case_path": "case.toml" })),
        (209, json!({ "spec": true, "mesh": true })),
        (210, json!({ "spec": true, "stl_out": "out.stl" })),
    ] {
        let resp = handle_rpc_request(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "cfd_inspect",
                "arguments": bad_args
            }
        }))
        .expect("cfd_inspect conflict response");
        assert_eq!(
            resp["result"]["isError"], true,
            "cfd_inspect with conflicting spec=true args {bad_args} must error: {resp}"
        );
    }
}

#[test]
fn cli_rejects_invalid_compare_stdin_gci_flags_no_solve_gci_and_zero_max_points_with_exit_2() {
    for args in [
        vec!["compare", "-"],
        vec!["compare", "a.json", "-"],
        vec!["run", "-", "--gci-ratio", "1.05"],
        vec!["run", "-", "--gci-ratio", "nan"],
        vec!["run", "-", "--gci-ratio", "inf"],
        vec!["run", "-", "--gci-target", "0"],
        vec!["run", "-", "--gci-target", "-2.5"],
        vec!["run", "-", "--gci-target", "nan"],
        vec!["run", "-", "--no-solve", "--gci"],
        vec!["sweep", "-", "--max-points", "0"],
    ] {
        let out = run_cfd_cli(&args, None);
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected usage error exit code 2 for `forma-cfd {}`, got {:?}, stderr={}",
            args.join(" "),
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
