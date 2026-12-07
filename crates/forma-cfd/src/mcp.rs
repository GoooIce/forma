//! Opt-in JSON-RPC 2.0 stdio MCP server for `forma-cfd` (4 compact tools, ~360 tokens).

use crate::case_spec::CaseSpec;
use crate::pipeline::{
    compare_inputs, inspect_case, run_case, CompareOptions, CompareReport, CompareSource,
    InspectOptions, PipelineStatus, RunOptions,
};
use crate::udf_lint::{lint_fluent_udf, UdfLintReport, UdfLintSeverity};
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

/// Compact 4-tool JSON schema advertised by `forma-cfd --mcp` (`tools/list`).
pub fn tools_list_json() -> Value {
    json!([
        {
            "name": "cfd_run",
            "description": "Run a Case Spec (TOML/JSON or file): geometry, Volume Mesh, Screening Solver, Fluent/OpenFOAM + MPI UDF exports, SVG/PNG charts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "case": { "type": "string" },
                    "out_dir": { "type": "string" },
                    "solve": { "type": "boolean" },
                    "export": { "type": "boolean" },
                    "charts": { "type": "boolean" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["case"]
            }
        },
        {
            "name": "cfd_inspect",
            "description": "Validate Case Spec, Boundary Patch areas, optional STL export, and optional Volume Mesh quality without solving.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "case": { "type": "string" },
                    "mesh": { "type": "boolean" },
                    "stl_out": { "type": "string" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["case"]
            }
        },
        {
            "name": "cfd_lint_udf",
            "description": "Audit Fluent C UDF source (inline or file) offline for MPI parallel and macro hazards.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": { "type": "string" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["source"]
            }
        },
        {
            "name": "cfd_compare",
            "description": "Compare baseline vs variant runs or external Fluent/OpenFOAM tables; optional SVG/PNG chart.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "baseline": { "type": "string" },
                    "variant": { "type": "string" },
                    "column": { "type": "string" },
                    "chart_svg": { "type": "string" },
                    "chart_png": { "type": "string" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["baseline"]
            }
        }
    ])
}

fn opt_str_arg<'a>(args: &'a Value, keys: &[&str]) -> std::result::Result<Option<&'a str>, String> {
    for &k in keys {
        if let Some(v) = args.get(k) {
            if v.is_null() {
                continue;
            }
            let s = v
                .as_str()
                .ok_or_else(|| format!("'{k}' must be a string"))?;
            return Ok(Some(s));
        }
    }
    Ok(None)
}

fn opt_nonempty_str_arg<'a>(
    args: &'a Value,
    keys: &[&str],
    field_name: &str,
) -> std::result::Result<Option<&'a str>, String> {
    match opt_str_arg(args, keys)? {
        Some(s) if s.trim().is_empty() => Err(format!("'{field_name}' must not be empty")),
        other => Ok(other),
    }
}

fn opt_bool_arg(args: &Value, key: &str, default: bool) -> std::result::Result<bool, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("'{key}' must be a boolean")),
    }
}

fn load_case_spec_or_inline(raw: &str) -> std::result::Result<(CaseSpec, Option<PathBuf>), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("'case' must not be empty".into());
    }
    if !trimmed.contains('\n') && !trimmed.contains('\r') {
        let p = Path::new(trimmed);
        if p.is_file() {
            let spec = CaseSpec::from_file(p).map_err(|e| e.to_string())?;
            let base_dir = p
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .map(Path::to_path_buf);
            return Ok((spec, base_dir));
        }
        let lower = trimmed.to_ascii_lowercase();
        if (lower.ends_with(".toml") || lower.ends_with(".json"))
            && !trimmed.contains('{')
            && !trimmed.contains('=')
        {
            return Err(format!("Case Spec file not found: '{trimmed}'"));
        }
    }
    let spec = CaseSpec::from_str_auto(raw).map_err(|e| e.to_string())?;
    Ok((spec, None))
}

fn load_udf_source_or_inline(raw: &str) -> std::result::Result<(String, Option<String>), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("'source' must not be empty".into());
    }
    if !trimmed.contains('\n') && !trimmed.contains('\r') {
        let p = Path::new(trimmed);
        if p.is_file() {
            let content = std::fs::read_to_string(p)
                .map_err(|e| format!("failed reading UDF file '{trimmed}': {e}"))?;
            return Ok((content, Some(trimmed.to_string())));
        }
        let lower = trimmed.to_ascii_lowercase();
        if (lower.ends_with(".c") || lower.ends_with(".h"))
            && !trimmed.contains("DEFINE_")
            && !trimmed.contains('#')
        {
            return Err(format!("UDF source file not found: '{trimmed}'"));
        }
    }
    Ok((raw.to_string(), None))
}

fn load_compare_source_or_inline(raw: &str, default_name: &str) -> CompareSource {
    let trimmed = raw.trim();
    if !trimmed.contains('\n') && !trimmed.contains('\r') {
        let p = Path::new(trimmed);
        if p.is_file() {
            return CompareSource::File(p.to_path_buf());
        }
    }
    CompareSource::Inline {
        name: default_name.to_string(),
        content: raw.to_string(),
        format_hint: None,
    }
}

fn format_compare_compact(report: &CompareReport) -> String {
    let Some(ref cmp) = report.run_comparison else {
        return report.format_compact();
    };
    let first_line = report.summary.lines().next().unwrap_or(&report.summary);
    let mut out = String::with_capacity(256);
    out.push_str(first_line);
    if !cmp.metrics.is_empty() {
        let _ = write!(out, "\n  {}", crate::pipeline::format_core_delta_line(cmp));
    }
    if let Some(ref p) = report.chart_svg {
        let _ = write!(out, "\n  chart_svg: {p}");
    }
    if let Some(ref p) = report.chart_png {
        let _ = write!(out, "\n  chart_png: {p}");
    }
    out
}

fn format_udf_lint_compact(report: &UdfLintReport, file_path: Option<&str>) -> String {
    const MAX_ISSUES: usize = 8;
    let mut out = report.summary_line();
    if let Some(path) = file_path {
        let _ = write!(out, " ({path})");
    }
    for issue in report.issues.iter().take(MAX_ISSUES) {
        let sev = match issue.severity {
            UdfLintSeverity::Error => "error",
            UdfLintSeverity::Warning => "warn",
        };
        let _ = write!(
            out,
            "\n  L{} [{}] {}: {}",
            issue.line, sev, issue.rule_id, issue.message
        );
    }
    if report.issues.len() > MAX_ISSUES {
        let _ = write!(
            out,
            "\n  ... (+{} more; pass verbose=true for full report)",
            report.issues.len() - MAX_ISSUES
        );
    }
    out
}

fn handle_cfd_run(args: &Value) -> (bool, String) {
    let case_raw = match opt_nonempty_str_arg(args, &["case", "spec", "input", "path", "file"], "case")
    {
        Ok(Some(v)) => v,
        Ok(None) => return (true, "ERR: missing 'case' string (TOML/JSON or file path)".into()),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let out_dir = match opt_nonempty_str_arg(args, &["out_dir", "out", "output_dir"], "out_dir") {
        Ok(v) => v.map(PathBuf::from),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let solve = match opt_bool_arg(args, "solve", true) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let export = match opt_bool_arg(args, "export", true) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let charts = match opt_bool_arg(args, "charts", true) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let verbose = match opt_bool_arg(args, "verbose", false) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let (spec, base_dir) = match load_case_spec_or_inline(case_raw) {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let opts = RunOptions {
        base_dir,
        solve,
        export,
        charts,
        ..RunOptions::default()
    };

    let report = match run_case(&spec, out_dir.as_deref(), &opts) {
        Ok(r) => r,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    if !verbose {
        let mut text = report.format_compact();
        if report.status != PipelineStatus::Fallback {
            if let Some(ref dir) = report.out_dir {
                let _ = write!(text, "\n  dir: {dir}");
            }
        }
        return (false, text);
    }

    let payload = json!({
        "summary": report.format_compact(),
        "report": report,
    });
    match serde_json::to_string_pretty(&payload) {
        Ok(text) => (false, text),
        Err(e) => (true, format!("ERR: json serialization failed: {e}")),
    }
}

fn handle_cfd_inspect(args: &Value) -> (bool, String) {
    let case_raw = match opt_nonempty_str_arg(args, &["case", "spec", "input", "path", "file"], "case")
    {
        Ok(Some(v)) => v,
        Ok(None) => return (true, "ERR: missing 'case' string (TOML/JSON or file path)".into()),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let include_mesh = match opt_bool_arg(args, "mesh", false) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let stl_out = match opt_nonempty_str_arg(args, &["stl_out", "stl"], "stl_out") {
        Ok(v) => v.map(PathBuf::from),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let verbose = match opt_bool_arg(args, "verbose", false) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let (spec, base_dir) = match load_case_spec_or_inline(case_raw) {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let report = match inspect_case(
        &spec,
        &InspectOptions {
            base_dir,
            include_mesh,
            stl_out,
        },
    ) {
        Ok(r) => r,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    if !verbose {
        return (false, report.format_compact());
    }

    let payload = json!({
        "summary": report.format_compact(),
        "report": report,
    });
    match serde_json::to_string_pretty(&payload) {
        Ok(text) => (false, text),
        Err(e) => (true, format!("ERR: json serialization failed: {e}")),
    }
}

fn handle_cfd_lint_udf(args: &Value) -> (bool, String) {
    let raw = match opt_nonempty_str_arg(args, &["source", "code", "input", "path", "file"], "source")
    {
        Ok(Some(v)) => v,
        Ok(None) => return (true, "ERR: missing 'source' string (C UDF code or file path)".into()),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let verbose = match opt_bool_arg(args, "verbose", false) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let (source, file_path) = match load_udf_source_or_inline(raw) {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let report = lint_fluent_udf(&source);
    if !verbose {
        return (false, format_udf_lint_compact(&report, file_path.as_deref()));
    }

    let payload = json!({
        "summary": report.summary_line(),
        "file": file_path,
        "report": report,
    });
    match serde_json::to_string_pretty(&payload) {
        Ok(text) => (false, text),
        Err(e) => (true, format!("ERR: json serialization failed: {e}")),
    }
}

fn handle_cfd_compare(args: &Value) -> (bool, String) {
    let base_raw = match opt_nonempty_str_arg(
        args,
        &["baseline", "a", "ref", "input"],
        "baseline",
    ) {
        Ok(Some(v)) => v,
        Ok(None) => return (true, "ERR: missing 'baseline' input (file path or inline data)".into()),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let var_raw = match opt_nonempty_str_arg(
        args,
        &["variant", "b", "target", "external"],
        "variant",
    ) {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let column = match opt_nonempty_str_arg(args, &["column", "y_column"], "column") {
        Ok(v) => v.map(str::to_string),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let chart_svg = match opt_nonempty_str_arg(args, &["chart_svg", "svg"], "chart_svg") {
        Ok(v) => v.map(PathBuf::from),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let chart_png = match opt_nonempty_str_arg(args, &["chart_png", "png"], "chart_png") {
        Ok(v) => v.map(PathBuf::from),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let verbose = match opt_bool_arg(args, "verbose", false) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let base_src = load_compare_source_or_inline(base_raw, "baseline");
    let var_src = var_raw.map(|v| load_compare_source_or_inline(v, "variant"));

    let report = match compare_inputs(
        &base_src,
        var_src.as_ref(),
        &CompareOptions {
            column,
            chart_svg,
            chart_png,
        },
    ) {
        Ok(r) => r,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    if !verbose {
        return (false, format_compare_compact(&report));
    }

    let payload = json!({
        "summary": report.format_compact(),
        "report": report,
    });
    match serde_json::to_string_pretty(&payload) {
        Ok(text) => (false, text),
        Err(e) => (true, format!("ERR: json serialization failed: {e}")),
    }
}

fn handle_tool_call(name: &str, args: &Value) -> (bool, String) {
    if !args.is_object() {
        return (true, "ERR: 'arguments' must be an object".into());
    }
    match name {
        "cfd_run" => handle_cfd_run(args),
        "cfd_inspect" => handle_cfd_inspect(args),
        "cfd_lint_udf" => handle_cfd_lint_udf(args),
        "cfd_compare" => handle_cfd_compare(args),
        other => (true, format!("ERR: unknown tool '{other}'")),
    }
}

/// Process a parsed JSON-RPC 2.0 request `Value`. Returns `None` for notifications.
pub fn handle_rpc_request(req: &Value) -> Option<Value> {
    let Some(obj) = req.as_object() else {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": {
                "code": -32600,
                "message": "invalid request: expected JSON object"
            }
        }));
    };

    let method = obj.get("method").and_then(Value::as_str).unwrap_or("");
    if method.starts_with("notifications/") {
        return None;
    }
    let id = obj.get("id").cloned()?;

    let resp = match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": "forma-cfd-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        }),
        "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": tools_list_json() }
        }),
        "tools/call" => {
            let Some(params) = obj.get("params").and_then(Value::as_object) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32602,
                        "message": "invalid params: expected object"
                    }
                }));
            };
            let Some(name) = params
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32602,
                        "message": "invalid params: missing non-empty tool 'name'"
                    }
                }));
            };
            let args = match params.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(v) => v.clone(),
            };
            let (is_err, text) = handle_tool_call(name, &args);
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": [{ "type": "text", "text": text }],
                    "isError": is_err
                }
            })
        }
        _ => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("method not found: {method}")
            }
        }),
    };
    Some(resp)
}

/// Process a single JSONL line from stdio, returning a serialized JSON-RPC response if applicable.
pub fn handle_jsonrpc_line(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let req: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(e) => {
            let err = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": {
                    "code": -32700,
                    "message": format!("parse error: {e}")
                }
            });
            return Some(err.to_string());
        }
    };
    handle_rpc_request(&req).map(|v| v.to_string())
}

/// Run the blocking JSON-RPC 2.0 stdio server loop (`forma-cfd --mcp`).
pub fn run_mcp_stdio() -> crate::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        if let Some(resp) = handle_jsonrpc_line(&line) {
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }
    Ok(())
}
