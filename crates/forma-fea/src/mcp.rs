//! Opt-in JSON-RPC 2.0 stdio MCP server for `forma-fea` (4 compact tools, `<= 380 o200k` tokens).

use crate::case_spec::{pa_to_mpa, CaseSpec, GciTarget};
use crate::compare::FeaCompareTolerance;
use crate::lint_inp::{lint_calculix_inp, InpLintReport, InpLintSeverity};
use crate::pipeline::{
    compare_inputs, inspect_case, run_case, FeaCompareOptions, FeaCompareSource,
    FeaInspectOptions, FeaPipelineStatus, FeaRunOptions,
};
use crate::presets::list_solid_presets;
use crate::spec_doc::SPEC_FEA;
use crate::sweep::{run_fea_sweep, FeaSweepConfig, FeaSweepOptions, SweepValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

/// Compact 4-tool JSON schema advertised by `forma-fea --mcp` (`tools/list`),
/// strictly within `<= 380 o200k` tokens.
pub fn tools_list_json() -> Value {
    json!([
        {
            "name": "fea_run",
            "description": "Run Case Spec (TOML/JSON or path): mesh, solve, exports, charts, optional GCI or sweep.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "case": { "type": "string" },
                    "out_dir": { "type": "string" },
                    "solve": { "type": "boolean" },
                    "export": { "type": "boolean" },
                    "charts": { "type": "boolean" },
                    "gci": { "type": "boolean" },
                    "gci_target": { "type": "string" },
                    "gci_ratio": { "type": "number" },
                    "sweep": { "type": "boolean" },
                    "sweep_params": { "type": "object" },
                    "max_points": { "type": "integer" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["case"]
            }
        },
        {
            "name": "fea_inspect",
            "description": "Validate Case Spec/mesh, or return SPEC_FEA + Solid Presets (spec=true).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "case": { "type": "string" },
                    "spec": { "type": "boolean" },
                    "mesh": { "type": "boolean" },
                    "stl_out": { "type": "string" },
                    "verbose": { "type": "boolean" }
                }
            }
        },
        {
            "name": "fea_compare",
            "description": "Compare baseline vs variant FEA JSON/CSV or CalculiX .frd/.dat; optional chart.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "baseline": { "type": "string" },
                    "variant": { "type": "string" },
                    "tol_pct": { "type": "number" },
                    "chart_svg": { "type": "string" },
                    "chart_png": { "type": "string" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["baseline", "variant"]
            }
        },
        {
            "name": "fea_lint_inp",
            "description": "Audit CalculiX .inp (inline or path) offline for C3D10, rigid modes, and units.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": { "type": "string" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["source"]
            }
        }
    ])
}

/// Format `SPEC_FEA` paired with the compact built-in `Solid Preset` SI/engineering catalog.
pub fn format_spec_with_presets() -> String {
    let mut out = String::with_capacity(SPEC_FEA.len() + 768);
    out.push_str(SPEC_FEA);
    out.push_str("\n## Solid Presets (E GPa | nu | rho kg/m3 | Sy_xy/Sy_z MPa | k W/mK | alpha ppm/K)\n");
    for p in list_solid_presets() {
        let sy_str = match p.yield_strength_z {
            Some(yz) => format!("{:.0}/{:.0} [FDM]", pa_to_mpa(p.yield_strength_xy), pa_to_mpa(yz)),
            None => format!("{:.0}", pa_to_mpa(p.yield_strength_xy)),
        };
        let _ = writeln!(
            out,
            "- {}: E={:.1} nu={:.3} rho={:.0} Sy={sy_str} k={:.2} a={:.1}",
            p.name,
            p.youngs_modulus * 1e-9,
            p.poissons_ratio,
            p.density,
            p.thermal_conductivity,
            p.thermal_expansion * 1e6
        );
    }
    out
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

fn opt_bool_explicit_arg(args: &Value, key: &str) -> std::result::Result<Option<bool>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be a boolean")),
    }
}

fn opt_f64_arg(args: &Value, key: &str) -> std::result::Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_f64()
                .ok_or_else(|| format!("'{key}' must be a finite number"))?;
            if !n.is_finite() {
                return Err(format!("'{key}' must be a finite number"));
            }
            Ok(Some(n))
        }
    }
}

fn opt_usize_arg(args: &Value, key: &str) -> std::result::Result<Option<usize>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| format!("'{key}' must be a non-negative integer"))?;
            usize::try_from(n)
                .map(Some)
                .map_err(|_| format!("'{key}' value {n} is out of range"))
        }
    }
}

fn parse_gci_target_str(raw: &str) -> std::result::Result<GciTarget, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "max_disp" | "disp" | "displacement" => Ok(GciTarget::MaxDisp),
        "p99_vm" | "p99" | "p99_von_mises" => Ok(GciTarget::P99Vm),
        "max_vm" | "vm" | "von_mises" => Ok(GciTarget::MaxVm),
        "max_temp" | "temp" | "temperature" => Ok(GciTarget::MaxTemp),
        other => Err(format!(
            "unknown 'gci_target' '{other}' (expected max_disp|p99_vm|max_vm|max_temp)"
        )),
    }
}

fn opt_sweep_params_arg(
    args: &Value,
    key: &str,
) -> std::result::Result<Option<BTreeMap<String, Vec<SweepValue>>>, String> {
    let Some(raw) = args.get(key) else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let obj = raw.as_object().ok_or_else(|| {
        format!("'{key}' must be an object mapping parameter names to arrays of numbers or strings")
    })?;
    let mut params = BTreeMap::new();
    for (param_name, val) in obj {
        let arr = val.as_array().ok_or_else(|| {
            format!("'{key}.{param_name}' must be an array of finite numbers or strings")
        })?;
        let mut items = Vec::with_capacity(arr.len());
        for item in arr {
            if let Some(n) = item.as_f64() {
                if !n.is_finite() {
                    return Err(format!(
                        "'{key}.{param_name}' numeric entries must be finite"
                    ));
                }
                items.push(SweepValue::Number(n));
            } else if let Some(s) = item.as_str() {
                if s.trim().is_empty() {
                    return Err(format!(
                        "'{key}.{param_name}' string entries must not be empty"
                    ));
                }
                items.push(SweepValue::Text(s.to_string()));
            } else {
                return Err(format!(
                    "'{key}.{param_name}' entries must be finite numbers or strings"
                ));
            }
        }
        params.insert(param_name.clone(), items);
    }
    Ok(Some(params))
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

fn load_inp_source_or_inline(raw: &str) -> std::result::Result<(String, Option<String>), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("'source' must not be empty".into());
    }
    if !trimmed.contains('\n') && !trimmed.contains('\r') {
        let p = Path::new(trimmed);
        if p.is_file() {
            let content = std::fs::read_to_string(p)
                .map_err(|e| format!("failed reading CalculiX .inp file '{trimmed}': {e}"))?;
            return Ok((content, Some(trimmed.to_string())));
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.ends_with(".inp") && !trimmed.starts_with('*') {
            return Err(format!("CalculiX .inp file not found: '{trimmed}'"));
        }
    }
    Ok((raw.to_string(), None))
}

fn load_compare_source_or_inline(raw: &str, default_name: &str) -> FeaCompareSource {
    let trimmed = raw.trim();
    if !trimmed.contains('\n') && !trimmed.contains('\r') {
        let p = Path::new(trimmed);
        if p.is_file() {
            return FeaCompareSource::File(p.to_path_buf());
        }
    }
    FeaCompareSource::Inline {
        name: default_name.to_string(),
        content: raw.to_string(),
        format_hint: None,
    }
}

fn format_inp_lint_compact(report: &InpLintReport, file_path: Option<&str>) -> String {
    const MAX_ISSUES: usize = 8;
    let status = if report.passed {
        if report.warning_count == 0 {
            "OK"
        } else {
            "WARN"
        }
    } else {
        "FAIL"
    };
    let mut out = String::with_capacity(256);
    let _ = write!(
        out,
        "INP lint {status}: {} error(s), {} warning(s) | nodes={} elems={} steps={}",
        report.error_count,
        report.warning_count,
        report.summary.n_nodes,
        report.summary.n_elements,
        report.summary.n_steps
    );
    if let Some(path) = file_path {
        let _ = write!(out, " ({path})");
    }
    if !report.summary.unconstrained_rigid_modes.is_empty() {
        let _ = write!(
            out,
            " free_rbm=[{}]",
            report.summary.unconstrained_rigid_modes.join(",")
        );
    }
    for issue in report.issues.iter().take(MAX_ISSUES) {
        let sev = match issue.severity {
            InpLintSeverity::Error => "ERR",
            InpLintSeverity::Warning => "WARN",
        };
        let _ = write!(
            out,
            "\n  [{sev} L{} {}] {} (hint: {})",
            issue.line, issue.rule_id, issue.message, issue.suggestion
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

fn handle_fea_run(args: &Value) -> (bool, String) {
    let case_raw = match opt_nonempty_str_arg(
        args,
        &["case", "case_toml", "case_path", "spec", "input", "path", "file"],
        "case",
    ) {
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
    let charts_explicit = match opt_bool_explicit_arg(args, "charts") {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let charts = charts_explicit.unwrap_or(true);
    let gci_explicit = match opt_bool_explicit_arg(args, "gci") {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let gci_target = match opt_nonempty_str_arg(args, &["gci_target"], "gci_target") {
        Ok(Some(s)) => match parse_gci_target_str(s) {
            Ok(t) => Some(t),
            Err(e) => return (true, format!("ERR: {e}")),
        },
        Ok(None) => None,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let gci_ratio = match opt_f64_arg(args, "gci_ratio") {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let gci_target_pct = match opt_f64_arg(args, "gci_target_pct") {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let sweep_explicit = match opt_bool_explicit_arg(args, "sweep") {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let sweep_params = match opt_sweep_params_arg(args, "sweep_params") {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let max_points = match opt_usize_arg(args, "max_points") {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let verbose = match opt_bool_arg(args, "verbose", false) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let run_gci_flag = gci_explicit
        .unwrap_or(gci_target.is_some() || gci_ratio.is_some() || gci_target_pct.is_some());
    let run_sweep_flag = sweep_explicit.unwrap_or(sweep_params.is_some());

    if run_gci_flag && run_sweep_flag {
        return (
            true,
            "ERR: 'gci' and 'sweep' cannot be combined in a single fea_run call; run them separately"
                .into(),
        );
    }

    let (spec, base_dir) = match load_case_spec_or_inline(case_raw) {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    if run_sweep_flag {
        let sweep_override = sweep_params.map(|params| {
            let base = spec
                .sweep
                .as_ref()
                .map(FeaSweepConfig::from)
                .unwrap_or_default();
            FeaSweepConfig { params, ..base }
        });
        let sweep_opts = FeaSweepOptions {
            base_dir,
            out_dir,
            sweep: sweep_override,
            max_points_override: max_points,
            target_sf_override: None,
            render_charts: charts_explicit,
            chart_size: None,
        };
        let report = match run_fea_sweep(&spec, &sweep_opts) {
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
        return match serde_json::to_string_pretty(&payload) {
            Ok(text) => (false, text),
            Err(e) => (true, format!("ERR: json serialization failed: {e}")),
        };
    }

    let opts = FeaRunOptions {
        base_dir,
        solve,
        export,
        charts,
        gci: run_gci_flag,
        gci_target,
        gci_ratio,
        gci_target_pct,
        ..FeaRunOptions::default()
    };

    let report = match run_case(&spec, out_dir.as_deref(), &opts) {
        Ok(r) => r,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    if !verbose {
        let mut text = report.format_compact();
        if report.status != FeaPipelineStatus::MeshFallback {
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

fn handle_fea_inspect(args: &Value) -> (bool, String) {
    let show_spec = match opt_bool_arg(args, "spec", false) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let verbose = match opt_bool_arg(args, "verbose", false) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    if show_spec {
        const CONFLICT_KEYS: &[&str] = &[
            "case",
            "case_toml",
            "case_path",
            "input",
            "path",
            "file",
            "mesh",
            "stl_out",
            "stl",
        ];
        let conflicting: Vec<&str> = CONFLICT_KEYS
            .iter()
            .copied()
            .filter(|&k| args.get(k).is_some_and(|v| !v.is_null()))
            .collect();
        if !conflicting.is_empty() {
            return (
                true,
                format!(
                    "ERR: 'spec=true' cannot be combined with {}; pass only {{\"spec\": true}} to fetch SPEC_FEA",
                    conflicting.join(", ")
                ),
            );
        }
        if !verbose {
            return (false, format_spec_with_presets());
        }
        let presets: Vec<Value> = list_solid_presets()
            .iter()
            .map(|p| {
                json!({
                    "name": p.name,
                    "description": p.description,
                    "youngs_modulus_pa": p.youngs_modulus,
                    "poissons_ratio": p.poissons_ratio,
                    "density_kg_m3": p.density,
                    "yield_strength_xy_pa": p.yield_strength_xy,
                    "yield_strength_z_pa": p.yield_strength_z,
                    "thermal_conductivity_w_mk": p.thermal_conductivity,
                    "thermal_expansion_1_k": p.thermal_expansion,
                    "is_fdm": p.is_fdm,
                    "print_axis": p.print_axis.as_str(),
                })
            })
            .collect();
        let payload = json!({
            "spec": SPEC_FEA,
            "presets": presets,
        });
        return match serde_json::to_string_pretty(&payload) {
            Ok(text) => (false, text),
            Err(e) => (true, format!("ERR: json serialization failed: {e}")),
        };
    }

    let case_raw = match opt_nonempty_str_arg(
        args,
        &["case", "case_toml", "case_path", "input", "path", "file"],
        "case",
    ) {
        Ok(Some(v)) => v,
        Ok(None) => {
            return (
                true,
                "ERR: missing 'case' string (TOML/JSON or file path); pass spec=true for SPEC_FEA + Solid Presets"
                    .into(),
            )
        }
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

    let (spec, base_dir) = match load_case_spec_or_inline(case_raw) {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let report = match inspect_case(
        &spec,
        &FeaInspectOptions {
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

fn handle_fea_compare(args: &Value) -> (bool, String) {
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
        Ok(Some(v)) => v,
        Ok(None) => return (true, "ERR: missing 'variant' input (file path or inline data)".into()),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let tol_pct = match opt_f64_arg(args, "tol_pct") {
        Ok(Some(v)) if v <= 0.0 => {
            return (true, format!("ERR: 'tol_pct' must be > 0, got {v}"))
        }
        Ok(v) => v,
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
    let var_src = load_compare_source_or_inline(var_raw, "variant");

    let mut tol = FeaCompareTolerance::default();
    if let Some(max_pct) = tol_pct {
        tol.max_rel_delta_pct = max_pct;
        tol.warn_rel_delta_pct = (max_pct * 0.4).min(tol.warn_rel_delta_pct);
    }

    let report = match compare_inputs(
        &base_src,
        &var_src,
        &FeaCompareOptions {
            tolerance: tol,
            chart_svg,
            chart_png,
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

fn handle_fea_lint_inp(args: &Value) -> (bool, String) {
    let raw = match opt_nonempty_str_arg(args, &["source", "inp", "input", "path", "file"], "source")
    {
        Ok(Some(v)) => v,
        Ok(None) => return (true, "ERR: missing 'source' string (CalculiX .inp text or file path)".into()),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let verbose = match opt_bool_arg(args, "verbose", false) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let (source, file_path) = match load_inp_source_or_inline(raw) {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let report = lint_calculix_inp(&source);
    if !verbose {
        return (false, format_inp_lint_compact(&report, file_path.as_deref()));
    }

    let payload = json!({
        "summary": report.format_compact(),
        "file": file_path,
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
        "fea_run" => handle_fea_run(args),
        "fea_inspect" => handle_fea_inspect(args),
        "fea_compare" => handle_fea_compare(args),
        "fea_lint_inp" => handle_fea_lint_inp(args),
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
                    "name": "forma-fea-mcp",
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

/// Run the blocking JSON-RPC 2.0 stdio server loop (`forma-fea --mcp`).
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
