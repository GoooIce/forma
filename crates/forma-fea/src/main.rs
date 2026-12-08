//! forma-fea: CLI and opt-in 4-tool MCP binary for the Forma FEA Optional Addon.

use forma_fea::bridge::{execute_calculix_verify, BridgeMode, FeaVerifyRequest, SshConfig};
use forma_fea::case_spec::{CaseSpec, GciTarget};
use forma_fea::compare::FeaCompareTolerance;
use forma_fea::error::FeaError;
use forma_fea::gci::MIN_GCI_REFINEMENT_RATIO;
use forma_fea::lint_inp::{lint_calculix_inp, InpLintSeverity};
use forma_fea::mcp;
use forma_fea::pipeline::{
    compare_inputs, export_case, inspect_case, run_case, FeaCompareOptions, FeaCompareSource,
    FeaExportOptions, FeaExportTarget, FeaInspectOptions, FeaRunOptions,
};
use forma_fea::spec_doc::SPEC_FEA;
use forma_fea::sweep::{run_fea_sweep, FeaSweepOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process;

const VERSION: &str = env!("CARGO_PKG_VERSION");

enum ExitCode {
    Ok = 0,
    RuntimeErr = 1,
    UsageErr = 2,
    CheckFail = 3,
}

struct CliErr {
    code: ExitCode,
    message: String,
    json: bool,
}

impl CliErr {
    fn usage(msg: impl Into<String>) -> Self {
        Self {
            code: ExitCode::UsageErr,
            message: msg.into(),
            json: false,
        }
    }

    fn runtime(msg: impl Into<String>, json: bool) -> Self {
        Self {
            code: ExitCode::RuntimeErr,
            message: msg.into(),
            json,
        }
    }

    fn from_fea(err: FeaError, json: bool) -> Self {
        Self::runtime(err.to_string(), json)
    }
}

fn print_help() {
    println!(
        "forma-fea {VERSION} — pure-Rust FEA Optional Addon for Forma\n\
         \n\
         USAGE:\n\
           forma-fea spec [--presets]\n\
           forma-fea run <case.(toml|json)|inline|-> [--out-dir DIR] [--no-solve] [--export] [--no-export] [--export-stl] [--export-calculix] [--export-gmsh] [--no-charts] [--gci] [--gci-target max_disp|p99_vm|max_vm|max_temp] [--gci-ratio R] [--gci-target-pct PCT] [--view quad|front|back|right|left|top|iso] [--scale F] [--json]\n\
           forma-fea sweep <case.(toml|json)|inline|-> [--out-dir DIR] [--max-points N] [--target-sf SF] [--no-chart] [--json]\n\
           forma-fea inspect <case.(toml|json)|inline|-> [--mesh] [--stl FILE] [--json]\n\
           forma-fea export <case.(toml|json)|inline|-> --out-dir DIR [--target all|calculix|stl|gmsh] [--json]\n\
           forma-fea compare <a.(json|csv|frd|dat)> <b.(json|csv|frd|dat)> [--tol PCT] [--chart-svg FILE] [--chart-png FILE] [--strict] [--json]\n\
           forma-fea lint-inp <file.inp|inline|-> [--json]\n\
           forma-fea verify <case_dir> [--case-stem STEM] [--mode dry-run|local|docker|ssh] [--omp-threads N] [--ccx-exe PATH] [--docker-image IMG] [--ssh-host HOST] [--json]\n\
           forma-fea --mcp | mcp\n\
           forma-fea --version | -V | version\n\
           forma-fea --help | -h | help"
    );
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (arg, None),
    }
}

fn next_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    inline: Option<&'a str>,
    flag: &str,
) -> Result<&'a str, CliErr> {
    if let Some(v) = inline {
        *idx += 1;
        return Ok(v);
    }
    if *idx + 1 >= args.len() {
        return Err(CliErr::usage(format!("{flag} requires a value")));
    }
    let val = args[*idx + 1].as_str();
    *idx += 2;
    Ok(val)
}

fn reject_inline(inline: Option<&str>, flag: &str) -> Result<(), CliErr> {
    if inline.is_some() {
        return Err(CliErr::usage(format!("{flag} does not take a value")));
    }
    Ok(())
}

fn read_stdin_utf8(json: bool) -> Result<String, CliErr> {
    let mut buf = String::new();
    std::io::stdin()
        .read_to_string(&mut buf)
        .map_err(|e| CliErr::runtime(format!("failed reading stdin: {e}"), json))?;
    Ok(buf)
}

fn load_case_arg(arg: &str, json: bool) -> Result<(CaseSpec, Option<PathBuf>), CliErr> {
    if arg == "-" {
        let text = read_stdin_utf8(json)?;
        let spec = CaseSpec::from_str_auto(&text).map_err(|e| CliErr::from_fea(e, json))?;
        return Ok((spec, None));
    }
    let trimmed = arg.trim();
    if !trimmed.contains('\n') && !trimmed.contains('\r') {
        let path = Path::new(trimmed);
        if path.is_file() {
            let spec = CaseSpec::from_file(path).map_err(|e| CliErr::from_fea(e, json))?;
            let base_dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf);
            return Ok((spec, base_dir));
        }
        let lower = trimmed.to_ascii_lowercase();
        if (lower.ends_with(".toml") || lower.ends_with(".json"))
            && !trimmed.contains('{')
            && !trimmed.contains('=')
        {
            return Err(CliErr::runtime(
                format!("Case Spec file not found: '{trimmed}'"),
                json,
            ));
        }
    }
    if trimmed.contains('\n') || trimmed.contains('{') || trimmed.contains('=') {
        let spec = CaseSpec::from_str_auto(arg).map_err(|e| CliErr::from_fea(e, json))?;
        return Ok((spec, None));
    }
    let path = Path::new(arg);
    let spec = CaseSpec::from_file(path).map_err(|e| CliErr::from_fea(e, json))?;
    let base_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf);
    Ok((spec, base_dir))
}

fn parse_gci_target(raw: &str) -> Result<GciTarget, CliErr> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "max_disp" | "disp" | "displacement" => Ok(GciTarget::MaxDisp),
        "p99_vm" | "p99" | "p99_von_mises" => Ok(GciTarget::P99Vm),
        "max_vm" | "vm" | "von_mises" => Ok(GciTarget::MaxVm),
        "max_temp" | "temp" | "temperature" => Ok(GciTarget::MaxTemp),
        other => Err(CliErr::usage(format!(
            "unknown --gci-target '{other}' (expected max_disp|p99_vm|max_vm|max_temp)"
        ))),
    }
}

fn run_cmd_spec(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut with_presets = false;
    for raw in args {
        match raw.as_str() {
            "--presets" => with_presets = true,
            other => {
                return Err(CliErr::usage(format!(
                    "unknown argument '{other}' for `forma-fea spec` (expected optional --presets)"
                )));
            }
        }
    }
    if with_presets {
        print!("{}", mcp::format_spec_with_presets());
    } else {
        print!("{SPEC_FEA}");
    }
    Ok(ExitCode::Ok)
}

fn run_cmd_run(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut case_arg: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut solve = true;
    let mut export = true;
    let mut export_stl: Option<bool> = None;
    let mut export_calculix: Option<bool> = None;
    let mut export_gmsh_geo: Option<bool> = None;
    let mut charts = true;
    let mut gci = false;
    let mut gci_target: Option<GciTarget> = None;
    let mut gci_ratio: Option<f64> = None;
    let mut gci_target_pct: Option<f64> = None;
    let mut heatmap_view: Option<String> = None;
    let mut heatmap_scale: Option<f64> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        match flag {
            "--out-dir" | "-o" => {
                out_dir = Some(PathBuf::from(next_value(args, &mut i, inline, flag)?));
            }
            "--no-solve" => {
                reject_inline(inline, flag)?;
                solve = false;
                i += 1;
            }
            "--export" | "--export-calculix" => {
                reject_inline(inline, flag)?;
                export = true;
                export_calculix = Some(true);
                i += 1;
            }
            "--export-stl" => {
                reject_inline(inline, flag)?;
                export = true;
                export_stl = Some(true);
                i += 1;
            }
            "--export-gmsh" => {
                reject_inline(inline, flag)?;
                export = true;
                export_gmsh_geo = Some(true);
                i += 1;
            }
            "--no-export" => {
                reject_inline(inline, flag)?;
                export = false;
                i += 1;
            }
            "--no-charts" => {
                reject_inline(inline, flag)?;
                charts = false;
                i += 1;
            }
            "--gci" => {
                reject_inline(inline, flag)?;
                gci = true;
                i += 1;
            }
            "--gci-target" => {
                let v = next_value(args, &mut i, inline, flag)?;
                gci_target = Some(parse_gci_target(v)?);
                gci = true;
            }
            "--gci-ratio" => {
                let v = next_value(args, &mut i, inline, flag)?;
                let parsed = v.parse::<f64>().map_err(|_| {
                    CliErr::usage(format!("--gci-ratio requires a finite number, got '{v}'"))
                })?;
                if !parsed.is_finite() || parsed < MIN_GCI_REFINEMENT_RATIO {
                    return Err(CliErr::usage(format!(
                        "--gci-ratio must be finite and >= {MIN_GCI_REFINEMENT_RATIO}, got '{v}'"
                    )));
                }
                gci_ratio = Some(parsed);
                gci = true;
            }
            "--gci-target-pct" => {
                let v = next_value(args, &mut i, inline, flag)?;
                let parsed = v.parse::<f64>().map_err(|_| {
                    CliErr::usage(format!(
                        "--gci-target-pct requires a finite percentage, got '{v}'"
                    ))
                })?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(CliErr::usage(format!(
                        "--gci-target-pct must be finite and > 0, got '{v}'"
                    )));
                }
                gci_target_pct = Some(parsed);
                gci = true;
            }
            "--view" => {
                heatmap_view = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--scale" => {
                let v = next_value(args, &mut i, inline, flag)?;
                let parsed = v.parse::<f64>().map_err(|_| {
                    CliErr::usage(format!("--scale requires a finite number, got '{v}'"))
                })?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err(CliErr::usage(format!(
                        "--scale must be finite and >= 0, got '{v}'"
                    )));
                }
                heatmap_scale = Some(parsed);
            }
            "--json" => {
                reject_inline(inline, flag)?;
                as_json = true;
                i += 1;
            }
            _ if raw != "-" && raw.starts_with('-') => {
                return Err(CliErr::usage(format!(
                    "unknown flag '{raw}' for `forma-fea run`"
                )));
            }
            _ => {
                if case_arg.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-fea run`"
                    )));
                }
                case_arg = Some(raw.to_string());
                i += 1;
            }
        }
    }

    if gci && !solve {
        return Err(CliErr::usage(
            "`--gci` cannot be combined with `--no-solve` (GCI requires solving 3 mesh levels)",
        ));
    }

    let case_str = case_arg
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-fea run` requires <case.(toml|json)|inline|->"))?;
    let (spec, base_dir) = load_case_arg(case_str, as_json)?;

    let opts = FeaRunOptions {
        base_dir,
        solve,
        export,
        charts,
        export_stl,
        export_calculix,
        export_gmsh_geo,
        gci,
        gci_target,
        gci_ratio,
        gci_target_pct,
        heatmap_view,
        heatmap_scale,
    };
    let report = run_case(&spec, out_dir.as_deref(), &opts)
        .map_err(|e| CliErr::from_fea(e, as_json))?;

    if as_json {
        let text = report
            .to_json_pretty()
            .map_err(|e| CliErr::from_fea(e, as_json))?;
        println!("{text}");
    } else {
        println!("{}", report.format_compact());
    }
    Ok(ExitCode::Ok)
}

fn run_cmd_sweep(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut case_arg: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut max_points_override: Option<usize> = None;
    let mut target_sf_override: Option<f64> = None;
    let mut render_charts: Option<bool> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        match flag {
            "--out-dir" | "-o" => {
                out_dir = Some(PathBuf::from(next_value(args, &mut i, inline, flag)?));
            }
            "--max-points" => {
                let v = next_value(args, &mut i, inline, flag)?;
                let parsed = v.parse::<usize>().map_err(|_| {
                    CliErr::usage(format!(
                        "--max-points requires a positive integer, got '{v}'"
                    ))
                })?;
                if parsed == 0 {
                    return Err(CliErr::usage("--max-points must be >= 1, got '0'"));
                }
                max_points_override = Some(parsed);
            }
            "--target-sf" => {
                let v = next_value(args, &mut i, inline, flag)?;
                let parsed = v.parse::<f64>().map_err(|_| {
                    CliErr::usage(format!("--target-sf requires a positive number, got '{v}'"))
                })?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(CliErr::usage(format!(
                        "--target-sf must be finite and > 0, got '{v}'"
                    )));
                }
                target_sf_override = Some(parsed);
            }
            "--no-chart" | "--no-charts" => {
                reject_inline(inline, flag)?;
                render_charts = Some(false);
                i += 1;
            }
            "--json" => {
                reject_inline(inline, flag)?;
                as_json = true;
                i += 1;
            }
            _ if raw != "-" && raw.starts_with('-') => {
                return Err(CliErr::usage(format!(
                    "unknown flag '{raw}' for `forma-fea sweep`"
                )));
            }
            _ => {
                if case_arg.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-fea sweep`"
                    )));
                }
                case_arg = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let case_str = case_arg
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-fea sweep` requires <case.(toml|json)|inline|->"))?;
    let (spec, base_dir) = load_case_arg(case_str, as_json)?;

    let opts = FeaSweepOptions {
        base_dir,
        out_dir,
        sweep: None,
        max_points_override,
        target_sf_override,
        render_charts,
        chart_size: None,
    };
    let report = run_fea_sweep(&spec, &opts).map_err(|e| CliErr::from_fea(e, as_json))?;

    if as_json {
        let text = report
            .to_json_pretty()
            .map_err(|e| CliErr::from_fea(e, as_json))?;
        println!("{text}");
    } else {
        println!("{}", report.format_compact());
    }
    Ok(ExitCode::Ok)
}

fn run_cmd_inspect(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut case_arg: Option<String> = None;
    let mut stl_out: Option<PathBuf> = None;
    let mut include_mesh = false;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        match flag {
            "--stl" => {
                stl_out = Some(PathBuf::from(next_value(args, &mut i, inline, flag)?));
            }
            "--mesh" => {
                reject_inline(inline, flag)?;
                include_mesh = true;
                i += 1;
            }
            "--json" => {
                reject_inline(inline, flag)?;
                as_json = true;
                i += 1;
            }
            _ if raw != "-" && raw.starts_with('-') => {
                return Err(CliErr::usage(format!(
                    "unknown flag '{raw}' for `forma-fea inspect`"
                )));
            }
            _ => {
                if case_arg.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-fea inspect`"
                    )));
                }
                case_arg = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let case_str = case_arg
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-fea inspect` requires <case.(toml|json)|inline|->"))?;
    let (spec, base_dir) = load_case_arg(case_str, as_json)?;

    let report = inspect_case(
        &spec,
        &FeaInspectOptions {
            base_dir,
            include_mesh,
            stl_out,
        },
    )
    .map_err(|e| CliErr::from_fea(e, as_json))?;

    if as_json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| CliErr::runtime(format!("JSON serialization failed: {e}"), as_json))?;
        println!("{text}");
    } else {
        println!("{}", report.format_compact());
    }
    Ok(ExitCode::Ok)
}

fn run_cmd_export(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut case_arg: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut target = FeaExportTarget::All;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        match flag {
            "--out-dir" | "-o" => {
                out_dir = Some(PathBuf::from(next_value(args, &mut i, inline, flag)?));
            }
            "--target" => {
                let v = next_value(args, &mut i, inline, flag)?;
                target = FeaExportTarget::parse(v).map_err(|e| CliErr::usage(e.to_string()))?;
            }
            "--json" => {
                reject_inline(inline, flag)?;
                as_json = true;
                i += 1;
            }
            _ if raw != "-" && raw.starts_with('-') => {
                return Err(CliErr::usage(format!(
                    "unknown flag '{raw}' for `forma-fea export`"
                )));
            }
            _ => {
                if case_arg.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-fea export`"
                    )));
                }
                case_arg = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let case_str = case_arg
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-fea export` requires <case.(toml|json)|inline|->"))?;
    let dir = out_dir
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-fea export` requires --out-dir DIR"))?;
    let (spec, base_dir) = load_case_arg(case_str, as_json)?;

    let report = export_case(&spec, dir, &FeaExportOptions { base_dir, target })
        .map_err(|e| CliErr::from_fea(e, as_json))?;

    if as_json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| CliErr::runtime(format!("JSON serialization failed: {e}"), as_json))?;
        println!("{text}");
    } else {
        println!("{}", report.format_compact());
    }
    if report.ok {
        Ok(ExitCode::Ok)
    } else {
        Ok(ExitCode::CheckFail)
    }
}

fn run_cmd_lint_inp(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut input_arg: Option<String> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        match flag {
            "--json" => {
                reject_inline(inline, flag)?;
                as_json = true;
                i += 1;
            }
            _ if raw != "-" && raw.starts_with('-') => {
                return Err(CliErr::usage(format!(
                    "unknown flag '{raw}' for `forma-fea lint-inp`"
                )));
            }
            _ => {
                if input_arg.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-fea lint-inp`"
                    )));
                }
                input_arg = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let src_arg = input_arg
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-fea lint-inp` requires <file.inp|inline|->"))?;
    let source = if src_arg == "-" {
        read_stdin_utf8(as_json)?
    } else if src_arg.contains('\n') || src_arg.trim_start().starts_with('*') {
        src_arg.to_string()
    } else {
        std::fs::read_to_string(src_arg)
            .map_err(|e| CliErr::runtime(format!("failed reading '{src_arg}': {e}"), as_json))?
    };

    let report = lint_calculix_inp(&source);
    if as_json {
        let text = report
            .to_json_pretty()
            .map_err(|e| CliErr::from_fea(e, as_json))?;
        println!("{text}");
    } else {
        println!("{}", report.format_compact());
        if report.issues.is_empty() && report.passed {
            // Compact summary already prints clean status; nothing extra needed.
            let _ = InpLintSeverity::Warning;
        }
    }

    if report.passed {
        Ok(ExitCode::Ok)
    } else {
        Ok(ExitCode::CheckFail)
    }
}

fn run_cmd_compare(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut pos: Vec<String> = Vec::new();
    let mut tol_pct: Option<f64> = None;
    let mut chart_svg: Option<PathBuf> = None;
    let mut chart_png: Option<PathBuf> = None;
    let mut strict = false;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        match flag {
            "--tol" | "--tol-pct" => {
                let v = next_value(args, &mut i, inline, flag)?;
                let parsed = v.parse::<f64>().map_err(|_| {
                    CliErr::usage(format!("{flag} requires a positive percentage, got '{v}'"))
                })?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(CliErr::usage(format!(
                        "{flag} must be finite and > 0, got '{v}'"
                    )));
                }
                tol_pct = Some(parsed);
            }
            "--chart-svg" => {
                chart_svg = Some(PathBuf::from(next_value(args, &mut i, inline, flag)?));
            }
            "--chart-png" => {
                chart_png = Some(PathBuf::from(next_value(args, &mut i, inline, flag)?));
            }
            "--strict" => {
                reject_inline(inline, flag)?;
                strict = true;
                i += 1;
            }
            "--json" => {
                reject_inline(inline, flag)?;
                as_json = true;
                i += 1;
            }
            "-" => {
                return Err(CliErr::usage(
                    "`forma-fea compare` requires two file paths and does not accept '-' (stdin)",
                ));
            }
            _ if raw.starts_with('-') => {
                return Err(CliErr::usage(format!(
                    "unknown flag '{raw}' for `forma-fea compare`"
                )));
            }
            _ => {
                pos.push(raw.to_string());
                i += 1;
            }
        }
    }

    if pos.len() != 2 {
        return Err(CliErr::usage(
            "`forma-fea compare` requires <baseline.(json|csv|frd|dat)> <variant.(json|csv|frd|dat)>",
        ));
    }

    let mut tol = FeaCompareTolerance::default();
    if let Some(max_pct) = tol_pct {
        tol.max_rel_delta_pct = max_pct;
        tol.warn_rel_delta_pct = (max_pct * 0.4).min(tol.warn_rel_delta_pct);
    }

    let src_a = FeaCompareSource::File(PathBuf::from(&pos[0]));
    let src_b = FeaCompareSource::File(PathBuf::from(&pos[1]));
    let report = compare_inputs(
        &src_a,
        &src_b,
        &FeaCompareOptions {
            tolerance: tol,
            chart_svg,
            chart_png,
        },
    )
    .map_err(|e| CliErr::from_fea(e, as_json))?;

    if as_json {
        let text = report
            .to_json_pretty()
            .map_err(|e| CliErr::from_fea(e, as_json))?;
        println!("{text}");
    } else {
        println!("{}", report.format_compact());
    }
    if strict && !report.report.passed {
        Ok(ExitCode::CheckFail)
    } else {
        Ok(ExitCode::Ok)
    }
}

fn parse_bridge_mode(raw: &str) -> Result<BridgeMode, CliErr> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "dry-run" | "dry_run" | "dryrun" => Ok(BridgeMode::DryRun),
        "local" => Ok(BridgeMode::Local),
        "docker" => Ok(BridgeMode::Docker),
        "ssh" => Ok(BridgeMode::Ssh),
        other => Err(CliErr::usage(format!(
            "unknown --mode '{other}' (expected dry-run|local|docker|ssh)"
        ))),
    }
}

fn discover_inp_stem(dir: &Path) -> Result<(PathBuf, String), CliErr> {
    let candidates_in = |d: &Path| -> Vec<String> {
        let Ok(rd) = std::fs::read_dir(d) else {
            return Vec::new();
        };
        let mut stems = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("inp"))
            {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    stems.push(stem.to_string());
                }
            }
        }
        stems.sort();
        stems
    };

    let direct = candidates_in(dir);
    if direct.len() == 1 {
        return Ok((dir.to_path_buf(), direct[0].clone()));
    }
    if direct.len() > 1 {
        return Err(CliErr::usage(format!(
            "multiple .inp files found in '{}' ({}); pass --case-stem STEM",
            dir.display(),
            direct.join(", ")
        )));
    }
    let ccx_sub = dir.join("calculix");
    let sub = candidates_in(&ccx_sub);
    if sub.len() == 1 {
        return Ok((ccx_sub, sub[0].clone()));
    }
    Err(CliErr::usage(format!(
        "no unique .inp file found in '{}'; pass --case-stem STEM",
        dir.display()
    )))
}

fn run_cmd_verify(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut case_dir: Option<PathBuf> = None;
    let mut case_stem: Option<String> = None;
    let mut mode = BridgeMode::DryRun;
    let mut omp_threads: usize = 4;
    let mut ccx_executable: Option<String> = None;
    let mut docker_image: Option<String> = None;
    let mut ssh_host: Option<String> = None;
    let mut ssh_user: Option<String> = None;
    let mut ssh_port: Option<u16> = None;
    let mut remote_dir: Option<String> = None;
    let mut ssh_key: Option<PathBuf> = None;
    let mut results_dir: Option<PathBuf> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        match flag {
            "--case-stem" | "--stem" => {
                case_stem = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--mode" => {
                mode = parse_bridge_mode(next_value(args, &mut i, inline, flag)?)?;
            }
            "--omp-threads" | "--threads" => {
                let v = next_value(args, &mut i, inline, flag)?;
                omp_threads = v.parse::<usize>().map_err(|_| {
                    CliErr::usage(format!("{flag} requires a positive integer, got '{v}'"))
                })?;
            }
            "--ccx-exe" => {
                ccx_executable = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--docker-image" => {
                docker_image = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--ssh-host" => {
                ssh_host = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--ssh-user" => {
                ssh_user = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--ssh-port" => {
                let v = next_value(args, &mut i, inline, flag)?;
                ssh_port = Some(v.parse::<u16>().map_err(|_| {
                    CliErr::usage(format!("--ssh-port requires a valid TCP port, got '{v}'"))
                })?);
            }
            "--remote-dir" => {
                remote_dir = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--ssh-key" => {
                ssh_key = Some(PathBuf::from(next_value(args, &mut i, inline, flag)?));
            }
            "--results-dir" => {
                results_dir = Some(PathBuf::from(next_value(args, &mut i, inline, flag)?));
            }
            "--json" => {
                reject_inline(inline, flag)?;
                as_json = true;
                i += 1;
            }
            _ if raw.starts_with('-') => {
                return Err(CliErr::usage(format!(
                    "unknown flag '{raw}' for `forma-fea verify`"
                )));
            }
            _ => {
                if case_dir.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-fea verify`"
                    )));
                }
                case_dir = Some(PathBuf::from(raw));
                i += 1;
            }
        }
    }

    let raw_dir =
        case_dir.ok_or_else(|| CliErr::usage("`forma-fea verify` requires <case_dir>"))?;
    let (resolved_dir, stem) = match case_stem {
        Some(s) => (raw_dir, s),
        None => discover_inp_stem(&raw_dir)?,
    };

    let mut req = FeaVerifyRequest::new(mode, resolved_dir, stem);
    req.omp_threads = omp_threads;
    req.ccx_executable = ccx_executable;
    req.docker_image = docker_image;
    req.results_dir = results_dir;
    if let Some(host) = ssh_host {
        req.ssh = Some(SshConfig {
            host,
            user: ssh_user,
            port: ssh_port,
            remote_dir: remote_dir.unwrap_or_else(|| "~/forma_fea_verify".into()),
            identity_file: ssh_key,
        });
    }

    let res = execute_calculix_verify(&req).map_err(|e| CliErr::from_fea(e, as_json))?;
    if as_json {
        let text = serde_json::to_string_pretty(&res)
            .map_err(|e| CliErr::runtime(format!("JSON serialization failed: {e}"), as_json))?;
        println!("{text}");
    } else {
        println!("{}", res.summary);
        for step in &res.plan.steps {
            println!("  [{}] {}", step.label, step.shell_preview);
        }
    }
    if res.succeeded {
        Ok(ExitCode::Ok)
    } else {
        Ok(ExitCode::RuntimeErr)
    }
}

fn dispatch() -> Result<ExitCode, CliErr> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return Ok(ExitCode::Ok);
    }

    match args[0].as_str() {
        "-V" | "--version" | "version" => {
            println!("forma-fea {VERSION}");
            Ok(ExitCode::Ok)
        }
        "--mcp" | "mcp" => {
            if args.len() > 1 {
                return Err(CliErr::usage("`--mcp` does not take extra arguments"));
            }
            mcp::run_mcp_stdio().map_err(|e| CliErr::from_fea(e, false))?;
            Ok(ExitCode::Ok)
        }
        "spec" => run_cmd_spec(&args[1..]),
        "run" => run_cmd_run(&args[1..]),
        "sweep" => run_cmd_sweep(&args[1..]),
        "inspect" => run_cmd_inspect(&args[1..]),
        "export" => run_cmd_export(&args[1..]),
        "compare" => run_cmd_compare(&args[1..]),
        "lint-inp" => run_cmd_lint_inp(&args[1..]),
        "verify" => run_cmd_verify(&args[1..]),
        other => Err(CliErr::usage(format!(
            "unknown subcommand '{other}'. Run `forma-fea --help`."
        ))),
    }
}

fn main() {
    match dispatch() {
        Ok(code) => {
            if !matches!(code, ExitCode::Ok) {
                process::exit(code as i32);
            }
        }
        Err(err) => {
            if err.json {
                println!(
                    "{}",
                    serde_json::json!({ "ok": false, "error": err.message })
                );
            } else {
                eprintln!("ERR: {}", err.message);
            }
            process::exit(err.code as i32);
        }
    }
}
