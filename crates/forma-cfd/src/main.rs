//! forma-cfd: CLI and opt-in 4-tool MCP binary for the Forma CFD Optional Addon.

use forma_cfd::bridge::{
    execute_verify, BridgeMode, SshConfig, VerifyBackend, VerifyRequest,
};
use forma_cfd::gci::MIN_GCI_REFINEMENT_RATIO;
use forma_cfd::mcp;
use forma_cfd::pipeline::{
    compare_inputs, export_case, inspect_case, run_case, CompareOptions, CompareSource,
    ExportOptions, ExportTarget, InspectOptions, RunOptions,
};
use forma_cfd::spec_doc::SPEC_CFD;
use forma_cfd::sweep::{run_sweep, SweepOptions};
use forma_cfd::{lint_fluent_udf, CaseSpec, CfdError, HookVariant, UdfLintSeverity};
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

    fn from_cfd(err: CfdError, json: bool) -> Self {
        Self::runtime(err.to_string(), json)
    }
}

fn print_help() {
    println!(
        "forma-cfd {VERSION} — pure-Rust CFD Optional Addon for Forma\n\
         \n\
         USAGE:\n\
           forma-cfd spec\n\
           forma-cfd run <case.(toml|json)|-> [--out-dir DIR] [--no-solve] [--no-export] [--no-charts] [--gci] [--gci-ratio R] [--gci-target PCT] [--json]\n\
           forma-cfd sweep <case.(toml|json)|-> [--out-dir DIR] [--max-points N] [--no-chart] [--json]\n\
           forma-cfd inspect <case.(toml|json)|-> [--mesh] [--stl FILE] [--json]\n\
           forma-cfd lint-udf <file.c|-> [--json]\n\
           forma-cfd compare <a.(json|out|xy|csv)> [b.(json|out|xy|csv)] [--column NAME] [--chart-svg FILE] [--chart-png FILE] [--json]\n\
           forma-cfd export <case.(toml|json)|-> --out-dir DIR [--target all|fluent|openfoam|stl] [--variant baseline|variant] [--json]\n\
           forma-cfd verify <case_dir> --backend openfoam|fluent [--mode dry-run|local|docker|ssh] [--mpi-ranks N] [--ssh-host HOST] [--json]\n\
           forma-cfd --mcp | mcp\n\
           forma-cfd --version | -V | version\n\
           forma-cfd --help | -h | help"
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
        let spec = CaseSpec::from_str_auto(&text).map_err(|e| CliErr::from_cfd(e, json))?;
        Ok((spec, None))
    } else {
        let path = Path::new(arg);
        let spec = CaseSpec::from_file(path).map_err(|e| CliErr::from_cfd(e, json))?;
        let base_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf);
        Ok((spec, base_dir))
    }
}

fn run_cmd_run(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut case_arg: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut solve = true;
    let mut export = true;
    let mut charts = true;
    let mut gci = false;
    let mut gci_ratio: Option<f64> = None;
    let mut gci_target: Option<f64> = None;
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
            "--gci-target" => {
                let v = next_value(args, &mut i, inline, flag)?;
                let parsed = v.parse::<f64>().map_err(|_| {
                    CliErr::usage(format!("--gci-target requires a finite percentage, got '{v}'"))
                })?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(CliErr::usage(format!(
                        "--gci-target must be finite and > 0, got '{v}'"
                    )));
                }
                gci_target = Some(parsed);
                gci = true;
            }
            "--json" => {
                reject_inline(inline, flag)?;
                as_json = true;
                i += 1;
            }
            _ if raw != "-" && raw.starts_with('-') => {
                return Err(CliErr::usage(format!(
                    "unknown flag '{raw}' for `forma-cfd run`"
                )));
            }
            _ => {
                if case_arg.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-cfd run`"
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
        .ok_or_else(|| CliErr::usage("`forma-cfd run` requires <case.(toml|json)|->"))?;
    let (spec, base_dir) = load_case_arg(case_str, as_json)?;

    let opts = RunOptions {
        base_dir,
        solve,
        export,
        charts,
        gci,
        gci_ratio,
        gci_target,
        ..RunOptions::default()
    };
    let report = run_case(&spec, out_dir.as_deref(), &opts)
        .map_err(|e| CliErr::from_cfd(e, as_json))?;

    if as_json {
        let text = report
            .to_json_pretty()
            .map_err(|e| CliErr::from_cfd(e, as_json))?;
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
                    CliErr::usage(format!("--max-points requires a positive integer, got '{v}'"))
                })?;
                if parsed == 0 {
                    return Err(CliErr::usage("--max-points must be >= 1, got '0'"));
                }
                max_points_override = Some(parsed);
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
                    "unknown flag '{raw}' for `forma-cfd sweep`"
                )));
            }
            _ => {
                if case_arg.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-cfd sweep`"
                    )));
                }
                case_arg = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let case_str = case_arg
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-cfd sweep` requires <case.(toml|json)|->"))?;
    let (spec, base_dir) = load_case_arg(case_str, as_json)?;

    let opts = SweepOptions {
        base_dir,
        out_dir,
        sweep: None,
        max_points_override,
        render_charts,
        chart_size: None,
    };
    let report = run_sweep(&spec, &opts).map_err(|e| CliErr::from_cfd(e, as_json))?;

    if as_json {
        let text = report
            .to_json_pretty()
            .map_err(|e| CliErr::from_cfd(e, as_json))?;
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
                    "unknown flag '{raw}' for `forma-cfd inspect`"
                )));
            }
            _ => {
                if case_arg.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-cfd inspect`"
                    )));
                }
                case_arg = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let case_str = case_arg
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-cfd inspect` requires <case.(toml|json)|->"))?;
    let (spec, base_dir) = load_case_arg(case_str, as_json)?;

    let report = inspect_case(
        &spec,
        &InspectOptions {
            base_dir,
            include_mesh,
            stl_out,
        },
    )
    .map_err(|e| CliErr::from_cfd(e, as_json))?;

    if as_json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| CliErr::runtime(format!("JSON serialization failed: {e}"), as_json))?;
        println!("{text}");
    } else {
        println!("{}", report.format_compact());
    }
    Ok(ExitCode::Ok)
}

fn run_cmd_lint_udf(args: &[String]) -> Result<ExitCode, CliErr> {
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
                    "unknown flag '{raw}' for `forma-cfd lint-udf`"
                )));
            }
            _ => {
                if input_arg.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-cfd lint-udf`"
                    )));
                }
                input_arg = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let src_arg = input_arg
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-cfd lint-udf` requires <file.c|->"))?;
    let source = if src_arg == "-" {
        read_stdin_utf8(as_json)?
    } else {
        std::fs::read_to_string(src_arg)
            .map_err(|e| CliErr::runtime(format!("failed reading '{src_arg}': {e}"), as_json))?
    };

    let report = lint_fluent_udf(&source);
    if as_json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| CliErr::runtime(format!("JSON serialization failed: {e}"), as_json))?;
        println!("{text}");
    } else {
        println!("{}", report.summary_line());
        for issue in &report.issues {
            let sev = match issue.severity {
                UdfLintSeverity::Error => "ERR",
                UdfLintSeverity::Warning => "WARN",
            };
            println!(
                "  [{sev}] line {} ({}): {} -> {}",
                issue.line, issue.rule_id, issue.message, issue.suggestion
            );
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
    let mut column: Option<String> = None;
    let mut chart_svg: Option<PathBuf> = None;
    let mut chart_png: Option<PathBuf> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        match flag {
            "--column" => {
                column = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--chart-svg" => {
                chart_svg = Some(PathBuf::from(next_value(args, &mut i, inline, flag)?));
            }
            "--chart-png" => {
                chart_png = Some(PathBuf::from(next_value(args, &mut i, inline, flag)?));
            }
            "--json" => {
                reject_inline(inline, flag)?;
                as_json = true;
                i += 1;
            }
            "-" => {
                return Err(CliErr::usage(
                    "`forma-cfd compare` requires file paths and does not accept '-' (stdin)",
                ));
            }
            _ if raw.starts_with('-') => {
                return Err(CliErr::usage(format!(
                    "unknown flag '{raw}' for `forma-cfd compare`"
                )));
            }
            _ => {
                pos.push(raw.to_string());
                i += 1;
            }
        }
    }

    if pos.is_empty() || pos.len() > 2 {
        return Err(CliErr::usage(
            "`forma-cfd compare` requires <a.(json|out|xy|csv)> [b.(json|out|xy|csv)]",
        ));
    }

    let src_a = CompareSource::File(PathBuf::from(&pos[0]));
    let src_b = pos.get(1).map(|p| CompareSource::File(PathBuf::from(p)));

    let report = compare_inputs(
        &src_a,
        src_b.as_ref(),
        &CompareOptions {
            column,
            chart_svg,
            chart_png,
        },
    )
    .map_err(|e| CliErr::from_cfd(e, as_json))?;

    if as_json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| CliErr::runtime(format!("JSON serialization failed: {e}"), as_json))?;
        println!("{text}");
    } else {
        println!("{}", report.format_compact());
    }
    Ok(ExitCode::Ok)
}

fn parse_variant_flag(raw: &str) -> Result<HookVariant, CliErr> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "baseline" | "base" => Ok(HookVariant::Baseline),
        "variant" | "var" => Ok(HookVariant::Variant),
        other => Err(CliErr::usage(format!(
            "unknown --variant '{other}' (expected baseline|variant)"
        ))),
    }
}

fn run_cmd_export(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut case_arg: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut target = ExportTarget::All;
    let mut variant = HookVariant::Baseline;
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
                target = ExportTarget::parse(v).map_err(|e| CliErr::usage(e.to_string()))?;
            }
            "--variant" => {
                let v = next_value(args, &mut i, inline, flag)?;
                variant = parse_variant_flag(v)?;
            }
            "--json" => {
                reject_inline(inline, flag)?;
                as_json = true;
                i += 1;
            }
            _ if raw != "-" && raw.starts_with('-') => {
                return Err(CliErr::usage(format!(
                    "unknown flag '{raw}' for `forma-cfd export`"
                )));
            }
            _ => {
                if case_arg.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-cfd export`"
                    )));
                }
                case_arg = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let case_str = case_arg
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-cfd export` requires <case.(toml|json)|->"))?;
    let dir = out_dir
        .as_deref()
        .ok_or_else(|| CliErr::usage("`forma-cfd export` requires --out-dir DIR"))?;
    let (spec, base_dir) = load_case_arg(case_str, as_json)?;

    let report = export_case(
        &spec,
        dir,
        &ExportOptions {
            base_dir,
            target,
            variant,
        },
    )
    .map_err(|e| CliErr::from_cfd(e, as_json))?;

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

fn parse_backend_flag(raw: &str) -> Result<VerifyBackend, CliErr> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "openfoam" | "of" => Ok(VerifyBackend::OpenFoam),
        "fluent" => Ok(VerifyBackend::Fluent),
        other => Err(CliErr::usage(format!(
            "unknown --backend '{other}' (expected openfoam|fluent)"
        ))),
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

fn run_cmd_verify(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut case_dir: Option<PathBuf> = None;
    let mut backend: Option<VerifyBackend> = None;
    let mut mode = BridgeMode::DryRun;
    let mut mpi_ranks: usize = 4;
    let mut docker_image: Option<String> = None;
    let mut openfoam_solver: Option<String> = None;
    let mut fluent_executable: Option<String> = None;
    let mut fluent_journal: Option<String> = None;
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
            "--backend" => {
                backend = Some(parse_backend_flag(next_value(args, &mut i, inline, flag)?)?);
            }
            "--mode" => {
                mode = parse_bridge_mode(next_value(args, &mut i, inline, flag)?)?;
            }
            "--mpi-ranks" => {
                let v = next_value(args, &mut i, inline, flag)?;
                mpi_ranks = v.parse::<usize>().map_err(|_| {
                    CliErr::usage(format!("--mpi-ranks requires a positive integer, got '{v}'"))
                })?;
            }
            "--docker-image" => {
                docker_image = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--solver" => {
                openfoam_solver = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--fluent-exe" => {
                fluent_executable = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--journal" => {
                fluent_journal = Some(next_value(args, &mut i, inline, flag)?.to_string());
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
                    "unknown flag '{raw}' for `forma-cfd verify`"
                )));
            }
            _ => {
                if case_dir.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected extra argument '{raw}' for `forma-cfd verify`"
                    )));
                }
                case_dir = Some(PathBuf::from(raw));
                i += 1;
            }
        }
    }

    let dir = case_dir
        .ok_or_else(|| CliErr::usage("`forma-cfd verify` requires <case_dir>"))?;
    let be = backend
        .ok_or_else(|| CliErr::usage("`forma-cfd verify` requires --backend openfoam|fluent"))?;

    let mut req = VerifyRequest::new(be, mode, dir);
    req.mpi_ranks = mpi_ranks;
    req.docker_image = docker_image;
    req.openfoam_solver = openfoam_solver;
    req.fluent_executable = fluent_executable;
    req.fluent_journal = fluent_journal;
    req.results_dir = results_dir;
    if let Some(host) = ssh_host {
        req.ssh = Some(SshConfig {
            host,
            user: ssh_user,
            port: ssh_port,
            remote_dir: remote_dir.unwrap_or_else(|| "~/forma_cfd_verify".into()),
            identity_file: ssh_key,
        });
    }

    let res = execute_verify(&req).map_err(|e| CliErr::from_cfd(e, as_json))?;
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
            println!("forma-cfd {VERSION}");
            Ok(ExitCode::Ok)
        }
        "--mcp" | "mcp" => {
            if args.len() > 1 {
                return Err(CliErr::usage("`--mcp` does not take extra arguments"));
            }
            mcp::run_mcp_stdio().map_err(|e| CliErr::from_cfd(e, false))?;
            Ok(ExitCode::Ok)
        }
        "spec" => {
            if !args[1..].is_empty() {
                return Err(CliErr::usage("`forma-cfd spec` does not take extra arguments"));
            }
            print!("{SPEC_CFD}");
            Ok(ExitCode::Ok)
        }
        "run" => run_cmd_run(&args[1..]),
        "sweep" => run_cmd_sweep(&args[1..]),
        "inspect" => run_cmd_inspect(&args[1..]),
        "lint-udf" => run_cmd_lint_udf(&args[1..]),
        "compare" => run_cmd_compare(&args[1..]),
        "export" => run_cmd_export(&args[1..]),
        "verify" => run_cmd_verify(&args[1..]),
        other => Err(CliErr::usage(format!(
            "unknown subcommand '{other}'. Run `forma-cfd --help`."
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
