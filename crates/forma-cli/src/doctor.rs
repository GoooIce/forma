//! Strictly offline environment diagnostics for `forma doctor [--json]`.
//!
//! Reports three tiers without making any network requests:
//! 1. Core binaries (`forma` and sibling/PATH `forma-mcp`)
//! 2. `Optional Addons` (`forma-print`, `forma-cfd`, `forma-fea`, `forma-server`)
//! 3. Optional external `Companion App` / `Reference Solver` tools (`blender`, `ccx`, `docker`, `openfoam`)

use serde_json::{json, Map, Value};
use std::fmt::Write as FmtWrite;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::time::{Duration, Instant};

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CAPTURE_BYTES: usize = 64 * 1024;
const MAX_VERSION_LINE_CHARS: usize = 120;
const MCP_INIT_REQUEST: &[u8] =
    b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CheckStatus {
    Ok,
    Missing,
    Warn,
    Error,
}

impl CheckStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Missing => "missing",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }

    fn badge(self) -> &'static str {
        match self {
            Self::Ok => "[ok]     ",
            Self::Missing => "[missing]",
            Self::Warn => "[warn]   ",
            Self::Error => "[ERROR]  ",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiscoverySource {
    SelfExe,
    Sibling,
    Path,
    Env,
    PlatformDefault,
}

impl DiscoverySource {
    fn as_str(self) -> &'static str {
        match self {
            Self::SelfExe => "self",
            Self::Sibling => "sibling",
            Self::Path => "path",
            Self::Env => "env",
            Self::PlatformDefault => "platform_default",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoreRole {
    CoreCli,
    CoreMcp,
}

impl CoreRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::CoreCli => "core_cli",
            Self::CoreMcp => "core_mcp",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExternalToolCategory {
    CompanionApp,
    ReferenceSolver,
}

impl ExternalToolCategory {
    fn as_str(self) -> &'static str {
        match self {
            Self::CompanionApp => "companion_app",
            Self::ReferenceSolver => "reference_solver",
        }
    }
}

#[derive(Debug, Clone)]
struct ProbeBase {
    name: &'static str,
    status: CheckStatus,
    path: Option<PathBuf>,
    source: Option<DiscoverySource>,
    executable: bool,
    version: Option<String>,
    detail: Option<String>,
}

impl ProbeBase {
    fn missing(name: &'static str, detail: impl Into<String>) -> Self {
        Self {
            name,
            status: CheckStatus::Missing,
            path: None,
            source: None,
            executable: false,
            version: None,
            detail: Some(detail.into()),
        }
    }

    fn ok(
        name: &'static str,
        path: PathBuf,
        source: DiscoverySource,
        version: Option<String>,
    ) -> Self {
        Self {
            name,
            status: CheckStatus::Ok,
            path: Some(path),
            source: Some(source),
            executable: true,
            version,
            detail: None,
        }
    }

    fn issue(
        name: &'static str,
        status: CheckStatus,
        path: Option<PathBuf>,
        source: Option<DiscoverySource>,
        executable: bool,
        version: Option<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            name,
            status,
            path,
            source,
            executable,
            version,
            detail: Some(detail.into()),
        }
    }

    fn to_json_map(&self) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert("name".into(), json!(self.name));
        map.insert("status".into(), json!(self.status.as_str()));
        map.insert(
            "path".into(),
            json!(self.path.as_ref().map(|p| p.display().to_string())),
        );
        map.insert(
            "source".into(),
            json!(self.source.map(DiscoverySource::as_str)),
        );
        map.insert("executable".into(), json!(self.executable));
        map.insert("version".into(), json!(self.version));
        map.insert("detail".into(), json!(self.detail));
        map
    }

    fn format_error_line(&self) -> String {
        let msg = self.detail.as_deref().unwrap_or("diagnostic check failed");
        match self.path.as_deref() {
            Some(p) => format!("{} ({}): {msg}", self.name, p.display()),
            None => format!("{}: {msg}", self.name),
        }
    }
}

#[derive(Debug, Clone)]
struct CoreEntry {
    role: CoreRole,
    required: bool,
    version_match: Option<bool>,
    probe: ProbeBase,
}

impl CoreEntry {
    fn to_json(&self) -> Value {
        let mut map = self.probe.to_json_map();
        map.insert("role".into(), json!(self.role.as_str()));
        map.insert("required".into(), json!(self.required));
        map.insert("version_match".into(), json!(self.version_match));
        Value::Object(map)
    }
}

#[derive(Debug, Clone)]
struct AddonEntry {
    subcommand: Option<&'static str>,
    version_match: Option<bool>,
    probe: ProbeBase,
}

impl AddonEntry {
    fn to_json(&self) -> Value {
        let mut map = self.probe.to_json_map();
        map.insert("subcommand".into(), json!(self.subcommand));
        map.insert("optional".into(), json!(true));
        map.insert("version_match".into(), json!(self.version_match));
        Value::Object(map)
    }
}

#[derive(Debug, Clone, Copy)]
struct ExternalToolMeta {
    name: &'static str,
    category: ExternalToolCategory,
    hint: &'static str,
    binary: Option<&'static str>,
}

#[derive(Debug, Clone)]
struct ExternalToolEntry {
    meta: ExternalToolMeta,
    probe: ProbeBase,
}

impl ExternalToolEntry {
    fn to_json(&self) -> Value {
        let mut map = self.probe.to_json_map();
        map.insert("category".into(), json!(self.meta.category.as_str()));
        map.insert("binary".into(), json!(self.meta.binary));
        map.insert("optional".into(), json!(true));
        Value::Object(map)
    }
}

struct RowFormatter<'a> {
    probe: &'a ProbeBase,
    missing_hint: Option<&'a str>,
    ok_fallback_label: Option<&'a str>,
    show_version_on_issue: bool,
}

impl RowFormatter<'_> {
    fn write_to(&self, out: &mut String) {
        let p = self.probe;
        let _ = write!(out, "  {} {:<13}", p.status.badge(), p.name);
        match p.status {
            CheckStatus::Missing => {
                let msg = p.detail.as_deref().unwrap_or("missing (optional)");
                if let Some(hint) = self.missing_hint {
                    let _ = writeln!(out, " {msg} — {hint}");
                } else {
                    let _ = writeln!(out, " {msg}");
                }
            }
            CheckStatus::Ok => {
                if let Some(ver) = p.version.as_deref() {
                    let _ = write!(out, " {ver}");
                } else if let Some(label) = self.ok_fallback_label {
                    let _ = write!(out, " {label}");
                }
                if let Some(path) = p.path.as_deref() {
                    let _ = write!(out, "  {}", path.display());
                }
                if let Some(src) = p.source {
                    let _ = write!(out, " ({})", src.as_str());
                }
                out.push('\n');
            }
            CheckStatus::Warn | CheckStatus::Error => {
                if self.show_version_on_issue {
                    if let Some(ver) = p.version.as_deref() {
                        let _ = write!(out, " {ver}");
                    }
                    if let Some(path) = p.path.as_deref() {
                        let _ = write!(out, "  {}", path.display());
                    }
                } else if let Some(path) = p.path.as_deref() {
                    let _ = write!(out, " {}", path.display());
                }
                if let Some(src) = p.source {
                    let _ = write!(out, " ({})", src.as_str());
                }
                if let Some(detail) = p.detail.as_deref() {
                    let _ = write!(out, " — {detail}");
                }
                out.push('\n');
            }
        }
    }
}

#[derive(Debug)]
struct DoctorReport {
    forma_version: &'static str,
    core: Vec<CoreEntry>,
    addons: Vec<AddonEntry>,
    external_tools: Vec<ExternalToolEntry>,
    errors: Vec<String>,
}

enum LocatedBinary {
    Found {
        path: PathBuf,
        source: DiscoverySource,
    },
    BrokenSymlink {
        path: PathBuf,
        source: DiscoverySource,
    },
    Missing,
}

enum ProbeOutcome {
    Completed {
        exit_code: Option<i32>,
        stdout: String,
        stderr: String,
    },
    SpawnFailed(std::io::Error),
    TimedOut,
}

pub fn run(args: &[String], version: &'static str) -> ! {
    let mut as_json = false;
    for arg in args {
        match arg.as_str() {
            "--json" => as_json = true,
            "-h" | "--help" => {
                println!(
                    "forma doctor — strictly offline environment diagnostics\n\
                     \n\
                     USAGE:\n\
                       forma doctor [--json]\n\
                     \n\
                     OPTIONS:\n\
                       --json    Emit machine-readable JSON diagnostics to stdout\n\
                     \n\
                     EXIT CODES:\n\
                       0  Core installation healthy (missing optional addons/tools are non-fatal)\n\
                       1  Corrupted/unexecutable core binary, broken addon, or version mismatch\n\
                       2  Invalid CLI usage or flag"
                );
                process::exit(0);
            }
            other if other.starts_with('-') => {
                eprintln!("ERR: unknown flag '{other}' for `forma doctor`. Run `forma --help`.");
                process::exit(2);
            }
            other => {
                eprintln!(
                    "ERR: unexpected argument '{other}' for `forma doctor`. Run `forma --help`."
                );
                process::exit(2);
            }
        }
    }

    let report = collect_report(version);
    if as_json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.to_human_text());
    }
    if report.is_ok() {
        process::exit(0);
    }
    process::exit(1);
}

fn collect_report(version: &'static str) -> DoctorReport {
    let current_exe = std::env::current_exe();
    let exe_dir = current_exe
        .as_ref()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));

    let core = vec![
        check_core_forma(&current_exe, version),
        check_core_mcp(exe_dir.as_deref(), version),
    ];

    let addon_specs: [(&str, Option<&str>); 4] = [
        ("forma-print", Some("print")),
        ("forma-cfd", Some("cfd")),
        ("forma-fea", Some("fea")),
        ("forma-server", None),
    ];
    let addons: Vec<AddonEntry> = addon_specs
        .iter()
        .map(|(name, subcmd)| check_addon(name, *subcmd, exe_dir.as_deref(), version))
        .collect();

    let external_tools = vec![
        check_blender(),
        check_ccx(),
        check_docker(),
        check_openfoam(),
    ];

    let errors = core
        .iter()
        .map(|e| &e.probe)
        .chain(addons.iter().map(|e| &e.probe))
        .filter(|p| p.status == CheckStatus::Error)
        .map(ProbeBase::format_error_line)
        .collect();

    DoctorReport {
        forma_version: version,
        core,
        addons,
        external_tools,
        errors,
    }
}

fn check_core_forma(
    current_exe: &Result<PathBuf, std::io::Error>,
    version: &'static str,
) -> CoreEntry {
    let probe = match current_exe {
        Ok(path) if is_executable_file(path) => ProbeBase::ok(
            "forma",
            path.clone(),
            DiscoverySource::SelfExe,
            Some(version.to_string()),
        ),
        Ok(path) => ProbeBase::issue(
            "forma",
            CheckStatus::Error,
            Some(path.clone()),
            Some(DiscoverySource::SelfExe),
            false,
            Some(version.to_string()),
            "core binary is missing or not executable",
        ),
        Err(e) => ProbeBase::issue(
            "forma",
            CheckStatus::Error,
            None,
            Some(DiscoverySource::SelfExe),
            false,
            Some(version.to_string()),
            format!("failed to locate running `forma` binary: {e}"),
        ),
    };
    CoreEntry {
        role: CoreRole::CoreCli,
        required: true,
        version_match: Some(true),
        probe,
    }
}

struct FormaBinaryProbe<'a> {
    name: &'static str,
    exe_dir: Option<&'a Path>,
    missing_detail: &'static str,
    probe_args: &'static [&'static str],
    stdin_bytes: Option<&'static [u8]>,
    probe_label: &'static str,
    expected_version: &'a str,
}

fn probe_forma_binary(
    spec: &FormaBinaryProbe<'_>,
    parse_version: impl FnOnce(&str) -> Result<String, String>,
) -> (ProbeBase, Option<bool>) {
    let name = spec.name;
    match locate_forma_binary(name, spec.exe_dir) {
        LocatedBinary::Missing => (ProbeBase::missing(name, spec.missing_detail), None),
        LocatedBinary::BrokenSymlink { path, source } => (
            ProbeBase::issue(
                name,
                CheckStatus::Error,
                Some(path),
                Some(source),
                false,
                None,
                "broken symlink",
            ),
            None,
        ),
        LocatedBinary::Found { path, source } => {
            if !is_executable_file(&path) {
                return (
                    ProbeBase::issue(
                        name,
                        CheckStatus::Error,
                        Some(path),
                        Some(source),
                        false,
                        None,
                        "file is not executable (missing execute permission)",
                    ),
                    None,
                );
            }

            match run_probe(&path, spec.probe_args, spec.stdin_bytes, PROBE_TIMEOUT) {
                ProbeOutcome::SpawnFailed(e) => (
                    ProbeBase::issue(
                        name,
                        CheckStatus::Error,
                        Some(path),
                        Some(source),
                        false,
                        None,
                        format!("failed to execute: {e}"),
                    ),
                    None,
                ),
                ProbeOutcome::TimedOut => (
                    ProbeBase::issue(
                        name,
                        CheckStatus::Error,
                        Some(path),
                        Some(source),
                        true,
                        None,
                        format!("{} probe timed out (5s)", spec.probe_label),
                    ),
                    None,
                ),
                ProbeOutcome::Completed {
                    exit_code,
                    stdout,
                    stderr,
                } => {
                    if exit_code != Some(0) {
                        return (
                            ProbeBase::issue(
                                name,
                                CheckStatus::Error,
                                Some(path),
                                Some(source),
                                true,
                                None,
                                format_exit_error(exit_code, &stderr, &stdout),
                            ),
                            None,
                        );
                    }
                    match parse_version(&stdout) {
                        Ok(found_version) if found_version == spec.expected_version => (
                            ProbeBase::ok(name, path, source, Some(found_version)),
                            Some(true),
                        ),
                        Ok(found_version) => {
                            let detail = format!(
                                "version mismatch: found {found_version}, expected {}",
                                spec.expected_version
                            );
                            (
                                ProbeBase::issue(
                                    name,
                                    CheckStatus::Error,
                                    Some(path),
                                    Some(source),
                                    true,
                                    Some(found_version),
                                    detail,
                                ),
                                Some(false),
                            )
                        }
                        Err(reason) => (
                            ProbeBase::issue(
                                name,
                                CheckStatus::Error,
                                Some(path),
                                Some(source),
                                true,
                                None,
                                reason,
                            ),
                            None,
                        ),
                    }
                }
            }
        }
    }
}

fn check_core_mcp(exe_dir: Option<&Path>, expected_version: &str) -> CoreEntry {
    let (probe, version_match) = probe_forma_binary(
        &FormaBinaryProbe {
            name: "forma-mcp",
            exe_dir,
            missing_detail:
                "missing (optional) — CLI-only / Offline Sandbox Kit; required for MCP hosts",
            probe_args: &[],
            stdin_bytes: Some(MCP_INIT_REQUEST),
            probe_label: "MCP initialize",
            expected_version,
        },
        parse_mcp_initialize_version,
    );
    CoreEntry {
        role: CoreRole::CoreMcp,
        required: false,
        version_match,
        probe,
    }
}

fn check_addon(
    name: &'static str,
    subcommand: Option<&'static str>,
    exe_dir: Option<&Path>,
    expected_version: &str,
) -> AddonEntry {
    let (probe, version_match) = probe_forma_binary(
        &FormaBinaryProbe {
            name,
            exe_dir,
            missing_detail: "missing (optional)",
            probe_args: &["--version"],
            stdin_bytes: None,
            probe_label: "`--version`",
            expected_version,
        },
        |stdout| {
            parse_forma_version(name, stdout)
                .ok_or_else(|| "could not parse version from `--version` output".to_string())
        },
    );
    AddonEntry {
        subcommand,
        version_match,
        probe,
    }
}

fn probe_external_tool(
    meta: ExternalToolMeta,
    found: Option<(PathBuf, DiscoverySource)>,
    missing_detail: Option<String>,
    probe_arg: &str,
    fallback_version: Option<String>,
    eval: impl FnOnce(Option<i32>, &str, &str) -> (CheckStatus, Option<String>, Option<String>),
) -> ExternalToolEntry {
    let Some((path, source)) = found else {
        let detail = missing_detail.unwrap_or_else(|| "missing (optional)".to_string());
        return ExternalToolEntry {
            meta,
            probe: ProbeBase::missing(meta.name, detail),
        };
    };

    let probe = match run_probe(&path, &[probe_arg], None, PROBE_TIMEOUT) {
        ProbeOutcome::SpawnFailed(e) => ProbeBase::issue(
            meta.name,
            CheckStatus::Warn,
            Some(path),
            Some(source),
            false,
            fallback_version,
            format!("failed to execute: {e}"),
        ),
        ProbeOutcome::TimedOut => ProbeBase::issue(
            meta.name,
            CheckStatus::Warn,
            Some(path),
            Some(source),
            true,
            fallback_version,
            format!("`{probe_arg}` probe timed out (5s)"),
        ),
        ProbeOutcome::Completed {
            exit_code,
            stdout,
            stderr,
        } => {
            let (status, version, detail) = eval(exit_code, &stdout, &stderr);
            ProbeBase {
                name: meta.name,
                status,
                path: Some(path),
                source: Some(source),
                executable: true,
                version,
                detail,
            }
        }
    };

    ExternalToolEntry { meta, probe }
}

fn check_blender() -> ExternalToolEntry {
    let explicit_env = std::env::var("BLENDER_BIN")
        .ok()
        .is_some_and(|v| !v.trim().is_empty());
    let candidates = forma_core::export::blender_candidates();

    let mut found: Option<(PathBuf, DiscoverySource)> = None;
    for cand in &candidates {
        if has_path_separator(cand) {
            let p = PathBuf::from(cand);
            if is_executable_file(&p) {
                let src = if explicit_env {
                    DiscoverySource::Env
                } else {
                    DiscoverySource::PlatformDefault
                };
                found = Some((p, src));
                break;
            }
        } else if let Some(p) = find_executable_in_path(cand) {
            let src = if explicit_env {
                DiscoverySource::Env
            } else {
                DiscoverySource::Path
            };
            found = Some((p, src));
            break;
        }
    }

    let missing_detail = explicit_env
        .then(|| "missing (optional) — BLENDER_BIN not found or not executable".to_string());
    let meta = ExternalToolMeta {
        name: "blender",
        category: ExternalToolCategory::CompanionApp,
        hint: "Companion App for .blend export",
        binary: Some("blender"),
    };

    probe_external_tool(
        meta,
        found,
        missing_detail,
        "--version",
        None,
        |exit_code, stdout, stderr| {
            let ver = first_non_empty_line(stdout).or_else(|| first_non_empty_line(stderr));
            if exit_code == Some(0) {
                (CheckStatus::Ok, ver, None)
            } else {
                (
                    CheckStatus::Warn,
                    ver,
                    Some(format_exit_error(exit_code, stderr, stdout)),
                )
            }
        },
    )
}

fn check_ccx() -> ExternalToolEntry {
    let found = find_executable_in_path("ccx").map(|p| (p, DiscoverySource::Path));
    let meta = ExternalToolMeta {
        name: "ccx",
        category: ExternalToolCategory::ReferenceSolver,
        hint: "CalculiX Reference Solver for forma-fea",
        binary: Some("ccx"),
    };

    probe_external_tool(
        meta,
        found,
        None,
        "-v",
        None,
        |exit_code, stdout, stderr| {
            let ver = extract_ccx_version(stdout, stderr);
            if exit_code == Some(0) || ver.is_some() {
                (CheckStatus::Ok, ver, None)
            } else {
                (
                    CheckStatus::Warn,
                    None,
                    Some(format_exit_error(exit_code, stderr, stdout)),
                )
            }
        },
    )
}

fn check_docker() -> ExternalToolEntry {
    let found = find_executable_in_path("docker").map(|p| (p, DiscoverySource::Path));
    let meta = ExternalToolMeta {
        name: "docker",
        category: ExternalToolCategory::ReferenceSolver,
        hint: "container runtime for CFD/FEA Reference Solvers",
        binary: Some("docker"),
    };

    // Strictly use `docker --version` (client-only, zero daemon/network contact).
    probe_external_tool(
        meta,
        found,
        None,
        "--version",
        None,
        |exit_code, stdout, stderr| {
            let ver = first_non_empty_line(stdout).or_else(|| first_non_empty_line(stderr));
            if exit_code == Some(0) {
                (CheckStatus::Ok, ver, None)
            } else {
                (
                    CheckStatus::Warn,
                    ver,
                    Some(format_exit_error(exit_code, stderr, stdout)),
                )
            }
        },
    )
}

fn check_openfoam() -> ExternalToolEntry {
    let resolved = find_executable_in_path("simpleFoam")
        .map(|p| ("simpleFoam", p))
        .or_else(|| find_executable_in_path("openfoam").map(|p| ("openfoam", p)));

    let (bin_name, found) = match resolved {
        Some((bin, path)) => (Some(bin), Some((path, DiscoverySource::Path))),
        None => (None, None),
    };

    let wm_version = std::env::var("WM_PROJECT_VERSION")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(|v| format_openfoam_wm_version(&v));

    let probe_arg = if bin_name == Some("simpleFoam") {
        "-help"
    } else {
        "--version"
    };

    let meta = ExternalToolMeta {
        name: "openfoam",
        category: ExternalToolCategory::ReferenceSolver,
        hint: "OpenFOAM Reference Solver for forma-cfd",
        binary: bin_name,
    };

    let is_simple_foam = bin_name == Some("simpleFoam");
    probe_external_tool(
        meta,
        found,
        None,
        probe_arg,
        wm_version.clone(),
        |exit_code, stdout, stderr| {
            let probed_version = if is_simple_foam {
                extract_openfoam_version(stdout, stderr, exit_code == Some(0))
            } else if exit_code == Some(0) {
                first_non_empty_line(stdout).or_else(|| first_non_empty_line(stderr))
            } else {
                None
            };
            let version = wm_version.or(probed_version);
            let looks_like_help =
                is_simple_foam && help_output_looks_like_openfoam(stdout, stderr);
            if exit_code == Some(0) || version.is_some() || looks_like_help {
                (CheckStatus::Ok, version, None)
            } else {
                (
                    CheckStatus::Warn,
                    None,
                    Some(format_exit_error(exit_code, stderr, stdout)),
                )
            }
        },
    )
}

fn locate_forma_binary(base_name: &str, exe_dir: Option<&Path>) -> LocatedBinary {
    let bin_name = format!("{base_name}{}", std::env::consts::EXE_SUFFIX);
    if let Some(dir) = exe_dir {
        let candidate = dir.join(&bin_name);
        if let Some(located) = inspect_forma_candidate(candidate, DiscoverySource::Sibling) {
            return located;
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let candidate = dir.join(&bin_name);
            if let Some(located) = inspect_forma_candidate(candidate, DiscoverySource::Path) {
                return located;
            }
        }
    }
    LocatedBinary::Missing
}

fn inspect_forma_candidate(path: PathBuf, source: DiscoverySource) -> Option<LocatedBinary> {
    if let Ok(meta) = std::fs::metadata(&path) {
        if meta.is_file() {
            return Some(LocatedBinary::Found { path, source });
        }
        return None;
    }
    if let Ok(sym) = std::fs::symlink_metadata(&path) {
        if sym.file_type().is_symlink() {
            return Some(LocatedBinary::BrokenSymlink { path, source });
        }
    }
    None
}

fn has_path_separator(s: &str) -> bool {
    s.contains('/') || s.contains('\\') || Path::new(s).is_absolute()
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find_executable_in_path(tool: &str) -> Option<PathBuf> {
    let trimmed = tool.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(trimmed);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            for ext in ["exe", "cmd", "bat"] {
                let with_ext = dir.join(format!("{trimmed}.{ext}"));
                if is_executable_file(&with_ext) {
                    return Some(with_ext);
                }
            }
        }
    }
    None
}

fn read_capped<R: Read>(mut reader: R, max_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let remaining = max_bytes.saturating_sub(buf.len());
                if remaining > 0 {
                    buf.extend_from_slice(&chunk[..n.min(remaining)]);
                }
            }
        }
    }
    buf
}

fn run_probe(
    path: &Path,
    args: &[&str],
    stdin_bytes: Option<&[u8]>,
    timeout: Duration,
) -> ProbeOutcome {
    let mut cmd = Command::new(path);
    cmd.args(args)
        .stdin(if stdin_bytes.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return ProbeOutcome::SpawnFailed(e),
    };

    if let Some(bytes) = stdin_bytes {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(bytes);
            let _ = stdin.flush();
            // Dropping stdin closes the pipe so stdio servers see EOF after responding.
        }
    }

    let stdout_handle = child
        .stdout
        .take()
        .map(|r| std::thread::spawn(move || read_capped(r, MAX_CAPTURE_BYTES)));
    let stderr_handle = child
        .stderr
        .take()
        .map(|r| std::thread::spawn(move || read_capped(r, MAX_CAPTURE_BYTES)));

    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let stdout_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    let Some(st) = status else {
        return ProbeOutcome::TimedOut;
    };

    ProbeOutcome::Completed {
        exit_code: st.code(),
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
    }
}

fn format_exit_error(exit_code: Option<i32>, stderr: &str, stdout: &str) -> String {
    let status_text = match exit_code {
        Some(code) => format!("exited with status {code}"),
        None => "terminated by signal".to_string(),
    };
    let snippet = first_non_empty_line(stderr).or_else(|| first_non_empty_line(stdout));
    match snippet {
        Some(line) => format!("{status_text}: {line}"),
        None => status_text,
    }
}

fn truncate_line(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= MAX_VERSION_LINE_CHARS {
        return trimmed.to_string();
    }
    let prefix: String = trimmed.chars().take(MAX_VERSION_LINE_CHARS - 3).collect();
    format!("{prefix}...")
}

fn first_non_empty_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(truncate_line)
}

fn is_semver_like(token: &str) -> bool {
    let mut bytes = token.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_digit()
        && token.contains('.')
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+'))
}

fn parse_forma_version(expected_name: &str, stdout: &str) -> Option<String> {
    let line = stdout.lines().map(str::trim).find(|l| !l.is_empty())?;
    let raw_token = if let Some(rest) = line.strip_prefix(expected_name) {
        if !rest.starts_with(char::is_whitespace) {
            return None;
        }
        rest.split_whitespace().next()?
    } else {
        // Only allow a bare single-token version (never a mismatched binary name prefix).
        let mut parts = line.split_whitespace();
        let first = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        first
    };
    let normalized = raw_token.strip_prefix('v').unwrap_or(raw_token);
    if is_semver_like(normalized) {
        Some(normalized.to_string())
    } else {
        None
    }
}

fn parse_mcp_initialize_version(stdout: &str) -> Result<String, String> {
    let Some(line) = stdout.lines().map(str::trim).find(|l| !l.is_empty()) else {
        return Err("empty response from MCP initialize probe".to_string());
    };
    let val: Value = serde_json::from_str(line)
        .map_err(|e| format!("invalid JSON from MCP initialize probe: {e}"))?;
    let Some(server_info) = val.get("result").and_then(|r| r.get("serverInfo")) else {
        return Err("invalid MCP initialize response (missing result.serverInfo)".to_string());
    };
    if let Some(name) = server_info.get("name").and_then(Value::as_str) {
        if name != "forma-mcp" {
            return Err(format!(
                "unexpected MCP serverInfo.name '{name}' (expected 'forma-mcp')"
            ));
        }
    }
    let Some(ver) = server_info
        .get("version")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|v| !v.is_empty())
    else {
        return Err(
            "invalid MCP initialize response (missing result.serverInfo.version)".to_string(),
        );
    };
    Ok(ver.to_string())
}

fn is_decorative_banner(line: &str) -> bool {
    !line.is_empty()
        && line
            .chars()
            .all(|c| matches!(c, '*' | '-' | '=' | '_' | '#') || c.is_whitespace())
}

fn extract_ccx_version(stdout: &str, stderr: &str) -> Option<String> {
    let combined = stdout.lines().chain(stderr.lines()).map(str::trim);
    let mut fallback: Option<String> = None;
    for line in combined {
        if line.is_empty() || is_decorative_banner(line) {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.contains("calculix") || lower.contains("version") {
            return Some(truncate_line(line));
        }
        if fallback.is_none() {
            fallback = Some(truncate_line(line));
        }
    }
    fallback
}

fn format_openfoam_wm_version(ver: &str) -> String {
    if ver.to_ascii_lowercase().starts_with("openfoam") {
        truncate_line(ver)
    } else {
        truncate_line(&format!("OpenFOAM {ver}"))
    }
}

fn looks_like_linker_error(lower: &str) -> bool {
    lower.contains("libopenfoam")
        || lower.contains("error while loading")
        || lower.contains("cannot open shared object")
        || lower.contains("dyld:")
}

fn extract_openfoam_version(stdout: &str, stderr: &str, exited_ok: bool) -> Option<String> {
    for line in stdout.lines().chain(stderr.lines()).map(str::trim) {
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.contains("openfoam") && !looks_like_linker_error(&lower) {
            return Some(truncate_line(line));
        }
    }
    if exited_ok {
        first_non_empty_line(stdout).or_else(|| first_non_empty_line(stderr))
    } else {
        None
    }
}

fn help_output_looks_like_openfoam(stdout: &str, stderr: &str) -> bool {
    let mut has_usage = false;
    let mut has_of_hint = false;
    for line in stdout.lines().chain(stderr.lines()) {
        let lower = line.to_ascii_lowercase();
        if looks_like_linker_error(&lower) {
            continue;
        }
        if lower.contains("openfoam") {
            return true;
        }
        if lower.contains("usage:") {
            has_usage = true;
        }
        if lower.contains("simplefoam") || lower.contains("-case") {
            has_of_hint = true;
        }
    }
    has_usage && has_of_hint
}

impl DoctorReport {
    fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }

    fn to_json(&self) -> Value {
        let core_ok = self
            .core
            .iter()
            .filter(|e| e.probe.status == CheckStatus::Ok)
            .count();
        let addons_installed = self
            .addons
            .iter()
            .filter(|e| e.probe.status != CheckStatus::Missing)
            .count();
        let addons_ok = self
            .addons
            .iter()
            .filter(|e| e.probe.status == CheckStatus::Ok)
            .count();
        let external_available = self
            .external_tools
            .iter()
            .filter(|e| e.probe.status == CheckStatus::Ok)
            .count();

        let core_json: Vec<Value> = self.core.iter().map(CoreEntry::to_json).collect();
        let addons_json: Vec<Value> = self.addons.iter().map(AddonEntry::to_json).collect();
        let external_json: Vec<Value> = self
            .external_tools
            .iter()
            .map(ExternalToolEntry::to_json)
            .collect();

        json!({
            "ok": self.is_ok(),
            "offline": true,
            "forma_version": self.forma_version,
            "target": {
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
            },
            "core": core_json,
            "addons": addons_json,
            "external_tools": external_json,
            "errors": self.errors,
            "summary": {
                "core_ok": core_ok,
                "core_total": self.core.len(),
                "addons_installed": addons_installed,
                "addons_ok": addons_ok,
                "addons_total": self.addons.len(),
                "external_available": external_available,
                "external_total": self.external_tools.len(),
                "error_count": self.errors.len(),
            }
        })
    }

    fn to_human_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Forma Doctor {} (offline, {}/{})",
            self.forma_version,
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        out.push('\n');

        out.push_str("Core:\n");
        for e in &self.core {
            RowFormatter {
                probe: &e.probe,
                missing_hint: None,
                ok_fallback_label: None,
                show_version_on_issue: true,
            }
            .write_to(&mut out);
        }
        out.push('\n');

        out.push_str("Optional Addons:\n");
        for e in &self.addons {
            RowFormatter {
                probe: &e.probe,
                missing_hint: None,
                ok_fallback_label: None,
                show_version_on_issue: true,
            }
            .write_to(&mut out);
        }
        out.push('\n');

        out.push_str("Optional External Tools (Companion App / Reference Solvers):\n");
        for e in &self.external_tools {
            RowFormatter {
                probe: &e.probe,
                missing_hint: Some(e.meta.hint),
                ok_fallback_label: Some("available"),
                show_version_on_issue: false,
            }
            .write_to(&mut out);
        }
        out.push('\n');

        let core_ok = self
            .core
            .iter()
            .filter(|e| e.probe.status == CheckStatus::Ok)
            .count();
        let addons_ok = self
            .addons
            .iter()
            .filter(|e| e.probe.status == CheckStatus::Ok)
            .count();
        let external_ok = self
            .external_tools
            .iter()
            .filter(|e| e.probe.status == CheckStatus::Ok)
            .count();

        if self.is_ok() {
            let _ = writeln!(
                out,
                "Status: OK (core={}/{}, addons={}/{}, external={}/{})",
                core_ok,
                self.core.len(),
                addons_ok,
                self.addons.len(),
                external_ok,
                self.external_tools.len()
            );
        } else {
            let _ = writeln!(out, "Status: FAILED ({} error(s))", self.errors.len());
            for err in &self.errors {
                let _ = writeln!(out, "  - {err}");
            }
        }
        out
    }
}
