//! Strictly offline environment diagnostics for `forma doctor [--json]`.
//!
//! Reports three tiers without making any network requests:
//! 1. Core binaries (`forma` and sibling/PATH `forma-mcp`)
//! 2. `Optional Addons` (`forma-print`, `forma-cfd`, `forma-fea`, `forma-server`)
//! 3. Optional external `Companion App` / `Reference Solver` tools (`blender`, `ccx`, `docker`, `openfoam`)

use serde_json::{json, Value};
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

#[derive(Debug, Clone)]
struct CoreEntry {
    name: &'static str,
    role: &'static str,
    required: bool,
    status: CheckStatus,
    path: Option<PathBuf>,
    source: Option<DiscoverySource>,
    executable: bool,
    version: Option<String>,
    version_match: Option<bool>,
    detail: Option<String>,
}

#[derive(Debug, Clone)]
struct AddonEntry {
    name: &'static str,
    subcommand: Option<&'static str>,
    status: CheckStatus,
    path: Option<PathBuf>,
    source: Option<DiscoverySource>,
    executable: bool,
    version: Option<String>,
    version_match: Option<bool>,
    detail: Option<String>,
}

#[derive(Debug, Clone)]
struct ExternalToolEntry {
    name: &'static str,
    category: &'static str,
    hint: &'static str,
    binary: Option<&'static str>,
    status: CheckStatus,
    path: Option<PathBuf>,
    source: Option<DiscoverySource>,
    executable: bool,
    version: Option<String>,
    detail: Option<String>,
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
                eprintln!("ERR: unexpected argument '{other}' for `forma doctor`. Run `forma --help`.");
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

    let forma_entry = check_core_forma(&current_exe, version);
    let mcp_entry = check_core_mcp(exe_dir.as_deref(), version);
    let core = vec![forma_entry, mcp_entry];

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

    let mut errors = Vec::new();
    for entry in &core {
        if entry.status == CheckStatus::Error {
            errors.push(format_error_line(
                entry.name,
                entry.path.as_deref(),
                entry.detail.as_deref(),
            ));
        }
    }
    for entry in &addons {
        if entry.status == CheckStatus::Error {
            errors.push(format_error_line(
                entry.name,
                entry.path.as_deref(),
                entry.detail.as_deref(),
            ));
        }
    }

    DoctorReport {
        forma_version: version,
        core,
        addons,
        external_tools,
        errors,
    }
}

fn format_error_line(name: &str, path: Option<&Path>, detail: Option<&str>) -> String {
    let msg = detail.unwrap_or("diagnostic check failed");
    match path {
        Some(p) => format!("{name} ({}): {msg}", p.display()),
        None => format!("{name}: {msg}"),
    }
}

fn check_core_forma(
    current_exe: &Result<PathBuf, std::io::Error>,
    version: &'static str,
) -> CoreEntry {
    match current_exe {
        Ok(path) => {
            if is_executable_file(path) {
                CoreEntry {
                    name: "forma",
                    role: "core_cli",
                    required: true,
                    status: CheckStatus::Ok,
                    path: Some(path.clone()),
                    source: Some(DiscoverySource::SelfExe),
                    executable: true,
                    version: Some(version.to_string()),
                    version_match: Some(true),
                    detail: None,
                }
            } else {
                CoreEntry {
                    name: "forma",
                    role: "core_cli",
                    required: true,
                    status: CheckStatus::Error,
                    path: Some(path.clone()),
                    source: Some(DiscoverySource::SelfExe),
                    executable: false,
                    version: Some(version.to_string()),
                    version_match: Some(true),
                    detail: Some("core binary is missing or not executable".to_string()),
                }
            }
        }
        Err(e) => CoreEntry {
            name: "forma",
            role: "core_cli",
            required: true,
            status: CheckStatus::Error,
            path: None,
            source: Some(DiscoverySource::SelfExe),
            executable: false,
            version: Some(version.to_string()),
            version_match: Some(true),
            detail: Some(format!("failed to locate running `forma` binary: {e}")),
        },
    }
}

fn check_core_mcp(exe_dir: Option<&Path>, expected_version: &str) -> CoreEntry {
    match locate_forma_binary("forma-mcp", exe_dir) {
        LocatedBinary::Missing => CoreEntry {
            name: "forma-mcp",
            role: "core_mcp",
            required: false,
            status: CheckStatus::Missing,
            path: None,
            source: None,
            executable: false,
            version: None,
            version_match: None,
            detail: Some(
                "missing (optional) — CLI-only / Offline Sandbox Kit; required for MCP hosts"
                    .to_string(),
            ),
        },
        LocatedBinary::BrokenSymlink { path, source } => CoreEntry {
            name: "forma-mcp",
            role: "core_mcp",
            required: false,
            status: CheckStatus::Error,
            path: Some(path),
            source: Some(source),
            executable: false,
            version: None,
            version_match: None,
            detail: Some("broken symlink".to_string()),
        },
        LocatedBinary::Found { path, source } => {
            if !is_executable_file(&path) {
                return CoreEntry {
                    name: "forma-mcp",
                    role: "core_mcp",
                    required: false,
                    status: CheckStatus::Error,
                    path: Some(path),
                    source: Some(source),
                    executable: false,
                    version: None,
                    version_match: None,
                    detail: Some("file is not executable (missing execute permission)".to_string()),
                };
            }

            match run_probe(&path, &[], Some(MCP_INIT_REQUEST), PROBE_TIMEOUT) {
                ProbeOutcome::SpawnFailed(e) => CoreEntry {
                    name: "forma-mcp",
                    role: "core_mcp",
                    required: false,
                    status: CheckStatus::Error,
                    path: Some(path),
                    source: Some(source),
                    executable: false,
                    version: None,
                    version_match: None,
                    detail: Some(format!("failed to execute: {e}")),
                },
                ProbeOutcome::TimedOut => CoreEntry {
                    name: "forma-mcp",
                    role: "core_mcp",
                    required: false,
                    status: CheckStatus::Error,
                    path: Some(path),
                    source: Some(source),
                    executable: true,
                    version: None,
                    version_match: None,
                    detail: Some("MCP initialize probe timed out (5s)".to_string()),
                },
                ProbeOutcome::Completed {
                    exit_code,
                    stdout,
                    stderr,
                } => {
                    if exit_code != Some(0) {
                        return CoreEntry {
                            name: "forma-mcp",
                            role: "core_mcp",
                            required: false,
                            status: CheckStatus::Error,
                            path: Some(path),
                            source: Some(source),
                            executable: true,
                            version: None,
                            version_match: None,
                            detail: Some(format_exit_error(exit_code, &stderr, &stdout)),
                        };
                    }
                    match parse_mcp_initialize_version(&stdout) {
                        Ok(found_version) => {
                            let matches = found_version == expected_version;
                            let detail = if matches {
                                None
                            } else {
                                Some(format!(
                                    "version mismatch: found {found_version}, expected {expected_version}"
                                ))
                            };
                            CoreEntry {
                                name: "forma-mcp",
                                role: "core_mcp",
                                required: false,
                                status: if matches {
                                    CheckStatus::Ok
                                } else {
                                    CheckStatus::Error
                                },
                                path: Some(path),
                                source: Some(source),
                                executable: true,
                                version: Some(found_version),
                                version_match: Some(matches),
                                detail,
                            }
                        }
                        Err(reason) => CoreEntry {
                            name: "forma-mcp",
                            role: "core_mcp",
                            required: false,
                            status: CheckStatus::Error,
                            path: Some(path),
                            source: Some(source),
                            executable: true,
                            version: None,
                            version_match: None,
                            detail: Some(reason),
                        },
                    }
                }
            }
        }
    }
}

fn check_addon(
    name: &'static str,
    subcommand: Option<&'static str>,
    exe_dir: Option<&Path>,
    expected_version: &str,
) -> AddonEntry {
    match locate_forma_binary(name, exe_dir) {
        LocatedBinary::Missing => AddonEntry {
            name,
            subcommand,
            status: CheckStatus::Missing,
            path: None,
            source: None,
            executable: false,
            version: None,
            version_match: None,
            detail: Some("missing (optional)".to_string()),
        },
        LocatedBinary::BrokenSymlink { path, source } => AddonEntry {
            name,
            subcommand,
            status: CheckStatus::Error,
            path: Some(path),
            source: Some(source),
            executable: false,
            version: None,
            version_match: None,
            detail: Some("broken symlink".to_string()),
        },
        LocatedBinary::Found { path, source } => {
            if !is_executable_file(&path) {
                return AddonEntry {
                    name,
                    subcommand,
                    status: CheckStatus::Error,
                    path: Some(path),
                    source: Some(source),
                    executable: false,
                    version: None,
                    version_match: None,
                    detail: Some("file is not executable (missing execute permission)".to_string()),
                };
            }

            match run_probe(&path, &["--version"], None, PROBE_TIMEOUT) {
                ProbeOutcome::SpawnFailed(e) => AddonEntry {
                    name,
                    subcommand,
                    status: CheckStatus::Error,
                    path: Some(path),
                    source: Some(source),
                    executable: false,
                    version: None,
                    version_match: None,
                    detail: Some(format!("failed to execute: {e}")),
                },
                ProbeOutcome::TimedOut => AddonEntry {
                    name,
                    subcommand,
                    status: CheckStatus::Error,
                    path: Some(path),
                    source: Some(source),
                    executable: true,
                    version: None,
                    version_match: None,
                    detail: Some("`--version` probe timed out (5s)".to_string()),
                },
                ProbeOutcome::Completed {
                    exit_code,
                    stdout,
                    stderr,
                } => {
                    if exit_code != Some(0) {
                        return AddonEntry {
                            name,
                            subcommand,
                            status: CheckStatus::Error,
                            path: Some(path),
                            source: Some(source),
                            executable: true,
                            version: None,
                            version_match: None,
                            detail: Some(format_exit_error(exit_code, &stderr, &stdout)),
                        };
                    }
                    match parse_forma_version(name, &stdout) {
                        Some(found_version) => {
                            let matches = found_version == expected_version;
                            let detail = if matches {
                                None
                            } else {
                                Some(format!(
                                    "version mismatch: found {found_version}, expected {expected_version}"
                                ))
                            };
                            AddonEntry {
                                name,
                                subcommand,
                                status: if matches {
                                    CheckStatus::Ok
                                } else {
                                    CheckStatus::Error
                                },
                                path: Some(path),
                                source: Some(source),
                                executable: true,
                                version: Some(found_version),
                                version_match: Some(matches),
                                detail,
                            }
                        }
                        None => AddonEntry {
                            name,
                            subcommand,
                            status: CheckStatus::Error,
                            path: Some(path),
                            source: Some(source),
                            executable: true,
                            version: None,
                            version_match: None,
                            detail: Some(
                                "could not parse version from `--version` output".to_string(),
                            ),
                        },
                    }
                }
            }
        }
    }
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

    let Some((path, source)) = found else {
        let detail = if explicit_env {
            "missing (optional) — BLENDER_BIN not found or not executable".to_string()
        } else {
            "missing (optional)".to_string()
        };
        return ExternalToolEntry {
            name: "blender",
            category: "companion_app",
            hint: "Companion App for .blend export",
            binary: Some("blender"),
            status: CheckStatus::Missing,
            path: None,
            source: None,
            executable: false,
            version: None,
            detail: Some(detail),
        };
    };

    match run_probe(&path, &["--version"], None, PROBE_TIMEOUT) {
        ProbeOutcome::SpawnFailed(e) => ExternalToolEntry {
            name: "blender",
            category: "companion_app",
            hint: "Companion App for .blend export",
            binary: Some("blender"),
            status: CheckStatus::Warn,
            path: Some(path),
            source: Some(source),
            executable: false,
            version: None,
            detail: Some(format!("failed to execute: {e}")),
        },
        ProbeOutcome::TimedOut => ExternalToolEntry {
            name: "blender",
            category: "companion_app",
            hint: "Companion App for .blend export",
            binary: Some("blender"),
            status: CheckStatus::Warn,
            path: Some(path),
            source: Some(source),
            executable: true,
            version: None,
            detail: Some("`--version` probe timed out (5s)".to_string()),
        },
        ProbeOutcome::Completed {
            exit_code,
            stdout,
            stderr,
        } => {
            let ver = first_non_empty_line(&stdout).or_else(|| first_non_empty_line(&stderr));
            if exit_code == Some(0) {
                ExternalToolEntry {
                    name: "blender",
                    category: "companion_app",
                    hint: "Companion App for .blend export",
                    binary: Some("blender"),
                    status: CheckStatus::Ok,
                    path: Some(path),
                    source: Some(source),
                    executable: true,
                    version: ver,
                    detail: None,
                }
            } else {
                ExternalToolEntry {
                    name: "blender",
                    category: "companion_app",
                    hint: "Companion App for .blend export",
                    binary: Some("blender"),
                    status: CheckStatus::Warn,
                    path: Some(path),
                    source: Some(source),
                    executable: true,
                    version: ver,
                    detail: Some(format_exit_error(exit_code, &stderr, &stdout)),
                }
            }
        }
    }
}

fn check_ccx() -> ExternalToolEntry {
    let Some(path) = find_executable_in_path("ccx") else {
        return ExternalToolEntry {
            name: "ccx",
            category: "reference_solver",
            hint: "CalculiX Reference Solver for forma-fea",
            binary: Some("ccx"),
            status: CheckStatus::Missing,
            path: None,
            source: None,
            executable: false,
            version: None,
            detail: Some("missing (optional)".to_string()),
        };
    };

    match run_probe(&path, &["-v"], None, PROBE_TIMEOUT) {
        ProbeOutcome::SpawnFailed(e) => ExternalToolEntry {
            name: "ccx",
            category: "reference_solver",
            hint: "CalculiX Reference Solver for forma-fea",
            binary: Some("ccx"),
            status: CheckStatus::Warn,
            path: Some(path),
            source: Some(DiscoverySource::Path),
            executable: false,
            version: None,
            detail: Some(format!("failed to execute: {e}")),
        },
        ProbeOutcome::TimedOut => ExternalToolEntry {
            name: "ccx",
            category: "reference_solver",
            hint: "CalculiX Reference Solver for forma-fea",
            binary: Some("ccx"),
            status: CheckStatus::Warn,
            path: Some(path),
            source: Some(DiscoverySource::Path),
            executable: true,
            version: None,
            detail: Some("`-v` probe timed out (5s)".to_string()),
        },
        ProbeOutcome::Completed {
            exit_code,
            stdout,
            stderr,
        } => {
            let ver = extract_ccx_version(&stdout, &stderr);
            if exit_code == Some(0) || ver.is_some() {
                ExternalToolEntry {
                    name: "ccx",
                    category: "reference_solver",
                    hint: "CalculiX Reference Solver for forma-fea",
                    binary: Some("ccx"),
                    status: CheckStatus::Ok,
                    path: Some(path),
                    source: Some(DiscoverySource::Path),
                    executable: true,
                    version: ver,
                    detail: None,
                }
            } else {
                ExternalToolEntry {
                    name: "ccx",
                    category: "reference_solver",
                    hint: "CalculiX Reference Solver for forma-fea",
                    binary: Some("ccx"),
                    status: CheckStatus::Warn,
                    path: Some(path),
                    source: Some(DiscoverySource::Path),
                    executable: true,
                    version: None,
                    detail: Some(format_exit_error(exit_code, &stderr, &stdout)),
                }
            }
        }
    }
}

fn check_docker() -> ExternalToolEntry {
    let Some(path) = find_executable_in_path("docker") else {
        return ExternalToolEntry {
            name: "docker",
            category: "reference_solver",
            hint: "container runtime for CFD/FEA Reference Solvers",
            binary: Some("docker"),
            status: CheckStatus::Missing,
            path: None,
            source: None,
            executable: false,
            version: None,
            detail: Some("missing (optional)".to_string()),
        };
    };

    // Strictly use `docker --version` (client-only, zero daemon/network contact).
    match run_probe(&path, &["--version"], None, PROBE_TIMEOUT) {
        ProbeOutcome::SpawnFailed(e) => ExternalToolEntry {
            name: "docker",
            category: "reference_solver",
            hint: "container runtime for CFD/FEA Reference Solvers",
            binary: Some("docker"),
            status: CheckStatus::Warn,
            path: Some(path),
            source: Some(DiscoverySource::Path),
            executable: false,
            version: None,
            detail: Some(format!("failed to execute: {e}")),
        },
        ProbeOutcome::TimedOut => ExternalToolEntry {
            name: "docker",
            category: "reference_solver",
            hint: "container runtime for CFD/FEA Reference Solvers",
            binary: Some("docker"),
            status: CheckStatus::Warn,
            path: Some(path),
            source: Some(DiscoverySource::Path),
            executable: true,
            version: None,
            detail: Some("`--version` probe timed out (5s)".to_string()),
        },
        ProbeOutcome::Completed {
            exit_code,
            stdout,
            stderr,
        } => {
            let ver = first_non_empty_line(&stdout).or_else(|| first_non_empty_line(&stderr));
            if exit_code == Some(0) {
                ExternalToolEntry {
                    name: "docker",
                    category: "reference_solver",
                    hint: "container runtime for CFD/FEA Reference Solvers",
                    binary: Some("docker"),
                    status: CheckStatus::Ok,
                    path: Some(path),
                    source: Some(DiscoverySource::Path),
                    executable: true,
                    version: ver,
                    detail: None,
                }
            } else {
                ExternalToolEntry {
                    name: "docker",
                    category: "reference_solver",
                    hint: "container runtime for CFD/FEA Reference Solvers",
                    binary: Some("docker"),
                    status: CheckStatus::Warn,
                    path: Some(path),
                    source: Some(DiscoverySource::Path),
                    executable: true,
                    version: ver,
                    detail: Some(format_exit_error(exit_code, &stderr, &stdout)),
                }
            }
        }
    }
}

fn check_openfoam() -> ExternalToolEntry {
    let resolved = find_executable_in_path("simpleFoam")
        .map(|p| ("simpleFoam", p))
        .or_else(|| find_executable_in_path("openfoam").map(|p| ("openfoam", p)));

    let Some((bin_name, path)) = resolved else {
        return ExternalToolEntry {
            name: "openfoam",
            category: "reference_solver",
            hint: "OpenFOAM Reference Solver for forma-cfd",
            binary: None,
            status: CheckStatus::Missing,
            path: None,
            source: None,
            executable: false,
            version: None,
            detail: Some("missing (optional)".to_string()),
        };
    };

    let wm_version = std::env::var("WM_PROJECT_VERSION")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(|v| format_openfoam_wm_version(&v));

    let probe_arg = if bin_name == "simpleFoam" {
        "-help"
    } else {
        "--version"
    };

    match run_probe(&path, &[probe_arg], None, PROBE_TIMEOUT) {
        ProbeOutcome::SpawnFailed(e) => ExternalToolEntry {
            name: "openfoam",
            category: "reference_solver",
            hint: "OpenFOAM Reference Solver for forma-cfd",
            binary: Some(bin_name),
            status: CheckStatus::Warn,
            path: Some(path),
            source: Some(DiscoverySource::Path),
            executable: false,
            version: wm_version,
            detail: Some(format!("failed to execute: {e}")),
        },
        ProbeOutcome::TimedOut => ExternalToolEntry {
            name: "openfoam",
            category: "reference_solver",
            hint: "OpenFOAM Reference Solver for forma-cfd",
            binary: Some(bin_name),
            status: CheckStatus::Warn,
            path: Some(path),
            source: Some(DiscoverySource::Path),
            executable: true,
            version: wm_version,
            detail: Some(format!("`{probe_arg}` probe timed out (5s)")),
        },
        ProbeOutcome::Completed {
            exit_code,
            stdout,
            stderr,
        } => {
            let probed_version = if bin_name == "simpleFoam" {
                extract_openfoam_version(&stdout, &stderr, exit_code == Some(0))
            } else {
                first_non_empty_line(&stdout).or_else(|| first_non_empty_line(&stderr))
            };
            let version = wm_version.or(probed_version);
            if bin_name == "simpleFoam" || exit_code == Some(0) || version.is_some() {
                ExternalToolEntry {
                    name: "openfoam",
                    category: "reference_solver",
                    hint: "OpenFOAM Reference Solver for forma-cfd",
                    binary: Some(bin_name),
                    status: CheckStatus::Ok,
                    path: Some(path),
                    source: Some(DiscoverySource::Path),
                    executable: true,
                    version,
                    detail: None,
                }
            } else {
                ExternalToolEntry {
                    name: "openfoam",
                    category: "reference_solver",
                    hint: "OpenFOAM Reference Solver for forma-cfd",
                    binary: Some(bin_name),
                    status: CheckStatus::Warn,
                    path: Some(path),
                    source: Some(DiscoverySource::Path),
                    executable: true,
                    version: None,
                    detail: Some(format_exit_error(exit_code, &stderr, &stdout)),
                }
            }
        }
    }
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

    let stdout_handle = child.stdout.take().map(|r| {
        std::thread::spawn(move || read_capped(r, MAX_CAPTURE_BYTES))
    });
    let stderr_handle = child.stderr.take().map(|r| {
        std::thread::spawn(move || read_capped(r, MAX_CAPTURE_BYTES))
    });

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
        return Err(
            "invalid MCP initialize response (missing result.serverInfo)".to_string(),
        );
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

fn extract_openfoam_version(stdout: &str, stderr: &str, exited_ok: bool) -> Option<String> {
    for line in stdout.lines().chain(stderr.lines()).map(str::trim) {
        if line.is_empty() {
            continue;
        }
        if line.to_ascii_lowercase().contains("openfoam") {
            return Some(truncate_line(line));
        }
    }
    if exited_ok {
        first_non_empty_line(stdout).or_else(|| first_non_empty_line(stderr))
    } else {
        None
    }
}

impl DoctorReport {
    fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }

    fn to_json(&self) -> Value {
        let core_ok = self
            .core
            .iter()
            .filter(|e| e.status == CheckStatus::Ok)
            .count();
        let addons_installed = self
            .addons
            .iter()
            .filter(|e| e.status != CheckStatus::Missing)
            .count();
        let addons_ok = self
            .addons
            .iter()
            .filter(|e| e.status == CheckStatus::Ok)
            .count();
        let external_available = self
            .external_tools
            .iter()
            .filter(|e| e.status == CheckStatus::Ok)
            .count();

        let core_json: Vec<Value> = self
            .core
            .iter()
            .map(|e| {
                json!({
                    "name": e.name,
                    "role": e.role,
                    "status": e.status.as_str(),
                    "required": e.required,
                    "path": e.path.as_ref().map(|p| p.display().to_string()),
                    "source": e.source.map(DiscoverySource::as_str),
                    "executable": e.executable,
                    "version": e.version,
                    "version_match": e.version_match,
                    "detail": e.detail,
                })
            })
            .collect();

        let addons_json: Vec<Value> = self
            .addons
            .iter()
            .map(|e| {
                json!({
                    "name": e.name,
                    "subcommand": e.subcommand,
                    "status": e.status.as_str(),
                    "optional": true,
                    "path": e.path.as_ref().map(|p| p.display().to_string()),
                    "source": e.source.map(DiscoverySource::as_str),
                    "executable": e.executable,
                    "version": e.version,
                    "version_match": e.version_match,
                    "detail": e.detail,
                })
            })
            .collect();

        let external_json: Vec<Value> = self
            .external_tools
            .iter()
            .map(|e| {
                json!({
                    "name": e.name,
                    "category": e.category,
                    "binary": e.binary,
                    "status": e.status.as_str(),
                    "optional": true,
                    "path": e.path.as_ref().map(|p| p.display().to_string()),
                    "source": e.source.map(DiscoverySource::as_str),
                    "executable": e.executable,
                    "version": e.version,
                    "detail": e.detail,
                })
            })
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
            write_forma_row(
                &mut out,
                e.status,
                e.name,
                e.version.as_deref(),
                e.path.as_deref(),
                e.source,
                e.detail.as_deref(),
            );
        }
        out.push('\n');

        out.push_str("Optional Addons:\n");
        for e in &self.addons {
            write_forma_row(
                &mut out,
                e.status,
                e.name,
                e.version.as_deref(),
                e.path.as_deref(),
                e.source,
                e.detail.as_deref(),
            );
        }
        out.push('\n');

        out.push_str("Optional External Tools (Companion App / Reference Solvers):\n");
        for e in &self.external_tools {
            write_external_row(&mut out, e);
        }
        out.push('\n');

        let core_ok = self
            .core
            .iter()
            .filter(|e| e.status == CheckStatus::Ok)
            .count();
        let addons_ok = self
            .addons
            .iter()
            .filter(|e| e.status == CheckStatus::Ok)
            .count();
        let external_ok = self
            .external_tools
            .iter()
            .filter(|e| e.status == CheckStatus::Ok)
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

fn write_forma_row(
    out: &mut String,
    status: CheckStatus,
    name: &str,
    version: Option<&str>,
    path: Option<&Path>,
    source: Option<DiscoverySource>,
    detail: Option<&str>,
) {
    let _ = write!(out, "  {} {:<13}", status.badge(), name);
    match status {
        CheckStatus::Missing => {
            let _ = writeln!(out, " {}", detail.unwrap_or("missing (optional)"));
        }
        CheckStatus::Ok => {
            if let Some(ver) = version {
                let _ = write!(out, " {ver}");
            }
            if let Some(p) = path {
                let _ = write!(out, "  {}", p.display());
            }
            if let Some(src) = source {
                let _ = write!(out, " ({})", src.as_str());
            }
            out.push('\n');
        }
        CheckStatus::Warn | CheckStatus::Error => {
            if let Some(ver) = version {
                let _ = write!(out, " {ver}");
            }
            if let Some(p) = path {
                let _ = write!(out, "  {}", p.display());
            }
            if let Some(src) = source {
                let _ = write!(out, " ({})", src.as_str());
            }
            if let Some(d) = detail {
                let _ = write!(out, " — {d}");
            }
            out.push('\n');
        }
    }
}

fn write_external_row(out: &mut String, e: &ExternalToolEntry) {
    let _ = write!(out, "  {} {:<13}", e.status.badge(), e.name);
    match e.status {
        CheckStatus::Missing => {
            let msg = e.detail.as_deref().unwrap_or("missing (optional)");
            let _ = writeln!(out, " {msg} — {}", e.hint);
        }
        CheckStatus::Ok => {
            if let Some(ref ver) = e.version {
                let _ = write!(out, " {ver}");
            } else {
                let _ = write!(out, " available");
            }
            if let Some(ref p) = e.path {
                let _ = write!(out, "  {}", p.display());
            }
            if let Some(src) = e.source {
                let _ = write!(out, " ({})", src.as_str());
            }
            out.push('\n');
        }
        CheckStatus::Warn | CheckStatus::Error => {
            if let Some(ref p) = e.path {
                let _ = write!(out, " {}", p.display());
            }
            if let Some(src) = e.source {
                let _ = write!(out, " ({})", src.as_str());
            }
            if let Some(ref d) = e.detail {
                let _ = write!(out, " — {d}");
            }
            out.push('\n');
        }
    }
}
