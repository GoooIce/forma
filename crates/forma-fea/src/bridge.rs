//! Offline-first CalculiX (`ccx`) `Reference Solver` verification & dispatch bridge.
//!
//! Defaults safely to [`BridgeMode::DryRun`] (generating deterministic, auditable command
//! plans without spawning external processes or network calls) and supports opt-in
//! `Local`, `Docker`, and `Ssh` execution backed by `forma_cae::bridge`, with automatic
//! ingestion of `.frd` / `.dat` outputs when executed.

use crate::compare::{parse_calculix_dat_file, parse_calculix_frd_file, CalculixResult};
use crate::error::{FeaError, Result};
pub use forma_cae::bridge::{is_tool_available, BridgeMode, CommandStep, SshConfig, StepOutput};
use forma_cae::bridge::{
    execute_steps, format_shell_token, make_step, single_quote_posix, ssh_transport_args,
    validate_ssh,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Default CalculiX solver CLI executable (`ccx -i <case_stem>`).
pub const DEFAULT_CALCULIX_EXECUTABLE: &str = "ccx";
/// Default container image for containerized CalculiX (`ccx`) verification.
pub const DEFAULT_CALCULIX_DOCKER_IMAGE: &str = "calculix/ccx:2.21";

/// Request describing a CalculiX (`ccx`) verification or offline dry-run command plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeaVerifyRequest {
    pub mode: BridgeMode,
    pub case_dir: PathBuf,
    /// Case stem passed to `ccx -i <case_stem>` (trailing `.inp` is stripped automatically).
    pub case_stem: String,
    /// OpenMP thread count (`OMP_NUM_THREADS`) for CalculiX execution (default `4`).
    pub omp_threads: usize,
    /// Optional custom `ccx` binary path/name (default `"ccx"`).
    pub ccx_executable: Option<String>,
    /// Optional custom Docker image (default [`DEFAULT_CALCULIX_DOCKER_IMAGE`]).
    pub docker_image: Option<String>,
    /// Remote SSH target configuration (required for `BridgeMode::Ssh`).
    pub ssh: Option<SshConfig>,
    /// Local destination directory for downloaded remote SSH results.
    pub results_dir: Option<PathBuf>,
}

impl FeaVerifyRequest {
    /// Construct a verification request with explicit transport `mode` and safe defaults (`omp_threads = 4`).
    pub fn new(
        mode: BridgeMode,
        case_dir: impl Into<PathBuf>,
        case_stem: impl Into<String>,
    ) -> Self {
        Self {
            mode,
            case_dir: case_dir.into(),
            case_stem: case_stem.into(),
            omp_threads: 4,
            ccx_executable: None,
            docker_image: None,
            ssh: None,
            results_dir: None,
        }
    }

    /// Construct an offline-safe [`BridgeMode::DryRun`] verification request (default).
    pub fn dry_run(case_dir: impl Into<PathBuf>, case_stem: impl Into<String>) -> Self {
        Self::new(BridgeMode::DryRun, case_dir, case_stem)
    }
}

/// Deterministic, auditable CalculiX verification command plan produced by [`plan_calculix_verify`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeaVerifyPlan {
    pub mode: BridgeMode,
    pub case_dir: PathBuf,
    pub case_stem: String,
    pub omp_threads: usize,
    pub required_tools: Vec<String>,
    pub steps: Vec<CommandStep>,
    pub expected_artifacts: Vec<String>,
}

/// Result returned by [`execute_calculix_verify`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaVerifyResult {
    pub mode: BridgeMode,
    pub executed: bool,
    pub succeeded: bool,
    pub plan: FeaVerifyPlan,
    pub step_outputs: Vec<StepOutput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parsed_result: Option<CalculixResult>,
    /// Non-fatal result parsing diagnostics (e.g. `.frd` failed to parse and fell back to `.dat`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parse_warnings: Vec<String>,
    pub summary: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedTransport {
    Local,
    Docker,
    Ssh,
}

fn resolve_transport(req: &FeaVerifyRequest) -> Result<ResolvedTransport> {
    match req.mode {
        BridgeMode::Local => Ok(ResolvedTransport::Local),
        BridgeMode::Docker => Ok(ResolvedTransport::Docker),
        BridgeMode::Ssh => {
            let Some(ref ssh) = req.ssh else {
                return Err(FeaError::Bridge(
                    "SSH mode requires ssh host and remote_dir configuration".into(),
                ));
            };
            validate_ssh(ssh)?;
            Ok(ResolvedTransport::Ssh)
        }
        BridgeMode::DryRun => {
            if let Some(ref ssh) = req.ssh {
                validate_ssh(ssh)?;
                Ok(ResolvedTransport::Ssh)
            } else if req.docker_image.is_some() {
                Ok(ResolvedTransport::Docker)
            } else {
                Ok(ResolvedTransport::Local)
            }
        }
    }
}

fn normalize_case_stem(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let stem = trimmed
        .strip_suffix(".inp")
        .or_else(|| trimmed.strip_suffix(".INP"))
        .unwrap_or(trimmed);
    if stem.is_empty() {
        return Err(FeaError::Bridge("case_stem must not be empty".into()));
    }
    if stem.contains('/') || stem.contains('\\') || stem.contains("..") {
        return Err(FeaError::Bridge(format!(
            "case_stem '{raw}' must be a bare filename stem without path separators or '..'"
        )));
    }
    Ok(stem.to_string())
}

/// Build a deterministic CalculiX (`ccx`) verification command plan completely offline
/// without spawning any external process.
pub fn plan_calculix_verify(req: &FeaVerifyRequest) -> Result<FeaVerifyPlan> {
    if req.omp_threads == 0 {
        return Err(FeaError::Bridge("omp_threads must be >= 1".into()));
    }
    if req.case_dir.as_os_str().is_empty() {
        return Err(FeaError::Bridge("case_dir must not be empty".into()));
    }
    let stem = normalize_case_stem(&req.case_stem)?;
    let transport = resolve_transport(req)?;
    let case_str = req.case_dir.to_string_lossy().into_owned();
    let ccx_exe = req
        .ccx_executable
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(DEFAULT_CALCULIX_EXECUTABLE);

    let expected_artifacts = vec![
        format!("{stem}.frd"),
        format!("{stem}.dat"),
        format!("{stem}.sta"),
    ];

    match transport {
        ResolvedTransport::Local => {
            let step = make_step(
                "calculix_solve",
                ccx_exe,
                vec!["-i".into(), stem.clone()],
                Some(req.case_dir.clone()),
            );
            Ok(FeaVerifyPlan {
                mode: req.mode,
                case_dir: req.case_dir.clone(),
                case_stem: stem,
                omp_threads: req.omp_threads,
                required_tools: vec![ccx_exe.to_string()],
                steps: vec![step],
                expected_artifacts,
            })
        }
        ResolvedTransport::Docker => {
            let image = req
                .docker_image
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_CALCULIX_DOCKER_IMAGE);
            let mount = format!("{case_str}:/case");
            let step = make_step(
                "docker_calculix_solve",
                "docker",
                vec![
                    "run".into(),
                    "--rm".into(),
                    "-e".into(),
                    format!("OMP_NUM_THREADS={}", req.omp_threads),
                    "-v".into(),
                    mount,
                    "-w".into(),
                    "/case".into(),
                    image.to_string(),
                    ccx_exe.to_string(),
                    "-i".into(),
                    stem.clone(),
                ],
                None,
            );
            Ok(FeaVerifyPlan {
                mode: req.mode,
                case_dir: req.case_dir.clone(),
                case_stem: stem,
                omp_threads: req.omp_threads,
                required_tools: vec!["docker".into()],
                steps: vec![step],
                expected_artifacts,
            })
        }
        ResolvedTransport::Ssh => {
            let ssh = req.ssh.as_ref().ok_or_else(|| {
                FeaError::Bridge("SSH mode requires ssh configuration".into())
            })?;
            let dest = ssh.destination();
            let remote_q = single_quote_posix(&ssh.remote_dir);
            let stem_q = format_shell_token(&stem);
            let ccx_q = format_shell_token(ccx_exe);
            let local_results = req
                .results_dir
                .clone()
                .unwrap_or_else(|| req.case_dir.join("remote_results"));
            let local_results_str = local_results.to_string_lossy().into_owned();

            let mut s1 = ssh_transport_args(ssh, false);
            s1.push(dest.clone());
            s1.push(format!("mkdir -p {remote_q}"));

            let mut s2 = ssh_transport_args(ssh, true);
            s2.push("-r".into());
            s2.push(format!("{case_str}/."));
            s2.push(format!("{dest}:{}/", ssh.remote_dir));

            let mut s3 = ssh_transport_args(ssh, false);
            s3.push(dest.clone());
            s3.push(format!(
                "cd {remote_q} && OMP_NUM_THREADS={} {ccx_q} -i {stem_q}",
                req.omp_threads
            ));

            let mut s4 = ssh_transport_args(ssh, true);
            s4.push(format!("{dest}:{}/{stem}.frd", ssh.remote_dir));
            s4.push(format!("{dest}:{}/{stem}.dat", ssh.remote_dir));
            s4.push(local_results_str);

            Ok(FeaVerifyPlan {
                mode: req.mode,
                case_dir: req.case_dir.clone(),
                case_stem: stem,
                omp_threads: req.omp_threads,
                required_tools: vec!["ssh".into(), "scp".into()],
                steps: vec![
                    make_step("prepare_remote_dir", "ssh", s1, None),
                    make_step("upload_case", "scp", s2, None),
                    make_step("remote_calculix_solve", "ssh", s3, None),
                    make_step("download_results", "scp", s4, None),
                ],
                expected_artifacts,
            })
        }
    }
}

/// Execute (or dry-run) a CalculiX (`ccx`) verification plan.
///
/// In [`BridgeMode::DryRun`] (the default), no external processes or filesystem mutations occur.
/// In `Local`, `Docker`, or `Ssh` modes, executes planned steps via `forma_cae::bridge::execute_steps`
/// and automatically parses `<case_stem>.frd` (falling back to `<case_stem>.dat`) if present.
pub fn execute_calculix_verify(req: &FeaVerifyRequest) -> Result<FeaVerifyResult> {
    let plan = plan_calculix_verify(req)?;

    if req.mode == BridgeMode::DryRun {
        let summary = format!(
            "Dry-run plan ready for CalculiX '{}' ({} step(s), {} OMP thread(s)); no external process invoked.",
            plan.case_stem,
            plan.steps.len(),
            plan.omp_threads
        );
        return Ok(FeaVerifyResult {
            mode: req.mode,
            executed: false,
            succeeded: true,
            plan,
            step_outputs: Vec::new(),
            parsed_result: None,
            parse_warnings: Vec::new(),
            summary,
        });
    }

    if req.mode == BridgeMode::Ssh {
        let local_results = req
            .results_dir
            .clone()
            .unwrap_or_else(|| req.case_dir.join("remote_results"));
        std::fs::create_dir_all(&local_results)?;
    }

    let outputs = execute_steps(
        &req.case_dir,
        &plan.required_tools,
        &plan.steps,
        "calculix",
        req.mode,
    )?;

    // Attempt automatic ingestion of `<case_stem>.frd` (preferred) or `<case_stem>.dat`.
    let output_dir = if req.mode == BridgeMode::Ssh {
        req.results_dir
            .clone()
            .unwrap_or_else(|| req.case_dir.join("remote_results"))
    } else {
        req.case_dir.clone()
    };
    let frd_path = output_dir.join(format!("{}.frd", plan.case_stem));
    let dat_path = output_dir.join(format!("{}.dat", plan.case_stem));
    let mut parse_warnings: Vec<String> = Vec::new();
    let parsed_result = if frd_path.is_file() {
        match parse_calculix_frd_file(&frd_path) {
            Ok(res) => Some(res),
            Err(frd_err) => {
                parse_warnings.push(format!(
                    "failed to parse '{}': {frd_err}",
                    frd_path.display()
                ));
                if dat_path.is_file() {
                    match parse_calculix_dat_file(&dat_path) {
                        Ok(res) => Some(res),
                        Err(dat_err) => {
                            return Err(FeaError::Bridge(format!(
                                "CalculiX '{}' ran but failed to parse both '{}' ({frd_err}) and fallback '{}' ({dat_err})",
                                plan.case_stem,
                                frd_path.display(),
                                dat_path.display()
                            )));
                        }
                    }
                } else {
                    return Err(FeaError::Bridge(format!(
                        "CalculiX '{}' ran but failed to parse '{}': {frd_err}",
                        plan.case_stem,
                        frd_path.display()
                    )));
                }
            }
        }
    } else if dat_path.is_file() {
        match parse_calculix_dat_file(&dat_path) {
            Ok(res) => Some(res),
            Err(dat_err) => {
                return Err(FeaError::Bridge(format!(
                    "CalculiX '{}' ran but failed to parse '{}': {dat_err}",
                    plan.case_stem,
                    dat_path.display()
                )));
            }
        }
    } else {
        None
    };

    let parse_note = match (&parsed_result, parse_warnings.is_empty()) {
        (Some(_), true) => "; parsed output",
        (Some(_), false) => "; parsed fallback output with warning",
        (None, _) => "",
    };
    let summary = format!(
        "Verified CalculiX '{}' via {} ({} step(s) succeeded{parse_note}).",
        plan.case_stem,
        req.mode.as_str(),
        outputs.len(),
    );

    Ok(FeaVerifyResult {
        mode: req.mode,
        executed: true,
        succeeded: true,
        plan,
        step_outputs: outputs,
        parsed_result,
        parse_warnings,
        summary,
    })
}
