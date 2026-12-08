//! Opt-in offline-first Reference Solver verification & dispatch bridge
//! supporting local/Docker OpenFOAM and local/remote-SSH ANSYS Fluent.

use crate::error::{CfdError, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Default license-free ESI OpenFOAM Docker image (`simpleFoam` + `turbulenceProperties`).
pub const DEFAULT_OPENFOAM_DOCKER_IMAGE: &str = "opencfd/openfoam-default:2406";
/// Default OpenFOAM incompressible laminar steady solver.
pub const DEFAULT_OPENFOAM_SOLVER: &str = "simpleFoam";
/// Default ANSYS Fluent CLI executable name.
pub const DEFAULT_FLUENT_EXECUTABLE: &str = "fluent";
/// Default ANSYS Fluent headless journal filename emitted by [`crate::export_fluent::export_fluent_bundle`].
pub const DEFAULT_FLUENT_JOURNAL: &str = "run.jou";

/// External industrial `Reference Solver` backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyBackend {
    OpenFoam,
    Fluent,
}

impl VerifyBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenFoam => "openfoam",
            Self::Fluent => "fluent",
        }
    }
}

/// Dispatch transport / execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BridgeMode {
    DryRun,
    Local,
    Docker,
    Ssh,
}

impl BridgeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DryRun => "dry_run",
            Self::Local => "local",
            Self::Docker => "docker",
            Self::Ssh => "ssh",
        }
    }
}

/// Remote SSH target configuration for dispatching a case bundle to a cluster/workstation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SshConfig {
    pub host: String,
    pub user: Option<String>,
    pub port: Option<u16>,
    pub remote_dir: String,
    pub identity_file: Option<PathBuf>,
}

impl SshConfig {
    fn destination(&self) -> String {
        match self.user.as_deref() {
            Some(u) if !u.trim().is_empty() => format!("{u}@{}", self.host),
            _ => self.host.clone(),
        }
    }
}

/// Single deterministic command step inside a [`VerifyPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandStep {
    pub label: String,
    pub program: String,
    pub args: Vec<String>,
    pub working_dir: Option<PathBuf>,
    pub shell_preview: String,
}

/// Request describing a Reference Solver verification or dry-run command plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyRequest {
    pub backend: VerifyBackend,
    pub mode: BridgeMode,
    pub case_dir: PathBuf,
    pub mpi_ranks: usize,
    pub docker_image: Option<String>,
    pub openfoam_solver: Option<String>,
    pub fluent_executable: Option<String>,
    pub fluent_journal: Option<String>,
    pub ssh: Option<SshConfig>,
    pub results_dir: Option<PathBuf>,
}

impl VerifyRequest {
    /// Construct a request with sensible offline defaults (`mpi_ranks = 4`).
    pub fn new(backend: VerifyBackend, mode: BridgeMode, case_dir: impl Into<PathBuf>) -> Self {
        Self {
            backend,
            mode,
            case_dir: case_dir.into(),
            mpi_ranks: 4,
            docker_image: None,
            openfoam_solver: None,
            fluent_executable: None,
            fluent_journal: None,
            ssh: None,
            results_dir: None,
        }
    }
}

/// Deterministic, reproducible execution plan produced by [`plan_verify`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyPlan {
    pub backend: VerifyBackend,
    pub mode: BridgeMode,
    pub case_dir: PathBuf,
    pub mpi_ranks: usize,
    pub required_tools: Vec<String>,
    pub steps: Vec<CommandStep>,
    pub expected_artifacts: Vec<String>,
}

/// Captured stdout/stderr and exit status from a single executed step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepOutput {
    pub label: String,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Result returned by [`execute_verify`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyResult {
    pub backend: VerifyBackend,
    pub mode: BridgeMode,
    pub executed: bool,
    pub succeeded: bool,
    pub plan: VerifyPlan,
    pub step_outputs: Vec<StepOutput>,
    pub summary: String,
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

/// Check whether an executable is available via `$PATH` or direct path without spawning a shell.
pub fn is_tool_available(tool: &str) -> bool {
    let trimmed = tool.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.contains('/') || trimmed.contains('\\') {
        return is_executable_file(Path::new(trimmed));
    }
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(trimmed);
        if is_executable_file(&candidate) {
            return true;
        }
        #[cfg(windows)]
        {
            for ext in ["exe", "cmd", "bat"] {
                let with_ext = dir.join(format!("{trimmed}.{ext}"));
                if is_executable_file(&with_ext) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_safe_bare_shell_token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'_' | b'.' | b'/' | b':' | b'-' | b'=' | b'@' | b'+')
        })
}

fn single_quote_posix(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn format_shell_token(s: &str) -> String {
    if is_safe_bare_shell_token(s) {
        return s.to_string();
    }
    let safe_double_quoted = s.contains('\'')
        && !s.contains('"')
        && !s.contains('$')
        && !s.contains('`')
        && !s.contains('\\')
        && !s.contains('!');
    if safe_double_quoted {
        format!("\"{s}\"")
    } else {
        single_quote_posix(s)
    }
}

fn make_step(
    label: &str,
    program: &str,
    args: Vec<String>,
    working_dir: Option<PathBuf>,
) -> CommandStep {
    let mut preview_parts = Vec::with_capacity(args.len() + 1);
    preview_parts.push(format_shell_token(program));
    for arg in &args {
        preview_parts.push(format_shell_token(arg));
    }
    CommandStep {
        label: label.to_string(),
        program: program.to_string(),
        args,
        working_dir,
        shell_preview: preview_parts.join(" "),
    }
}

fn validate_ssh(ssh: &SshConfig) -> Result<()> {
    if ssh.host.trim().is_empty() {
        return Err(CfdError::Bridge(
            "SSH configuration requires a non-empty host".into(),
        ));
    }
    if ssh.remote_dir.trim().is_empty() {
        return Err(CfdError::Bridge(
            "SSH configuration requires a non-empty remote_dir".into(),
        ));
    }
    if ssh.port == Some(0) {
        return Err(CfdError::Bridge("SSH port must be >= 1".into()));
    }
    Ok(())
}

fn ssh_transport_args(ssh: &SshConfig, is_scp: bool) -> Vec<String> {
    let mut args = Vec::new();
    if let Some(port) = ssh.port {
        args.push(if is_scp { "-P" } else { "-p" }.to_string());
        args.push(port.to_string());
    }
    if let Some(ref key) = ssh.identity_file {
        args.push("-i".to_string());
        args.push(key.to_string_lossy().into_owned());
    }
    args
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedTransport {
    Local,
    Docker,
    Ssh,
}

fn resolve_transport(req: &VerifyRequest) -> Result<ResolvedTransport> {
    match req.mode {
        BridgeMode::Local => Ok(ResolvedTransport::Local),
        BridgeMode::Docker => {
            if req.backend == VerifyBackend::Fluent {
                return Err(CfdError::Bridge(
                    "Docker mode is only supported for the OpenFOAM backend; use local or ssh mode for ANSYS Fluent".into(),
                ));
            }
            Ok(ResolvedTransport::Docker)
        }
        BridgeMode::Ssh => {
            let Some(ref ssh) = req.ssh else {
                return Err(CfdError::Bridge(
                    "SSH mode requires ssh host and remote_dir configuration".into(),
                ));
            };
            validate_ssh(ssh)?;
            Ok(ResolvedTransport::Ssh)
        }
        BridgeMode::DryRun => match req.backend {
            VerifyBackend::OpenFoam => {
                if let Some(ref ssh) = req.ssh {
                    validate_ssh(ssh)?;
                    Ok(ResolvedTransport::Ssh)
                } else {
                    Ok(ResolvedTransport::Docker)
                }
            }
            VerifyBackend::Fluent => {
                if let Some(ref ssh) = req.ssh {
                    validate_ssh(ssh)?;
                    Ok(ResolvedTransport::Ssh)
                } else {
                    Ok(ResolvedTransport::Local)
                }
            }
        },
    }
}

fn openfoam_inner_script(solver: &str, mpi_ranks: usize, allow_root_mpi: bool) -> String {
    let solver_q = format_shell_token(solver);
    if mpi_ranks > 1 {
        let mpi_flag = if allow_root_mpi {
            " --allow-run-as-root"
        } else {
            ""
        };
        format!(
            "checkMesh && decomposePar -force && mpirun{mpi_flag} -np {mpi_ranks} {solver_q} -parallel && reconstructPar -latestTime"
        )
    } else {
        format!("checkMesh && {solver_q}")
    }
}

/// Build a deterministic verification command plan without invoking any external process.
pub fn plan_verify(req: &VerifyRequest) -> Result<VerifyPlan> {
    if req.mpi_ranks == 0 {
        return Err(CfdError::Bridge("mpi_ranks must be >= 1".into()));
    }
    if req.case_dir.as_os_str().is_empty() {
        return Err(CfdError::Bridge("case_dir must not be empty".into()));
    }

    let transport = resolve_transport(req)?;
    let case_str = req.case_dir.to_string_lossy().into_owned();

    match (req.backend, transport) {
        (VerifyBackend::OpenFoam, ResolvedTransport::Local) => {
            let solver = req
                .openfoam_solver
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_OPENFOAM_SOLVER);
            let mut required_tools = vec!["checkMesh".to_string(), solver.to_string()];
            let mut steps = vec![make_step(
                "check_mesh",
                "checkMesh",
                vec!["-case".into(), case_str.clone()],
                None,
            )];

            if req.mpi_ranks > 1 {
                required_tools.push("decomposePar".to_string());
                required_tools.push("mpirun".to_string());
                required_tools.push("reconstructPar".to_string());
                steps.push(make_step(
                    "decompose",
                    "decomposePar",
                    vec!["-case".into(), case_str.clone(), "-force".into()],
                    None,
                ));
                steps.push(make_step(
                    "solve_parallel",
                    "mpirun",
                    vec![
                        "-np".into(),
                        req.mpi_ranks.to_string(),
                        solver.to_string(),
                        "-case".into(),
                        case_str.clone(),
                        "-parallel".into(),
                    ],
                    None,
                ));
                steps.push(make_step(
                    "reconstruct",
                    "reconstructPar",
                    vec!["-case".into(), case_str, "-latestTime".into()],
                    None,
                ));
            } else {
                steps.push(make_step(
                    "solve",
                    solver,
                    vec!["-case".into(), case_str],
                    None,
                ));
            }

            Ok(VerifyPlan {
                backend: req.backend,
                mode: req.mode,
                case_dir: req.case_dir.clone(),
                mpi_ranks: req.mpi_ranks,
                required_tools,
                steps,
                expected_artifacts: vec![
                    "postProcessing/residuals/0/residuals.dat".into(),
                    "postProcessing/".into(),
                ],
            })
        }
        (VerifyBackend::OpenFoam, ResolvedTransport::Docker) => {
            let image = req
                .docker_image
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_OPENFOAM_DOCKER_IMAGE);
            let solver = req
                .openfoam_solver
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_OPENFOAM_SOLVER);
            let mount = format!("{case_str}:/case");
            let inner = openfoam_inner_script(solver, req.mpi_ranks, true);
            let step = make_step(
                "docker_openfoam_verify",
                "docker",
                vec![
                    "run".into(),
                    "--rm".into(),
                    "-v".into(),
                    mount,
                    "-w".into(),
                    "/case".into(),
                    image.to_string(),
                    "bash".into(),
                    "-lc".into(),
                    inner,
                ],
                None,
            );

            Ok(VerifyPlan {
                backend: req.backend,
                mode: req.mode,
                case_dir: req.case_dir.clone(),
                mpi_ranks: req.mpi_ranks,
                required_tools: vec!["docker".into()],
                steps: vec![step],
                expected_artifacts: vec![
                    "postProcessing/residuals/0/residuals.dat".into(),
                    "postProcessing/".into(),
                ],
            })
        }
        (VerifyBackend::OpenFoam, ResolvedTransport::Ssh) => {
            let ssh = req.ssh.as_ref().ok_or_else(|| {
                CfdError::Bridge("SSH mode requires ssh configuration".into())
            })?;
            let solver = req
                .openfoam_solver
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_OPENFOAM_SOLVER);
            let dest = ssh.destination();
            let remote_q = single_quote_posix(&ssh.remote_dir);
            let inner = openfoam_inner_script(solver, req.mpi_ranks, false);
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
            s3.push(format!("cd {remote_q} && {inner}"));

            let mut s4 = ssh_transport_args(ssh, true);
            s4.push("-r".into());
            s4.push(format!("{dest}:{}/postProcessing", ssh.remote_dir));
            s4.push(local_results_str);

            Ok(VerifyPlan {
                backend: req.backend,
                mode: req.mode,
                case_dir: req.case_dir.clone(),
                mpi_ranks: req.mpi_ranks,
                required_tools: vec!["ssh".into(), "scp".into()],
                steps: vec![
                    make_step("prepare_remote_dir", "ssh", s1, None),
                    make_step("upload_case", "scp", s2, None),
                    make_step("remote_openfoam_solve", "ssh", s3, None),
                    make_step("download_results", "scp", s4, None),
                ],
                expected_artifacts: vec![
                    "postProcessing/residuals/0/residuals.dat".into(),
                    "postProcessing/".into(),
                ],
            })
        }
        (VerifyBackend::Fluent, ResolvedTransport::Local) => {
            let fluent_exe = req
                .fluent_executable
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_FLUENT_EXECUTABLE);
            let journal = req
                .fluent_journal
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_FLUENT_JOURNAL);
            let step = make_step(
                "fluent_solve",
                fluent_exe,
                vec![
                    "3ddp".into(),
                    "-g".into(),
                    format!("-t{}", req.mpi_ranks),
                    "-i".into(),
                    journal.to_string(),
                ],
                Some(req.case_dir.clone()),
            );

            Ok(VerifyPlan {
                backend: req.backend,
                mode: req.mode,
                case_dir: req.case_dir.clone(),
                mpi_ranks: req.mpi_ranks,
                required_tools: vec![fluent_exe.to_string()],
                steps: vec![step],
                expected_artifacts: vec![
                    "residuals.out".into(),
                    "mass_flux.out".into(),
                ],
            })
        }
        (VerifyBackend::Fluent, ResolvedTransport::Ssh) => {
            let ssh = req.ssh.as_ref().ok_or_else(|| {
                CfdError::Bridge("SSH mode requires ssh configuration".into())
            })?;
            let fluent_exe = req
                .fluent_executable
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_FLUENT_EXECUTABLE);
            let journal = req
                .fluent_journal
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_FLUENT_JOURNAL);
            let dest = ssh.destination();
            let remote_q = single_quote_posix(&ssh.remote_dir);
            let journal_q = single_quote_posix(journal);
            let exe_q = format_shell_token(fluent_exe);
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
                "cd {remote_q} && {exe_q} 3ddp -g -t{} -i {journal_q}",
                req.mpi_ranks
            ));

            let mut s4 = ssh_transport_args(ssh, true);
            s4.push("-r".into());
            s4.push(format!("{dest}:{}/", ssh.remote_dir));
            s4.push(local_results_str);

            Ok(VerifyPlan {
                backend: req.backend,
                mode: req.mode,
                case_dir: req.case_dir.clone(),
                mpi_ranks: req.mpi_ranks,
                required_tools: vec!["ssh".into(), "scp".into()],
                steps: vec![
                    make_step("prepare_remote_dir", "ssh", s1, None),
                    make_step("upload_bundle", "scp", s2, None),
                    make_step("remote_fluent_solve", "ssh", s3, None),
                    make_step("download_results", "scp", s4, None),
                ],
                expected_artifacts: vec![
                    "residuals.out".into(),
                    "mass_flux.out".into(),
                ],
            })
        }
        (VerifyBackend::Fluent, ResolvedTransport::Docker) => Err(CfdError::Bridge(
            "Docker mode is not supported for ANSYS Fluent".into(),
        )),
    }
}

/// Execute (or dry-run) a Reference Solver verification plan.
pub fn execute_verify(req: &VerifyRequest) -> Result<VerifyResult> {
    let plan = plan_verify(req)?;

    if req.mode == BridgeMode::DryRun {
        let summary = format!(
            "Dry-run plan ready for {} ({} step(s), {} MPI rank(s)); no external process invoked.",
            req.backend.as_str(),
            plan.steps.len(),
            plan.mpi_ranks
        );
        return Ok(VerifyResult {
            backend: req.backend,
            mode: req.mode,
            executed: false,
            succeeded: true,
            plan,
            step_outputs: Vec::new(),
            summary,
        });
    }

    if !req.case_dir.is_dir() {
        return Err(CfdError::Bridge(format!(
            "case directory '{}' does not exist or is not a directory",
            req.case_dir.display()
        )));
    }

    let missing: Vec<&str> = plan
        .required_tools
        .iter()
        .map(String::as_str)
        .filter(|tool| !is_tool_available(tool))
        .collect();
    if !missing.is_empty() {
        return Err(CfdError::Bridge(format!(
            "required {} ({}) executable(s) not found on PATH: [{}]; install the external Reference Solver toolchain or run with BridgeMode::DryRun (dry_run) to inspect commands offline",
            req.backend.as_str(),
            req.mode.as_str(),
            missing.join(", ")
        )));
    }

    let mut outputs = Vec::with_capacity(plan.steps.len());
    for step in &plan.steps {
        let mut cmd = Command::new(&step.program);
        cmd.args(&step.args);
        if let Some(ref cwd) = step.working_dir {
            cmd.current_dir(cwd);
        }
        let out = cmd.output().map_err(|e| {
            CfdError::Bridge(format!(
                "failed to launch step '{}' ({}): {e}",
                step.label, step.program
            ))
        })?;
        let exit_code = out.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        if !out.status.success() {
            let tail = stderr
                .lines()
                .rev()
                .take(8)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n");
            return Err(CfdError::Bridge(format!(
                "verification step '{}' failed (exit code {exit_code}): {tail}",
                step.label
            )));
        }
        outputs.push(StepOutput {
            label: step.label.clone(),
            exit_code,
            stdout,
            stderr,
        });
    }

    let summary = format!(
        "Verified {} via {} ({} step(s) succeeded).",
        req.backend.as_str(),
        req.mode.as_str(),
        outputs.len()
    );
    Ok(VerifyResult {
        backend: req.backend,
        mode: req.mode,
        executed: true,
        succeeded: true,
        plan,
        step_outputs: outputs,
        summary,
    })
}
