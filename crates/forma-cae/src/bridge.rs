//! Offline-first Reference Solver transport, tool-detection, shell-quoting, SSH helpers,
//! and deterministic step execution skeleton shared across Forma CAE addons.

use crate::error::{CaeError, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Dispatch transport / execution mode for external Reference Solvers.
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
    /// Format `[user@]host` SSH destination string.
    pub fn destination(&self) -> String {
        match self.user.as_deref() {
            Some(u) if !u.trim().is_empty() => format!("{u}@{}", self.host),
            _ => self.host.clone(),
        }
    }
}

/// Single deterministic command step inside a Reference Solver verification plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandStep {
    pub label: String,
    pub program: String,
    pub args: Vec<String>,
    pub working_dir: Option<PathBuf>,
    pub shell_preview: String,
}

/// Captured stdout/stderr and exit status from a single executed step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepOutput {
    pub label: String,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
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

/// Quote a string safely for POSIX shells using single quotes.
pub fn single_quote_posix(s: &str) -> String {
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

/// Format an argv token for deterministic shell preview strings.
pub fn format_shell_token(s: &str) -> String {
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

/// Build a [`CommandStep`] along with its escaped `shell_preview`.
pub fn make_step(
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

/// Validate required fields on an [`SshConfig`].
pub fn validate_ssh(ssh: &SshConfig) -> Result<()> {
    if ssh.host.trim().is_empty() {
        return Err(CaeError::Bridge(
            "SSH configuration requires a non-empty host".into(),
        ));
    }
    if ssh.remote_dir.trim().is_empty() {
        return Err(CaeError::Bridge(
            "SSH configuration requires a non-empty remote_dir".into(),
        ));
    }
    if ssh.port == Some(0) {
        return Err(CaeError::Bridge("SSH port must be >= 1".into()));
    }
    Ok(())
}

/// Build port and identity-file CLI arguments for `ssh` (`is_scp = false`) or `scp` (`is_scp = true`).
pub fn ssh_transport_args(ssh: &SshConfig, is_scp: bool) -> Vec<String> {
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

/// Execute a sequence of planned [`CommandStep`]s after validating the case directory
/// and checking tool availability on `$PATH`.
pub fn execute_steps(
    case_dir: &Path,
    required_tools: &[String],
    steps: &[CommandStep],
    backend_label: &str,
    mode: BridgeMode,
) -> Result<Vec<StepOutput>> {
    if !case_dir.is_dir() {
        return Err(CaeError::Bridge(format!(
            "case directory '{}' does not exist or is not a directory",
            case_dir.display()
        )));
    }

    let missing: Vec<&str> = required_tools
        .iter()
        .map(String::as_str)
        .filter(|tool| !is_tool_available(tool))
        .collect();
    if !missing.is_empty() {
        return Err(CaeError::Bridge(format!(
            "required {backend_label} ({}) executable(s) not found on PATH: [{}]; install the external Reference Solver toolchain or run with BridgeMode::DryRun (dry_run) to inspect commands offline",
            mode.as_str(),
            missing.join(", ")
        )));
    }

    let mut outputs = Vec::with_capacity(steps.len());
    for step in steps {
        let mut cmd = Command::new(&step.program);
        cmd.args(&step.args);
        if let Some(ref cwd) = step.working_dir {
            cmd.current_dir(cwd);
        }
        let out = cmd.output().map_err(|e| {
            CaeError::Bridge(format!(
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
            return Err(CaeError::Bridge(format!(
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

    Ok(outputs)
}
