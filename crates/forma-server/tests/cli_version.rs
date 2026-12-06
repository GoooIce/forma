use std::io::Read;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn run_forma_server_flag(flag: &str) -> Result<String, String> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_forma-server"))
        .arg(flag)
        .env("FORMA_BIND", "127.0.0.1:0")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn forma-server {flag}: {e}"))?;

    let deadline = Instant::now() + Duration::from_secs(2);
    let status = loop {
        match child
            .try_wait()
            .map_err(|e| format!("failed waiting for forma-server {flag}: {e}"))?
        {
            Some(status) => break status,
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "forma-server {flag} did not exit within 2s (likely started listening instead of exiting)"
                ));
            }
            None => thread::sleep(Duration::from_millis(20)),
        }
    };

    let mut stdout = String::new();
    if let Some(mut out) = child.stdout.take() {
        let _ = out.read_to_string(&mut stdout);
    }
    let mut stderr = String::new();
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut stderr);
    }

    if !status.success() {
        return Err(format!(
            "forma-server {flag} exited with {status}; stdout={stdout:?}; stderr={stderr:?}"
        ));
    }

    Ok(stdout)
}

#[test]
fn version_flags_print_name_and_crate_version_and_exit() {
    let expected = format!("forma-server {}", env!("CARGO_PKG_VERSION"));
    for flag in ["--version", "-V"] {
        let stdout = run_forma_server_flag(flag).expect("version flag must exit cleanly");
        assert_eq!(stdout.trim(), expected, "unexpected output for {flag}");
    }
}
