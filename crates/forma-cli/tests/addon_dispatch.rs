use std::path::PathBuf;
use std::process::Command;

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("forma_cli_addon_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[cfg(unix)]
fn write_executable_stub(path: &std::path::Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, body).expect("write stub script");
    let mut perms = std::fs::metadata(path).expect("stat stub").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms).expect("chmod +x stub");
}

#[test]
fn missing_cfd_addon_prints_actionable_error() {
    let dir = unique_tmp_dir("missing_cfd");
    let forma_bin = PathBuf::from(env!("CARGO_BIN_EXE_forma"));
    let isolated_forma = dir.join(format!("forma{}", std::env::consts::EXE_SUFFIX));
    std::fs::copy(&forma_bin, &isolated_forma).expect("copy forma to isolated dir");

    let out = Command::new(&isolated_forma)
        .args(["cfd", "--version"])
        .env("PATH", "")
        .output()
        .expect("run isolated forma cfd");

    assert_eq!(
        out.status.code(),
        Some(2),
        "missing optional addon should exit 2, stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("forma-cfd") && stderr.contains("cargo build --release -p forma-cfd"),
        "expected actionable forma-cfd install/build hint, got: {stderr}"
    );

    let out_fea = Command::new(&isolated_forma)
        .args(["fea", "--version"])
        .env("PATH", "")
        .output()
        .expect("run isolated forma fea");
    assert_eq!(
        out_fea.status.code(),
        Some(2),
        "missing optional fea addon should exit 2, stderr={}",
        String::from_utf8_lossy(&out_fea.stderr)
    );
    let stderr_fea = String::from_utf8_lossy(&out_fea.stderr);
    assert!(
        stderr_fea.contains("forma-fea") && stderr_fea.contains("cargo build --release -p forma-fea"),
        "expected actionable forma-fea install/build hint, got: {stderr_fea}"
    );

    // Truly unknown subcommands still report unknown subcommand.
    let unknown = Command::new(&isolated_forma)
        .args(["definitely-not-a-command"])
        .env("PATH", "")
        .output()
        .expect("run unknown subcommand");
    assert_eq!(unknown.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&unknown.stderr).contains("unknown subcommand"));

    // Path traversal subcommand names must never be dispatched.
    let traversal = Command::new(&isolated_forma)
        .args(["../evil"])
        .env("PATH", "")
        .output()
        .expect("run traversal subcommand");
    assert_eq!(traversal.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&traversal.stderr).contains("unknown subcommand"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn dispatches_addon_via_sibling_and_path_and_propagates_exit_code() {
    let dir = unique_tmp_dir("dispatch");
    let bin_dir = dir.join("bin");
    let path_dir = dir.join("path_addons");
    std::fs::create_dir_all(&bin_dir).expect("create bin_dir");
    std::fs::create_dir_all(&path_dir).expect("create path_dir");

    let forma_bin = PathBuf::from(env!("CARGO_BIN_EXE_forma"));
    let isolated_forma = bin_dir.join("forma");
    std::fs::copy(&forma_bin, &isolated_forma).expect("copy forma");

    // 1. Sibling binary lookup: `forma cfd ...` -> `<dir>/forma-cfd`
    let sibling_cfd = bin_dir.join("forma-cfd");
    write_executable_stub(
        &sibling_cfd,
        "#!/bin/sh\necho \"SIBLING_CFD:$*\"\nexit 0\n",
    );
    let out_sib = Command::new(&isolated_forma)
        .args(["cfd", "inspect", "case.toml"])
        .env("PATH", "")
        .output()
        .expect("run sibling forma cfd");
    assert_eq!(out_sib.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&out_sib.stdout).trim(),
        "SIBLING_CFD:inspect case.toml"
    );

    // 2. PATH lookup + non-zero exit code propagation: `forma custom ...` -> `<path_dir>/forma-custom`
    let path_addon = path_dir.join("forma-custom");
    write_executable_stub(
        &path_addon,
        "#!/bin/sh\necho \"PATH_CUSTOM:$*\"\nexit 7\n",
    );
    let out_path = Command::new(&isolated_forma)
        .args(["custom", "--flag", "42"])
        .env("PATH", &path_dir)
        .output()
        .expect("run PATH forma custom");
    assert_eq!(out_path.status.code(), Some(7));
    assert_eq!(
        String::from_utf8_lossy(&out_path.stdout).trim(),
        "PATH_CUSTOM:--flag 42"
    );

    // 3. PATH lookup for `forma fea ...` -> `<path_dir>/forma-fea`
    let path_fea = path_dir.join("forma-fea");
    write_executable_stub(
        &path_fea,
        "#!/bin/sh\necho \"PATH_FEA:$*\"\nexit 0\n",
    );
    let out_fea = Command::new(&isolated_forma)
        .args(["fea", "spec"])
        .env("PATH", &path_dir)
        .output()
        .expect("run PATH forma fea");
    assert_eq!(out_fea.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&out_fea.stdout).trim(),
        "PATH_FEA:spec"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
