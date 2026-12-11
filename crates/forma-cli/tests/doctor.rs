use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

const CORE_VERSION: &str = env!("CARGO_PKG_VERSION");

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("forma_cli_doctor_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn copy_isolated_forma(dir: &Path) -> PathBuf {
    let forma_bin = PathBuf::from(env!("CARGO_BIN_EXE_forma"));
    let isolated_forma = dir.join(format!("forma{}", std::env::consts::EXE_SUFFIX));
    std::fs::copy(&forma_bin, &isolated_forma).expect("copy forma to isolated dir");
    isolated_forma
}

#[cfg(unix)]
fn write_executable_stub(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, body).expect("write stub script");
    let mut perms = std::fs::metadata(path).expect("stat stub").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms).expect("chmod +x stub");
}

#[cfg(unix)]
fn write_non_executable_file(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, body).expect("write non-executable file");
    let mut perms = std::fs::metadata(path).expect("stat file").permissions();
    perms.set_mode(0o644);
    std::fs::set_permissions(path, perms).expect("chmod 0644 file");
}

fn find_entry<'a>(arr: &'a [Value], name: &str) -> &'a Value {
    arr.iter()
        .find(|item| item.get("name").and_then(Value::as_str) == Some(name))
        .expect("expected named entry in doctor JSON array")
}

#[test]
fn help_lists_forma_doctor_subcommand() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_forma"));
    let out = Command::new(&bin)
        .arg("--help")
        .output()
        .expect("run forma --help");
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("forma doctor [--json]"),
        "expected `forma doctor [--json]` in help text, got:\n{stdout}"
    );
}

#[test]
fn doctor_missing_optional_tools_exits_zero_and_reports_three_tiers() {
    let dir = unique_tmp_dir("missing_optional");
    let isolated_forma = copy_isolated_forma(&dir);
    let missing_blender = dir.join("no-such-blender");

    let out = Command::new(&isolated_forma)
        .arg("doctor")
        .env("PATH", "")
        .env("BLENDER_BIN", &missing_blender)
        .env_remove("WM_PROJECT_VERSION")
        .output()
        .expect("run isolated forma doctor");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(0),
        "missing optional addons and external tools must exit 0; stdout={stdout}\nstderr={stderr}"
    );

    assert!(stdout.contains("Core:"), "missing Core tier:\n{stdout}");
    assert!(
        stdout.contains("Optional Addons:"),
        "missing Optional Addons tier:\n{stdout}"
    );
    assert!(
        stdout.contains("Optional External Tools"),
        "missing Optional External Tools tier:\n{stdout}"
    );

    for bin_name in [
        "forma",
        "forma-mcp",
        "forma-print",
        "forma-cfd",
        "forma-fea",
        "forma-server",
        "blender",
        "ccx",
        "docker",
        "openfoam",
    ] {
        assert!(
            stdout.contains(bin_name),
            "expected '{bin_name}' in doctor output:\n{stdout}"
        );
    }

    assert!(
        stdout.contains("missing (optional)"),
        "expected `missing (optional)` wording:\n{stdout}"
    );
    assert!(
        stdout.contains(env!("CARGO_PKG_VERSION")),
        "expected core forma version in doctor output:\n{stdout}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn doctor_rejects_unknown_flag_with_exit_2() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_forma"));
    let out = Command::new(&bin)
        .args(["doctor", "--bogus-flag"])
        .output()
        .expect("run forma doctor --bogus-flag");
    assert_eq!(
        out.status.code(),
        Some(2),
        "unknown flag should exit 2, stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn doctor_json_schema_is_valid_when_optional_tools_missing() {
    let dir = unique_tmp_dir("json_missing");
    let isolated_forma = copy_isolated_forma(&dir);
    let missing_blender = dir.join("no-such-blender");

    let out = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", "")
        .env("BLENDER_BIN", &missing_blender)
        .env_remove("WM_PROJECT_VERSION")
        .output()
        .expect("run isolated forma doctor --json");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout}\nstderr={stderr}");
    assert!(stderr.is_empty(), "expected clean stderr, got: {stderr}");

    let payload: Value = serde_json::from_str(&stdout).expect("doctor --json must emit valid JSON");
    assert_eq!(payload.get("ok").and_then(Value::as_bool), Some(true));
    assert_eq!(payload.get("offline").and_then(Value::as_bool), Some(true));
    assert_eq!(
        payload.get("forma_version").and_then(Value::as_str),
        Some(CORE_VERSION)
    );
    assert!(payload["target"]["os"].is_string());
    assert!(payload["target"]["arch"].is_string());

    let core = payload["core"].as_array().expect("core array");
    assert_eq!(core.len(), 2);
    let forma_item = find_entry(core, "forma");
    assert_eq!(forma_item["status"], "ok");
    assert_eq!(forma_item["executable"], true);
    assert_eq!(forma_item["version"], CORE_VERSION);
    assert_eq!(forma_item["version_match"], true);
    assert_eq!(forma_item["source"], "self");

    let mcp_item = find_entry(core, "forma-mcp");
    assert_eq!(mcp_item["status"], "missing");
    assert_eq!(mcp_item["executable"], false);

    let addons = payload["addons"].as_array().expect("addons array");
    assert_eq!(addons.len(), 4);
    for name in ["forma-print", "forma-cfd", "forma-fea", "forma-server"] {
        let entry = find_entry(addons, name);
        assert_eq!(entry["status"], "missing");
        assert_eq!(entry["optional"], true);
        assert_eq!(entry["executable"], false);
        assert!(entry["path"].is_null());
        assert!(entry["version"].is_null());
        assert!(entry["version_match"].is_null());
        assert_eq!(entry["detail"], "missing (optional)");
    }

    let external = payload["external_tools"]
        .as_array()
        .expect("external_tools array");
    assert_eq!(external.len(), 4);
    for (name, cat) in [
        ("blender", "companion_app"),
        ("ccx", "reference_solver"),
        ("docker", "reference_solver"),
        ("openfoam", "reference_solver"),
    ] {
        let entry = find_entry(external, name);
        assert_eq!(entry["category"], cat);
        assert_eq!(entry["status"], "missing");
        assert_eq!(entry["optional"], true);
        assert_eq!(entry["executable"], false);
        assert!(
            entry["detail"]
                .as_str()
                .is_some_and(|d| d.contains("missing (optional)")),
            "expected missing (optional) detail for {name}: {entry}"
        );
    }

    assert_eq!(payload["errors"].as_array().expect("errors array").len(), 0);
    assert_eq!(payload["summary"]["core_ok"], 1);
    assert_eq!(payload["summary"]["core_total"], 2);
    assert_eq!(payload["summary"]["addons_installed"], 0);
    assert_eq!(payload["summary"]["addons_ok"], 0);
    assert_eq!(payload["summary"]["addons_total"], 4);
    assert_eq!(payload["summary"]["external_available"], 0);
    assert_eq!(payload["summary"]["external_total"], 4);
    assert_eq!(payload["summary"]["error_count"], 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn doctor_healthy_full_environment_reports_all_three_tiers_ok() {
    let dir = unique_tmp_dir("healthy_full");
    let bin_dir = dir.join("bin");
    let path_dir = dir.join("path_tools");
    let custom_blender_dir = dir.join("custom_blender");
    std::fs::create_dir_all(&bin_dir).expect("create bin_dir");
    std::fs::create_dir_all(&path_dir).expect("create path_dir");
    std::fs::create_dir_all(&custom_blender_dir).expect("create custom_blender_dir");

    let isolated_forma = copy_isolated_forma(&bin_dir);

    // Core sibling forma-mcp responding to JSON-RPC initialize
    let mcp_stub = bin_dir.join("forma-mcp");
    write_executable_stub(
        &mcp_stub,
        &format!(
            "#!/bin/sh\nread _line\nprintf '{{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"forma-mcp\",\"version\":\"{CORE_VERSION}\"}}}}}}\\n'\n"
        ),
    );

    // Sibling addons: forma-print, forma-cfd
    write_executable_stub(
        &bin_dir.join("forma-print"),
        &format!("#!/bin/sh\necho \"forma-print {CORE_VERSION}\"\n"),
    );
    write_executable_stub(
        &bin_dir.join("forma-cfd"),
        &format!("#!/bin/sh\necho \"forma-cfd {CORE_VERSION}\"\n"),
    );

    // PATH addons: forma-fea, forma-server
    write_executable_stub(
        &path_dir.join("forma-fea"),
        &format!("#!/bin/sh\necho \"forma-fea {CORE_VERSION}\"\n"),
    );
    write_executable_stub(
        &path_dir.join("forma-server"),
        &format!("#!/bin/sh\necho \"forma-server {CORE_VERSION}\"\n"),
    );

    // External tools: BLENDER_BIN + PATH (ccx, docker, simpleFoam)
    let blender_stub = custom_blender_dir.join("blender");
    write_executable_stub(&blender_stub, "#!/bin/sh\necho \"Blender 4.2.1 LTS\"\n");
    write_executable_stub(
        &path_dir.join("ccx"),
        "#!/bin/sh\necho \"************************************************************\"\necho \"CalculiX Version 2.21, Copyright(C) 1998-2023 Guido Dhondt\"\n",
    );
    write_executable_stub(
        &path_dir.join("docker"),
        "#!/bin/sh\necho \"Docker version 27.3.1, build ce12230\"\n",
    );
    write_executable_stub(
        &path_dir.join("simpleFoam"),
        "#!/bin/sh\necho \"Using: OpenFOAM-v2406\"\n",
    );

    let out = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", &path_dir)
        .env("BLENDER_BIN", &blender_stub)
        .env_remove("WM_PROJECT_VERSION")
        .output()
        .expect("run healthy forma doctor --json");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout}\nstderr={stderr}");

    let payload: Value = serde_json::from_str(&stdout).expect("parse healthy doctor JSON");
    assert_eq!(payload["ok"], true);
    assert_eq!(payload["summary"]["core_ok"], 2);
    assert_eq!(payload["summary"]["addons_installed"], 4);
    assert_eq!(payload["summary"]["addons_ok"], 4);
    assert_eq!(payload["summary"]["external_available"], 4);
    assert_eq!(payload["summary"]["error_count"], 0);

    let core = payload["core"].as_array().expect("core array");
    let mcp = find_entry(core, "forma-mcp");
    assert_eq!(mcp["status"], "ok");
    assert_eq!(mcp["source"], "sibling");
    assert_eq!(mcp["executable"], true);
    assert_eq!(mcp["version"], CORE_VERSION);
    assert_eq!(mcp["version_match"], true);

    let addons = payload["addons"].as_array().expect("addons array");
    assert_eq!(find_entry(addons, "forma-print")["source"], "sibling");
    assert_eq!(find_entry(addons, "forma-cfd")["source"], "sibling");
    assert_eq!(find_entry(addons, "forma-fea")["source"], "path");
    assert_eq!(find_entry(addons, "forma-server")["source"], "path");
    for name in ["forma-print", "forma-cfd", "forma-fea", "forma-server"] {
        let entry = find_entry(addons, name);
        assert_eq!(entry["status"], "ok");
        assert_eq!(entry["executable"], true);
        assert_eq!(entry["version"], CORE_VERSION);
        assert_eq!(entry["version_match"], true);
    }

    let external = payload["external_tools"]
        .as_array()
        .expect("external_tools array");
    let blender = find_entry(external, "blender");
    assert_eq!(blender["status"], "ok");
    assert_eq!(blender["source"], "env");
    assert_eq!(blender["version"], "Blender 4.2.1 LTS");

    let ccx = find_entry(external, "ccx");
    assert_eq!(ccx["status"], "ok");
    assert_eq!(
        ccx["version"],
        "CalculiX Version 2.21, Copyright(C) 1998-2023 Guido Dhondt"
    );

    let docker = find_entry(external, "docker");
    assert_eq!(docker["status"], "ok");
    assert_eq!(docker["version"], "Docker version 27.3.1, build ce12230");

    let openfoam = find_entry(external, "openfoam");
    assert_eq!(openfoam["status"], "ok");
    assert_eq!(openfoam["binary"], "simpleFoam");
    assert_eq!(openfoam["version"], "Using: OpenFOAM-v2406");

    // Human-readable output in the same healthy environment exits 0 and shows Status: OK.
    let human = Command::new(&isolated_forma)
        .arg("doctor")
        .env("PATH", &path_dir)
        .env("BLENDER_BIN", &blender_stub)
        .env_remove("WM_PROJECT_VERSION")
        .output()
        .expect("run healthy forma doctor");
    assert_eq!(human.status.code(), Some(0));
    let human_out = String::from_utf8_lossy(&human.stdout);
    assert!(
        human_out.contains("Status: OK (core=2/2, addons=4/4, external=4/4)"),
        "unexpected healthy human summary:\n{human_out}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn doctor_rejects_swapped_binary_identity_in_addon_and_mcp() {
    let dir = unique_tmp_dir("swapped_identity");
    let isolated_forma = copy_isolated_forma(&dir);
    let missing_blender = dir.join("no-blender");

    // forma-cfd mistakenly reporting forma-print identity
    write_executable_stub(
        &dir.join("forma-cfd"),
        &format!("#!/bin/sh\necho \"forma-print {CORE_VERSION}\"\n"),
    );
    // forma-mcp returning unexpected serverInfo.name
    write_executable_stub(
        &dir.join("forma-mcp"),
        &format!(
            "#!/bin/sh\nread _line\nprintf '{{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{{\"serverInfo\":{{\"name\":\"not-forma-mcp\",\"version\":\"{CORE_VERSION}\"}}}}}}\\n'\n"
        ),
    );

    let out = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", "")
        .env("BLENDER_BIN", &missing_blender)
        .output()
        .expect("run doctor on swapped identities");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "swapped binaries must fail: {stdout}");
    let payload: Value = serde_json::from_str(&stdout).expect("parse JSON");
    assert_eq!(payload["ok"], false);
    assert_eq!(find_entry(payload["core"].as_array().expect("core"), "forma-mcp")["status"], "error");
    assert_eq!(find_entry(payload["addons"].as_array().expect("addons"), "forma-cfd")["status"], "error");

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn doctor_addon_and_mcp_version_mismatch_exits_nonzero_with_clear_diagnostics() {
    let dir = unique_tmp_dir("version_mismatch");
    let bin_dir = dir.join("bin");
    let path_dir = dir.join("path_tools");
    std::fs::create_dir_all(&bin_dir).expect("create bin_dir");
    std::fs::create_dir_all(&path_dir).expect("create path_dir");

    let isolated_forma = copy_isolated_forma(&bin_dir);
    let missing_blender = dir.join("no-blender");

    // Sibling forma-cfd reports stale version 0.0.1 even though PATH has matching version
    // (sibling takes dispatch precedence, so doctor must catch the mismatch).
    write_executable_stub(
        &bin_dir.join("forma-cfd"),
        "#!/bin/sh\necho \"forma-cfd 0.0.1\"\n",
    );
    write_executable_stub(
        &path_dir.join("forma-cfd"),
        &format!("#!/bin/sh\necho \"forma-cfd {CORE_VERSION}\"\n"),
    );

    // PATH forma-mcp reports mismatched serverInfo.version 0.0.2
    write_executable_stub(
        &path_dir.join("forma-mcp"),
        "#!/bin/sh\nread _line\nprintf '{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"serverInfo\":{\"name\":\"forma-mcp\",\"version\":\"0.0.2\"}}}\\n'\n",
    );

    let out = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", &path_dir)
        .env("BLENDER_BIN", &missing_blender)
        .output()
        .expect("run doctor with version mismatch");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        out.status.code(),
        Some(1),
        "version mismatch must exit 1, stdout={stdout}"
    );
    let payload: Value = serde_json::from_str(&stdout).expect("parse mismatch JSON");
    assert_eq!(payload["ok"], false);
    assert_eq!(payload["summary"]["error_count"], 2);

    let mcp = find_entry(payload["core"].as_array().expect("core"), "forma-mcp");
    assert_eq!(mcp["status"], "error");
    assert_eq!(mcp["source"], "path");
    assert_eq!(mcp["version"], "0.0.2");
    assert_eq!(mcp["version_match"], false);
    assert!(
        mcp["detail"]
            .as_str()
            .is_some_and(|d| d.contains("version mismatch") && d.contains("0.0.2")),
        "expected clear version mismatch detail on forma-mcp: {mcp}"
    );

    let cfd = find_entry(payload["addons"].as_array().expect("addons"), "forma-cfd");
    assert_eq!(cfd["status"], "error");
    assert_eq!(cfd["source"], "sibling");
    assert_eq!(cfd["version"], "0.0.1");
    assert_eq!(cfd["version_match"], false);
    assert!(
        cfd["detail"]
            .as_str()
            .is_some_and(|d| d.contains("version mismatch") && d.contains("0.0.1") && d.contains(CORE_VERSION)),
        "expected clear version mismatch detail on forma-cfd: {cfd}"
    );

    // Human-readable output also exits 1 and surfaces FAILED + version mismatch details.
    let human = Command::new(&isolated_forma)
        .arg("doctor")
        .env("PATH", &path_dir)
        .env("BLENDER_BIN", &missing_blender)
        .output()
        .expect("run human doctor with version mismatch");
    assert_eq!(human.status.code(), Some(1));
    let human_out = String::from_utf8_lossy(&human.stdout);
    assert!(
        human_out.contains("Status: FAILED (2 error(s))"),
        "expected FAILED summary:\n{human_out}"
    );
    assert!(
        human_out.contains("version mismatch"),
        "expected version mismatch text:\n{human_out}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn doctor_corrupted_sibling_addon_exits_nonzero_cross_platform() {
    let dir = unique_tmp_dir("corrupted_sibling");
    let isolated_forma = copy_isolated_forma(&dir);
    let missing_blender = dir.join("no-blender");

    // Truncated native executable (real Mach-O/ELF/PE header cut off mid-file) at forma-cfd beside forma.
    let forma_bytes = std::fs::read(&isolated_forma).expect("read forma binary");
    let truncated_len = forma_bytes.len().min(64);
    let corrupt_cfd = dir.join(format!("forma-cfd{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&corrupt_cfd, &forma_bytes[..truncated_len]).expect("write truncated binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&corrupt_cfd)
            .expect("stat corrupt")
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&corrupt_cfd, perms).expect("chmod +x corrupt");
    }

    let out = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", "")
        .env("BLENDER_BIN", &missing_blender)
        .output()
        .expect("run doctor on corrupted addon");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        out.status.code(),
        Some(1),
        "corrupted addon binary must exit 1, stdout={stdout}"
    );
    let payload: Value = serde_json::from_str(&stdout).expect("parse JSON");
    assert_eq!(payload["ok"], false);
    let cfd = find_entry(payload["addons"].as_array().expect("addons"), "forma-cfd");
    assert_eq!(cfd["status"], "error");
    assert!(
        cfd["detail"]
            .as_str()
            .is_some_and(|d| d.contains("failed to execute") || d.contains("exited with status")),
        "expected execution failure detail: {cfd}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn doctor_broken_exiting_unexecutable_and_symlink_failures_exit_nonzero() {
    let dir = unique_tmp_dir("broken_failures");
    let isolated_forma = copy_isolated_forma(&dir);
    let missing_blender = dir.join("no-blender");

    // 1. Unexecutable core forma-mcp (mode 0644)
    write_non_executable_file(&dir.join("forma-mcp"), "#!/bin/sh\necho hi\n");

    // 2. Unexecutable optional addon forma-print (mode 0644)
    write_non_executable_file(&dir.join("forma-print"), "#!/bin/sh\necho hi\n");

    // 3. Non-zero exiting optional addon forma-fea
    write_executable_stub(
        &dir.join("forma-fea"),
        "#!/bin/sh\necho \"simulated crash\" >&2\nexit 1\n",
    );

    // 4. Addon exiting 0 with unparseable output (forma-cfd)
    write_executable_stub(
        &dir.join("forma-cfd"),
        "#!/bin/sh\necho \"not-a-valid-version\"\n",
    );

    // 5. Broken symlink for forma-server
    std::os::unix::fs::symlink(
        dir.join("does-not-exist-target"),
        dir.join("forma-server"),
    )
    .expect("create broken symlink");

    let out = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", "")
        .env("BLENDER_BIN", &missing_blender)
        .output()
        .expect("run doctor with multiple broken binaries");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout={stdout}");
    let payload: Value = serde_json::from_str(&stdout).expect("parse JSON");
    assert_eq!(payload["ok"], false);
    assert_eq!(payload["summary"]["error_count"], 5);

    let core = payload["core"].as_array().expect("core");
    let mcp = find_entry(core, "forma-mcp");
    assert_eq!(mcp["status"], "error");
    assert_eq!(mcp["executable"], false);
    assert!(mcp["detail"]
        .as_str()
        .is_some_and(|d| d.contains("not executable")));

    let addons = payload["addons"].as_array().expect("addons");
    let print_addon = find_entry(addons, "forma-print");
    assert_eq!(print_addon["status"], "error");
    assert_eq!(print_addon["executable"], false);

    let fea = find_entry(addons, "forma-fea");
    assert_eq!(fea["status"], "error");
    assert_eq!(fea["executable"], true);
    assert!(fea["detail"]
        .as_str()
        .is_some_and(|d| d.contains("exited with status 1") && d.contains("simulated crash")));

    let cfd = find_entry(addons, "forma-cfd");
    assert_eq!(cfd["status"], "error");
    assert!(cfd["detail"]
        .as_str()
        .is_some_and(|d| d.contains("could not parse version")));

    let server = find_entry(addons, "forma-server");
    assert_eq!(server["status"], "error");
    assert_eq!(server["executable"], false);
    assert!(server["detail"]
        .as_str()
        .is_some_and(|d| d.contains("broken symlink")));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn doctor_malformed_mcp_json_exits_nonzero() {
    let dir = unique_tmp_dir("malformed_mcp");
    let isolated_forma = copy_isolated_forma(&dir);
    let missing_blender = dir.join("no-blender");

    write_executable_stub(
        &dir.join("forma-mcp"),
        "#!/bin/sh\nread _line\necho \"not-json\"\n",
    );

    let out = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", "")
        .env("BLENDER_BIN", &missing_blender)
        .output()
        .expect("run doctor with malformed forma-mcp");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout={stdout}");
    let payload: Value = serde_json::from_str(&stdout).expect("parse JSON");
    assert_eq!(payload["ok"], false);
    let mcp = find_entry(payload["core"].as_array().expect("core"), "forma-mcp");
    assert_eq!(mcp["status"], "error");
    assert!(mcp["detail"]
        .as_str()
        .is_some_and(|d| d.contains("invalid JSON")));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn doctor_external_tool_openfoam_fallback_wm_version_and_nonfatal_warn() {
    let dir = unique_tmp_dir("external_nuances");
    let bin_dir = dir.join("bin");
    let path_a = dir.join("path_openfoam_wrapper");
    let path_b = dir.join("path_simplefoam_wm");
    std::fs::create_dir_all(&bin_dir).expect("create bin_dir");
    std::fs::create_dir_all(&path_a).expect("create path_a");
    std::fs::create_dir_all(&path_b).expect("create path_b");

    let isolated_forma = copy_isolated_forma(&bin_dir);
    let missing_blender = dir.join("no-blender");

    // Case A: `openfoam` wrapper fallback + crashing optional `docker` (must NOT fail exit code).
    write_executable_stub(
        &path_a.join("openfoam"),
        "#!/bin/sh\necho \"OpenFOAM v2406\"\n",
    );
    write_executable_stub(
        &path_a.join("docker"),
        "#!/bin/sh\necho \"broken docker wrapper\" >&2\nexit 1\n",
    );

    let out_a = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", &path_a)
        .env("BLENDER_BIN", &missing_blender)
        .env_remove("WM_PROJECT_VERSION")
        .output()
        .expect("run doctor with openfoam wrapper and failing docker");
    let stdout_a = String::from_utf8_lossy(&out_a.stdout);
    assert_eq!(
        out_a.status.code(),
        Some(0),
        "optional external tool warning must still exit 0: {stdout_a}"
    );
    let payload_a: Value = serde_json::from_str(&stdout_a).expect("parse JSON A");
    assert_eq!(payload_a["ok"], true);
    let ext_a = payload_a["external_tools"].as_array().expect("external_tools");
    let of_a = find_entry(ext_a, "openfoam");
    assert_eq!(of_a["status"], "ok");
    assert_eq!(of_a["binary"], "openfoam");
    assert_eq!(of_a["version"], "OpenFOAM v2406");
    let docker_a = find_entry(ext_a, "docker");
    assert_eq!(docker_a["status"], "warn");
    assert!(docker_a["detail"]
        .as_str()
        .is_some_and(|d| d.contains("exited with status 1")));

    // Case B: `simpleFoam` with `WM_PROJECT_VERSION` set in env (even when `-help` exits non-zero).
    write_executable_stub(&path_b.join("simpleFoam"), "#!/bin/sh\nexit 1\n");
    let out_b = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", &path_b)
        .env("BLENDER_BIN", &missing_blender)
        .env("WM_PROJECT_VERSION", "v2412")
        .output()
        .expect("run doctor with simpleFoam + WM_PROJECT_VERSION");
    let stdout_b = String::from_utf8_lossy(&out_b.stdout);
    assert_eq!(out_b.status.code(), Some(0), "stdout={stdout_b}");
    let payload_b: Value = serde_json::from_str(&stdout_b).expect("parse JSON B");
    let of_b = find_entry(
        payload_b["external_tools"].as_array().expect("external_tools"),
        "openfoam",
    );
    assert_eq!(of_b["status"], "ok");
    assert_eq!(of_b["binary"], "simpleFoam");
    assert_eq!(of_b["version"], "OpenFOAM v2412");

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn doctor_crashing_simplefoam_warns_without_failing_exit_and_usage_help_stays_ok() {
    let dir = unique_tmp_dir("simplefoam_warn_and_usage");
    let bin_dir = dir.join("bin");
    let path_crash = dir.join("path_simplefoam_crash");
    let path_lib_err = dir.join("path_simplefoam_lib_err");
    let path_usage = dir.join("path_simplefoam_usage");
    let path_wrapper_crash = dir.join("path_openfoam_wrapper_crash");
    for d in [
        &bin_dir,
        &path_crash,
        &path_lib_err,
        &path_usage,
        &path_wrapper_crash,
    ] {
        std::fs::create_dir_all(d).expect("create test dir");
    }

    let isolated_forma = copy_isolated_forma(&bin_dir);
    let missing_blender = dir.join("no-blender");

    // 1. Crashing `simpleFoam` (non-zero exit, no OpenFOAM banner/help, no WM_PROJECT_VERSION) -> warn, exit 0.
    write_executable_stub(
        &path_crash.join("simpleFoam"),
        "#!/bin/sh\necho \"simulated simpleFoam crash\" >&2\nexit 1\n",
    );
    let out_crash = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", &path_crash)
        .env("BLENDER_BIN", &missing_blender)
        .env_remove("WM_PROJECT_VERSION")
        .output()
        .expect("run doctor with crashing simpleFoam");
    let stdout_crash = String::from_utf8_lossy(&out_crash.stdout);
    assert_eq!(
        out_crash.status.code(),
        Some(0),
        "crashing optional simpleFoam must keep exit 0: {stdout_crash}"
    );
    let payload_crash: Value = serde_json::from_str(&stdout_crash).expect("parse crash JSON");
    assert_eq!(payload_crash["ok"], true);
    let of_crash = find_entry(
        payload_crash["external_tools"]
            .as_array()
            .expect("external_tools"),
        "openfoam",
    );
    assert_eq!(of_crash["status"], "warn");
    assert_eq!(of_crash["binary"], "simpleFoam");
    assert!(of_crash["version"].is_null());
    assert!(
        of_crash["detail"]
            .as_str()
            .is_some_and(|d| d.contains("exited with status 1") && d.contains("simulated simpleFoam crash")),
        "expected exit failure detail for crashing simpleFoam: {of_crash}"
    );

    // 2. Dynamic-linker error mentioning libOpenFOAM.so must ALSO warn (not false-positive ok).
    write_executable_stub(
        &path_lib_err.join("simpleFoam"),
        "#!/bin/sh\necho \"simpleFoam: error while loading shared libraries: libOpenFOAM.so: cannot open shared object file\" >&2\nexit 127\n",
    );
    let out_lib = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", &path_lib_err)
        .env("BLENDER_BIN", &missing_blender)
        .env_remove("WM_PROJECT_VERSION")
        .output()
        .expect("run doctor with missing libOpenFOAM.so");
    assert_eq!(out_lib.status.code(), Some(0));
    let payload_lib: Value =
        serde_json::from_slice(&out_lib.stdout).expect("parse lib error JSON");
    let of_lib = find_entry(
        payload_lib["external_tools"]
            .as_array()
            .expect("external_tools"),
        "openfoam",
    );
    assert_eq!(of_lib["status"], "warn");
    assert!(of_lib["version"].is_null());

    // 3. `simpleFoam -help` returning non-zero but printing genuine OpenFOAM usage text -> ok.
    write_executable_stub(
        &path_usage.join("simpleFoam"),
        "#!/bin/sh\necho \"Usage: simpleFoam [OPTIONS]\"\necho \"  -case <dir>   specify alternative case directory\"\nexit 1\n",
    );
    let out_usage = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", &path_usage)
        .env("BLENDER_BIN", &missing_blender)
        .env_remove("WM_PROJECT_VERSION")
        .output()
        .expect("run doctor with simpleFoam usage help");
    assert_eq!(out_usage.status.code(), Some(0));
    let payload_usage: Value =
        serde_json::from_slice(&out_usage.stdout).expect("parse usage JSON");
    let of_usage = find_entry(
        payload_usage["external_tools"]
            .as_array()
            .expect("external_tools"),
        "openfoam",
    );
    assert_eq!(of_usage["status"], "ok");
    assert_eq!(of_usage["binary"], "simpleFoam");

    // 4. Crashing `openfoam` wrapper with non-zero exit -> warn, exit 0.
    write_executable_stub(
        &path_wrapper_crash.join("openfoam"),
        "#!/bin/sh\necho \"broken openfoam wrapper\" >&2\nexit 1\n",
    );
    let out_wrap = Command::new(&isolated_forma)
        .args(["doctor", "--json"])
        .env("PATH", &path_wrapper_crash)
        .env("BLENDER_BIN", &missing_blender)
        .env_remove("WM_PROJECT_VERSION")
        .output()
        .expect("run doctor with crashing openfoam wrapper");
    assert_eq!(out_wrap.status.code(), Some(0));
    let payload_wrap: Value =
        serde_json::from_slice(&out_wrap.stdout).expect("parse wrapper JSON");
    let of_wrap = find_entry(
        payload_wrap["external_tools"]
            .as_array()
            .expect("external_tools"),
        "openfoam",
    );
    assert_eq!(of_wrap["status"], "warn");
    assert_eq!(of_wrap["binary"], "openfoam");
    assert!(of_wrap["version"].is_null());

    let _ = std::fs::remove_dir_all(&dir);
}
