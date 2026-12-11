use forma_core::export::export_mesh_bytes;
use forma_core::math::Vec3;
use forma_core::primitives::make_box;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("{prefix}_{}_{}", std::process::id(), id));
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        Self { path: dir }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_forma-print")
}

fn run_cli(args: &[&str], stdin_data: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(bin_path());
    cmd.args(args);
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn forma-print");
    if let Some(bytes) = stdin_data {
        let mut stdin = child.stdin.take().expect("open stdin");
        stdin.write_all(bytes).expect("write stdin");
    }
    child.wait_with_output().expect("wait forma-print")
}

fn assert_png_valid(bytes: &[u8]) {
    assert!(bytes.len() >= 33);
    assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&bytes[12..16], b"IHDR");
    assert!(bytes.windows(4).any(|w| w == b"IDAT"));
    assert!(bytes.windows(4).any(|w| w == b"IEND"));
}

fn zip_entry_names(zip_bytes: &[u8]) -> Vec<String> {
    let eocd_pos = zip_bytes
        .windows(4)
        .rposition(|w| w == [0x50, 0x4b, 0x05, 0x06])
        .expect("missing ZIP EOCD");
    let total_entries = u16::from_le_bytes([zip_bytes[eocd_pos + 10], zip_bytes[eocd_pos + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        zip_bytes[eocd_pos + 16],
        zip_bytes[eocd_pos + 17],
        zip_bytes[eocd_pos + 18],
        zip_bytes[eocd_pos + 19],
    ]) as usize;
    let mut pos = cd_offset;
    let mut out = Vec::with_capacity(total_entries);
    for _ in 0..total_entries {
        assert_eq!(&zip_bytes[pos..pos + 4], &[0x50, 0x4b, 0x01, 0x02]);
        let method = u16::from_le_bytes([zip_bytes[pos + 10], zip_bytes[pos + 11]]);
        assert_eq!(method, 8, "all ZIP entries must use RFC-1951 Deflate");
        let fname_len = u16::from_le_bytes([zip_bytes[pos + 28], zip_bytes[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([zip_bytes[pos + 30], zip_bytes[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([zip_bytes[pos + 32], zip_bytes[pos + 33]]) as usize;
        let name = std::str::from_utf8(&zip_bytes[pos + 46..pos + 46 + fname_len])
            .expect("valid UTF-8 ZIP entry name")
            .to_string();
        out.push(name);
        pos += 46 + fname_len + extra_len + comment_len;
    }
    out
}

fn workspace_package_version() -> String {
    let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.toml");
    let content = std::fs::read_to_string(&manifest_path).expect("read workspace Cargo.toml");
    let mut in_workspace_package = false;
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') {
            in_workspace_package = line == "[workspace.package]";
            continue;
        }
        if in_workspace_package {
            if let Some(rest) = line.strip_prefix("version") {
                let rest = rest.trim_start();
                if let Some(rest) = rest.strip_prefix('=') {
                    let val = rest.trim();
                    if let Some(stripped) = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                        return stripped.to_string();
                    }
                }
            }
        }
    }
    panic!(
        "could not find [workspace.package] version in {}",
        manifest_path.display()
    );
}

#[test]
fn test_cli_and_mcp_version_matches_workspace_version() {
    let expected = workspace_package_version();

    let ver = run_cli(&["--version"], None);
    assert_eq!(ver.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&ver.stdout).trim(),
        format!("forma-print {expected}")
    );

    let init = forma_print::mcp::handle_jsonrpc_value(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "protocolVersion": "2024-11-05" }
    }))
    .expect("initialize response");
    assert_eq!(init["result"]["serverInfo"]["name"], "forma-print-mcp");
    assert_eq!(init["result"]["serverInfo"]["version"], expected);
}

#[test]
fn test_cli_help_version_and_usage_errors() {
    let help = run_cli(&["--help"], None);
    assert_eq!(help.status.code(), Some(0));
    let help_str = String::from_utf8_lossy(&help.stdout);
    assert!(help_str.contains("check") && help_str.contains("orient") && help_str.contains("export"));

    let ver = run_cli(&["--version"], None);
    assert_eq!(ver.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&ver.stdout).contains("forma-print"));

    let bad_cmd = run_cli(&["bogus_cmd"], None);
    assert_eq!(bad_cmd.status.code(), Some(2));

    let bad_flag = run_cli(&["check", "--unknown-flag", "foo.forma"], None);
    assert_eq!(bad_flag.status.code(), Some(2));
}

#[test]
fn test_cli_profiles_subcommand() {
    let all = run_cli(&["profiles", "--json"], None);
    assert_eq!(all.status.code(), Some(0));
    let v: Value = serde_json::from_slice(&all.stdout).expect("profiles json");
    assert_eq!(v["printers"].as_array().unwrap().len(), 18);
    assert_eq!(v["materials"].as_array().unwrap().len(), 9);
    assert_eq!(v["heat_inserts"].as_array().unwrap().len(), 6);

    for (tech, expected_printers) in [("fdm", 14), ("sla", 3), ("msla", 3), ("sls", 1)] {
        let out = run_cli(&["profiles", "--tech", tech, "--json"], None);
        assert_eq!(out.status.code(), Some(0));
        let j: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(j["printers"].as_array().unwrap().len(), expected_printers);
    }

    let bad_tech = run_cli(&["profiles", "--tech=invalid"], None);
    assert_eq!(bad_tech.status.code(), Some(2));
}

#[test]
fn test_cli_check_formats_units_heatmap_and_exit_codes() {
    let dir = TempDirGuard::new("cli_check");
    let forma_path = dir.join("box.forma");
    std::fs::write(&forma_path, "p = box(0.04, 0.03, 0.02, z0=0)").unwrap();

    // Clean pass (exit 0)
    let ok = run_cli(
        &[
            "check",
            forma_path.to_str().unwrap(),
            "--printer",
            "bambu_x1c",
            "--material",
            "PLA",
            "--json",
        ],
        None,
    );
    assert_eq!(ok.status.code(), Some(0));
    let ok_json: Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(ok_json["printable"], json!(true));

    // --unit m --scale 2.0 -> 80x60x40 mm
    let scaled = run_cli(
        &[
            "check",
            forma_path.to_str().unwrap(),
            "--unit",
            "m",
            "--scale",
            "2.0",
            "--json",
        ],
        None,
    );
    assert_eq!(scaled.status.code(), Some(0));
    let scaled_json: Value = serde_json::from_slice(&scaled.stdout).unwrap();
    let sz = scaled_json["stats"]["size_mm"].as_array().unwrap();
    let mut dims: Vec<f64> = sz.iter().map(|x| x.as_f64().unwrap()).collect();
    dims.sort_by(|a, b| a.total_cmp(b));
    assert!((dims[0] - 40.0).abs() < 0.1 && (dims[1] - 60.0).abs() < 0.1 && (dims[2] - 80.0).abs() < 0.1);

    // stdin "-" check + multi-color ams_swaps & purge_grams
    let ams_script = b"combo = (box(0.03, 0.03, 0.01, z0=0) | mat(\"r\", color=(0.9,0.1,0.1))) | add(box(0.02, 0.02, 0.01, z0=0.009) | mat(\"b\", color=(0.1,0.2,0.9)))";
    let stdin_chk = run_cli(&["check", "-", "--printer=bambu_x1c", "--json"], Some(ams_script));
    assert_eq!(stdin_chk.status.code(), Some(0));
    let stdin_json: Value = serde_json::from_slice(&stdin_chk.stdout).unwrap();
    assert!(stdin_json["ams_swaps"].as_u64().unwrap() > 0);
    assert!(stdin_json["purge_grams"].as_f64().unwrap() > 0.0);

    // .stl, .obj, .glb inputs
    let mut box_mm = make_box(40.0, 30.0, 20.0, 1);
    box_mm.translate(Vec3::new(0.0, 0.0, 10.0));
    for ext in ["stl", "obj", "glb"] {
        let p = dir.join(&format!("part.{ext}"));
        std::fs::write(&p, forma_core::export::export_mesh_bytes_with_unit(&box_mm, ext, forma_core::Unit::Millimeter).unwrap()).unwrap();
        let out = run_cli(&["check", p.to_str().unwrap(), "--unit", "auto", "--json"], None);
        assert_eq!(out.status.code(), Some(0), "failed on .{ext}");
    }

    // DFM failure -> exit 3 AND writes --heatmap + prints JSON
    let fail_forma = dir.join("fail_t.forma");
    std::fs::write(
        &fail_forma,
        "p = box(0.012, 0.030, 0.030, z0=0) | add(box(0.060, 0.060, 0.008, z0=0.028))",
    )
    .unwrap();
    let hm_path = dir.join("fail_heatmap.png");
    let fail = run_cli(
        &[
            "check",
            fail_forma.to_str().unwrap(),
            "--heatmap",
            hm_path.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(fail.status.code(), Some(3));
    let fail_json: Value = serde_json::from_slice(&fail.stdout).unwrap();
    assert_eq!(fail_json["printable"], json!(false));
    assert_png_valid(&std::fs::read(&hm_path).expect("heatmap written before exit 3"));

    // Usage errors (exit 2)
    for bad_args in [
        vec!["check", forma_path.to_str().unwrap(), "--printer", "no_such_printer"],
        vec!["check", forma_path.to_str().unwrap(), "--material", "no_such_mat"],
        vec!["check", forma_path.to_str().unwrap(), "--unit", "km"],
        vec!["check", forma_path.to_str().unwrap(), "--scale", "-1.0"],
        vec!["check", forma_path.to_str().unwrap(), "--scale", "0"],
        vec!["check", forma_path.to_str().unwrap(), "--scale", "abc"],
        vec!["check"],
    ] {
        let out = run_cli(&bad_args, None);
        assert_eq!(out.status.code(), Some(2), "expected exit 2 for {:?}", bad_args);
    }

    // Runtime errors (exit 1, zero panics)
    let missing_out = run_cli(&["check", dir.join("missing.stl").to_str().unwrap()], None);
    assert_eq!(missing_out.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&missing_out.stderr).to_lowercase().contains("panicked"));

    let empty_stl = dir.join("empty.stl");
    std::fs::write(&empty_stl, b"").unwrap();
    let empty_out = run_cli(&["check", empty_stl.to_str().unwrap()], None);
    assert_eq!(empty_out.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&empty_out.stderr).to_lowercase().contains("panicked"));

    let bad_hm = run_cli(
        &[
            "check",
            forma_path.to_str().unwrap(),
            "--heatmap",
            dir.join("nonexistent_subdir/hm.png").to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(bad_hm.status.code(), Some(1));
}

#[test]
fn test_cli_orient_and_export_all_formats() {
    let dir = TempDirGuard::new("cli_orient_export");
    let t_forma = dir.join("upside_down_t.forma");
    std::fs::write(
        &t_forma,
        "p = box(0.012, 0.030, 0.030, z0=0) | add(box(0.060, 0.060, 0.008, z0=0.028))",
    )
    .unwrap();

    for ext in ["stl", "glb", "3mf", "step"] {
        let out_file = dir.join(&format!("oriented.{ext}"));
        let res = run_cli(
            &[
                "orient",
                t_forma.to_str().unwrap(),
                "--out",
                out_file.to_str().unwrap(),
                "--json",
            ],
            None,
        );
        assert_eq!(res.status.code(), Some(0), "orient --out .{ext} failed");
        let j: Value = serde_json::from_slice(&res.stdout).unwrap();
        assert_eq!(j["rotated_from_input"], json!(true));
        assert_eq!(j["report"]["printable"], json!(true));
        assert!(out_file.is_file());
    }

    // Re-check oriented STL in mm -> passes cleanly
    let oriented_stl = dir.join("oriented.stl");
    let recheck = run_cli(
        &["check", oriented_stl.to_str().unwrap(), "--unit", "mm", "--json"],
        None,
    );
    assert_eq!(recheck.status.code(), Some(0));

    // Export multi-part .forma with --orient, --modifier, --no-thumbnail, and .step
    let multi_forma = dir.join("multi.forma");
    std::fs::write(
        &multi_forma,
        "base = box(0.060, 0.040, 0.015, at=(-0.04, 0, 0), z0=0) | mat(\"a\", color=(0.2,0.3,0.8))\n\
         modbox = box(0.020, 0.020, 0.010, at=(0.04, 0, 0), z0=0) | mat(\"b\", color=(0.9,0.2,0.2))",
    )
    .unwrap();

    let out_3mf = dir.join("multi.3mf");
    let exp_3mf = run_cli(
        &[
            "export",
            multi_forma.to_str().unwrap(),
            "--orient",
            "--modifier",
            "modbox",
            "--out",
            out_3mf.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(exp_3mf.status.code(), Some(0));
    let ej: Value = serde_json::from_slice(&exp_3mf.stdout).unwrap();
    assert_eq!(ej["parts"], json!(2));
    assert_eq!(ej["oriented"], json!(true));
    let names = zip_entry_names(&std::fs::read(&out_3mf).unwrap());
    assert_eq!(names.len(), 8);

    // --no-thumbnail produces 7 entries without plate_1.png
    let out_no_thumb = dir.join("no_thumb.3mf");
    let exp_nt = run_cli(
        &[
            "export",
            multi_forma.to_str().unwrap(),
            "--no-thumbnail",
            "--out",
            out_no_thumb.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(exp_nt.status.code(), Some(0));
    let nt_names = zip_entry_names(&std::fs::read(&out_no_thumb).unwrap());
    assert_eq!(nt_names.len(), 7);
    assert!(!nt_names.iter().any(|n| n.ends_with("plate_1.png")));

    // .step export
    let out_step = dir.join("multi.step");
    let exp_step = run_cli(
        &[
            "export",
            multi_forma.to_str().unwrap(),
            "--out",
            out_step.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(exp_step.status.code(), Some(0));
    let step_txt = std::fs::read_to_string(&out_step).unwrap();
    assert!(step_txt.contains("SI_UNIT(.MILLI.,.METRE.)"));

    // Missing --out (exit 2), unsupported extension (exit 1)
    let missing_out = run_cli(&["export", multi_forma.to_str().unwrap()], None);
    assert_eq!(missing_out.status.code(), Some(2));
    let bad_ext = run_cli(
        &[
            "export",
            multi_forma.to_str().unwrap(),
            "--out",
            dir.join("bad.xyz").to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(bad_ext.status.code(), Some(1));
}

#[test]
fn test_mcp_stdio_all_4_tools_and_protocol_boundaries() {
    let dir = TempDirGuard::new("mcp_stdio");
    let t_forma = dir.join("t.forma");
    std::fs::write(
        &t_forma,
        "p = box(0.012, 0.030, 0.030, z0=0) | add(box(0.060, 0.060, 0.008, z0=0.028))",
    )
    .unwrap();
    let multi_forma = dir.join("multi.forma");
    std::fs::write(
        &multi_forma,
        "base = box(0.04, 0.04, 0.01, at=(-0.03, 0, 0), z0=0) | mat(\"a\", color=(0.2,0.4,0.9))\n\
         lid = box(0.04, 0.04, 0.01, at=(0.03, 0, 0), z0=0) | mat(\"b\", color=(0.9,0.5,0.1))",
    )
    .unwrap();

    let mut child = Command::new(bin_path())
        .arg("--mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma-print --mcp");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    fn send_and_read(
        stdin: &mut std::process::ChildStdin,
        reader: &mut BufReader<std::process::ChildStdout>,
        line: &str,
    ) -> Value {
        writeln!(stdin, "{line}").unwrap();
        stdin.flush().unwrap();
        let mut resp = String::new();
        reader.read_line(&mut resp).unwrap();
        serde_json::from_str(resp.trim()).expect("valid JSON-RPC response")
    }

    // 1. initialize
    let init = send_and_read(
        &mut stdin,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
    );
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(init["result"]["serverInfo"]["name"], "forma-print-mcp");

    // 2. notifications produce zero stdout (verified by sending notification before ping -> next line is ping id=2)
    stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
        .unwrap();
    stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{\"requestId\":99}}\n")
        .unwrap();
    stdin.flush().unwrap();
    let ping = send_and_read(&mut stdin, &mut reader, r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#);
    assert_eq!(ping["id"], 2);
    assert!(ping["result"].is_object());

    // 3. tools/list (4 tools)
    let list = send_and_read(&mut stdin, &mut reader, r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#);
    let tools = list["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 4);
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        vec!["print_check", "print_prep", "print_export", "print_profiles"]
    );

    // 4. malformed JSON -> -32700; unknown method -> -32601
    let bad_json = send_and_read(&mut stdin, &mut reader, "{not json");
    assert_eq!(bad_json["error"]["code"], -32700);
    let bad_method = send_and_read(&mut stdin, &mut reader, r#"{"jsonrpc":"2.0","id":4,"method":"nope/method"}"#);
    assert_eq!(bad_method["error"]["code"], -32601);

    // 5. unknown tool / missing input / invalid scale -> isError: true
    let unk_tool = send_and_read(
        &mut stdin,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"bogus","arguments":{}}}"#,
    );
    assert_eq!(unk_tool["result"]["isError"], true);
    let missing_arg = send_and_read(
        &mut stdin,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"print_check","arguments":{}}}"#,
    );
    assert_eq!(missing_arg["result"]["isError"], true);
    let bad_scale = send_and_read(
        &mut stdin,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"print_check","arguments":{"input":"x = box(0.02,0.02,0.02)","scale":"bad"}}}"#,
    );
    assert_eq!(bad_scale["result"]["isError"], true);

    // 6. print_profiles
    let prof = send_and_read(
        &mut stdin,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"print_profiles","arguments":{"tech":"sla"}}}"#,
    );
    assert_eq!(prof["result"]["isError"], false);
    let prof_json: Value = serde_json::from_str(prof["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(prof_json["printers"].as_array().unwrap().len(), 3);

    // 7. print_check (inline script + failing file with heatmap_out)
    let inline_chk = send_and_read(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "print_check",
                "arguments": {
                    "input": "p = box(0.04, 0.03, 0.02, z0=0)",
                    "printer": "bambu_x1c",
                    "material": "PLA"
                }
            }
        })
        .to_string(),
    );
    assert_eq!(inline_chk["result"]["isError"], false);
    let inline_rep: Value =
        serde_json::from_str(inline_chk["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(inline_rep["printable"], true);
    assert!(inline_rep.get("face_severities").is_none());

    let hm_mcp = dir.join("mcp_hm.png");
    let fail_chk = send_and_read(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "print_check",
                "arguments": {
                    "input": t_forma.to_str().unwrap(),
                    "heatmap_out": hm_mcp.to_str().unwrap()
                }
            }
        })
        .to_string(),
    );
    assert_eq!(fail_chk["result"]["isError"], false);
    let fail_rep: Value =
        serde_json::from_str(fail_chk["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(fail_rep["printable"], false);
    assert_png_valid(&std::fs::read(&hm_mcp).unwrap());

    // 8. print_prep (auto-orient + out .3mf + heatmap_out)
    let prep_out = dir.join("prep.3mf");
    let prep_hm = dir.join("prep_hm.png");
    let prep = send_and_read(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "print_prep",
                "arguments": {
                    "input": t_forma.to_str().unwrap(),
                    "printer": "bambu_x1c",
                    "out": prep_out.to_str().unwrap(),
                    "heatmap_out": prep_hm.to_str().unwrap()
                }
            }
        })
        .to_string(),
    );
    assert_eq!(prep["result"]["isError"], false);
    let prep_json: Value =
        serde_json::from_str(prep["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(prep_json["rotated_from_input"], true);
    assert_eq!(prep_json["report"]["printable"], true);
    assert_eq!(zip_entry_names(&std::fs::read(&prep_out).unwrap()).len(), 8);
    assert_png_valid(&std::fs::read(&prep_hm).unwrap());

    // 9. print_export (.3mf multi-part + orient: true, and .step)
    let exp_3mf = dir.join("exp.3mf");
    let exp_step = dir.join("exp.step");
    let r_exp_3mf = send_and_read(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "print_export",
                "arguments": {
                    "input": multi_forma.to_str().unwrap(),
                    "out": exp_3mf.to_str().unwrap(),
                    "orient": true
                }
            }
        })
        .to_string(),
    );
    assert_eq!(r_exp_3mf["result"]["isError"], false);
    let exp_json: Value =
        serde_json::from_str(r_exp_3mf["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(exp_json["parts"], 2);
    assert_eq!(zip_entry_names(&std::fs::read(&exp_3mf).unwrap()).len(), 8);

    let r_exp_step = send_and_read(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "print_export",
                "arguments": {
                    "input": multi_forma.to_str().unwrap(),
                    "out": exp_step.to_str().unwrap()
                }
            }
        })
        .to_string(),
    );
    assert_eq!(r_exp_step["result"]["isError"], false);
    assert!(std::fs::read_to_string(&exp_step).unwrap().contains("SI_UNIT(.MILLI.,.METRE.)"));

    // 10. 20-request sequential stability check
    for k in 0..20 {
        let id = 100 + k;
        let r = send_and_read(&mut stdin, &mut reader, &format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"ping"}}"#));
        assert_eq!(r["id"], id);
    }

    // 11. JSON-RPC 2.0 & validation regressions (non-object request, bad params, missing path with '('/'=', empty printer/material)
    let non_obj = send_and_read(&mut stdin, &mut reader, "[1,2,3]");
    assert_eq!(non_obj["error"]["code"], -32600);
    assert_eq!(non_obj["id"], Value::Null);

    let scalar_req = send_and_read(&mut stdin, &mut reader, "42");
    assert_eq!(scalar_req["error"]["code"], -32600);
    assert_eq!(scalar_req["id"], Value::Null);

    let bad_params = send_and_read(
        &mut stdin,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":201,"method":"tools/call","params":"bad"}"#,
    );
    assert_eq!(bad_params["id"], 201);
    assert_eq!(bad_params["error"]["code"], -32602);

    let null_params = send_and_read(
        &mut stdin,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":207,"method":"tools/call","params":null}"#,
    );
    assert_eq!(null_params["id"], 207);
    assert_eq!(null_params["error"]["code"], -32602);

    let empty_name = send_and_read(
        &mut stdin,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":202,"method":"tools/call","params":{"name":""}}"#,
    );
    assert_eq!(empty_name["id"], 202);
    assert_eq!(empty_name["error"]["code"], -32602);

    for missing_path in [
        "box(1,1,1).stl",
        "/nonexistent/part=1.stl",
        r"C:\models\part.forma",
        "C:/models/part.stl",
        r"C:\Program Files (x86)\part=1",
        "C:/Program Files (x86)/part=1",
        r"\\server\share\part.obj",
        r"\\server\share\dir (1)\part=2",
        r".\part.forma",
        r".\dir (1)\missing",
        r"..\models\part.stl",
        r"..\dir=1\missing",
        r"models\missing",
    ] {
        let r = send_and_read(
            &mut stdin,
            &mut reader,
            &json!({
                "jsonrpc": "2.0",
                "id": 203,
                "method": "tools/call",
                "params": {
                    "name": "print_check",
                    "arguments": { "input": missing_path }
                }
            })
            .to_string(),
        );
        assert_eq!(r["result"]["isError"], true);
        let msg = r["result"]["content"][0]["text"]
            .as_str()
            .expect("error message text");
        assert!(
            msg.contains("I/O error"),
            "expected I/O error for '{missing_path}', got: {msg}"
        );
    }

    let bare_inline = send_and_read(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 204,
            "method": "tools/call",
            "params": {
                "name": "print_check",
                "arguments": {
                    "input": "box(0.02, 0.02, 0.02, z0=0)",
                    "printer": null,
                    "material": null
                }
            }
        })
        .to_string(),
    );
    assert_eq!(bare_inline["result"]["isError"], false);
    let bare_rep: Value =
        serde_json::from_str(bare_inline["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(bare_rep["printer_id"], "bambu_p1s");

    let empty_printer = send_and_read(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 205,
            "method": "tools/call",
            "params": {
                "name": "print_check",
                "arguments": {
                    "input": "box(0.02, 0.02, 0.02, z0=0)",
                    "printer": ""
                }
            }
        })
        .to_string(),
    );
    assert_eq!(empty_printer["result"]["isError"], true);
    assert!(empty_printer["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("unknown printer profile ''"));

    let empty_material = send_and_read(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 206,
            "method": "tools/call",
            "params": {
                "name": "print_check",
                "arguments": {
                    "input": "box(0.02, 0.02, 0.02, z0=0)",
                    "material": ""
                }
            }
        })
        .to_string(),
    );
    assert_eq!(empty_material["result"]["isError"], true);
    assert!(empty_material["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("unknown material profile ''"));

    let comment_ext_inline = send_and_read(
        &mut stdin,
        &mut reader,
        &json!({
            "jsonrpc": "2.0",
            "id": 208,
            "method": "tools/call",
            "params": {
                "name": "print_check",
                "arguments": {
                    "input": "box(0.02, 0.02, 0.02, z0=0) # save as part.stl"
                }
            }
        })
        .to_string(),
    );
    assert_eq!(comment_ext_inline["result"]["isError"], false);
    let comment_ext_rep: Value = serde_json::from_str(
        comment_ext_inline["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(comment_ext_rep["printable"], true);

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());
}

#[test]
fn test_cli_stdin_sniffing_and_bounds_regressions() {
    let dir = TempDirGuard::new("cli_regressions");
    let mut box_mm = make_box(20.0, 20.0, 20.0, 1);
    box_mm.translate(Vec3::new(0.0, 0.0, 10.0));

    // 1. Stdin OBJ bytes
    let obj_bytes = export_mesh_bytes(&box_mm, "obj").unwrap();
    let obj_chk = run_cli(&["check", "-", "--unit", "mm", "--json"], Some(&obj_bytes));
    assert_eq!(
        obj_chk.status.code(),
        Some(0),
        "stdin OBJ failed: {}",
        String::from_utf8_lossy(&obj_chk.stderr)
    );
    let obj_json: Value = serde_json::from_slice(&obj_chk.stdout).unwrap();
    assert_eq!(obj_json["printable"], json!(true));

    // 2. Stdin ASCII STL without trailing space after 'solid' (e.g. "solid\n")
    let stl_bytes = export_mesh_bytes(&box_mm, "stl").unwrap();
    // Convert exported STL via ASCII writer or construct closed box ASCII STL starting with "solid\n"
    let p_stl = dir.join("box.stl");
    std::fs::write(&p_stl, &stl_bytes).unwrap();
    let ascii_stl = b"\
solid\n\
  facet normal 0 0 -1\n\
    outer loop\n\
      vertex 0 0 0\n\
      vertex 20 20 0\n\
      vertex 20 0 0\n\
    endloop\n\
  endfacet\n\
  facet normal 0 0 -1\n\
    outer loop\n\
      vertex 0 0 0\n\
      vertex 0 20 0\n\
      vertex 20 20 0\n\
    endloop\n\
  endfacet\n\
  facet normal 0 0 1\n\
    outer loop\n\
      vertex 0 0 20\n\
      vertex 20 0 20\n\
      vertex 20 20 20\n\
    endloop\n\
  endfacet\n\
  facet normal 0 0 1\n\
    outer loop\n\
      vertex 0 0 20\n\
      vertex 20 20 20\n\
      vertex 0 20 20\n\
    endloop\n\
  endfacet\n\
  facet normal 0 -1 0\n\
    outer loop\n\
      vertex 0 0 0\n\
      vertex 20 0 0\n\
      vertex 20 0 20\n\
    endloop\n\
  endfacet\n\
  facet normal 0 -1 0\n\
    outer loop\n\
      vertex 0 0 0\n\
      vertex 20 0 20\n\
      vertex 0 0 20\n\
    endloop\n\
  endfacet\n\
  facet normal 0 1 0\n\
    outer loop\n\
      vertex 0 20 0\n\
      vertex 20 20 20\n\
      vertex 20 20 0\n\
    endloop\n\
  endfacet\n\
  facet normal 0 1 0\n\
    outer loop\n\
      vertex 0 20 0\n\
      vertex 0 20 20\n\
      vertex 20 20 20\n\
    endloop\n\
  endfacet\n\
  facet normal -1 0 0\n\
    outer loop\n\
      vertex 0 0 0\n\
      vertex 0 0 20\n\
      vertex 0 20 20\n\
    endloop\n\
  endfacet\n\
  facet normal -1 0 0\n\
    outer loop\n\
      vertex 0 0 0\n\
      vertex 0 20 20\n\
      vertex 0 20 0\n\
    endloop\n\
  endfacet\n\
  facet normal 1 0 0\n\
    outer loop\n\
      vertex 20 0 0\n\
      vertex 20 20 0\n\
      vertex 20 20 20\n\
    endloop\n\
  endfacet\n\
  facet normal 1 0 0\n\
    outer loop\n\
      vertex 20 0 0\n\
      vertex 20 20 20\n\
      vertex 20 0 20\n\
    endloop\n\
  endfacet\n\
endsolid\n";
    let ascii_chk = run_cli(&["check", "-", "--unit", "mm", "--json"], Some(ascii_stl));
    assert_eq!(
        ascii_chk.status.code(),
        Some(0),
        "stdin solid\\n ASCII STL failed: {}",
        String::from_utf8_lossy(&ascii_chk.stderr)
    );

    // 3. Stdin NUL-header truncated binary STL returns invalid mesh error, not forma-lang syntax error
    let mut trunc_stl = vec![0u8; 80];
    trunc_stl.extend_from_slice(&10u32.to_le_bytes());
    let trunc_chk = run_cli(&["check", "-", "--json"], Some(&trunc_stl));
    assert_eq!(trunc_chk.status.code(), Some(1));
    let trunc_err = String::from_utf8_lossy(&trunc_chk.stderr);
    assert!(
        trunc_err.contains("invalid or empty mesh"),
        "expected invalid mesh error, got: {trunc_err}"
    );

    // 4. Physical bounds on --layer-height and --nozzle
    let t_forma = dir.join("t.forma");
    std::fs::write(
        &t_forma,
        "box(0.010,0.010,0.020,z0=0) | add(box(0.060,0.010,0.005,z0=0.020))",
    )
    .unwrap();
    for bad in [
        vec!["check", t_forma.to_str().unwrap(), "--layer-height", "1000"],
        vec!["check", t_forma.to_str().unwrap(), "--layer-height", "0.0001"],
        vec!["check", t_forma.to_str().unwrap(), "--nozzle", "1e-12"],
        vec!["check", t_forma.to_str().unwrap(), "--nozzle", "100"],
    ] {
        let out = run_cli(&bad, None);
        assert_eq!(out.status.code(), Some(2), "expected exit 2 for {:?}", bad);
    }

    // 5. export --out without extension prints '<none>' cleanly and exits 1
    let noext = dir.join("noext");
    let exp_noext = run_cli(
        &["export", t_forma.to_str().unwrap(), "--out", noext.to_str().unwrap()],
        None,
    );
    assert_eq!(exp_noext.status.code(), Some(1));
    let noext_err = String::from_utf8_lossy(&exp_noext.stderr);
    assert!(
        noext_err.contains("unsupported output format '<none>'"),
        "unexpected noext error: {noext_err}"
    );
}

#[test]
fn test_cli_bounds_endpoints_and_stdin_comment_name_sniffing() {
    let dir = TempDirGuard::new("cli_r3_regressions");
    let t_forma = dir.join("t.forma");
    std::fs::write(
        &t_forma,
        "p = box(0.012, 0.030, 0.030, z0=0) | add(box(0.060, 0.060, 0.008, z0=0.028))",
    )
    .unwrap();
    let box_forma = dir.join("box.forma");
    std::fs::write(&box_forma, "b = box(0.02, 0.02, 0.02, z0=0)").unwrap();

    // 1. --layer-height exact endpoints (0.005 and 1.2) across check, orient, and export --orient (no panic!)
    for lh in ["0.005", "1.2"] {
        let chk_box = run_cli(
            &["check", box_forma.to_str().unwrap(), "--layer-height", lh, "--json"],
            None,
        );
        assert_eq!(
            chk_box.status.code(),
            Some(0),
            "check box --layer-height {lh} failed: {}",
            String::from_utf8_lossy(&chk_box.stderr)
        );

        let chk_t = run_cli(
            &["check", t_forma.to_str().unwrap(), "--layer-height", lh, "--json"],
            None,
        );
        assert_eq!(
            chk_t.status.code(),
            Some(3),
            "check t --layer-height {lh} unexpected code: {}",
            String::from_utf8_lossy(&chk_t.stderr)
        );

        let ori = run_cli(
            &["orient", t_forma.to_str().unwrap(), "--layer-height", lh, "--json"],
            None,
        );
        assert_eq!(
            ori.status.code(),
            Some(0),
            "orient --layer-height {lh} failed: {}",
            String::from_utf8_lossy(&ori.stderr)
        );
        let ori_json: Value = serde_json::from_slice(&ori.stdout).unwrap();
        assert_eq!(ori_json["rotated_from_input"], json!(true));

        let out_3mf = dir.join(&format!("orient_{lh}.3mf"));
        let exp = run_cli(
            &[
                "export",
                t_forma.to_str().unwrap(),
                "--orient",
                "--layer-height",
                lh,
                "--out",
                out_3mf.to_str().unwrap(),
                "--json",
            ],
            None,
        );
        assert_eq!(
            exp.status.code(),
            Some(0),
            "export --orient --layer-height {lh} failed: {}",
            String::from_utf8_lossy(&exp.stderr)
        );
        assert!(!zip_entry_names(&std::fs::read(&out_3mf).unwrap()).is_empty());
    }

    // 2. --layer-height out-of-range returns exit 2 cleanly (never panics with 101)
    for bad_lh in ["0.0049", "1.21", "1.26", "1.5", "2.0", "1000"] {
        let chk = run_cli(
            &["check", box_forma.to_str().unwrap(), "--layer-height", bad_lh],
            None,
        );
        assert_eq!(chk.status.code(), Some(2), "check --layer-height {bad_lh} should exit 2");
        let ori = run_cli(
            &["orient", t_forma.to_str().unwrap(), "--layer-height", bad_lh],
            None,
        );
        assert_eq!(ori.status.code(), Some(2), "orient --layer-height {bad_lh} should exit 2");
    }

    // 3. --nozzle exact endpoints (0.05 and 5.0) across check and orient, plus out-of-range
    for nz in ["0.05", "5.0"] {
        let chk = run_cli(
            &["check", box_forma.to_str().unwrap(), "--nozzle", nz, "--json"],
            None,
        );
        assert_eq!(
            chk.status.code(),
            Some(0),
            "check --nozzle {nz} failed: {}",
            String::from_utf8_lossy(&chk.stderr)
        );
        let ori = run_cli(
            &["orient", t_forma.to_str().unwrap(), "--nozzle", nz, "--json"],
            None,
        );
        assert_eq!(
            ori.status.code(),
            Some(0),
            "orient --nozzle {nz} failed: {}",
            String::from_utf8_lossy(&ori.stderr)
        );
    }
    for bad_nz in ["0.049", "5.01", "100"] {
        let chk = run_cli(
            &["check", box_forma.to_str().unwrap(), "--nozzle", bad_nz],
            None,
        );
        assert_eq!(chk.status.code(), Some(2), "check --nozzle {bad_nz} should exit 2");
    }

    // 4. Stdin .obj with Blender/CAD '#' comments containing '(' / '=' and 'o box(1)' object name
    let mut box_mm = make_box(20.0, 20.0, 20.0, 1);
    box_mm.translate(Vec3::new(0.0, 0.0, 10.0));
    let raw_obj = String::from_utf8(export_mesh_bytes(&box_mm, "obj").unwrap()).unwrap();
    let commented_obj = format!(
        "# Created by Blender (3.6.0)\n# units = mm | export (v2)\no box(1)\ng part=1\n{raw_obj}"
    );
    let obj_res = run_cli(
        &["check", "-", "--unit", "mm", "--json"],
        Some(commented_obj.as_bytes()),
    );
    assert_eq!(
        obj_res.status.code(),
        Some(0),
        "commented/named OBJ stdin failed: {}",
        String::from_utf8_lossy(&obj_res.stderr)
    );
    let obj_json: Value = serde_json::from_slice(&obj_res.stdout).unwrap();
    assert_eq!(obj_json["printable"], json!(true));

    // Open single-triangle OBJ with comment & 'o box(1)' must parse as OBJ (exit 3 watertight fail), not forma-lang
    let open_obj = b"# Created by Blender (3.6.0)\n# units = mm\no box(1)\nv 0 0 0\nv 10 0 0\nv 0 10 0\nf 1 2 3\n";
    let open_obj_res = run_cli(&["check", "-", "--unit", "mm", "--json"], Some(open_obj));
    assert_eq!(
        open_obj_res.status.code(),
        Some(3),
        "open commented OBJ should fail DFM watertightness, stderr: {}",
        String::from_utf8_lossy(&open_obj_res.stderr)
    );
    let open_obj_json: Value = serde_json::from_slice(&open_obj_res.stdout).unwrap();
    assert_eq!(open_obj_json["checks"]["watertight"], json!("fail"));

    // 5. Valid Forma-Pipe scripts starting with OBJ/STL-like tokens still evaluate in forma-lang
    for script in [
        "v = box(0.02, 0.02, 0.02, z0=0)\nv",
        "o = box(0.02, 0.02, 0.02, z0=0)\no",
        "# v 0 0 0\nbox(0.02, 0.02, 0.02, z0=0)",
        "solid = box(0.02, 0.02, 0.02, z0=0)\nfacet = box(0.02, 0.02, 0.02, at=(0.03,0,0), z0=0)",
    ] {
        let res = run_cli(&["check", "-", "--json"], Some(script.as_bytes()));
        assert_eq!(
            res.status.code(),
            Some(0),
            "Forma-Pipe stdin script failed:\n{script}\nstderr: {}",
            String::from_utf8_lossy(&res.stderr)
        );
    }

    // "solid facet = box(...)" must NOT be misclassified as ASCII STL
    let solid_facet = run_cli(
        &["check", "-", "--json"],
        Some(b"solid facet = box(0.02, 0.02, 0.02, z0=0)"),
    );
    assert_eq!(solid_facet.status.code(), Some(1));
    let sf_err = String::from_utf8_lossy(&solid_facet.stderr);
    assert!(
        sf_err.contains("forma-lang evaluation error"),
        "expected forma-lang error (not STL), got: {sf_err}"
    );
}

#[test]
fn test_cli_orient_overhang_cone_stl_recheck_passes() {
    let dir = TempDirGuard::new("cli_orient_cone_stl");
    let cone_forma = dir.join("overhang_cone.forma");
    std::fs::write(&cone_forma, "part = cone(0.010, 0.040, 0.020, z0=0)\n").unwrap();

    let cone_stl = dir.join("cone_orient.stl");
    let ori = run_cli(
        &[
            "orient",
            cone_forma.to_str().unwrap(),
            "--out",
            cone_stl.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(
        ori.status.code(),
        Some(0),
        "orient overhang_cone failed: {}",
        String::from_utf8_lossy(&ori.stderr)
    );
    let ori_json: Value = serde_json::from_slice(&ori.stdout).unwrap();
    assert_eq!(ori_json["rotated_from_input"], json!(true));
    assert!(cone_stl.is_file());

    let chk = run_cli(
        &[
            "check",
            cone_stl.to_str().unwrap(),
            "--unit",
            "mm",
            "--printer",
            "bambu_x1c",
            "--json",
        ],
        None,
    );
    assert_eq!(
        chk.status.code(),
        Some(0),
        "check cone_orient.stl failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    let chk_json: Value = serde_json::from_slice(&chk.stdout).unwrap();
    assert_eq!(chk_json["printable"], json!(true));
    assert_eq!(chk_json["checks"]["wall_thickness"], json!("pass"));
    assert_eq!(chk_json["issues"], json!([]));
}

#[test]
fn test_tier5_adversarial_remediation_regressions() {
    let dir = TempDirGuard::new("cli_tier5_remediation");

    fn build_glb(json_str: &str, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = json_str.as_bytes().to_vec();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let mut bin_bytes = bin.to_vec();
        while !bin_bytes.len().is_multiple_of(4) {
            bin_bytes.push(0);
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin_bytes);
        out
    }

    // 1. Finding 2: 2-pillar + 10 mm cantilever must fail bridges (rc=3)
    let canti_script = b"\
p = box(0.010, 0.020, 0.020, at=(0.005, 0.010, 0.010))
  | add(box(0.010, 0.010, 0.020, at=(0.025, 0.010, 0.010)))
  | add(box(0.040, 0.020, 0.005, at=(0.020, 0.010, 0.0225)))
";
    let canti_res = run_cli(
        &["check", "-", "--printer", "bambu_x1c", "--material", "PLA", "--json"],
        Some(canti_script),
    );
    assert_eq!(canti_res.status.code(), Some(3));
    let canti_json: Value = serde_json::from_slice(&canti_res.stdout).unwrap();
    assert_eq!(canti_json["printable"], json!(false));
    assert_eq!(canti_json["checks"]["bridges"], json!("fail"));
    assert!(canti_json["stats"]["unsupported_ceiling_count"].as_u64().unwrap() > 0);

    // 2. Finding 3: Crafted overflow_offset.glb & overflow_count.glb -> CLI rc=1 (no panic) & MCP isError=true
    let bin = vec![0u8; 36];
    let off_glb = dir.join("overflow_offset.glb");
    std::fs::write(
        &off_glb,
        build_glb(
            r#"{
                "asset":{"version":"2.0"},
                "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
                "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","byteOffset":18446744073709551610}],
                "bufferViews":[{"buffer":0,"byteOffset":10,"byteLength":36}]
            }"#,
            &bin,
        ),
    )
    .unwrap();

    let cnt_glb = dir.join("overflow_count.glb");
    std::fs::write(
        &cnt_glb,
        build_glb(
            r#"{
                "asset":{"version":"2.0"},
                "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],
                "accessors":[
                    {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
                    {"bufferView":0,"componentType":5125,"count":4611686018427387904,"type":"SCALAR"}
                ],
                "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}]
            }"#,
            &bin,
        ),
    )
    .unwrap();

    for p in [&off_glb, &cnt_glb] {
        let out = run_cli(&["check", p.to_str().unwrap(), "--json"], None);
        assert_eq!(out.status.code(), Some(1), "expected rc=1 for {:?}", p);
        assert!(!String::from_utf8_lossy(&out.stderr).to_lowercase().contains("panicked"));
    }

    let mut child = Command::new(bin_path())
        .arg("--mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma-print --mcp");
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    for (id, path) in [(1, &off_glb), (2, &cnt_glb)] {
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "print_check",
                "arguments": { "input": path.to_str().unwrap() }
            }
        });
        writeln!(stdin, "{req}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let resp: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(resp["id"], id);
        assert_eq!(resp["result"]["isError"], true);
    }
    writeln!(stdin, r#"{{"jsonrpc":"2.0","id":3,"method":"ping"}}"#).unwrap();
    stdin.flush().unwrap();
    let mut ping_line = String::new();
    reader.read_line(&mut ping_line).unwrap();
    let ping_resp: Value = serde_json::from_str(ping_line.trim()).unwrap();
    assert_eq!(ping_resp["id"], 3);
    assert!(ping_resp["result"].is_object());
    drop(stdin);
    assert!(child.wait().unwrap().success());

    // 3. Finding 4: Unit-scaling overflow -> rc=1, and .3mf export rejects 1e308 & collinear zero-area -> rc=1
    let max_obj = dir.join("max_f64.obj");
    std::fs::write(&max_obj, "v 0 0 0\nv 1e308 0 0\nv 0 1e308 0\nf 1 2 3\n").unwrap();
    let max_chk = run_cli(&["check", max_obj.to_str().unwrap(), "--unit", "m", "--json"], None);
    assert_eq!(max_chk.status.code(), Some(1));
    let max_3mf = run_cli(
        &[
            "export",
            max_obj.to_str().unwrap(),
            "--out",
            dir.join("max.3mf").to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(max_3mf.status.code(), Some(1));

    let col_obj = dir.join("collinear.obj");
    std::fs::write(&col_obj, "v 0 0 0\nv 10 0 0\nv 20 0 0\nf 1 2 3\n").unwrap();
    let col_3mf = run_cli(
        &[
            "export",
            col_obj.to_str().unwrap(),
            "--out",
            dir.join("col.3mf").to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(col_3mf.status.code(), Some(1));

    // 4. Finding 5: 3-sided sharp needle fails wall_thickness (rc=3), broad 3-sided frustum passes (rc=0)
    let needle_chk = run_cli(
        &["check", "-", "--printer", "bambu_x1c", "--material", "PLA", "--json"],
        Some(b"p = cone(0.005, 0.0001, 0.040, segs=3, z0=0)\n"),
    );
    assert_eq!(needle_chk.status.code(), Some(3));
    let needle_json: Value = serde_json::from_slice(&needle_chk.stdout).unwrap();
    assert_eq!(needle_json["checks"]["wall_thickness"], json!("fail"));

    let broad_chk = run_cli(
        &["check", "-", "--printer", "bambu_x1c", "--material", "PLA", "--json"],
        Some(b"p = cone(0.020, 0.005, 0.020, segs=3, z0=0)\n"),
    );
    assert_eq!(broad_chk.status.code(), Some(0));
    let broad_json: Value = serde_json::from_slice(&broad_chk.stdout).unwrap();
    assert_eq!(broad_json["checks"]["wall_thickness"], json!("pass"));

    // 5. Finding 7: Uppercase SOLID ASCII STL & OBJ with inline '#' comments containing '(' / '='
    let upper_stl = b"\
SOLID cube
  FACET normal 0 0 -1
    outer loop
      vertex 0 0 0
      vertex 20 20 0
      vertex 20 0 0
    endloop
  endfacet
ENDSOLID cube
";
    let upper_res = run_cli(&["check", "-", "--unit", "mm", "--json"], Some(upper_stl));
    assert_eq!(upper_res.status.code(), Some(3));
    let upper_json: Value = serde_json::from_slice(&upper_res.stdout).unwrap();
    assert_eq!(upper_json["checks"]["watertight"], json!("fail"));

    let comment_obj = b"v 0 0 0 # pt (0,0,0)\nv 20 0 0 # x=20\nv 0 20 0 # y=20\nf 1 2 3\n";
    let cobj_res = run_cli(&["check", "-", "--unit", "mm", "--json"], Some(comment_obj));
    assert_eq!(cobj_res.status.code(), Some(3));
    let cobj_json: Value = serde_json::from_slice(&cobj_res.stdout).unwrap();
    assert_eq!(cobj_json["checks"]["watertight"], json!("fail"));
}

fn export_fixture(script: &str, ext: &str, flags: &[&str]) -> (Value, Vec<u8>) {
    let dir = TempDirGuard::new("print_export");
    let path = dir.join(&format!("model.{ext}"));
    let mut args = vec![
        "export",
        "-",
        "--json",
        "--out",
        path.to_str().expect("UTF-8 fixture path"),
    ];
    args.extend_from_slice(flags);
    let out = run_cli(&args, Some(script.as_bytes()));
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    (
        serde_json::from_slice(&out.stdout).expect("CLI export summary"),
        std::fs::read(path).expect("exported model"),
    )
}

#[test]
fn print_instances_survive_check_orientation_and_export() {
    let pins = "_pin=box(2,2,2)\ninst(_pin,at=[(20,0,0),(40,0,0)],name=\"pin\")";
    let assembly = format!("body=box(10,10,10)\n{pins}");
    let check = run_cli(
        &["check", "-", "--unit", "mm", "--json"],
        Some(assembly.as_bytes()),
    );
    let report: Value = serde_json::from_slice(&check.stdout).unwrap();
    assert_eq!(report["stats"]["size_mm"], json!([46.0, 10.0, 10.0]));
    for (script, count) in [(assembly.as_str(), 3), (pins, 2)] {
        let (summary, bytes) =
            export_fixture(script, "obj", &["--unit", "mm", "--scale", "2", "--orient"]);
        assert_eq!(summary["parts"], count);
        let mesh = forma_core::import::import_mesh_bytes_with_opts(&bytes, "obj", None).unwrap();
        let mut dims = mesh.aabb().size().to_array();
        dims.sort_by(f64::total_cmp);
        assert!((dims[2] - if count == 3 { 92.0 } else { 44.0 }).abs() < 1e-5);
    }
}

#[test]
fn print_auto_units_follow_the_script_and_glb_format() {
    for (unit, width_mm) in [
        ("mm", 10.0),
        ("cm", 100.0),
        ("in", 254.0),
        ("ft", 3048.0),
        ("um", 0.01),
    ] {
        let src = format!("units(\"{unit}\")\np=box(10,1,1)");
        let (summary, bytes) = export_fixture(&src, "stl", &[]);
        assert_eq!(summary["unit"]["source_unit"], unit);
        let mesh = forma_core::import::import_mesh_bytes_with_opts(&bytes, "stl", None).unwrap();
        assert!((mesh.aabb().size().x - width_mm).abs() < 1e-5);
    }
    let (overridden, _) = export_fixture(
        "units(\"cm\")\np=box(10,1,1)",
        "stl",
        &["--unit", "mm", "--scale", "2"],
    );
    assert_eq!(overridden["size_mm"], json!([20.0, 2.0, 2.0]));
    let glb = export_mesh_bytes(&make_box(3.0, 0.1, 0.1, 1), "glb").unwrap();
    let check = run_cli(&["check", "-", "--json"], Some(&glb));
    let report: Value = serde_json::from_slice(&check.stdout).unwrap();
    assert_eq!(report["stats"]["size_mm"][0], 3000.0);
    assert_eq!(report["checks"]["build_volume"], "fail");
}

#[test]
fn print_glb_uses_metres_for_vertices_and_placements() {
    for (script, width_m) in [
        ("p=box(0.01,0.01,0.01)", 0.01),
        (
            "a=box(0.01,0.01,0.01)\nb=box(0.01,0.01,0.01,at=(0.03,0,0))",
            0.04,
        ),
    ] {
        let (_, bytes) = export_fixture(script, "glb", &[]);
        let mesh = forma_core::import::read_glb_bytes(&bytes).unwrap();
        assert!((mesh.aabb().size().x - width_m).abs() < 1e-7);
    }
}

#[test]
fn print_step_keeps_cavities_and_disjoint_solids() {
    for (script, plain, hollow) in [
        ("p=box(4,4,4) | cut(box(2,2,2))", 0, 1),
        ("p=box(1,1,1) | array(2,(3,0,0))", 2, 0),
    ] {
        let (_, bytes) = export_fixture(script, "step", &["--unit", "mm"]);
        let step = String::from_utf8(bytes).unwrap();
        assert!(step.contains("SI_UNIT(.MILLI.,.METRE.)"));
        assert_eq!(step.matches("=CLOSED_SHELL(").count(), plain + 2 * hollow);
        assert_eq!(step.matches("=MANIFOLD_SOLID_BREP(").count(), plain);
        assert_eq!(step.matches("=BREP_WITH_VOIDS(").count(), hollow);
        assert_eq!(step.matches("=ORIENTED_CLOSED_SHELL(").count(), hollow);
    }
}

#[test]
fn test_cli_and_mcp_self_intersection_audit_and_heatmap() {
    let dir = TempDirGuard::new("cli_mcp_self_ix");

    // 1. Clean watertight manifold box (30x30x20 mm, z0=0)
    let mut clean_box = make_box(30.0, 30.0, 20.0, 1);
    clean_box.translate(Vec3::new(0.0, 0.0, 10.0));
    let clean_stl = dir.join("clean_box.stl");
    std::fs::write(
        &clean_stl,
        export_mesh_bytes(&clean_box, "stl").expect("export clean stl"),
    )
    .expect("write clean stl");

    // 2. Watertight self-intersecting two-shell assembly (two overlapping 20x20x20 mm boxes)
    let mut self_ix = make_box(20.0, 20.0, 20.0, 1);
    self_ix.translate(Vec3::new(0.0, 0.0, 10.0));
    let mut shell_b = make_box(20.0, 20.0, 20.0, 1);
    shell_b.translate(Vec3::new(10.0, 4.0, 10.0));
    self_ix.append_mesh(&shell_b);
    let self_ix_stl = dir.join("self_intersect.stl");
    std::fs::write(
        &self_ix_stl,
        export_mesh_bytes(&self_ix, "stl").expect("export self_ix stl"),
    )
    .expect("write self_ix stl");

    // 3. Multi-part colliding scene (each part clean individually; inter-part clearance fails)
    let collide_forma = dir.join("collide_scene.forma");
    std::fs::write(
        &collide_forma,
        "a = box(0.02, 0.02, 0.02, z0=0)\nb = box(0.02, 0.02, 0.02, at=(0.01, 0, 0), z0=0)\n",
    )
    .expect("write collide_scene.forma");

    // --- CLI: clean manifold part ---
    let clean_human = run_cli(
        &[
            "check",
            clean_stl.to_str().expect("clean stl path"),
            "--unit",
            "mm",
            "--printer",
            "bambu_x1c",
            "--material",
            "PLA",
        ],
        None,
    );
    assert_eq!(clean_human.status.code(), Some(0));
    let clean_human_stdout = String::from_utf8_lossy(&clean_human.stdout);
    assert!(clean_human_stdout.contains("PASS"), "{clean_human_stdout}");
    assert!(
        clean_human_stdout.contains("check self_intersections: pass"),
        "{clean_human_stdout}"
    );

    let clean_hm = dir.join("clean_hm.png");
    let clean_json_out = run_cli(
        &[
            "check",
            clean_stl.to_str().expect("clean stl path"),
            "--unit",
            "mm",
            "--printer",
            "bambu_x1c",
            "--material",
            "PLA",
            "--heatmap",
            clean_hm.to_str().expect("clean hm path"),
            "--json",
        ],
        None,
    );
    assert_eq!(clean_json_out.status.code(), Some(0));
    let clean_json: Value =
        serde_json::from_slice(&clean_json_out.stdout).expect("parse clean check json");
    assert_eq!(clean_json["printable"], json!(true));
    assert_eq!(clean_json["checks"]["watertight"], json!("pass"));
    assert_eq!(clean_json["checks"]["self_intersections"], json!("pass"));
    assert_eq!(
        clean_json["checks"].as_object().expect("checks map").len(),
        10
    );
    let clean_hm_bytes = std::fs::read(&clean_hm).expect("read clean heatmap");
    assert_png_valid(&clean_hm_bytes);

    // --- CLI: watertight self-intersecting assembly (human + JSON + heatmap + exit 3) ---
    let bad_human = run_cli(
        &[
            "check",
            self_ix_stl.to_str().expect("self_ix stl path"),
            "--unit",
            "mm",
            "--printer",
            "bambu_x1c",
            "--material",
            "PLA",
        ],
        None,
    );
    assert_eq!(bad_human.status.code(), Some(3));
    let bad_human_stdout = String::from_utf8_lossy(&bad_human.stdout);
    assert!(bad_human_stdout.contains("FAIL"), "{bad_human_stdout}");
    assert!(
        bad_human_stdout.contains("check watertight: pass"),
        "{bad_human_stdout}"
    );
    assert!(
        bad_human_stdout.contains("check self_intersections: fail"),
        "{bad_human_stdout}"
    );
    assert!(
        bad_human_stdout.contains("[Critical] self_intersections:"),
        "{bad_human_stdout}"
    );

    let bad_hm = dir.join("self_ix_hm.png");
    let bad_json_out = run_cli(
        &[
            "check",
            self_ix_stl.to_str().expect("self_ix stl path"),
            "--unit",
            "mm",
            "--printer",
            "bambu_x1c",
            "--material",
            "PLA",
            "--heatmap",
            bad_hm.to_str().expect("bad hm path"),
            "--json",
        ],
        None,
    );
    assert_eq!(bad_json_out.status.code(), Some(3));
    let bad_json: Value =
        serde_json::from_slice(&bad_json_out.stdout).expect("parse self_ix check json");
    assert_eq!(bad_json["printable"], json!(false));
    assert_eq!(bad_json["checks"]["watertight"], json!("pass"));
    assert_eq!(bad_json["checks"]["self_intersections"], json!("fail"));
    let bad_issues = bad_json["issues"].as_array().expect("issues array");
    let si_issue = bad_issues
        .iter()
        .find(|iss| iss["check"] == json!("self_intersections"))
        .expect("self_intersections issue in CLI JSON");
    assert_eq!(si_issue["severity"], json!("Critical"));
    assert_eq!(
        si_issue["location_mm"]
            .as_array()
            .expect("location_mm array")
            .len(),
        3
    );
    assert!(
        !si_issue["affected_faces"]
            .as_array()
            .expect("affected_faces array")
            .is_empty()
    );
    let bad_hm_bytes = std::fs::read(&bad_hm).expect("read self_ix heatmap");
    assert_png_valid(&bad_hm_bytes);
    assert_ne!(bad_hm_bytes, clean_hm_bytes);

    // --- CLI: multi-part colliding scene isolates clearance from self_intersections ---
    let collide_out = run_cli(
        &[
            "check",
            collide_forma.to_str().expect("collide forma path"),
            "--printer",
            "bambu_x1c",
            "--material",
            "PLA",
            "--json",
        ],
        None,
    );
    assert_eq!(collide_out.status.code(), Some(3));
    let collide_json: Value =
        serde_json::from_slice(&collide_out.stdout).expect("parse collide json");
    assert_eq!(collide_json["printable"], json!(false));
    assert_eq!(collide_json["checks"]["clearance"], json!("fail"));
    assert_eq!(collide_json["checks"]["self_intersections"], json!("pass"));

    // --- MCP: tools/list + print_check clean vs self-intersecting with heatmap_out ---
    let mut child = Command::new(bin_path())
        .arg("--mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma-print --mcp");
    let mut stdin = child.stdin.take().expect("mcp stdin");
    let mut reader = BufReader::new(child.stdout.take().expect("mcp stdout"));

    let mut rpc = |req: &Value| -> Value {
        writeln!(stdin, "{req}").expect("write mcp req");
        stdin.flush().expect("flush mcp req");
        let mut line = String::new();
        reader.read_line(&mut line).expect("read mcp resp");
        serde_json::from_str(line.trim()).expect("parse mcp resp")
    };

    let list = rpc(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
    let tools = list["result"]["tools"].as_array().expect("tools array");
    let check_tool = tools
        .iter()
        .find(|t| t["name"] == json!("print_check"))
        .expect("print_check tool schema");
    let check_desc = check_tool["description"]
        .as_str()
        .expect("print_check description");
    assert!(
        check_desc.contains("10 DFM checks"),
        "expected '10 DFM checks' in print_check schema description, got: {check_desc}"
    );
    let compact_tools = serde_json::to_string(&list["result"]["tools"]).expect("compact tools");
    assert!(
        compact_tools.len() <= 1_600,
        "forma-print MCP tools schema grew beyond concise budget: {} bytes",
        compact_tools.len()
    );

    let mcp_clean = rpc(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "print_check",
            "arguments": {
                "input": clean_stl.to_str().expect("clean stl path"),
                "unit": "mm",
                "printer": "bambu_x1c",
                "material": "PLA"
            }
        }
    }));
    assert_eq!(mcp_clean["result"]["isError"], json!(false));
    let mcp_clean_rep: Value = serde_json::from_str(
        mcp_clean["result"]["content"][0]["text"]
            .as_str()
            .expect("mcp clean text"),
    )
    .expect("parse mcp clean report");
    assert_eq!(mcp_clean_rep["printable"], json!(true));
    assert_eq!(mcp_clean_rep["checks"]["self_intersections"], json!("pass"));
    assert_eq!(
        mcp_clean_rep["checks"].as_object().expect("checks map").len(),
        10
    );

    let mcp_hm = dir.join("mcp_self_ix_hm.png");
    let mcp_bad = rpc(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "print_check",
            "arguments": {
                "input": self_ix_stl.to_str().expect("self_ix stl path"),
                "unit": "mm",
                "printer": "bambu_x1c",
                "material": "PLA",
                "heatmap_out": mcp_hm.to_str().expect("mcp hm path")
            }
        }
    }));
    assert_eq!(mcp_bad["result"]["isError"], json!(false));
    let mcp_bad_rep: Value = serde_json::from_str(
        mcp_bad["result"]["content"][0]["text"]
            .as_str()
            .expect("mcp bad text"),
    )
    .expect("parse mcp bad report");
    assert_eq!(mcp_bad_rep["printable"], json!(false));
    assert_eq!(mcp_bad_rep["checks"]["watertight"], json!("pass"));
    assert_eq!(mcp_bad_rep["checks"]["self_intersections"], json!("fail"));
    let mcp_si_issue = mcp_bad_rep["issues"]
        .as_array()
        .expect("mcp issues")
        .iter()
        .find(|iss| iss["check"] == json!("self_intersections"))
        .expect("self_intersections issue in MCP print_check");
    assert_eq!(mcp_si_issue["severity"], json!("Critical"));
    assert_eq!(
        mcp_si_issue["location_mm"]
            .as_array()
            .expect("mcp location_mm")
            .len(),
        3
    );
    assert!(
        !mcp_si_issue["affected_faces"]
            .as_array()
            .expect("mcp affected_faces")
            .is_empty()
    );
    assert_png_valid(&std::fs::read(&mcp_hm).expect("read mcp heatmap"));

    drop(stdin);
    assert!(child.wait().expect("wait mcp child").success());
}

#[test]
fn test_cli_orient_emits_print_handoff_v1_manifest() {
    let dir = TempDirGuard::new("cli_orient_handoff");
    let t_forma = dir.join("upside_down_t.forma");
    std::fs::write(
        &t_forma,
        "p = box(0.012, 0.030, 0.030, z0=0) | add(box(0.060, 0.060, 0.008, z0=0.028))",
    )
    .expect("write input .forma");

    // Same-directory mesh & manifest (--json)
    let out_stl = dir.join("oriented.stl");
    let manifest_path = dir.join("handoff.json");
    let res = run_cli(
        &[
            "orient",
            t_forma.to_str().expect("utf8 input"),
            "--printer",
            "bambu_x1c",
            "--material",
            "PETG",
            "--out",
            out_stl.to_str().expect("utf8 out"),
            "--handoff",
            manifest_path.to_str().expect("utf8 handoff"),
            "--json",
        ],
        None,
    );
    assert_eq!(
        res.status.code(),
        Some(0),
        "orient --handoff failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let cli_json: Value = serde_json::from_slice(&res.stdout).expect("orient json");
    assert_eq!(
        cli_json["handoff_path"],
        json!(manifest_path.to_str().expect("utf8 handoff"))
    );
    assert!(out_stl.is_file(), "oriented mesh must exist");
    assert!(manifest_path.is_file(), "handoff manifest must exist");

    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(&manifest_path).expect("read handoff manifest"),
    )
    .expect("valid manifest json");
    assert_eq!(manifest["schema"], json!("forma.print-handoff.v1"));
    assert_eq!(manifest["units"], json!("mm"));
    assert_eq!(manifest["mesh_path"], json!("oriented.stl"));
    assert_eq!(manifest["print_axis"], json!("z"));
    assert_eq!(manifest["printer_id"], json!("bambu_x1c"));
    assert_eq!(manifest["material_id"], json!("PETG"));

    // Rotation metadata matches winning OrientCandidate and quaternion reconstructs matrix
    let rot = &manifest["rotation"];
    assert_eq!(rot["rotated_from_input"], json!(true));
    assert!(rot["source"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(rot["down_direction"], cli_json["best"]["down_direction"]);
    assert_eq!(rot["z_yaw_deg"], cli_json["best"]["z_yaw_deg"]);
    assert_eq!(rot["euler_xyz_deg"], cli_json["best"]["rotation_deg"]);

    let q_arr = rot["quaternion_xyzw"]
        .as_array()
        .expect("quaternion_xyzw array");
    assert_eq!(q_arr.len(), 4);
    let q = [
        q_arr[0].as_f64().expect("qx"),
        q_arr[1].as_f64().expect("qy"),
        q_arr[2].as_f64().expect("qz"),
        q_arr[3].as_f64().expect("qw"),
    ];
    let q_norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    assert!((q_norm - 1.0).abs() < 1e-9, "unit quaternion norm={q_norm}");
    assert!(q[3] >= 0.0, "canonical quaternion hemisphere w >= 0");

    let mat_from_q = forma_core::instancing::quat_to_mat3(q);
    let mat_rows = rot["matrix"].as_array().expect("rotation matrix");
    assert_eq!(mat_rows.len(), 3);
    for (r, row) in mat_rows.iter().enumerate() {
        let cols = row.as_array().expect("matrix row");
        assert_eq!(cols.len(), 3);
        for (c, val) in cols.iter().enumerate() {
            let v = val.as_f64().expect("matrix entry");
            assert!(
                (v - mat_from_q[r][c]).abs() < 1e-9,
                "matrix[{r}][{c}]={v} disagrees with quat_to_mat3={}",
                mat_from_q[r][c]
            );
        }
    }

    // Printability summary matches report and resolved oriented mesh on disk
    let pr = &manifest["printability"];
    assert_eq!(pr["printable"], json!(true));
    let oh_pct = pr["overhang_area_pct"].as_f64().expect("overhang_area_pct");
    assert!((0.0..=100.0).contains(&oh_pct));
    assert_eq!(pr["floating_islands"], json!(0));

    let resolved_mesh = manifest_path
        .parent()
        .expect("manifest parent")
        .join(manifest["mesh_path"].as_str().expect("mesh_path"));
    let loaded = forma_core::import::import_mesh(&resolved_mesh).expect("import oriented STL");
    let bb = loaded.aabb();
    let sz = bb.size();
    for (axis, (bmin, bmax, bsz)) in [
        (bb.min.x, bb.max.x, sz.x),
        (bb.min.y, bb.max.y, sz.y),
        (bb.min.z, bb.max.z, sz.z),
    ]
    .into_iter()
    .enumerate()
    {
        let m_min = pr["bbox_min_mm"][axis].as_f64().expect("bbox_min_mm");
        let m_max = pr["bbox_max_mm"][axis].as_f64().expect("bbox_max_mm");
        let m_sz = pr["size_mm"][axis].as_f64().expect("size_mm");
        assert!((m_min - bmin).abs() < 1e-3, "bbox_min_mm[{axis}] mismatch");
        assert!((m_max - bmax).abs() < 1e-3, "bbox_max_mm[{axis}] mismatch");
        assert!((m_sz - bsz).abs() < 1e-3, "size_mm[{axis}] mismatch");
    }
    assert!(
        pr["bbox_min_mm"][2].as_f64().expect("z_min").abs() < 1e-6,
        "oriented mesh must rest on Z=0 build plate"
    );

    // Human-readable output + sibling subdirectory relative mesh_path + non-FDM material
    let meshes_dir = dir.join("meshes");
    let manifests_dir = dir.join("manifests");
    std::fs::create_dir_all(&meshes_dir).expect("mkdir meshes");
    std::fs::create_dir_all(&manifests_dir).expect("mkdir manifests");
    let sib_stl = meshes_dir.join("part.stl");
    let sib_manifest = manifests_dir.join("part.handoff.json");
    let human = run_cli(
        &[
            "orient",
            t_forma.to_str().expect("utf8 input"),
            "--material",
            "TPU",
            "--out",
            sib_stl.to_str().expect("utf8 sib out"),
            "--handoff",
            sib_manifest.to_str().expect("utf8 sib handoff"),
        ],
        None,
    );
    assert_eq!(
        human.status.code(),
        Some(0),
        "human orient --handoff failed: {}",
        String::from_utf8_lossy(&human.stderr)
    );
    let stdout_text = String::from_utf8_lossy(&human.stdout);
    assert!(
        stdout_text.contains(sib_manifest.to_str().expect("utf8 sib handoff")),
        "human output must report handoff path, got:\n{stdout_text}"
    );
    let sib_json: Value = serde_json::from_str(
        &std::fs::read_to_string(&sib_manifest).expect("read sibling manifest"),
    )
    .expect("valid sibling manifest");
    assert_eq!(sib_json["mesh_path"], json!("../meshes/part.stl"));
    assert_eq!(sib_json["material_id"], json!("TPU"));
    let resolved_sib = sib_manifest
        .parent()
        .expect("sib parent")
        .join(sib_json["mesh_path"].as_str().expect("sib mesh_path"));
    assert!(resolved_sib.is_file(), "relative sibling mesh_path must resolve");
}

#[test]
fn test_cli_orient_handoff_requires_out_and_prevents_dangling_manifest() {
    let dir = TempDirGuard::new("cli_orient_handoff_err");
    let box_forma = dir.join("box.forma");
    std::fs::write(&box_forma, "p = box(0.04, 0.03, 0.02, z0=0)").expect("write box.forma");

    // 1. --handoff without --out -> exit code 2 (usage error) and no file created
    let dangling = dir.join("dangling.json");
    let no_out = run_cli(
        &[
            "orient",
            box_forma.to_str().expect("utf8 input"),
            "--handoff",
            dangling.to_str().expect("utf8 handoff"),
        ],
        None,
    );
    assert_eq!(no_out.status.code(), Some(2));
    let no_out_err = String::from_utf8_lossy(&no_out.stderr);
    assert!(
        no_out_err.contains("--out") && no_out_err.contains("--handoff"),
        "expected actionable usage error mentioning --handoff and --out, got: {no_out_err}"
    );
    assert!(
        !dangling.exists(),
        "handoff manifest must not be created when --out is omitted"
    );

    // 2. Empty --handoff="" -> exit code 2
    let empty_handoff = run_cli(
        &[
            "orient",
            box_forma.to_str().expect("utf8 input"),
            "--out",
            dir.join("ok.stl").to_str().expect("utf8 out"),
            "--handoff=",
        ],
        None,
    );
    assert_eq!(empty_handoff.status.code(), Some(2));

    // 3. Same path for --out and --handoff -> exit code 2 and no corrupted file
    let same_path = dir.join("same.stl");
    let same_res = run_cli(
        &[
            "orient",
            box_forma.to_str().expect("utf8 input"),
            "--out",
            same_path.to_str().expect("utf8 same"),
            "--handoff",
            same_path.to_str().expect("utf8 same"),
        ],
        None,
    );
    assert_eq!(same_res.status.code(), Some(2));
    assert!(!same_path.exists());

    // 4. Failed --out export (unsupported extension) -> exit code 1 and no dangling manifest
    let bad_out = dir.join("bad.xyz");
    let bad_manifest = dir.join("should_not_exist.json");
    let bad_res = run_cli(
        &[
            "orient",
            box_forma.to_str().expect("utf8 input"),
            "--out",
            bad_out.to_str().expect("utf8 bad_out"),
            "--handoff",
            bad_manifest.to_str().expect("utf8 bad_manifest"),
        ],
        None,
    );
    assert_eq!(bad_res.status.code(), Some(1));
    assert!(!bad_out.exists());
    assert!(
        !bad_manifest.exists(),
        "handoff manifest must not be written if --out export fails"
    );

    // 5. --help documents --handoff on orient
    let help = run_cli(&["--help"], None);
    assert_eq!(help.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&help.stdout).contains("--handoff"),
        "forma-print --help should document --handoff"
    );
}

#[test]
fn test_mcp_print_prep_handoff_manifest_and_guards() {
    let dir = TempDirGuard::new("mcp_prep_handoff");
    let t_forma = dir.join("upside_down_t.forma");
    std::fs::write(
        &t_forma,
        "p = box(0.012, 0.030, 0.030, z0=0) | add(box(0.060, 0.060, 0.008, z0=0.028))",
    )
    .expect("write t_forma");

    let mut child = Command::new(bin_path())
        .arg("--mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma-print --mcp");

    let mut stdin = child.stdin.take().expect("mcp stdin");
    let mut reader = BufReader::new(child.stdout.take().expect("mcp stdout"));

    let mut send = |req: &Value| -> Value {
        writeln!(stdin, "{req}").expect("write mcp req");
        stdin.flush().expect("flush mcp req");
        let mut line = String::new();
        reader.read_line(&mut line).expect("read mcp resp");
        serde_json::from_str(line.trim()).expect("parse mcp json")
    };

    // 1. tools/list advertises handoff_out on print_prep and keeps schema compact
    let list = send(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list"
    }));
    let tools = list["result"]["tools"].as_array().expect("tools array");
    let compact_bytes = serde_json::to_string(tools)
        .expect("serialize tools")
        .len();
    assert!(
        compact_bytes <= 1_550,
        "forma-print MCP tools schema grew too large: {compact_bytes} bytes"
    );
    let prep_tool = tools
        .iter()
        .find(|t| t["name"] == "print_prep")
        .expect("print_prep tool");
    assert_eq!(
        prep_tool["inputSchema"]["properties"]["handoff_out"]["type"],
        json!("string")
    );

    // 2. Happy path: print_prep with out + handoff_out matches CLI schema verbatim
    let mcp_stl = dir.join("oriented.stl");
    let mcp_manifest = dir.join("handoff.json");
    let resp = send(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "print_prep",
            "arguments": {
                "input": t_forma.to_str().expect("utf8 input"),
                "printer": "bambu_x1c",
                "material": "PA_CF",
                "out": mcp_stl.to_str().expect("utf8 stl"),
                "handoff_out": mcp_manifest.to_str().expect("utf8 manifest")
            }
        }
    }));
    assert_eq!(
        resp["result"]["isError"],
        json!(false),
        "print_prep with handoff_out failed: {resp}"
    );
    let body: Value = serde_json::from_str(
        resp["result"]["content"][0]["text"]
            .as_str()
            .expect("mcp text"),
    )
    .expect("parse mcp body");
    assert_eq!(
        body["out"],
        json!(mcp_stl.to_str().expect("utf8 stl"))
    );
    assert_eq!(
        body["handoff_out"],
        json!(mcp_manifest.to_str().expect("utf8 manifest"))
    );
    assert!(mcp_stl.is_file());
    assert!(mcp_manifest.is_file());

    let mcp_doc: Value = serde_json::from_str(
        &std::fs::read_to_string(&mcp_manifest).expect("read mcp manifest"),
    )
    .expect("parse mcp manifest");

    // Run CLI on identical inputs in a sibling folder and assert identical handoff JSON
    let cli_dir = dir.join("cli_cmp");
    std::fs::create_dir_all(&cli_dir).expect("mkdir cli_cmp");
    let cli_stl = cli_dir.join("oriented.stl");
    let cli_manifest = cli_dir.join("handoff.json");
    let cli_out = run_cli(
        &[
            "orient",
            t_forma.to_str().expect("utf8 input"),
            "--printer",
            "bambu_x1c",
            "--material",
            "PA_CF",
            "--out",
            cli_stl.to_str().expect("utf8 cli stl"),
            "--handoff",
            cli_manifest.to_str().expect("utf8 cli manifest"),
        ],
        None,
    );
    assert_eq!(cli_out.status.code(), Some(0));
    let cli_doc: Value = serde_json::from_str(
        &std::fs::read_to_string(&cli_manifest).expect("read cli manifest"),
    )
    .expect("parse cli manifest");
    assert_eq!(
        mcp_doc, cli_doc,
        "MCP print_prep and CLI orient must emit identical forma.print-handoff.v1 JSON"
    );
    assert_eq!(mcp_doc["schema"], json!("forma.print-handoff.v1"));
    assert_eq!(mcp_doc["units"], json!("mm"));
    assert_eq!(mcp_doc["mesh_path"], json!("oriented.stl"));
    assert_eq!(mcp_doc["print_axis"], json!("z"));
    assert_eq!(mcp_doc["printer_id"], json!("bambu_x1c"));
    assert_eq!(mcp_doc["material_id"], json!("PA_CF"));

    // 3. Error: handoff_out without out -> isError: true and no file written
    let dangling = dir.join("mcp_dangling.json");
    let err_no_out = send(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "print_prep",
            "arguments": {
                "input": "p = box(0.04, 0.03, 0.02, z0=0)",
                "handoff_out": dangling.to_str().expect("utf8 dangling")
            }
        }
    }));
    assert_eq!(err_no_out["result"]["isError"], json!(true));
    let err_text = err_no_out["result"]["content"][0]["text"]
        .as_str()
        .expect("err text");
    assert!(
        err_text.contains("handoff_out") && err_text.contains("out"),
        "expected actionable error mentioning handoff_out and out, got: {err_text}"
    );
    assert!(
        !dangling.exists(),
        "MCP print_prep must not create a dangling manifest without out"
    );

    // 4. Error: same path for out and handoff_out -> isError: true and no file written
    let same = dir.join("same_mcp.stl");
    let err_same = send(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "print_prep",
            "arguments": {
                "input": "p = box(0.04, 0.03, 0.02, z0=0)",
                "out": same.to_str().expect("utf8 same"),
                "handoff_out": same.to_str().expect("utf8 same")
            }
        }
    }));
    assert_eq!(err_same["result"]["isError"], json!(true));
    assert!(!same.exists());

    // 5. Error: unsupported out extension -> isError: true and no dangling manifest
    let bad_out = dir.join("bad_mcp.xyz");
    let bad_manifest = dir.join("bad_mcp.json");
    let err_bad_ext = send(&json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "print_prep",
            "arguments": {
                "input": "p = box(0.04, 0.03, 0.02, z0=0)",
                "out": bad_out.to_str().expect("utf8 bad_out"),
                "handoff_out": bad_manifest.to_str().expect("utf8 bad_manifest")
            }
        }
    }));
    assert_eq!(err_bad_ext["result"]["isError"], json!(true));
    assert!(!bad_out.exists());
    assert!(!bad_manifest.exists());

    drop(stdin);
    let status = child.wait().expect("wait mcp child");
    assert!(status.success());
}

#[test]
fn test_cli_orient_handoff_identity_unprintable_and_material_canonicalization() {
    let dir = TempDirGuard::new("cli_orient_handoff_edges");

    // 1. Already-flat box + lowercase hyphenated material alias ("pa-cf" -> "PA_CF")
    let flat_stl = dir.join("flat.stl");
    let flat_manifest = dir.join("flat.handoff.json");
    let flat_res = run_cli(
        &[
            "orient",
            "-",
            "--material",
            "pa-cf",
            "--out",
            flat_stl.to_str().expect("utf8 flat stl"),
            "--handoff",
            flat_manifest.to_str().expect("utf8 flat manifest"),
        ],
        Some(b"p = box(0.04, 0.03, 0.02, z0=0)\n"),
    );
    assert_eq!(flat_res.status.code(), Some(0));
    let flat_doc: Value = serde_json::from_str(
        &std::fs::read_to_string(&flat_manifest).expect("read flat manifest"),
    )
    .expect("parse flat manifest");
    assert_eq!(flat_doc["material_id"], json!("PA_CF"));
    assert_eq!(flat_doc["rotation"]["rotated_from_input"], json!(false));
    assert_eq!(
        flat_doc["rotation"]["quaternion_xyzw"],
        json!([0.0, 0.0, 0.0, 1.0])
    );
    assert_eq!(flat_doc["printability"]["printable"], json!(true));
    assert_eq!(flat_doc["printability"]["overhang_area_pct"], json!(0.0));
    assert_eq!(flat_doc["printability"]["floating_islands"], json!(0));

    // 2. Oversized part remains unprintable -> still writes valid manifest with printable=false
    let big_stl = dir.join("oversized.stl");
    let big_manifest = dir.join("oversized.handoff.json");
    let big_res = run_cli(
        &[
            "orient",
            "-",
            "--printer",
            "bambu_a1_mini",
            "--out",
            big_stl.to_str().expect("utf8 big stl"),
            "--handoff",
            big_manifest.to_str().expect("utf8 big manifest"),
        ],
        Some(b"p = box(0.300, 0.300, 0.040, z0=0)\n"),
    );
    assert_eq!(big_res.status.code(), Some(0));
    let big_doc: Value = serde_json::from_str(
        &std::fs::read_to_string(&big_manifest).expect("read big manifest"),
    )
    .expect("parse big manifest");
    assert_eq!(big_doc["schema"], json!("forma.print-handoff.v1"));
    assert_eq!(big_doc["printer_id"], json!("bambu_a1_mini"));
    assert_eq!(big_doc["printability"]["printable"], json!(false));
    assert!(big_stl.is_file());
}
