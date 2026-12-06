use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

/// Embed a filesystem path verbatim as a raw `Forma-Pipe` string literal (ADR-0002).
/// Never use Rust `{:?}` formatting, which doubles Windows backslashes.
fn pipe_load_script(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let quote = if raw.contains('"') { '\'' } else { '"' };
    format!("a = load({quote}{raw}{quote})\n")
}

fn run_eval(args: &[&str], script: &str) -> std::process::Output {
    let bin = env!("CARGO_BIN_EXE_forma");
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma");
    child
        .stdin
        .as_mut()
        .expect("stdin piped")
        .write_all(script.as_bytes())
        .expect("write script to stdin");
    child.wait_with_output().expect("wait for forma")
}

#[test]
fn pipe_load_script_embeds_raw_windows_paths_without_escaping() {
    assert_eq!(
        pipe_load_script(Path::new(r"C:\temp\project\inside.obj")),
        "a = load(\"C:\\temp\\project\\inside.obj\")\n"
    );
    assert_eq!(
        pipe_load_script(Path::new(r#"C:\temp\"quoted"\inside.obj"#)),
        "a = load('C:\\temp\\\"quoted\"\\inside.obj')\n"
    );
}

#[test]
fn cli_no_fs_and_allow_import_dir_guard_load() {
    let tmp = std::env::temp_dir().join(format!("forma_cli_fs_guard_{}", std::process::id()));
    let proj = tmp.join("project");
    let elsewhere = tmp.join("elsewhere");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&proj).expect("create project dir");
    std::fs::create_dir_all(&elsewhere).expect("create elsewhere dir");

    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
    let inside_obj = proj.join("inside.obj");
    let outside_obj = elsewhere.join("outside.obj");
    std::fs::write(&inside_obj, obj).expect("write inside.obj");
    std::fs::write(&outside_obj, obj).expect("write outside.obj");

    // 1. --no-fs blocks all filesystem imports and preserves raw paths in diagnostics
    let script_inside = pipe_load_script(&inside_obj);
    let out_no_fs = run_eval(&["eval", "--strict", "--no-fs", "-"], &script_inside);
    assert!(!out_no_fs.status.success(), "--no-fs must fail load()");
    let err_no_fs = String::from_utf8_lossy(&out_no_fs.stderr);
    assert!(
        err_no_fs.contains("filesystem import disabled"),
        "expected disabled message, got: {err_no_fs}"
    );
    assert!(
        err_no_fs.contains(inside_obj.to_string_lossy().as_ref()),
        "expected raw inside path in error, got: {err_no_fs}"
    );

    // 1b. Raw Windows backslash paths stay verbatim through CLI stdin -> Forma-Pipe
    let out_win_raw = run_eval(
        &["eval", "--strict", "--no-fs", "-"],
        "a = load(\"C:\\temp\\part.obj\")\r\n",
    );
    assert!(!out_win_raw.status.success(), "--no-fs must fail raw Windows load()");
    let err_win_raw = String::from_utf8_lossy(&out_win_raw.stderr);
    assert!(
        err_win_raw.contains("filesystem import disabled")
            && err_win_raw.contains(r"C:\temp\part.obj"),
        "expected verbatim Windows path in --no-fs diagnostic, got: {err_win_raw}"
    );

    // 2. --allow-import-dir allows files inside the root directory (raw OS path,
    //    forward-slash form, and CRLF line-continued pipeline)
    let allow_str = proj.to_string_lossy().to_string();
    let out_inside = run_eval(
        &["eval", "--strict", "--allow-import-dir", &allow_str, "-"],
        &script_inside,
    );
    assert!(
        out_inside.status.success(),
        "inside import should succeed: {}",
        String::from_utf8_lossy(&out_inside.stderr)
    );

    let forward_slash_path = inside_obj.to_string_lossy().replace('\\', "/");
    let script_forward = format!("a = load(\"{forward_slash_path}\") \\\r\n  | move(1, 0, 0)\r\n");
    let out_forward = run_eval(
        &["eval", "--strict", "--allow-import-dir", &allow_str, "-"],
        &script_forward,
    );
    assert!(
        out_forward.status.success(),
        "forward-slash CRLF import should succeed: {}",
        String::from_utf8_lossy(&out_forward.stderr)
    );

    // 3. --allow-import-dir blocks paths outside the root directory
    let script_outside = pipe_load_script(&outside_obj);
    let out_outside = run_eval(
        &["eval", "--strict", "--allow-import-dir", &allow_str, "-"],
        &script_outside,
    );
    assert!(!out_outside.status.success(), "escaping import must fail");
    let err_outside = String::from_utf8_lossy(&out_outside.stderr);
    assert!(
        err_outside.contains("escapes allowed directory"),
        "expected escape message, got: {err_outside}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cli_spec_gbnf_outputs_embedded_raw_string_grammar() {
    let bin = env!("CARGO_BIN_EXE_forma");
    let out = Command::new(bin)
        .args(["spec", "--gbnf"])
        .output()
        .expect("run forma spec --gbnf");
    assert!(
        out.status.success(),
        "forma spec --gbnf failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        stdout.trim_end_matches(['\r', '\n']),
        forma_lang::SPEC_PIPE_GBNF.trim_end_matches(['\r', '\n']),
        "CLI spec --gbnf output must match forma_lang::SPEC_PIPE_GBNF"
    );
    assert!(
        stdout.contains("string     ::= \"\\\"\" [^\"\\r\\n]* \"\\\"\" | \"'\" [^'\\r\\n]* \"'\""),
        "CLI spec --gbnf must emit raw-string GBNF rule, got:\n{stdout}"
    );
}
