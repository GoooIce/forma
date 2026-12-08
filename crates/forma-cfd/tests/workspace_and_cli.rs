use forma_cfd::toml_lite::parse_toml;
use std::path::PathBuf;
use std::process::Command;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn forma_cfd_is_isolated_from_default_members_and_core_crate_dependencies() {
    let root = workspace_root();
    let root_toml =
        std::fs::read_to_string(root.join("Cargo.toml")).expect("read root Cargo.toml");
    let parsed = parse_toml(&root_toml).expect("parse root Cargo.toml");

    let members: Vec<&str> = parsed["workspace"]["members"]
        .as_array()
        .expect("workspace.members array")
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    let default_members: Vec<&str> = parsed["workspace"]["default-members"]
        .as_array()
        .expect("workspace.default-members array")
        .iter()
        .filter_map(|v| v.as_str())
        .collect();

    assert!(
        members.contains(&"crates/forma-cfd"),
        "crates/forma-cfd must be registered in workspace.members"
    );
    assert!(
        !default_members.contains(&"crates/forma-cfd"),
        "crates/forma-cfd MUST remain excluded from workspace.default-members"
    );

    for core_crate in ["forma-core", "forma-lang", "forma-cli", "forma-mcp", "forma-wasm"] {
        let manifest = std::fs::read_to_string(root.join("crates").join(core_crate).join("Cargo.toml"))
            .expect("read core crate Cargo.toml");
        assert!(
            !manifest.contains("forma-cfd"),
            "core crate '{core_crate}' must not depend on forma-cfd"
        );
    }
}

#[test]
fn forma_cfd_cli_inspect_binds_patches_and_exports_multi_solid_stl() {
    let dir = std::env::temp_dir().join(format!("forma_cfd_cli_inspect_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tmp dir");

    let case_path = dir.join("pipe.toml");
    let stl_path = dir.join("pipe_tagged.stl");
    let case_toml = r#"
name = "cli_pipe"

[geometry]
script = '''
duct = cyl(0.05, 1.0, segs=16, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
density = 998.2
viscosity = 1.002e-3

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.05, 0.0, 0.0]

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0
"#;
    std::fs::write(&case_path, case_toml).expect("write case.toml");

    let bin = env!("CARGO_BIN_EXE_forma-cfd");
    let out = Command::new(bin)
        .args([
            "inspect",
            case_path.to_str().expect("utf8 path"),
            "--stl",
            stl_path.to_str().expect("utf8 path"),
            "--json",
        ])
        .output()
        .expect("run forma-cfd inspect");

    assert!(
        out.status.success(),
        "forma-cfd inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("valid JSON output from forma-cfd inspect");
    assert_eq!(json["ok"], serde_json::json!(true));
    assert_eq!(json["case_name"], serde_json::json!("cli_pipe"));
    assert_eq!(
        json["binding"]["patches"]
            .as_array()
            .expect("patches array")
            .len(),
        3
    );

    let stl = std::fs::read_to_string(&stl_path).expect("read exported STL");
    assert!(stl.contains("solid inlet"));
    assert!(stl.contains("solid outlet"));
    assert!(stl.contains("solid wall"));

    let _ = std::fs::remove_dir_all(&dir);
}
