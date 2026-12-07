//! forma-cfd: CLI binary for the Forma CFD Optional Addon.

use forma_cfd::{bind_case_geometry, CaseSpec};
use std::path::{Path, PathBuf};
use std::process;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "forma-cfd {VERSION} — pure-Rust CFD Optional Addon for Forma\n\
         \n\
         USAGE:\n\
           forma-cfd inspect <case.(toml|json)> [--stl <out.stl>] [--json]\n\
           forma-cfd --version | -V | version\n\
           forma-cfd --help | -h | help"
    );
}

fn run_inspect(args: &[String]) -> i32 {
    let mut case_path: Option<PathBuf> = None;
    let mut stl_out: Option<PathBuf> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--stl" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --stl requires an output path");
                    return 2;
                }
                stl_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            flag if flag.starts_with('-') => {
                eprintln!("ERR: unknown flag '{flag}' for `forma-cfd inspect`");
                return 2;
            }
            pos => {
                if case_path.is_some() {
                    eprintln!("ERR: unexpected extra argument '{pos}' for `forma-cfd inspect`");
                    return 2;
                }
                case_path = Some(PathBuf::from(pos));
                i += 1;
            }
        }
    }

    let Some(path) = case_path else {
        eprintln!("ERR: `forma-cfd inspect` requires <case.(toml|json)>");
        return 2;
    };

    let spec = match CaseSpec::from_file(&path) {
        Ok(s) => s,
        Err(e) => {
            emit_err(&e.to_string(), as_json);
            return 1;
        }
    };

    let base_dir: Option<&Path> = path.parent().filter(|p| !p.as_os_str().is_empty());
    let bound = match bind_case_geometry(&spec, base_dir) {
        Ok(b) => b,
        Err(e) => {
            emit_err(&e.to_string(), as_json);
            return 1;
        }
    };

    if let Some(ref stl_path) = stl_out {
        if let Err(e) = bound.export_tagged_stl(stl_path) {
            emit_err(&e.to_string(), as_json);
            return 1;
        }
    }

    let summary = bound.summary();
    if as_json {
        match serde_json::to_string_pretty(&serde_json::json!({
            "ok": true,
            "case_name": spec.name,
            "thermal_active": spec.thermal_active(),
            "has_variant": spec.has_variant(),
            "hooks": spec.hooks.len(),
            "charts": spec.charts.len(),
            "stl_out": stl_out.as_ref().map(|p| p.display().to_string()),
            "binding": summary,
        })) {
            Ok(text) => println!("{text}"),
            Err(e) => {
                eprintln!("ERR: JSON serialization failed: {e}");
                return 1;
            }
        }
    } else {
        println!(
            "OK case={} unit={} V={} F={} vol={:.6}m3 area={:.6}m2 patches={} fallback_wall={:.1}%",
            spec.name,
            summary.source_unit.symbol(),
            summary.vertex_count,
            summary.face_count,
            summary.volume_m3,
            summary.total_surface_area_m2,
            summary.patches.len(),
            summary.untagged_fallback_area_fraction * 100.0
        );
        for p in &summary.patches {
            println!(
                "  - {} ({:?}) faces={} area={:.6}m2 ({:.1}%){}",
                p.name,
                p.kind,
                p.face_count,
                p.area_m2,
                p.area_fraction * 100.0,
                if p.is_default_fallback {
                    " [default-wall]"
                } else {
                    ""
                }
            );
        }
        if let Some(ref stl_path) = stl_out {
            println!("  stl: {}", stl_path.display());
        }
    }
    0
}

fn emit_err(msg: &str, as_json: bool) {
    if as_json {
        println!("{}", serde_json::json!({ "ok": false, "error": msg }));
    } else {
        eprintln!("ERR: {msg}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return;
    }
    let code = match args[0].as_str() {
        "-V" | "--version" | "version" => {
            println!("forma-cfd {VERSION}");
            0
        }
        "inspect" => run_inspect(&args[1..]),
        other => {
            eprintln!("ERR: unknown subcommand '{other}'. Run `forma-cfd --help`.");
            2
        }
    };
    if code != 0 {
        process::exit(code);
    }
}
