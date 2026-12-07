use forma_cfd::toml_lite::{from_toml_str, parse_toml};
use forma_cfd::CfdError;
use serde::Deserialize;
use serde_json::json;

#[test]
fn parses_tables_arrays_of_tables_multiline_strings_and_inline_tables() {
    let input = r#"
# Top-level metadata
name = "poiseuille_pipe"
unit = 'mm'

[geometry]
script = '''
pipe = cyl(0.05, 1.0, segs=32, axis="x")
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''

[fluid]
density = 998.2
viscosity = 1.002e-3
"thermal.note" = "line1\nline2\t\"quoted\"\\"
description = """
hello \
   world"""

[mesh]
max_cells = 200_000
divisions = [
    20, # axial
    10, # y
    10, # z
]

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.05, 0.0, 0.0]

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[hooks]]
name = "parabolic_inlet"
baseline = "2 * u_mean * (1 - (r / R)^2)"
params = { u_mean = 0.05, R = 0.05 }

[hooks.variant_params]
u_mean = 0.08
R = 0.05

[flags]
enabled = true
disabled = false
hex_val = 0x10
oct_val = 0o10
bin_val = 0b1010
signed_neg = -42
signed_pos = +7
nested.dotted.key = 3.5
"#;

    let val = parse_toml(input).expect("valid TOML must parse");
    assert_eq!(val["name"], json!("poiseuille_pipe"));
    assert_eq!(val["unit"], json!("mm"));
    assert_eq!(
        val["geometry"]["script"],
        json!(
            "pipe = cyl(0.05, 1.0, segs=32, axis=\"x\")\n  | tag(\"inlet\", faces=\"min_x\")\n  | tag(\"outlet\", faces=\"max_x\")\n"
        )
    );
    assert_eq!(val["fluid"]["density"], json!(998.2));
    assert_eq!(val["fluid"]["viscosity"], json!(1.002e-3));
    assert_eq!(
        val["fluid"]["thermal.note"],
        json!("line1\nline2\t\"quoted\"\\")
    );
    assert_eq!(val["fluid"]["description"], json!("hello world"));
    assert_eq!(val["mesh"]["max_cells"], json!(200_000));
    assert_eq!(val["mesh"]["divisions"], json!([20, 10, 10]));

    let patches = val["patches"].as_array().expect("patches array");
    assert_eq!(patches.len(), 2);
    assert_eq!(patches[0]["name"], json!("inlet"));
    assert_eq!(patches[0]["velocity"], json!([0.05, 0.0, 0.0]));
    assert_eq!(patches[1]["name"], json!("outlet"));
    assert_eq!(patches[1]["pressure"], json!(0.0));

    let hooks = val["hooks"].as_array().expect("hooks array");
    assert_eq!(hooks.len(), 1);
    assert_eq!(hooks[0]["params"]["u_mean"], json!(0.05));
    assert_eq!(hooks[0]["variant_params"]["u_mean"], json!(0.08));

    assert_eq!(val["flags"]["enabled"], json!(true));
    assert_eq!(val["flags"]["disabled"], json!(false));
    assert_eq!(val["flags"]["hex_val"], json!(16));
    assert_eq!(val["flags"]["oct_val"], json!(8));
    assert_eq!(val["flags"]["bin_val"], json!(10));
    assert_eq!(val["flags"]["signed_neg"], json!(-42));
    assert_eq!(val["flags"]["signed_pos"], json!(7));
    assert_eq!(val["flags"]["nested"]["dotted"]["key"], json!(3.5));
}

#[derive(Debug, Deserialize, PartialEq)]
struct MiniCfg {
    title: String,
    count: usize,
    ratio: f64,
}

#[test]
fn deserializes_struct_directly_via_from_toml_str() {
    let cfg: MiniCfg = from_toml_str("title = \"demo\"\ncount = 4\nratio = 2\n")
        .expect("deserialize struct from toml");
    assert_eq!(
        cfg,
        MiniCfg {
            title: "demo".into(),
            count: 4,
            ratio: 2.0,
        }
    );
}

#[test]
fn rejects_duplicate_keys_unterminated_tokens_and_invalid_values() {
    let cases = [
        ("duplicate key", "a = 1\na = 2\n"),
        ("duplicate table", "[a]\nx = 1\n[a]\ny = 2\n"),
        ("unterminated string", "a = \"hello\n"),
        ("unterminated array", "a = [1, 2\n"),
        ("unterminated inline table", "a = { x = 1\n"),
        ("non-finite float", "a = nan\n"),
        ("inf float", "a = inf\n"),
        ("trailing garbage", "a = 1 2\n"),
        ("missing equals", "a 1\n"),
        ("table conflicts with scalar", "a = 1\n[a]\nb = 2\n"),
        ("array table conflicts with table", "[a]\nx = 1\n[[a]]\ny = 2\n"),
    ];
    for (label, bad) in cases {
        let err = parse_toml(bad).expect_err(&format!("case '{label}' must fail"));
        assert!(
            matches!(err, CfdError::TomlParse { .. }),
            "case '{label}' expected TomlParse, got {err:?}"
        );
    }
}
