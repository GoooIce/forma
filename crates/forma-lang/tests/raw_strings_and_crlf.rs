use forma_core::{MeshInvariants, Scene};
use forma_lang::{eval_script, Dialect, SPEC_PIPE_GBNF};
use std::path::Path;

fn eval_strict(script: &str) -> Scene {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script(&mut scene, Dialect::Pipe, script)
        .unwrap_or_else(|err| panic!("expected script to succeed:\n{script}\nerr: {err}"));
    assert!(obs.ok, "expected ok observation, got: {}", obs.text);
    scene
}

#[test]
fn crlf_line_continuations_parse_identically_to_lf() {
    let lf_script = "\
w = 2 + \\\n\
  2\n\
flange = box(\\\n\
  w, 2, 0.4) \\\n\
  | cut(cyl(0.5, 1))\n\
  # offset with a comment before piped op\n\
  | move(1, 0, 0)\n";
    let crlf_script = lf_script.replace('\n', "\r\n");

    let s_lf = eval_strict(lf_script);
    let s_crlf = eval_strict(&crlf_script);

    let m_lf = s_lf.get_part("flange").expect("LF flange part");
    let m_crlf = s_crlf.get_part("flange").expect("CRLF flange part");

    let inv_lf = MeshInvariants::compute(m_lf);
    let inv_crlf = MeshInvariants::compute(m_crlf);
    assert!(inv_crlf.watertight && inv_crlf.non_manifold_edges == 0 && inv_crlf.boundary_edges == 0);
    assert_eq!(inv_lf.genus, inv_crlf.genus);
    assert!(
        (inv_lf.signed_volume - inv_crlf.signed_volume).abs() < 1e-9,
        "volume mismatch: lf={} crlf={}",
        inv_lf.signed_volume,
        inv_crlf.signed_volume
    );
    let bb_lf = m_lf.aabb();
    let bb_crlf = m_crlf.aabb();
    assert!((bb_lf.min - bb_crlf.min).len() < 1e-9);
    assert!((bb_lf.max - bb_crlf.max).len() < 1e-9);
}

#[test]
fn crlf_line_continuations_preserve_diagnostic_line_numbers() {
    let mut s = Scene::new();
    s.strict_manifold = true;

    let err_line2 = eval_script(&mut s, Dialect::Pipe, "a = box(1, 1, 1) \\\r\n  | bogus_op()\r\n")
        .expect_err("unknown pipe op on line 2 should fail");
    assert!(
        err_line2.contains("line 2:"),
        "expected line 2 diagnostic after CRLF continuation, got: {err_line2}"
    );

    let err_line4 = eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(1, 1, 1) \\\r\n  | move(1, 0, 0) \\\r\n  | scale(1, 1, 1)\r\nb = bogus_fn()\r\n",
    )
    .expect_err("unknown function on line 4 should fail");
    assert!(
        err_line4.contains("line 4:"),
        "expected line 4 diagnostic after two CRLF continuations, got: {err_line4}"
    );

    let err_syntax_line3 = eval_script(
        &mut s,
        Dialect::Pipe,
        "w = 1 + \\\r\n  2\r\np = box(w, @)\r\n",
    )
    .expect_err("syntax error on line 3 should fail");
    assert!(
        err_syntax_line3.contains("line 3:"),
        "expected line 3 syntax diagnostic after CRLF continuation, got: {err_syntax_line3}"
    );

    for invalid_backslash in ["a = 1 \\ \r\n", "a = 1 \\", "a = 1 \\\r"] {
        let err = eval_script(&mut s, Dialect::Pipe, invalid_backslash)
            .expect_err("stray backslash outside CRLF/LF continuation must fail");
        assert!(
            err.contains("line 1:"),
            "expected line 1 diagnostic for {invalid_backslash:?}, got: {err}"
        );
    }
}

#[test]
fn raw_string_literals_preserve_backslashes_verbatim_in_both_quote_styles() {
    let tetra_obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.allow_fs_import = false;

    // Register exact raw Windows-style keys (including \t, \n, \r, and leading \\).
    let dq_key = r"C:\temp\new\part.obj";
    let sq_key = r"C:\new\tab\part.obj";
    let unc_key = r"\\server\share\part.obj";
    s.insert_asset(dq_key, tetra_obj.to_vec());
    s.insert_asset(sq_key, tetra_obj.to_vec());
    s.insert_asset(unc_key, tetra_obj.to_vec());

    let script = concat!(
        "a = load(\"C:\\temp\\new\\part.obj\")\n",
        "b = load('C:\\new\\tab\\part.obj')\n",
        "c = load(\"\\\\server\\share\\part.obj\")\n",
        "p = box(1, 1, 1) | mat(\"C:\\temp\\finish\\\")\n",
        "q = box(1, 1, 1) | mat('C:\\new\\finish\\')\n",
        "r = box(1, 1, 1) | mat('part \"A\"\\raw')\n",
        "t = box(1, 1, 1) | mat(\"part 'B'\\raw\")\n",
    );
    let obs = eval_script(&mut s, Dialect::Pipe, script)
        .unwrap_or_else(|err| panic!("raw string script failed: {err}"));
    assert!(obs.ok, "{}", obs.text);

    for part in ["a", "b", "c"] {
        let inv = MeshInvariants::compute(s.get_part(part).expect("loaded part"));
        assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    }

    let mat_name = |part: &str| {
        s.get_part(part)
            .expect("material part")
            .materials
            .iter()
            .map(|m| m.name.as_str())
            .collect::<Vec<_>>()
    };
    assert!(mat_name("p").contains(&r"C:\temp\finish\"), "got {:?}", mat_name("p"));
    assert!(mat_name("q").contains(&r"C:\new\finish\"), "got {:?}", mat_name("q"));
    assert!(mat_name("r").contains(&r#"part "A"\raw"#), "got {:?}", mat_name("r"));
    assert!(mat_name("t").contains(&r#"part 'B'\raw"#), "got {:?}", mat_name("t"));

    // Unregistered Windows path in sandboxed mode reports the exact raw path verbatim.
    let err = eval_script(&mut s, Dialect::Pipe, r#"missing = load("C:\temp\part.obj")"#)
        .expect_err("unregistered path with fs import disabled must fail");
    assert!(
        err.contains(r"C:\temp\part.obj"),
        "expected raw Windows path in error without escape decoding, got: {err}"
    );
    assert!(
        !err.contains("C:\temp"),
        "backslash-t must never be decoded into a tab character: {err}"
    );
}

fn gbnf_rule_rhs<'a>(grammar: &'a str, rule: &str) -> &'a str {
    grammar
        .lines()
        .find_map(|line| {
            let (lhs, rhs) = line.split_once("::=")?;
            (lhs.trim() == rule).then_some(rhs.trim())
        })
        .unwrap_or_else(|| panic!("missing GBNF rule '{rule}'"))
}

fn parse_negated_char_class(expr: &str) -> Vec<char> {
    let start = expr
        .find("[^")
        .unwrap_or_else(|| panic!("expected negated char class '[^...]' in: {expr}"));
    let rest = &expr[start + 2..];
    let mut chars = rest.chars();
    let mut excluded = Vec::new();
    while let Some(c) = chars.next() {
        match c {
            ']' => return excluded,
            '\\' => {
                let esc = chars
                    .next()
                    .unwrap_or_else(|| panic!("dangling backslash in char class: {expr}"));
                let decoded = match esc {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    '\\' => '\\',
                    '"' => '"',
                    '\'' => '\'',
                    other => other,
                };
                excluded.push(decoded);
            }
            other => excluded.push(other),
        }
    }
    panic!("unterminated char class in: {expr}");
}

#[test]
fn gbnf_grammar_allows_raw_backslashes_in_strings_and_crlf_comments_and_newlines() {
    let repo_gbnf_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../grammar/forma_pipe.gbnf");
    let repo_gbnf = std::fs::read_to_string(&repo_gbnf_path).expect("read grammar/forma_pipe.gbnf");
    assert_eq!(
        SPEC_PIPE_GBNF, repo_gbnf,
        "embedded SPEC_PIPE_GBNF must match grammar/forma_pipe.gbnf"
    );

    // 1. `string` rule: double-quoted and single-quoted raw strings allow literal `\`
    //    while excluding their own delimiter quote, CR, and LF.
    let string_rhs = gbnf_rule_rhs(SPEC_PIPE_GBNF, "string");
    let alts: Vec<&str> = string_rhs.split('|').map(str::trim).collect();
    assert_eq!(alts.len(), 2, "expected double- and single-quoted string alternatives: {string_rhs}");

    let dq_excluded = parse_negated_char_class(alts[0]);
    for allowed in ['\\', 't', 'n', ':', '/', '\'', ' '] {
        assert!(
            !dq_excluded.contains(&allowed),
            "double-quoted GBNF string must allow {allowed:?}; rule: {string_rhs}"
        );
    }
    for forbidden in ['"', '\r', '\n'] {
        assert!(
            dq_excluded.contains(&forbidden),
            "double-quoted GBNF string must forbid {forbidden:?}; rule: {string_rhs}"
        );
    }

    let sq_excluded = parse_negated_char_class(alts[1]);
    for allowed in ['\\', 't', 'n', ':', '/', '"', ' '] {
        assert!(
            !sq_excluded.contains(&allowed),
            "single-quoted GBNF string must allow {allowed:?}; rule: {string_rhs}"
        );
    }
    for forbidden in ['\'', '\r', '\n'] {
        assert!(
            sq_excluded.contains(&forbidden),
            "single-quoted GBNF string must forbid {forbidden:?}; rule: {string_rhs}"
        );
    }

    // 2. `nl` and `ws-nl` rules: comments exclude CR/LF and terminate with optional CR before LF.
    let nl_rhs = gbnf_rule_rhs(SPEC_PIPE_GBNF, "nl");
    let nl_comment_excluded = parse_negated_char_class(nl_rhs);
    assert!(
        nl_comment_excluded.contains(&'\r') && nl_comment_excluded.contains(&'\n'),
        "nl comment body must exclude both CR and LF; rule: {nl_rhs}"
    );
    assert!(
        nl_rhs.contains("\"#\" [^\\r\\n]*") && nl_rhs.contains("\"\\r\"? \"\\n\""),
        "nl rule must accept CRLF comments and newlines cleanly; rule: {nl_rhs}"
    );
    assert!(
        !nl_rhs.contains(")? (\"\\r\"? \"\\n\" | \";\")"),
        "nl rule must not treat ';' as terminating a '#' comment; rule: {nl_rhs}"
    );

    let ws_nl_rhs = gbnf_rule_rhs(SPEC_PIPE_GBNF, "ws-nl");
    let ws_comment_excluded = parse_negated_char_class(ws_nl_rhs);
    assert!(
        ws_comment_excluded.contains(&'\r') && ws_comment_excluded.contains(&'\n'),
        "ws-nl comment body must exclude both CR and LF; rule: {ws_nl_rhs}"
    );
    assert!(
        ws_nl_rhs.contains("[ \\t\\r\\n]")
            && ws_nl_rhs.contains("\"#\" [^\\r\\n]* \"\\r\"? \"\\n\""),
        "ws-nl rule must handle CRLF whitespace and CRLF comments; rule: {ws_nl_rhs}"
    );
}
