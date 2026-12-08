//! Shared `Forma-Pipe` geometry script scalar-injection helpers for `Parametric Sweep`
//! execution across Forma physics addons (`forma-cfd`, `forma-fea`).

use std::fmt::Write as _;

/// Return `true` if `name` is a valid ASCII `Forma-Pipe` identifier (`[A-Za-z_][A-Za-z0-9_]*`).
pub fn is_valid_forma_ident(name: &str) -> bool {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Return `true` if `line` (or single statement) begins with a top-level scalar assignment `var = ...`.
pub fn is_top_level_assignment_for(line: &str, var: &str) -> bool {
    let trimmed = line.trim_start();
    let Some(rest) = trimmed.strip_prefix(var) else {
        return false;
    };
    if let Some(next_ch) = rest.chars().next() {
        if next_ch.is_ascii_alphanumeric() || next_ch == '_' {
            return false;
        }
    }
    let after_ws = rest.trim_start();
    after_ws.starts_with('=') && !after_ws.starts_with("==")
}

/// Return `true` if `ident` appears as a whole identifier token in `script` outside `#` comments
/// and double-quoted string literals.
pub fn script_contains_identifier(script: &str, ident: &str) -> bool {
    let bytes = script.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'"' {
            i += 1;
            while i < len && bytes[i] != b'"' {
                i += 1;
            }
            if i < len {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if &script[start..i] == ident {
                return true;
            }
            continue;
        }
        i += 1;
    }
    false
}

fn split_code_and_comment(line: &str) -> (&str, &str) {
    let mut in_string = false;
    for (idx, ch) in line.char_indices() {
        if ch == '"' {
            in_string = !in_string;
        } else if ch == '#' && !in_string {
            return (&line[..idx], &line[idx..]);
        }
    }
    (line, "")
}

fn split_statements_outside_strings(code: &str) -> Vec<&str> {
    let mut stmts = Vec::new();
    let mut in_string = false;
    let mut start = 0usize;
    for (idx, ch) in code.char_indices() {
        if ch == '"' {
            in_string = !in_string;
        } else if ch == ';' && !in_string {
            stmts.push(&code[start..idx]);
            start = idx + 1;
        }
    }
    stmts.push(&code[start..]);
    stmts
}

/// Rewrite any top-level assignment `var = ...` in a `Forma-Pipe` script to `var = value`
/// (preserving comments, semicolons, and line endings), or prepend `var = value` if not
/// explicitly assigned.
pub fn inject_geometry_scalar(script: &str, var: &str, value: f64) -> String {
    let mut replaced = false;
    let mut out = String::with_capacity(script.len() + var.len() + 24);
    for line in script.split_inclusive('\n') {
        let (body, ending) = if let Some(stripped) = line.strip_suffix("\r\n") {
            (stripped, "\r\n")
        } else if let Some(stripped) = line.strip_suffix('\n') {
            (stripped, "\n")
        } else {
            (line, "")
        };
        let (code, comment) = split_code_and_comment(body);
        let stmts = split_statements_outside_strings(code);
        let mut line_replaced = false;
        let mut rebuilt = String::new();
        for (idx, stmt) in stmts.iter().enumerate() {
            if idx > 0 {
                rebuilt.push(';');
            }
            if is_top_level_assignment_for(stmt, var) {
                let lead_len = stmt.len() - stmt.trim_start().len();
                let trail_len = stmt.len() - stmt.trim_end().len();
                let leading = &stmt[..lead_len];
                let trailing = &stmt[stmt.len() - trail_len..];
                let _ = write!(rebuilt, "{leading}{var} = {value}{trailing}");
                line_replaced = true;
                replaced = true;
            } else {
                rebuilt.push_str(stmt);
            }
        }
        if line_replaced {
            out.push_str(&rebuilt);
            out.push_str(comment);
            out.push_str(ending);
        } else {
            out.push_str(line);
        }
    }
    if replaced {
        out
    } else {
        let mut prepended = String::with_capacity(script.len() + var.len() + 24);
        let _ = writeln!(prepended, "{var} = {value}");
        prepended.push_str(script);
        prepended
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_ident_and_identifier_detection_ignore_comments_and_strings() {
        assert!(is_valid_forma_ident("h"));
        assert!(is_valid_forma_ident("_wall_t2"));
        assert!(!is_valid_forma_ident(""));
        assert!(!is_valid_forma_ident("2d"));
        assert!(!is_valid_forma_ident("a.b"));

        let script = "# h = 99\nlabel = \"h\"\nbeam = box(100, 10, t)\n";
        assert!(!script_contains_identifier(script, "h"));
        assert!(script_contains_identifier(script, "t"));
        assert!(!script_contains_identifier(script, "be"));
    }

    #[test]
    fn inject_geometry_scalar_replaces_assignment_or_prepends() {
        let s1 = "units(\"mm\")\nh = 10 # height\nbeam = box(80, 10, h)\n";
        let out1 = inject_geometry_scalar(s1, "h", 14.5);
        assert!(out1.contains("h = 14.5 # height\n"));
        assert!(!out1.contains("h = 10"));

        let s2 = "a = 1; h = 10; b = 2\n";
        let out2 = inject_geometry_scalar(s2, "h", 20.0);
        assert_eq!(out2, "a = 1; h = 20; b = 2\n");

        let s3 = "beam = box(80, 10, h)\n";
        let out3 = inject_geometry_scalar(s3, "h", 12.0);
        assert_eq!(out3, "h = 12\nbeam = box(80, 10, h)\n");
    }
}
