//! Small shared string and number formatting utilities for CAE addons.

/// Sanitize a case, chart, or material name into a portable ASCII filename/identifier slug.
/// Falls back to `default_slug` when `name` is empty.
pub fn sanitize_slug(name: &str, default_slug: &str) -> String {
    let mut slug = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            slug.push(ch);
        } else {
            slug.push('_');
        }
    }
    if slug.is_empty() {
        default_slug.to_string()
    } else {
        slug
    }
}

/// Format a floating-point engineering metric compactly without trailing zeros.
pub fn fmt_compact_num(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let av = v.abs();
    if av == 0.0 {
        return "0".into();
    }
    if !(1e-3..1e5).contains(&av) {
        return format!("{v:.2e}");
    }
    let s = if av >= 100.0 {
        format!("{v:.2}")
    } else if av >= 1.0 {
        format!("{v:.3}")
    } else if av >= 1e-2 {
        format!("{v:.4}")
    } else {
        format!("{v:.5}")
    };
    trim_trailing_zeros(s)
}

fn trim_trailing_zeros(mut s: String) -> String {
    if s.contains('.') && !s.contains('e') && !s.contains('E') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" {
        "0".into()
    } else {
        s
    }
}
