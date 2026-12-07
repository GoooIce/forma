//! Pure-Rust static linter for ANSYS Fluent MPI-parallel C UDFs.
//!
//! Audits arbitrary hand-written or generated Fluent C UDF source code offline
//! for common parallel MPI and macro hazards with exact line-numbered diagnostics.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Severity of a static Fluent UDF lint finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UdfLintSeverity {
    Error,
    Warning,
}

/// Single line-numbered finding from [`lint_fluent_udf`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UdfLintIssue {
    pub rule_id: String,
    pub severity: UdfLintSeverity,
    pub line: usize,
    pub message: String,
    pub suggestion: String,
}

/// Complete report produced by [`lint_fluent_udf`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UdfLintReport {
    pub passed: bool,
    pub error_count: usize,
    pub warning_count: usize,
    pub issues: Vec<UdfLintIssue>,
}

impl UdfLintReport {
    /// Returns true if the UDF produced zero errors and zero warnings.
    pub fn is_clean(&self) -> bool {
        self.error_count == 0 && self.warning_count == 0
    }

    /// Compact one-line summary suitable for agent diagnostics.
    pub fn summary_line(&self) -> String {
        if self.is_clean() {
            "UDF lint OK: 0 errors, 0 warnings".to_string()
        } else {
            format!(
                "UDF lint {}: {} error(s), {} warning(s)",
                if self.passed { "WARN" } else { "FAIL" },
                self.error_count,
                self.warning_count
            )
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuardKind {
    NotRpHost,
    RpNode,
    NotRpNode,
    RpHost,
    Other,
}

impl GuardKind {
    fn invert_for_else(self) -> Self {
        match self {
            Self::NotRpHost => Self::RpHost,
            Self::RpHost => Self::NotRpHost,
            Self::NotRpNode => Self::RpNode,
            Self::RpNode => Self::NotRpNode,
            Self::Other => Self::Other,
        }
    }
}

#[derive(Debug, Clone)]
struct PreprocFrame {
    line: usize,
    kind: GuardKind,
    seen_else: bool,
}

#[derive(Debug, Default)]
struct PreprocStack {
    frames: Vec<PreprocFrame>,
}

impl PreprocStack {
    fn is_host_excluded(&self) -> bool {
        self.frames
            .iter()
            .any(|f| matches!(f.kind, GuardKind::NotRpHost | GuardKind::RpNode))
    }

    fn is_node_excluded(&self) -> bool {
        self.frames
            .iter()
            .any(|f| matches!(f.kind, GuardKind::NotRpNode | GuardKind::RpHost))
    }

    fn is_rp_host_only(&self) -> bool {
        self.frames.iter().any(|f| f.kind == GuardKind::RpHost)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FunctionKind {
    HostAndNode,
    NodeOnly,
    Helper,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum AccumKind {
    Sum,
    Max,
    Min,
}

impl AccumKind {
    fn suggested_macro(self) -> &'static str {
        match self {
            Self::Sum => "PRF_GRSUM1",
            Self::Max => "PRF_GRHIGH1",
            Self::Min => "PRF_GRLOW1",
        }
    }
}

#[derive(Debug, Clone)]
struct LoopFrame {
    begin_macro: String,
    expected_end: &'static str,
    line: usize,
    is_halo_cell_loop: bool,
    has_accumulation: bool,
    loop_vars: BTreeSet<String>,
    local_decls: BTreeSet<String>,
}

#[derive(Debug, Clone)]
struct PendingExtremum {
    var: String,
    kind: AccumKind,
    brace_depth: usize,
    single_stmt_line: usize,
}

#[derive(Debug, Clone)]
struct FunctionState {
    kind: FunctionKind,
    entry_brace_depth: usize,
    flagged_host_mesh_depth: Option<usize>,
    loop_stack: Vec<LoopFrame>,
    /// Recorded halo cell loops that finished inside this function: `(line, begin_macro, has_accum)`.
    completed_halo_loops: Vec<(usize, String, bool)>,
    /// Accumulated variables inside cell/face loops: `(var, kind) -> first_line`.
    accumulations: BTreeMap<(String, AccumKind), usize>,
    /// Observed parallel reductions in non-RP_HOST code: `(macro_name, arg_idents)`.
    reductions: Vec<(String, BTreeSet<String>)>,
    /// Pending multi-line extremum `if (x > max_val) { max_val = x; }`.
    pending_extremum: Option<PendingExtremum>,
    /// Brace depth of an active `if (I_AM_NODE_ZERO_P)` / `if (myid == 0)` block, if any.
    node_zero_guard_depth: Option<usize>,
    /// Pending Allman-style `{` or single statement immediately following `if (I_AM_NODE_ZERO_P)`.
    pending_node_zero_guard: bool,
}

impl FunctionState {
    fn new(kind: FunctionKind, entry_brace_depth: usize) -> Self {
        Self {
            kind,
            entry_brace_depth,
            flagged_host_mesh_depth: None,
            loop_stack: Vec::new(),
            completed_halo_loops: Vec::new(),
            accumulations: BTreeMap::new(),
            reductions: Vec::new(),
            pending_extremum: None,
            node_zero_guard_depth: None,
            pending_node_zero_guard: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CTok {
    Ident(String),
    Op(String),
    Number,
    StringLit,
}

/// Statically audit arbitrary ANSYS Fluent C UDF source code for MPI parallel
/// hazards, halo double-counting, missing `PRF_*` reductions, mismatched Fluent
/// loop macros, and unmatched `#if`/`#endif` directives.
pub fn lint_fluent_udf(source: &str) -> UdfLintReport {
    let cleaned = strip_comments_and_strings(source);
    let mut issues = Vec::new();
    let mut preproc = PreprocStack::default();
    let mut brace_depth: usize = 0;
    let mut pending_fn_kind: Option<FunctionKind> = None;
    let mut active_fn: Option<FunctionState> = None;

    for (idx, raw_line) in cleaned.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();

        if trimmed.is_empty() {
            continue;
        }

        // Handle preprocessor directives first.
        if let Some(rest) = trimmed.strip_prefix('#') {
            handle_preprocessor(rest.trim_start(), line_no, &mut preproc, &mut issues);
            continue;
        }

        let tokens = lex_c_line(trimmed);
        if tokens.is_empty() {
            continue;
        }

        // Detect DEFINE_* headers at top level (brace_depth == 0).
        if brace_depth == 0 {
            if let Some(fn_kind) = detect_define_header(&tokens) {
                pending_fn_kind = Some(fn_kind);
            }
        }

        // Count braces and manage function entry/exit.
        let opens = tokens.iter().filter(|t| matches!(t, CTok::Op(s) if s == "{")).count();
        let closes = tokens.iter().filter(|t| matches!(t, CTok::Op(s) if s == "}")).count();

        if brace_depth == 0 && opens > 0 && active_fn.is_none() {
            let kind = pending_fn_kind.take().unwrap_or(FunctionKind::Helper);
            active_fn = Some(FunctionState::new(kind, 1));
        }

        let line_has_node_zero = has_node_zero_guard(&tokens);
        let line_has_semi = tokens.iter().any(|t| matches!(t, CTok::Op(op) if op == ";"));
        if let Some(ref mut func) = active_fn {
            let mut single_stmt_node_zero = false;
            if func.pending_node_zero_guard {
                func.pending_node_zero_guard = false;
                if opens > 0 && func.node_zero_guard_depth.is_none() {
                    func.node_zero_guard_depth = Some(brace_depth + opens);
                } else {
                    single_stmt_node_zero = true;
                }
            }
            if line_has_node_zero && func.node_zero_guard_depth.is_none() {
                if opens > 0 {
                    func.node_zero_guard_depth = Some(brace_depth + opens);
                } else if !line_has_semi {
                    func.pending_node_zero_guard = true;
                }
            }

            let in_node_zero = line_has_node_zero
                || single_stmt_node_zero
                || func
                    .node_zero_guard_depth
                    .is_some_and(|d| brace_depth >= d);

            analyze_line_in_function(
                &tokens,
                line_no,
                brace_depth,
                &preproc,
                in_node_zero,
                func,
                &mut issues,
            );
        } else {
            // Even outside recognized DEFINE_* blocks, still track loop macros & I/O if any.
            let mut standalone = FunctionState::new(FunctionKind::Helper, 0);
            analyze_line_in_function(
                &tokens,
                line_no,
                brace_depth,
                &preproc,
                line_has_node_zero,
                &mut standalone,
                &mut issues,
            );
            for frame in standalone.loop_stack {
                issues.push(UdfLintIssue {
                    rule_id: "MACRO-LOOP-MISMATCH".into(),
                    severity: UdfLintSeverity::Error,
                    line: frame.line,
                    message: format!(
                        "unclosed Fluent loop macro '{}' opened outside a function body",
                        frame.begin_macro
                    ),
                    suggestion: format!("close with '{}'", frame.expected_end),
                });
            }
        }

        brace_depth = brace_depth.saturating_add(opens).saturating_sub(closes);

        if let Some(ref mut func) = active_fn {
            if let Some(d) = func.flagged_host_mesh_depth {
                if brace_depth < d {
                    func.flagged_host_mesh_depth = None;
                }
            }
            if let Some(d) = func.node_zero_guard_depth {
                if brace_depth < d {
                    func.node_zero_guard_depth = None;
                }
            }
            if let Some(ref pend) = func.pending_extremum {
                if brace_depth < pend.brace_depth || line_no > pend.single_stmt_line + 3 {
                    func.pending_extremum = None;
                }
            }
            if brace_depth < func.entry_brace_depth {
                if let Some(finished) = active_fn.take() {
                    finalize_function(finished, &mut issues);
                }
            }
        }
    }

    // Finalize any function still open at EOF (e.g., malformed missing closing brace).
    if let Some(finished) = active_fn.take() {
        finalize_function(finished, &mut issues);
    }

    // Any unclosed #if / #ifdef / #ifndef directives at EOF.
    for frame in preproc.frames {
        issues.push(UdfLintIssue {
            rule_id: "PREPROC-UNMATCHED-IF".into(),
            severity: UdfLintSeverity::Error,
            line: frame.line,
            message: "unclosed preprocessor conditional directive (#if/#ifdef/#ifndef)".into(),
            suggestion: "add a matching '#endif' directive".into(),
        });
    }

    issues.sort_by(|a, b| {
        a.line
            .cmp(&b.line)
            .then_with(|| a.severity.cmp(&b.severity))
            .then_with(|| a.rule_id.cmp(&b.rule_id))
    });

    let error_count = issues
        .iter()
        .filter(|i| i.severity == UdfLintSeverity::Error)
        .count();
    let warning_count = issues
        .iter()
        .filter(|i| i.severity == UdfLintSeverity::Warning)
        .count();

    UdfLintReport {
        passed: error_count == 0,
        error_count,
        warning_count,
        issues,
    }
}

/// Strip `/* ... */`, `// ...`, and contents of string/char literals while preserving
/// exact line numbers (`\n`).
fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;

    while i < len {
        // Line comment
        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            out.push(' ');
            out.push(' ');
            i += 2;
            while i < len && bytes[i] != b'\n' {
                out.push(' ');
                i += 1;
            }
            continue;
        }
        // Block comment
        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            out.push(' ');
            out.push(' ');
            i += 2;
            while i < len {
                if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    out.push(' ');
                    out.push(' ');
                    i += 2;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i += 1;
            }
            continue;
        }
        // String or char literal
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            out.push(quote as char);
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    if bytes[i + 1] == b'\n' {
                        out.push('\n');
                    } else {
                        out.push(' ');
                    }
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    out.push(quote as char);
                    i += 1;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i += 1;
            }
            continue;
        }

        // Preserve non-ASCII UTF-8 safely by advancing a full char.
        if let Some(ch) = src[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    out
}

fn handle_preprocessor(
    rest: &str,
    line_no: usize,
    preproc: &mut PreprocStack,
    issues: &mut Vec<UdfLintIssue>,
) {
    let mut parts = rest.splitn(2, char::is_whitespace);
    let directive = parts.next().unwrap_or("");
    let expr = parts.next().unwrap_or("").trim();

    match directive {
        "if" => {
            preproc.frames.push(PreprocFrame {
                line: line_no,
                kind: classify_if_expr(expr),
                seen_else: false,
            });
        }
        "ifdef" => {
            let kind = match expr.split_whitespace().next().unwrap_or("") {
                "RP_HOST" => GuardKind::RpHost,
                "RP_NODE" => GuardKind::RpNode,
                _ => GuardKind::Other,
            };
            preproc.frames.push(PreprocFrame {
                line: line_no,
                kind,
                seen_else: false,
            });
        }
        "ifndef" => {
            let kind = match expr.split_whitespace().next().unwrap_or("") {
                "RP_HOST" => GuardKind::NotRpHost,
                "RP_NODE" => GuardKind::NotRpNode,
                _ => GuardKind::Other,
            };
            preproc.frames.push(PreprocFrame {
                line: line_no,
                kind,
                seen_else: false,
            });
        }
        "elif" => {
            if let Some(top) = preproc.frames.last_mut() {
                if top.seen_else {
                    issues.push(UdfLintIssue {
                        rule_id: "PREPROC-UNMATCHED-IF".into(),
                        severity: UdfLintSeverity::Error,
                        line: line_no,
                        message: "'#elif' encountered after '#else'".into(),
                        suggestion: "place '#elif' branches before '#else'".into(),
                    });
                } else {
                    top.kind = classify_if_expr(expr);
                }
            } else {
                issues.push(UdfLintIssue {
                    rule_id: "PREPROC-UNMATCHED-IF".into(),
                    severity: UdfLintSeverity::Error,
                    line: line_no,
                    message: "'#elif' without matching '#if'".into(),
                    suggestion: "remove stray '#elif' or add a preceding '#if'".into(),
                });
            }
        }
        "else" => {
            if let Some(top) = preproc.frames.last_mut() {
                if top.seen_else {
                    issues.push(UdfLintIssue {
                        rule_id: "PREPROC-UNMATCHED-IF".into(),
                        severity: UdfLintSeverity::Error,
                        line: line_no,
                        message: "duplicate '#else' in preprocessor conditional block".into(),
                        suggestion: "remove the duplicate '#else' directive".into(),
                    });
                } else {
                    top.seen_else = true;
                    top.kind = top.kind.invert_for_else();
                }
            } else {
                issues.push(UdfLintIssue {
                    rule_id: "PREPROC-UNMATCHED-IF".into(),
                    severity: UdfLintSeverity::Error,
                    line: line_no,
                    message: "'#else' without matching '#if'".into(),
                    suggestion: "remove stray '#else' or add a preceding '#if'".into(),
                });
            }
        }
        "endif" if preproc.frames.pop().is_none() => {
            issues.push(UdfLintIssue {
                rule_id: "PREPROC-UNMATCHED-IF".into(),
                severity: UdfLintSeverity::Error,
                line: line_no,
                message: "unmatched '#endif' with no open '#if'/'#ifdef'/'#ifndef'".into(),
                suggestion: "remove extra '#endif' or add the missing opening directive".into(),
            });
        }
        _ => {}
    }
}

fn classify_if_expr(expr: &str) -> GuardKind {
    // Strip spaces for simple pattern checks while preserving operators.
    let compact: String = expr.chars().filter(|c| !c.is_whitespace()).collect();
    let stripped = trim_outer_parens(&compact);

    // If OR is present at top level, do not claim a strict single-side guard.
    if stripped.contains("||") {
        return GuardKind::Other;
    }

    for part in stripped.split("&&") {
        let p = trim_outer_parens(part);
        match p {
            "!RP_HOST" | "!defined(RP_HOST)" | "RP_HOST==0" | "0==RP_HOST" => {
                return GuardKind::NotRpHost;
            }
            "RP_NODE" | "defined(RP_NODE)" | "RP_NODE==1" | "1==RP_NODE" => {
                return GuardKind::RpNode;
            }
            "!RP_NODE" | "!defined(RP_NODE)" | "RP_NODE==0" | "0==RP_NODE" => {
                return GuardKind::NotRpNode;
            }
            "RP_HOST" | "defined(RP_HOST)" | "RP_HOST==1" | "1==RP_HOST" => {
                return GuardKind::RpHost;
            }
            _ => {}
        }
    }
    GuardKind::Other
}

fn trim_outer_parens(mut s: &str) -> &str {
    loop {
        if let Some(inner) = s.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
            // Only strip if the opening '(' matches the final ')'.
            let mut depth = 0i32;
            let mut balanced_whole = true;
            for (idx, b) in inner.bytes().enumerate() {
                match b {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth < 0 && idx < inner.len() {
                            balanced_whole = false;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if balanced_whole && depth == 0 {
                s = inner;
                continue;
            }
        }
        return s;
    }
}

fn lex_c_line(line: &str) -> Vec<CTok> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut toks = Vec::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            while i < len && bytes[i] != quote {
                i += 1;
            }
            if i < len {
                i += 1;
            }
            toks.push(CTok::StringLit);
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(CTok::Ident(line[start..i].to_string()));
            continue;
        }
        if b.is_ascii_digit() {
            i += 1;
            while i < len
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
            {
                i += 1;
            }
            toks.push(CTok::Number);
            continue;
        }

        // Two-character operators.
        if i + 1 < len {
            let two = &line[i..i + 2];
            if matches!(
                two,
                "+=" | "-=" | "*=" | "/=" | "++" | "--" | "==" | "!=" | "<=" | ">=" | "&&" | "||" | "->"
            ) {
                toks.push(CTok::Op(two.to_string()));
                i += 2;
                continue;
            }
        }

        toks.push(CTok::Op((b as char).to_string()));
        i += 1;
    }

    toks
}

fn detect_define_header(tokens: &[CTok]) -> Option<FunctionKind> {
    let Some(CTok::Ident(name)) = tokens.first() else {
        return None;
    };
    match name.as_str() {
        "DEFINE_ADJUST"
        | "DEFINE_ON_DEMAND"
        | "DEFINE_EXECUTE_AT_END"
        | "DEFINE_INIT"
        | "DEFINE_RW_FILE"
        | "DEFINE_EXECUTE_AT_EXIT"
        | "DEFINE_EXECUTE_FROM_GUI" => Some(FunctionKind::HostAndNode),
        "DEFINE_PROFILE"
        | "DEFINE_SOURCE"
        | "DEFINE_PROPERTY"
        | "DEFINE_DIFFUSIVITY"
        | "DEFINE_SPECIFIC_HEAT"
        | "DEFINE_HEAT_FLUX"
        | "DEFINE_UDS_FLUX"
        | "DEFINE_UDS_UNSTEADY" => Some(FunctionKind::NodeOnly),
        _ => None,
    }
}

fn has_node_zero_guard(tokens: &[CTok]) -> bool {
    for (idx, tok) in tokens.iter().enumerate() {
        if let CTok::Ident(name) = tok {
            if name == "I_AM_NODE_ZERO_P" {
                return true;
            }
            if name == "myid" && matches!(tokens.get(idx + 1), Some(CTok::Op(op)) if op == "==") {
                return true;
            }
        }
    }
    false
}

fn matching_end_macro(begin_name: &str) -> Option<(&'static str, bool)> {
    match begin_name {
        "begin_c_loop" => Some(("end_c_loop", true)),
        "begin_c_loop_all" => Some(("end_c_loop_all", true)),
        "begin_c_loop_int" => Some(("end_c_loop_int", false)),
        "begin_c_loop_ext" => Some(("end_c_loop_ext", false)),
        "begin_f_loop" => Some(("end_f_loop", false)),
        "begin_f_loop_int" => Some(("end_f_loop_int", false)),
        "begin_f_loop_all" => Some(("end_f_loop_all", false)),
        "begin_c_face_loop" => Some(("end_c_face_loop", false)),
        "begin_f_node_loop" => Some(("end_f_node_loop", false)),
        "begin_c_node_loop" => Some(("end_c_node_loop", false)),
        _ => None,
    }
}

fn is_end_loop_macro(name: &str) -> bool {
    matches!(
        name,
        "end_c_loop"
            | "end_c_loop_all"
            | "end_c_loop_int"
            | "end_c_loop_ext"
            | "end_f_loop"
            | "end_f_loop_int"
            | "end_f_loop_all"
            | "end_c_face_loop"
            | "end_f_node_loop"
            | "end_c_node_loop"
    )
}

fn is_mesh_loop_or_access_ident(name: &str, followed_by_lparen: bool) -> bool {
    if !followed_by_lparen {
        return false;
    }
    if matches!(
        name,
        "thread_loop_c"
            | "thread_loop_f"
            | "Lookup_Thread"
            | "Get_Domain"
            | "begin_c_loop"
            | "begin_c_loop_int"
            | "begin_c_loop_all"
            | "begin_c_loop_ext"
            | "begin_f_loop"
            | "begin_f_loop_int"
            | "begin_f_loop_all"
            | "begin_c_face_loop"
    ) {
        return true;
    }
    // Standard Fluent cell/face field access macros: C_T, C_P, C_VOLUME, F_CENTROID, F_PROFILE, etc.
    if (name.starts_with("C_") || name.starts_with("F_"))
        && name.len() >= 3
        && name
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    {
        return true;
    }
    false
}

fn extract_call_arg_idents(tokens: &[CTok], lparen_idx: usize) -> BTreeSet<String> {
    let mut idents = BTreeSet::new();
    let mut depth = 0i32;
    for tok in &tokens[lparen_idx..] {
        match tok {
            CTok::Op(op) if op == "(" => depth += 1,
            CTok::Op(op) if op == ")" => {
                depth -= 1;
                if depth <= 0 {
                    break;
                }
            }
            CTok::Ident(id) if depth >= 1 => {
                idents.insert(id.clone());
            }
            _ => {}
        }
    }
    idents
}

fn is_c_type_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "real"
            | "double"
            | "float"
            | "int"
            | "long"
            | "short"
            | "unsigned"
            | "signed"
            | "size_t"
            | "char"
            | "const"
            | "static"
            | "cell_t"
            | "face_t"
            | "Thread"
            | "Domain"
            | "Node"
            | "FILE"
    )
}

fn record_local_decls(tokens: &[CTok], loop_frame: &mut LoopFrame) {
    // Simple declaration heuristic: starts with a C type keyword (e.g., `real vol = ...;`).
    if let Some(CTok::Ident(first)) = tokens.first() {
        if is_c_type_keyword(first) {
            for (idx, tok) in tokens.iter().enumerate() {
                if let CTok::Ident(name) = tok {
                    if !is_c_type_keyword(name) {
                        // Do not record RHS identifiers after '=' or inside function calls.
                        let before_eq = !tokens[..idx]
                            .iter()
                            .any(|t| matches!(t, CTok::Op(op) if op == "=" || op == "("));
                        if before_eq {
                            loop_frame.local_decls.insert(name.clone());
                        }
                    }
                }
            }
        }
    }
}

fn is_loop_local_or_induction(var: &str, loop_stack: &[LoopFrame]) -> bool {
    if var.starts_with("C_") || var.starts_with("F_") || is_c_type_keyword(var) {
        return true;
    }
    loop_stack
        .iter()
        .any(|f| f.loop_vars.contains(var) || f.local_decls.contains(var))
}

fn analyze_line_in_function(
    tokens: &[CTok],
    line_no: usize,
    brace_depth: usize,
    preproc: &PreprocStack,
    in_node_zero: bool,
    func: &mut FunctionState,
    issues: &mut Vec<UdfLintIssue>,
) {
    // 1. Check host-unguarded mesh/cell/face traversal & C_*/F_* access in HostAndNode functions.
    if func.kind == FunctionKind::HostAndNode
        && !preproc.is_host_excluded()
        && func.flagged_host_mesh_depth.is_none()
    {
        for (idx, tok) in tokens.iter().enumerate() {
            if let CTok::Ident(name) = tok {
                let followed_by_lparen =
                    matches!(tokens.get(idx + 1), Some(CTok::Op(op)) if op == "(");
                if is_mesh_loop_or_access_ident(name, followed_by_lparen) {
                    issues.push(UdfLintIssue {
                        rule_id: "MPI-HOST-MESH".into(),
                        severity: UdfLintSeverity::Error,
                        line: line_no,
                        message: format!(
                            "mesh/cell/face operation '{}' executes on RP_HOST without '#if !RP_HOST' or '#if RP_NODE' guard",
                            name
                        ),
                        suggestion:
                            "wrap mesh traversal and C_*/F_* macro calls inside '#if !RP_HOST ... #endif'"
                                .into(),
                    });
                    if name.starts_with("thread_loop_") || name.starts_with("begin_") {
                        func.flagged_host_mesh_depth = Some(brace_depth + 1);
                    }
                    break;
                }
            }
        }
    }

    // 2. Check compute-node I/O hazards (fopen/fprintf/Message/Message0).
    for (idx, tok) in tokens.iter().enumerate() {
        let CTok::Ident(name) = tok else {
            continue;
        };
        let followed_by_lparen = matches!(tokens.get(idx + 1), Some(CTok::Op(op)) if op == "(");
        if !followed_by_lparen {
            continue;
        }

        if matches!(
            name.as_str(),
            "fopen" | "freopen" | "fprintf" | "fwrite" | "fputs"
        ) && !preproc.is_node_excluded()
            && !in_node_zero
        {
            issues.push(UdfLintIssue {
                rule_id: "MPI-NODE-IO".into(),
                severity: UdfLintSeverity::Error,
                line: line_no,
                message: format!(
                    "file I/O call '{}' can execute concurrently on all MPI compute nodes",
                    name
                ),
                suggestion: "guard file I/O with '#if !RP_NODE ... #endif' (or 'if (I_AM_NODE_ZERO_P)')"
                    .into(),
            });
        } else if matches!(name.as_str(), "Message" | "printf" | "puts")
            && !preproc.is_node_excluded()
            && !in_node_zero
        {
            issues.push(UdfLintIssue {
                rule_id: "MPI-NODE-IO".into(),
                severity: UdfLintSeverity::Warning,
                line: line_no,
                message: format!(
                    "console output '{}' is unguarded and will repeat on every MPI compute node",
                    name
                ),
                suggestion:
                    "guard with '#if !RP_NODE ... #endif' for host logging or use 'Message0(...)' on compute nodes"
                        .into(),
            });
        } else if name == "Message0" && preproc.is_rp_host_only() {
            issues.push(UdfLintIssue {
                rule_id: "MPI-NODE-IO".into(),
                severity: UdfLintSeverity::Warning,
                line: line_no,
                message: "'Message0' called inside '#if RP_HOST' produces no output on parallel host"
                    .into(),
                suggestion: "use 'Message(...)' inside '#if !RP_NODE' or call 'Message0(...)' on compute nodes"
                    .into(),
            });
        }

        // Record PRF_* parallel reductions (only valid when not restricted to RP_HOST).
        if name.starts_with("PRF_") && !preproc.is_rp_host_only() {
            let arg_idents = extract_call_arg_idents(tokens, idx + 1);
            func.reductions.push((name.clone(), arg_idents));
        }
    }

    // 3. Track begin_* / end_* Fluent loop macro pairs.
    for (idx, tok) in tokens.iter().enumerate() {
        let CTok::Ident(name) = tok else {
            continue;
        };
        let followed_by_lparen = matches!(tokens.get(idx + 1), Some(CTok::Op(op)) if op == "(");
        if !followed_by_lparen {
            continue;
        }
        if let Some((expected_end, is_halo_cell_loop)) = matching_end_macro(name) {
            let loop_vars = extract_call_arg_idents(tokens, idx + 1);
            func.loop_stack.push(LoopFrame {
                begin_macro: name.clone(),
                expected_end,
                line: line_no,
                is_halo_cell_loop,
                has_accumulation: false,
                loop_vars,
                local_decls: BTreeSet::new(),
            });
        } else if is_end_loop_macro(name) {
            match func.loop_stack.pop() {
                None => {
                    issues.push(UdfLintIssue {
                        rule_id: "MACRO-LOOP-MISMATCH".into(),
                        severity: UdfLintSeverity::Error,
                        line: line_no,
                        message: format!(
                            "unexpected '{}' with no matching opening 'begin_*' loop macro",
                            name
                        ),
                        suggestion: "remove stray 'end_*' or add the matching opening loop macro"
                            .into(),
                    });
                }
                Some(frame) => {
                    if frame.expected_end != name {
                        issues.push(UdfLintIssue {
                            rule_id: "MACRO-LOOP-MISMATCH".into(),
                            severity: UdfLintSeverity::Error,
                            line: line_no,
                            message: format!(
                                "mismatched Fluent loop macro '{}': expected '{}' to close '{}' opened at line {}",
                                name, frame.expected_end, frame.begin_macro, frame.line
                            ),
                            suggestion: format!("replace '{}' with '{}'", name, frame.expected_end),
                        });
                    }
                    if frame.is_halo_cell_loop {
                        func.completed_halo_loops.push((
                            frame.line,
                            frame.begin_macro,
                            frame.has_accumulation,
                        ));
                    }
                }
            }
        }
    }

    // 4. Inside active cell/face loops, detect local declarations & scalar accumulations.
    if !func.loop_stack.is_empty() {
        if let Some(top) = func.loop_stack.last_mut() {
            record_local_decls(tokens, top);
        }

        let found_accums = detect_line_accumulations(tokens, line_no, brace_depth, func);
        if !found_accums.is_empty() {
            for frame in &mut func.loop_stack {
                frame.has_accumulation = true;
            }
            for (var, kind) in found_accums {
                func.accumulations.entry((var, kind)).or_insert(line_no);
            }
        }
    }
}

fn detect_line_accumulations(
    tokens: &[CTok],
    line_no: usize,
    brace_depth: usize,
    func: &mut FunctionState,
) -> Vec<(String, AccumKind)> {
    let mut found = Vec::new();

    // Check if completing a pending multi-line extremum `if (x > max_v) { max_v = x; }`.
    if let Some(pend) = func.pending_extremum.clone() {
        for (idx, tok) in tokens.iter().enumerate() {
            if let CTok::Ident(id) = tok {
                if id == &pend.var
                    && matches!(tokens.get(idx + 1), Some(CTok::Op(op)) if op == "=")
                {
                    found.push((pend.var.clone(), pend.kind));
                    func.pending_extremum = None;
                    break;
                }
            }
        }
    }

    // Detect `if (...) ...` extremum comparisons (single-line or opening a multi-line block).
    if matches!(tokens.first(), Some(CTok::Ident(kw)) if kw == "if") {
        if let Some((cand_var, cand_kind, rparen_idx)) = extract_if_extremum_candidate(tokens, &func.loop_stack) {
            // Check if the assignment `cand_var = ...` appears on the same line after `)`.
            let assigned_same_line = tokens[rparen_idx + 1..].windows(2).any(|w| {
                matches!(&w[0], CTok::Ident(id) if id == &cand_var)
                    && matches!(&w[1], CTok::Op(op) if op == "=")
            });
            if assigned_same_line {
                found.push((cand_var, cand_kind));
            } else {
                func.pending_extremum = Some(PendingExtremum {
                    var: cand_var,
                    kind: cand_kind,
                    brace_depth,
                    single_stmt_line: line_no,
                });
            }
        }
    }

    for (idx, tok) in tokens.iter().enumerate() {
        let CTok::Ident(var) = tok else {
            continue;
        };
        if is_loop_local_or_induction(var, &func.loop_stack) {
            continue;
        }
        // Skip function calls or array indexing on LHS (`arr[i] += ...` or `C_UDMI(...) += ...`).
        if matches!(tokens.get(idx + 1), Some(CTok::Op(op)) if op == "(" || op == "[") {
            continue;
        }

        // `var += ...` / `var -= ...` / `var++` / `var--`
        if let Some(CTok::Op(op)) = tokens.get(idx + 1) {
            if matches!(op.as_str(), "+=" | "-=" | "++" | "--") {
                found.push((var.clone(), AccumKind::Sum));
                continue;
            }
        }
        // `++var` / `--var`
        if idx > 0 {
            if let Some(CTok::Op(op)) = tokens.get(idx - 1) {
                if matches!(op.as_str(), "++" | "--") {
                    found.push((var.clone(), AccumKind::Sum));
                    continue;
                }
            }
        }

        // `var = ...`
        if matches!(tokens.get(idx + 1), Some(CTok::Op(op)) if op == "=") {
            // Ensure this is a top-level assignment (not inside an `if (...)` condition).
            let rhs = &tokens[idx + 2..];
            // `var = MAX(var, ...)` / `fmax` / `forma_max`
            if let Some(CTok::Ident(fn_name)) = rhs.first() {
                if matches!(fn_name.as_str(), "MAX" | "fmax" | "forma_max")
                    && rhs.iter().any(|t| matches!(t, CTok::Ident(id) if id == var))
                {
                    found.push((var.clone(), AccumKind::Max));
                    continue;
                }
                if matches!(fn_name.as_str(), "MIN" | "fmin" | "forma_min")
                    && rhs.iter().any(|t| matches!(t, CTok::Ident(id) if id == var))
                {
                    found.push((var.clone(), AccumKind::Min));
                    continue;
                }
            }
            // `var = var + ...` or `var = ... + var` or `var = var - ...`
            let mentions_self = rhs.iter().any(|t| matches!(t, CTok::Ident(id) if id == var));
            let has_add_sub = rhs
                .iter()
                .any(|t| matches!(t, CTok::Op(op) if op == "+" || op == "-"));
            if mentions_self && has_add_sub {
                found.push((var.clone(), AccumKind::Sum));
            }
        }
    }

    found
}

fn extract_if_extremum_candidate(
    tokens: &[CTok],
    loop_stack: &[LoopFrame],
) -> Option<(String, AccumKind, usize)> {
    // Expect `if ( <lhs> <cmp> <rhs> )`
    if !matches!(tokens.get(1), Some(CTok::Op(op)) if op == "(") {
        return None;
    }
    let mut depth = 0i32;
    let mut rparen_idx = None;
    let mut top_cmp: Option<(usize, &str)> = None;

    for (idx, tok) in tokens.iter().enumerate().skip(1) {
        match tok {
            CTok::Op(op) if op == "(" => depth += 1,
            CTok::Op(op) if op == ")" => {
                depth -= 1;
                if depth == 0 {
                    rparen_idx = Some(idx);
                    break;
                }
            }
            CTok::Op(op) if depth == 1 && matches!(op.as_str(), ">" | ">=" | "<" | "<=") => {
                top_cmp = Some((idx, op.as_str()));
            }
            _ => {}
        }
    }

    let rparen = rparen_idx?;
    let (cmp_idx, cmp_op) = top_cmp?;
    let lhs = &tokens[2..cmp_idx];
    let rhs = &tokens[cmp_idx + 1..rparen];

    // Check if rhs is a single non-local scalar variable: `expr > max_var` -> Max, `expr < min_var` -> Min
    if rhs.len() == 1 {
        if let CTok::Ident(var) = &rhs[0] {
            if !is_loop_local_or_induction(var, loop_stack) {
                let kind = if matches!(cmp_op, ">" | ">=") {
                    AccumKind::Max
                } else {
                    AccumKind::Min
                };
                return Some((var.clone(), kind, rparen));
            }
        }
    }
    // Check if lhs is a single non-local scalar variable: `max_var < expr` -> Max, `min_var > expr` -> Min
    if lhs.len() == 1 {
        if let CTok::Ident(var) = &lhs[0] {
            if !is_loop_local_or_induction(var, loop_stack) {
                let kind = if matches!(cmp_op, "<" | "<=") {
                    AccumKind::Max
                } else {
                    AccumKind::Min
                };
                return Some((var.clone(), kind, rparen));
            }
        }
    }

    None
}

fn reduction_matches(macro_name: &str, kind: AccumKind) -> bool {
    match kind {
        AccumKind::Sum => {
            macro_name.starts_with("PRF_GRSUM") || macro_name.starts_with("PRF_GISUM")
        }
        AccumKind::Max => {
            macro_name.starts_with("PRF_GRHIGH") || macro_name.starts_with("PRF_GIHIGH")
        }
        AccumKind::Min => {
            macro_name.starts_with("PRF_GRLOW") || macro_name.starts_with("PRF_GILOW")
        }
    }
}

fn finalize_function(func: FunctionState, issues: &mut Vec<UdfLintIssue>) {
    // 1. Report any unclosed begin_* loop macros remaining on stack.
    let mut halo_loops = func.completed_halo_loops;
    for frame in func.loop_stack {
        issues.push(UdfLintIssue {
            rule_id: "MACRO-LOOP-MISMATCH".into(),
            severity: UdfLintSeverity::Error,
            line: frame.line,
            message: format!("unclosed Fluent loop macro '{}'", frame.begin_macro),
            suggestion: format!("close the loop with '{}'", frame.expected_end),
        });
        if frame.is_halo_cell_loop {
            halo_loops.push((frame.line, frame.begin_macro, frame.has_accumulation));
        }
    }

    // 2. Report halo cell double-counting when `begin_c_loop`/`begin_c_loop_all` is used
    //    for parallel accumulation or alongside PRF_* reductions.
    let has_any_reduction = !func.reductions.is_empty();
    for (line, begin_macro, has_accum) in halo_loops {
        if has_accum || has_any_reduction {
            issues.push(UdfLintIssue {
                rule_id: "MPI-HALO-DOUBLE-COUNT".into(),
                severity: UdfLintSeverity::Error,
                line,
                message: format!(
                    "'{}' iterates over exterior halo cells and double-counts partition boundaries during parallel accumulation",
                    begin_macro
                ),
                suggestion:
                    "replace with 'begin_c_loop_int(c, t)' / 'end_c_loop_int(c, t)' to iterate interior cells only"
                        .into(),
            });
        }
    }

    // 3. Report accumulated variables missing matching PRF_* global reductions.
    for ((var, kind), first_line) in func.accumulations {
        let reduced = func
            .reductions
            .iter()
            .any(|(macro_name, args)| reduction_matches(macro_name, kind) && args.contains(&var));
        if !reduced {
            let suggested = kind.suggested_macro();
            issues.push(UdfLintIssue {
                rule_id: "MPI-MISSING-REDUCTION".into(),
                severity: UdfLintSeverity::Error,
                line: first_line,
                message: format!(
                    "variable '{}' is accumulated across a cell/face loop without a matching '{}' MPI parallel reduction",
                    var, suggested
                ),
                suggestion: format!(
                    "add '{var} = {suggested}({var});' after the loop inside '#if RP_NODE' (or '#if !RP_HOST')"
                ),
            });
        }
    }
}
