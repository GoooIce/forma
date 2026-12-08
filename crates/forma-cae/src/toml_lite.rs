//! Pure-Rust zero-dependency TOML subset parser producing `serde_json::Value`.
//!
//! Supports comments, standard tables `[a.b]`, arrays of tables `[[a]]`
//! (including nested sub-tables under the latest element), dotted keys,
//! single/multi-line basic & literal strings, integers (decimal/hex/octal/binary
//! with `_`), finite floats, booleans, inline tables, and multi-line arrays.

use crate::error::{CaeError, Result};
use serde::de::DeserializeOwned;
use serde_json::{Map, Number, Value};
use std::collections::BTreeSet;

/// Parse a TOML document into a `serde_json::Value` (root is always a JSON object).
pub fn parse_toml(input: &str) -> Result<Value> {
    let stripped = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut parser = Parser::new(stripped);
    parser.parse_document()
}

/// Deserialize any `serde::Deserialize` type from a TOML string.
pub fn from_toml_str<T: DeserializeOwned>(input: &str) -> Result<T> {
    let val = parse_toml(input)?;
    serde_json::from_value(val).map_err(CaeError::JsonParse)
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct PathStep {
    key: String,
    array_index: Option<usize>,
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    fn err(&self, message: impl Into<String>) -> CaeError {
        CaeError::TomlParse {
            line: self.line,
            message: message.into(),
        }
    }

    fn err_at(&self, line: usize, message: impl Into<String>) -> CaeError {
        CaeError::TomlParse {
            line,
            message: message.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn starts_with(&self, s: &str) -> bool {
        self.src[self.pos..].starts_with(s)
    }

    fn advance_byte(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
        }
        Some(b)
    }

    fn advance_char(&mut self) -> Option<char> {
        let ch = self.src[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
        }
        Some(ch)
    }

    fn skip_inline_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
    }

    fn skip_comment_to_eol(&mut self) {
        if self.peek() == Some(b'#') {
            while let Some(b) = self.peek() {
                if b == b'\n' {
                    break;
                }
                self.pos += 1;
            }
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r') => {
                    self.pos += 1;
                }
                Some(b'\n') => {
                    self.pos += 1;
                    self.line += 1;
                }
                Some(b'#') => self.skip_comment_to_eol(),
                _ => break,
            }
        }
    }

    fn expect_line_end(&mut self) -> Result<()> {
        self.skip_inline_ws();
        self.skip_comment_to_eol();
        match self.peek() {
            None => Ok(()),
            Some(b'\n') => {
                self.advance_byte();
                Ok(())
            }
            Some(b'\r') => {
                self.pos += 1;
                if self.peek() == Some(b'\n') {
                    self.advance_byte();
                }
                Ok(())
            }
            Some(other) => Err(self.err(format!(
                "unexpected trailing token starting with '{}'",
                other as char
            ))),
        }
    }

    fn parse_document(&mut self) -> Result<Value> {
        let mut root = Map::new();
        let mut current_table: Vec<PathStep> = Vec::new();
        let mut explicit_tables: BTreeSet<Vec<PathStep>> = BTreeSet::new();
        let mut array_tables: BTreeSet<Vec<PathStep>> = BTreeSet::new();

        loop {
            self.skip_ws_and_comments();
            let Some(b) = self.peek() else {
                break;
            };
            if b == b'[' {
                let header_line = self.line;
                let is_array = self.peek_at(1) == Some(b'[');
                if is_array {
                    self.pos += 2;
                } else {
                    self.pos += 1;
                }
                let keys = self.parse_dotted_key()?;
                self.skip_inline_ws();
                if is_array {
                    if !self.starts_with("]]") {
                        return Err(self.err("expected ']]' to close array-of-tables header"));
                    }
                    self.pos += 2;
                } else {
                    if self.peek() != Some(b']') {
                        return Err(self.err("expected ']' to close table header"));
                    }
                    self.pos += 1;
                }
                self.expect_line_end()?;
                current_table = select_or_create_table(
                    &mut root,
                    &keys,
                    is_array,
                    header_line,
                    &mut explicit_tables,
                    &mut array_tables,
                )?;
            } else {
                let key_line = self.line;
                let keys = self.parse_dotted_key()?;
                self.skip_inline_ws();
                if self.peek() != Some(b'=') {
                    return Err(self.err_at(key_line, "expected '=' after key"));
                }
                self.pos += 1;
                self.skip_inline_ws();
                let val = self.parse_value()?;
                self.expect_line_end()?;
                let target = resolve_table_mut(&mut root, &current_table, key_line)?;
                insert_dotted_key(target, &keys, val, key_line)?;
            }
        }

        Ok(Value::Object(root))
    }

    fn parse_dotted_key(&mut self) -> Result<Vec<String>> {
        let mut keys = Vec::new();
        loop {
            self.skip_inline_ws();
            let seg = self.parse_key_segment()?;
            keys.push(seg);
            self.skip_inline_ws();
            if self.peek() == Some(b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(keys)
    }

    fn parse_key_segment(&mut self) -> Result<String> {
        match self.peek() {
            Some(b'"') => self.parse_basic_string_single_line(),
            Some(b'\'') => self.parse_literal_string_single_line(),
            Some(_) => {
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.pos == start {
                    return Err(self.err("expected key"));
                }
                Ok(self.src[start..self.pos].to_string())
            }
            None => Err(self.err("unexpected end of input while parsing key")),
        }
    }

    fn parse_value(&mut self) -> Result<Value> {
        self.skip_inline_ws();
        let Some(b) = self.peek() else {
            return Err(self.err("expected value"));
        };
        match b {
            b'"' => {
                if self.starts_with("\"\"\"") {
                    self.parse_multiline_basic_string().map(Value::String)
                } else {
                    self.parse_basic_string_single_line().map(Value::String)
                }
            }
            b'\'' => {
                if self.starts_with("'''") {
                    self.parse_multiline_literal_string().map(Value::String)
                } else {
                    self.parse_literal_string_single_line().map(Value::String)
                }
            }
            b'[' => self.parse_array(),
            b'{' => self.parse_inline_table(),
            _ => self.parse_scalar_token(),
        }
    }

    fn parse_basic_string_single_line(&mut self) -> Result<String> {
        let start_line = self.line;
        if self.advance_byte() != Some(b'"') {
            return Err(self.err_at(start_line, "expected '\"'"));
        }
        let mut out = String::new();
        loop {
            let Some(ch) = self.advance_char() else {
                return Err(self.err_at(start_line, "unterminated basic string"));
            };
            match ch {
                '"' => return Ok(out),
                '\n' | '\r' => {
                    return Err(self.err_at(start_line, "newline not allowed in single-line string"));
                }
                '\\' => {
                    let esc = self.parse_escape(false)?;
                    if let Some(c) = esc {
                        out.push(c);
                    }
                }
                c => out.push(c),
            }
        }
    }

    fn parse_multiline_basic_string(&mut self) -> Result<String> {
        let start_line = self.line;
        self.pos += 3;
        // Strip immediate newline after opening delimiter per TOML spec.
        if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
            self.pos += 2;
            self.line += 1;
        } else if self.peek() == Some(b'\n') {
            self.pos += 1;
            self.line += 1;
        }

        let mut out = String::new();
        loop {
            if self.starts_with("\"\"\"") {
                self.pos += 3;
                // Handle 4 or 5 consecutive quotes at the closing delimiter.
                let mut extra = 0usize;
                while self.peek() == Some(b'"') && extra < 2 {
                    self.pos += 1;
                    out.push('"');
                    extra += 1;
                }
                return Ok(out);
            }
            let Some(ch) = self.advance_char() else {
                return Err(self.err_at(start_line, "unterminated multi-line basic string"));
            };
            if ch == '\\' {
                if let Some(c) = self.parse_escape(true)? {
                    out.push(c);
                }
            } else if ch == '\r' && self.peek() == Some(b'\n') {
                // Normalize CRLF to LF inside multiline strings.
                self.advance_byte();
                out.push('\n');
            } else {
                out.push(ch);
            }
        }
    }

    fn parse_escape(&mut self, multiline: bool) -> Result<Option<char>> {
        let Some(ch) = self.advance_char() else {
            return Err(self.err("unterminated escape sequence"));
        };
        match ch {
            '"' => Ok(Some('"')),
            '\\' => Ok(Some('\\')),
            'b' => Ok(Some('\u{0008}')),
            'f' => Ok(Some('\u{000C}')),
            'n' => Ok(Some('\n')),
            'r' => Ok(Some('\r')),
            't' => Ok(Some('\t')),
            'u' => self.parse_unicode_escape(4).map(Some),
            'U' => self.parse_unicode_escape(8).map(Some),
            ' ' | '\t' | '\r' | '\n' if multiline => {
                // Line-ending backslash trims all whitespace & newlines until next non-ws char.
                let mut saw_nl = ch == '\n';
                if ch == '\r' && self.peek() == Some(b'\n') {
                    self.advance_byte();
                    saw_nl = true;
                }
                while let Some(b) = self.peek() {
                    match b {
                        b' ' | b'\t' | b'\r' => {
                            self.pos += 1;
                        }
                        b'\n' => {
                            self.advance_byte();
                            saw_nl = true;
                        }
                        _ => break,
                    }
                }
                if !saw_nl {
                    return Err(self.err("invalid line-ending backslash escape without newline"));
                }
                Ok(None)
            }
            other => Err(self.err(format!("unsupported escape sequence '\\{other}'"))),
        }
    }

    fn parse_unicode_escape(&mut self, digits: usize) -> Result<char> {
        let start = self.pos;
        if self.pos + digits > self.bytes.len() {
            return Err(self.err("truncated unicode escape sequence"));
        }
        let hex = &self.src[start..start + digits];
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(self.err(format!("invalid unicode escape '{hex}'")));
        }
        self.pos += digits;
        let code = u32::from_str_radix(hex, 16)
            .map_err(|_| self.err(format!("invalid unicode code point '{hex}'")))?;
        char::from_u32(code).ok_or_else(|| self.err(format!("invalid unicode scalar U+{hex}")))
    }

    fn parse_literal_string_single_line(&mut self) -> Result<String> {
        let start_line = self.line;
        if self.advance_byte() != Some(b'\'') {
            return Err(self.err_at(start_line, "expected '\''"));
        }
        let start = self.pos;
        while let Some(b) = self.peek() {
            match b {
                b'\'' => {
                    let s = self.src[start..self.pos].to_string();
                    self.pos += 1;
                    return Ok(s);
                }
                b'\n' | b'\r' => {
                    return Err(
                        self.err_at(start_line, "newline not allowed in single-line literal string")
                    );
                }
                _ => self.pos += 1,
            }
        }
        Err(self.err_at(start_line, "unterminated literal string"))
    }

    fn parse_multiline_literal_string(&mut self) -> Result<String> {
        let start_line = self.line;
        self.pos += 3;
        if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
            self.pos += 2;
            self.line += 1;
        } else if self.peek() == Some(b'\n') {
            self.pos += 1;
            self.line += 1;
        }

        let mut out = String::new();
        loop {
            if self.starts_with("'''") {
                self.pos += 3;
                let mut extra = 0usize;
                while self.peek() == Some(b'\'') && extra < 2 {
                    self.pos += 1;
                    out.push('\'');
                    extra += 1;
                }
                return Ok(out);
            }
            let Some(ch) = self.advance_char() else {
                return Err(self.err_at(start_line, "unterminated multi-line literal string"));
            };
            if ch == '\r' && self.peek() == Some(b'\n') {
                self.advance_byte();
                out.push('\n');
            } else {
                out.push(ch);
            }
        }
    }

    fn parse_array(&mut self) -> Result<Value> {
        let start_line = self.line;
        self.pos += 1; // consume '['
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            match self.peek() {
                None => return Err(self.err_at(start_line, "unterminated array")),
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                Some(_) => {
                    let v = self.parse_value()?;
                    items.push(v);
                    self.skip_ws_and_comments();
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                        }
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(Value::Array(items));
                        }
                        None => return Err(self.err_at(start_line, "unterminated array")),
                        Some(other) => {
                            return Err(self.err(format!(
                                "expected ',' or ']' in array, found '{}'",
                                other as char
                            )));
                        }
                    }
                }
            }
        }
    }

    fn parse_inline_table(&mut self) -> Result<Value> {
        let start_line = self.line;
        self.pos += 1; // consume '{'
        let mut map = Map::new();
        self.skip_inline_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_inline_ws();
            let key_line = self.line;
            let keys = self.parse_dotted_key()?;
            self.skip_inline_ws();
            if self.peek() != Some(b'=') {
                return Err(self.err_at(key_line, "expected '=' in inline table"));
            }
            self.pos += 1;
            self.skip_inline_ws();
            let val = self.parse_value()?;
            insert_dotted_key(&mut map, &keys, val, key_line)?;
            self.skip_inline_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Object(map));
                }
                None => return Err(self.err_at(start_line, "unterminated inline table")),
                Some(b'\n' | b'\r') => {
                    return Err(self.err_at(start_line, "unterminated inline table (newline)"));
                }
                Some(other) => {
                    return Err(self.err(format!(
                        "expected ',' or '}}' in inline table, found '{}'",
                        other as char
                    )));
                }
            }
        }
    }

    fn parse_scalar_token(&mut self) -> Result<Value> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(
                b,
                b' ' | b'\t' | b'\r' | b'\n' | b'#' | b',' | b']' | b'}'
            ) {
                break;
            }
            self.pos += 1;
        }
        let tok = &self.src[start..self.pos];
        if tok.is_empty() {
            return Err(self.err("expected value"));
        }
        match tok {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            "nan" | "+nan" | "-nan" | "inf" | "+inf" | "-inf" => {
                Err(self.err(format!("non-finite float '{tok}' is not supported")))
            }
            _ => self.parse_number(tok),
        }
    }

    fn parse_number(&self, raw: &str) -> Result<Value> {
        if raw.starts_with('_') || raw.ends_with('_') || raw.contains("__") {
            return Err(self.err(format!("invalid underscore placement in number '{raw}'")));
        }

        // Prefixed integer literals: 0x, 0o, 0b
        if let Some(hex) = raw.strip_prefix("0x") {
            let clean = strip_radix_underscores(hex, 16)
                .ok_or_else(|| self.err(format!("invalid hex integer '{raw}'")))?;
            let n = i64::from_str_radix(&clean, 16)
                .map_err(|_| self.err(format!("invalid hex integer '{raw}'")))?;
            return Ok(Value::Number(Number::from(n)));
        }
        if let Some(oct) = raw.strip_prefix("0o") {
            let clean = strip_radix_underscores(oct, 8)
                .ok_or_else(|| self.err(format!("invalid octal integer '{raw}'")))?;
            let n = i64::from_str_radix(&clean, 8)
                .map_err(|_| self.err(format!("invalid octal integer '{raw}'")))?;
            return Ok(Value::Number(Number::from(n)));
        }
        if let Some(bin) = raw.strip_prefix("0b") {
            let clean = strip_radix_underscores(bin, 2)
                .ok_or_else(|| self.err(format!("invalid binary integer '{raw}'")))?;
            let n = i64::from_str_radix(&clean, 2)
                .map_err(|_| self.err(format!("invalid binary integer '{raw}'")))?;
            return Ok(Value::Number(Number::from(n)));
        }

        let is_float = raw.contains('.') || raw.contains('e') || raw.contains('E');
        let clean = strip_decimal_underscores(raw)
            .ok_or_else(|| self.err(format!("invalid number '{raw}'")))?;
        if is_float {
            let f: f64 = clean
                .parse()
                .map_err(|_| self.err(format!("invalid float '{raw}'")))?;
            if !f.is_finite() {
                return Err(self.err(format!("non-finite float '{raw}'")));
            }
            let num = Number::from_f64(f)
                .ok_or_else(|| self.err(format!("non-representable float '{raw}'")))?;
            Ok(Value::Number(num))
        } else if let Ok(n) = clean.parse::<i64>() {
            Ok(Value::Number(Number::from(n)))
        } else if let Ok(n) = clean.parse::<u64>() {
            Ok(Value::Number(Number::from(n)))
        } else {
            Err(self.err(format!("invalid integer '{raw}'")))
        }
    }
}

fn strip_radix_underscores(s: &str, radix: u32) -> Option<String> {
    if s.is_empty() || s.starts_with('_') || s.ends_with('_') {
        return None;
    }
    let mut out = String::with_capacity(s.len());
    let mut prev_underscore = false;
    for ch in s.chars() {
        if ch == '_' {
            if prev_underscore {
                return None;
            }
            prev_underscore = true;
        } else if ch.is_digit(radix) {
            out.push(ch);
            prev_underscore = false;
        } else {
            return None;
        }
    }
    (!out.is_empty()).then_some(out)
}

fn strip_decimal_underscores(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'_' {
            let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
            let next_digit = i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
            if !prev_digit || !next_digit {
                return None;
            }
        } else {
            out.push(b as char);
        }
    }
    Some(out)
}

fn select_or_create_table(
    root: &mut Map<String, Value>,
    keys: &[String],
    is_array: bool,
    line: usize,
    explicit_tables: &mut BTreeSet<Vec<PathStep>>,
    array_tables: &mut BTreeSet<Vec<PathStep>>,
) -> Result<Vec<PathStep>> {
    if keys.is_empty() {
        return Err(CaeError::TomlParse {
            line,
            message: "empty table header".into(),
        });
    }

    let mut cur = root;
    let mut resolved: Vec<PathStep> = Vec::with_capacity(keys.len());

    for seg in &keys[..keys.len() - 1] {
        if !cur.contains_key(seg) {
            cur.insert(seg.clone(), Value::Object(Map::new()));
        }
        let next = cur.get_mut(seg).ok_or_else(|| CaeError::TomlParse {
            line,
            message: format!("missing intermediate table '{seg}'"),
        })?;
        match next {
            Value::Object(obj) => {
                resolved.push(PathStep {
                    key: seg.clone(),
                    array_index: None,
                });
                cur = obj;
            }
            Value::Array(arr) => {
                let idx = arr.len().checked_sub(1).ok_or_else(|| CaeError::TomlParse {
                    line,
                    message: format!("empty array-of-tables '{seg}'"),
                })?;
                let last_obj = arr
                    .get_mut(idx)
                    .and_then(Value::as_object_mut)
                    .ok_or_else(|| CaeError::TomlParse {
                        line,
                        message: format!("'{seg}' is an array of non-tables"),
                    })?;
                resolved.push(PathStep {
                    key: seg.clone(),
                    array_index: Some(idx),
                });
                cur = last_obj;
            }
            _ => {
                return Err(CaeError::TomlParse {
                    line,
                    message: format!("cannot define sub-table under non-table key '{seg}'"),
                });
            }
        }
    }

    let last = &keys[keys.len() - 1];
    if is_array {
        let mut array_id = resolved.clone();
        array_id.push(PathStep {
            key: last.clone(),
            array_index: None,
        });
        match cur.get_mut(last) {
            None => {
                cur.insert(last.clone(), Value::Array(vec![Value::Object(Map::new())]));
                array_tables.insert(array_id);
                resolved.push(PathStep {
                    key: last.clone(),
                    array_index: Some(0),
                });
            }
            Some(Value::Array(arr)) => {
                if !array_tables.contains(&array_id) {
                    return Err(CaeError::TomlParse {
                        line,
                        message: format!(
                            "cannot append [[{last}]] to a static inline array"
                        ),
                    });
                }
                let idx = arr.len();
                arr.push(Value::Object(Map::new()));
                resolved.push(PathStep {
                    key: last.clone(),
                    array_index: Some(idx),
                });
            }
            Some(_) => {
                return Err(CaeError::TomlParse {
                    line,
                    message: format!(
                        "array-of-tables '[[{last}]]' conflicts with existing non-array entry"
                    ),
                });
            }
        }
    } else {
        resolved.push(PathStep {
            key: last.clone(),
            array_index: None,
        });
        if explicit_tables.contains(&resolved) {
            return Err(CaeError::TomlParse {
                line,
                message: format!("duplicate table header '[{}]'", keys.join(".")),
            });
        }
        match cur.get(last) {
            None => {
                cur.insert(last.clone(), Value::Object(Map::new()));
            }
            Some(Value::Object(_)) => {}
            Some(_) => {
                return Err(CaeError::TomlParse {
                    line,
                    message: format!(
                        "table '[{}]' conflicts with existing non-table value",
                        keys.join(".")
                    ),
                });
            }
        }
        explicit_tables.insert(resolved.clone());
    }

    Ok(resolved)
}

fn resolve_table_mut<'a>(
    root: &'a mut Map<String, Value>,
    path: &[PathStep],
    line: usize,
) -> Result<&'a mut Map<String, Value>> {
    let mut cur = root;
    for step in path {
        let entry = cur.get_mut(&step.key).ok_or_else(|| CaeError::TomlParse {
            line,
            message: format!("internal table path error at '{}'", step.key),
        })?;
        match (entry, step.array_index) {
            (Value::Object(obj), None) => cur = obj,
            (Value::Array(arr), Some(idx)) => {
                cur = arr
                    .get_mut(idx)
                    .and_then(Value::as_object_mut)
                    .ok_or_else(|| CaeError::TomlParse {
                        line,
                        message: format!("internal array-of-tables error at '{}[{idx}]'", step.key),
                    })?;
            }
            _ => {
                return Err(CaeError::TomlParse {
                    line,
                    message: format!("mismatched table kind at '{}'", step.key),
                });
            }
        }
    }
    Ok(cur)
}

fn insert_dotted_key(
    table: &mut Map<String, Value>,
    keys: &[String],
    val: Value,
    line: usize,
) -> Result<()> {
    if keys.is_empty() {
        return Err(CaeError::TomlParse {
            line,
            message: "empty key".into(),
        });
    }
    let mut cur = table;
    for seg in &keys[..keys.len() - 1] {
        if !cur.contains_key(seg) {
            cur.insert(seg.clone(), Value::Object(Map::new()));
        }
        cur = cur
            .get_mut(seg)
            .and_then(Value::as_object_mut)
            .ok_or_else(|| CaeError::TomlParse {
                line,
                message: format!("cannot set dotted key under non-table '{seg}'"),
            })?;
    }
    let last = &keys[keys.len() - 1];
    if cur.contains_key(last) {
        return Err(CaeError::TomlParse {
            line,
            message: format!("duplicate key '{last}'"),
        });
    }
    cur.insert(last.clone(), val);
    Ok(())
}
