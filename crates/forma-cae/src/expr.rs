//! Single-source declarative `Physics Hook` expression IR, validator, and
//! zero-allocation Rust evaluator for the `Screening Solver` and codegen backends.

use crate::error::{CaeError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::PI;

const MAX_AST_DEPTH: usize = 64;

/// Active `Physics Hook` configuration variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookVariant {
    Baseline,
    Variant,
}

impl HookVariant {
    /// Short lowercase identifier used in filenames and generated symbols.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Variant => "variant",
        }
    }
}

/// Runtime evaluation point for a `Physics Hook` (SI units).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HookEvalContext {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub r: f64,
    pub t: f64,
    pub temp: f64,
    pub p: f64,
    pub u: f64,
    pub v: f64,
    pub w: f64,
}

impl HookEvalContext {
    /// Construct a context at spatial position `[x, y, z]` with cylindrical radius `r = hypot(x, y)`.
    pub fn from_position(pos: [f64; 3]) -> Self {
        Self {
            x: pos[0],
            y: pos[1],
            z: pos[2],
            r: pos[0].hypot(pos[1]),
            ..Self::default()
        }
    }

    pub fn with_radial(mut self, r: f64) -> Self {
        self.r = r;
        self
    }

    pub fn with_time(mut self, t: f64) -> Self {
        self.t = t;
        self
    }

    pub fn with_temperature(mut self, temp: f64) -> Self {
        self.temp = temp;
        self
    }

    pub fn with_pressure(mut self, p: f64) -> Self {
        self.p = p;
        self
    }

    pub fn with_velocity(mut self, vel: [f64; 3]) -> Self {
        self.u = vel[0];
        self.v = vel[1];
        self.w = vel[2];
        self
    }
}

/// Built-in spatial, temporal, and field variables exposed to `Physics Hook` expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookVar {
    X,
    Y,
    Z,
    R,
    T,
    Temp,
    P,
    U,
    V,
    W,
}

impl HookVar {
    fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    fn eval(self, ctx: &HookEvalContext) -> f64 {
        match self {
            Self::X => ctx.x,
            Self::Y => ctx.y,
            Self::Z => ctx.z,
            Self::R => ctx.r,
            Self::T => ctx.t,
            Self::Temp => ctx.temp,
            Self::P => ctx.p,
            Self::U => ctx.u,
            Self::V => ctx.v,
            Self::W => ctx.w,
        }
    }
}

/// Unary arithmetic operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Pos,
}

/// Binary arithmetic operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

/// Comparison operator for `if(...)` conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

/// Logical binary operator for compound `if(...)` conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicalOp {
    And,
    Or,
}

/// Supported pure math functions (portable across Rust, C `math.h`, and OpenFOAM `Foam::`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathFn {
    Sqrt,
    Abs,
    Sin,
    Cos,
    Exp,
    Ln,
    Pow,
    Min,
    Max,
    Clamp,
}

impl MathFn {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "sqrt" => Some(Self::Sqrt),
            "abs" => Some(Self::Abs),
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "exp" => Some(Self::Exp),
            "ln" => Some(Self::Ln),
            "pow" => Some(Self::Pow),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "clamp" => Some(Self::Clamp),
            _ => None,
        }
    }

    pub fn arity(self) -> usize {
        match self {
            Self::Sqrt | Self::Abs | Self::Sin | Self::Cos | Self::Exp | Self::Ln => 1,
            Self::Pow | Self::Min | Self::Max => 2,
            Self::Clamp => 3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Sqrt => "sqrt",
            Self::Abs => "abs",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Exp => "exp",
            Self::Ln => "ln",
            Self::Pow => "pow",
            Self::Min => "min",
            Self::Max => "max",
            Self::Clamp => "clamp",
        }
    }
}

/// Type-checked boolean expression AST node.
#[derive(Debug, Clone, PartialEq)]
pub enum BoolExpr {
    Compare {
        op: CompareOp,
        lhs: Box<HookExpr>,
        rhs: Box<HookExpr>,
    },
    Logical {
        op: LogicalOp,
        lhs: Box<BoolExpr>,
        rhs: Box<BoolExpr>,
    },
    Not(Box<BoolExpr>),
}

/// Type-checked numeric expression AST node.
#[derive(Debug, Clone, PartialEq)]
pub enum HookExpr {
    Number(f64),
    Pi,
    Var(HookVar),
    Param {
        name: String,
        index: usize,
    },
    Unary {
        op: UnaryOp,
        expr: Box<HookExpr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<HookExpr>,
        rhs: Box<HookExpr>,
    },
    Call {
        func: MathFn,
        args: Vec<HookExpr>,
    },
    If {
        cond: Box<BoolExpr>,
        then_branch: Box<HookExpr>,
        else_branch: Box<HookExpr>,
    },
}

/// Compiled, validated expression ready for zero-allocation Rust evaluation and C/C++ codegen.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledExpr {
    source: String,
    root: HookExpr,
    param_names: Vec<String>,
    param_values: Vec<f64>,
    used_vars: u16,
}

impl CompiledExpr {
    /// Parse, validate, and compile a numeric expression against the given named parameters.
    pub fn parse_and_compile(source: &str, params: &BTreeMap<String, f64>) -> Result<Self> {
        if source.trim().is_empty() {
            return Err(CaeError::Expr("expression must not be empty".into()));
        }

        let mut param_names = Vec::with_capacity(params.len());
        let mut param_values = Vec::with_capacity(params.len());
        let mut param_index = BTreeMap::new();

        for (name, &value) in params {
            validate_param(name, value)?;
            let idx = param_names.len();
            param_names.push(name.clone());
            param_values.push(value);
            param_index.insert(name.as_str(), idx);
        }

        let tokens = tokenize(source)?;
        let mut parser = Parser {
            tokens: &tokens,
            pos: 0,
            param_index: &param_index,
            param_values: &param_values,
            used_vars: 0,
            depth: 0,
        };

        let root = match parser.parse_or()? {
            TypedExpr::Num(expr) => expr,
            TypedExpr::Bool(_) => {
                return Err(CaeError::Expr(
                    "top-level Physics Hook expression must evaluate to a number, not a boolean"
                        .into(),
                ));
            }
        };

        if let Some(tok) = parser.peek() {
            return Err(CaeError::Expr(format!(
                "unexpected trailing token {:?} at byte {}",
                tok.kind, tok.pos
            )));
        }

        let used_vars = parser.used_vars;

        Ok(Self {
            source: source.to_string(),
            root,
            param_names,
            param_values,
            used_vars,
        })
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn ast(&self) -> &HookExpr {
        &self.root
    }

    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    pub fn param_values(&self) -> &[f64] {
        &self.param_values
    }

    /// Returns true if the expression references the given built-in variable.
    pub fn uses_var(&self, var: HookVar) -> bool {
        (self.used_vars & var.bit()) != 0
    }

    /// Evaluate the compiled expression with zero dynamic heap allocation.
    #[inline]
    pub fn eval(&self, ctx: &HookEvalContext) -> f64 {
        eval_num(&self.root, &self.param_values, ctx)
    }

    /// Evaluate and verify the output is finite.
    pub fn eval_checked(&self, ctx: &HookEvalContext) -> Result<f64> {
        let val = self.eval(ctx);
        if !val.is_finite() {
            return Err(CaeError::Expr(format!(
                "Physics Hook expression '{}' evaluated to non-finite value {val}",
                self.source
            )));
        }
        Ok(val)
    }
}

pub fn is_valid_hook_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub fn is_valid_c_ident(name: &str) -> bool {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

pub fn is_reserved_name(name: &str) -> bool {
    matches!(
        name,
        "x" | "y"
            | "z"
            | "r"
            | "t"
            | "T"
            | "temp"
            | "p"
            | "u"
            | "v"
            | "w"
            | "pi"
            | "if"
            | "sqrt"
            | "abs"
            | "sin"
            | "cos"
            | "exp"
            | "ln"
            | "pow"
            | "min"
            | "max"
            | "clamp"
            | "nan"
            | "NaN"
            | "inf"
            | "Inf"
            | "INFINITY"
            | "NAN"
    )
}

pub fn validate_param(name: &str, value: f64) -> Result<()> {
    if !is_valid_c_ident(name) {
        return Err(CaeError::Expr(format!(
            "parameter name '{name}' must be a valid identifier ([A-Za-z_][A-Za-z0-9_]*)"
        )));
    }
    if is_reserved_name(name) {
        return Err(CaeError::Expr(format!(
            "parameter name '{name}' shadows a built-in variable, constant, or function"
        )));
    }
    if !value.is_finite() {
        return Err(CaeError::Expr(format!(
            "parameter '{name}' must be finite, got {value}"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    NotEq,
    AndAnd,
    OrOr,
    Bang,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokenKind,
    pos: usize,
}

fn tokenize(input: &str) -> Result<Vec<Token>> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        let start = i;
        if b.is_ascii_digit() || (b == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) {
            let mut has_dot = b == b'.';
            i += 1;
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if !has_dot && i < len && bytes[i] == b'.' {
                has_dot = true;
                i += 1;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let _ = has_dot;
            if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                i += 1;
                if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                let exp_start = i;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i == exp_start {
                    return Err(CaeError::Expr(format!(
                        "malformed scientific notation literal at byte {start}"
                    )));
                }
            }
            // Reject identifier characters immediately glued to a number (e.g., `12abc`).
            if i < len && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' || bytes[i] == b'.') {
                return Err(CaeError::Expr(format!(
                    "invalid numeric literal starting at byte {start}"
                )));
            }
            let slice = &input[start..i];
            let val: f64 = slice.parse().map_err(|_| {
                CaeError::Expr(format!(
                    "failed to parse numeric literal '{slice}' at byte {start}"
                ))
            })?;
            if !val.is_finite() {
                return Err(CaeError::Expr(format!(
                    "non-finite numeric literal '{slice}' at byte {start}"
                )));
            }
            tokens.push(Token {
                kind: TokenKind::Number(val),
                pos: start,
            });
            continue;
        }

        if b.is_ascii_alphabetic() || b == b'_' {
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = input[start..i].to_string();
            tokens.push(Token {
                kind: TokenKind::Ident(ident),
                pos: start,
            });
            continue;
        }

        match b {
            b'+' => {
                tokens.push(Token { kind: TokenKind::Plus, pos: start });
                i += 1;
            }
            b'-' => {
                tokens.push(Token { kind: TokenKind::Minus, pos: start });
                i += 1;
            }
            b'*' => {
                if i + 1 < len && bytes[i + 1] == b'*' {
                    tokens.push(Token { kind: TokenKind::Caret, pos: start });
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Star, pos: start });
                    i += 1;
                }
            }
            b'/' => {
                tokens.push(Token { kind: TokenKind::Slash, pos: start });
                i += 1;
            }
            b'^' => {
                tokens.push(Token { kind: TokenKind::Caret, pos: start });
                i += 1;
            }
            b'(' => {
                tokens.push(Token { kind: TokenKind::LParen, pos: start });
                i += 1;
            }
            b')' => {
                tokens.push(Token { kind: TokenKind::RParen, pos: start });
                i += 1;
            }
            b',' => {
                tokens.push(Token { kind: TokenKind::Comma, pos: start });
                i += 1;
            }
            b'<' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    tokens.push(Token { kind: TokenKind::Le, pos: start });
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Lt, pos: start });
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    tokens.push(Token { kind: TokenKind::Ge, pos: start });
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Gt, pos: start });
                    i += 1;
                }
            }
            b'=' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    tokens.push(Token { kind: TokenKind::EqEq, pos: start });
                    i += 2;
                } else {
                    return Err(CaeError::Expr(format!(
                        "unexpected '=' at byte {start}; use '==' for equality"
                    )));
                }
            }
            b'!' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    tokens.push(Token { kind: TokenKind::NotEq, pos: start });
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Bang, pos: start });
                    i += 1;
                }
            }
            b'&' => {
                if i + 1 < len && bytes[i + 1] == b'&' {
                    tokens.push(Token { kind: TokenKind::AndAnd, pos: start });
                    i += 2;
                } else {
                    return Err(CaeError::Expr(format!(
                        "unexpected '&' at byte {start}; use '&&' for logical AND"
                    )));
                }
            }
            b'|' => {
                if i + 1 < len && bytes[i + 1] == b'|' {
                    tokens.push(Token { kind: TokenKind::OrOr, pos: start });
                    i += 2;
                } else {
                    return Err(CaeError::Expr(format!(
                        "unexpected '|' at byte {start}; use '||' for logical OR"
                    )));
                }
            }
            other => {
                return Err(CaeError::Expr(format!(
                    "disallowed character '{}' at byte {start}",
                    other as char
                )));
            }
        }
    }

    Ok(tokens)
}

enum TypedExpr {
    Num(HookExpr),
    Bool(BoolExpr),
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    param_index: &'a BTreeMap<&'a str, usize>,
    param_values: &'a [f64],
    used_vars: u16,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<&'a Token> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn enter_depth(&mut self) -> Result<()> {
        self.depth += 1;
        if self.depth > MAX_AST_DEPTH {
            return Err(CaeError::Expr(format!(
                "expression nesting exceeds maximum depth ({MAX_AST_DEPTH})"
            )));
        }
        Ok(())
    }

    fn leave_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn expect_num(expr: TypedExpr, context: &str) -> Result<HookExpr> {
        match expr {
            TypedExpr::Num(n) => Ok(n),
            TypedExpr::Bool(_) => Err(CaeError::Expr(format!(
                "expected numeric expression {context}, got boolean"
            ))),
        }
    }

    fn expect_bool(expr: TypedExpr, context: &str) -> Result<BoolExpr> {
        match expr {
            TypedExpr::Bool(b) => Ok(b),
            TypedExpr::Num(_) => Err(CaeError::Expr(format!(
                "expected boolean comparison {context}, got numeric expression"
            ))),
        }
    }

    fn parse_or(&mut self) -> Result<TypedExpr> {
        self.enter_depth()?;
        let mut lhs = self.parse_and()?;
        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::OrOr)) {
            self.next();
            let lhs_b = Self::expect_bool(lhs, "before '||'")?;
            let rhs_b = Self::expect_bool(self.parse_and()?, "after '||'")?;
            lhs = TypedExpr::Bool(BoolExpr::Logical {
                op: LogicalOp::Or,
                lhs: Box::new(lhs_b),
                rhs: Box::new(rhs_b),
            });
        }
        self.leave_depth();
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<TypedExpr> {
        let mut lhs = self.parse_not()?;
        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::AndAnd)) {
            self.next();
            let lhs_b = Self::expect_bool(lhs, "before '&&'")?;
            let rhs_b = Self::expect_bool(self.parse_not()?, "after '&&'")?;
            lhs = TypedExpr::Bool(BoolExpr::Logical {
                op: LogicalOp::And,
                lhs: Box::new(lhs_b),
                rhs: Box::new(rhs_b),
            });
        }
        Ok(lhs)
    }

    fn parse_not(&mut self) -> Result<TypedExpr> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Bang)) {
            self.next();
            self.enter_depth()?;
            let inner = Self::expect_bool(self.parse_not()?, "after '!'")?;
            self.leave_depth();
            return Ok(TypedExpr::Bool(BoolExpr::Not(Box::new(inner))));
        }
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Result<TypedExpr> {
        let lhs = self.parse_add()?;
        let op = match self.peek().map(|t| &t.kind) {
            Some(TokenKind::Lt) => Some(CompareOp::Lt),
            Some(TokenKind::Le) => Some(CompareOp::Le),
            Some(TokenKind::Gt) => Some(CompareOp::Gt),
            Some(TokenKind::Ge) => Some(CompareOp::Ge),
            Some(TokenKind::EqEq) => Some(CompareOp::Eq),
            Some(TokenKind::NotEq) => Some(CompareOp::Ne),
            _ => None,
        };
        if let Some(cmp) = op {
            self.next();
            let lhs_num = Self::expect_num(lhs, "on left side of comparison")?;
            let rhs_num = Self::expect_num(self.parse_add()?, "on right side of comparison")?;
            // Reject chained comparisons like `0 < x < 1` explicitly.
            if matches!(
                self.peek().map(|t| &t.kind),
                Some(
                    TokenKind::Lt
                        | TokenKind::Le
                        | TokenKind::Gt
                        | TokenKind::Ge
                        | TokenKind::EqEq
                        | TokenKind::NotEq
                )
            ) {
                return Err(CaeError::Expr(
                    "chained comparisons are not supported; combine with '&&'".into(),
                ));
            }
            return Ok(TypedExpr::Bool(BoolExpr::Compare {
                op: cmp,
                lhs: Box::new(lhs_num),
                rhs: Box::new(rhs_num),
            }));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<TypedExpr> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek().map(|t| &t.kind) {
                Some(TokenKind::Plus) => BinaryOp::Add,
                Some(TokenKind::Minus) => BinaryOp::Sub,
                _ => break,
            };
            self.next();
            let lhs_n = Self::expect_num(lhs, "before '+'/'-'")?;
            let rhs_n = Self::expect_num(self.parse_mul()?, "after '+'/'-'")?;
            lhs = TypedExpr::Num(HookExpr::Binary {
                op,
                lhs: Box::new(lhs_n),
                rhs: Box::new(rhs_n),
            });
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<TypedExpr> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek().map(|t| &t.kind) {
                Some(TokenKind::Star) => BinaryOp::Mul,
                Some(TokenKind::Slash) => BinaryOp::Div,
                _ => break,
            };
            self.next();
            let lhs_n = Self::expect_num(lhs, "before '*'/ '/'")?;
            let rhs_n = Self::expect_num(self.parse_unary()?, "after '*'/ '/'")?;
            if op == BinaryOp::Div {
                if let Some(const_denom) = try_eval_const(&rhs_n, self.param_values) {
                    if const_denom == 0.0 {
                        return Err(CaeError::Expr(
                            "division by constant zero is not allowed".into(),
                        ));
                    }
                }
            }
            lhs = TypedExpr::Num(HookExpr::Binary {
                op,
                lhs: Box::new(lhs_n),
                rhs: Box::new(rhs_n),
            });
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<TypedExpr> {
        match self.peek().map(|t| &t.kind) {
            Some(TokenKind::Minus) => {
                self.next();
                self.enter_depth()?;
                let inner = Self::expect_num(self.parse_unary()?, "after unary '-'")?;
                self.leave_depth();
                Ok(TypedExpr::Num(HookExpr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(inner),
                }))
            }
            Some(TokenKind::Plus) => {
                self.next();
                self.enter_depth()?;
                let inner = Self::expect_num(self.parse_unary()?, "after unary '+'")?;
                self.leave_depth();
                Ok(TypedExpr::Num(HookExpr::Unary {
                    op: UnaryOp::Pos,
                    expr: Box::new(inner),
                }))
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<TypedExpr> {
        let lhs = self.parse_primary()?;
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Caret)) {
            self.next();
            let lhs_n = Self::expect_num(lhs, "before '^'")?;
            let rhs_n = Self::expect_num(self.parse_unary()?, "after '^'")?;
            return Ok(TypedExpr::Num(HookExpr::Binary {
                op: BinaryOp::Pow,
                lhs: Box::new(lhs_n),
                rhs: Box::new(rhs_n),
            }));
        }
        Ok(lhs)
    }

    fn parse_primary(&mut self) -> Result<TypedExpr> {
        let Some(tok) = self.next() else {
            return Err(CaeError::Expr(
                "unexpected end of expression".into(),
            ));
        };

        match &tok.kind {
            TokenKind::Number(val) => Ok(TypedExpr::Num(HookExpr::Number(*val))),
            TokenKind::LParen => {
                let inner = self.parse_or()?;
                match self.next().map(|t| &t.kind) {
                    Some(TokenKind::RParen) => Ok(inner),
                    _ => Err(CaeError::Expr(format!(
                        "unclosed '(' opened at byte {}",
                        tok.pos
                    ))),
                }
            }
            TokenKind::Ident(name) => {
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                    self.next(); // consume '('
                    return self.parse_call(name, tok.pos);
                }
                self.resolve_identifier(name, tok.pos)
            }
            other => Err(CaeError::Expr(format!(
                "unexpected token {other:?} at byte {}",
                tok.pos
            ))),
        }
    }

    fn parse_call(&mut self, name: &str, pos: usize) -> Result<TypedExpr> {
        if name == "if" {
            let cond = Self::expect_bool(self.parse_or()?, "as first argument of if(...)")?;
            self.expect_comma("if(...)")?;
            let then_branch =
                Self::expect_num(self.parse_or()?, "as second argument of if(...)")?;
            self.expect_comma("if(...)")?;
            let else_branch =
                Self::expect_num(self.parse_or()?, "as third argument of if(...)")?;
            self.expect_rparen("if(...)", pos)?;
            return Ok(TypedExpr::Num(HookExpr::If {
                cond: Box::new(cond),
                then_branch: Box::new(then_branch),
                else_branch: Box::new(else_branch),
            }));
        }

        let Some(func) = MathFn::from_name(name) else {
            return Err(CaeError::Expr(format!(
                "unknown function '{name}' at byte {pos}"
            )));
        };

        let mut args = Vec::with_capacity(func.arity());
        if !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RParen)) {
            loop {
                let arg = Self::expect_num(self.parse_or()?, &format!("in call to {name}(...)"))?;
                args.push(arg);
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                    self.next();
                } else {
                    break;
                }
            }
        }
        self.expect_rparen(&format!("{name}(...)"), pos)?;

        if args.len() != func.arity() {
            return Err(CaeError::Expr(format!(
                "function '{name}' expects {} argument(s), got {}",
                func.arity(),
                args.len()
            )));
        }

        Ok(TypedExpr::Num(HookExpr::Call { func, args }))
    }

    fn expect_comma(&mut self, ctx: &str) -> Result<()> {
        match self.next().map(|t| &t.kind) {
            Some(TokenKind::Comma) => Ok(()),
            _ => Err(CaeError::Expr(format!("expected ',' in {ctx}"))),
        }
    }

    fn expect_rparen(&mut self, ctx: &str, open_pos: usize) -> Result<()> {
        match self.next().map(|t| &t.kind) {
            Some(TokenKind::RParen) => Ok(()),
            _ => Err(CaeError::Expr(format!(
                "expected ')' to close {ctx} started at byte {open_pos}"
            ))),
        }
    }

    fn resolve_identifier(&mut self, name: &str, pos: usize) -> Result<TypedExpr> {
        let builtin = match name {
            "x" => Some(HookVar::X),
            "y" => Some(HookVar::Y),
            "z" => Some(HookVar::Z),
            "r" => Some(HookVar::R),
            "t" => Some(HookVar::T),
            "T" | "temp" => Some(HookVar::Temp),
            "p" => Some(HookVar::P),
            "u" => Some(HookVar::U),
            "v" => Some(HookVar::V),
            "w" => Some(HookVar::W),
            _ => None,
        };
        if let Some(var) = builtin {
            self.used_vars |= var.bit();
            return Ok(TypedExpr::Num(HookExpr::Var(var)));
        }
        if name == "pi" {
            return Ok(TypedExpr::Num(HookExpr::Pi));
        }
        if let Some(&idx) = self.param_index.get(name) {
            return Ok(TypedExpr::Num(HookExpr::Param {
                name: name.to_string(),
                index: idx,
            }));
        }
        if matches!(name, "nan" | "NaN" | "NAN" | "inf" | "Inf" | "INFINITY") {
            return Err(CaeError::Expr(format!(
                "non-finite constant '{name}' is not allowed at byte {pos}"
            )));
        }
        Err(CaeError::Expr(format!(
            "unknown identifier '{name}' at byte {pos}"
        )))
    }
}

/// Attempt compile-time evaluation of a purely constant numeric subexpression.
fn try_eval_const(expr: &HookExpr, params: &[f64]) -> Option<f64> {
    match expr {
        HookExpr::Number(v) => Some(*v),
        HookExpr::Pi => Some(PI),
        HookExpr::Var(_) => None,
        HookExpr::Param { index, .. } => params.get(*index).copied(),
        HookExpr::Unary { op, expr } => {
            let v = try_eval_const(expr, params)?;
            Some(match op {
                UnaryOp::Neg => -v,
                UnaryOp::Pos => v,
            })
        }
        HookExpr::Binary { op, lhs, rhs } => {
            let l = try_eval_const(lhs, params)?;
            let r = try_eval_const(rhs, params)?;
            Some(match op {
                BinaryOp::Add => l + r,
                BinaryOp::Sub => l - r,
                BinaryOp::Mul => l * r,
                BinaryOp::Div => {
                    if r == 0.0 {
                        return None;
                    }
                    l / r
                }
                BinaryOp::Pow => l.powf(r),
            })
        }
        HookExpr::Call { func, args } => {
            let mut vals = [0.0f64; 3];
            for (slot, arg) in vals.iter_mut().zip(args.iter()) {
                *slot = try_eval_const(arg, params)?;
            }
            Some(eval_math_fn(*func, vals))
        }
        HookExpr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            let c = try_eval_const_bool(cond, params)?;
            if c {
                try_eval_const(then_branch, params)
            } else {
                try_eval_const(else_branch, params)
            }
        }
    }
}

fn try_eval_const_bool(expr: &BoolExpr, params: &[f64]) -> Option<bool> {
    match expr {
        BoolExpr::Compare { op, lhs, rhs } => {
            let l = try_eval_const(lhs, params)?;
            let r = try_eval_const(rhs, params)?;
            Some(eval_cmp(*op, l, r))
        }
        BoolExpr::Logical { op, lhs, rhs } => {
            let l = try_eval_const_bool(lhs, params)?;
            match op {
                LogicalOp::And => {
                    if !l {
                        Some(false)
                    } else {
                        try_eval_const_bool(rhs, params)
                    }
                }
                LogicalOp::Or => {
                    if l {
                        Some(true)
                    } else {
                        try_eval_const_bool(rhs, params)
                    }
                }
            }
        }
        BoolExpr::Not(inner) => Some(!try_eval_const_bool(inner, params)?),
    }
}

#[inline]
fn eval_cmp(op: CompareOp, l: f64, r: f64) -> bool {
    match op {
        CompareOp::Lt => l < r,
        CompareOp::Le => l <= r,
        CompareOp::Gt => l > r,
        CompareOp::Ge => l >= r,
        CompareOp::Eq => (l - r).abs() == 0.0,
        CompareOp::Ne => (l - r).abs() != 0.0,
    }
}

#[inline]
fn eval_math_fn(func: MathFn, args: [f64; 3]) -> f64 {
    match func {
        MathFn::Sqrt => args[0].sqrt(),
        MathFn::Abs => args[0].abs(),
        MathFn::Sin => args[0].sin(),
        MathFn::Cos => args[0].cos(),
        MathFn::Exp => args[0].exp(),
        MathFn::Ln => args[0].ln(),
        MathFn::Pow => args[0].powf(args[1]),
        MathFn::Min => args[0].min(args[1]),
        MathFn::Max => args[0].max(args[1]),
        MathFn::Clamp => args[0].max(args[1]).min(args[2]),
    }
}

#[inline]
fn eval_bool(expr: &BoolExpr, params: &[f64], ctx: &HookEvalContext) -> bool {
    match expr {
        BoolExpr::Compare { op, lhs, rhs } => {
            let l = eval_num(lhs, params, ctx);
            let r = eval_num(rhs, params, ctx);
            eval_cmp(*op, l, r)
        }
        BoolExpr::Logical { op, lhs, rhs } => match op {
            LogicalOp::And => eval_bool(lhs, params, ctx) && eval_bool(rhs, params, ctx),
            LogicalOp::Or => eval_bool(lhs, params, ctx) || eval_bool(rhs, params, ctx),
        },
        BoolExpr::Not(inner) => !eval_bool(inner, params, ctx),
    }
}

#[inline]
fn eval_num(expr: &HookExpr, params: &[f64], ctx: &HookEvalContext) -> f64 {
    match expr {
        HookExpr::Number(v) => *v,
        HookExpr::Pi => PI,
        HookExpr::Var(var) => var.eval(ctx),
        HookExpr::Param { index, .. } => params.get(*index).copied().unwrap_or(f64::NAN),
        HookExpr::Unary { op, expr } => {
            let v = eval_num(expr, params, ctx);
            match op {
                UnaryOp::Neg => -v,
                UnaryOp::Pos => v,
            }
        }
        HookExpr::Binary { op, lhs, rhs } => {
            let l = eval_num(lhs, params, ctx);
            let r = eval_num(rhs, params, ctx);
            match op {
                BinaryOp::Add => l + r,
                BinaryOp::Sub => l - r,
                BinaryOp::Mul => l * r,
                BinaryOp::Div => l / r,
                BinaryOp::Pow => l.powf(r),
            }
        }
        HookExpr::Call { func, args } => {
            let mut vals = [0.0f64; 3];
            for (slot, arg) in vals.iter_mut().zip(args.iter()) {
                *slot = eval_num(arg, params, ctx);
            }
            eval_math_fn(*func, vals)
        }
        HookExpr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            if eval_bool(cond, params, ctx) {
                eval_num(then_branch, params, ctx)
            } else {
                eval_num(else_branch, params, ctx)
            }
        }
    }
}
