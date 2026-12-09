//! Single-source declarative `Physics Hook` compilation built on `forma-cae::expr`.

use crate::case_spec::{HookField, HookTarget, PhysicsHookSpec};
use crate::error::{CfdError, Result};
pub use forma_cae::expr::{
    BinaryOp, BoolExpr, CompareOp, CompiledExpr, HookEvalContext, HookExpr, HookVar, HookVariant,
    LogicalOp, MathFn, UnaryOp,
};
use forma_cae::expr::is_valid_hook_name;
use std::collections::{BTreeMap, BTreeSet};

/// Compiled single-source `Physics Hook` supporting both `baseline` and optional `variant`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledHook {
    spec: PhysicsHookSpec,
    baseline: CompiledExpr,
    variant: Option<CompiledExpr>,
}

impl CompiledHook {
    /// Compile a `PhysicsHookSpec` (both `baseline` and optional `variant` + merged `variant_params`).
    pub fn compile(spec: &PhysicsHookSpec) -> Result<Self> {
        if !is_valid_hook_name(&spec.name) {
            return Err(CfdError::PhysicsHook(format!(
                "invalid Physics Hook name '{}'",
                spec.name
            )));
        }

        let baseline = CompiledExpr::parse_and_compile(&spec.baseline, &spec.params)
            .map_err(|e| CfdError::PhysicsHook(format!("hook '{}' baseline: {e}", spec.name)))?;

        let variant = if spec.has_variant() {
            let mut merged_params = spec.params.clone();
            for (k, &v) in &spec.variant_params {
                merged_params.insert(k.clone(), v);
            }
            let variant_src = spec.variant.as_deref().unwrap_or(spec.baseline.as_str());
            let compiled = CompiledExpr::parse_and_compile(variant_src, &merged_params)
                .map_err(|e| CfdError::PhysicsHook(format!("hook '{}' variant: {e}", spec.name)))?;
            Some(compiled)
        } else {
            None
        };

        Ok(Self {
            spec: spec.clone(),
            baseline,
            variant,
        })
    }

    pub fn name(&self) -> &str {
        &self.spec.name
    }

    pub fn target(&self) -> HookTarget {
        self.spec.target
    }

    pub fn field(&self) -> HookField {
        self.spec.field
    }

    pub fn patch(&self) -> Option<&str> {
        self.spec.patch.as_deref()
    }

    pub fn spec(&self) -> &PhysicsHookSpec {
        &self.spec
    }

    pub fn has_variant(&self) -> bool {
        self.variant.is_some()
    }

    pub fn baseline_expr(&self) -> &CompiledExpr {
        &self.baseline
    }

    pub fn variant_expr(&self) -> Option<&CompiledExpr> {
        self.variant.as_ref()
    }

    /// Return the expression active for `variant` (falling back to baseline if no variant is defined).
    pub fn expr_for(&self, variant: HookVariant) -> &CompiledExpr {
        match variant {
            HookVariant::Baseline => &self.baseline,
            HookVariant::Variant => self.variant.as_ref().unwrap_or(&self.baseline),
        }
    }

    pub fn uses_var(&self, variant: HookVariant, var: HookVar) -> bool {
        self.expr_for(variant).uses_var(var)
    }

    /// Evaluate the hook for `variant` at `ctx` with zero dynamic allocation.
    #[inline]
    pub fn eval(&self, variant: HookVariant, ctx: &HookEvalContext) -> f64 {
        self.expr_for(variant).eval(ctx)
    }

    /// Evaluate and check that the result is finite.
    pub fn eval_checked(&self, variant: HookVariant, ctx: &HookEvalContext) -> Result<f64> {
        self.expr_for(variant)
            .eval_checked(ctx)
            .map_err(|e| CfdError::PhysicsHook(format!("hook '{}': {e}", self.spec.name)))
    }
}

/// Collection of compiled `Physics Hook`s for a CFD `Case Spec`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompiledHookSet {
    hooks: Vec<CompiledHook>,
    by_name: BTreeMap<String, usize>,
}

impl CompiledHookSet {
    /// Compile and validate a slice of `PhysicsHookSpec`s.
    pub fn compile(specs: &[PhysicsHookSpec]) -> Result<Self> {
        let mut hooks = Vec::with_capacity(specs.len());
        let mut by_name = BTreeMap::new();
        let mut seen = BTreeSet::new();

        for spec in specs {
            if !seen.insert(spec.name.as_str()) {
                return Err(CfdError::PhysicsHook(format!(
                    "duplicate Physics Hook name '{}'",
                    spec.name
                )));
            }
            let compiled = CompiledHook::compile(spec)?;
            let idx = hooks.len();
            by_name.insert(spec.name.clone(), idx);
            hooks.push(compiled);
        }

        Ok(Self { hooks, by_name })
    }

    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }

    pub fn len(&self) -> usize {
        self.hooks.len()
    }

    pub fn hooks(&self) -> &[CompiledHook] {
        &self.hooks
    }

    pub fn has_variant(&self) -> bool {
        self.hooks.iter().any(CompiledHook::has_variant)
    }

    pub fn get(&self, name: &str) -> Option<&CompiledHook> {
        self.by_name.get(name).map(|&idx| &self.hooks[idx])
    }

    pub fn find_for_patch(&self, patch: &str, field: HookField) -> Option<&CompiledHook> {
        self.hooks
            .iter()
            .find(|h| h.patch() == Some(patch) && h.field() == field)
    }

    pub fn find_by_target_and_field(
        &self,
        target: HookTarget,
        field: HookField,
    ) -> Option<&CompiledHook> {
        self.hooks
            .iter()
            .find(|h| h.target() == target && h.field() == field)
    }

    pub fn eval(&self, name: &str, variant: HookVariant, ctx: &HookEvalContext) -> Result<f64> {
        let hook = self
            .get(name)
            .ok_or_else(|| CfdError::PhysicsHook(format!("unknown Physics Hook '{name}'")))?;
        hook.eval_checked(variant, ctx)
    }
}
