//! Single-turn `Parametric Sweep` orchestration for `forma-fea` across:
//! - `Forma-Pipe` geometry scalar variables (`geom.<var>` or bare script variable)
//! - `Solid Preset` names (`material.preset`) and material properties (`material.<prop>`)
//! - `Boundary Patch` mechanical & thermal loads/BCs (`bc.<patch>.<field>`, `load_case.<lc>.bc.<patch>.<field>`)
//! - Body loads (`body_load.<field>`), domain thermal drivers (`thermal.<field>`), and `Physics Hook` parameters (`hooks.<name>.<param>`)
//!
//! Includes `max_points` safety guard, per-point partial-failure resilience, faithful propagation
//! of FDM anisotropy / thin-wall / bevel / yield / large-strain diagnostics, Pareto rankings,
//! Markdown/compact/JSON reporting, and automatic zero-GPU SVG/PNG trend chart artifacts.

use crate::case_spec::{
    kelvin_to_celsius, meters_to_mm, pa_to_mpa, AnalysisMode, CaseSpec, FeaHookField,
    LoadCaseSpec, MaterialSpec, MechanicalBc, PhysicsHookSpec, ScalarExpr, SweepConfig, ThermalBc,
    Vec3Expr,
};
use crate::error::{FeaError, Result};
use crate::presets::{PrintAxis, DEFAULT_REFERENCE_TEMPERATURE_K};
use crate::solver::{solve_case, DiagnosticWarning};
use crate::viz::{render_sweep_chart_png, render_sweep_chart_svg};
use forma_cae::canvas::ChartOptions;
use forma_cae::util::fmt_compact_num;
use forma_cae::vec3::{norm3, scale3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_SWEEP_MAX_POINTS: usize = 16;
const DEFAULT_TARGET_SF: f64 = 1.5;

fn default_sweep_max_points() -> usize {
    DEFAULT_SWEEP_MAX_POINTS
}

fn default_true() -> bool {
    true
}

fn default_target_sf() -> f64 {
    DEFAULT_TARGET_SF
}

/// Polymorphic sweep parameter value supporting numeric scalars and categorical identifiers
/// (such as `Solid Preset` names `"al_6061_t6"`, `"steel_a36"`, `"petg_fdm"` or `print_axis`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SweepValue {
    Number(f64),
    Text(String),
}

impl SweepValue {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(v) => Some(*v),
            Self::Text(_) => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            Self::Number(_) => None,
        }
    }

    pub fn display_compact(&self) -> String {
        match self {
            Self::Number(v) => fmt_compact_num(*v),
            Self::Text(s) => s.clone(),
        }
    }
}

impl From<f64> for SweepValue {
    fn from(v: f64) -> Self {
        Self::Number(v)
    }
}

impl From<i32> for SweepValue {
    fn from(v: i32) -> Self {
        Self::Number(f64::from(v))
    }
}

impl From<&str> for SweepValue {
    fn from(s: &str) -> Self {
        Self::Text(s.to_string())
    }
}

impl From<String> for SweepValue {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl fmt::Display for SweepValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.display_compact())
    }
}

/// FEA `Parametric Sweep` definition supporting both numeric scalars and categorical values
/// (e.g., `Solid Preset` names). Converts seamlessly from [`CaseSpec::sweep`] (`SweepConfig`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaSweepConfig {
    #[serde(default)]
    pub params: BTreeMap<String, Vec<SweepValue>>,
    #[serde(default = "default_sweep_max_points")]
    pub max_points: usize,
    #[serde(default = "default_true")]
    pub chart: bool,
    /// Minimum safety factor threshold used for [`FeaSweepRankings::lightest_passing`] (default `1.5`).
    #[serde(default = "default_target_sf")]
    pub target_sf: f64,
}

impl Default for FeaSweepConfig {
    fn default() -> Self {
        Self {
            params: BTreeMap::new(),
            max_points: default_sweep_max_points(),
            chart: true,
            target_sf: default_target_sf(),
        }
    }
}

impl FeaSweepConfig {
    /// Builder helper to add a numeric parameter sweep list.
    pub fn with_numeric_param(
        mut self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = f64>,
    ) -> Self {
        self.params.insert(
            key.into(),
            values.into_iter().map(SweepValue::Number).collect(),
        );
        self
    }

    /// Builder helper to add a categorical string sweep list (e.g., `material.preset`).
    pub fn with_text_param<S: Into<String>>(
        mut self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = S>,
    ) -> Self {
        self.params.insert(
            key.into(),
            values
                .into_iter()
                .map(|s| SweepValue::Text(s.into()))
                .collect(),
        );
        self
    }
}

impl From<&SweepConfig> for FeaSweepConfig {
    fn from(cfg: &SweepConfig) -> Self {
        let mut params = BTreeMap::new();
        for (k, vals) in &cfg.params {
            params.insert(
                k.clone(),
                vals.iter().copied().map(SweepValue::Number).collect(),
            );
        }
        Self {
            params,
            max_points: cfg.max_points,
            chart: cfg.chart,
            target_sf: default_target_sf(),
        }
    }
}

/// Execution options for [`run_fea_sweep`].
#[derive(Debug, Clone, Default)]
pub struct FeaSweepOptions {
    /// Optional base directory for resolving relative `geometry.script_file` / `stl_file` paths.
    pub base_dir: Option<PathBuf>,
    /// Optional output directory for persisting `sweep_report.json`, `sweep.svg`, and `sweep.png`.
    pub out_dir: Option<PathBuf>,
    /// Optional sweep config override (takes precedence over `spec.sweep`).
    pub sweep: Option<FeaSweepConfig>,
    /// Optional override for `max_points` safety guard.
    pub max_points_override: Option<usize>,
    /// Optional override for minimum passing safety factor threshold (default `1.5`).
    pub target_sf_override: Option<f64>,
    /// Optional override for rendering chart artifacts when `out_dir` is set.
    pub render_charts: Option<bool>,
    /// Optional `(width, height)` for rendered sweep trend charts (defaults to `840x540`).
    pub chart_size: Option<(usize, usize)>,
}

/// Classification of how a sweep parameter key resolved onto the FEA `Case Spec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeaSweepParamTarget {
    GeometryScalar,
    MaterialPreset,
    MaterialProperty,
    BoundaryCondition,
    BodyLoad,
    Thermal,
    PhysicsHook,
}

/// Outcome and engineering-unit metrics of one design point in a `Parametric Sweep`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaSweepPointResult {
    pub index: usize,
    pub params: BTreeMap<String, SweepValue>,
    pub succeeded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub material_name: String,
    pub is_fdm: bool,
    pub n_nodes: usize,
    pub n_elements: usize,
    pub mass_kg: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_vm_mpa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p99_vm_mpa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_disp_mm: Option<f64>,
    /// Governing minimum safety factor (honors `min(SF_xy, SF_z)` for FDM presets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_sf: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_sf_xy: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_sf_z: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_principal_strain: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_temp_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temp_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub governing_load_case: Option<String>,
    pub elapsed_ms: f64,
    #[serde(default)]
    pub warnings: Vec<DiagnosticWarning>,
}

/// Automatic engineering rankings across succeeded sweep points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaSweepRankings {
    pub target_sf: f64,
    /// Minimum `mass_kg` among succeeded points with `min_sf >= target_sf`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lightest_passing: Option<usize>,
    /// Minimum `max_disp_mm` among succeeded structural points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stiffest: Option<usize>,
    /// Maximum governing `min_sf` among succeeded structural points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub highest_sf: Option<usize>,
    /// Minimum `max_vm_mpa` among succeeded structural points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowest_stress: Option<usize>,
    /// Minimum `p99_vm_mpa` among succeeded structural points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowest_p99_stress: Option<usize>,
    /// Minimum `max_temp_c` among succeeded thermal or thermo-elastic points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coolest: Option<usize>,
}

impl Default for FeaSweepRankings {
    fn default() -> Self {
        Self {
            target_sf: default_target_sf(),
            lightest_passing: None,
            stiffest: None,
            highest_sf: None,
            lowest_stress: None,
            lowest_p99_stress: None,
            coolest: None,
        }
    }
}

/// Persisted artifact file metadata emitted when [`FeaSweepOptions::out_dir`] is set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeaSweepArtifact {
    pub kind: String,
    pub path: String,
    pub bytes: usize,
}

/// Complete report returned by [`run_fea_sweep`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaSweepReport {
    pub case_name: String,
    pub mode: AnalysisMode,
    pub param_names: Vec<String>,
    pub param_targets: BTreeMap<String, FeaSweepParamTarget>,
    pub total_points: usize,
    pub succeeded_points: usize,
    pub failed_points: usize,
    pub structural_active: bool,
    pub thermal_active: bool,
    pub elapsed_ms: f64,
    pub points: Vec<FeaSweepPointResult>,
    pub rankings: FeaSweepRankings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_dir: Option<String>,
    #[serde(default)]
    pub artifacts: Vec<FeaSweepArtifact>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

impl FeaSweepReport {
    /// Format all design points as a clean Markdown engineering comparison table.
    pub fn format_markdown_table(&self) -> String {
        let any_fdm = self.points.iter().any(|p| p.is_fdm);
        let mut out = String::with_capacity(512);

        out.push_str("| # |");
        for name in &self.param_names {
            let _ = write!(out, " {name} |");
        }
        out.push_str(" status | mass(kg) |");
        let mut extra_cols = 2usize;
        if self.structural_active {
            out.push_str(" max_vm(MPa) | p99_vm(MPa) | disp(mm) | SF |");
            extra_cols += 4;
            if any_fdm {
                out.push_str(" SF_z |");
                extra_cols += 1;
            }
        }
        if self.thermal_active {
            out.push_str(" T_max(°C) |");
            extra_cols += 1;
        }
        out.push_str(" warns |\n|");
        extra_cols += 1;

        for _ in 0..(1 + self.param_names.len() + extra_cols) {
            out.push_str("---|");
        }
        out.push('\n');

        let fmt_opt = |v: Option<f64>| -> String {
            v.map(fmt_compact_num).unwrap_or_else(|| "-".to_string())
        };

        for pt in &self.points {
            let _ = write!(out, "| {} |", pt.index);
            for name in &self.param_names {
                if let Some(v) = pt.params.get(name) {
                    let _ = write!(out, " {} |", v.display_compact());
                } else {
                    out.push_str(" - |");
                }
            }
            if pt.succeeded {
                let _ = write!(out, " ok | {} |", fmt_compact_num(pt.mass_kg));
            } else {
                out.push_str(" FAIL | - |");
            }
            if self.structural_active {
                let _ = write!(
                    out,
                    " {} | {} | {} | {} |",
                    fmt_opt(pt.max_vm_mpa),
                    fmt_opt(pt.p99_vm_mpa),
                    fmt_opt(pt.max_disp_mm),
                    fmt_opt(pt.min_sf),
                );
                if any_fdm {
                    let _ = write!(out, " {} |", fmt_opt(pt.min_sf_z));
                }
            }
            if self.thermal_active {
                let _ = write!(out, " {} |", fmt_opt(pt.max_temp_c));
            }
            if pt.succeeded {
                let _ = writeln!(out, " {} |", pt.warnings.len());
            } else {
                let err_short = pt
                    .error
                    .as_deref()
                    .unwrap_or("failed")
                    .chars()
                    .take(40)
                    .collect::<String>();
                let _ = writeln!(out, " err: {err_short} |");
            }
        }
        out
    }

    /// Emit a compact AI-agent summary pairing status, Markdown table, rankings, warnings, and artifacts.
    pub fn format_compact(&self) -> String {
        let status = if self.failed_points == 0 && self.warnings.is_empty() {
            "OK"
        } else {
            "WARN"
        };
        let mut out = String::with_capacity(768);
        let _ = writeln!(
            out,
            "SWEEP {status} [{}] ok={}/{} ({:.1}ms)",
            self.case_name, self.succeeded_points, self.total_points, self.elapsed_ms
        );
        out.push_str(&self.format_markdown_table());

        let mut best_parts = Vec::new();
        if let Some(idx) = self.rankings.lightest_passing {
            if let Some(pt) = self.points.get(idx) {
                best_parts.push(format!(
                    "lightest_pass(SF>={}): #{idx}({}kg, SF={})",
                    fmt_compact_num(self.rankings.target_sf),
                    fmt_compact_num(pt.mass_kg),
                    pt.min_sf.map(fmt_compact_num).unwrap_or_else(|| "-".into())
                ));
            }
        }
        if let Some(idx) = self.rankings.stiffest {
            if let Some(pt) = self.points.get(idx) {
                if let Some(d) = pt.max_disp_mm {
                    best_parts.push(format!("stiffest=#{idx}({}mm)", fmt_compact_num(d)));
                }
            }
        }
        if let Some(idx) = self.rankings.highest_sf {
            if let Some(pt) = self.points.get(idx) {
                if let Some(sf) = pt.min_sf {
                    best_parts.push(format!("highest_sf=#{idx}({})", fmt_compact_num(sf)));
                }
            }
        }
        if let Some(idx) = self.rankings.lowest_stress {
            if let Some(pt) = self.points.get(idx) {
                if let Some(vm) = pt.max_vm_mpa {
                    best_parts.push(format!("lowest_vm=#{idx}({}MPa)", fmt_compact_num(vm)));
                }
            }
        }
        if let Some(idx) = self.rankings.coolest {
            if let Some(pt) = self.points.get(idx) {
                if let Some(tc) = pt.max_temp_c {
                    best_parts.push(format!("coolest=#{idx}({}°C)", fmt_compact_num(tc)));
                }
            }
        }
        if !best_parts.is_empty() {
            let _ = write!(out, "best: {}", best_parts.join(" | "));
        }
        if !self.warnings.is_empty() {
            if !best_parts.is_empty() {
                out.push('\n');
            }
            let _ = write!(out, "warn: {}", self.warnings.join("; "));
        }
        if !self.artifacts.is_empty() {
            if !best_parts.is_empty() || !self.warnings.is_empty() {
                out.push('\n');
            }
            let paths: Vec<&str> = self.artifacts.iter().map(|a| a.path.as_str()).collect();
            let _ = write!(out, "out: {}", paths.join(", "));
        }
        out
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn to_json_compact(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

/// Execute a single-turn FEA `Parametric Sweep` across geometry scalars, `Solid Presets`,
/// material properties, mechanical/thermal BCs, body loads, thermal drivers, and `Physics Hooks`.
pub fn run_fea_sweep(spec: &CaseSpec, opts: &FeaSweepOptions) -> Result<FeaSweepReport> {
    let t0 = Instant::now();
    spec.validate()?;

    let owned_sweep: FeaSweepConfig = match (&opts.sweep, &spec.sweep) {
        (Some(cfg), _) => cfg.clone(),
        (None, Some(case_cfg)) => FeaSweepConfig::from(case_cfg),
        (None, None) => {
            return Err(FeaError::InvalidCaseSpec(
                "Case Spec has no [sweep] configuration and no FeaSweepOptions::sweep override was provided (hint: add [sweep.params] \"geom.t\" = [4.0, 6.0, 8.0])".into(),
            ));
        }
    };

    if owned_sweep.params.is_empty() {
        return Err(FeaError::InvalidCaseSpec(
            "sweep.params must declare at least one parameter list".into(),
        ));
    }

    let max_points = opts.max_points_override.unwrap_or(owned_sweep.max_points);
    if max_points == 0 {
        return Err(FeaError::InvalidCaseSpec(
            "sweep max_points must be >= 1".into(),
        ));
    }
    let target_sf = opts.target_sf_override.unwrap_or(owned_sweep.target_sf);
    if !target_sf.is_finite() || target_sf <= 0.0 {
        return Err(FeaError::InvalidCaseSpec(format!(
            "sweep target_sf must be finite and > 0, got {target_sf}"
        )));
    }

    let mut total_points = 1usize;
    let mut param_names = Vec::with_capacity(owned_sweep.params.len());
    for (key, values) in &owned_sweep.params {
        if key.trim().is_empty() {
            return Err(FeaError::InvalidCaseSpec(
                "sweep.params contains an empty parameter key".into(),
            ));
        }
        if values.is_empty() {
            return Err(FeaError::InvalidCaseSpec(format!(
                "sweep.params.{key} must contain at least one value"
            )));
        }
        for v in values {
            match v {
                SweepValue::Number(n) if !n.is_finite() => {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "sweep.params.{key} contains non-finite numeric value {n}"
                    )));
                }
                SweepValue::Text(s) if s.trim().is_empty() => {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "sweep.params.{key} contains an empty string value"
                    )));
                }
                _ => {}
            }
        }
        total_points = total_points.checked_mul(values.len()).ok_or_else(|| {
            FeaError::InvalidCaseSpec(format!(
                "Parametric Sweep Cartesian product overflows point limit (max_points = {max_points})"
            ))
        })?;
        param_names.push(key.clone());
    }

    if total_points > max_points {
        return Err(FeaError::InvalidCaseSpec(format!(
            "Parametric Sweep Cartesian product has {total_points} points, exceeding max_points cap ({max_points}) (hint: reduce parameter lists or raise sweep.max_points)"
        )));
    }

    let combinations = build_cartesian_product(&owned_sweep.params);

    // Pre-resolve every parameter key & override upfront so typos/unknown presets fail fast,
    // while per-point spec validation or runtime geometry/meshing/solver errors are captured resiliently!
    let mut param_targets: BTreeMap<String, FeaSweepParamTarget> = BTreeMap::new();
    let mut prepared: Vec<(BTreeMap<String, SweepValue>, CaseSpec)> =
        Vec::with_capacity(combinations.len());
    for combo in combinations {
        let mut pt_spec = spec.clone();
        for (k, v) in &combo {
            let target = apply_fea_param_override(&mut pt_spec, k, v, opts.base_dir.as_deref())?;
            param_targets.entry(k.clone()).or_insert(target);
        }
        prepared.push((combo, pt_spec));
    }

    let mut points = Vec::with_capacity(prepared.len());
    let mut report_warnings = Vec::new();
    let mut succeeded_points = 0usize;
    let mut failed_points = 0usize;

    for (index, (combo, pt_spec)) in prepared.into_iter().enumerate() {
        let pt_t0 = Instant::now();
        let mat_name = pt_spec.material.name.clone();
        let is_fdm = pt_spec.material.is_fdm;

        match solve_case(&pt_spec, opts.base_dir.as_deref()) {
            Ok((mesh, _quality, solve_res)) => {
                succeeded_points += 1;
                let has_struct = matches!(
                    solve_res.mode,
                    AnalysisMode::Structural | AnalysisMode::ThermoElastic
                );
                let env = &solve_res.envelope;

                let (max_vm_mpa, p99_vm_mpa, max_disp_mm, min_sf, min_sf_xy, min_sf_z, max_strain) =
                    if has_struct {
                        (
                            Some(pa_to_mpa(env.max_von_mises_pa)),
                            Some(pa_to_mpa(env.p99_von_mises_pa)),
                            Some(meters_to_mm(env.max_disp_m)),
                            Some(env.min_safety_factor),
                            Some(env.min_safety_factor_xy),
                            env.min_safety_factor_z,
                            Some(env.max_principal_strain),
                        )
                    } else {
                        (None, None, None, None, None, None, None)
                    };

                let min_temp_c = env.min_temp_k.map(kelvin_to_celsius);
                let max_temp_c = env.max_temp_k.map(kelvin_to_celsius);

                points.push(FeaSweepPointResult {
                    index,
                    params: combo,
                    succeeded: true,
                    error: None,
                    material_name: mat_name,
                    is_fdm,
                    n_nodes: mesh.n_nodes(),
                    n_elements: mesh.n_elements(),
                    mass_kg: solve_res.mass_kg,
                    max_vm_mpa,
                    p99_vm_mpa,
                    max_disp_mm,
                    min_sf,
                    min_sf_xy,
                    min_sf_z,
                    max_principal_strain: max_strain,
                    min_temp_c,
                    max_temp_c,
                    governing_load_case: Some(env.governing_load_case.clone()),
                    elapsed_ms: pt_t0.elapsed().as_secs_f64() * 1e3,
                    warnings: solve_res.warnings,
                });
            }
            Err(err) => {
                failed_points += 1;
                let msg = format!(
                    "point #{index} ({}) failed: {err}",
                    format_param_assignment(&combo)
                );
                report_warnings.push(msg);
                points.push(FeaSweepPointResult {
                    index,
                    params: combo,
                    succeeded: false,
                    error: Some(err.to_string()),
                    material_name: mat_name,
                    is_fdm,
                    n_nodes: 0,
                    n_elements: 0,
                    mass_kg: 0.0,
                    max_vm_mpa: None,
                    p99_vm_mpa: None,
                    max_disp_mm: None,
                    min_sf: None,
                    min_sf_xy: None,
                    min_sf_z: None,
                    max_principal_strain: None,
                    min_temp_c: None,
                    max_temp_c: None,
                    governing_load_case: None,
                    elapsed_ms: pt_t0.elapsed().as_secs_f64() * 1e3,
                    warnings: Vec::new(),
                });
            }
        }
    }

    let structural_active = matches!(
        spec.mode,
        AnalysisMode::Structural | AnalysisMode::ThermoElastic
    ) || points.iter().any(|p| p.max_vm_mpa.is_some());
    let thermal_active = matches!(
        spec.mode,
        AnalysisMode::Thermal | AnalysisMode::ThermoElastic
    ) || points.iter().any(|p| p.max_temp_c.is_some());

    let rankings = compute_rankings(&points, target_sf, structural_active, thermal_active);

    let mut report = FeaSweepReport {
        case_name: spec.name.clone(),
        mode: spec.mode,
        param_names,
        param_targets,
        total_points: points.len(),
        succeeded_points,
        failed_points,
        structural_active,
        thermal_active,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        points,
        rankings,
        out_dir: opts.out_dir.as_ref().map(|p| p.display().to_string()),
        artifacts: Vec::new(),
        warnings: report_warnings,
    };

    if let Some(ref dir) = opts.out_dir {
        std::fs::create_dir_all(dir)?;

        let should_chart = opts.render_charts.unwrap_or(owned_sweep.chart);
        if should_chart && report.succeeded_points > 0 {
            let (width, height) = opts.chart_size.unwrap_or((840, 540));
            let chart_opts = ChartOptions {
                title: format!("FEA Parametric Sweep: {}", spec.name),
                width,
                height,
                ..ChartOptions::default()
            };

            let svg = render_sweep_chart_svg(&report, &chart_opts)?;
            let svg_path = dir.join("sweep.svg");
            std::fs::write(&svg_path, svg.as_bytes())?;
            report.artifacts.push(FeaSweepArtifact {
                kind: "sweep_svg".into(),
                path: svg_path.display().to_string(),
                bytes: svg.len(),
            });

            let png = render_sweep_chart_png(&report, &chart_opts)?;
            let png_path = dir.join("sweep.png");
            std::fs::write(&png_path, &png)?;
            report.artifacts.push(FeaSweepArtifact {
                kind: "sweep_png".into(),
                path: png_path.display().to_string(),
                bytes: png.len(),
            });
        }

        let json_path = dir.join("sweep_report.json");
        let json_text = report.to_json_pretty()?;
        std::fs::write(&json_path, json_text.as_bytes())?;
        report.artifacts.push(FeaSweepArtifact {
            kind: "sweep_json".into(),
            path: json_path.display().to_string(),
            bytes: json_text.len(),
        });
    }

    Ok(report)
}

fn build_cartesian_product(
    params: &BTreeMap<String, Vec<SweepValue>>,
) -> Vec<BTreeMap<String, SweepValue>> {
    let mut combos = vec![BTreeMap::new()];
    for (key, values) in params {
        let mut next = Vec::with_capacity(combos.len() * values.len());
        for base in &combos {
            for val in values {
                let mut entry = base.clone();
                entry.insert(key.clone(), val.clone());
                next.push(entry);
            }
        }
        combos = next;
    }
    combos
}

fn compute_rankings(
    points: &[FeaSweepPointResult],
    target_sf: f64,
    structural_active: bool,
    thermal_active: bool,
) -> FeaSweepRankings {
    let ok_pts: Vec<&FeaSweepPointResult> = points.iter().filter(|p| p.succeeded).collect();

    let (lightest_passing, stiffest, highest_sf, lowest_stress, lowest_p99_stress) =
        if structural_active {
            let lightest = ok_pts
                .iter()
                .filter(|p| {
                    p.mass_kg.is_finite()
                        && p.min_sf
                            .is_some_and(|sf| sf.is_finite() && sf >= target_sf)
                })
                .min_by(|a, b| a.mass_kg.total_cmp(&b.mass_kg))
                .map(|p| p.index);

            let stiffest = ok_pts
                .iter()
                .filter_map(|p| {
                    p.max_disp_mm
                        .filter(|v| v.is_finite())
                        .map(|v| (p.index, v))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i);

            let highest_sf = ok_pts
                .iter()
                .filter_map(|p| p.min_sf.filter(|v| v.is_finite()).map(|v| (p.index, v)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i);

            let lowest_stress = ok_pts
                .iter()
                .filter_map(|p| {
                    p.max_vm_mpa
                        .filter(|v| v.is_finite())
                        .map(|v| (p.index, v))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i);

            let lowest_p99 = ok_pts
                .iter()
                .filter_map(|p| {
                    p.p99_vm_mpa
                        .filter(|v| v.is_finite())
                        .map(|v| (p.index, v))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i);

            (lightest, stiffest, highest_sf, lowest_stress, lowest_p99)
        } else {
            (None, None, None, None, None)
        };

    let coolest = if thermal_active {
        ok_pts
            .iter()
            .filter_map(|p| {
                p.max_temp_c
                    .filter(|v| v.is_finite())
                    .map(|v| (p.index, v))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    } else {
        None
    };

    FeaSweepRankings {
        target_sf,
        lightest_passing,
        stiffest,
        highest_sf,
        lowest_stress,
        lowest_p99_stress,
        coolest,
    }
}

// ============================================================================
// Parameter Override Dispatch & Forma-Pipe Scalar Injection
// ============================================================================

fn require_number(full_key: &str, value: &SweepValue) -> Result<f64> {
    match value {
        SweepValue::Number(v) if v.is_finite() => Ok(*v),
        SweepValue::Number(v) => Err(FeaError::InvalidCaseSpec(format!(
            "sweep parameter '{full_key}' requires a finite numeric value, got {v}"
        ))),
        SweepValue::Text(s) => Err(FeaError::InvalidCaseSpec(format!(
            "sweep parameter '{full_key}' expects a numeric value, got string '{s}'"
        ))),
    }
}

fn require_text<'a>(full_key: &str, value: &'a SweepValue) -> Result<&'a str> {
    match value {
        SweepValue::Text(s) => Ok(s.as_str()),
        SweepValue::Number(v) => Err(FeaError::InvalidCaseSpec(format!(
            "sweep parameter '{full_key}' expects a string value, got number {v}"
        ))),
    }
}

fn apply_fea_param_override(
    spec: &mut CaseSpec,
    key: &str,
    value: &SweepValue,
    base_dir: Option<&Path>,
) -> Result<FeaSweepParamTarget> {
    let trimmed = key.trim();

    if matches!(trimmed, "material" | "preset" | "material.preset") {
        let preset_name = require_text(trimmed, value)?;
        spec.material = MaterialSpec::from_preset(preset_name)?;
        return Ok(FeaSweepParamTarget::MaterialPreset);
    }
    if let Some(field) = trimmed.strip_prefix("material.") {
        return apply_material_override(spec, trimmed, field, value);
    }
    if let Some(rest) = trimmed
        .strip_prefix("load_case.")
        .or_else(|| trimmed.strip_prefix("load_cases."))
    {
        return apply_load_case_override(spec, trimmed, rest, value);
    }
    if let Some(rest) = trimmed
        .strip_prefix("bc.")
        .or_else(|| trimmed.strip_prefix("patches."))
    {
        return apply_bc_override(spec, trimmed, None, rest, value);
    }
    if let Some(field) = trimmed.strip_prefix("body_load.") {
        return apply_body_load_override(spec, trimmed, None, field, value);
    }
    if let Some(field) = trimmed.strip_prefix("thermal.") {
        return apply_thermal_override(spec, trimmed, field, value);
    }
    if let Some(rest) = trimmed
        .strip_prefix("hooks.")
        .or_else(|| trimmed.strip_prefix("hook."))
    {
        return apply_hook_override(spec, trimmed, rest, value);
    }
    if let Some(var) = trimmed
        .strip_prefix("geom.")
        .or_else(|| trimmed.strip_prefix("geometry."))
    {
        let num = require_number(trimmed, value)?;
        return apply_geometry_scalar_override(spec, var, num, base_dir);
    }

    if trimmed.contains('.') {
        return Err(FeaError::InvalidCaseSpec(format!(
            "unsupported FEA sweep parameter path '{trimmed}' (hint: use geom.<var>, material.preset, material.<prop>, bc.<patch>.<field>, body_load.<field>, thermal.<field>, hooks.<name>.<param>, or a bare variable name)"
        )));
    }

    // Bare key: match declared Physics Hook parameter first, otherwise inject into Forma-Pipe script.
    let num = require_number(trimmed, value)?;
    let mut updated_hooks = Vec::new();
    for hook in &mut spec.hooks {
        if hook.params.contains_key(trimmed) {
            hook.params.insert(trimmed.to_string(), num);
            updated_hooks.push(hook.clone());
        }
    }
    if !updated_hooks.is_empty() {
        for hook in &updated_hooks {
            propagate_hook_into_spec(spec, hook)?;
        }
        return Ok(FeaSweepParamTarget::PhysicsHook);
    }

    apply_geometry_scalar_override(spec, trimmed, num, base_dir)
}

fn apply_material_override(
    spec: &mut CaseSpec,
    full_key: &str,
    field: &str,
    value: &SweepValue,
) -> Result<FeaSweepParamTarget> {
    if field == "print_axis" {
        let axis_str = require_text(full_key, value)?;
        let axis = match axis_str.trim().to_ascii_lowercase().as_str() {
            "x" | "+x" | "-x" => PrintAxis::X,
            "y" | "+y" | "-y" => PrintAxis::Y,
            "z" | "+z" | "-z" => PrintAxis::Z,
            other => {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "invalid material.print_axis '{other}' (expected 'x', 'y', or 'z')"
                )));
            }
        };
        spec.material.print_axis = axis;
        return Ok(FeaSweepParamTarget::MaterialProperty);
    }

    let num = require_number(full_key, value)?;
    match field {
        "youngs_modulus" | "E" | "e" => spec.material.youngs_modulus = num,
        "poissons_ratio" | "nu" | "v" => spec.material.poissons_ratio = num,
        "density" | "rho" => spec.material.density = num,
        "yield_strength_xy" | "yield_xy" | "yield_strength" | "sigma_y" | "sy" => {
            spec.material.yield_strength_xy = num;
        }
        "yield_strength_z" | "yield_z" | "sigma_yz" | "sy_z" => {
            spec.material.yield_strength_z = Some(num);
        }
        "thermal_conductivity" | "k" => spec.material.thermal_conductivity = num,
        "thermal_expansion" | "alpha" | "cte" => spec.material.thermal_expansion = num,
        "reference_temperature" | "t_ref" | "T_ref" => spec.material.reference_temperature = num,
        other => {
            return Err(FeaError::InvalidCaseSpec(format!(
                "unknown sweep parameter 'material.{other}' (hint: valid material fields are preset, print_axis, youngs_modulus, poissons_ratio, density, yield_strength_xy, yield_strength_z, thermal_conductivity, thermal_expansion, reference_temperature)"
            )));
        }
    }
    Ok(FeaSweepParamTarget::MaterialProperty)
}

fn apply_load_case_override(
    spec: &mut CaseSpec,
    full_key: &str,
    rest: &str,
    value: &SweepValue,
) -> Result<FeaSweepParamTarget> {
    let Some((lc_name, tail)) = rest.split_once('.') else {
        return Err(FeaError::InvalidCaseSpec(format!(
            "malformed load_case sweep parameter '{full_key}' (expected load_case.<name>.bc.<patch>.<field>)"
        )));
    };
    if !spec.load_cases.iter().any(|lc| lc.name == lc_name) {
        let avail: Vec<&str> = spec.load_cases.iter().map(|c| c.name.as_str()).collect();
        return Err(FeaError::InvalidCaseSpec(format!(
            "sweep parameter '{full_key}' targets unknown Load Case '{lc_name}' (available: {})",
            avail.join(", ")
        )));
    }
    if let Some(bc_rest) = tail
        .strip_prefix("bc.")
        .or_else(|| tail.strip_prefix("patches."))
    {
        return apply_bc_override(spec, full_key, Some(lc_name), bc_rest, value);
    }
    if let Some(bl_field) = tail.strip_prefix("body_load.") {
        return apply_body_load_override(spec, full_key, Some(lc_name), bl_field, value);
    }
    Err(FeaError::InvalidCaseSpec(format!(
        "unsupported load_case sweep target '{tail}' in '{full_key}' (expected bc.<patch>.<field> or body_load.<field>)"
    )))
}

fn apply_bc_override(
    spec: &mut CaseSpec,
    full_key: &str,
    lc_filter: Option<&str>,
    rest: &str,
    value: &SweepValue,
) -> Result<FeaSweepParamTarget> {
    let mut parts = rest.split('.');
    let Some(patch_name) = parts.next().filter(|s| !s.is_empty()) else {
        return Err(FeaError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (hint: expected bc.<patch>.<field>)"
        )));
    };
    let Some(field) = parts.next().filter(|s| !s.is_empty()) else {
        return Err(FeaError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (hint: expected bc.<patch>.<field>)"
        )));
    };
    if parts.next().is_some() {
        return Err(FeaError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (expected exactly bc.<patch>.<field>)"
        )));
    }

    let Some(patch_idx) = spec.patches.iter().position(|p| p.name == patch_name) else {
        let avail: Vec<&str> = spec.patches.iter().map(|p| p.name.as_str()).collect();
        return Err(FeaError::InvalidCaseSpec(format!(
            "sweep parameter '{full_key}' targets unknown Boundary Patch '{patch_name}' (available: {})",
            avail.join(", ")
        )));
    };

    let num = require_number(full_key, value)?;

    match field {
        "force_x" | "fx" | "force_y" | "fy" | "force_z" | "fz" => {
            let axis = match field {
                "force_x" | "fx" => 0,
                "force_y" | "fy" => 1,
                _ => 2,
            };
            for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                let mut f = match lc.patch_loads.get(patch_name) {
                    Some(MechanicalBc::Force { value: cur }) => *cur,
                    _ => [0.0; 3],
                };
                f[axis] = num;
                lc.patch_loads
                    .insert(patch_name.to_string(), MechanicalBc::Force { value: f });
            }
        }
        "force" | "force_mag" => {
            for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                let next_f = match lc.patch_loads.get(patch_name) {
                    Some(MechanicalBc::Force { value: cur }) => {
                        let mag = norm3(*cur);
                        if mag > 1e-15 {
                            scale3(*cur, num / mag)
                        } else {
                            [0.0, 0.0, num]
                        }
                    }
                    _ => [0.0, 0.0, num],
                };
                lc.patch_loads
                    .insert(patch_name.to_string(), MechanicalBc::Force { value: next_f });
            }
        }
        "pressure" | "p" => {
            for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                lc.patch_loads.insert(
                    patch_name.to_string(),
                    MechanicalBc::Pressure {
                        value: ScalarExpr::Constant(num),
                    },
                );
            }
        }
        "traction_x" | "tx" | "traction_y" | "ty" | "traction_z" | "tz" => {
            let axis = match field {
                "traction_x" | "tx" => 0,
                "traction_y" | "ty" => 1,
                _ => 2,
            };
            for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                let mut comps = match lc.patch_loads.get(patch_name) {
                    Some(MechanicalBc::Traction { value: cur }) => cur.components(),
                    _ => [
                        ScalarExpr::Constant(0.0),
                        ScalarExpr::Constant(0.0),
                        ScalarExpr::Constant(0.0),
                    ],
                };
                comps[axis] = ScalarExpr::Constant(num);
                let vec_expr = if let (Some(x), Some(y), Some(z)) = (
                    comps[0].as_constant(),
                    comps[1].as_constant(),
                    comps[2].as_constant(),
                ) {
                    Vec3Expr::Constant([x, y, z])
                } else {
                    Vec3Expr::Components(comps)
                };
                lc.patch_loads.insert(
                    patch_name.to_string(),
                    MechanicalBc::Traction { value: vec_expr },
                );
            }
        }
        "disp_x" | "ux" | "disp_y" | "uy" | "disp_z" | "uz" => {
            let patch = &mut spec.patches[patch_idx];
            let (mut dx, mut dy, mut dz) = match patch.constraint.take() {
                Some(MechanicalBc::Displacement { x, y, z }) => (x, y, z),
                Some(MechanicalBc::Fixed) => (
                    Some(ScalarExpr::Constant(0.0)),
                    Some(ScalarExpr::Constant(0.0)),
                    Some(ScalarExpr::Constant(0.0)),
                ),
                _ => (None, None, None),
            };
            match field {
                "disp_x" | "ux" => dx = Some(ScalarExpr::Constant(num)),
                "disp_y" | "uy" => dy = Some(ScalarExpr::Constant(num)),
                _ => dz = Some(ScalarExpr::Constant(num)),
            }
            patch.constraint = Some(MechanicalBc::Displacement {
                x: dx,
                y: dy,
                z: dz,
            });
        }
        "temperature" | "temp" | "T" | "t" => {
            let bc = ThermalBc::Temperature {
                value: ScalarExpr::Constant(num),
            };
            if lc_filter.is_none() {
                spec.patches[patch_idx].thermal = Some(bc.clone());
            }
            for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                if lc_filter.is_some() || lc.thermal_bcs.contains_key(patch_name) {
                    lc.thermal_bcs.insert(patch_name.to_string(), bc.clone());
                }
            }
        }
        "heat_flux" | "q" => {
            let bc = ThermalBc::HeatFlux {
                value: ScalarExpr::Constant(num),
            };
            if lc_filter.is_none() {
                spec.patches[patch_idx].thermal = Some(bc.clone());
            }
            for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                if lc_filter.is_some() || lc.thermal_bcs.contains_key(patch_name) {
                    lc.thermal_bcs.insert(patch_name.to_string(), bc.clone());
                }
            }
        }
        "convection_h" | "h" => {
            let update_conv = |existing: Option<&ThermalBc>| -> ThermalBc {
                let t_inf = match existing {
                    Some(ThermalBc::Convection { t_inf, .. }) => t_inf.clone(),
                    _ => ScalarExpr::Constant(DEFAULT_REFERENCE_TEMPERATURE_K),
                };
                ThermalBc::Convection {
                    h: ScalarExpr::Constant(num),
                    t_inf,
                }
            };
            if lc_filter.is_none() {
                let next = update_conv(spec.patches[patch_idx].thermal.as_ref());
                spec.patches[patch_idx].thermal = Some(next);
            }
            for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                if lc_filter.is_some() || lc.thermal_bcs.contains_key(patch_name) {
                    let next = update_conv(
                        lc.thermal_bcs
                            .get(patch_name)
                            .or(spec.patches[patch_idx].thermal.as_ref()),
                    );
                    lc.thermal_bcs.insert(patch_name.to_string(), next);
                }
            }
        }
        "convection_t_inf" | "t_inf" | "T_inf" => {
            let update_conv = |existing: Option<&ThermalBc>| -> Result<ThermalBc> {
                match existing {
                    Some(ThermalBc::Convection { h, .. }) => Ok(ThermalBc::Convection {
                        h: h.clone(),
                        t_inf: ScalarExpr::Constant(num),
                    }),
                    _ => Err(FeaError::InvalidCaseSpec(format!(
                        "sweep parameter '{full_key}' requires patch '{patch_name}' to have an existing convection BC with coefficient 'h'"
                    ))),
                }
            };
            if lc_filter.is_none() {
                let next = update_conv(spec.patches[patch_idx].thermal.as_ref())?;
                spec.patches[patch_idx].thermal = Some(next);
            }
            for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                if lc_filter.is_some() || lc.thermal_bcs.contains_key(patch_name) {
                    let next = update_conv(
                        lc.thermal_bcs
                            .get(patch_name)
                            .or(spec.patches[patch_idx].thermal.as_ref()),
                    )?;
                    lc.thermal_bcs.insert(patch_name.to_string(), next);
                }
            }
        }
        other => {
            return Err(FeaError::InvalidCaseSpec(format!(
                "unknown Boundary Patch sweep field '{other}' in '{full_key}' (hint: valid fields are force_x, force_y, force_z, force, pressure, traction_x, traction_y, traction_z, disp_x, disp_y, disp_z, temperature, heat_flux, convection_h, convection_t_inf)"
            )));
        }
    }

    Ok(FeaSweepParamTarget::BoundaryCondition)
}

fn apply_body_load_override(
    spec: &mut CaseSpec,
    full_key: &str,
    lc_filter: Option<&str>,
    field: &str,
    value: &SweepValue,
) -> Result<FeaSweepParamTarget> {
    let num = require_number(full_key, value)?;
    for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
        match field {
            "gravity_x" | "gx" | "gravity_y" | "gy" | "gravity_z" | "gz" => {
                let axis = match field {
                    "gravity_x" | "gx" => 0,
                    "gravity_y" | "gy" => 1,
                    _ => 2,
                };
                let mut g = lc.body_load.gravity.unwrap_or([0.0; 3]);
                g[axis] = num;
                lc.body_load.gravity = Some(g);
            }
            "gravity_scale" => {
                let base = lc.body_load.gravity.unwrap_or([0.0, 0.0, -9.80665]);
                lc.body_load.gravity = Some(scale3(base, num));
            }
            "body_force_x" | "body_force_y" | "body_force_z" => {
                let axis = match field {
                    "body_force_x" => 0,
                    "body_force_y" => 1,
                    _ => 2,
                };
                let mut comps = match lc.body_load.body_force {
                    Some(ref cur) => cur.components(),
                    None => [
                        ScalarExpr::Constant(0.0),
                        ScalarExpr::Constant(0.0),
                        ScalarExpr::Constant(0.0),
                    ],
                };
                comps[axis] = ScalarExpr::Constant(num);
                lc.body_load.body_force = Some(Vec3Expr::Components(comps));
            }
            other => {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "unknown body_load sweep field '{other}' in '{full_key}' (hint: gravity_x/y/z, gravity_scale, body_force_x/y/z)"
                )));
            }
        }
    }
    Ok(FeaSweepParamTarget::BodyLoad)
}

fn apply_thermal_override(
    spec: &mut CaseSpec,
    full_key: &str,
    field: &str,
    value: &SweepValue,
) -> Result<FeaSweepParamTarget> {
    let num = require_number(full_key, value)?;
    match field {
        "delta_t" => {
            spec.thermal.delta_t = Some(ScalarExpr::Constant(num));
            for lc in &mut spec.load_cases {
                lc.delta_t = Some(ScalarExpr::Constant(num));
            }
        }
        "volumetric_heat_source" | "q_dot" => {
            spec.thermal.volumetric_heat_source = Some(ScalarExpr::Constant(num));
            for lc in &mut spec.load_cases {
                lc.volumetric_heat_source = Some(ScalarExpr::Constant(num));
            }
        }
        "prescribed_temperature" | "temperature" | "T" => {
            spec.thermal.prescribed_temperature = Some(ScalarExpr::Constant(num));
            for lc in &mut spec.load_cases {
                lc.prescribed_temperature = Some(ScalarExpr::Constant(num));
            }
        }
        "reference_temperature" | "t_ref" => {
            spec.thermal.reference_temperature = Some(num);
        }
        other => {
            return Err(FeaError::InvalidCaseSpec(format!(
                "unknown thermal sweep field '{other}' in '{full_key}' (hint: delta_t, volumetric_heat_source, prescribed_temperature, reference_temperature)"
            )));
        }
    }
    Ok(FeaSweepParamTarget::Thermal)
}

fn apply_hook_override(
    spec: &mut CaseSpec,
    full_key: &str,
    rest: &str,
    value: &SweepValue,
) -> Result<FeaSweepParamTarget> {
    let mut parts = rest.split('.');
    let Some(hook_name) = parts.next().filter(|s| !s.is_empty()) else {
        return Err(FeaError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (expected hooks.<name>.<param>)"
        )));
    };
    let Some(param_name) = parts.next().filter(|s| !s.is_empty()) else {
        return Err(FeaError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (expected hooks.<name>.<param>)"
        )));
    };
    if parts.next().is_some() {
        return Err(FeaError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (expected hooks.<name>.<param>)"
        )));
    }

    let num = require_number(full_key, value)?;
    let Some(hook) = spec.hooks.iter_mut().find(|h| h.name == hook_name) else {
        let avail: Vec<&str> = spec.hooks.iter().map(|h| h.name.as_str()).collect();
        return Err(FeaError::InvalidCaseSpec(format!(
            "sweep parameter '{full_key}' targets unknown Physics Hook '{hook_name}' (declared hooks: {})",
            if avail.is_empty() {
                "none".to_string()
            } else {
                avail.join(", ")
            }
        )));
    };
    if !hook.params.contains_key(param_name) {
        let avail: Vec<&str> = hook.params.keys().map(String::as_str).collect();
        return Err(FeaError::InvalidCaseSpec(format!(
            "Physics Hook '{hook_name}' has no parameter '{param_name}' (available: {})",
            if avail.is_empty() {
                "none".to_string()
            } else {
                avail.join(", ")
            }
        )));
    }
    hook.params.insert(param_name.to_string(), num);
    let updated = hook.clone();
    propagate_hook_into_spec(spec, &updated)?;
    Ok(FeaSweepParamTarget::PhysicsHook)
}

/// Re-bind an updated [`PhysicsHookSpec`] into its corresponding `patches`/`load_cases`
/// expression slots so the solver evaluates the swept parameter values.
fn propagate_hook_into_spec(spec: &mut CaseSpec, h: &PhysicsHookSpec) -> Result<()> {
    let sexpr = ScalarExpr::Expr {
        expr: h.expr.clone(),
        params: h.params.clone(),
    };
    let lc_filter = h.load_case.as_deref();

    if h.field.requires_patch() {
        let Some(ref pname) = h.patch else {
            return Err(FeaError::InvalidCaseSpec(format!(
                "Physics Hook '{}' is missing required 'patch'",
                h.name
            )));
        };
        match h.field {
            FeaHookField::DisplacementX
            | FeaHookField::DisplacementY
            | FeaHookField::DisplacementZ => {
                if let Some(patch) = spec.patches.iter_mut().find(|p| p.name == *pname) {
                    let (mut dx, mut dy, mut dz) = match patch.constraint.take() {
                        Some(MechanicalBc::Displacement { x, y, z }) => (x, y, z),
                        _ => (None, None, None),
                    };
                    match h.field {
                        FeaHookField::DisplacementX => dx = Some(sexpr),
                        FeaHookField::DisplacementY => dy = Some(sexpr),
                        FeaHookField::DisplacementZ => dz = Some(sexpr),
                        _ => {}
                    }
                    patch.constraint = Some(MechanicalBc::Displacement {
                        x: dx,
                        y: dy,
                        z: dz,
                    });
                }
            }
            FeaHookField::Pressure => {
                for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                    lc.patch_loads.insert(
                        pname.clone(),
                        MechanicalBc::Pressure {
                            value: sexpr.clone(),
                        },
                    );
                }
            }
            FeaHookField::TractionX | FeaHookField::TractionY | FeaHookField::TractionZ => {
                let axis = match h.field {
                    FeaHookField::TractionX => 0,
                    FeaHookField::TractionY => 1,
                    _ => 2,
                };
                for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                    let mut comps = match lc.patch_loads.get(pname) {
                        Some(MechanicalBc::Traction { value }) => value.components(),
                        _ => [
                            ScalarExpr::Constant(0.0),
                            ScalarExpr::Constant(0.0),
                            ScalarExpr::Constant(0.0),
                        ],
                    };
                    comps[axis] = sexpr.clone();
                    lc.patch_loads.insert(
                        pname.clone(),
                        MechanicalBc::Traction {
                            value: Vec3Expr::Components(comps),
                        },
                    );
                }
            }
            FeaHookField::Temperature => {
                for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                    lc.thermal_bcs.insert(
                        pname.clone(),
                        ThermalBc::Temperature {
                            value: sexpr.clone(),
                        },
                    );
                }
            }
            FeaHookField::HeatFlux => {
                for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                    lc.thermal_bcs.insert(
                        pname.clone(),
                        ThermalBc::HeatFlux {
                            value: sexpr.clone(),
                        },
                    );
                }
            }
            FeaHookField::ConvectionH | FeaHookField::ConvectionTInf => {
                for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
                    let cur = lc.thermal_bcs.get(pname).cloned();
                    let next = match (h.field, cur) {
                        (FeaHookField::ConvectionH, Some(ThermalBc::Convection { t_inf, .. })) => {
                            ThermalBc::Convection {
                                h: sexpr.clone(),
                                t_inf,
                            }
                        }
                        (FeaHookField::ConvectionTInf, Some(ThermalBc::Convection { h: hh, .. })) => {
                            ThermalBc::Convection {
                                h: hh,
                                t_inf: sexpr.clone(),
                            }
                        }
                        (FeaHookField::ConvectionH, _) => ThermalBc::Convection {
                            h: sexpr.clone(),
                            t_inf: ScalarExpr::Constant(DEFAULT_REFERENCE_TEMPERATURE_K),
                        },
                        _ => continue,
                    };
                    lc.thermal_bcs.insert(pname.clone(), next);
                }
            }
            _ => {}
        }
    } else {
        for lc in target_load_cases_mut(&mut spec.load_cases, lc_filter) {
            match h.field {
                FeaHookField::BodyForceX | FeaHookField::BodyForceY | FeaHookField::BodyForceZ => {
                    let axis = match h.field {
                        FeaHookField::BodyForceX => 0,
                        FeaHookField::BodyForceY => 1,
                        _ => 2,
                    };
                    let mut comps = match lc.body_load.body_force {
                        Some(ref bf) => bf.components(),
                        None => [
                            ScalarExpr::Constant(0.0),
                            ScalarExpr::Constant(0.0),
                            ScalarExpr::Constant(0.0),
                        ],
                    };
                    comps[axis] = sexpr.clone();
                    lc.body_load.body_force = Some(Vec3Expr::Components(comps));
                }
                FeaHookField::HeatSource => lc.volumetric_heat_source = Some(sexpr.clone()),
                FeaHookField::DeltaT => lc.delta_t = Some(sexpr.clone()),
                _ => {}
            }
        }
    }
    Ok(())
}

fn target_load_cases_mut<'a>(
    load_cases: &'a mut [LoadCaseSpec],
    lc_filter: Option<&str>,
) -> Vec<&'a mut LoadCaseSpec> {
    if let Some(name) = lc_filter {
        load_cases
            .iter_mut()
            .filter(|lc| lc.name == name)
            .collect()
    } else {
        load_cases.iter_mut().collect()
    }
}

fn is_valid_forma_ident(name: &str) -> bool {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn is_top_level_assignment_for(line: &str, var: &str) -> bool {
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

fn script_contains_identifier(script: &str, ident: &str) -> bool {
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

fn inject_geometry_scalar(script: &str, var: &str, value: f64) -> String {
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

fn apply_geometry_scalar_override(
    spec: &mut CaseSpec,
    var: &str,
    value: f64,
    base_dir: Option<&Path>,
) -> Result<FeaSweepParamTarget> {
    if !is_valid_forma_ident(var) {
        return Err(FeaError::InvalidCaseSpec(format!(
            "geometry scalar sweep key '{var}' must be a valid Forma-Pipe identifier ([A-Za-z_][A-Za-z0-9_]*)"
        )));
    }
    let base_script = if let Some(ref inline) = spec.geometry.script {
        inline.clone()
    } else if let Some(ref script_rel) = spec.geometry.script_file {
        let p = PathBuf::from(script_rel);
        let resolved = if p.is_relative() {
            if let Some(dir) = base_dir {
                dir.join(p)
            } else {
                p
            }
        } else {
            p
        };
        std::fs::read_to_string(&resolved).map_err(|e| {
            FeaError::GeometryEval(format!(
                "failed to read geometry.script_file '{}': {e}",
                resolved.display()
            ))
        })?
    } else {
        return Err(FeaError::InvalidCaseSpec(format!(
            "geometry scalar sweep parameter '{var}' requires geometry.script or geometry.script_file"
        )));
    };

    if !script_contains_identifier(&base_script, var) {
        return Err(FeaError::InvalidCaseSpec(format!(
            "geometry scalar sweep parameter '{var}' does not appear as an identifier in the Forma-Pipe geometry script"
        )));
    }

    spec.geometry.script = Some(inject_geometry_scalar(&base_script, var, value));
    spec.geometry.script_file = None;
    Ok(FeaSweepParamTarget::GeometryScalar)
}

fn format_param_assignment(params: &BTreeMap<String, SweepValue>) -> String {
    let mut parts = Vec::with_capacity(params.len());
    for (k, v) in params {
        parts.push(format!("{k}={}", v.display_compact()));
    }
    parts.join(", ")
}
