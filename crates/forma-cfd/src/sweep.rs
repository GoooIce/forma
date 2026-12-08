//! Single-turn `Parametric Sweep` orchestration across `Forma-Pipe` geometry scalars,
//! `Boundary Patch` conditions, `Physics Hook` parameters, and fluid/thermal properties.

use crate::case_spec::{CaseSpec, HookField, HookTarget, PatchKind, SweepConfig};
use crate::charts::{render_sweep_png, render_sweep_svg, ChartOptions};
use crate::error::{CfdError, Result};
use crate::mesher::{generate_volume_mesh, MeshOutcome};
use crate::patches::bind_case_geometry;
use crate::physics_hook::{CompiledHookSet, HookVariant};
use crate::pipeline::{ArtifactKind, ArtifactRecord};
use crate::post::{fmt_compact_num, RunSummary};
use crate::solver::solve_screening;
use crate::vec3::{norm3, scale3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Execution options for [`run_sweep`].
#[derive(Debug, Clone, Default)]
pub struct SweepOptions {
    /// Optional base directory for resolving relative `script_file` / `stl_file` paths.
    pub base_dir: Option<PathBuf>,
    /// Optional output directory for persisting `sweep_report.json` and SVG/PNG trend charts.
    pub out_dir: Option<PathBuf>,
    /// Optional override for `spec.sweep` (useful for CLI/MCP ad-hoc sweeps).
    pub sweep: Option<SweepConfig>,
    /// Optional override for `SweepConfig::max_points` cap.
    pub max_points_override: Option<usize>,
    /// Optional override for chart rendering (`Some(false)` suppresses chart files).
    pub render_charts: Option<bool>,
    /// Optional `(width, height)` for rendered sweep trend charts (defaults to `800x460`).
    pub chart_size: Option<(usize, usize)>,
}

/// Classification of how a sweep parameter key was resolved onto a `CaseSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepParamTarget {
    /// Fluid thermo-physical property (`fluid.viscosity`, `fluid.density`, ...).
    Fluid,
    /// Thermal control (`thermal.volumetric_heat_source`, `thermal.initial_temperature`).
    Thermal,
    /// Boundary Patch condition (`bc.<patch>.u|q|T|p|ux|uy|uz`).
    BoundaryPatch,
    /// Physics Hook parameter (`hooks.<name>.<param>` or matching bare hook param).
    PhysicsHook,
    /// `Forma-Pipe` geometry scalar variable (`geom.<var>` or bare script variable).
    GeometryScalar,
}

/// Result of one evaluated design point in a `Parametric Sweep`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepPointResult {
    pub index: usize,
    pub params: BTreeMap<String, f64>,
    pub mesh_cells: usize,
    pub summary: RunSummary,
    pub elapsed_ms: f64,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Best-point indices across primary CFD figures of merit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SweepRankings {
    /// Index of the point with minimum finite `pressure_drop_pa`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_min_delta_p: Option<usize>,
    /// Index of the point with minimum finite `max_temp_k` (thermal runs only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_min_temp_max: Option<usize>,
    /// Index of the point with maximum finite `bulk_outlet_temp_k` (thermal runs only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_max_temp_out: Option<usize>,
}

/// Complete report produced by [`run_sweep`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepReport {
    pub case_name: String,
    pub param_names: Vec<String>,
    pub param_targets: BTreeMap<String, SweepParamTarget>,
    pub total_points: usize,
    pub converged_points: usize,
    pub thermal_active: bool,
    pub elapsed_ms: f64,
    pub points: Vec<SweepPointResult>,
    pub rankings: SweepRankings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_dir: Option<String>,
    #[serde(default)]
    pub artifacts: Vec<ArtifactRecord>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

impl SweepReport {
    /// Emit a compact ~120-token Markdown comparison table and ranking summary for AI agents.
    pub fn format_compact(&self) -> String {
        let status = if self.converged_points == self.total_points && self.warnings.is_empty() {
            "OK"
        } else {
            "WARN"
        };
        let mut out = String::with_capacity(512);
        let _ = writeln!(
            out,
            "SWEEP {status} [{}] pts={}/{} ({:.1}ms)",
            self.case_name, self.converged_points, self.total_points, self.elapsed_ms
        );

        // Markdown table header
        out.push_str("| # |");
        for name in &self.param_names {
            let _ = write!(out, " {name} |");
        }
        if self.thermal_active {
            out.push_str(" cells | conv | dP(Pa) | Umax(m/s) | T_out(K) | T_max(K) | m_err% | Q_err% | Re |\n");
        } else {
            out.push_str(" cells | conv | dP(Pa) | Umax(m/s) | m_err% | Re |\n");
        }

        let extra_cols = if self.thermal_active { 9 } else { 6 };
        out.push('|');
        for _ in 0..(1 + self.param_names.len() + extra_cols) {
            out.push_str("---|");
        }
        out.push('\n');

        for pt in &self.points {
            let _ = write!(out, "| {} |", pt.index);
            for name in &self.param_names {
                if let Some(&v) = pt.params.get(name) {
                    let _ = write!(out, " {} |", fmt_compact_num(v));
                } else {
                    out.push_str(" - |");
                }
            }
            let conv = if pt.summary.converged { "yes" } else { "no" };
            let re_str = pt
                .summary
                .reynolds_number
                .map(|r| format!("{r:.0}"))
                .unwrap_or_else(|| "-".into());
            if self.thermal_active {
                let tout = pt
                    .summary
                    .bulk_outlet_temp_k
                    .map(fmt_compact_num)
                    .unwrap_or_else(|| "-".into());
                let tmax = pt
                    .summary
                    .max_temp_k
                    .map(fmt_compact_num)
                    .unwrap_or_else(|| "-".into());
                let qerr = pt
                    .summary
                    .energy_imbalance_pct
                    .map(|q| format!("{q:.2}"))
                    .unwrap_or_else(|| "-".into());
                let _ = writeln!(
                    out,
                    " {} | {conv} | {} | {} | {tout} | {tmax} | {:.2} | {qerr} | {re_str} |",
                    pt.mesh_cells,
                    fmt_compact_num(pt.summary.pressure_drop_pa),
                    fmt_compact_num(pt.summary.max_velocity_m_s),
                    pt.summary.mass_imbalance_pct,
                );
            } else {
                let _ = writeln!(
                    out,
                    " {} | {conv} | {} | {} | {:.2} | {re_str} |",
                    pt.mesh_cells,
                    fmt_compact_num(pt.summary.pressure_drop_pa),
                    fmt_compact_num(pt.summary.max_velocity_m_s),
                    pt.summary.mass_imbalance_pct,
                );
            }
        }

        // Rankings footer
        let mut best_parts = Vec::new();
        if let Some(idx) = self.rankings.best_min_delta_p {
            if let Some(pt) = self.points.get(idx) {
                best_parts.push(format!(
                    "min_dP=#{idx}({}Pa)",
                    fmt_compact_num(pt.summary.pressure_drop_pa)
                ));
            }
        }
        if let Some(idx) = self.rankings.best_min_temp_max {
            if let Some(pt) = self.points.get(idx) {
                if let Some(tmax) = pt.summary.max_temp_k {
                    best_parts.push(format!("min_Tmax=#{idx}({}K)", fmt_compact_num(tmax)));
                }
            }
        }
        if let Some(idx) = self.rankings.best_max_temp_out {
            if let Some(pt) = self.points.get(idx) {
                if let Some(tout) = pt.summary.bulk_outlet_temp_k {
                    best_parts.push(format!("max_Tout=#{idx}({}K)", fmt_compact_num(tout)));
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

/// Execute a single-turn `Parametric Sweep` across declared `Forma-Pipe` geometry scalars,
/// `Boundary Patch` values, `Physics Hook` parameters, or fluid/thermal properties.
pub fn run_sweep(spec: &CaseSpec, opts: &SweepOptions) -> Result<SweepReport> {
    let t0 = Instant::now();
    spec.validate()?;

    let sweep_cfg = opts
        .sweep
        .as_ref()
        .or(spec.sweep.as_ref())
        .ok_or_else(|| {
            CfdError::InvalidCaseSpec(
                "Case Spec has no [sweep] configuration and no SweepConfig override was provided (hint: add [sweep.params] k = [v1, v2, v3])".into(),
            )
        })?;

    if sweep_cfg.params.is_empty() {
        return Err(CfdError::InvalidCaseSpec(
            "sweep.params must declare at least one parameter list (hint: e.g. [sweep.params] r = [0.015, 0.020, 0.025])".into(),
        ));
    }

    let max_points = opts.max_points_override.unwrap_or(sweep_cfg.max_points);
    if max_points == 0 {
        return Err(CfdError::InvalidCaseSpec(
            "sweep max_points must be >= 1".into(),
        ));
    }

    // Validate sweep entries and compute Cartesian product point count safely.
    let mut total_points = 1usize;
    let mut param_names = Vec::with_capacity(sweep_cfg.params.len());
    for (key, values) in &sweep_cfg.params {
        if key.trim().is_empty() {
            return Err(CfdError::InvalidCaseSpec(
                "sweep.params contains an empty parameter key".into(),
            ));
        }
        if values.is_empty() {
            return Err(CfdError::InvalidCaseSpec(format!(
                "sweep.params.{key} must contain at least one finite value"
            )));
        }
        for &v in values {
            if !v.is_finite() {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "sweep.params.{key} contains non-finite value {v}"
                )));
            }
        }
        total_points = total_points.checked_mul(values.len()).ok_or_else(|| {
            CfdError::InvalidCaseSpec(format!(
                "Parametric Sweep Cartesian product overflows point limit (max_points = {max_points}); reduce parameter lists"
            ))
        })?;
        param_names.push(key.clone());
    }

    if total_points > max_points {
        return Err(CfdError::InvalidCaseSpec(format!(
            "Parametric Sweep Cartesian product has {total_points} points, exceeding max_points cap ({max_points}) (hint: reduce parameter values in [sweep.params] or raise sweep.max_points)"
        )));
    }

    // Build deterministic row-major Cartesian product combinations.
    let combinations = build_cartesian_product(&sweep_cfg.params);

    // Pre-validate EVERY combination before solving point #0 so invalid points fail fast.
    let mut param_targets: BTreeMap<String, SweepParamTarget> = BTreeMap::new();
    let mut prepared_points: Vec<(BTreeMap<String, f64>, CaseSpec)> =
        Vec::with_capacity(combinations.len());
    for combo in combinations {
        let mut pt_spec = spec.clone();
        for (k, &v) in &combo {
            let target = apply_param_override(&mut pt_spec, k, v, opts.base_dir.as_deref())?;
            param_targets.entry(k.clone()).or_insert(target);
        }
        pt_spec.validate()?;
        prepared_points.push((combo, pt_spec));
    }

    let mut points = Vec::with_capacity(prepared_points.len());
    let mut warnings = Vec::new();
    let mut converged_points = 0usize;

    for (index, (combo, pt_spec)) in prepared_points.into_iter().enumerate() {
        let pt_t0 = Instant::now();

        let bound = bind_case_geometry(&pt_spec, opts.base_dir.as_deref())?;
        let resolved = pt_spec.resolve_for_geometry(&bound);
        let hooks = CompiledHookSet::compile(&resolved.hooks)?;
        let outcome = generate_volume_mesh(&bound, &resolved.mesh)?;

        let mesh = match outcome {
            MeshOutcome::Ready { mesh, .. } => mesh,
            MeshOutcome::Fallback { reason, .. } => {
                return Err(CfdError::MeshTopology(format!(
                    "sweep point #{index} ({}) failed volume mesh quality gate: {reason}",
                    format_param_assignment(&combo)
                )));
            }
        };

        let solve_out = solve_screening(&resolved, &mesh, &hooks, HookVariant::Baseline)?;
        let mut pt_warnings = solve_out.warnings;
        if solve_out.summary.converged {
            converged_points += 1;
        } else {
            let msg = format!(
                "point #{index} ({}) did not reach residual tolerance",
                format_param_assignment(&combo)
            );
            pt_warnings.push(msg.clone());
            warnings.push(msg);
        }

        points.push(SweepPointResult {
            index,
            params: combo,
            mesh_cells: mesh.n_cells,
            summary: solve_out.summary,
            elapsed_ms: pt_t0.elapsed().as_secs_f64() * 1e3,
            warnings: pt_warnings,
        });
    }

    let thermal_active = points
        .iter()
        .any(|p| p.summary.bulk_outlet_temp_k.is_some() || p.summary.max_temp_k.is_some());
    let rankings = compute_rankings(&points, thermal_active);

    let mut report = SweepReport {
        case_name: spec.name.clone(),
        param_names,
        param_targets,
        total_points: points.len(),
        converged_points,
        thermal_active,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        points,
        rankings,
        out_dir: opts.out_dir.as_ref().map(|p| p.display().to_string()),
        artifacts: Vec::new(),
        warnings,
    };

    if let Some(ref dir) = opts.out_dir {
        std::fs::create_dir_all(dir)?;

        let should_chart = opts.render_charts.unwrap_or(sweep_cfg.chart);
        if should_chart {
            let charts_dir = dir.join("charts");
            std::fs::create_dir_all(&charts_dir)?;
            let (width, height) = opts.chart_size.unwrap_or((800, 460));
            let chart_opts = ChartOptions {
                title: format!("Parametric Sweep: {}", spec.name),
                width,
                height,
                ..ChartOptions::default()
            };

            let svg = render_sweep_svg(&report, &chart_opts)?;
            let svg_path = charts_dir.join("sweep_trend.svg");
            std::fs::write(&svg_path, svg.as_bytes())?;
            report.artifacts.push(ArtifactRecord {
                kind: ArtifactKind::ChartSvg,
                path: svg_path.display().to_string(),
                bytes: svg.len(),
            });

            let png = render_sweep_png(&report, &chart_opts)?;
            let png_path = charts_dir.join("sweep_trend.png");
            std::fs::write(&png_path, &png)?;
            report.artifacts.push(ArtifactRecord {
                kind: ArtifactKind::ChartPng,
                path: png_path.display().to_string(),
                bytes: png.len(),
            });
        }

        let json_path = dir.join("sweep_report.json");
        let json_text = report.to_json_pretty()?;
        std::fs::write(&json_path, json_text.as_bytes())?;
        report.artifacts.push(ArtifactRecord {
            kind: ArtifactKind::RunSummary,
            path: json_path.display().to_string(),
            bytes: json_text.len(),
        });
    }

    Ok(report)
}

fn build_cartesian_product(
    params: &BTreeMap<String, Vec<f64>>,
) -> Vec<BTreeMap<String, f64>> {
    let mut combos = vec![BTreeMap::new()];
    for (key, values) in params {
        let mut next = Vec::with_capacity(combos.len() * values.len());
        for base in &combos {
            for &val in values {
                let mut entry = base.clone();
                entry.insert(key.clone(), val);
                next.push(entry);
            }
        }
        combos = next;
    }
    combos
}

fn compute_rankings(points: &[SweepPointResult], thermal_active: bool) -> SweepRankings {
    let any_converged = points.iter().any(|p| p.summary.converged);
    let eligible = |p: &&SweepPointResult| !any_converged || p.summary.converged;

    let best_min_delta_p = points
        .iter()
        .filter(eligible)
        .filter(|p| p.summary.pressure_drop_pa.is_finite())
        .min_by(|a, b| a.summary.pressure_drop_pa.total_cmp(&b.summary.pressure_drop_pa))
        .map(|p| p.index);

    let (best_min_temp_max, best_max_temp_out) = if thermal_active {
        let min_tmax = points
            .iter()
            .filter(eligible)
            .filter_map(|p| {
                p.summary
                    .max_temp_k
                    .filter(|v| v.is_finite())
                    .map(|v| (p.index, v))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(idx, _)| idx);

        let max_tout = points
            .iter()
            .filter(eligible)
            .filter_map(|p| {
                p.summary
                    .bulk_outlet_temp_k
                    .filter(|v| v.is_finite())
                    .map(|v| (p.index, v))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(idx, _)| idx);

        (min_tmax, max_tout)
    } else {
        (None, None)
    };

    SweepRankings {
        best_min_delta_p,
        best_min_temp_max,
        best_max_temp_out,
    }
}

fn apply_param_override(
    spec: &mut CaseSpec,
    key: &str,
    value: f64,
    base_dir: Option<&Path>,
) -> Result<SweepParamTarget> {
    let trimmed = key.trim();
    if let Some(field) = trimmed.strip_prefix("fluid.") {
        return apply_fluid_override(spec, field, value);
    }
    if let Some(field) = trimmed.strip_prefix("thermal.") {
        return apply_thermal_override(spec, field, value);
    }
    if let Some(rest) = trimmed
        .strip_prefix("bc.")
        .or_else(|| trimmed.strip_prefix("patches."))
    {
        return apply_bc_override(spec, trimmed, rest, value);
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
        return apply_geometry_scalar_override(spec, var, value, base_dir);
    }

    if trimmed.contains('.') {
        return Err(CfdError::InvalidCaseSpec(format!(
            "unsupported sweep parameter path '{trimmed}' (hint: use fluid.<prop>, thermal.<prop>, bc.<patch>.<u|q|T|p>, hooks.<name>.<param>, geom.<var>, or a bare hook/geometry variable name)"
        )));
    }

    // Bare key: match Physics Hook params first, otherwise inject into Forma-Pipe script.
    let mut matched_hook = false;
    for hook in &mut spec.hooks {
        if hook.params.contains_key(trimmed) {
            hook.params.insert(trimmed.to_string(), value);
            matched_hook = true;
        }
    }
    if matched_hook {
        return Ok(SweepParamTarget::PhysicsHook);
    }

    apply_geometry_scalar_override(spec, trimmed, value, base_dir)
}

fn apply_fluid_override(spec: &mut CaseSpec, field: &str, value: f64) -> Result<SweepParamTarget> {
    match field {
        "density" | "rho" => spec.fluid.density = value,
        "viscosity" | "mu" | "dynamic_viscosity" => spec.fluid.viscosity = value,
        "specific_heat" | "cp" => spec.fluid.specific_heat = value,
        "thermal_conductivity" | "k" => spec.fluid.thermal_conductivity = value,
        "reference_temperature" | "t_ref" => spec.fluid.reference_temperature = value,
        "reference_pressure" | "p_ref" => spec.fluid.reference_pressure = value,
        other => {
            return Err(CfdError::InvalidCaseSpec(format!(
                "unknown sweep parameter 'fluid.{other}' (hint: valid fluid fields are density, viscosity, specific_heat, thermal_conductivity, reference_temperature, reference_pressure)"
            )));
        }
    }
    Ok(SweepParamTarget::Fluid)
}

fn apply_thermal_override(
    spec: &mut CaseSpec,
    field: &str,
    value: f64,
) -> Result<SweepParamTarget> {
    match field {
        "volumetric_heat_source" | "q_dot" => {
            spec.thermal.volumetric_heat_source = Some(value);
            spec.thermal.enabled = true;
            spec.thermal.explicitly_disabled = false;
        }
        "initial_temperature" => {
            spec.thermal.initial_temperature = value;
            spec.thermal.enabled = true;
            spec.thermal.explicitly_disabled = false;
        }
        other => {
            return Err(CfdError::InvalidCaseSpec(format!(
                "unknown sweep parameter 'thermal.{other}' (hint: valid thermal fields are volumetric_heat_source, initial_temperature)"
            )));
        }
    }
    Ok(SweepParamTarget::Thermal)
}

fn remove_patch_hooks_for_fields(spec: &mut CaseSpec, patch_name: &str, fields: &[HookField]) {
    let mut removed_names = Vec::new();
    spec.hooks.retain(|h| {
        let targets_patch = h.patch.as_deref() == Some(patch_name)
            && matches!(
                h.target,
                HookTarget::BoundaryProfile | HookTarget::WallHeatFlux
            )
            && fields.contains(&h.field);
        if targets_patch {
            removed_names.push(h.name.clone());
            false
        } else {
            true
        }
    });
    if !removed_names.is_empty() {
        for p in &mut spec.patches {
            if p.name == patch_name {
                if let Some(ref hname) = p.hook {
                    if removed_names.iter().any(|r| r == hname) {
                        p.hook = None;
                    }
                }
            }
        }
    }
}

fn apply_bc_override(
    spec: &mut CaseSpec,
    full_key: &str,
    rest: &str,
    value: f64,
) -> Result<SweepParamTarget> {
    let mut parts = rest.split('.');
    let Some(patch_name) = parts.next().filter(|s| !s.is_empty()) else {
        return Err(CfdError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (hint: expected bc.<patch>.<field>, e.g. bc.inlet.u)"
        )));
    };
    let Some(field) = parts.next().filter(|s| !s.is_empty()) else {
        return Err(CfdError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (hint: expected bc.<patch>.<field>, e.g. bc.inlet.u)"
        )));
    };
    if parts.next().is_some() {
        return Err(CfdError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (hint: expected exactly two segments after 'bc.': bc.<patch>.<field>)"
        )));
    }

    let Some(patch_idx) = spec.patches.iter().position(|p| p.name == patch_name) else {
        let available: Vec<&str> = spec.patches.iter().map(|p| p.name.as_str()).collect();
        return Err(CfdError::InvalidCaseSpec(format!(
            "sweep parameter '{full_key}' targets unknown Boundary Patch '{patch_name}' (available patches: {})",
            available.join(", ")
        )));
    };

    match field {
        "u" | "velocity_magnitude" => {
            if spec.patches[patch_idx].kind == PatchKind::Inlet && value < 0.0 {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "sweep parameter '{full_key}' inlet velocity must be >= 0, got {value}"
                )));
            }
            // Preserve generated/shorthand parabolic profile hooks by updating `u_avg` in place.
            let patch_hook_name = spec.patches[patch_idx].hook.clone();
            let mut updated_hook = false;
            for hook in &mut spec.hooks {
                let matches_patch = hook.target == HookTarget::BoundaryProfile
                    && hook.field == HookField::Velocity
                    && (hook.patch.as_deref() == Some(patch_name)
                        || patch_hook_name.as_deref() == Some(hook.name.as_str()));
                if matches_patch && hook.params.contains_key("u_avg") {
                    hook.params.insert("u_avg".to_string(), value);
                    updated_hook = true;
                }
            }
            if !updated_hook {
                remove_patch_hooks_for_fields(
                    spec,
                    patch_name,
                    &[
                        HookField::Velocity,
                        HookField::VelocityX,
                        HookField::VelocityY,
                        HookField::VelocityZ,
                    ],
                );
                let patch = &mut spec.patches[patch_idx];
                if patch.kind == PatchKind::Wall
                    || (patch.velocity.is_some() && patch.velocity_magnitude.is_none())
                {
                    let next_v = if let Some(v) = patch.velocity {
                        let mag = norm3(v);
                        if mag > 1e-15 {
                            scale3(v, value / mag)
                        } else {
                            [value, 0.0, 0.0]
                        }
                    } else {
                        [value, 0.0, 0.0]
                    };
                    patch.velocity = Some(next_v);
                    patch.velocity_magnitude = None;
                } else {
                    patch.velocity_magnitude = Some(value);
                    patch.velocity = None;
                }
            }
        }
        "ux" | "velocity_x" | "uy" | "velocity_y" | "uz" | "velocity_z" => {
            remove_patch_hooks_for_fields(
                spec,
                patch_name,
                &[
                    HookField::Velocity,
                    HookField::VelocityX,
                    HookField::VelocityY,
                    HookField::VelocityZ,
                ],
            );
            let axis = match field {
                "ux" | "velocity_x" => 0,
                "uy" | "velocity_y" => 1,
                _ => 2,
            };
            let patch = &mut spec.patches[patch_idx];
            let mut v = patch.velocity.unwrap_or([0.0; 3]);
            v[axis] = value;
            patch.velocity = Some(v);
            patch.velocity_magnitude = None;
        }
        "p" | "pressure" => {
            remove_patch_hooks_for_fields(spec, patch_name, &[HookField::Pressure]);
            spec.patches[patch_idx].pressure = Some(value);
        }
        "T" | "t" | "temp" | "temperature" => {
            remove_patch_hooks_for_fields(
                spec,
                patch_name,
                &[HookField::Temperature, HookField::HeatFlux],
            );
            let patch = &mut spec.patches[patch_idx];
            patch.temperature = Some(value);
            patch.heat_flux = None;
            spec.thermal.enabled = true;
            spec.thermal.explicitly_disabled = false;
        }
        "q" | "heat_flux" => {
            remove_patch_hooks_for_fields(
                spec,
                patch_name,
                &[HookField::Temperature, HookField::HeatFlux],
            );
            let patch = &mut spec.patches[patch_idx];
            patch.heat_flux = Some(value);
            patch.temperature = None;
            spec.thermal.enabled = true;
            spec.thermal.explicitly_disabled = false;
        }
        other => {
            return Err(CfdError::InvalidCaseSpec(format!(
                "unknown Boundary Patch sweep field '{other}' in '{full_key}' (hint: valid fields are u, ux, uy, uz, p, T, q)"
            )));
        }
    }

    Ok(SweepParamTarget::BoundaryPatch)
}

fn apply_hook_override(
    spec: &mut CaseSpec,
    full_key: &str,
    rest: &str,
    value: f64,
) -> Result<SweepParamTarget> {
    let mut parts = rest.split('.');
    let Some(hook_name) = parts.next().filter(|s| !s.is_empty()) else {
        return Err(CfdError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (hint: expected hooks.<name>.<param>)"
        )));
    };
    let Some(param_name) = parts.next().filter(|s| !s.is_empty()) else {
        return Err(CfdError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (hint: expected hooks.<name>.<param>)"
        )));
    };
    if parts.next().is_some() {
        return Err(CfdError::InvalidCaseSpec(format!(
            "malformed sweep parameter '{full_key}' (hint: expected hooks.<name>.<param>)"
        )));
    }

    let Some(hook) = spec.hooks.iter_mut().find(|h| h.name == hook_name) else {
        let available: Vec<&str> = spec.hooks.iter().map(|h| h.name.as_str()).collect();
        return Err(CfdError::InvalidCaseSpec(format!(
            "sweep parameter '{full_key}' targets unknown Physics Hook '{hook_name}' (declared hooks: {})",
            if available.is_empty() {
                "none".to_string()
            } else {
                available.join(", ")
            }
        )));
    };

    if !hook.params.contains_key(param_name) {
        let available: Vec<&str> = hook.params.keys().map(String::as_str).collect();
        return Err(CfdError::InvalidCaseSpec(format!(
            "Physics Hook '{hook_name}' has no parameter '{param_name}' (available params: {})",
            if available.is_empty() {
                "none".to_string()
            } else {
                available.join(", ")
            }
        )));
    }

    hook.params.insert(param_name.to_string(), value);
    Ok(SweepParamTarget::PhysicsHook)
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
) -> Result<SweepParamTarget> {
    if !is_valid_forma_ident(var) {
        return Err(CfdError::InvalidCaseSpec(format!(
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
            CfdError::GeometryEval(format!(
                "failed to read geometry.script_file '{}': {e}",
                resolved.display()
            ))
        })?
    } else {
        return Err(CfdError::InvalidCaseSpec(format!(
            "geometry scalar sweep parameter '{var}' requires geometry.script or geometry.script_file (cannot sweep static stl_file)"
        )));
    };

    if !script_contains_identifier(&base_script, var) {
        return Err(CfdError::InvalidCaseSpec(format!(
            "geometry scalar sweep parameter '{var}' does not appear as an identifier in the Forma-Pipe geometry script (hint: check spelling or use bc.<patch>.<field>, fluid.<prop>, or hooks.<name>.<param>)"
        )));
    }

    spec.geometry.script = Some(inject_geometry_scalar(&base_script, var, value));
    spec.geometry.script_file = None;
    Ok(SweepParamTarget::GeometryScalar)
}

fn format_param_assignment(params: &BTreeMap<String, f64>) -> String {
    let mut parts = Vec::with_capacity(params.len());
    for (k, &v) in params {
        parts.push(format!("{k}={}", fmt_compact_num(v)));
    }
    parts.join(", ")
}
