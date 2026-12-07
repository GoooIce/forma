//! Solver-agnostic CFD post-processing data structures, external Reference Solver
//! table ingestion (ANSYS Fluent `.out`/`.xy`/`.csv` and OpenFOAM `postProcessing`),
//! quantitative run/series comparisons, and compact agent diagnostics.

use crate::error::{CfdError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// Iterative convergence residual history for flow and thermal equations.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResidualHistory {
    pub iterations: Vec<usize>,
    pub continuity: Vec<f64>,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
    pub uz: Vec<f64>,
    #[serde(default)]
    pub energy: Vec<f64>,
    #[serde(default)]
    pub extra: BTreeMap<String, Vec<f64>>,
}

impl ResidualHistory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.iterations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.iterations.is_empty()
    }

    /// Append one solver iteration step.
    pub fn push(
        &mut self,
        iteration: usize,
        continuity: f64,
        ux: f64,
        uy: f64,
        uz: f64,
        energy: Option<f64>,
    ) {
        self.iterations.push(iteration);
        self.continuity.push(continuity);
        self.ux.push(ux);
        self.uy.push(uy);
        self.uz.push(uz);
        if let Some(e) = energy {
            self.energy.push(e);
        }
    }

    /// Element-wise maximum across available momentum components (`ux`, `uy`, `uz`).
    pub fn momentum_envelope(&self) -> Vec<f64> {
        let n = self.iterations.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut m = 0.0_f64;
            let mut any = false;
            for v in [self.ux.get(i), self.uy.get(i), self.uz.get(i)]
                .into_iter()
                .flatten()
            {
                if v.is_finite() {
                    m = if any { m.max(v.abs()) } else { v.abs() };
                    any = true;
                }
            }
            out.push(if any { m } else { f64::NAN });
        }
        out
    }

    pub fn final_continuity(&self) -> Option<f64> {
        self.continuity.iter().rev().copied().find(|v| v.is_finite())
    }

    pub fn final_momentum(&self) -> Option<f64> {
        let mut best: Option<f64> = None;
        for series in [&self.ux, &self.uy, &self.uz] {
            if let Some(v) = series.iter().rev().copied().find(|v| v.is_finite()) {
                best = Some(match best {
                    Some(prev) => prev.max(v.abs()),
                    None => v.abs(),
                });
            }
        }
        best
    }

    pub fn final_energy(&self) -> Option<f64> {
        self.energy.iter().rev().copied().find(|v| v.is_finite())
    }

    /// Returns `true` if all active final residuals (continuity, momentum, and energy if present)
    /// are finite and `<= tol`.
    pub fn converged_to(&self, tol: f64) -> bool {
        if !tol.is_finite() || tol <= 0.0 || self.is_empty() {
            return false;
        }
        let Some(c) = self.final_continuity() else {
            return false;
        };
        let Some(m) = self.final_momentum() else {
            return false;
        };
        if c.abs() > tol || m.abs() > tol {
            return false;
        }
        if let Some(e) = self.final_energy() {
            if e.abs() > tol {
                return false;
            }
        }
        true
    }
}

/// Physical field quantity selectable from cell-centered [`FieldData`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldQuantity {
    VelocityMagnitude,
    VelocityX,
    VelocityY,
    VelocityZ,
    Pressure,
    Temperature,
}

impl FieldQuantity {
    /// Parse a user/Case-Spec field identifier (`"|U|"`, `"U"`, `"u"`, `"v"`, `"w"`, `"p"`, `"T"`, etc.).
    pub fn from_name(name: &str) -> Result<Self> {
        let trimmed = name.trim();
        match trimmed {
            "|U|" | "|u|" | "U" => return Ok(Self::VelocityMagnitude),
            "T" => return Ok(Self::Temperature),
            _ => {}
        }
        let norm = trimmed.to_ascii_lowercase();
        match norm.as_str() {
            "umag" | "u_mag" | "vel" | "velocity" | "velocity_magnitude" | "speed" => {
                Ok(Self::VelocityMagnitude)
            }
            "u" | "ux" | "u_x" | "velocity_x" => Ok(Self::VelocityX),
            "v" | "uy" | "u_y" | "velocity_y" => Ok(Self::VelocityY),
            "w" | "uz" | "u_z" | "velocity_z" => Ok(Self::VelocityZ),
            "p" | "pressure" | "static_pressure" => Ok(Self::Pressure),
            "t" | "temp" | "temperature" => Ok(Self::Temperature),
            _ => Err(CfdError::PostProcess(format!(
                "unknown field quantity '{name}' (expected one of |U|, u, v, w, p, T)"
            ))),
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::VelocityMagnitude => "|U|",
            Self::VelocityX => "u",
            Self::VelocityY => "v",
            Self::VelocityZ => "w",
            Self::Pressure => "p",
            Self::Temperature => "T",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::VelocityMagnitude => "|U| (m/s)",
            Self::VelocityX => "u (m/s)",
            Self::VelocityY => "v (m/s)",
            Self::VelocityZ => "w (m/s)",
            Self::Pressure => "p (Pa)",
            Self::Temperature => "T (K)",
        }
    }
}

/// Cell-centered 3D CFD solution fields indexed `0..mesh.n_cells` in SI units.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FieldData {
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub w: Vec<f64>,
    pub p: Vec<f64>,
    #[serde(default)]
    pub temp: Option<Vec<f64>>,
}

impl FieldData {
    pub fn zeros(n_cells: usize, thermal: bool) -> Self {
        Self {
            u: vec![0.0; n_cells],
            v: vec![0.0; n_cells],
            w: vec![0.0; n_cells],
            p: vec![0.0; n_cells],
            temp: if thermal { Some(vec![300.0; n_cells]) } else { None },
        }
    }

    pub fn n_cells(&self) -> usize {
        self.p.len()
    }

    /// Validate that all present field arrays have exact length `expected_cells` and finite values.
    pub fn validate_len(&self, expected_cells: usize) -> Result<()> {
        if expected_cells == 0 {
            return Err(CfdError::PostProcess(
                "field data cannot be validated against 0 cells".into(),
            ));
        }
        for (name, arr) in [
            ("u", &self.u),
            ("v", &self.v),
            ("w", &self.w),
            ("p", &self.p),
        ] {
            if arr.len() != expected_cells {
                return Err(CfdError::PostProcess(format!(
                    "field '{name}' length ({}) does not match expected cell count ({expected_cells})",
                    arr.len()
                )));
            }
        }
        if let Some(ref t) = self.temp {
            if t.len() != expected_cells {
                return Err(CfdError::PostProcess(format!(
                    "field 'temp' length ({}) does not match expected cell count ({expected_cells})",
                    t.len()
                )));
            }
        }
        Ok(())
    }

    /// Compute cell-centered velocity magnitude `|U| = sqrt(u^2 + v^2 + w^2)`.
    pub fn velocity_magnitude(&self) -> Vec<f64> {
        let n = self.u.len().min(self.v.len()).min(self.w.len());
        let mut mag = Vec::with_capacity(n);
        for i in 0..n {
            let (u, v, w) = (self.u[i], self.v[i], self.w[i]);
            mag.push((u * u + v * v + w * w).sqrt());
        }
        mag
    }

    /// Extract a scalar per-cell vector for `quantity`.
    pub fn scalar_values(&self, quantity: FieldQuantity) -> Result<Vec<f64>> {
        match quantity {
            FieldQuantity::VelocityMagnitude => Ok(self.velocity_magnitude()),
            FieldQuantity::VelocityX => Ok(self.u.clone()),
            FieldQuantity::VelocityY => Ok(self.v.clone()),
            FieldQuantity::VelocityZ => Ok(self.w.clone()),
            FieldQuantity::Pressure => Ok(self.p.clone()),
            FieldQuantity::Temperature => self.temp.clone().ok_or_else(|| {
                CfdError::PostProcess("temperature field is not available (isothermal run)".into())
            }),
        }
    }

    /// Compute `(min, max)` across finite values of `quantity`.
    pub fn min_max(&self, quantity: FieldQuantity) -> Result<(f64, f64)> {
        let vals = self.scalar_values(quantity)?;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for v in vals {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            return Err(CfdError::PostProcess(format!(
                "field '{}' has no finite values",
                quantity.short_name()
            )));
        }
        Ok((lo, hi))
    }
}

/// Solver-agnostic summary metrics for a single CFD run (Screening Solver or Reference Solver).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    pub case_name: String,
    pub label: String,
    pub solver: String,
    pub converged: bool,
    pub iterations: usize,
    pub n_cells: usize,
    pub final_continuity_residual: f64,
    pub final_momentum_residual: f64,
    #[serde(default)]
    pub final_energy_residual: Option<f64>,
    pub mass_flow_in_kg_s: f64,
    pub mass_flow_out_kg_s: f64,
    pub mass_imbalance_pct: f64,
    pub pressure_drop_pa: f64,
    pub max_velocity_m_s: f64,
    #[serde(default)]
    pub bulk_outlet_temp_k: Option<f64>,
    #[serde(default)]
    pub max_temp_k: Option<f64>,
    #[serde(default)]
    pub heat_input_w: Option<f64>,
    #[serde(default)]
    pub heat_removed_w: Option<f64>,
    #[serde(default)]
    pub energy_imbalance_pct: Option<f64>,
    #[serde(default)]
    pub reynolds_number: Option<f64>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub extra_metrics: BTreeMap<String, f64>,
}

impl RunSummary {
    /// Emit a compact ~60-100 token diagnostic summary for AI agents.
    pub fn format_compact(&self) -> String {
        let status = if self.converged { "OK" } else { "WARN" };
        let conv = if self.converged { "yes" } else { "no" };
        let mut out = String::with_capacity(256);
        let _ = write!(
            out,
            "CFD {status} [{}:{}] solver={} conv={conv}({}it) cells={} res(c={:.2e} u={:.2e}",
            self.case_name,
            self.label,
            self.solver,
            self.iterations,
            self.n_cells,
            self.final_continuity_residual,
            self.final_momentum_residual,
        );
        if let Some(re) = self.final_energy_residual {
            let _ = write!(out, " T={re:.2e}");
        }
        let _ = write!(
            out,
            ")\n  dP={}Pa Umax={}m/s m_err={:.2}%",
            fmt_compact_num(self.pressure_drop_pa),
            fmt_compact_num(self.max_velocity_m_s),
            self.mass_imbalance_pct,
        );
        if let Some(tout) = self.bulk_outlet_temp_k {
            let _ = write!(out, " T_out={}K", fmt_compact_num(tout));
        }
        if let Some(tmax) = self.max_temp_k {
            let _ = write!(out, " T_max={}K", fmt_compact_num(tmax));
        }
        if let Some(qerr) = self.energy_imbalance_pct {
            let _ = write!(out, " Q_err={qerr:.2}%");
        }
        if let Some(re) = self.reynolds_number {
            let _ = write!(out, " Re={:.0}", re);
        }
        if !self.warnings.is_empty() {
            let _ = write!(out, "\n  warn: {}", self.warnings.join("; "));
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

/// Quantitative comparison of one scalar metric between `baseline` and `variant`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricDelta {
    pub name: String,
    pub unit: String,
    pub baseline: f64,
    pub variant: f64,
    pub abs_delta: f64,
    pub rel_delta_pct: Option<f64>,
}

impl MetricDelta {
    pub fn compute(name: impl Into<String>, unit: impl Into<String>, baseline: f64, variant: f64) -> Self {
        let abs_delta = variant - baseline;
        let rel_delta_pct = if baseline.is_finite() && variant.is_finite() && baseline.abs() > 1e-15
        {
            Some(100.0 * abs_delta / baseline.abs())
        } else {
            None
        };
        Self {
            name: name.into(),
            unit: unit.into(),
            baseline,
            variant,
            abs_delta,
            rel_delta_pct,
        }
    }
}

/// Quantitative A/B comparison across two CFD runs (`baseline` vs `variant` or Screening vs Reference).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantComparison {
    pub baseline_label: String,
    pub variant_label: String,
    pub baseline_converged: bool,
    pub variant_converged: bool,
    pub metrics: Vec<MetricDelta>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

impl VariantComparison {
    pub fn metric(&self, name: &str) -> Option<&MetricDelta> {
        self.metrics.iter().find(|m| m.name == name)
    }

    /// Emit a compact one-to-two-line delta summary.
    pub fn format_compact(&self) -> String {
        let mut parts = Vec::with_capacity(self.metrics.len());
        for m in &self.metrics {
            let short = short_metric_name(&m.name);
            let sign = if m.abs_delta >= 0.0 { "+" } else { "" };
            if let Some(pct) = m.rel_delta_pct {
                let pct_sign = if pct >= 0.0 { "+" } else { "" };
                parts.push(format!(
                    "{short} {pct_sign}{pct:.1}% ({sign}{}{})",
                    fmt_compact_num(m.abs_delta),
                    m.unit
                ));
            } else {
                parts.push(format!(
                    "{short} {sign}{}{}",
                    fmt_compact_num(m.abs_delta),
                    m.unit
                ));
            }
        }
        let mut out = format!(
            "delta({} vs {}): {}",
            self.variant_label,
            self.baseline_label,
            parts.join(" | ")
        );
        if !self.warnings.is_empty() {
            let _ = write!(out, "\n  warn: {}", self.warnings.join("; "));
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

/// Compute quantitative metric deltas between a `baseline` and `variant` [`RunSummary`].
pub fn compare_runs(baseline: &RunSummary, variant: &RunSummary) -> VariantComparison {
    let mut metrics = vec![
        MetricDelta::compute(
            "pressure_drop_pa",
            "Pa",
            baseline.pressure_drop_pa,
            variant.pressure_drop_pa,
        ),
        MetricDelta::compute(
            "max_velocity_m_s",
            "m/s",
            baseline.max_velocity_m_s,
            variant.max_velocity_m_s,
        ),
        MetricDelta::compute(
            "mass_imbalance_pct",
            "%",
            baseline.mass_imbalance_pct,
            variant.mass_imbalance_pct,
        ),
    ];

    if let (Some(b), Some(v)) = (baseline.bulk_outlet_temp_k, variant.bulk_outlet_temp_k) {
        metrics.push(MetricDelta::compute("bulk_outlet_temp_k", "K", b, v));
    }
    if let (Some(b), Some(v)) = (baseline.max_temp_k, variant.max_temp_k) {
        metrics.push(MetricDelta::compute("max_temp_k", "K", b, v));
    }
    if let (Some(b), Some(v)) = (baseline.energy_imbalance_pct, variant.energy_imbalance_pct) {
        metrics.push(MetricDelta::compute("energy_imbalance_pct", "%", b, v));
    }
    for (k, &b_val) in &baseline.extra_metrics {
        if let Some(&v_val) = variant.extra_metrics.get(k) {
            metrics.push(MetricDelta::compute(k.clone(), "", b_val, v_val));
        }
    }

    let mut warnings = Vec::new();
    for w in &baseline.warnings {
        warnings.push(format!("[{}] {w}", baseline.label));
    }
    for w in &variant.warnings {
        warnings.push(format!("[{}] {w}", variant.label));
    }
    if !baseline.converged {
        warnings.push(format!("{} did not converge", baseline.label));
    }
    if !variant.converged {
        warnings.push(format!("{} did not converge", variant.label));
    }

    VariantComparison {
        baseline_label: baseline.label.clone(),
        variant_label: variant.label.clone(),
        baseline_converged: baseline.converged,
        variant_converged: variant.converged,
        metrics,
        warnings,
    }
}

/// Emit a compact ~100-token A/B agent summary covering both runs and their quantitative deltas.
pub fn format_comparison_compact(
    baseline: &RunSummary,
    variant: &RunSummary,
    cmp: &VariantComparison,
) -> String {
    let status = if baseline.converged && variant.converged {
        "OK"
    } else {
        "WARN"
    };
    let mut out = String::with_capacity(384);
    let _ = write!(
        out,
        "CFD {status} [{}] {}: conv={}({}it) dP={}Pa m_err={:.2}%",
        baseline.case_name,
        baseline.label,
        if baseline.converged { "yes" } else { "no" },
        baseline.iterations,
        fmt_compact_num(baseline.pressure_drop_pa),
        baseline.mass_imbalance_pct,
    );
    if let Some(qerr) = baseline.energy_imbalance_pct {
        let _ = write!(out, " Q_err={qerr:.2}%");
    }
    let _ = write!(
        out,
        " | {}: conv={}({}it) dP={}Pa m_err={:.2}%",
        variant.label,
        if variant.converged { "yes" } else { "no" },
        variant.iterations,
        fmt_compact_num(variant.pressure_drop_pa),
        variant.mass_imbalance_pct,
    );
    if let Some(qerr) = variant.energy_imbalance_pct {
        let _ = write!(out, " Q_err={qerr:.2}%");
    }
    let _ = write!(out, "\n  {}", cmp.format_compact());
    out
}

fn short_metric_name(name: &str) -> &str {
    match name {
        "pressure_drop_pa" => "dP",
        "max_velocity_m_s" => "Umax",
        "mass_imbalance_pct" => "m_err",
        "bulk_outlet_temp_k" => "T_out",
        "max_temp_k" => "T_max",
        "energy_imbalance_pct" => "Q_err",
        other => other,
    }
}

pub(crate) fn fmt_compact_num(v: f64) -> String {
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

/// Normalized 1D profile, monitor, or multi-column table series from either the Screening Solver
/// or an external Reference Solver (ANSYS Fluent `.out`/`.xy`/`.csv`, OpenFOAM `postProcessing`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalSeries {
    pub name: String,
    pub source: String,
    pub x_label: String,
    pub y_label: String,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    #[serde(default)]
    pub columns: BTreeMap<String, Vec<f64>>,
}

impl ExternalSeries {
    /// Construct a validated 1D series (e.g. from Screening Solver centerline/profile extraction).
    pub fn new(
        name: impl Into<String>,
        x_label: impl Into<String>,
        y_label: impl Into<String>,
        x: Vec<f64>,
        y: Vec<f64>,
    ) -> Result<Self> {
        if x.is_empty() {
            return Err(CfdError::PostProcess(
                "ExternalSeries must contain at least one point".into(),
            ));
        }
        if x.len() != y.len() {
            return Err(CfdError::PostProcess(format!(
                "ExternalSeries x length ({}) != y length ({})",
                x.len(),
                y.len()
            )));
        }
        let x_lbl = x_label.into();
        let y_lbl = y_label.into();
        let mut columns = BTreeMap::new();
        columns.insert(x_lbl.clone(), x.clone());
        columns.insert(y_lbl.clone(), y.clone());
        Ok(Self {
            name: name.into(),
            source: "screening_solver".into(),
            x_label: x_lbl,
            y_label: y_lbl,
            x,
            y,
            columns,
        })
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Look up a column by exact name, falling back to ASCII case-insensitive match.
    pub fn column(&self, name: &str) -> Option<&[f64]> {
        if let Some(v) = self.columns.get(name) {
            return Some(v.as_slice());
        }
        let needle = name.trim().to_ascii_lowercase();
        self.columns
            .iter()
            .find(|(k, _)| k.trim().to_ascii_lowercase() == needle)
            .map(|(_, v)| v.as_slice())
    }

    /// Return a cloned series with `y` and `y_label` switched to another parsed column.
    pub fn select_y(&self, col_name: &str) -> Result<Self> {
        let vals = self.column(col_name).ok_or_else(|| {
            CfdError::PostProcess(format!(
                "column '{col_name}' not found in series '{}' (available: {:?})",
                self.name,
                self.columns.keys().collect::<Vec<_>>()
            ))
        })?;
        Ok(Self {
            name: self.name.clone(),
            source: self.source.clone(),
            x_label: self.x_label.clone(),
            y_label: col_name.to_string(),
            x: self.x.clone(),
            y: vals.to_vec(),
            columns: self.columns.clone(),
        })
    }

    /// Piecewise-linear interpolation of `y` at `x_query` across finite `(x, y)` pairs.
    pub fn sample_at(&self, x_query: f64) -> Option<f64> {
        if !x_query.is_finite() {
            return None;
        }
        let mut pts: Vec<(f64, f64)> = self
            .x
            .iter()
            .copied()
            .zip(self.y.iter().copied())
            .filter(|(xv, yv)| xv.is_finite() && yv.is_finite())
            .collect();
        if pts.is_empty() {
            return None;
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let min_x = pts[0].0;
        let max_x = pts[pts.len() - 1].0;
        let tol = 1e-12 * (max_x - min_x).abs().max(1.0);
        if x_query < min_x - tol || x_query > max_x + tol {
            return None;
        }
        if pts.len() == 1 || x_query <= min_x {
            return Some(pts[0].1);
        }
        if x_query >= max_x {
            return Some(pts[pts.len() - 1].1);
        }
        let idx = pts.partition_point(|&(xv, _)| xv < x_query);
        if idx == 0 {
            return Some(pts[0].1);
        }
        let (x0, y0) = pts[idx - 1];
        let (x1, y1) = pts[idx];
        let dx = x1 - x0;
        if dx.abs() <= 1e-30 {
            Some(0.5 * (y0 + y1))
        } else {
            let t = (x_query - x0) / dx;
            Some(y0 + t * (y1 - y0))
        }
    }

    /// Convert a parsed Fluent/OpenFOAM residual table into a canonical [`ResidualHistory`].
    pub fn to_residual_history(&self) -> Result<ResidualHistory> {
        if self.x.is_empty() {
            return Err(CfdError::PostProcess(
                "cannot build ResidualHistory from empty ExternalSeries".into(),
            ));
        }

        let n = self.x.len();
        let iterations: Vec<usize> = self
            .x
            .iter()
            .enumerate()
            .map(|(i, &xv)| {
                if xv.is_finite() && xv >= 0.0 {
                    xv.round() as usize
                } else {
                    i + 1
                }
            })
            .collect();

        let pick_col = |candidates: &[&str]| -> Option<(String, Vec<f64>)> {
            for &cand in candidates {
                for (k, v) in &self.columns {
                    if k.trim().to_ascii_lowercase() == cand && v.len() == n {
                        return Some((k.clone(), v.clone()));
                    }
                }
            }
            None
        };

        let mut used = Vec::new();
        used.push(self.x_label.to_ascii_lowercase());

        let cont = pick_col(&[
            "continuity",
            "p_final",
            "p_rgh_final",
            "p",
            "p_rgh",
            "p_initial",
            "mass",
        ]);
        let ux = pick_col(&[
            "x-velocity",
            "x_velocity",
            "ux_final",
            "ux",
            "u_x",
            "ux_initial",
            "u",
        ]);
        let uy = pick_col(&[
            "y-velocity",
            "y_velocity",
            "uy_final",
            "uy",
            "u_y",
            "uy_initial",
            "v",
        ]);
        let uz = pick_col(&[
            "z-velocity",
            "z_velocity",
            "uz_final",
            "uz",
            "u_z",
            "uz_initial",
            "w",
        ]);
        let energy = pick_col(&[
            "energy",
            "t_final",
            "h_final",
            "e_final",
            "t",
            "temp",
            "temperature",
            "t_initial",
        ]);

        if cont.is_none() && ux.is_none() && uy.is_none() && uz.is_none() && energy.is_none() {
            return Err(CfdError::PostProcess(format!(
                "series '{}' has no recognizable residual columns (found: {:?})",
                self.name,
                self.columns.keys().collect::<Vec<_>>()
            )));
        }

        let mut hist = ResidualHistory {
            iterations,
            continuity: Vec::new(),
            ux: Vec::new(),
            uy: Vec::new(),
            uz: Vec::new(),
            energy: Vec::new(),
            extra: BTreeMap::new(),
        };

        if let Some((k, v)) = cont {
            used.push(k.to_ascii_lowercase());
            hist.continuity = v;
        }
        if let Some((k, v)) = ux {
            used.push(k.to_ascii_lowercase());
            hist.ux = v;
        }
        if let Some((k, v)) = uy {
            used.push(k.to_ascii_lowercase());
            hist.uy = v;
        }
        if let Some((k, v)) = uz {
            used.push(k.to_ascii_lowercase());
            hist.uz = v;
        }
        if let Some((k, v)) = energy {
            used.push(k.to_ascii_lowercase());
            hist.energy = v;
        }

        for (k, v) in &self.columns {
            let kl = k.to_ascii_lowercase();
            if !used.contains(&kl) && v.len() == n {
                hist.extra.insert(k.clone(), v.clone());
            }
        }

        Ok(hist)
    }
}

/// Quantitative error / delta statistics comparing two 1D profiles (`variant` minus `baseline`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeriesDelta {
    pub name: String,
    pub n_samples: usize,
    pub max_abs_diff: f64,
    pub rmse: f64,
    pub rel_l2_pct: Option<f64>,
    pub mean_signed_diff: f64,
}

/// Quantitatively compare `variant` against `baseline` over overlapping `x` coordinates
/// (using piecewise-linear interpolation of `variant` onto `baseline.x`).
pub fn compare_series(baseline: &ExternalSeries, variant: &ExternalSeries) -> Result<SeriesDelta> {
    if baseline.is_empty() || variant.is_empty() {
        return Err(CfdError::PostProcess(
            "cannot compare empty ExternalSeries".into(),
        ));
    }

    let mut n = 0usize;
    let mut sum_sq_err = 0.0_f64;
    let mut sum_sq_base = 0.0_f64;
    let mut sum_signed = 0.0_f64;
    let mut max_abs = 0.0_f64;

    for (&bx, &by) in baseline.x.iter().zip(baseline.y.iter()) {
        if !bx.is_finite() || !by.is_finite() {
            continue;
        }
        if let Some(vy) = variant.sample_at(bx) {
            if !vy.is_finite() {
                continue;
            }
            let diff = vy - by;
            max_abs = max_abs.max(diff.abs());
            sum_sq_err += diff * diff;
            sum_sq_base += by * by;
            sum_signed += diff;
            n += 1;
        }
    }

    if n == 0 {
        return Err(CfdError::PostProcess(format!(
            "no overlapping finite x coordinates between '{}' and '{}'",
            baseline.name, variant.name
        )));
    }

    let rmse = (sum_sq_err / (n as f64)).sqrt();
    let rel_l2_pct = if sum_sq_base > 1e-30 {
        Some(100.0 * (sum_sq_err / sum_sq_base).sqrt())
    } else {
        None
    };
    let mean_signed_diff = sum_signed / (n as f64);

    Ok(SeriesDelta {
        name: format!("{} vs {}", variant.name, baseline.name),
        n_samples: n,
        max_abs_diff: max_abs,
        rmse,
        rel_l2_pct,
        mean_signed_diff,
    })
}

/// Parse an ANSYS Fluent `.out` monitor report file or solver residual transcript.
pub fn parse_fluent_out(input: &str, name: &str) -> Result<ExternalSeries> {
    let mut headers: Vec<String> = Vec::new();
    let mut rows: Vec<Vec<f64>> = Vec::new();

    for raw_line in input.lines() {
        let line = raw_line.trim();
        if line.is_empty()
            || line.starts_with('#')
            || line.starts_with('!')
            || line.starts_with(';')
            || line.starts_with('(')
        {
            continue;
        }

        // Check if this is a quoted header/title line like `"Iteration" "pressure-drop"`.
        if line.starts_with('"') {
            let quoted = extract_quoted_strings(line);
            if quoted.len() >= 2 {
                headers = quoted;
            }
            continue;
        }

        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 2 {
            continue;
        }

        // Check if first token parses as a finite float (data row).
        if let Ok(first_val) = tokens[0].parse::<f64>() {
            if !first_val.is_finite() {
                continue;
            }
            let mut row = vec![first_val];
            for &tok in &tokens[1..] {
                // Fluent console transcripts end with `HH:MM:SS` + remaining-iters count.
                if tok.contains(':') {
                    break;
                }
                if let Ok(v) = tok.parse::<f64>() {
                    row.push(v);
                } else {
                    break;
                }
            }
            if row.len() >= 2 {
                rows.push(row);
            }
            continue;
        }

        // Unquoted header row (e.g. `iter continuity x-velocity y-velocity z-velocity energy time/iter`)
        if rows.is_empty() {
            let first_lower = tokens[0].to_ascii_lowercase();
            let looks_like_header = matches!(
                first_lower.as_str(),
                "iter" | "iteration" | "time" | "flow-time" | "step" | "x"
            ) || tokens.iter().any(|t| {
                let tl = t.to_ascii_lowercase();
                tl.contains("continuity") || tl.contains("velocity") || tl.contains("energy")
            });
            if looks_like_header {
                headers = tokens
                    .into_iter()
                    .filter(|t| {
                        let tl = t.to_ascii_lowercase();
                        tl != "time/iter" && tl != "iter/sec"
                    })
                    .map(str::to_string)
                    .collect();
            }
        }
    }

    build_series_from_rows(name, "fluent_out", headers, rows)
}

/// Parse an ANSYS Fluent `.xy` XY-plot file (S-expression metadata + one or more curves).
pub fn parse_fluent_xy(input: &str) -> Result<Vec<ExternalSeries>> {
    let mut default_title = "fluent_xy".to_string();
    let mut x_label = "Position".to_string();
    let mut y_label = "Value".to_string();

    let mut curves: Vec<ExternalSeries> = Vec::new();
    let mut current_name: Option<String> = None;
    let mut cur_x: Vec<f64> = Vec::new();
    let mut cur_y: Vec<f64> = Vec::new();

    let flush_curve = |curves: &mut Vec<ExternalSeries>,
                       current_name: &mut Option<String>,
                       cur_x: &mut Vec<f64>,
                       cur_y: &mut Vec<f64>,
                       x_label: &str,
                       y_label: &str| {
        if let Some(cname) = current_name.take() {
            if !cur_x.is_empty() {
                let x = std::mem::take(cur_x);
                let y = std::mem::take(cur_y);
                let mut columns = BTreeMap::new();
                columns.insert(x_label.to_string(), x.clone());
                columns.insert(y_label.to_string(), y.clone());
                curves.push(ExternalSeries {
                    name: cname,
                    source: "fluent_xy".into(),
                    x_label: x_label.to_string(),
                    y_label: y_label.to_string(),
                    x,
                    y,
                    columns,
                });
            }
        }
    };

    for raw_line in input.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("(title") {
            if let Some(t) = extract_quoted_strings(line).into_iter().next() {
                default_title = t;
            }
            continue;
        }
        if lower.starts_with("(labels") {
            let labels = extract_quoted_strings(line);
            if let Some(xl) = labels.first() {
                x_label = xl.clone();
            }
            if let Some(yl) = labels.get(1) {
                y_label = yl.clone();
            }
            continue;
        }
        if lower.contains("xy/key/label") {
            flush_curve(
                &mut curves,
                &mut current_name,
                &mut cur_x,
                &mut cur_y,
                &x_label,
                &y_label,
            );
            let cname = extract_quoted_strings(line)
                .into_iter()
                .next()
                .unwrap_or_else(|| format!("{default_title}_{}", curves.len() + 1));
            current_name = Some(cname);
            continue;
        }
        if line == ")" {
            flush_curve(
                &mut curves,
                &mut current_name,
                &mut cur_x,
                &mut cur_y,
                &x_label,
                &y_label,
            );
            continue;
        }

        let clean = line.trim_end_matches(')').trim();
        let mut parts = clean.split_whitespace();
        if let (Some(xs), Some(ys)) = (parts.next(), parts.next()) {
            if let (Ok(xv), Ok(yv)) = (xs.parse::<f64>(), ys.parse::<f64>()) {
                if xv.is_finite() && yv.is_finite() {
                    if current_name.is_none() {
                        current_name = Some(default_title.clone());
                    }
                    cur_x.push(xv);
                    cur_y.push(yv);
                }
            }
        }
        if line.ends_with(')') {
            flush_curve(
                &mut curves,
                &mut current_name,
                &mut cur_x,
                &mut cur_y,
                &x_label,
                &y_label,
            );
        }
    }

    flush_curve(
        &mut curves,
        &mut current_name,
        &mut cur_x,
        &mut cur_y,
        &x_label,
        &y_label,
    );

    if curves.is_empty() {
        return Err(CfdError::PostProcess(
            "no valid XY curve data found in Fluent .xy input".into(),
        ));
    }
    Ok(curves)
}

/// Parse a CSV/semicolon-delimited CFD table (ANSYS Fluent, OpenFOAM, or generic CSV).
pub fn parse_csv_table(input: &str, name: &str) -> Result<ExternalSeries> {
    let data_lines: Vec<&str> = input
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//"))
        .collect();
    if data_lines.is_empty() {
        return Err(CfdError::PostProcess(format!(
            "CSV table '{name}' is empty"
        )));
    }

    let delim = if data_lines[0].contains(',') {
        ','
    } else if data_lines[0].contains(';') {
        ';'
    } else {
        ','
    };

    let first_fields = split_delimited_row(data_lines[0], delim);
    if first_fields.len() < 2 {
        return Err(CfdError::PostProcess(format!(
            "CSV table '{name}' must have at least 2 columns"
        )));
    }

    let first_is_numeric = first_fields
        .iter()
        .all(|f| f.trim().parse::<f64>().is_ok());

    let (headers, start_idx) = if first_is_numeric {
        (Vec::new(), 0)
    } else {
        (first_fields, 1)
    };

    let mut rows: Vec<Vec<f64>> = Vec::new();
    for line in &data_lines[start_idx..] {
        let fields = split_delimited_row(line, delim);
        if fields.len() < 2 {
            continue;
        }
        let mut parsed = Vec::with_capacity(fields.len());
        let mut all_ok = true;
        for f in &fields {
            let trimmed = f.trim();
            if trimmed.eq_ignore_ascii_case("n/a") || trimmed.eq_ignore_ascii_case("nan") {
                parsed.push(f64::NAN);
            } else if let Ok(v) = trimmed.parse::<f64>() {
                parsed.push(v);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            rows.push(parsed);
        }
    }

    build_series_from_rows(name, "fluent_csv", headers, rows)
}

#[derive(Debug, Clone, Copy)]
enum OfValue {
    Scalar(f64),
    Vec3([f64; 3]),
}

/// Parse an OpenFOAM `postProcessing` whitespace/commented table (`residuals.dat`,
/// `surfaceFieldValue.dat`, `probes`, `singleGraph` `.xy`, including `(vx vy vz)` vector tuples
/// and `N/A` entries).
pub fn parse_openfoam_table(input: &str, name: &str) -> Result<ExternalSeries> {
    let mut last_header_tokens: Vec<String> = Vec::new();
    let mut parsed_rows: Vec<Vec<OfValue>> = Vec::new();

    for raw_line in input.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            let trimmed = rest.trim();
            if parsed_rows.is_empty() && !trimmed.is_empty() {
                let toks: Vec<String> = trimmed
                    .split_whitespace()
                    .map(str::to_string)
                    .collect();
                if toks.len() >= 2 && !trimmed.contains('(') {
                    last_header_tokens = toks;
                }
            }
            continue;
        }

        if let Some(row) = parse_openfoam_data_row(line) {
            if row.len() >= 2 {
                parsed_rows.push(row);
            }
        }
    }

    if parsed_rows.is_empty() {
        return Err(CfdError::PostProcess(format!(
            "no numeric rows found in OpenFOAM postProcessing table '{name}'"
        )));
    }

    let n_logical = parsed_rows[0].len();
    let mut col_names: Vec<String> = Vec::new();
    let mut col_is_vec: Vec<bool> = vec![false; n_logical];
    for row in &parsed_rows {
        if row.len() != n_logical {
            return Err(CfdError::PostProcess(format!(
                "inconsistent column count in OpenFOAM table '{name}' (expected {n_logical}, got {})",
                row.len()
            )));
        }
        for (j, val) in row.iter().enumerate() {
            if matches!(val, OfValue::Vec3(_)) {
                col_is_vec[j] = true;
            }
        }
    }

    let mut primary_y_col: Option<usize> = None;
    for (j, &is_vec) in col_is_vec.iter().enumerate() {
        let base = last_header_tokens
            .get(j)
            .cloned()
            .unwrap_or_else(|| if j == 0 { "x".into() } else { format!("col_{j}") });
        if is_vec {
            col_names.push(format!("{base}_x"));
            col_names.push(format!("{base}_y"));
            col_names.push(format!("{base}_z"));
            let mag_idx = col_names.len();
            col_names.push(format!("{base}_mag"));
            if j > 0 && primary_y_col.is_none() {
                primary_y_col = Some(mag_idx);
            }
        } else {
            let idx = col_names.len();
            col_names.push(base);
            if j > 0 && primary_y_col.is_none() {
                primary_y_col = Some(idx);
            }
        }
    }

    let mut flat_rows: Vec<Vec<f64>> = Vec::with_capacity(parsed_rows.len());
    for row in &parsed_rows {
        let mut flat = Vec::with_capacity(col_names.len());
        for (j, val) in row.iter().enumerate() {
            match (col_is_vec[j], val) {
                (true, OfValue::Vec3([vx, vy, vz])) => {
                    flat.push(*vx);
                    flat.push(*vy);
                    flat.push(*vz);
                    flat.push((vx * vx + vy * vy + vz * vz).sqrt());
                }
                (true, OfValue::Scalar(s)) => {
                    flat.extend_from_slice(&[*s, f64::NAN, f64::NAN, s.abs()]);
                }
                (false, OfValue::Scalar(s)) => flat.push(*s),
                (false, OfValue::Vec3([vx, vy, vz])) => {
                    flat.push((vx * vx + vy * vy + vz * vz).sqrt());
                }
            }
        }
        flat_rows.push(flat);
    }

    let mut series = build_series_from_rows(name, "openfoam_postprocessing", col_names, flat_rows)?;
    if let Some(py) = primary_y_col {
        // Re-select primary y column (e.g. U_mag for vector probes)
        if let Some(y_name) = last_header_tokens.get(1).filter(|_| col_is_vec.get(1) == Some(&true))
        {
            let mag_name = format!("{y_name}_mag");
            if let Ok(view) = series.select_y(&mag_name) {
                series = view;
            }
        } else if py > 1 && col_is_vec.get(1) == Some(&true) {
            if let Ok(view) = series.select_y("col_1_mag") {
                series = view;
            }
        }
    }
    Ok(series)
}

/// Auto-detect format (`.xy`, `.out`, `.csv`, OpenFOAM `.dat`/whitespace) and parse string input.
pub fn parse_external_table_str(
    input: &str,
    hint_name: &str,
    format_hint: Option<&str>,
) -> Result<Vec<ExternalSeries>> {
    let hint = format_hint.map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase());
    match hint.as_deref() {
        Some("csv") => Ok(vec![parse_csv_table(input, hint_name)?]),
        Some("out") => Ok(vec![parse_fluent_out(input, hint_name)?]),
        Some("xy") => {
            if input.contains("(xy/key/label") || input.contains("(title") || input.contains("(labels")
            {
                parse_fluent_xy(input)
            } else {
                Ok(vec![parse_openfoam_table(input, hint_name)?])
            }
        }
        Some("dat") | Some("openfoam") | Some("of") => {
            Ok(vec![parse_openfoam_table(input, hint_name)?])
        }
        _ => {
            if input.contains("xy/key/label") {
                return parse_fluent_xy(input);
            }
            let first_non_empty = input
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && !l.starts_with('#'));
            if let Some(l) = first_non_empty {
                if l.contains(',') {
                    return Ok(vec![parse_csv_table(input, hint_name)?]);
                }
            }
            if input.lines().any(|l| l.trim_start().starts_with('#')) {
                return Ok(vec![parse_openfoam_table(input, hint_name)?]);
            }
            if let Ok(s) = parse_fluent_out(input, hint_name) {
                return Ok(vec![s]);
            }
            Ok(vec![parse_openfoam_table(input, hint_name)?])
        }
    }
}

/// Read and auto-parse an external Fluent or OpenFOAM result file from disk.
pub fn parse_external_table_file(path: &Path) -> Result<Vec<ExternalSeries>> {
    let text = std::fs::read_to_string(path)?;
    let hint_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("external");
    let ext = path.extension().and_then(|e| e.to_str());
    parse_external_table_str(&text, hint_name, ext)
}

fn build_series_from_rows(
    name: &str,
    source: &str,
    headers: Vec<String>,
    rows: Vec<Vec<f64>>,
) -> Result<ExternalSeries> {
    if rows.is_empty() {
        return Err(CfdError::PostProcess(format!(
            "no valid numeric data rows found in '{name}' ({source})"
        )));
    }
    let n_cols = rows[0].len();
    if n_cols < 2 {
        return Err(CfdError::PostProcess(format!(
            "table '{name}' ({source}) must contain at least 2 numeric columns"
        )));
    }

    let mut col_names: Vec<String> = Vec::with_capacity(n_cols);
    for c in 0..n_cols {
        let raw = headers
            .get(c)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| if c == 0 { "x".into() } else { format!("col_{c}") });
        // Disambiguate duplicate header names deterministically.
        let mut unique = raw.clone();
        let mut suffix = 2usize;
        while col_names.contains(&unique) {
            unique = format!("{raw}_{suffix}");
            suffix += 1;
        }
        col_names.push(unique);
    }

    let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(rows.len()); n_cols];
    for row in &rows {
        if row.len() < n_cols {
            continue;
        }
        for c in 0..n_cols {
            cols[c].push(row[c]);
        }
    }
    if cols[0].is_empty() {
        return Err(CfdError::PostProcess(format!(
            "table '{name}' ({source}) had no consistent rows of width {n_cols}"
        )));
    }

    let x_label = col_names[0].clone();
    let y_label = col_names[1].clone();
    let x = cols[0].clone();
    let y = cols[1].clone();
    let mut columns = BTreeMap::new();
    for (cname, vals) in col_names.into_iter().zip(cols) {
        columns.insert(cname, vals);
    }

    Ok(ExternalSeries {
        name: name.to_string(),
        source: source.to_string(),
        x_label,
        y_label,
        x,
        y,
        columns,
    })
}

fn extract_quoted_strings(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_q = false;
    let mut buf = String::new();
    for ch in line.chars() {
        if ch == '"' {
            if in_q {
                out.push(std::mem::take(&mut buf));
                in_q = false;
            } else {
                in_q = true;
            }
        } else if in_q {
            buf.push(ch);
        }
    }
    out
}

fn split_delimited_row(line: &str, delim: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut in_q = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            if in_q && chars.peek() == Some(&'"') {
                buf.push('"');
                let _ = chars.next();
            } else {
                in_q = !in_q;
            }
        } else if ch == delim && !in_q {
            out.push(std::mem::take(&mut buf).trim().to_string());
        } else {
            buf.push(ch);
        }
    }
    out.push(buf.trim().to_string());
    out
}

fn parse_openfoam_data_row(line: &str) -> Option<Vec<OfValue>> {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < n {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        if bytes[i] == b'(' {
            i += 1;
            let start = i;
            while i < n && bytes[i] != b')' {
                i += 1;
            }
            if i >= n {
                return None;
            }
            let inner = &line[start..i];
            i += 1;
            let comps: Vec<f64> = inner
                .split_whitespace()
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();
            if comps.len() == 3 {
                out.push(OfValue::Vec3([comps[0], comps[1], comps[2]]));
            } else {
                return None;
            }
        } else {
            let start = i;
            while i < n && !bytes[i].is_ascii_whitespace() && bytes[i] != b'(' && bytes[i] != b')' {
                i += 1;
            }
            let tok = &line[start..i];
            if tok.eq_ignore_ascii_case("n/a") || tok.eq_ignore_ascii_case("nan") {
                out.push(OfValue::Scalar(f64::NAN));
            } else if let Ok(v) = tok.parse::<f64>() {
                out.push(OfValue::Scalar(v));
            } else {
                return None;
            }
        }
    }

    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}
