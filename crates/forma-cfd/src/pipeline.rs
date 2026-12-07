//! Fused single-turn CFD execution pipeline (`CaseSpec` -> `Boundary Patches` ->
//! `Volume Mesh` + quality gate -> `Screening Solver` -> `Reference Solver` exports ->
//! headless SVG/PNG charts & 2D field slices -> compact diagnostics & JSON report),
//! plus shared `inspect`, `export`, and `compare` orchestration for CLI and MCP.

use crate::case_spec::{CaseSpec, ChartFormat, ChartKind, ChartSpec};
use crate::charts::{
    render_comparison_png, render_comparison_svg, render_metric_comparison_png,
    render_metric_comparison_svg, render_residuals_png, render_residuals_svg, ChartOptions,
};
use crate::error::{CfdError, Result};
use crate::export_fluent::export_fluent_bundle;
use crate::export_openfoam::export_openfoam_case;
use crate::gci::{run_gci_bound, GciOptions, GciReport, GciStatus};
use crate::mesher::{generate_volume_mesh, MeshOutcome, MeshQualityReport, MesherKind};
use crate::patches::{bind_case_geometry, PatchBindingSummary};
use crate::physics_hook::{CompiledHookSet, HookVariant};
use crate::post::{
    compare_runs, compare_series, format_comparison_compact, parse_external_table_str,
    ExternalSeries, MetricDelta, RunSummary, SeriesDelta, VariantComparison,
};
use crate::slice::{
    render_slice_grid_png, render_slice_grid_svg, sample_field_slice, SliceOptions,
};
use crate::solver::{solve_both_variants, solve_screening, SolveOutput, SolvePairOutput};
use crate::udf_codegen::emit_fluent_udf_pair;
use crate::udf_lint::{lint_fluent_udf, UdfLintReport};
use crate::volume_mesh::VolumeMesh;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Options controlling the single-turn [`run_case`] pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunOptions {
    /// Optional base directory for resolving relative geometry file paths (`script_file`, `stl_file`).
    #[serde(default)]
    pub base_dir: Option<PathBuf>,
    /// Execute the built-in `Screening Solver` (`true` by default).
    #[serde(default = "default_true")]
    pub solve: bool,
    /// Write multi-solid STL & `Reference Solver` exports when `out_dir` is provided (`true` by default).
    #[serde(default = "default_true")]
    pub export: bool,
    /// Render headless SVG/PNG charts & 2D field slices when `out_dir` is provided (`true` by default).
    #[serde(default = "default_true")]
    pub charts: bool,
    /// Optional override for running the `variant` configuration (`None` honors `spec.solver.run_variant` / `spec.has_variant()`).
    #[serde(default)]
    pub run_variant: Option<bool>,
    /// Optional overrides for export toggles (`None` uses `spec.export.*`).
    #[serde(default)]
    pub export_stl: Option<bool>,
    #[serde(default)]
    pub export_fluent: Option<bool>,
    #[serde(default)]
    pub export_openfoam: Option<bool>,
    /// Execute a 3-level Roache `Grid Convergence Index (GCI)` check alongside the run (`false` by default).
    #[serde(default)]
    pub gci: bool,
    /// Optional linear refinement ratio override for `GCI` (`None` honors `spec.gci.refinement_ratio` or `1.5`).
    #[serde(default)]
    pub gci_ratio: Option<f64>,
    /// Optional target fine-grid `GCI` threshold override in percent (`None` honors `spec.gci.target_gci_pct` or `5.0`).
    #[serde(default)]
    pub gci_target: Option<f64>,
}

fn default_true() -> bool {
    true
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            base_dir: None,
            solve: true,
            export: true,
            charts: true,
            run_variant: None,
            export_stl: None,
            export_fluent: None,
            export_openfoam: None,
            gci: false,
            gci_ratio: None,
            gci_target: None,
        }
    }
}

/// Top-level outcome status of [`run_case`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineStatus {
    Ok,
    Warn,
    Fallback,
}

impl PipelineStatus {
    pub fn as_tag(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::Warn => "WARN",
            Self::Fallback => "FALLBACK",
        }
    }
}

/// Classification of a file artifact emitted by [`run_case`] or [`export_case`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    Stl,
    Fallback,
    FluentMsh,
    FluentStl,
    FluentJournal,
    FluentUdf,
    FluentOther,
    OpenfoamFile,
    OpenfoamVariantFile,
    RunSummary,
    ChartSvg,
    ChartPng,
    SliceSvg,
    SlicePng,
}

impl ArtifactKind {
    /// Canonical `snake_case` wire string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stl => "stl",
            Self::Fallback => "fallback",
            Self::FluentMsh => "fluent_msh",
            Self::FluentStl => "fluent_stl",
            Self::FluentJournal => "fluent_journal",
            Self::FluentUdf => "fluent_udf",
            Self::FluentOther => "fluent_other",
            Self::OpenfoamFile => "openfoam_file",
            Self::OpenfoamVariantFile => "openfoam_variant_file",
            Self::RunSummary => "run_summary",
            Self::ChartSvg => "chart_svg",
            Self::ChartPng => "chart_png",
            Self::SliceSvg => "slice_svg",
            Self::SlicePng => "slice_png",
        }
    }

    /// Coarse category label for compact summary counts.
    pub fn group(self) -> &'static str {
        match self {
            Self::Stl => "stl",
            Self::Fallback => "fallback",
            Self::FluentMsh
            | Self::FluentStl
            | Self::FluentJournal
            | Self::FluentUdf
            | Self::FluentOther => "fluent",
            Self::OpenfoamFile | Self::OpenfoamVariantFile => "openfoam",
            Self::ChartSvg | Self::ChartPng | Self::SliceSvg | Self::SlicePng => "charts",
            Self::RunSummary => "summary",
        }
    }
}

impl std::fmt::Display for ArtifactKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Metadata for a single file artifact written by [`run_case`] or [`export_case`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub kind: ArtifactKind,
    pub path: String,
    pub bytes: usize,
}

/// Outcome status of `Volume Mesh` generation in pipeline & inspect reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshReportStatus {
    Ready,
    Fallback,
}

impl MeshReportStatus {
    /// Canonical `snake_case` wire string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Fallback => "fallback",
        }
    }
}

impl std::fmt::Display for MeshReportStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Serializable `Volume Mesh` outcome and quality metrics summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshReportSummary {
    pub status: MeshReportStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesher_kind: Option<MesherKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<MeshQualityReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
}

/// Static MPI lint status of generated ANSYS Fluent C UDFs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UdfLintStatus {
    pub baseline: UdfLintReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<UdfLintReport>,
}

/// Complete structured report produced by [`run_case`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineReport {
    pub status: PipelineStatus,
    pub case_name: String,
    pub elapsed_ms: f64,
    pub binding: PatchBindingSummary,
    pub mesh: MeshReportSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<RunSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<RunSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison: Option<VariantComparison>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udf_lint: Option<UdfLintStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gci: Option<GciReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_dir: Option<String>,
    pub artifacts: Vec<ArtifactRecord>,
    pub warnings: Vec<String>,
}

impl PipelineReport {
    /// Emit a compact ~80-120 token diagnostic summary suitable for AI agents.
    pub fn format_compact(&self) -> String {
        let mut out = String::with_capacity(384);
        match self.status {
            PipelineStatus::Fallback => {
                let _ = write!(
                    out,
                    "CFD FALLBACK [{}] ({:.1}ms) patches={} artifacts={}",
                    self.case_name,
                    self.elapsed_ms,
                    self.binding.patches.len(),
                    self.artifacts.len()
                );
                if let Some(ref reason) = self.mesh.fallback_reason {
                    let _ = write!(out, "\n  reason: {reason}");
                }
                if let Some(ref dir) = self.out_dir {
                    let _ = write!(out, "\n  out: {dir} ({} fallback files)", self.artifacts.len());
                }
                return out;
            }
            PipelineStatus::Ok | PipelineStatus::Warn => {
                let mesher = self
                    .mesh
                    .mesher_kind
                    .map(mesher_short_name)
                    .unwrap_or("none");
                if let Some(ref q) = self.mesh.quality {
                    let _ = write!(
                        out,
                        "CFD {} [{}] ({:.1}ms) mesh={mesher} cells={} non_ortho={:.1}deg skew={:.2}",
                        self.status.as_tag(),
                        self.case_name,
                        self.elapsed_ms,
                        q.n_cells,
                        q.max_non_orthogonality_deg,
                        q.max_skewness
                    );
                } else {
                    let _ = write!(
                        out,
                        "CFD {} [{}] ({:.1}ms) mesh={mesher}",
                        self.status.as_tag(),
                        self.case_name,
                        self.elapsed_ms
                    );
                }
            }
        }

        match (&self.baseline, &self.variant, &self.comparison) {
            (Some(base), Some(var), Some(cmp)) => {
                let _ = write!(out, "\n  {}", format_run_line("base", base));
                let _ = write!(out, "\n  {}", format_run_line("var ", var));
                let _ = write!(out, "\n  {}", format_core_delta_line(cmp));
            }
            (Some(base), _, _) => {
                let _ = write!(out, "\n  {}", format_run_line("base", base));
            }
            (None, _, _) => {
                let _ = write!(
                    out,
                    "\n  solve=skipped patches={} vol={:.5}m3",
                    self.binding.patches.len(),
                    self.binding.volume_m3
                );
            }
        }

        let mut footer_parts: Vec<String> = Vec::new();
        if let Some(ref udf) = self.udf_lint {
            let b_tag = udf_lint_tag(&udf.baseline);
            let mut s = format!(
                "udf: base={b_tag}({}E/{}W)",
                udf.baseline.error_count, udf.baseline.warning_count
            );
            if let Some(ref v) = udf.variant {
                let v_tag = udf_lint_tag(v);
                let _ = write!(s, " var={v_tag}({}E/{}W)", v.error_count, v.warning_count);
            }
            footer_parts.push(s);
        }

        if !self.artifacts.is_empty() {
            let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
            for a in &self.artifacts {
                *counts.entry(a.kind.group()).or_insert(0) += 1;
            }
            let summary_parts: Vec<String> = counts
                .into_iter()
                .map(|(k, n)| format!("{k}:{n}"))
                .collect();
            footer_parts.push(format!(
                "out: {} files ({})",
                self.artifacts.len(),
                summary_parts.join(", ")
            ));
        }
        if !footer_parts.is_empty() {
            let _ = write!(out, "\n  {}", footer_parts.join(" | "));
        }

        if !self.warnings.is_empty() {
            let _ = write!(out, "\n  warn: {}", self.warnings.join("; "));
        }
        if let Some(ref gci) = self.gci {
            let _ = write!(out, "\n{}", gci.format_compact());
        }
        out
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

fn udf_lint_tag(report: &UdfLintReport) -> &'static str {
    if report.is_clean() {
        "clean"
    } else if report.passed {
        "warn"
    } else {
        "fail"
    }
}

fn format_run_line(prefix: &str, r: &RunSummary) -> String {
    let mut s = format!(
        "{prefix}: conv={}({}it) dP={:.3}Pa Umax={:.3}m/s m_err={:.2}%",
        if r.converged { "yes" } else { "no" },
        r.iterations,
        r.pressure_drop_pa,
        r.max_velocity_m_s,
        r.mass_imbalance_pct
    );
    if let Some(tout) = r.bulk_outlet_temp_k {
        let _ = write!(s, " T_out={tout:.2}K");
    }
    if let Some(qerr) = r.energy_imbalance_pct {
        let _ = write!(s, " Q_err={qerr:.2}%");
    }
    if let Some(re) = r.reynolds_number {
        let _ = write!(s, " Re={re:.0}");
    }
    s
}

pub(crate) fn format_core_delta_line(cmp: &VariantComparison) -> String {
    const CORE: [(&str, &str); 4] = [
        ("pressure_drop_pa", "dP"),
        ("max_velocity_m_s", "Umax"),
        ("bulk_outlet_temp_k", "T_out"),
        ("max_temp_k", "T_max"),
    ];
    let mut parts = Vec::new();
    for (key, short) in CORE {
        if let Some(m) = cmp.metric(key) {
            let sign = if m.abs_delta >= 0.0 { "+" } else { "" };
            if let Some(pct) = m.rel_delta_pct {
                let pct_sign = if pct >= 0.0 { "+" } else { "" };
                parts.push(format!(
                    "{short} {pct_sign}{pct:.1}% ({sign}{:.3}{})",
                    m.abs_delta, m.unit
                ));
            } else {
                parts.push(format!("{short} {sign}{:.3}{}", m.abs_delta, m.unit));
            }
        }
    }
    if parts.is_empty() {
        return cmp.format_compact();
    }
    format!(
        "delta({} vs {}): {}",
        cmp.variant_label,
        cmp.baseline_label,
        parts.join(" | ")
    )
}

fn mesher_short_name(kind: MesherKind) -> &'static str {
    match kind {
        MesherKind::StructuredDuct => "structured_duct",
        MesherKind::StructuredPipeOGrid => "structured_pipe_ogrid",
        MesherKind::UnstructuredTet => "unstructured_tet",
    }
}

fn record_written_path(
    artifacts: &mut Vec<ArtifactRecord>,
    kind: ArtifactKind,
    path: &Path,
) -> Result<()> {
    let bytes = std::fs::metadata(path)?.len() as usize;
    artifacts.push(ArtifactRecord {
        kind,
        path: path.display().to_string(),
        bytes,
    });
    Ok(())
}

fn classify_fluent_artifact(path: &Path) -> ArtifactKind {
    match path.extension().and_then(|e| e.to_str()) {
        Some("msh") => ArtifactKind::FluentMsh,
        Some("stl") => ArtifactKind::FluentStl,
        Some("jou") => ArtifactKind::FluentJournal,
        Some("c") => ArtifactKind::FluentUdf,
        _ => ArtifactKind::FluentOther,
    }
}

/// Execute a complete single-turn CFD workflow for `spec`.
///
/// Wires: `bind_case_geometry` -> `CompiledHookSet::compile` -> `generate_volume_mesh`
/// (with graceful `MeshOutcome::Fallback` bundle output) -> `Screening Solver`
/// (`baseline` + optional `variant`) -> `compare_runs` -> `Reference Solver` exports
/// (multi-solid STL, ANSYS Fluent `.msh`/`.jou`/MPI C UDFs, OpenFOAM case) ->
/// headless SVG/PNG charts & 2D field slices (sampling each slice grid once when `ChartFormat::Both`).
pub fn run_case(
    spec: &CaseSpec,
    out_dir: Option<&Path>,
    opts: &RunOptions,
) -> Result<PipelineReport> {
    let t0 = Instant::now();
    spec.validate()?;
    if opts.gci && !opts.solve {
        return Err(CfdError::InvalidCaseSpec(
            "cannot combine gci = true with solve = false (--no-solve --gci): 3-level Roache GCI requires running the Screening Solver".into(),
        ));
    }

    let bound = bind_case_geometry(spec, opts.base_dir.as_deref())?;
    let resolved_spec = spec.resolve_for_geometry(&bound);
    let spec = &resolved_spec;
    let binding_summary = bound.summary();
    let hooks = CompiledHookSet::compile(&spec.hooks)?;
    let outcome = generate_volume_mesh(&bound, &spec.mesh)?;

    let mut artifacts: Vec<ArtifactRecord> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let out_dir_str = out_dir.map(|p| p.display().to_string());

    let (mesh, quality, mesher_kind) = match outcome {
        MeshOutcome::Fallback {
            quality,
            reason,
            bundle,
        } => {
            if let Some(dir) = out_dir {
                if opts.export {
                    let paths = bundle.write_to_dir(dir)?;
                    for p in paths {
                        record_written_path(&mut artifacts, ArtifactKind::Fallback, &p)?;
                    }
                }
            }
            warnings.push(format!("volume mesh quality gate triggered fallback: {reason}"));
            return Ok(PipelineReport {
                status: PipelineStatus::Fallback,
                case_name: spec.name.clone(),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                binding: binding_summary,
                mesh: MeshReportSummary {
                    status: MeshReportStatus::Fallback,
                    mesher_kind: None,
                    quality,
                    fallback_reason: Some(reason),
                },
                baseline: None,
                variant: None,
                comparison: None,
                udf_lint: None,
                gci: None,
                out_dir: out_dir_str,
                artifacts,
                warnings,
            });
        }
        MeshOutcome::Ready {
            mesh,
            quality,
            mesher_kind,
        } => (mesh, quality, mesher_kind),
    };

    // 1. Screening Solver (baseline + optional variant)
    let solve_pair: Option<SolvePairOutput> = if opts.solve {
        let pair = match opts.run_variant {
            None => solve_both_variants(spec, &mesh, &hooks)?,
            Some(false) => SolvePairOutput {
                baseline: solve_screening(spec, &mesh, &hooks, HookVariant::Baseline)?,
                variant: None,
            },
            Some(true) => SolvePairOutput {
                baseline: solve_screening(spec, &mesh, &hooks, HookVariant::Baseline)?,
                variant: Some(solve_screening(spec, &mesh, &hooks, HookVariant::Variant)?),
            },
        };
        for w in &pair.baseline.warnings {
            warnings.push(format!("[baseline] {w}"));
        }
        if !pair.baseline.summary.converged {
            warnings.push("baseline Screening Solver did not reach residual tolerance".into());
        }
        if let Some(ref var) = pair.variant {
            for w in &var.warnings {
                warnings.push(format!("[variant] {w}"));
            }
            if !var.summary.converged {
                warnings.push("variant Screening Solver did not reach residual tolerance".into());
            }
        }
        Some(pair)
    } else {
        None
    };

    let comparison: Option<VariantComparison> = solve_pair.as_ref().and_then(|pair| {
        pair.variant
            .as_ref()
            .map(|var| compare_runs(&pair.baseline.summary, &var.summary))
    });

    // 2. Reference Solver & STL exports
    let mut udf_lint: Option<UdfLintStatus> = None;
    let slug = crate::sanitize_slug(&spec.name);

    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir)?;

        if opts.export {
            let do_stl = opts.export_stl.unwrap_or(spec.export.stl);
            let do_fluent = opts.export_fluent.unwrap_or(spec.export.fluent);
            let do_openfoam = opts.export_openfoam.unwrap_or(spec.export.openfoam);

            if do_stl {
                let stl_path = dir.join(format!("{slug}.stl"));
                bound.export_tagged_stl(&stl_path)?;
                record_written_path(&mut artifacts, ArtifactKind::Stl, &stl_path)?;
            }

            if do_fluent {
                let fluent_dir = dir.join("fluent");
                let bundle =
                    export_fluent_bundle(spec, &bound, &mesh, &hooks, HookVariant::Baseline)?;
                udf_lint = Some(UdfLintStatus {
                    baseline: bundle.baseline_udf_lint.clone(),
                    variant: bundle.variant_udf_lint.clone(),
                });
                let paths = bundle.write_to_dir(&fluent_dir)?;
                for p in paths {
                    let kind = classify_fluent_artifact(&p);
                    record_written_path(&mut artifacts, kind, &p)?;
                }
            }

            if do_openfoam {
                let of_base_dir = dir.join("openfoam");
                let of_base =
                    export_openfoam_case(spec, &bound, &mesh, &hooks, HookVariant::Baseline)?;
                let base_paths = of_base.write_to_dir(&of_base_dir)?;
                for p in base_paths {
                    record_written_path(&mut artifacts, ArtifactKind::OpenfoamFile, &p)?;
                }

                if spec.has_variant() || hooks.has_variant() {
                    let of_var_dir = dir.join("openfoam_variant");
                    let of_var =
                        export_openfoam_case(spec, &bound, &mesh, &hooks, HookVariant::Variant)?;
                    let var_paths = of_var.write_to_dir(&of_var_dir)?;
                    for p in var_paths {
                        record_written_path(&mut artifacts, ArtifactKind::OpenfoamVariantFile, &p)?;
                    }
                }
            }
        }

        // Persist run summaries for downstream `compare` workflows.
        if let Some(ref pair) = solve_pair {
            let base_json = dir.join("baseline_summary.json");
            std::fs::write(&base_json, pair.baseline.summary.to_json_pretty()?)?;
            record_written_path(&mut artifacts, ArtifactKind::RunSummary, &base_json)?;

            if let Some(ref var) = pair.variant {
                let var_json = dir.join("variant_summary.json");
                std::fs::write(&var_json, var.summary.to_json_pretty()?)?;
                record_written_path(&mut artifacts, ArtifactKind::RunSummary, &var_json)?;
            }
        }

        // 3. Headless SVG/PNG charts & 2D field slices driven by `spec.charts`
        if opts.charts && !spec.charts.is_empty() {
            if let Some(ref pair) = solve_pair {
                let charts_dir = dir.join("charts");
                std::fs::create_dir_all(&charts_dir)?;
                render_case_charts(
                    spec,
                    &mesh,
                    pair,
                    comparison.as_ref(),
                    &charts_dir,
                    &mut artifacts,
                    &mut warnings,
                )?;
            } else {
                warnings.push("skipped chart rendering because solver was disabled".into());
            }
        }
    }

    // Ensure UDF lint status is reported whenever Physics Hooks are declared, even if Fluent export was disabled.
    if udf_lint.is_none() && !spec.hooks.is_empty() {
        let pair = emit_fluent_udf_pair(&hooks)?;
        let base_report = lint_fluent_udf(&pair.baseline.source);
        let var_report = pair.variant.as_ref().map(|v| lint_fluent_udf(&v.source));
        if !base_report.passed {
            warnings.push(format!(
                "generated baseline Fluent UDF lint failed: {}",
                base_report.summary_line()
            ));
        }
        if let Some(ref vr) = var_report {
            if !vr.passed {
                warnings.push(format!(
                    "generated variant Fluent UDF lint failed: {}",
                    vr.summary_line()
                ));
            }
        }
        udf_lint = Some(UdfLintStatus {
            baseline: base_report,
            variant: var_report,
        });
    }

    // 4. Optional 3-level Roache Grid Convergence Index (GCI) mesh-independence check
    let gci_report: Option<GciReport> = if opts.gci {
        let gci_opts = GciOptions {
            base_dir: opts.base_dir.clone(),
            refinement_ratio: opts.gci_ratio,
            target_gci_pct: opts.gci_target,
            variant: HookVariant::Baseline,
        };
        let rep = run_gci_bound(spec, &bound, &hooks, &gci_opts)?;
        for w in &rep.warnings {
            warnings.push(format!("[gci] {w}"));
        }
        match rep.status {
            GciStatus::Converged => {}
            GciStatus::NeedsRefinement => {
                warnings.push(format!(
                    "GCI check needs refinement (max GCI_fine={:.2}% vs target {:.1}%)",
                    rep.max_gci_fine_pct(),
                    rep.target_gci_pct
                ));
            }
            GciStatus::Oscillatory => {
                warnings.push(format!(
                    "GCI check detected oscillatory grid convergence (max GCI_fine={:.2}%)",
                    rep.max_gci_fine_pct()
                ));
            }
        }
        if let Some(dir) = out_dir {
            std::fs::create_dir_all(dir)?;
            let gci_json = dir.join("gci_report.json");
            std::fs::write(&gci_json, rep.to_json_pretty()?)?;
            record_written_path(&mut artifacts, ArtifactKind::RunSummary, &gci_json)?;
        }
        Some(rep)
    } else {
        None
    };

    let status = if warnings.is_empty() {
        PipelineStatus::Ok
    } else {
        PipelineStatus::Warn
    };

    let (baseline_summary, variant_summary) = match solve_pair {
        Some(pair) => (Some(pair.baseline.summary), pair.variant.map(|v| v.summary)),
        None => (None, None),
    };

    Ok(PipelineReport {
        status,
        case_name: spec.name.clone(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        binding: binding_summary,
        mesh: MeshReportSummary {
            status: MeshReportStatus::Ready,
            mesher_kind: Some(mesher_kind),
            quality: Some(quality),
            fallback_reason: None,
        },
        baseline: baseline_summary,
        variant: variant_summary,
        comparison,
        udf_lint,
        gci: gci_report,
        out_dir: out_dir_str,
        artifacts,
        warnings,
    })
}

fn render_case_charts(
    spec: &CaseSpec,
    mesh: &VolumeMesh,
    pair: &SolvePairOutput,
    comparison: Option<&VariantComparison>,
    charts_dir: &Path,
    artifacts: &mut Vec<ArtifactRecord>,
    warnings: &mut Vec<String>,
) -> Result<()> {
    for chart in &spec.charts {
        let stem = crate::sanitize_slug(&chart.name);
        match chart.kind {
            ChartKind::Residuals => {
                let mut copts = ChartOptions::from_chart_spec(chart);
                copts.tolerance_line = Some(spec.solver.residual_tolerance);
                write_residual_chart(
                    &pair.baseline.residuals,
                    &copts,
                    chart.format,
                    charts_dir,
                    &stem,
                    artifacts,
                )?;
                if let Some(ref var) = pair.variant {
                    let mut vopts = copts;
                    vopts.title = format!("{} (variant)", chart.name);
                    let vstem = format!("{stem}_variant");
                    write_residual_chart(
                        &var.residuals,
                        &vopts,
                        chart.format,
                        charts_dir,
                        &vstem,
                        artifacts,
                    )?;
                }
            }
            ChartKind::Comparison => {
                if let Some(cmp) = comparison {
                    let copts = ChartOptions::from_chart_spec(chart);
                    write_metric_chart(cmp, &copts, chart.format, charts_dir, &stem, artifacts)?;
                } else {
                    warnings.push(format!(
                        "skipped comparison chart '{}': no variant run available",
                        chart.name
                    ));
                }
            }
            ChartKind::Slice => {
                render_slice_chart_for_run(
                    chart,
                    mesh,
                    &pair.baseline,
                    charts_dir,
                    &stem,
                    None,
                    artifacts,
                )?;
                if let Some(ref var) = pair.variant {
                    let vstem = format!("{stem}_variant");
                    let vtitle = format!("{} (variant)", chart.name);
                    render_slice_chart_for_run(
                        chart,
                        mesh,
                        var,
                        charts_dir,
                        &vstem,
                        Some(vtitle),
                        artifacts,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn write_residual_chart(
    history: &crate::post::ResidualHistory,
    opts: &ChartOptions,
    fmt: ChartFormat,
    dir: &Path,
    stem: &str,
    artifacts: &mut Vec<ArtifactRecord>,
) -> Result<()> {
    if matches!(fmt, ChartFormat::Svg | ChartFormat::Both) {
        let svg = render_residuals_svg(history, opts)?;
        let path = dir.join(format!("{stem}.svg"));
        std::fs::write(&path, svg.as_bytes())?;
        record_written_path(artifacts, ArtifactKind::ChartSvg, &path)?;
    }
    if matches!(fmt, ChartFormat::Png | ChartFormat::Both) {
        let png = render_residuals_png(history, opts)?;
        let path = dir.join(format!("{stem}.png"));
        std::fs::write(&path, &png)?;
        record_written_path(artifacts, ArtifactKind::ChartPng, &path)?;
    }
    Ok(())
}

fn write_metric_chart(
    cmp: &VariantComparison,
    opts: &ChartOptions,
    fmt: ChartFormat,
    dir: &Path,
    stem: &str,
    artifacts: &mut Vec<ArtifactRecord>,
) -> Result<()> {
    if matches!(fmt, ChartFormat::Svg | ChartFormat::Both) {
        let svg = render_metric_comparison_svg(cmp, opts)?;
        let path = dir.join(format!("{stem}.svg"));
        std::fs::write(&path, svg.as_bytes())?;
        record_written_path(artifacts, ArtifactKind::ChartSvg, &path)?;
    }
    if matches!(fmt, ChartFormat::Png | ChartFormat::Both) {
        let png = render_metric_comparison_png(cmp, opts)?;
        let path = dir.join(format!("{stem}.png"));
        std::fs::write(&path, &png)?;
        record_written_path(artifacts, ArtifactKind::ChartPng, &path)?;
    }
    Ok(())
}

fn render_slice_chart_for_run(
    chart: &ChartSpec,
    mesh: &VolumeMesh,
    solve_out: &SolveOutput,
    dir: &Path,
    stem: &str,
    title_override: Option<String>,
    artifacts: &mut Vec<ArtifactRecord>,
) -> Result<()> {
    let mut sopts = SliceOptions::from_chart_spec(chart)?;
    if let Some(title) = title_override {
        sopts.title = Some(title);
    }
    // Sample once and reuse the sampled `SliceGrid` across both SVG and PNG when `ChartFormat::Both`.
    let grid = sample_field_slice(mesh, &solve_out.fields, &sopts)?;
    if matches!(chart.format, ChartFormat::Svg | ChartFormat::Both) {
        let svg = render_slice_grid_svg(&grid, &sopts)?;
        let path = dir.join(format!("{stem}.svg"));
        std::fs::write(&path, svg.as_bytes())?;
        record_written_path(artifacts, ArtifactKind::SliceSvg, &path)?;
    }
    if matches!(chart.format, ChartFormat::Png | ChartFormat::Both) {
        let png = render_slice_grid_png(&grid, &sopts)?;
        let path = dir.join(format!("{stem}.png"));
        std::fs::write(&path, &png)?;
        record_written_path(artifacts, ArtifactKind::SlicePng, &path)?;
    }
    Ok(())
}

// ============================================================================
// Inspection without solving (`forma-cfd inspect` / `cfd_inspect`)
// ============================================================================

/// Options for [`inspect_case`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InspectOptions {
    pub base_dir: Option<PathBuf>,
    pub include_mesh: bool,
    pub stl_out: Option<PathBuf>,
}

/// Structured inspection report for a `CaseSpec` (validation, `Boundary Patches`, optional `Volume Mesh`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectReport {
    pub ok: bool,
    pub case_name: String,
    pub thermal_active: bool,
    pub has_variant: bool,
    pub hooks: usize,
    pub charts: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stl_out: Option<String>,
    pub binding: PatchBindingSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<MeshReportSummary>,
}

impl InspectReport {
    /// Compact human/agent summary of geometry binding and optional mesh quality.
    pub fn format_compact(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = write!(
            out,
            "OK case={} unit={} V={} F={} vol={:.6}m3 area={:.6}m2 patches={} fallback_wall={:.1}%",
            self.case_name,
            self.binding.source_unit.symbol(),
            self.binding.vertex_count,
            self.binding.face_count,
            self.binding.volume_m3,
            self.binding.total_surface_area_m2,
            self.binding.patches.len(),
            self.binding.untagged_fallback_area_fraction * 100.0
        );
        for p in &self.binding.patches {
            let _ = write!(
                out,
                "\n  - {} ({:?}) faces={} area={:.6}m2 ({:.1}%){}",
                p.name,
                p.kind,
                p.face_count,
                p.area_m2,
                p.area_fraction * 100.0,
                if p.is_default_fallback {
                    " [default-wall]"
                } else {
                    ""
                }
            );
        }
        if let Some(ref mesh) = self.mesh {
            match (&mesh.mesher_kind, &mesh.quality) {
                (Some(mk), Some(q)) => {
                    let _ = write!(
                        out,
                        "\n  mesh={} ({}) cells={} internal_f={} non_ortho={:.1}deg skew={:.2} vol_err={:.2}% gate={}",
                        mesh.status,
                        mesher_short_name(*mk),
                        q.n_cells,
                        q.n_internal_faces,
                        q.max_non_orthogonality_deg,
                        q.max_skewness,
                        q.volume_error_pct,
                        if q.passed_gate { "pass" } else { "fail" }
                    );
                }
                _ => {
                    let _ = write!(
                        out,
                        "\n  mesh={} reason={}",
                        mesh.status,
                        mesh.fallback_reason.as_deref().unwrap_or("n/a")
                    );
                }
            }
        }
        if let Some(ref stl) = self.stl_out {
            let _ = write!(out, "\n  stl: {stl}");
        }
        out
    }
}

/// Validate a `CaseSpec`, bind its `Boundary Patches`, optionally write tagged ASCII STL,
/// and optionally generate & audit its `Volume Mesh` without running the solver.
pub fn inspect_case(spec: &CaseSpec, opts: &InspectOptions) -> Result<InspectReport> {
    spec.validate()?;
    // Also validate hook expressions so `inspect` catches hook syntax issues early.
    let _ = CompiledHookSet::compile(&spec.hooks)?;
    let bound = bind_case_geometry(spec, opts.base_dir.as_deref())?;
    let resolved_spec = spec.resolve_for_geometry(&bound);
    let spec = &resolved_spec;
    let _ = CompiledHookSet::compile(&spec.hooks)?;

    if let Some(ref stl_path) = opts.stl_out {
        if let Some(parent) = stl_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        bound.export_tagged_stl(stl_path)?;
    }

    let mesh = if opts.include_mesh {
        match generate_volume_mesh(&bound, &spec.mesh)? {
            MeshOutcome::Ready {
                quality,
                mesher_kind,
                ..
            } => Some(MeshReportSummary {
                status: MeshReportStatus::Ready,
                mesher_kind: Some(mesher_kind),
                quality: Some(quality),
                fallback_reason: None,
            }),
            MeshOutcome::Fallback {
                quality, reason, ..
            } => Some(MeshReportSummary {
                status: MeshReportStatus::Fallback,
                mesher_kind: None,
                quality,
                fallback_reason: Some(reason),
            }),
        }
    } else {
        None
    };

    Ok(InspectReport {
        ok: true,
        case_name: spec.name.clone(),
        thermal_active: spec.thermal_active(),
        has_variant: spec.has_variant(),
        hooks: spec.hooks.len(),
        charts: spec.charts.len(),
        stl_out: opts.stl_out.as_ref().map(|p| p.display().to_string()),
        binding: bound.summary(),
        mesh,
    })
}

// ============================================================================
// Standalone Export (`forma-cfd export`)
// ============================================================================

/// Export target selector for [`export_case`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportTarget {
    #[default]
    All,
    Fluent,
    OpenFoam,
    Stl,
}

impl ExportTarget {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "fluent" => Ok(Self::Fluent),
            "openfoam" | "of" => Ok(Self::OpenFoam),
            "stl" => Ok(Self::Stl),
            other => Err(CfdError::InvalidCaseSpec(format!(
                "unknown export target '{other}' (expected all|fluent|openfoam|stl)"
            ))),
        }
    }
}

/// Options for standalone [`export_case`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportOptions {
    pub base_dir: Option<PathBuf>,
    pub target: ExportTarget,
    pub variant: HookVariant,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            base_dir: None,
            target: ExportTarget::All,
            variant: HookVariant::Baseline,
        }
    }
}

/// Result report from [`export_case`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportReport {
    pub ok: bool,
    pub case_name: String,
    pub target: ExportTarget,
    pub variant: HookVariant,
    pub out_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<MeshReportSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udf_lint: Option<UdfLintStatus>,
    pub artifacts: Vec<ArtifactRecord>,
}

impl ExportReport {
    pub fn format_compact(&self) -> String {
        let mut out = format!(
            "OK exported [{}] target={:?} variant={} files={} out={}",
            self.case_name,
            self.target,
            self.variant.as_str(),
            self.artifacts.len(),
            self.out_dir
        );
        if let Some(ref mesh) = self.mesh {
            if let Some(ref q) = mesh.quality {
                let _ = write!(
                    out,
                    "\n  mesh={} cells={} non_ortho={:.1}deg",
                    mesh.status, q.n_cells, q.max_non_orthogonality_deg
                );
            } else if let Some(ref reason) = mesh.fallback_reason {
                let _ = write!(out, "\n  mesh=fallback reason={reason}");
            }
        }
        out
    }
}

/// Export multi-solid STL, ANSYS Fluent bundle, and/or OpenFOAM case directly to `out_dir`.
pub fn export_case(
    spec: &CaseSpec,
    out_dir: &Path,
    opts: &ExportOptions,
) -> Result<ExportReport> {
    spec.validate()?;
    let bound = bind_case_geometry(spec, opts.base_dir.as_deref())?;
    let resolved_spec = spec.resolve_for_geometry(&bound);
    let spec = &resolved_spec;
    let hooks = CompiledHookSet::compile(&spec.hooks)?;
    std::fs::create_dir_all(out_dir)?;

    let slug = crate::sanitize_slug(&spec.name);
    let mut artifacts = Vec::new();
    let mut udf_lint = None;

    if opts.target == ExportTarget::Stl {
        let stl_path = out_dir.join(format!("{slug}.stl"));
        bound.export_tagged_stl(&stl_path)?;
        record_written_path(&mut artifacts, ArtifactKind::Stl, &stl_path)?;
        return Ok(ExportReport {
            ok: true,
            case_name: spec.name.clone(),
            target: opts.target,
            variant: opts.variant,
            out_dir: out_dir.display().to_string(),
            mesh: None,
            udf_lint: None,
            artifacts,
        });
    }

    let (mesh, quality, mesher_kind) = match generate_volume_mesh(&bound, &spec.mesh)? {
        MeshOutcome::Ready {
            mesh,
            quality,
            mesher_kind,
        } => (mesh, quality, mesher_kind),
        MeshOutcome::Fallback {
            quality,
            reason,
            bundle,
        } => {
            let paths = bundle.write_to_dir(out_dir)?;
            for p in paths {
                record_written_path(&mut artifacts, ArtifactKind::Fallback, &p)?;
            }
            return Ok(ExportReport {
                ok: false,
                case_name: spec.name.clone(),
                target: opts.target,
                variant: opts.variant,
                out_dir: out_dir.display().to_string(),
                mesh: Some(MeshReportSummary {
                    status: MeshReportStatus::Fallback,
                    mesher_kind: None,
                    quality,
                    fallback_reason: Some(reason),
                }),
                udf_lint: None,
                artifacts,
            });
        }
    };

    let want_stl = opts.target == ExportTarget::All;
    let want_fluent = matches!(opts.target, ExportTarget::All | ExportTarget::Fluent);
    let want_openfoam = matches!(opts.target, ExportTarget::All | ExportTarget::OpenFoam);

    if want_stl {
        let stl_path = out_dir.join(format!("{slug}.stl"));
        bound.export_tagged_stl(&stl_path)?;
        record_written_path(&mut artifacts, ArtifactKind::Stl, &stl_path)?;
    }

    if want_fluent {
        let fluent_dir = if opts.target == ExportTarget::Fluent {
            out_dir.to_path_buf()
        } else {
            out_dir.join("fluent")
        };
        let bundle = export_fluent_bundle(spec, &bound, &mesh, &hooks, opts.variant)?;
        udf_lint = Some(UdfLintStatus {
            baseline: bundle.baseline_udf_lint.clone(),
            variant: bundle.variant_udf_lint.clone(),
        });
        let paths = bundle.write_to_dir(&fluent_dir)?;
        for p in paths {
            let kind = classify_fluent_artifact(&p);
            record_written_path(&mut artifacts, kind, &p)?;
        }
    }

    if want_openfoam {
        let of_dir = if opts.target == ExportTarget::OpenFoam {
            out_dir.to_path_buf()
        } else {
            out_dir.join("openfoam")
        };
        let of_case = export_openfoam_case(spec, &bound, &mesh, &hooks, opts.variant)?;
        let paths = of_case.write_to_dir(&of_dir)?;
        for p in paths {
            record_written_path(&mut artifacts, ArtifactKind::OpenfoamFile, &p)?;
        }
    }

    Ok(ExportReport {
        ok: true,
        case_name: spec.name.clone(),
        target: opts.target,
        variant: opts.variant,
        out_dir: out_dir.display().to_string(),
        mesh: Some(MeshReportSummary {
            status: MeshReportStatus::Ready,
            mesher_kind: Some(mesher_kind),
            quality: Some(quality),
            fallback_reason: None,
        }),
        udf_lint,
        artifacts,
    })
}

// ============================================================================
// Quantitative Comparison (`forma-cfd compare` / `cfd_compare`)
// ============================================================================

/// Input source for [`compare_inputs`]: either a file on disk or inline text.
#[derive(Debug, Clone)]
pub enum CompareSource {
    File(PathBuf),
    Inline {
        name: String,
        content: String,
        format_hint: Option<String>,
    },
}

/// Options controlling [`compare_inputs`].
#[derive(Debug, Clone, Default)]
pub struct CompareOptions {
    /// Optional Y-column name when comparing multi-column external tables.
    pub column: Option<String>,
    /// Optional output path for an SVG comparison chart.
    pub chart_svg: Option<PathBuf>,
    /// Optional output path for a PNG comparison chart.
    pub chart_png: Option<PathBuf>,
}

/// Compact metadata summary of an ingested external Fluent / OpenFOAM table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalSeriesSummary {
    pub name: String,
    pub source: String,
    pub n_points: usize,
    pub x_label: String,
    pub y_label: String,
    pub columns: Vec<String>,
    pub final_values: BTreeMap<String, f64>,
    pub min_y: f64,
    pub max_y: f64,
}

/// Comparison pairing mode reported by [`compare_inputs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareMode {
    Runs,
    Series,
    RunVsExternal,
}

impl CompareMode {
    /// Canonical `snake_case` wire string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Runs => "runs",
            Self::Series => "series",
            Self::RunVsExternal => "run_vs_external",
        }
    }
}

impl std::fmt::Display for CompareMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured comparison report produced by [`compare_inputs`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompareReport {
    pub mode: CompareMode,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_comparison: Option<VariantComparison>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series_delta: Option<SeriesDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_summary: Option<ExternalSeriesSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_svg: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_png: Option<String>,
}

impl CompareReport {
    pub fn format_compact(&self) -> String {
        let mut out = self.summary.clone();
        if let Some(ref p) = self.chart_svg {
            let _ = write!(out, "\n  chart_svg: {p}");
        }
        if let Some(ref p) = self.chart_png {
            let _ = write!(out, "\n  chart_png: {p}");
        }
        out
    }
}

enum ParsedCompareData {
    Run(Box<RunSummary>),
    Pipeline(Box<PipelineReport>),
    Series(ExternalSeries),
}

fn parse_compare_source(src: &CompareSource, column: Option<&str>) -> Result<ParsedCompareData> {
    let (hint_name, ext_hint, text) = match src {
        CompareSource::File(path) => {
            let text = std::fs::read_to_string(path)?;
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("input")
                .to_string();
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_string);
            (stem, ext, text)
        }
        CompareSource::Inline {
            name,
            content,
            format_hint,
        } => (name.clone(), format_hint.clone(), content.clone()),
    };

    let trimmed = text.trim_start_matches('\u{feff}').trim_start();
    if trimmed.starts_with('{') {
        if let Ok(run) = serde_json::from_str::<RunSummary>(trimmed) {
            return Ok(ParsedCompareData::Run(Box::new(run)));
        }
        if let Ok(solve) = serde_json::from_str::<SolveOutput>(trimmed) {
            return Ok(ParsedCompareData::Run(Box::new(solve.summary)));
        }
        if let Ok(report) = serde_json::from_str::<PipelineReport>(trimmed) {
            return Ok(ParsedCompareData::Pipeline(Box::new(report)));
        }
        if let Ok(series) = serde_json::from_str::<ExternalSeries>(trimmed) {
            let selected = match column {
                Some(col) => series.select_y(col)?,
                None => series,
            };
            return Ok(ParsedCompareData::Series(selected));
        }
        return Err(CfdError::PostProcess(format!(
            "JSON input '{hint_name}' is not a valid RunSummary, SolveOutput, PipelineReport, or ExternalSeries"
        )));
    }

    let mut list = parse_external_table_str(&text, &hint_name, ext_hint.as_deref())?;
    let series = list.drain(..).next().ok_or_else(|| {
        CfdError::PostProcess(format!("no series data parsed from '{hint_name}'"))
    })?;
    let selected = match column {
        Some(col) => series.select_y(col)?,
        None => series,
    };
    Ok(ParsedCompareData::Series(selected))
}

fn summarize_external(series: &ExternalSeries) -> ExternalSeriesSummary {
    let mut final_values = BTreeMap::new();
    for (k, vals) in &series.columns {
        if let Some(&last) = vals.iter().rev().find(|v| v.is_finite()) {
            final_values.insert(k.clone(), last);
        }
    }
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &v in &series.y {
        if v.is_finite() {
            min_y = min_y.min(v);
            max_y = max_y.max(v);
        }
    }
    if !min_y.is_finite() {
        min_y = 0.0;
        max_y = 0.0;
    }
    ExternalSeriesSummary {
        name: series.name.clone(),
        source: series.source.clone(),
        n_points: series.len(),
        x_label: series.x_label.clone(),
        y_label: series.y_label.clone(),
        columns: series.columns.keys().cloned().collect(),
        final_values,
        min_y,
        max_y,
    }
}

fn lookup_external_final(series: &ExternalSeries, aliases: &[&str]) -> Option<f64> {
    for &alias in aliases {
        let target = alias.to_ascii_lowercase();
        for (k, vals) in &series.columns {
            if k.trim().to_ascii_lowercase() == target {
                if let Some(&last) = vals.iter().rev().find(|v| v.is_finite()) {
                    return Some(last);
                }
            }
        }
    }
    None
}

fn push_metric_pair(
    metrics: &mut Vec<MetricDelta>,
    ext_is_baseline: bool,
    name: &str,
    unit: &str,
    run_val: f64,
    ext_val: f64,
) {
    if ext_is_baseline {
        metrics.push(MetricDelta::compute(name, unit, ext_val, run_val));
    } else {
        metrics.push(MetricDelta::compute(name, unit, run_val, ext_val));
    }
}

fn compare_run_vs_external(
    run: &RunSummary,
    ext: &ExternalSeries,
    ext_is_baseline: bool,
) -> VariantComparison {
    let mut metrics = Vec::new();

    if let Some(dp) = lookup_external_final(
        ext,
        &[
            "pressure_drop_pa",
            "pressure_drop",
            "delta_p",
            "dp",
            "dp_pa",
            "pressuredrop",
        ],
    ) {
        push_metric_pair(&mut metrics, ext_is_baseline, "pressure_drop_pa", "Pa", run.pressure_drop_pa, dp);
    }
    if let Some(umax) = lookup_external_final(
        ext,
        &[
            "max_velocity_m_s",
            "max_velocity",
            "u_max",
            "umax",
            "velocity_magnitude",
            "|u|",
        ],
    ) {
        push_metric_pair(&mut metrics, ext_is_baseline, "max_velocity_m_s", "m/s", run.max_velocity_m_s, umax);
    }
    if let (Some(run_t), Some(ext_t)) = (
        run.bulk_outlet_temp_k,
        lookup_external_final(
            ext,
            &[
                "bulk_outlet_temp_k",
                "outlet_temp",
                "outlet_temperature",
                "t_out",
                "tout",
                "temperature",
                "t",
            ],
        ),
    ) {
        push_metric_pair(&mut metrics, ext_is_baseline, "bulk_outlet_temp_k", "K", run_t, ext_t);
    }
    if let (Some(run_tm), Some(ext_tm)) = (
        run.max_temp_k,
        lookup_external_final(ext, &["max_temp_k", "max_temperature", "t_max", "tmax"]),
    ) {
        push_metric_pair(&mut metrics, ext_is_baseline, "max_temp_k", "K", run_tm, ext_tm);
    }

    if let Ok(res) = ext.to_residual_history() {
        if let Some(c) = res.final_continuity() {
            push_metric_pair(
                &mut metrics,
                ext_is_baseline,
                "final_continuity_residual",
                "",
                run.final_continuity_residual,
                c,
            );
        }
        if let Some(m) = res.final_momentum() {
            push_metric_pair(
                &mut metrics,
                ext_is_baseline,
                "final_momentum_residual",
                "",
                run.final_momentum_residual,
                m,
            );
        }
        if let (Some(re_run), Some(re_ext)) = (run.final_energy_residual, res.final_energy()) {
            push_metric_pair(
                &mut metrics,
                ext_is_baseline,
                "final_energy_residual",
                "",
                re_run,
                re_ext,
            );
        }
    }

    for (k, &run_val) in &run.extra_metrics {
        if let Some(ext_val) = lookup_external_final(ext, &[k.as_str()]) {
            push_metric_pair(&mut metrics, ext_is_baseline, k, "", run_val, ext_val);
        }
    }

    // Fallback: match the primary Y series against velocity/pressure/temperature summary metric.
    if metrics.is_empty() {
        let y_max = ext
            .y
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        let y_last = ext.y.iter().rev().copied().find(|v| v.is_finite());
        let yl = ext.y_label.to_ascii_lowercase();
        if (yl.contains("vel") || yl.contains("|u|") || yl == "u") && y_max.is_finite() {
            push_metric_pair(&mut metrics, ext_is_baseline, "max_velocity_m_s", "m/s", run.max_velocity_m_s, y_max);
        } else if (yl.contains("temp") || yl == "t") && y_max.is_finite() {
            if let Some(tm) = run.max_temp_k {
                push_metric_pair(&mut metrics, ext_is_baseline, "max_temp_k", "K", tm, y_max);
            } else if let Some(to) = run.bulk_outlet_temp_k {
                push_metric_pair(&mut metrics, ext_is_baseline, "bulk_outlet_temp_k", "K", to, y_last.unwrap_or(y_max));
            }
        } else if yl.contains("press") || yl == "p" || yl.contains("dp") {
            let ext_val = y_last.unwrap_or(0.0);
            push_metric_pair(&mut metrics, ext_is_baseline, "pressure_drop_pa", "Pa", run.pressure_drop_pa, ext_val);
        } else if let Some(last) = y_last {
            push_metric_pair(&mut metrics, ext_is_baseline, &ext.y_label, "", run.pressure_drop_pa, last);
        }
    }

    let (baseline_label, variant_label, baseline_converged, variant_converged) = if ext_is_baseline {
        (
            format!("{} ({})", ext.name, ext.source),
            run.label.clone(),
            true,
            run.converged,
        )
    } else {
        (
            run.label.clone(),
            format!("{} ({})", ext.name, ext.source),
            run.converged,
            true,
        )
    };

    VariantComparison {
        baseline_label,
        variant_label,
        baseline_converged,
        variant_converged,
        metrics,
        warnings: run.warnings.clone(),
    }
}

fn write_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Compare two CFD runs (`RunSummary` / `PipelineReport`), two external Fluent/OpenFOAM tables
/// (`ExternalSeries`), a single dual-variant `PipelineReport`, or a `Screening Solver` run against
/// an external `Reference Solver` table, optionally rendering SVG/PNG comparison charts.
pub fn compare_inputs(
    baseline_src: &CompareSource,
    variant_src: Option<&CompareSource>,
    opts: &CompareOptions,
) -> Result<CompareReport> {
    let parsed_a = parse_compare_source(baseline_src, opts.column.as_deref())?;

    let (a, b) = match (parsed_a, variant_src) {
        (ParsedCompareData::Pipeline(rep), None) => {
            let base = rep.baseline.ok_or_else(|| {
                CfdError::PostProcess("PipelineReport has no baseline RunSummary to compare".into())
            })?;
            let var = rep.variant.ok_or_else(|| {
                CfdError::PostProcess(
                    "PipelineReport has no variant RunSummary; pass a second comparison input".into(),
                )
            })?;
            (
                ParsedCompareData::Run(Box::new(base)),
                ParsedCompareData::Run(Box::new(var)),
            )
        }
        (_, None) => {
            return Err(CfdError::PostProcess(
                "compare requires a second input unless the first input is a dual-variant PipelineReport"
                    .into(),
            ));
        }
        (first, Some(second_src)) => {
            let second = parse_compare_source(second_src, opts.column.as_deref())?;
            let norm_first = match first {
                ParsedCompareData::Pipeline(rep) => {
                    let base = rep.baseline.ok_or_else(|| {
                        CfdError::PostProcess(
                            "baseline PipelineReport has no RunSummary to compare".into(),
                        )
                    })?;
                    ParsedCompareData::Run(Box::new(base))
                }
                other => other,
            };
            let norm_second = match second {
                ParsedCompareData::Pipeline(rep) => {
                    let run = rep.variant.or(rep.baseline).ok_or_else(|| {
                        CfdError::PostProcess(
                            "variant PipelineReport has no RunSummary to compare".into(),
                        )
                    })?;
                    ParsedCompareData::Run(Box::new(run))
                }
                other => other,
            };
            (norm_first, norm_second)
        }
    };

    let mut chart_svg_written = None;
    let mut chart_png_written = None;

    match (a, b) {
        (ParsedCompareData::Run(run_a), ParsedCompareData::Run(run_b)) => {
            let cmp = compare_runs(&run_a, &run_b);
            let summary = format_comparison_compact(&run_a, &run_b, &cmp);
            let copts = ChartOptions {
                title: format!("{} vs {}", run_a.label, run_b.label),
                ..ChartOptions::default()
            };
            if let Some(ref path) = opts.chart_svg {
                write_parent_dir(path)?;
                let svg = render_metric_comparison_svg(&cmp, &copts)?;
                std::fs::write(path, svg.as_bytes())?;
                chart_svg_written = Some(path.display().to_string());
            }
            if let Some(ref path) = opts.chart_png {
                write_parent_dir(path)?;
                let png = render_metric_comparison_png(&cmp, &copts)?;
                std::fs::write(path, &png)?;
                chart_png_written = Some(path.display().to_string());
            }
            Ok(CompareReport {
                mode: CompareMode::Runs,
                summary,
                run_comparison: Some(cmp),
                series_delta: None,
                external_summary: None,
                chart_svg: chart_svg_written,
                chart_png: chart_png_written,
            })
        }
        (ParsedCompareData::Series(ser_a), ParsedCompareData::Series(ser_b)) => {
            let delta = compare_series(&ser_a, &ser_b)?;
            let rel_str = delta
                .rel_l2_pct
                .map(|r| format!("{r:.2}%"))
                .unwrap_or_else(|| "n/a".into());
            let summary = format!(
                "CFD COMPARE [{} vs {}] n={} rmse={:.4e} max_diff={:.4e} rel_l2={} mean_diff={:+.4e}",
                ser_a.name,
                ser_b.name,
                delta.n_samples,
                delta.rmse,
                delta.max_abs_diff,
                rel_str,
                delta.mean_signed_diff
            );
            let copts = ChartOptions {
                title: format!("{} vs {}", ser_a.name, ser_b.name),
                x_label: Some(ser_a.x_label.clone()),
                y_label: Some(ser_a.y_label.clone()),
                ..ChartOptions::default()
            };
            if let Some(ref path) = opts.chart_svg {
                write_parent_dir(path)?;
                let svg = render_comparison_svg(&ser_a, &ser_b, &copts)?;
                std::fs::write(path, svg.as_bytes())?;
                chart_svg_written = Some(path.display().to_string());
            }
            if let Some(ref path) = opts.chart_png {
                write_parent_dir(path)?;
                let png = render_comparison_png(&ser_a, &ser_b, &copts)?;
                std::fs::write(path, &png)?;
                chart_png_written = Some(path.display().to_string());
            }
            Ok(CompareReport {
                mode: CompareMode::Series,
                summary,
                run_comparison: None,
                series_delta: Some(delta),
                external_summary: Some(summarize_external(&ser_b)),
                chart_svg: chart_svg_written,
                chart_png: chart_png_written,
            })
        }
        (ParsedCompareData::Run(run), ParsedCompareData::Series(ext)) => {
            finalize_run_vs_external(&run, &ext, false, opts)
        }
        (ParsedCompareData::Series(ext), ParsedCompareData::Run(run)) => {
            finalize_run_vs_external(&run, &ext, true, opts)
        }
        (ParsedCompareData::Pipeline(_), _) | (_, ParsedCompareData::Pipeline(_)) => {
            Err(CfdError::PostProcess(
                "unexpected unnormalized PipelineReport during comparison".into(),
            ))
        }
    }
}

fn finalize_run_vs_external(
    run: &RunSummary,
    ext: &ExternalSeries,
    ext_is_baseline: bool,
    opts: &CompareOptions,
) -> Result<CompareReport> {
    let cmp = compare_run_vs_external(run, ext, ext_is_baseline);
    let ext_summary = summarize_external(ext);
    let summary = if ext_is_baseline {
        format!(
            "CFD COMPARE [{} ({}) vs {}] {}",
            ext.name,
            ext.source,
            run.label,
            cmp.format_compact()
        )
    } else {
        format!(
            "CFD COMPARE [{} vs {} ({})] {}",
            run.label,
            ext.name,
            ext.source,
            cmp.format_compact()
        )
    };
    let title = if ext_is_baseline {
        format!("{} vs {}", ext.name, run.label)
    } else {
        format!("{} vs {}", run.label, ext.name)
    };
    let copts = ChartOptions {
        title,
        ..ChartOptions::default()
    };
    let mut chart_svg_written = None;
    let mut chart_png_written = None;
    if let Some(ref path) = opts.chart_svg {
        write_parent_dir(path)?;
        let svg = render_metric_comparison_svg(&cmp, &copts)?;
        std::fs::write(path, svg.as_bytes())?;
        chart_svg_written = Some(path.display().to_string());
    }
    if let Some(ref path) = opts.chart_png {
        write_parent_dir(path)?;
        let png = render_metric_comparison_png(&cmp, &copts)?;
        std::fs::write(path, &png)?;
        chart_png_written = Some(path.display().to_string());
    }
    Ok(CompareReport {
        mode: CompareMode::RunVsExternal,
        summary,
        run_comparison: Some(cmp),
        series_delta: None,
        external_summary: Some(ext_summary),
        chart_svg: chart_svg_written,
        chart_png: chart_png_written,
    })
}
