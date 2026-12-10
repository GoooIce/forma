//! Fused single-turn FEA execution pipeline (`CaseSpec` -> `Boundary Patches` ->
//! `Element Mesh` + quality gate -> `Screening Solver` -> CalculiX `.inp` export +
//! offline `.inp` lint -> optional 3-level Roache `GCI` -> headless zero-GPU visuals ->
//! compact engineering diagnostics & structured SI JSON report), plus shared `inspect`,
//! `export`, and `compare` orchestration for CLI and MCP.

use crate::case_spec::{
    kelvin_to_celsius, meters_to_mm, pa_to_mpa, AnalysisMode, CaseSpec, ChartFormat, ChartKind,
    DisplayConventions, GciTarget, LengthUnit, ENGINEERING_DISPLAY_UNITS,
};
use crate::compare::{
    compare_fea_runs, parse_calculix_dat, parse_calculix_frd, render_compare_png,
    render_compare_svg, FeaCompareReport, FeaCompareTolerance, FeaRunMetrics,
};
use crate::element_mesh::{
    build_fallback_bundle, generate_element_mesh, ElementKind, ElementMesh, ElementQualityReport,
    MeshOutcome,
};
use crate::error::{FeaError, Result};
use crate::export_calculix::{export_calculix_inp, CalculixExportSummary};
use crate::gci::{run_fea_gci_on_surface, FeaGciOptions, FeaGciReport, GciStatus};
use crate::handoff::PrintHandoffInfo;
use crate::linear_solver::{LinearBackendUsed, LinearSolveReport};
use crate::lint_inp::{lint_calculix_inp, InpLintReport};
use crate::patches::{bind_case_surface, BoundSurface};
use crate::presets::PrintAxis;
use crate::solver::{
    solve_case_on_mesh, DiagnosticKind, DiagnosticWarning, FeaSolveResult, LoadCaseResult,
    PatchHeatFlow, PatchReaction, SolveEnvelope,
};
use crate::viz::{
    render_deformed_heatmap_png, render_fea_slice_png, render_fea_slice_svg, render_gci_chart_png,
    render_gci_chart_svg, sample_fea_slice, DeformedHeatmapOptions, FeaFieldKind, FeaSliceOptions,
    GciChartSeries,
};
use forma_cae::canvas::ChartOptions;
use forma_cae::util::{fmt_compact_num, sanitize_slug};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn default_true() -> bool {
    true
}

fn default_display_units() -> DisplayConventions {
    ENGINEERING_DISPLAY_UNITS
}

// ============================================================================
// Shared Pipeline Report, Binding, Mesh, and Artifact Types
// ============================================================================

/// Options controlling the single-turn [`run_case`] pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaRunOptions {
    /// Optional base directory for resolving relative geometry paths (`script_file`, `stl_file`).
    #[serde(default)]
    pub base_dir: Option<PathBuf>,
    /// Execute the built-in `Screening Solver` (`true` by default).
    #[serde(default = "default_true")]
    pub solve: bool,
    /// Write requested exports (`STL`, CalculiX `.inp`, Gmsh `.geo`, or fallback bundle) when `out_dir` is provided (`true` by default).
    #[serde(default = "default_true")]
    pub export: bool,
    /// Render zero-GPU deformed 4-view heatmaps, 2D slices, and GCI convergence charts when `out_dir` is provided (`true` by default).
    #[serde(default = "default_true")]
    pub charts: bool,
    /// Optional override for multi-solid ASCII STL export (`None` honors `spec.export.stl`).
    #[serde(default)]
    pub export_stl: Option<bool>,
    /// Optional override for CalculiX `.inp` bundle export + automatic offline lint (`None` honors `spec.export.calculix`).
    #[serde(default)]
    pub export_calculix: Option<bool>,
    /// Optional override for Gmsh `.geo` script export (`None` honors `spec.export.gmsh_geo`).
    #[serde(default)]
    pub export_gmsh_geo: Option<bool>,
    /// Execute a 3-level Roache `Grid Convergence Index (GCI)` check alongside the run (`false` by default).
    #[serde(default)]
    pub gci: bool,
    /// Optional governing GCI target override (`None` honors `spec.gci.target` or `MaxDisp`).
    #[serde(default)]
    pub gci_target: Option<GciTarget>,
    /// Optional linear refinement ratio override (`None` honors `spec.gci.refinement_ratio` or `1.5`).
    #[serde(default)]
    pub gci_ratio: Option<f64>,
    /// Optional fine-grid GCI pass threshold override in percent (`None` honors `spec.gci.target_gci_pct` or `5.0`).
    #[serde(default)]
    pub gci_target_pct: Option<f64>,
    /// Optional 3D heatmap view (`"quad"` default, or `"front"|"back"|"right"|"left"|"top"|"iso"`).
    #[serde(default)]
    pub heatmap_view: Option<String>,
    /// Optional explicit deformed heatmap displacement magnification factor (`None` = auto).
    #[serde(default)]
    pub heatmap_scale: Option<f64>,
}

impl Default for FeaRunOptions {
    fn default() -> Self {
        Self {
            base_dir: None,
            solve: true,
            export: true,
            charts: true,
            export_stl: None,
            export_calculix: None,
            export_gmsh_geo: None,
            gci: false,
            gci_target: None,
            gci_ratio: None,
            gci_target_pct: None,
            heatmap_view: None,
            heatmap_scale: None,
        }
    }
}

/// Top-level outcome status of [`run_case`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeaPipelineStatus {
    Ok,
    Warn,
    MeshFallback,
}

impl FeaPipelineStatus {
    pub const fn as_tag(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::Warn => "WARN",
            Self::MeshFallback => "FALLBACK",
        }
    }
}

/// Classification of a file artifact emitted by [`run_case`] or [`export_case`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeaArtifactKind {
    Stl,
    GmshGeo,
    Fallback,
    CalculixInp,
    CalculixRunScript,
    ReportJson,
    GciReportJson,
    DeformedHeatmapPng,
    SliceSvg,
    SlicePng,
    GciChartSvg,
    GciChartPng,
}

impl FeaArtifactKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stl => "stl",
            Self::GmshGeo => "gmsh_geo",
            Self::Fallback => "fallback",
            Self::CalculixInp => "calculix_inp",
            Self::CalculixRunScript => "calculix_run_script",
            Self::ReportJson => "report_json",
            Self::GciReportJson => "gci_report_json",
            Self::DeformedHeatmapPng => "deformed_heatmap_png",
            Self::SliceSvg => "slice_svg",
            Self::SlicePng => "slice_png",
            Self::GciChartSvg => "gci_chart_svg",
            Self::GciChartPng => "gci_chart_png",
        }
    }

    pub const fn group(self) -> &'static str {
        match self {
            Self::Stl => "stl",
            Self::GmshGeo => "gmsh",
            Self::Fallback => "fallback",
            Self::CalculixInp | Self::CalculixRunScript => "calculix",
            Self::ReportJson | Self::GciReportJson => "report",
            Self::DeformedHeatmapPng
            | Self::SliceSvg
            | Self::SlicePng
            | Self::GciChartSvg
            | Self::GciChartPng => "charts",
        }
    }
}

impl std::fmt::Display for FeaArtifactKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Metadata for a single file artifact written by [`run_case`] or [`export_case`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeaArtifactRecord {
    pub kind: FeaArtifactKind,
    pub path: String,
    pub bytes: usize,
}

/// Compact summary of one bound geometric `Boundary Patch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaPatchSummary {
    pub name: String,
    pub face_count: usize,
    pub area_m2: f64,
    pub area_fraction: f64,
    pub is_default_free: bool,
}

/// Compact serializable summary of a bound watertight solid [`BoundSurface`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaSurfaceBindingSummary {
    pub source_unit: LengthUnit,
    pub scale_to_meters: f64,
    pub vertex_count: usize,
    pub face_count: usize,
    pub volume_m3: f64,
    pub total_surface_area_m2: f64,
    pub untagged_fallback_faces: usize,
    pub untagged_fallback_area_m2: f64,
    pub untagged_fallback_area_fraction: f64,
    pub patches: Vec<FeaPatchSummary>,
}

impl FeaSurfaceBindingSummary {
    pub fn from_surface(surface: &BoundSurface) -> Self {
        Self {
            source_unit: surface.source_unit,
            scale_to_meters: surface.scale_to_meters,
            vertex_count: surface.mesh.verts.len(),
            face_count: surface.mesh.faces.len(),
            volume_m3: surface.volume_m3,
            total_surface_area_m2: surface.total_surface_area_m2,
            untagged_fallback_faces: surface.untagged_fallback_faces,
            untagged_fallback_area_m2: surface.untagged_fallback_area_m2,
            untagged_fallback_area_fraction: surface.untagged_fallback_area_fraction,
            patches: surface
                .patches
                .iter()
                .map(|p| FeaPatchSummary {
                    name: p.name.clone(),
                    face_count: p.face_indices.len(),
                    area_m2: p.area_m2,
                    area_fraction: p.area_fraction,
                    is_default_free: p.is_default_fallback,
                })
                .collect(),
        }
    }
}

/// Outcome status of `Element Mesh` generation in pipeline & inspect reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeaMeshStatus {
    Ready,
    Fallback,
}

impl FeaMeshStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Fallback => "fallback",
        }
    }
}

impl std::fmt::Display for FeaMeshStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Serializable `Element Mesh` outcome and quality/through-thickness metrics summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaMeshReportSummary {
    pub status: FeaMeshStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element_kind: Option<ElementKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<ElementQualityReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
}

/// Compact per-`Load Case` summary extracted from [`LoadCaseResult`] (omits dense per-node arrays).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaLoadCaseSummary {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_disp_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_disp_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_von_mises_pa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_vm_mpa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p99_von_mises_pa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p99_vm_mpa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub singularity_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_factor_xy: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_factor_z: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_safety_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_principal_strain: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strain_energy_j: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_external_force_n: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_reaction_force_n: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_balance_residual_n: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_temp_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temp_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_temp_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temp_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heat_balance_rel_err: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patch_reactions: Vec<PatchReaction>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patch_heat_flows: Vec<PatchHeatFlow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_linear_solve: Option<LinearSolveReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal_linear_solve: Option<LinearSolveReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<DiagnosticWarning>,
}

impl FeaLoadCaseSummary {
    fn from_load_case(lc: &LoadCaseResult) -> Self {
        let st = lc.structural.as_ref();
        let th = lc.thermal.as_ref();
        Self {
            name: lc.name.clone(),
            max_disp_m: st.map(|s| s.max_disp_m),
            max_disp_mm: st.map(|s| meters_to_mm(s.max_disp_m)),
            max_von_mises_pa: st.map(|s| s.max_von_mises_pa),
            max_vm_mpa: st.map(|s| pa_to_mpa(s.max_von_mises_pa)),
            p99_von_mises_pa: st.map(|s| s.p99_von_mises_pa),
            p99_vm_mpa: st.map(|s| pa_to_mpa(s.p99_von_mises_pa)),
            singularity_ratio: st.map(|s| s.singularity_ratio),
            safety_factor_xy: st.map(|s| s.safety_factor_xy),
            safety_factor_z: st.and_then(|s| s.safety_factor_z),
            min_safety_factor: st.map(|s| s.min_safety_factor),
            max_principal_strain: st.map(|s| s.max_principal_strain),
            strain_energy_j: st.map(|s| s.strain_energy_j),
            total_external_force_n: st.map(|s| s.total_external_force_n),
            total_reaction_force_n: st.map(|s| s.total_reaction_force_n),
            force_balance_residual_n: st.map(|s| s.force_balance_residual_n),
            min_temp_k: th.map(|t| t.min_temp_k),
            max_temp_k: th.map(|t| t.max_temp_k),
            min_temp_c: th.map(|t| kelvin_to_celsius(t.min_temp_k)),
            max_temp_c: th.map(|t| kelvin_to_celsius(t.max_temp_k)),
            heat_balance_rel_err: th.map(|t| t.heat_balance_rel_err),
            patch_reactions: st.map(|s| s.patch_reactions.clone()).unwrap_or_default(),
            patch_heat_flows: th.map(|t| t.patch_heat_flows.clone()).unwrap_or_default(),
            structural_linear_solve: st.map(|s| s.linear_solve.clone()),
            thermal_linear_solve: th.map(|t| t.linear_solve.clone()),
            warnings: lc.warnings.clone(),
        }
    }
}

/// Compact serializable summary of an [`FeaSolveResult`] combining exact SI fields and
/// engineering display metrics (`mm`, `MPa`, `SF`, `°C`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaSolveSummary {
    pub case_name: String,
    pub mode: AnalysisMode,
    pub element_kind: ElementKind,
    pub material_name: String,
    pub is_fdm: bool,
    pub print_axis: PrintAxis,
    pub n_nodes: usize,
    pub n_elements: usize,
    pub n_dofs_structural: usize,
    pub n_dofs_thermal: usize,
    pub total_volume_m3: f64,
    pub mass_kg: f64,
    #[serde(default = "default_display_units")]
    pub display_units: DisplayConventions,
    pub structural_factorization_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_backend: Option<LinearBackendUsed>,
    pub envelope: SolveEnvelope,
    pub max_disp_mm: f64,
    pub max_vm_mpa: f64,
    pub p99_vm_mpa: f64,
    pub singularity_ratio: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_temp_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temp_c: Option<f64>,
    pub load_cases: Vec<FeaLoadCaseSummary>,
    pub warnings: Vec<DiagnosticWarning>,
    pub total_solve_time_ms: f64,
}

impl FeaSolveSummary {
    pub fn from_solve(spec: &CaseSpec, res: &FeaSolveResult) -> Self {
        let singularity_ratio = res
            .load_cases
            .iter()
            .filter_map(|lc| lc.structural.as_ref().map(|s| s.singularity_ratio))
            .fold(1.0_f64, f64::max);
        Self {
            case_name: res.case_name.clone(),
            mode: res.mode,
            element_kind: res.element_kind,
            material_name: spec.material.name.clone(),
            is_fdm: spec.material.is_fdm,
            print_axis: spec.material.print_axis,
            n_nodes: res.n_nodes,
            n_elements: res.n_elements,
            n_dofs_structural: res.n_dofs_structural,
            n_dofs_thermal: res.n_dofs_thermal,
            total_volume_m3: res.total_volume_m3,
            mass_kg: res.mass_kg,
            display_units: spec.display_units,
            structural_factorization_count: res.structural_factorization_count,
            structural_backend: res.structural_backend,
            envelope: res.envelope.clone(),
            max_disp_mm: meters_to_mm(res.envelope.max_disp_m),
            max_vm_mpa: pa_to_mpa(res.envelope.max_von_mises_pa),
            p99_vm_mpa: pa_to_mpa(res.envelope.p99_von_mises_pa),
            singularity_ratio,
            min_temp_c: res.envelope.min_temp_k.map(kelvin_to_celsius),
            max_temp_c: res.envelope.max_temp_k.map(kelvin_to_celsius),
            load_cases: res
                .load_cases
                .iter()
                .map(FeaLoadCaseSummary::from_load_case)
                .collect(),
            warnings: res.warnings.clone(),
            total_solve_time_ms: res.total_solve_time_ms,
        }
    }
}

/// Complete structured report produced by [`run_case`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaPipelineReport {
    pub status: FeaPipelineStatus,
    pub case_name: String,
    pub mode: AnalysisMode,
    pub elapsed_ms: f64,
    pub binding: FeaSurfaceBindingSummary,
    pub mesh: FeaMeshReportSummary,
    /// Normalized SI metrics directly consumable by `fea_compare` / `compare_fea_files`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<FeaRunMetrics>,
    /// Detailed engineering & SI solve summary across `Load Cases`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solve: Option<FeaSolveSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calculix_export: Option<CalculixExportSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inp_lint: Option<InpLintReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gci: Option<FeaGciReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub print_handoff: Option<PrintHandoffInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_dir: Option<String>,
    pub artifacts: Vec<FeaArtifactRecord>,
    pub warnings: Vec<String>,
}

impl FeaPipelineReport {
    /// Emit a compact ~80-130 token engineering-unit summary (`mm`, `MPa`, `SF`, `°C`) for AI agents.
    pub fn format_compact(&self) -> String {
        let mut out = String::with_capacity(448);
        match self.status {
            FeaPipelineStatus::MeshFallback => {
                let _ = write!(
                    out,
                    "FEA FALLBACK [{}] ({:.1}ms) patches={} artifacts={}",
                    self.case_name,
                    self.elapsed_ms,
                    self.binding.patches.len(),
                    self.artifacts.len()
                );
                if let Some(ref reason) = self.mesh.fallback_reason {
                    let _ = write!(out, "\n  reason: {reason}");
                }
                if let Some(ref dir) = self.out_dir {
                    let _ = write!(out, "\n  out: {dir} ({} files)", self.artifacts.len());
                }
                return out;
            }
            FeaPipelineStatus::Ok | FeaPipelineStatus::Warn => {
                let elem = self
                    .mesh
                    .element_kind
                    .map(ElementKind::calculix_type)
                    .unwrap_or("none");
                if let Some(ref s) = self.solve {
                    let dofs = if s.n_dofs_structural > 0 {
                        s.n_dofs_structural
                    } else {
                        s.n_dofs_thermal
                    };
                    let _ = write!(
                        out,
                        "FEA {} [{}] ({:.1}ms) mode={} elem={elem} mat={} nodes={} elems={} dofs={} mass={}kg",
                        self.status.as_tag(),
                        self.case_name,
                        self.elapsed_ms,
                        mode_short_name(self.mode),
                        s.material_name,
                        s.n_nodes,
                        s.n_elements,
                        dofs,
                        fmt_compact_num(s.mass_kg),
                    );
                } else if let Some(ref q) = self.mesh.quality {
                    let _ = write!(
                        out,
                        "FEA {} [{}] ({:.1}ms) mode={} elem={elem} nodes={} elems={} solve=skipped",
                        self.status.as_tag(),
                        self.case_name,
                        self.elapsed_ms,
                        mode_short_name(self.mode),
                        q.n_nodes,
                        q.n_elements,
                    );
                } else {
                    let _ = write!(
                        out,
                        "FEA {} [{}] ({:.1}ms) mode={} elem={elem}",
                        self.status.as_tag(),
                        self.case_name,
                        self.elapsed_ms,
                        mode_short_name(self.mode),
                    );
                }
            }
        }

        if let Some(ref s) = self.solve {
            let use_si = s.display_units.is_si();
            if matches!(s.mode, AnalysisMode::Structural | AnalysisMode::ThermoElastic) {
                let sf_str = if let Some(sf_z) = s.envelope.min_safety_factor_z {
                    format!(
                        "SF={:.2} (SF_xy={:.2} SF_z={:.2})",
                        s.envelope.min_safety_factor, s.envelope.min_safety_factor_xy, sf_z
                    )
                } else {
                    format!("SF={:.2}", s.envelope.min_safety_factor)
                };
                if use_si {
                    let _ = write!(
                        out,
                        "\n  stress: max_vm={}Pa p99_vm={}Pa disp={}m {sf_str}",
                        fmt_compact_num(s.envelope.max_von_mises_pa),
                        fmt_compact_num(s.envelope.p99_von_mises_pa),
                        fmt_compact_num(s.envelope.max_disp_m),
                    );
                } else {
                    let _ = write!(
                        out,
                        "\n  stress: max_vm={:.2}MPa p99_vm={:.2}MPa disp={:.4}mm {sf_str}",
                        s.max_vm_mpa, s.p99_vm_mpa, s.max_disp_mm,
                    );
                }
                if s.load_cases.len() > 1 {
                    let _ = write!(
                        out,
                        " lc={}({} cases)",
                        s.envelope.governing_load_case,
                        s.load_cases.len()
                    );
                }
            }
            if use_si {
                if let (Some(tmin_k), Some(tmax_k)) = (s.envelope.min_temp_k, s.envelope.max_temp_k)
                {
                    let _ = write!(out, "\n  temp: min={tmin_k:.2}K max={tmax_k:.2}K");
                }
            } else if let (Some(tmin), Some(tmax)) = (s.min_temp_c, s.max_temp_c) {
                let _ = write!(out, "\n  temp: min={tmin:.2}°C max={tmax:.2}°C");
            }
        }

        let mut footer_parts: Vec<String> = Vec::new();
        if let Some(ref lint) = self.inp_lint {
            let tag = if lint.is_clean() {
                "clean"
            } else if lint.passed {
                "warn"
            } else {
                "fail"
            };
            footer_parts.push(format!(
                "ccx_lint={tag}({}E/{}W)",
                lint.error_count, lint.warning_count
            ));
        }
        if !self.artifacts.is_empty() {
            let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
            for a in &self.artifacts {
                *counts.entry(a.kind.group()).or_insert(0) += 1;
            }
            let grouped: Vec<String> = counts
                .into_iter()
                .map(|(k, n)| format!("{k}:{n}"))
                .collect();
            footer_parts.push(format!(
                "out: {} files ({})",
                self.artifacts.len(),
                grouped.join(", ")
            ));
        }
        if !footer_parts.is_empty() {
            let _ = write!(out, "\n  {}", footer_parts.join(" | "));
        }
        if let Some(ref h) = self.print_handoff {
            let _ = write!(
                out,
                "\n  handoff: printer={} mat={} axis={} printable={} overhang={:.1}% islands={}",
                h.printer_id,
                h.material_id,
                h.print_axis.as_str(),
                h.printable,
                h.overhang_area_pct,
                h.floating_islands
            );
        }
        if !self.warnings.is_empty() {
            let _ = write!(out, "\n  warn: {}", self.warnings.join("; "));
        }
        if let Some(ref gci) = self.gci {
            let _ = write!(out, "\n{}", gci.compact_summary());
        }
        out
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

const fn mode_short_name(mode: AnalysisMode) -> &'static str {
    match mode {
        AnalysisMode::Structural => "structural",
        AnalysisMode::Thermal => "thermal",
        AnalysisMode::ThermoElastic => "thermo_elastic",
    }
}

fn record_written_path(
    artifacts: &mut Vec<FeaArtifactRecord>,
    kind: FeaArtifactKind,
    path: &Path,
) -> Result<()> {
    let bytes = std::fs::metadata(path)?.len() as usize;
    artifacts.push(FeaArtifactRecord {
        kind,
        path: path.display().to_string(),
        bytes,
    });
    Ok(())
}

fn write_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn format_diagnostic_compact(w: &DiagnosticWarning) -> String {
    if let Some(ref lc) = w.load_case {
        format!("[{lc}] {} ({})", w.message, w.recommendation)
    } else {
        format!("{} ({})", w.message, w.recommendation)
    }
}

/// Execute the full single-turn FEA pipeline:
/// `CaseSpec` validation -> `Boundary Patch` binding -> `Element Mesh` (+ quality gate / fallback)
/// -> `Screening Solver` -> optional CalculiX `.inp` export + offline lint -> headless visuals
/// -> optional 3-level Roache `GCI` -> `fea_report.json`.
pub fn run_case(
    spec: &CaseSpec,
    out_dir: Option<&Path>,
    opts: &FeaRunOptions,
) -> Result<FeaPipelineReport> {
    let t0 = Instant::now();
    spec.validate()?;
    let _ = spec.compile_hooks()?;

    if opts.gci && !opts.solve {
        return Err(FeaError::InvalidCaseSpec(
            "cannot combine gci = true with solve = false (--no-solve --gci): 3-level Roache GCI requires running the Screening Solver"
                .into(),
        ));
    }

    let surface = bind_case_surface(spec, opts.base_dir.as_deref())?;
    let binding_summary = FeaSurfaceBindingSummary::from_surface(&surface);
    let outcome = generate_element_mesh(&surface, &spec.mesh)?;

    let mut artifacts: Vec<FeaArtifactRecord> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let out_dir_str = out_dir.map(|p| p.display().to_string());
    let slug = sanitize_slug(&spec.name, "fea_case");

    let (mesh, quality) = match outcome {
        MeshOutcome::Fallback {
            quality,
            reason,
            bundle,
        } => {
            warnings.push(format!("Element Mesh quality gate triggered fallback: {reason}"));
            if let Some(dir) = out_dir {
                std::fs::create_dir_all(dir)?;
                if opts.export {
                    let paths = bundle.write_to_dir(dir)?;
                    for p in paths {
                        record_written_path(&mut artifacts, FeaArtifactKind::Fallback, &p)?;
                    }
                }
            }
            let mut report = FeaPipelineReport {
                status: FeaPipelineStatus::MeshFallback,
                case_name: spec.name.clone(),
                mode: spec.mode,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                binding: binding_summary,
                mesh: FeaMeshReportSummary {
                    status: FeaMeshStatus::Fallback,
                    element_kind: quality.as_ref().map(|q| q.element_kind),
                    quality,
                    fallback_reason: Some(reason),
                },
                summary: None,
                solve: None,
                calculix_export: None,
                inp_lint: None,
                gci: None,
                print_handoff: spec.print_handoff.clone(),
                out_dir: out_dir_str,
                artifacts,
                warnings,
            };
            if let Some(dir) = out_dir {
                let report_path = dir.join("fea_report.json");
                std::fs::write(&report_path, report.to_json_pretty()?)?;
                record_written_path(
                    &mut report.artifacts,
                    FeaArtifactKind::ReportJson,
                    &report_path,
                )?;
            }
            return Ok(report);
        }
        MeshOutcome::Ready { mesh, quality } => (mesh, quality),
    };

    // 1. Built-in pure-Rust Screening Solver
    let solve_raw: Option<FeaSolveResult> = if opts.solve {
        let mut solved = solve_case_on_mesh(spec, &mesh)?;
        for w in &quality.warnings {
            let kind = if w.to_ascii_lowercase().contains("through-thickness")
                || w.to_ascii_lowercase().contains("thickness")
            {
                DiagnosticKind::ThroughThickness
            } else {
                DiagnosticKind::MeshQuality
            };
            solved.warnings.push(DiagnosticWarning {
                kind,
                load_case: None,
                message: w.clone(),
                recommendation:
                    "refine mesh.target_edge_length so thin walls contain at least 2 elements across thickness"
                        .to_string(),
            });
        }
        for w in &solved.warnings {
            warnings.push(format_diagnostic_compact(w));
        }
        Some(solved)
    } else {
        for w in &quality.warnings {
            warnings.push(w.clone());
        }
        None
    };

    let run_metrics = solve_raw.as_ref().map(FeaRunMetrics::from_solve_result);
    let solve_summary = solve_raw
        .as_ref()
        .map(|res| FeaSolveSummary::from_solve(spec, res));

    // 2. Exports (STL, CalculiX `.inp` bundle + automatic offline lint, optional Gmsh `.geo`)
    let mut calculix_export: Option<CalculixExportSummary> = None;
    let mut inp_lint: Option<InpLintReport> = None;

    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir)?;

        if opts.export {
            let do_stl = opts.export_stl.unwrap_or(spec.export.stl);
            let do_ccx = opts.export_calculix.unwrap_or(spec.export.calculix);
            let do_gmsh = opts.export_gmsh_geo.unwrap_or(spec.export.gmsh_geo);

            if do_stl {
                let stl_path = dir.join(format!("{slug}.stl"));
                surface.export_tagged_stl(&stl_path, &spec.default_free_patch)?;
                record_written_path(&mut artifacts, FeaArtifactKind::Stl, &stl_path)?;
            }

            if do_ccx {
                let ccx_dir = dir.join("calculix");
                let exported = export_calculix_inp(spec, &mesh)?;
                let lint = lint_calculix_inp(&exported.inp_content);
                if !lint.passed {
                    warnings.push(format!(
                        "exported CalculiX .inp failed offline lint ({} error(s), {} warning(s))",
                        lint.error_count, lint.warning_count
                    ));
                }
                let bundle = exported.write_to_dir(&ccx_dir)?;
                record_written_path(&mut artifacts, FeaArtifactKind::CalculixInp, &bundle.inp_path)?;
                record_written_path(
                    &mut artifacts,
                    FeaArtifactKind::CalculixRunScript,
                    &bundle.run_script_path,
                )?;
                calculix_export = Some(bundle.summary);
                inp_lint = Some(lint);
            }

            if do_gmsh {
                let fb = build_fallback_bundle(
                    &surface,
                    &spec.mesh,
                    "requested standalone Gmsh .geo export",
                )?;
                let geo_path = dir.join(format!("{slug}.geo"));
                std::fs::write(&geo_path, fb.gmsh_geo.as_bytes())?;
                record_written_path(&mut artifacts, FeaArtifactKind::GmshGeo, &geo_path)?;
                if !do_stl {
                    let stl_path = dir.join(&fb.stl_filename);
                    std::fs::write(&stl_path, &fb.stl_bytes)?;
                    record_written_path(&mut artifacts, FeaArtifactKind::Stl, &stl_path)?;
                }
            }
        }

        // 3. Headless zero-GPU visuals (deformed 4-view PNG + configured 2D cross-section slices)
        if opts.charts {
            if let Some(ref solved) = solve_raw {
                render_run_visuals(
                    spec,
                    &mesh,
                    solved,
                    dir,
                    opts,
                    &mut artifacts,
                    &mut warnings,
                )?;
            } else if !spec.charts.is_empty() || spec.export.deformed_preview {
                warnings.push("skipped visual rendering because solver was disabled".into());
            }
        }
    }

    // 4. Optional 3-level Roache Grid Convergence Index (GCI)
    let gci_report: Option<FeaGciReport> = if opts.gci {
        let gci_opts = FeaGciOptions {
            base_dir: opts.base_dir.clone(),
            target: opts.gci_target,
            refinement_ratio: opts.gci_ratio,
            target_gci_pct: opts.gci_target_pct,
        };
        let rep = run_fea_gci_on_surface(spec, &surface, &gci_opts)?;
        for w in &rep.warnings {
            warnings.push(format!("[gci] {w}"));
        }
        match rep.overall_status {
            GciStatus::Converged => {}
            GciStatus::NeedsRefinement => {
                if let Some(m) = rep.primary() {
                    warnings.push(format!(
                        "GCI primary '{}' needs refinement (GCI_fine={:.2}% vs target {:.1}%)",
                        m.name, m.gci_fine_pct, rep.target_gci_pct
                    ));
                }
            }
            GciStatus::Oscillatory => {
                warnings.push(format!(
                    "GCI primary '{}' detected oscillatory grid convergence",
                    rep.primary_metric
                ));
            }
        }

        if let Some(dir) = out_dir {
            std::fs::create_dir_all(dir)?;
            let gci_json = dir.join("gci_report.json");
            rep.write_json(&gci_json)?;
            record_written_path(&mut artifacts, FeaArtifactKind::GciReportJson, &gci_json)?;

            if opts.charts {
                render_gci_visuals(&rep, spec, dir, &mut artifacts)?;
            }
        }
        Some(rep)
    } else {
        None
    };

    let status = if warnings.is_empty() {
        FeaPipelineStatus::Ok
    } else {
        FeaPipelineStatus::Warn
    };

    let mut report = FeaPipelineReport {
        status,
        case_name: spec.name.clone(),
        mode: spec.mode,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        binding: binding_summary,
        mesh: FeaMeshReportSummary {
            status: FeaMeshStatus::Ready,
            element_kind: Some(mesh.kind),
            quality: Some(quality),
            fallback_reason: None,
        },
        summary: run_metrics,
        solve: solve_summary,
        calculix_export,
        inp_lint,
        gci: gci_report,
        print_handoff: spec.print_handoff.clone(),
        out_dir: out_dir_str,
        artifacts,
        warnings,
    };

    if let Some(dir) = out_dir {
        let report_path = dir.join("fea_report.json");
        std::fs::write(&report_path, report.to_json_pretty()?)?;
        record_written_path(
            &mut report.artifacts,
            FeaArtifactKind::ReportJson,
            &report_path,
        )?;
    }

    Ok(report)
}

fn default_heatmap_field(mode: AnalysisMode) -> FeaFieldKind {
    match mode {
        AnalysisMode::Thermal => FeaFieldKind::TemperatureC,
        AnalysisMode::Structural | AnalysisMode::ThermoElastic => FeaFieldKind::VonMisesMpa,
    }
}

fn render_run_visuals(
    spec: &CaseSpec,
    mesh: &ElementMesh,
    solved: &FeaSolveResult,
    out_dir: &Path,
    opts: &FeaRunOptions,
    artifacts: &mut Vec<FeaArtifactRecord>,
    warnings: &mut Vec<String>,
) -> Result<()> {
    let charts_dir = out_dir.join("charts");
    let governing_lc = solved
        .load_cases
        .iter()
        .find(|lc| lc.name == solved.envelope.governing_load_case)
        .or_else(|| solved.load_cases.first());
    let has_solved_thermal = governing_lc.is_some_and(|lc| lc.thermal.is_some());
    let has_solved_structural = governing_lc.is_some_and(|lc| lc.structural.is_some());

    let mut wrote_primary_heatmap = false;
    let view = opts
        .heatmap_view
        .clone()
        .unwrap_or_else(|| "quad".to_string());

    for chart in &spec.charts {
        let stem = sanitize_slug(&chart.name, "chart");
        match chart.kind {
            ChartKind::DeformedHeatmap => {
                let mut field = match chart.field.as_deref() {
                    Some(name) => FeaFieldKind::from_name(name)?,
                    None => default_heatmap_field(spec.mode),
                };
                if field.is_thermal() && !has_solved_thermal && has_solved_structural {
                    field = FeaFieldKind::VonMisesMpa;
                }
                let size = chart.width.min(chart.height).clamp(128, 2048) as u32;
                let hopts = DeformedHeatmapOptions {
                    scale_factor: opts.heatmap_scale,
                    size,
                    field,
                    view: view.clone(),
                    title: Some(chart.name.clone()),
                    ..DeformedHeatmapOptions::default()
                };
                let rendered = render_deformed_heatmap_png(mesh, solved, &hopts)?;
                let path = if !wrote_primary_heatmap {
                    wrote_primary_heatmap = true;
                    out_dir.join("deformed_heatmap.png")
                } else {
                    std::fs::create_dir_all(&charts_dir)?;
                    charts_dir.join(format!("{stem}.png"))
                };
                std::fs::write(&path, &rendered.png_bytes)?;
                record_written_path(artifacts, FeaArtifactKind::DeformedHeatmapPng, &path)?;
            }
            ChartKind::Slice => {
                let mut sopts = FeaSliceOptions::from_chart_spec(chart)?;
                if sopts.field.is_thermal() && !has_solved_thermal {
                    if has_solved_structural {
                        warnings.push(format!(
                            "slice chart '{}' requested thermal field on uniform-ΔT thermo-elastic case; rendered Von Mises stress instead",
                            chart.name
                        ));
                        sopts.field = FeaFieldKind::VonMisesMpa;
                    } else {
                        warnings.push(format!(
                            "skipped slice chart '{}': no solved thermal field available",
                            chart.name
                        ));
                        continue;
                    }
                }
                std::fs::create_dir_all(&charts_dir)?;
                let grid = sample_fea_slice(mesh, solved, &sopts)?;
                if matches!(chart.format, ChartFormat::Svg | ChartFormat::Both) {
                    let svg = render_fea_slice_svg(&grid, &sopts)?;
                    let path = charts_dir.join(format!("{stem}.svg"));
                    std::fs::write(&path, svg.as_bytes())?;
                    record_written_path(artifacts, FeaArtifactKind::SliceSvg, &path)?;
                }
                if matches!(chart.format, ChartFormat::Png | ChartFormat::Both) {
                    let png = render_fea_slice_png(&grid, &sopts)?;
                    let path = charts_dir.join(format!("{stem}.png"));
                    std::fs::write(&path, &png)?;
                    record_written_path(artifacts, FeaArtifactKind::SlicePng, &path)?;
                }
            }
            ChartKind::Gci | ChartKind::Sweep => {}
        }
    }

    if !wrote_primary_heatmap && spec.export.deformed_preview {
        let field = default_heatmap_field(spec.mode);
        let hopts = DeformedHeatmapOptions {
            scale_factor: opts.heatmap_scale,
            field,
            view,
            title: Some(format!("{} ({})", spec.name, field.short_name())),
            ..DeformedHeatmapOptions::default()
        };
        let rendered = render_deformed_heatmap_png(mesh, solved, &hopts)?;
        let path = out_dir.join("deformed_heatmap.png");
        std::fs::write(&path, &rendered.png_bytes)?;
        record_written_path(artifacts, FeaArtifactKind::DeformedHeatmapPng, &path)?;
    }

    Ok(())
}

fn render_gci_visuals(
    gci: &FeaGciReport,
    spec: &CaseSpec,
    out_dir: &Path,
    artifacts: &mut Vec<FeaArtifactRecord>,
) -> Result<()> {
    let Some(primary) = gci.primary() else {
        return Ok(());
    };
    let dof_counts: Vec<usize> = gci.levels.iter().map(|l| l.n_dofs).collect();
    let (scale, display_unit) = match primary.name.as_str() {
        "max_disp_m" => (1.0e3, "mm"),
        "max_vm_pa" | "p99_vm_pa" => (1.0e-6, "MPa"),
        "max_temp_k" => (1.0, "K"),
        _ => (1.0, primary.unit.as_str()),
    };
    let series = GciChartSeries::from_gci_metric_scaled(
        primary,
        scale,
        display_unit,
        Some(&dof_counts),
    );

    let gci_chart_spec = spec.charts.iter().find(|c| c.kind == ChartKind::Gci);
    let stem = gci_chart_spec
        .map(|c| sanitize_slug(&c.name, "gci_convergence"))
        .unwrap_or_else(|| "gci_convergence".to_string());
    let fmt = gci_chart_spec.map(|c| c.format).unwrap_or(ChartFormat::Both);
    let mut copts = ChartOptions {
        title: format!("{} — GCI Convergence ({})", gci.case_name, primary.name),
        ..ChartOptions::default()
    };
    if let Some(cs) = gci_chart_spec {
        copts.width = cs.width;
        copts.height = cs.height;
    }

    let charts_dir = out_dir.join("charts");
    std::fs::create_dir_all(&charts_dir)?;
    if matches!(fmt, ChartFormat::Svg | ChartFormat::Both) {
        let svg = render_gci_chart_svg(&series, &copts)?;
        let path = charts_dir.join(format!("{stem}.svg"));
        std::fs::write(&path, svg.as_bytes())?;
        record_written_path(artifacts, FeaArtifactKind::GciChartSvg, &path)?;
    }
    if matches!(fmt, ChartFormat::Png | ChartFormat::Both) {
        let png = render_gci_chart_png(&series, &copts)?;
        let path = charts_dir.join(format!("{stem}.png"));
        std::fs::write(&path, &png)?;
        record_written_path(artifacts, FeaArtifactKind::GciChartPng, &path)?;
    }
    Ok(())
}

// ============================================================================
// Inspection without Solving (`forma-fea inspect` / `fea_inspect`)
// ============================================================================

/// Options controlling [`inspect_case`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FeaInspectOptions {
    pub base_dir: Option<PathBuf>,
    pub include_mesh: bool,
    pub stl_out: Option<PathBuf>,
}

/// Structured inspection report for a `CaseSpec` (validation, `Boundary Patches`,
/// optional `Element Mesh` quality & through-thickness audit, optional tagged STL).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaInspectReport {
    pub ok: bool,
    pub case_name: String,
    pub mode: AnalysisMode,
    pub material_name: String,
    pub is_fdm: bool,
    pub print_axis: PrintAxis,
    pub load_cases: usize,
    pub hooks: usize,
    pub charts: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stl_out: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub print_handoff: Option<PrintHandoffInfo>,
    pub binding: FeaSurfaceBindingSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<FeaMeshReportSummary>,
}

impl FeaInspectReport {
    /// Compact human/agent summary of validated `CaseSpec`, `Boundary Patches`, and optional `Element Mesh`.
    pub fn format_compact(&self) -> String {
        let mut out = String::with_capacity(320);
        let fdm_tag = if self.is_fdm {
            format!(" [FDM print_axis={}]", self.print_axis.as_str())
        } else {
            String::new()
        };
        let _ = write!(
            out,
            "OK case={} mode={} mat={}{fdm_tag} unit={} V={} F={} vol={}m3 patches={} lc={} free={:.1}%",
            self.case_name,
            mode_short_name(self.mode),
            self.material_name,
            self.binding.source_unit.symbol(),
            self.binding.vertex_count,
            self.binding.face_count,
            fmt_compact_num(self.binding.volume_m3),
            self.binding.patches.len(),
            self.load_cases,
            self.binding.untagged_fallback_area_fraction * 100.0
        );
        for p in &self.binding.patches {
            let _ = write!(
                out,
                "\n  - {} faces={} area={}m2 ({:.1}%){}",
                p.name,
                p.face_count,
                fmt_compact_num(p.area_m2),
                p.area_fraction * 100.0,
                if p.is_default_free {
                    " [default-free]"
                } else {
                    ""
                }
            );
        }
        if let Some(ref mesh) = self.mesh {
            if let Some(ref q) = mesh.quality {
                let _ = write!(
                    out,
                    "\n  mesh={} ({}) nodes={} elems={} dofs={} min_jac={} max_ar={:.2} through_wall={:.1} gate={}",
                    mesh.status,
                    q.element_kind.calculix_type(),
                    q.n_nodes,
                    q.n_elements,
                    q.n_dofs_structural,
                    fmt_compact_num(q.min_jacobian),
                    q.max_aspect_ratio,
                    q.through_thickness.min_elements_across_wall,
                    if q.passed_gate { "pass" } else { "fail" }
                );
                if !q.warnings.is_empty() {
                    let _ = write!(out, "\n  warn: {}", q.warnings.join("; "));
                }
            } else {
                let _ = write!(
                    out,
                    "\n  mesh={} reason={}",
                    mesh.status,
                    mesh.fallback_reason.as_deref().unwrap_or("n/a")
                );
            }
        }
        if let Some(ref h) = self.print_handoff {
            let _ = write!(
                out,
                "\n  handoff: printer={} mat={} axis={} printable={} overhang={:.1}% islands={}",
                h.printer_id,
                h.material_id,
                h.print_axis.as_str(),
                h.printable,
                h.overhang_area_pct,
                h.floating_islands
            );
        }
        if let Some(ref stl) = self.stl_out {
            let _ = write!(out, "\n  stl: {stl}");
        }
        out
    }
}

/// Validate a `CaseSpec`, bind its `Boundary Patches`, optionally write tagged ASCII STL,
/// and optionally build & audit its `Element Mesh` without running the solver.
pub fn inspect_case(spec: &CaseSpec, opts: &FeaInspectOptions) -> Result<FeaInspectReport> {
    spec.validate()?;
    let _ = spec.compile_hooks()?;
    let surface = bind_case_surface(spec, opts.base_dir.as_deref())?;

    if let Some(ref stl_path) = opts.stl_out {
        write_parent_dir(stl_path)?;
        surface.export_tagged_stl(stl_path, &spec.default_free_patch)?;
    }

    let mesh = if opts.include_mesh {
        match generate_element_mesh(&surface, &spec.mesh)? {
            MeshOutcome::Ready { mesh, quality } => Some(FeaMeshReportSummary {
                status: FeaMeshStatus::Ready,
                element_kind: Some(mesh.kind),
                quality: Some(quality),
                fallback_reason: None,
            }),
            MeshOutcome::Fallback {
                quality, reason, ..
            } => Some(FeaMeshReportSummary {
                status: FeaMeshStatus::Fallback,
                element_kind: quality.as_ref().map(|q| q.element_kind),
                quality,
                fallback_reason: Some(reason),
            }),
        }
    } else {
        None
    };

    let ok = mesh
        .as_ref()
        .is_none_or(|m| m.status == FeaMeshStatus::Ready);

    Ok(FeaInspectReport {
        ok,
        case_name: spec.name.clone(),
        mode: spec.mode,
        material_name: spec.material.name.clone(),
        is_fdm: spec.material.is_fdm,
        print_axis: spec.material.print_axis,
        load_cases: spec.load_cases.len(),
        hooks: spec.hooks.len(),
        charts: spec.charts.len(),
        stl_out: opts.stl_out.as_ref().map(|p| p.display().to_string()),
        print_handoff: spec.print_handoff.clone(),
        binding: FeaSurfaceBindingSummary::from_surface(&surface),
        mesh,
    })
}

// ============================================================================
// Standalone Export (`forma-fea export`)
// ============================================================================

/// Export target selector for [`export_case`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeaExportTarget {
    #[default]
    All,
    Calculix,
    Stl,
    GmshGeo,
}

impl FeaExportTarget {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "calculix" | "ccx" | "inp" => Ok(Self::Calculix),
            "stl" => Ok(Self::Stl),
            "gmsh" | "geo" | "gmsh_geo" | "gmsh-geo" => Ok(Self::GmshGeo),
            other => Err(FeaError::InvalidCaseSpec(format!(
                "unknown export target '{other}' (expected all|calculix|stl|gmsh)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Calculix => "calculix",
            Self::Stl => "stl",
            Self::GmshGeo => "gmsh_geo",
        }
    }
}

/// Options controlling standalone [`export_case`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FeaExportOptions {
    pub base_dir: Option<PathBuf>,
    pub target: FeaExportTarget,
}

/// Result report from [`export_case`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaExportReport {
    pub ok: bool,
    pub case_name: String,
    pub target: FeaExportTarget,
    pub out_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<FeaMeshReportSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calculix_export: Option<CalculixExportSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inp_lint: Option<InpLintReport>,
    pub artifacts: Vec<FeaArtifactRecord>,
}

impl FeaExportReport {
    pub fn format_compact(&self) -> String {
        let tag = if self.ok { "OK" } else { "FALLBACK" };
        let mut out = format!(
            "FEA export {tag} [{}] target={} files={} out={}",
            self.case_name,
            self.target.as_str(),
            self.artifacts.len(),
            self.out_dir
        );
        if let Some(ref mesh) = self.mesh {
            if let Some(ref q) = mesh.quality {
                let _ = write!(
                    out,
                    "\n  mesh={} ({}) nodes={} elems={}",
                    mesh.status,
                    q.element_kind.calculix_type(),
                    q.n_nodes,
                    q.n_elements
                );
            } else if let Some(ref reason) = mesh.fallback_reason {
                let _ = write!(out, "\n  mesh=fallback reason={reason}");
            }
        }
        if let Some(ref lint) = self.inp_lint {
            let _ = write!(out, "\n  {}", lint.format_compact());
        }
        out
    }
}

/// Export multi-solid STL, Gmsh `.geo`, and/or CalculiX `.inp` bundle (with automatic offline lint)
/// directly to `out_dir`, falling back cleanly to STL + Gmsh `.geo` when mesh quality gates fail.
pub fn export_case(
    spec: &CaseSpec,
    out_dir: &Path,
    opts: &FeaExportOptions,
) -> Result<FeaExportReport> {
    spec.validate()?;
    let _ = spec.compile_hooks()?;
    let surface = bind_case_surface(spec, opts.base_dir.as_deref())?;
    std::fs::create_dir_all(out_dir)?;

    let slug = sanitize_slug(&spec.name, "fea_case");
    let mut artifacts = Vec::new();

    if opts.target == FeaExportTarget::Stl {
        let stl_path = out_dir.join(format!("{slug}.stl"));
        surface.export_tagged_stl(&stl_path, &spec.default_free_patch)?;
        record_written_path(&mut artifacts, FeaArtifactKind::Stl, &stl_path)?;
        return Ok(FeaExportReport {
            ok: true,
            case_name: spec.name.clone(),
            target: opts.target,
            out_dir: out_dir.display().to_string(),
            mesh: None,
            calculix_export: None,
            inp_lint: None,
            artifacts,
        });
    }

    if opts.target == FeaExportTarget::GmshGeo {
        let fb = build_fallback_bundle(&surface, &spec.mesh, "requested standalone Gmsh .geo export")?;
        let paths = fb.write_to_dir(out_dir)?;
        for p in paths {
            let kind = if p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("geo"))
            {
                FeaArtifactKind::GmshGeo
            } else {
                FeaArtifactKind::Stl
            };
            record_written_path(&mut artifacts, kind, &p)?;
        }
        return Ok(FeaExportReport {
            ok: true,
            case_name: spec.name.clone(),
            target: opts.target,
            out_dir: out_dir.display().to_string(),
            mesh: None,
            calculix_export: None,
            inp_lint: None,
            artifacts,
        });
    }

    let (mesh, quality) = match generate_element_mesh(&surface, &spec.mesh)? {
        MeshOutcome::Ready { mesh, quality } => (mesh, quality),
        MeshOutcome::Fallback {
            quality,
            reason,
            bundle,
        } => {
            let paths = bundle.write_to_dir(out_dir)?;
            for p in paths {
                record_written_path(&mut artifacts, FeaArtifactKind::Fallback, &p)?;
            }
            return Ok(FeaExportReport {
                ok: false,
                case_name: spec.name.clone(),
                target: opts.target,
                out_dir: out_dir.display().to_string(),
                mesh: Some(FeaMeshReportSummary {
                    status: FeaMeshStatus::Fallback,
                    element_kind: quality.as_ref().map(|q| q.element_kind),
                    quality,
                    fallback_reason: Some(reason),
                }),
                calculix_export: None,
                inp_lint: None,
                artifacts,
            });
        }
    };

    if opts.target == FeaExportTarget::All {
        let stl_path = out_dir.join(format!("{slug}.stl"));
        surface.export_tagged_stl(&stl_path, &spec.default_free_patch)?;
        record_written_path(&mut artifacts, FeaArtifactKind::Stl, &stl_path)?;
    }

    let ccx_dir = if opts.target == FeaExportTarget::Calculix {
        out_dir.to_path_buf()
    } else {
        out_dir.join("calculix")
    };
    let exported = export_calculix_inp(spec, &mesh)?;
    let lint = lint_calculix_inp(&exported.inp_content);
    let bundle = exported.write_to_dir(&ccx_dir)?;
    record_written_path(&mut artifacts, FeaArtifactKind::CalculixInp, &bundle.inp_path)?;
    record_written_path(
        &mut artifacts,
        FeaArtifactKind::CalculixRunScript,
        &bundle.run_script_path,
    )?;

    Ok(FeaExportReport {
        ok: lint.passed,
        case_name: spec.name.clone(),
        target: opts.target,
        out_dir: out_dir.display().to_string(),
        mesh: Some(FeaMeshReportSummary {
            status: FeaMeshStatus::Ready,
            element_kind: Some(mesh.kind),
            quality: Some(quality),
            fallback_reason: None,
        }),
        calculix_export: Some(bundle.summary),
        inp_lint: Some(lint),
        artifacts,
    })
}

// ============================================================================
// Quantitative Comparison (`forma-fea compare` / `fea_compare`)
// ============================================================================

/// Input source for [`compare_inputs`]: either a file path on disk or inline text.
#[derive(Debug, Clone)]
pub enum FeaCompareSource {
    File(PathBuf),
    Inline {
        name: String,
        content: String,
        format_hint: Option<String>,
    },
}

/// Options controlling [`compare_inputs`].
#[derive(Debug, Clone, Default)]
pub struct FeaCompareOptions {
    pub tolerance: FeaCompareTolerance,
    pub chart_svg: Option<PathBuf>,
    pub chart_png: Option<PathBuf>,
}

/// Structured pipeline report produced by [`compare_inputs`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaComparePipelineReport {
    pub report: FeaCompareReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_svg: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_png: Option<String>,
}

impl FeaComparePipelineReport {
    pub fn format_compact(&self) -> String {
        let mut out = self.report.format_compact();
        if let Some(ref p) = self.chart_svg {
            let _ = write!(out, "\n  chart_svg: {p}");
        }
        if let Some(ref p) = self.chart_png {
            let _ = write!(out, "\n  chart_png: {p}");
        }
        out
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

fn load_compare_source_metrics(src: &FeaCompareSource) -> Result<FeaRunMetrics> {
    let (label, ext_hint, text) = match src {
        FeaCompareSource::File(path) => {
            let text = std::fs::read_to_string(path)?;
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("run")
                .to_string();
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase);
            (stem, ext, text)
        }
        FeaCompareSource::Inline {
            name,
            content,
            format_hint,
        } => (
            name.clone(),
            format_hint.as_deref().map(str::to_ascii_lowercase),
            content.clone(),
        ),
    };

    match ext_hint.as_deref() {
        Some("frd") => {
            let parsed = parse_calculix_frd(&text)?;
            Ok(FeaRunMetrics::from_calculix_result(label, &parsed, None))
        }
        Some("dat") => {
            let parsed = parse_calculix_dat(&text)?;
            Ok(FeaRunMetrics::from_calculix_result(label, &parsed, None))
        }
        Some("json") => FeaRunMetrics::from_json_str(&label, &text),
        Some("csv") => FeaRunMetrics::from_csv_str(label, &text),
        _ => {
            let trimmed = text.trim_start_matches('\u{feff}').trim_start();
            if trimmed.starts_with('{') {
                FeaRunMetrics::from_json_str(&label, &text)
            } else if text.contains("100C")
                || text.contains("-4  DISP")
                || text.contains("-4  STRESS")
                || text.contains("-4  NDTEMP")
            {
                let parsed = parse_calculix_frd(&text)?;
                Ok(FeaRunMetrics::from_calculix_result(label, &parsed, None))
            } else if text.to_ascii_lowercase().contains("for set")
                && text.to_ascii_lowercase().contains("and time")
            {
                let parsed = parse_calculix_dat(&text)?;
                Ok(FeaRunMetrics::from_calculix_result(label, &parsed, None))
            } else {
                FeaRunMetrics::from_csv_str(label, &text)
            }
        }
    }
}

/// Compare two FEA results (JSON reports, CSV tables, or CalculiX `.frd`/`.dat` outputs,
/// either file paths or inline text), optionally rendering pure-Rust SVG/PNG delta charts.
pub fn compare_inputs(
    baseline_src: &FeaCompareSource,
    variant_src: &FeaCompareSource,
    opts: &FeaCompareOptions,
) -> Result<FeaComparePipelineReport> {
    let base = load_compare_source_metrics(baseline_src)?;
    let var = load_compare_source_metrics(variant_src)?;
    let report = compare_fea_runs(&base, &var, opts.tolerance);

    let copts = ChartOptions {
        title: format!("{} vs {}", report.variant_label, report.baseline_label),
        tolerance_line: Some(report.tolerance_pct),
        ..ChartOptions::default()
    };

    let mut chart_svg = None;
    let mut chart_png = None;
    if let Some(ref path) = opts.chart_svg {
        write_parent_dir(path)?;
        let svg = render_compare_svg(&report, &copts)?;
        std::fs::write(path, svg.as_bytes())?;
        chart_svg = Some(path.display().to_string());
    }
    if let Some(ref path) = opts.chart_png {
        write_parent_dir(path)?;
        let png = render_compare_png(&report, &copts)?;
        std::fs::write(path, &png)?;
        chart_png = Some(path.display().to_string());
    }

    Ok(FeaComparePipelineReport {
        report,
        chart_svg,
        chart_png,
    })
}
