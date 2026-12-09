//! Systematic 3-level Roache / Celik (2008) **Grid Convergence Index (`GCI`)**
//! mesh-independence verification for `forma-fea`.
//!
//! Reuses the shared `forma_cae::gci` Richardson-extrapolation math kernel across three
//! geometrically similar `ElementMesh` levels (`coarse`, `medium`, `fine`), defaulting
//! the governing convergence target to `max_disp` (`GciTarget::MaxDisp`) while tracking
//! singularity-resilient `p99_vm`, conservative `max_vm`, and `max_temp` (when thermal
//! physics is active). Sharp re-entrant corners (`max_vm / p99_vm > threshold`, default
//! `2.5`) are flagged honestly via [`SingularityWarning`] without poisoning `max_disp`
//! or `p99_vm` convergence assessments.

use crate::case_spec::{
    meters_to_mm, pa_to_mpa, AnalysisMode, CaseSpec, GciConfig, GciTarget, MeshConfig,
    MeshStrategy,
};
use crate::element_mesh::{
    detect_canonical_box, detect_canonical_cylinder, generate_element_mesh, CanonicalBox,
    CanonicalCylinder, ElementKind, MeshOutcome,
};
use crate::error::{FeaError, Result};
use crate::patches::{bind_case_surface, BoundSurface};
use crate::solver::solve_case_on_mesh;
pub use forma_cae::gci::{
    compute_roache_gci, compute_roache_gci_named, GciMetric, GciStatus, MIN_GCI_REFINEMENT_RATIO,
    ROACHE_SAFETY_FACTOR,
};
use forma_cae::surface_index::SurfaceIndex;
use forma_cae::vec3::{add3, dot3, norm3, scale3};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Recommended minimum linear refinement ratio targeted by the 3-level mesh planner
/// whenever the requested ratio is `>= 1.25`.
const PREFERRED_MIN_RATIO: f64 = 1.25;

/// Parse a CLI or MCP GCI target string (`max_disp`, `p99_vm`, `max_vm`, `max_temp` and common aliases).
pub fn parse_gci_target(raw: &str) -> Result<GciTarget> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "max_disp" | "disp" | "displacement" => Ok(GciTarget::MaxDisp),
        "p99_vm" | "p99" | "p99_von_mises" => Ok(GciTarget::P99Vm),
        "max_vm" | "vm" | "von_mises" => Ok(GciTarget::MaxVm),
        "max_temp" | "temp" | "temperature" => Ok(GciTarget::MaxTemp),
        other => Err(FeaError::InvalidCaseSpec(format!(
            "unknown GCI target '{other}' (expected max_disp|p99_vm|max_vm|max_temp)"
        ))),
    }
}

/// Options controlling [`run_fea_gci`] and [`run_fea_gci_on_surface`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FeaGciOptions {
    /// Base directory for resolving relative `geometry.script_file` / `geometry.stl_file`.
    pub base_dir: Option<PathBuf>,
    /// Override governing GCI target metric (`MaxDisp`, `P99Vm`, `MaxVm`, or `MaxTemp`).
    /// Falls back to `spec.gci.target` or `GciTarget::MaxDisp` (or `MaxTemp` in pure thermal mode).
    pub target: Option<GciTarget>,
    /// Override linear refinement ratio `r` (`>= MIN_GCI_REFINEMENT_RATIO`, recommended `>= 1.25`).
    /// Falls back to `spec.gci.refinement_ratio` or `1.5`.
    pub refinement_ratio: Option<f64>,
    /// Override target fine-grid GCI pass threshold in percent (`> 0.0`).
    /// Falls back to `spec.gci.target_gci_pct` or `5.0`.
    pub target_gci_pct: Option<f64>,
}

/// Summary of a single refinement level (`coarse`, `medium`, or `fine`) inside [`FeaGciReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaGciLevelSummary {
    /// Level label (`"coarse"`, `"medium"`, or `"fine"`).
    pub label: String,
    /// Finite element topology used at this level (`C3D10`, `C3D20`, `C3D8`, `C3D4`).
    pub element_kind: ElementKind,
    /// Total finite element nodes at this level.
    pub n_nodes: usize,
    /// Total finite elements `N_k` at this level.
    pub n_elements: usize,
    /// Total active DOFs (`3 * n_nodes` for structural/thermo-elastic; `n_nodes` for thermal-only).
    pub n_dofs: usize,
    /// Total integrated solid volume `V_k` in SI m³.
    pub total_volume_m3: f64,
    /// Representative linear element spacing `h_k` in SI metres.
    pub effective_h_m: f64,
    /// Governing load-case envelope maximum displacement magnitude in SI metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_disp_m: Option<f64>,
    /// Governing load-case envelope volume-weighted 99th-percentile von Mises stress in SI Pa.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p99_vm_pa: Option<f64>,
    /// Governing load-case envelope peak nodal von Mises stress in SI Pa.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_vm_pa: Option<f64>,
    /// Peak `max_vm / p99_vm` ratio across load cases at this level (`1.0` when uniform/zero).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub singularity_ratio: Option<f64>,
    /// Governing load-case envelope maximum temperature in SI Kelvin (when thermal is active).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temp_k: Option<f64>,
    /// Governing minimum safety factor across load cases (when structural is active).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_safety_factor: Option<f64>,
    /// Wall-clock solve time for this mesh level in milliseconds.
    pub solve_time_ms: f64,
}

/// Sharp-corner / stress-singularity diagnostic emitted during a 3-level FEA GCI run whenever
/// `max_vm / p99_vm > threshold` (default `2.5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingularityWarning {
    /// Mesh level label where the singularity ratio exceeded `threshold`.
    pub level: String,
    /// Observed `max_vm / p99_vm` ratio at this level.
    pub singularity_ratio: f64,
    /// Configured singularity ratio threshold (`spec.solver.singularity_ratio_threshold`, default `2.5`).
    pub threshold: f64,
    /// True if peak nodal `max_vm` grew monotonically across `coarse -> medium -> fine`.
    pub diverging_peak_stress: bool,
    /// Engineering diagnostic message.
    pub message: String,
    /// Actionable geometry & GCI-target recommendation.
    pub recommendation: String,
}

/// Complete structured 3-level Roache / Celik (2008) FEA `Grid Convergence Index (GCI)` report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaGciReport {
    pub case_name: String,
    pub mode: AnalysisMode,
    pub target: GciTarget,
    /// Canonical metric name inside `metrics` governing `overall_status`
    /// (`"max_disp_m"`, `"p99_vm_pa"`, `"max_vm_pa"`, or `"max_temp_k"`).
    pub primary_metric: String,
    /// Convergence classification of `primary_metric`.
    pub overall_status: GciStatus,
    pub requested_refinement_ratio: f64,
    pub target_gci_pct: f64,
    /// Effective fine-to-medium linear grid spacing ratio `r_21 = h_medium / h_fine`.
    pub r_21: f64,
    /// Effective medium-to-coarse linear grid spacing ratio `r_32 = h_coarse / h_medium`.
    pub r_32: f64,
    pub elapsed_ms: f64,
    /// Ordered `[coarse, medium, fine]` level summaries.
    pub levels: Vec<FeaGciLevelSummary>,
    /// Per-metric Roache / Celik (2008) GCI diagnostics.
    pub metrics: Vec<GciMetric>,
    /// Sharp-corner / stress-singularity warnings flagged when `max_vm / p99_vm > threshold`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub singularity_warnings: Vec<SingularityWarning>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl FeaGciReport {
    /// Governing primary metric (`primary_metric`).
    pub fn primary(&self) -> Option<&GciMetric> {
        self.metric(&self.primary_metric)
    }

    /// Look up a metric by canonical name (`"max_disp_m"`, `"p99_vm_pa"`, `"max_vm_pa"`, `"max_temp_k"`).
    pub fn metric(&self, name: &str) -> Option<&GciMetric> {
        self.metrics.iter().find(|m| m.name == name)
    }

    /// Coarse mesh level summary (`levels[0]`).
    pub fn coarse(&self) -> Option<&FeaGciLevelSummary> {
        self.levels.first()
    }

    /// Medium mesh level summary (`levels[1]`).
    pub fn medium(&self) -> Option<&FeaGciLevelSummary> {
        self.levels.get(1)
    }

    /// Fine mesh level summary (`levels[2]`).
    pub fn fine(&self) -> Option<&FeaGciLevelSummary> {
        self.levels.get(2)
    }

    /// True when any refinement level exhibited `max_vm / p99_vm > threshold`.
    pub fn has_singularity_warning(&self) -> bool {
        !self.singularity_warnings.is_empty()
    }

    /// Emit a compact engineering-unit diagnostic summary for AI agents, CLI, and MCP.
    pub fn compact_summary(&self) -> String {
        let mut out = String::with_capacity(320);
        let elem_str = self
            .fine()
            .map(|l| l.element_kind.calculix_type())
            .unwrap_or("FEA");
        let (e0, e1, e2) = (
            self.coarse().map_or(0, |l| l.n_elements),
            self.medium().map_or(0, |l| l.n_elements),
            self.fine().map_or(0, |l| l.n_elements),
        );
        let (d0, d1, d2) = (
            self.coarse().map_or(0, |l| l.n_dofs),
            self.medium().map_or(0, |l| l.n_dofs),
            self.fine().map_or(0, |l| l.n_dofs),
        );
        let _ = write!(
            out,
            "FEA-GCI {} [{}] ({elem_str}) elems={e0}/{e1}/{e2} dofs={d0}/{d1}/{d2} r={:.2}/{:.2} target={:.1}%",
            self.overall_status.as_tag(),
            self.case_name,
            self.r_32,
            self.r_21,
            self.target_gci_pct,
        );
        for m in &self.metrics {
            let marker = if m.name == self.primary_metric { "*" } else { " " };
            let (label, ext_disp, ext_unit) = format_metric_engineering(&m.name, m.phi_ext);
            let _ = write!(
                out,
                "\n {marker}{label}: GCI={:.2}% p={:.2} ext={ext_disp}{ext_unit} AR={:.2} [{}]",
                m.gci_fine_pct,
                m.apparent_order,
                m.asymptotic_ratio,
                m.status.as_str(),
            );
        }
        if let Some(sw) = self.singularity_warnings.last() {
            let _ = write!(
                out,
                "\n  singularity: {} (ratio={:.2} > {:.2}; {})",
                sw.level, sw.singularity_ratio, sw.threshold, sw.recommendation
            );
        }
        if !self.warnings.is_empty() {
            let _ = write!(out, "\n  warn: {}", self.warnings.join("; "));
        }
        out
    }

    /// Serialize this report to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Write this report as pretty-printed JSON to `path`, creating parent directories if needed.
    pub fn write_json(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = self.to_json_pretty()?;
        std::fs::write(path, json)?;
        Ok(())
    }
}

/// Run a 3-level Roache / Celik (2008) **Grid Convergence Index (`GCI`)** mesh-independence
/// study end-to-end on `spec`.
pub fn run_fea_gci(spec: &CaseSpec, opts: &FeaGciOptions) -> Result<FeaGciReport> {
    spec.validate()?;
    let surface = bind_case_surface(spec, opts.base_dir.as_deref())?;
    run_fea_gci_on_surface(spec, &surface, opts)
}

/// Run a 3-level Roache **Grid Convergence Index (`GCI`)** study on a pre-bound [`BoundSurface`].
pub fn run_fea_gci_on_surface(
    spec: &CaseSpec,
    surface: &BoundSurface,
    opts: &FeaGciOptions,
) -> Result<FeaGciReport> {
    let t0 = Instant::now();
    spec.validate()?;

    let default_cfg = GciConfig::default();
    let cfg_ref = spec.gci.as_ref().unwrap_or(&default_cfg);
    let requested_ratio = opts.refinement_ratio.unwrap_or(cfg_ref.refinement_ratio);
    let target_gci_pct = opts.target_gci_pct.unwrap_or(cfg_ref.target_gci_pct);

    if !requested_ratio.is_finite() || requested_ratio < MIN_GCI_REFINEMENT_RATIO {
        return Err(FeaError::InvalidCaseSpec(format!(
            "GCI refinement_ratio must be finite and >= {MIN_GCI_REFINEMENT_RATIO}, got {requested_ratio} (hint: recommended 1.25-1.5)"
        )));
    }
    if !target_gci_pct.is_finite() || target_gci_pct <= 0.0 {
        return Err(FeaError::InvalidCaseSpec(format!(
            "GCI target_gci_pct must be finite and > 0, got {target_gci_pct}"
        )));
    }

    let target = resolve_effective_target(spec, opts)?;
    let planned = plan_fea_mesh_levels(surface, &spec.mesh, requested_ratio)?;

    const LEVEL_LABELS: [&str; 3] = ["coarse", "medium", "fine"];
    let min_ratio_goal = if requested_ratio >= PREFERRED_MIN_RATIO {
        PREFERRED_MIN_RATIO
    } else {
        MIN_GCI_REFINEMENT_RATIO
    };

    let mut level_summaries: Vec<FeaGciLevelSummary> = Vec::with_capacity(3);
    let mut warnings: Vec<String> = Vec::new();
    let mut prev_tet_h: Option<f64> = None;

    for (idx, mut mesh_cfg) in planned.configs.into_iter().enumerate() {
        let label = LEVEL_LABELS[idx];

        // Keep unstructured tet spacing geometrically chained if a previous level needed
        // an adaptive spacing nudge to clear discrete surface subdivision thresholds.
        if planned.is_unstructured_tet {
            if let Some(prev_h) = prev_tet_h {
                let chained_h = prev_h / requested_ratio;
                if let Some(curr_h) = mesh_cfg.target_edge_length {
                    mesh_cfg.target_edge_length = Some(curr_h.min(chained_h));
                } else {
                    mesh_cfg.target_edge_length = Some(chained_h);
                }
            }
        }

        let (mesh, quality, used_h) = generate_level_mesh_with_guard(
            surface,
            &mesh_cfg,
            label,
            level_summaries.last(),
            &LevelGenGuard {
                is_unstructured_tet: planned.is_unstructured_tet,
                requested_ratio,
                min_ratio_goal,
                refined_dims: planned.refined_dims,
                slab_extent_product_m: planned.slab_extent_product_m,
            },
        )?;
        if planned.is_unstructured_tet {
            prev_tet_h = used_h;
        }

        if !quality.warnings.is_empty() && idx == 2 {
            for w in &quality.warnings {
                warnings.push(format!("fine mesh: {w}"));
            }
        }

        let mut level_spec = spec.clone();
        level_spec.mesh = mesh_cfg;
        let solved = solve_case_on_mesh(&level_spec, &mesh)?;

        let total_volume_m3 = mesh.total_volume_m3;
        if !total_volume_m3.is_finite() || total_volume_m3 <= 0.0 || mesh.n_elements() == 0 {
            return Err(FeaError::MeshTopology(format!(
                "GCI level '{label}' produced invalid volume ({total_volume_m3}) or 0 elements"
            )));
        }
        let effective_h_m = compute_effective_h(
            total_volume_m3,
            mesh.n_elements(),
            planned.refined_dims,
            planned.slab_extent_product_m,
        );

        let structural_active =
            matches!(spec.mode, AnalysisMode::Structural | AnalysisMode::ThermoElastic);
        let thermal_active =
            matches!(spec.mode, AnalysisMode::Thermal | AnalysisMode::ThermoElastic);

        let n_dofs = if structural_active {
            solved.n_dofs_structural
        } else {
            solved.n_dofs_thermal
        };

        let singularity_ratio = if structural_active {
            let peak_ratio = solved
                .load_cases
                .iter()
                .filter_map(|lc| lc.structural.as_ref().map(|s| s.singularity_ratio))
                .fold(1.0_f64, f64::max);
            Some(peak_ratio)
        } else {
            None
        };

        level_summaries.push(FeaGciLevelSummary {
            label: label.to_string(),
            element_kind: mesh.kind,
            n_nodes: solved.n_nodes,
            n_elements: solved.n_elements,
            n_dofs,
            total_volume_m3,
            effective_h_m,
            max_disp_m: structural_active.then_some(solved.envelope.max_disp_m),
            p99_vm_pa: structural_active.then_some(solved.envelope.p99_von_mises_pa),
            max_vm_pa: structural_active.then_some(solved.envelope.max_von_mises_pa),
            singularity_ratio,
            max_temp_k: if thermal_active {
                solved.envelope.max_temp_k
            } else {
                None
            },
            min_safety_factor: structural_active.then_some(solved.envelope.min_safety_factor),
            solve_time_ms: solved.total_solve_time_ms,
        });
    }

    let n_c = level_summaries[0].n_elements;
    let n_m = level_summaries[1].n_elements;
    let n_f = level_summaries[2].n_elements;
    if !(n_c < n_m && n_m < n_f) {
        return Err(FeaError::MeshTopology(format!(
            "GCI requires strictly increasing element counts coarse < medium < fine, got {n_c}/{n_m}/{n_f}"
        )));
    }

    let h_c = level_summaries[0].effective_h_m;
    let h_m = level_summaries[1].effective_h_m;
    let h_f = level_summaries[2].effective_h_m;
    let r_21 = h_m / h_f;
    let r_32 = h_c / h_m;

    if r_21 < MIN_GCI_REFINEMENT_RATIO || r_32 < MIN_GCI_REFINEMENT_RATIO {
        return Err(FeaError::MeshTopology(format!(
            "GCI effective linear refinement ratios must be >= {MIN_GCI_REFINEMENT_RATIO}, got r_32={r_32:.3}, r_21={r_21:.3} (elements {n_c}/{n_m}/{n_f})"
        )));
    }

    // Celik (2008) fine -> medium -> coarse ordering.
    let h_fmc = [h_f, h_m, h_c];
    let mut metrics: Vec<GciMetric> = Vec::with_capacity(4);

    if let (Some(d_f), Some(d_m), Some(d_c)) = (
        level_summaries[2].max_disp_m,
        level_summaries[1].max_disp_m,
        level_summaries[0].max_disp_m,
    ) {
        metrics.push(compute_roache_gci_named(
            "max_disp_m",
            "m",
            h_fmc,
            [d_f, d_m, d_c],
            target_gci_pct,
        ));
    }
    if let (Some(p_f), Some(p_m), Some(p_c)) = (
        level_summaries[2].p99_vm_pa,
        level_summaries[1].p99_vm_pa,
        level_summaries[0].p99_vm_pa,
    ) {
        metrics.push(compute_roache_gci_named(
            "p99_vm_pa",
            "Pa",
            h_fmc,
            [p_f, p_m, p_c],
            target_gci_pct,
        ));
    }
    if let (Some(v_f), Some(v_m), Some(v_c)) = (
        level_summaries[2].max_vm_pa,
        level_summaries[1].max_vm_pa,
        level_summaries[0].max_vm_pa,
    ) {
        metrics.push(compute_roache_gci_named(
            "max_vm_pa",
            "Pa",
            h_fmc,
            [v_f, v_m, v_c],
            target_gci_pct,
        ));
    }
    if let (Some(t_f), Some(t_m), Some(t_c)) = (
        level_summaries[2].max_temp_k,
        level_summaries[1].max_temp_k,
        level_summaries[0].max_temp_k,
    ) {
        metrics.push(compute_roache_gci_named(
            "max_temp_k",
            "K",
            h_fmc,
            [t_f, t_m, t_c],
            target_gci_pct,
        ));
    }

    let primary_metric = target_metric_name(target).to_string();
    let overall_status = metrics
        .iter()
        .find(|m| m.name == primary_metric)
        .map(|m| m.status)
        .ok_or_else(|| {
            FeaError::PostProcess(format!(
                "primary GCI metric '{primary_metric}' was not produced for analysis mode {:?}",
                spec.mode
            ))
        })?;

    // Honest sharp-corner singularity flagging (`max_vm / p99_vm > threshold`, default 2.5).
    let sing_thresh = spec.solver.singularity_ratio_threshold;
    let diverging_peak_stress = match (
        level_summaries[0].max_vm_pa,
        level_summaries[1].max_vm_pa,
        level_summaries[2].max_vm_pa,
    ) {
        (Some(v_c), Some(v_m), Some(v_f)) => v_f > v_m && v_m > v_c && v_f > 1.05 * v_c,
        _ => false,
    };

    let mut singularity_warnings: Vec<SingularityWarning> = Vec::new();
    for lvl in &level_summaries {
        if let Some(ratio) = lvl.singularity_ratio {
            if ratio.is_finite() && ratio > sing_thresh {
                let div_note = if diverging_peak_stress {
                    "; peak nodal stress grows monotonically across mesh refinement (mathematical corner singularity)"
                } else {
                    ""
                };
                singularity_warnings.push(SingularityWarning {
                    level: lvl.label.clone(),
                    singularity_ratio: ratio,
                    threshold: sing_thresh,
                    diverging_peak_stress,
                    message: format!(
                        "level '{}' exhibits sharp-corner stress concentration max_vm/p99_vm = {:.2} > {:.2}{div_note}",
                        lvl.label, ratio, sing_thresh
                    ),
                    recommendation:
                        "add a geometric fillet (`| bevel(...)`) to relieve the re-entrant corner, and evaluate mesh convergence on `max_disp` or `p99_vm`"
                            .to_string(),
                });
            }
        }
    }

    Ok(FeaGciReport {
        case_name: spec.name.clone(),
        mode: spec.mode,
        target,
        primary_metric,
        overall_status,
        requested_refinement_ratio: requested_ratio,
        target_gci_pct,
        r_21,
        r_32,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        levels: level_summaries,
        metrics,
        singularity_warnings,
        warnings,
    })
}

fn target_metric_name(target: GciTarget) -> &'static str {
    match target {
        GciTarget::MaxDisp => "max_disp_m",
        GciTarget::P99Vm => "p99_vm_pa",
        GciTarget::MaxVm => "max_vm_pa",
        GciTarget::MaxTemp => "max_temp_k",
    }
}

fn resolve_effective_target(spec: &CaseSpec, opts: &FeaGciOptions) -> Result<GciTarget> {
    let explicit_target = opts.target.or_else(|| spec.gci.as_ref().map(|g| g.target));
    let target = match explicit_target {
        Some(t) => t,
        None => match spec.mode {
            AnalysisMode::Thermal => GciTarget::MaxTemp,
            AnalysisMode::Structural | AnalysisMode::ThermoElastic => GciTarget::MaxDisp,
        },
    };

    match (spec.mode, target) {
        (AnalysisMode::Structural, GciTarget::MaxTemp) => Err(FeaError::InvalidCaseSpec(
            "GCI target 'max_temp' requires thermal or thermo_elastic mode, but Case Spec mode is structural"
                .into(),
        )),
        (AnalysisMode::Thermal, GciTarget::MaxDisp | GciTarget::P99Vm | GciTarget::MaxVm) => {
            Err(FeaError::InvalidCaseSpec(format!(
                "GCI target '{target:?}' requires structural or thermo_elastic mode, but Case Spec mode is thermal"
            )))
        }
        _ => Ok(target),
    }
}

fn compute_effective_h(
    total_volume_m3: f64,
    n_elements: usize,
    refined_dims: usize,
    slab_extent_product_m: f64,
) -> f64 {
    let active_measure = total_volume_m3 / slab_extent_product_m.max(1e-30);
    match refined_dims {
        2 => (active_measure / (n_elements as f64)).sqrt(),
        3 => (total_volume_m3 / (n_elements as f64)).cbrt(),
        d => (active_measure / (n_elements as f64)).powf(1.0 / (d.max(1) as f64)),
    }
}

struct LevelGenGuard {
    is_unstructured_tet: bool,
    requested_ratio: f64,
    min_ratio_goal: f64,
    refined_dims: usize,
    slab_extent_product_m: f64,
}

fn generate_level_mesh_with_guard(
    surface: &BoundSurface,
    base_cfg: &MeshConfig,
    label: &str,
    prev_level: Option<&FeaGciLevelSummary>,
    guard: &LevelGenGuard,
) -> Result<(crate::ElementMesh, crate::ElementQualityReport, Option<f64>)> {
    let mut cfg = base_cfg.clone();
    let max_attempts = if guard.is_unstructured_tet { 4 } else { 1 };
    let mut best_fallback: Option<(crate::ElementMesh, crate::ElementQualityReport, Option<f64>)> =
        None;

    for attempt in 0..max_attempts {
        match generate_element_mesh(surface, &cfg)? {
            MeshOutcome::Ready { mesh, quality } => {
                let h_curr = compute_effective_h(
                    mesh.total_volume_m3,
                    mesh.n_elements(),
                    guard.refined_dims,
                    guard.slab_extent_product_m,
                );
                let Some(prev) = prev_level else {
                    return Ok((mesh, quality, cfg.target_edge_length));
                };
                let r_eff = prev.effective_h_m / h_curr;
                if mesh.n_elements() > prev.n_elements && r_eff >= guard.min_ratio_goal {
                    return Ok((mesh, quality, cfg.target_edge_length));
                }
                if mesh.n_elements() > prev.n_elements && r_eff >= MIN_GCI_REFINEMENT_RATIO {
                    best_fallback = Some((mesh, quality, cfg.target_edge_length));
                }
                if !guard.is_unstructured_tet || attempt + 1 >= max_attempts {
                    break;
                }
                // Adaptively nudge tet spacing downward to clear discrete surface edge thresholds.
                if let Some(h_req) = cfg.target_edge_length {
                    let target_r = guard.requested_ratio.max(guard.min_ratio_goal * 1.04);
                    let shrink = (target_r / r_eff.max(0.95)).clamp(1.15, 1.75);
                    cfg.target_edge_length = Some(h_req / shrink);
                } else {
                    break;
                }
            }
            MeshOutcome::Fallback { reason, .. } => {
                if let Some(valid) = best_fallback.take() {
                    return Ok(valid);
                }
                if guard.is_unstructured_tet && attempt + 1 < max_attempts {
                    if let Some(h_req) = cfg.target_edge_length {
                        // A coarse tet level may have failed a thin-wall or volume gate; tighten spacing.
                        cfg.target_edge_length = Some(h_req / 1.25);
                        continue;
                    }
                }
                return Err(FeaError::MeshQuality(format!(
                    "GCI level '{label}' failed Element Mesh quality gate: {reason}"
                )));
            }
        }
    }

    if let Some(valid) = best_fallback {
        return Ok(valid);
    }

    // Final attempt if none cleared min_ratio_goal: return whatever the last mesh produced so
    // downstream effective-ratio validation reports the exact observed counts/ratios.
    match generate_element_mesh(surface, &cfg)? {
        MeshOutcome::Ready { mesh, quality } => Ok((mesh, quality, cfg.target_edge_length)),
        MeshOutcome::Fallback { reason, .. } => Err(FeaError::MeshQuality(format!(
            "GCI level '{label}' failed Element Mesh quality gate: {reason}"
        ))),
    }
}

fn format_metric_engineering(name: &str, value_si: f64) -> (&'static str, String, &'static str) {
    match name {
        "max_disp_m" => ("max_disp", fmt_compact(meters_to_mm(value_si)), "mm"),
        "p99_vm_pa" => ("p99_vm", fmt_compact(pa_to_mpa(value_si)), "MPa"),
        "max_vm_pa" => ("max_vm", fmt_compact(pa_to_mpa(value_si)), "MPa"),
        "max_temp_k" => ("max_temp", fmt_compact(value_si), "K"),
        _ => ("metric", fmt_compact(value_si), ""),
    }
}

fn fmt_compact(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let a = v.abs();
    if a == 0.0 {
        "0".to_string()
    } else if !(1e-3..1e5).contains(&a) {
        format!("{v:.3e}")
    } else if a >= 100.0 {
        format!("{v:.2}")
    } else if a >= 1.0 {
        format!("{v:.3}")
    } else {
        format!("{v:.4}")
    }
}

// ============================================================================
// 3-Level Geometrically Similar ElementMesh Level Planning
// ============================================================================

struct PlannedFeaGciLevels {
    configs: [MeshConfig; 3],
    refined_dims: usize,
    slab_extent_product_m: f64,
    is_unstructured_tet: bool,
}

fn plan_fea_mesh_levels(
    surface: &BoundSurface,
    base_cfg: &MeshConfig,
    r: f64,
) -> Result<PlannedFeaGciLevels> {
    let strategy = base_cfg.effective_strategy();
    match strategy {
        MeshStrategy::StructuredHex => {
            if let Some(cbox) = detect_canonical_box(surface) {
                plan_box_hex_levels(cbox, base_cfg, r)
            } else if let Some(cyl) = detect_canonical_cylinder(surface) {
                plan_cylinder_hex_levels(cyl, base_cfg, r)
            } else {
                Err(FeaError::MeshTopology(
                    "structured_hex meshing requested for GCI, but geometry is neither a canonical axis-aligned box nor a circular cylinder".into(),
                ))
            }
        }
        MeshStrategy::Auto => {
            if let Some(cbox) = detect_canonical_box(surface) {
                plan_box_hex_levels(cbox, base_cfg, r)
            } else if let Some(cyl) = detect_canonical_cylinder(surface) {
                plan_cylinder_hex_levels(cyl, base_cfg, r)
            } else {
                plan_tet_levels(surface, base_cfg, r)
            }
        }
        MeshStrategy::Tet => plan_tet_levels(surface, base_cfg, r),
    }
}

fn box_elems(d: [usize; 3]) -> usize {
    d[0].saturating_mul(d[1]).saturating_mul(d[2])
}

fn eff_ratio(n_lo: usize, n_hi: usize, dims: usize) -> f64 {
    if n_lo == 0 || n_hi <= n_lo {
        return 1.0;
    }
    ((n_hi as f64) / (n_lo as f64)).powf(1.0 / (dims.max(1) as f64))
}

fn scale_div(base: usize, factor: f64, min_val: usize, keep_slab_one: bool) -> usize {
    if keep_slab_one && base <= 1 {
        return 1;
    }
    ((base as f64) * factor).round().max(min_val as f64) as usize
}

fn scale_box_divs(
    base: [usize; 3],
    factor: f64,
    min_active: usize,
    keep_slab_one: bool,
) -> [usize; 3] {
    [
        scale_div(base[0], factor, min_active, keep_slab_one),
        scale_div(base[1], factor, min_active, keep_slab_one),
        scale_div(base[2], factor, min_active, keep_slab_one),
    ]
}

fn plan_box_hex_levels(
    cbox: CanonicalBox,
    base_cfg: &MeshConfig,
    r: f64,
) -> Result<PlannedFeaGciLevels> {
    let size = [
        cbox.max[0] - cbox.min[0],
        cbox.max[1] - cbox.min[1],
        cbox.max[2] - cbox.min[2],
    ];
    let base = if let Some(divs) = base_cfg.divisions {
        divs
    } else if let Some(h) = base_cfg.target_edge_length {
        [
            (size[0] / h).round().max(1.0) as usize,
            (size[1] / h).round().max(1.0) as usize,
            (size[2] / h).round().max(1.0) as usize,
        ]
    } else {
        let min_dim = size[0].min(size[1]).min(size[2]);
        let h = (min_dim / 3.0).max(1e-9);
        let mut divs = [
            (size[0] / h).round().max(2.0) as usize,
            (size[1] / h).round().max(2.0) as usize,
            (size[2] / h).round().max(2.0) as usize,
        ];
        let total = box_elems(divs);
        if total > base_cfg.max_elements && base_cfg.max_elements > 0 {
            let f = ((base_cfg.max_elements as f64) / (total as f64)).cbrt() * 0.95;
            for d in &mut divs {
                *d = ((*d as f64) * f).floor().max(1.0) as usize;
            }
        }
        divs
    };

    let all_ones = base.iter().all(|&d| d <= 1);
    let keep_slab_one = !all_ones;
    let refined_dims = if all_ones {
        3
    } else {
        (0..3).filter(|&i| base[i] >= 2).count().max(1)
    };
    let mut slab_extent_product_m = 1.0_f64;
    if keep_slab_one {
        for i in 0..3 {
            if base[i] <= 1 {
                slab_extent_product_m *= size[i].max(1e-30);
            }
        }
    }

    let min_r_goal = if r >= PREFERRED_MIN_RATIO {
        PREFERRED_MIN_RATIO
    } else {
        MIN_GCI_REFINEMENT_RATIO
    };
    let min_active = 2usize;

    // Start centered on base: [base/r, base, base*r].
    let mut coarse = scale_box_divs(base, 1.0 / r, 1, keep_slab_one);
    let mut med = base;
    let mut fine = scale_box_divs(base, r, min_active, keep_slab_one);

    // If coarsening collapses any active axis below 2 (thin-wall rule) or fails ratio,
    // shift upward to [base, base*r, base*r^2] whenever that fits within max_elements.
    let coarse_collapsed = (0..3).any(|i| (!keep_slab_one || base[i] >= 2) && coarse[i] < min_active);
    let centered_ratio_low = eff_ratio(box_elems(coarse), box_elems(med), refined_dims) < min_r_goal;
    if coarse_collapsed || centered_ratio_low {
        let up_coarse = if all_ones { [2, 2, 2] } else { base };
        let up_med = scale_box_divs(up_coarse, r, min_active, keep_slab_one);
        let up_fine = scale_box_divs(up_coarse, r * r, min_active, keep_slab_one);
        if box_elems(up_fine) <= base_cfg.max_elements {
            coarse = up_coarse;
            med = up_med;
            fine = up_fine;
        }
    }

    // Respect max_elements ceiling.
    if box_elems(fine) > base_cfg.max_elements {
        let down_coarse = scale_box_divs(base, 1.0 / (r * r), 1, keep_slab_one);
        let down_med = scale_box_divs(base, 1.0 / r, 1, keep_slab_one);
        if box_elems(base) <= base_cfg.max_elements
            && eff_ratio(box_elems(down_coarse), box_elems(down_med), refined_dims)
                >= MIN_GCI_REFINEMENT_RATIO
            && eff_ratio(box_elems(down_med), box_elems(base), refined_dims)
                >= MIN_GCI_REFINEMENT_RATIO
        {
            coarse = down_coarse;
            med = down_med;
            fine = base;
        } else {
            let shrink = ((base_cfg.max_elements as f64) / (box_elems(fine) as f64))
                .powf(1.0 / (refined_dims as f64))
                * 0.96;
            fine = scale_box_divs(fine, shrink, min_active, keep_slab_one);
            while box_elems(fine) > base_cfg.max_elements {
                let Some(max_axis) = (0..3).filter(|&i| fine[i] > 2).max_by_key(|&i| fine[i])
                else {
                    break;
                };
                fine[max_axis] -= 1;
            }
            med = scale_box_divs(fine, 1.0 / r, 1, keep_slab_one);
            coarse = scale_box_divs(fine, 1.0 / (r * r), 1, keep_slab_one);
        }
    }

    // Bump med and fine cleanly if integer rounding pinched either ratio below min_r_goal.
    let mut guard = 0usize;
    while eff_ratio(box_elems(coarse), box_elems(med), refined_dims) < min_r_goal && guard < 24 {
        guard += 1;
        for i in 0..3 {
            if !keep_slab_one || base[i] >= 2 {
                med[i] += 1;
            }
        }
    }
    guard = 0;
    while eff_ratio(box_elems(med), box_elems(fine), refined_dims) < min_r_goal && guard < 24 {
        guard += 1;
        let mut cand = fine;
        for i in 0..3 {
            if !keep_slab_one || base[i] >= 2 {
                cand[i] += 1;
            }
        }
        if box_elems(cand) <= base_cfg.max_elements {
            fine = cand;
        } else {
            break;
        }
    }

    let n0 = box_elems(coarse);
    let n1 = box_elems(med);
    let n2 = box_elems(fine);
    if !(n0 < n1 && n1 < n2)
        || n2 > base_cfg.max_elements
        || eff_ratio(n0, n1, refined_dims) < MIN_GCI_REFINEMENT_RATIO
        || eff_ratio(n1, n2, refined_dims) < MIN_GCI_REFINEMENT_RATIO
    {
        return Err(FeaError::InvalidCaseSpec(format!(
            "unable to construct 3 structured box GCI levels within max_elements={} (got {coarse:?} -> {med:?} -> {fine:?}); increase mesh.max_elements or adjust divisions",
            base_cfg.max_elements
        )));
    }

    let make_cfg = |divs: [usize; 3]| -> MeshConfig {
        let mut c = base_cfg.clone();
        c.divisions = Some(divs);
        c.target_edge_length = None;
        c
    };

    Ok(PlannedFeaGciLevels {
        configs: [make_cfg(coarse), make_cfg(med), make_cfg(fine)],
        refined_dims,
        slab_extent_product_m,
        is_unstructured_tet: false,
    })
}

fn solid_cyl_elems(d: (usize, usize, usize)) -> usize {
    let (n_c, n_r, n_a) = d;
    n_c.saturating_mul(n_c)
        .saturating_add(4usize.saturating_mul(n_c).saturating_mul(n_r))
        .saturating_mul(n_a)
}

fn hollow_cyl_elems(d: (usize, usize, usize)) -> usize {
    let (n_c, n_r, n_a) = d;
    n_c.saturating_mul(n_r).saturating_mul(n_a)
}

fn plan_cylinder_hex_levels(
    cyl: CanonicalCylinder,
    base_cfg: &MeshConfig,
    r: f64,
) -> Result<PlannedFeaGciLevels> {
    let min_r_goal = if r >= PREFERRED_MIN_RATIO {
        PREFERRED_MIN_RATIO
    } else {
        MIN_GCI_REFINEMENT_RATIO
    };

    if let Some(r_inner) = cyl.inner_radius {
        let wall_t = (cyl.outer_radius - r_inner).max(1e-9);
        let n_c = if let Some(nc) = base_cfg.circumferential_divisions {
            nc.max(8)
        } else if let Some(h) = base_cfg.target_edge_length {
            (TAU * cyl.outer_radius / h).round().max(16.0) as usize
        } else {
            24
        };
        let n_r = if let Some(nr) = base_cfg.radial_divisions {
            nr.max(1)
        } else if let Some(h) = base_cfg.target_edge_length {
            (wall_t / h).round().max(2.0) as usize
        } else {
            3
        };
        let n_a = if let Some(na) = base_cfg.axial_divisions {
            na.max(1)
        } else if let Some(h) = base_cfg.target_edge_length {
            (cyl.length / h).round().max(1.0) as usize
        } else {
            (cyl.length / wall_t).round().clamp(2.0, 20.0) as usize
        };

        let axial_slab = n_a <= 1;
        let refined_dims = if axial_slab { 2 } else { 3 };
        let slab_extent_product_m = if axial_slab { cyl.length } else { 1.0 };

        let scale_h = |d: (usize, usize, usize), f: f64| -> (usize, usize, usize) {
            let sc = (((d.0 as f64) * f / 4.0).round().max(2.0) as usize) * 4;
            let sr = ((d.1 as f64) * f).round().max(1.0) as usize;
            let sa = if axial_slab {
                1
            } else {
                ((d.2 as f64) * f).round().max(1.0) as usize
            };
            (sc, sr, sa)
        };

        let base = (n_c, n_r, n_a);
        let mut coarse = scale_h(base, 1.0 / r);
        let mut med = base;
        let mut fine = scale_h(base, r);

        if coarse.1 < 2 || (!axial_slab && coarse.2 < 2) || coarse.0 < 8 {
            let up_med = scale_h(base, r);
            let up_fine = scale_h(base, r * r);
            if hollow_cyl_elems(up_fine) <= base_cfg.max_elements {
                coarse = base;
                med = up_med;
                fine = up_fine;
            }
        }

        let mut guard = 0usize;
        while eff_ratio(hollow_cyl_elems(coarse), hollow_cyl_elems(med), refined_dims) < min_r_goal
            && guard < 24
        {
            guard += 1;
            med = (med.0 + 4, med.1 + 1, if axial_slab { 1 } else { med.2 + 1 });
        }
        guard = 0;
        while eff_ratio(hollow_cyl_elems(med), hollow_cyl_elems(fine), refined_dims) < min_r_goal
            && guard < 24
        {
            guard += 1;
            let cand = (fine.0 + 4, fine.1 + 1, if axial_slab { 1 } else { fine.2 + 1 });
            if hollow_cyl_elems(cand) <= base_cfg.max_elements {
                fine = cand;
            } else {
                break;
            }
        }

        let n0 = hollow_cyl_elems(coarse);
        let n1 = hollow_cyl_elems(med);
        let n2 = hollow_cyl_elems(fine);
        if !(n0 < n1 && n1 < n2)
            || n2 > base_cfg.max_elements
            || eff_ratio(n0, n1, refined_dims) < MIN_GCI_REFINEMENT_RATIO
            || eff_ratio(n1, n2, refined_dims) < MIN_GCI_REFINEMENT_RATIO
        {
            return Err(FeaError::InvalidCaseSpec(format!(
                "unable to construct 3 hollow cylinder GCI levels within max_elements={} (got {coarse:?} -> {med:?} -> {fine:?})",
                base_cfg.max_elements
            )));
        }

        let make_cfg = |d: (usize, usize, usize)| -> MeshConfig {
            let mut c = base_cfg.clone();
            c.divisions = None;
            c.target_edge_length = None;
            c.circumferential_divisions = Some(d.0);
            c.radial_divisions = Some(d.1);
            c.axial_divisions = Some(d.2);
            c
        };

        Ok(PlannedFeaGciLevels {
            configs: [make_cfg(coarse), make_cfg(med), make_cfg(fine)],
            refined_dims,
            slab_extent_product_m,
            is_unstructured_tet: false,
        })
    } else {
        let n_c = if let Some(nc_tot) = base_cfg.circumferential_divisions {
            (nc_tot / 4).max(2)
        } else if let Some(h) = base_cfg.target_edge_length {
            let circ_segs = (TAU * cyl.outer_radius / h).round().max(12.0) as usize;
            (circ_segs / 4).max(3)
        } else {
            4
        };
        let n_r = if let Some(nr) = base_cfg.radial_divisions {
            nr.max(1)
        } else if let Some(h) = base_cfg.target_edge_length {
            ((0.5 * cyl.outer_radius) / h).round().max(1.0) as usize
        } else {
            2
        };
        let n_a = if let Some(na) = base_cfg.axial_divisions {
            na.max(1)
        } else if let Some(h) = base_cfg.target_edge_length {
            (cyl.length / h).round().max(1.0) as usize
        } else {
            ((cyl.length / cyl.outer_radius).round() as usize).clamp(2, 24)
        };

        let axial_slab = n_a <= 1;
        let refined_dims = if axial_slab { 2 } else { 3 };
        let slab_extent_product_m = if axial_slab { cyl.length } else { 1.0 };

        let scale_s = |d: (usize, usize, usize), f: f64| -> (usize, usize, usize) {
            let sc = ((d.0 as f64) * f).round().max(2.0) as usize;
            let sr = ((d.1 as f64) * f).round().max(1.0) as usize;
            let sa = if axial_slab {
                1
            } else {
                ((d.2 as f64) * f).round().max(1.0) as usize
            };
            (sc, sr, sa)
        };

        let base = (n_c, n_r, n_a);
        let mut coarse = scale_s(base, 1.0 / r);
        let mut med = base;
        let mut fine = scale_s(base, r);

        if coarse.0 < 3 || coarse.1 < 2 || (!axial_slab && coarse.2 < 2) {
            let up_med = scale_s(base, r);
            let up_fine = scale_s(base, r * r);
            if solid_cyl_elems(up_fine) <= base_cfg.max_elements {
                coarse = base;
                med = up_med;
                fine = up_fine;
            }
        }

        let mut guard = 0usize;
        while eff_ratio(solid_cyl_elems(coarse), solid_cyl_elems(med), refined_dims) < min_r_goal
            && guard < 24
        {
            guard += 1;
            med = (med.0 + 1, med.1 + 1, if axial_slab { 1 } else { med.2 + 1 });
        }
        guard = 0;
        while eff_ratio(solid_cyl_elems(med), solid_cyl_elems(fine), refined_dims) < min_r_goal
            && guard < 24
        {
            guard += 1;
            let cand = (fine.0 + 1, fine.1 + 1, if axial_slab { 1 } else { fine.2 + 1 });
            if solid_cyl_elems(cand) <= base_cfg.max_elements {
                fine = cand;
            } else {
                break;
            }
        }

        let n0 = solid_cyl_elems(coarse);
        let n1 = solid_cyl_elems(med);
        let n2 = solid_cyl_elems(fine);
        if !(n0 < n1 && n1 < n2)
            || n2 > base_cfg.max_elements
            || eff_ratio(n0, n1, refined_dims) < MIN_GCI_REFINEMENT_RATIO
            || eff_ratio(n1, n2, refined_dims) < MIN_GCI_REFINEMENT_RATIO
        {
            return Err(FeaError::InvalidCaseSpec(format!(
                "unable to construct 3 solid cylinder GCI levels within max_elements={} (got {coarse:?} -> {med:?} -> {fine:?})",
                base_cfg.max_elements
            )));
        }

        let make_cfg = |d: (usize, usize, usize)| -> MeshConfig {
            let mut c = base_cfg.clone();
            c.divisions = None;
            c.target_edge_length = None;
            c.circumferential_divisions = Some(4 * d.0);
            c.radial_divisions = Some(d.1);
            c.axial_divisions = Some(d.2);
            c
        };

        Ok(PlannedFeaGciLevels {
            configs: [make_cfg(coarse), make_cfg(med), make_cfg(fine)],
            refined_dims,
            slab_extent_product_m,
            is_unstructured_tet: false,
        })
    }
}

fn plan_tet_levels(
    surface: &BoundSurface,
    base_cfg: &MeshConfig,
    r: f64,
) -> Result<PlannedFeaGciLevels> {
    let bb = surface.mesh.aabb();
    let size = [
        bb.max.x - bb.min.x,
        bb.max.y - bb.min.y,
        bb.max.z - bb.min.z,
    ];
    let diag = norm3(size);
    let min_dim = size[0].min(size[1]).min(size[2]).max(1e-9);

    let h_base = if let Some(h) = base_cfg.target_edge_length {
        h
    } else {
        estimate_default_fea_tet_spacing(surface, diag, min_dim, base_cfg.max_elements)
    };

    let mut spacings = [h_base * r, h_base, h_base / r];

    // Respect max_elements budget (~6.5 * V / h^3 tet count estimate).
    if base_cfg.max_elements > 0 {
        let budget = (base_cfg.max_elements as f64 * 0.65).max(64.0);
        let min_h_fine = (6.5 * surface.volume_m3 / budget).cbrt();
        if spacings[2] < min_h_fine {
            let h_fine = min_h_fine;
            spacings = [h_fine * r * r, h_fine * r, h_fine];
        }
    }

    let make_cfg = |h: f64| -> MeshConfig {
        let mut c = base_cfg.clone();
        c.target_edge_length = Some(h);
        c.divisions = None;
        c.radial_divisions = None;
        c.circumferential_divisions = None;
        c.axial_divisions = None;
        c
    };

    Ok(PlannedFeaGciLevels {
        configs: [
            make_cfg(spacings[0]),
            make_cfg(spacings[1]),
            make_cfg(spacings[2]),
        ],
        refined_dims: 3,
        slab_extent_product_m: 1.0,
        is_unstructured_tet: true,
    })
}

fn estimate_default_fea_tet_spacing(
    surface: &BoundSurface,
    diag: f64,
    min_dim: f64,
    max_elements: usize,
) -> f64 {
    let surf = SurfaceIndex::from_surface(surface);
    let n_tris = surf.tris.len();
    let stride = (n_tris / 200).max(1);
    let ray_eps = 1e-6 * diag;
    let min_valid_wall = 1e-4 * diag;
    let mut walls: Vec<f64> = Vec::new();

    for ti in (0..n_tris).step_by(stride) {
        let tri = &surf.tris[ti];
        let c = scale3(add3(add3(tri.a, tri.b), tri.c), 1.0 / 3.0);
        let dir = scale3(tri.normal, -1.0);
        let origin = add3(c, scale3(dir, ray_eps));
        if let Some(hit) = surf.ray_cast(origin, dir, ray_eps) {
            if dot3(hit.normal, tri.normal) < -0.75 && hit.dist >= min_valid_wall {
                walls.push(hit.dist + ray_eps);
            }
        }
    }

    let t_vol = (2.0 * surface.volume_m3 / surface.total_surface_area_m2.max(1e-30)).max(1e-9);
    let t_wall = if !walls.is_empty() {
        walls.sort_by(|a, b| a.total_cmp(b));
        walls[walls.len() / 20]
    } else {
        t_vol.min(min_dim)
    };

    // Medium level targets ~0.58 * t_wall while keeping a reasonable screening DOF budget.
    let mut h = (0.58 * t_wall).max(diag / 40.0).max(1e-9);
    if max_elements > 0 {
        // Keep medium level around <= 20% of max_elements (and <= ~2,500 tets for responsive auto-GCI)
        let med_budget = (max_elements as f64 * 0.20).clamp(64.0, 2_500.0);
        let min_h = (6.5 * surface.volume_m3 / med_budget).cbrt();
        h = h.max(min_h);
    }
    h
}
