//! Systematic 3-level Roache / Celik (2008) **Grid Convergence Index (`GCI`)**
//! mesh-independence verification for `forma-cfd`.
//!
//! Reference:
//! - Roache, P. J. (1994), "Perspective: A Method for Uniform Reporting of Grid
//!   Refinement Studies", *ASME J. Fluids Eng.*, 116(3), 405–413.
//! - Celik, I. B. et al. (2008), "Procedure for Estimation and Reporting of
//!   Uncertainty Due to Discretization in CFD Applications", *ASME J. Fluids Eng.*,
//!   130(7), 078001.

use crate::case_spec::{CaseSpec, GciConfig, MeshConfig, MeshStrategy, PatchKind};
use crate::error::{CfdError, Result};
use crate::mesher::{
    detect_canonical_box, detect_canonical_pipe, generate_volume_mesh, CanonicalBox, CanonicalPipe,
    MeshOutcome, MesherKind,
};
use crate::patches::{bind_case_geometry, BoundGeometry};
use crate::physics_hook::{CompiledHookSet, HookVariant};
use crate::post::{fmt_compact_num, RunSummary};
use crate::solver::solve_screening;
pub use forma_cae::gci::{
    compute_roache_gci, compute_roache_gci_named, GciMetric, GciStatus, MIN_GCI_REFINEMENT_RATIO,
    ROACHE_SAFETY_FACTOR,
};
use forma_cae::gci::aggregate_status;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

/// Alias for internal effective ratio checks.
const MIN_EFFECTIVE_RATIO: f64 = MIN_GCI_REFINEMENT_RATIO;

/// Options controlling [`run_gci`].
#[derive(Debug, Clone, PartialEq)]
pub struct GciOptions {
    /// Base directory for resolving relative `geometry.script_file` / `geometry.stl_file`.
    pub base_dir: Option<PathBuf>,
    /// Override linear refinement ratio `r` (`>= 1.15`). Falls back to `spec.gci.refinement_ratio` or `1.5`.
    pub refinement_ratio: Option<f64>,
    /// Override target fine-grid GCI threshold in percent (`> 0.0`). Falls back to `spec.gci.target_gci_pct` or `5.0`.
    pub target_gci_pct: Option<f64>,
    /// Which `Physics Hook` variant to evaluate (`HookVariant::Baseline` by default).
    pub variant: HookVariant,
}

impl Default for GciOptions {
    fn default() -> Self {
        Self {
            base_dir: None,
            refinement_ratio: None,
            target_gci_pct: None,
            variant: HookVariant::Baseline,
        }
    }
}

/// Summary of one mesh refinement level (`coarse`, `medium`, or `fine`) inside [`GciReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GciLevelSummary {
    /// Level label (`"coarse"`, `"medium"`, or `"fine"`).
    pub label: String,
    /// Concrete mesher selected for this level.
    pub mesher_kind: MesherKind,
    /// Total cells `N_k` in the generated `Volume Mesh`.
    pub n_cells: usize,
    /// Total fluid volume `V_k` in cubic metres.
    pub total_volume_m3: f64,
    /// Representative linear grid spacing (`(V_k / N_k)^(1/3)` for 3D meshes,
    /// `(A_k / N_k)^(1/2)` for 2D slabs) in metres.
    pub grid_spacing_m: f64,
    /// Whether the `Screening Solver` reached `solver.residual_tolerance`.
    pub converged: bool,
    /// SIMPLE iterations executed.
    pub iterations: usize,
    /// Full solver summary for this mesh level.
    pub summary: RunSummary,
}

/// Complete structured report produced by [`run_gci`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GciReport {
    pub case_name: String,
    pub variant: HookVariant,
    pub status: GciStatus,
    pub requested_refinement_ratio: f64,
    pub target_gci_pct: f64,
    /// Effective fine-to-medium linear grid spacing ratio `r_21 = h_medium / h_fine`.
    pub r_21: f64,
    /// Effective medium-to-coarse linear grid spacing ratio `r_32 = h_coarse / h_medium`.
    pub r_32: f64,
    pub elapsed_ms: f64,
    /// Coarse, medium, and fine mesh level summaries (`[coarse, medium, fine]`).
    pub levels: [GciLevelSummary; 3],
    /// Per-metric GCI results (`delta_p_pa`, `max_velocity_m_s`, and `bulk_outlet_temp_k` if thermal active).
    pub metrics: Vec<GciMetric>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

impl GciReport {
    /// Coarse mesh level summary (`levels[0]`).
    pub fn coarse(&self) -> &GciLevelSummary {
        &self.levels[0]
    }

    /// Medium mesh level summary (`levels[1]`).
    pub fn medium(&self) -> &GciLevelSummary {
        &self.levels[1]
    }

    /// Fine mesh level summary (`levels[2]`).
    pub fn fine(&self) -> &GciLevelSummary {
        &self.levels[2]
    }

    /// Look up a metric result by canonical name (`"delta_p_pa"`, `"max_velocity_m_s"`, `"bulk_outlet_temp_k"`).
    pub fn metric(&self, name: &str) -> Option<&GciMetric> {
        self.metrics.iter().find(|m| m.name == name)
    }

    /// Largest `gci_fine_pct` across all evaluated metrics.
    pub fn max_gci_fine_pct(&self) -> f64 {
        self.metrics
            .iter()
            .map(|m| m.gci_fine_pct)
            .fold(0.0_f64, f64::max)
    }

    /// Emit a compact (~70-90 token) diagnostic summary for AI agents, CLI, and MCP.
    pub fn format_compact(&self) -> String {
        let mut out = String::with_capacity(280);
        let _ = write!(
            out,
            "GCI {} [{}] cells={}/{}/{} r={:.2}/{:.2} target={:.1}%",
            self.status.as_tag(),
            self.case_name,
            self.coarse().n_cells,
            self.medium().n_cells,
            self.fine().n_cells,
            self.r_32,
            self.r_21,
            self.target_gci_pct,
        );
        for m in &self.metrics {
            let _ = write!(
                out,
                "\n  {}: GCI={:.2}% p={:.2} ext={}{} AR={:.2} [{}]",
                short_metric_label(&m.name),
                m.gci_fine_pct,
                m.apparent_order,
                fmt_compact_num(m.phi_ext),
                m.unit,
                m.asymptotic_ratio,
                m.status.as_str(),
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
}

/// Run a 3-level Roache **Grid Convergence Index (`GCI`)** mesh-independence study on `spec`.
///
/// Generates three geometrically similar `Volume Mesh` levels (`coarse`, `medium`, `fine`),
/// solves each with the `Screening Solver`, and computes Roache / Celik (2008) apparent order `p`,
/// Richardson-extrapolated values `phi_ext`, `GCI_fine %`, `GCI_coarse %`, asymptotic range ratio,
/// and convergence status for `delta_p_pa`, `max_velocity_m_s`, and (when thermal is active)
/// `bulk_outlet_temp_k`.
pub fn run_gci(spec: &CaseSpec, opts: &GciOptions) -> Result<GciReport> {
    spec.validate()?;
    let bound = bind_case_geometry(spec, opts.base_dir.as_deref())?;
    let resolved = spec.resolve_for_geometry(&bound);
    let hooks = CompiledHookSet::compile(&resolved.hooks)?;
    run_gci_bound(&resolved, &bound, &hooks, opts)
}

/// Run a 3-level Roache GCI study reusing an already-bound geometry, resolved `CaseSpec`,
/// and compiled `CompiledHookSet` (avoids redundant geometry evaluation & hook compilation in [`crate::pipeline::run_case`]).
pub(crate) fn run_gci_bound(
    resolved: &CaseSpec,
    bound: &BoundGeometry,
    hooks: &CompiledHookSet,
    opts: &GciOptions,
) -> Result<GciReport> {
    let t0 = Instant::now();

    let default_cfg = GciConfig::default();
    let cfg_ref = resolved.gci.as_ref().unwrap_or(&default_cfg);
    let requested_ratio = opts.refinement_ratio.unwrap_or(cfg_ref.refinement_ratio);
    let target_gci_pct = opts.target_gci_pct.unwrap_or(cfg_ref.target_gci_pct);

    if !requested_ratio.is_finite() || requested_ratio < MIN_EFFECTIVE_RATIO {
        return Err(CfdError::InvalidCaseSpec(format!(
            "GCI refinement_ratio must be finite and >= {MIN_EFFECTIVE_RATIO}, got {requested_ratio} (hint: recommended 1.3-1.5)"
        )));
    }
    if !target_gci_pct.is_finite() || target_gci_pct <= 0.0 {
        return Err(CfdError::InvalidCaseSpec(format!(
            "GCI target_gci_pct must be finite and > 0, got {target_gci_pct}"
        )));
    }

    let planned = plan_mesh_levels(bound, &resolved.mesh, requested_ratio)?;

    const LEVEL_LABELS: [&str; 3] = ["coarse", "medium", "fine"];
    let mut level_summaries: Vec<GciLevelSummary> = Vec::with_capacity(3);
    let mut warnings: Vec<String> = Vec::new();

    for (idx, mesh_cfg) in planned.configs.into_iter().enumerate() {
        let label = LEVEL_LABELS[idx];
        let outcome = generate_volume_mesh(bound, &mesh_cfg)?;
        let (mesh, mesher_kind) = match outcome {
            MeshOutcome::Ready {
                mesh, mesher_kind, ..
            } => (mesh, mesher_kind),
            MeshOutcome::Fallback { reason, .. } => {
                return Err(CfdError::MeshTopology(format!(
                    "GCI level '{label}' failed mesh quality gate: {reason}"
                )));
            }
        };

        let mut level_spec = resolved.clone();
        level_spec.mesh = mesh_cfg;
        let out = solve_screening(&level_spec, &mesh, hooks, opts.variant)?;

        let total_volume_m3: f64 = mesh.cell_volumes.iter().copied().sum();
        if !total_volume_m3.is_finite() || total_volume_m3 <= 0.0 || mesh.n_cells == 0 {
            return Err(CfdError::MeshTopology(format!(
                "GCI level '{label}' produced invalid volume ({total_volume_m3}) or 0 cells"
            )));
        }
        let active_measure = total_volume_m3 / planned.slab_extent_product_m;
        let grid_spacing_m = match planned.refined_dims {
            2 => (active_measure / (mesh.n_cells as f64)).sqrt(),
            3 => (total_volume_m3 / (mesh.n_cells as f64)).cbrt(),
            d => (active_measure / (mesh.n_cells as f64)).powf(1.0 / (d.max(1) as f64)),
        };

        if !out.summary.converged {
            warnings.push(format!(
                "level '{label}' did not reach residual tolerance (c={:.2e}, u={:.2e})",
                out.summary.final_continuity_residual, out.summary.final_momentum_residual
            ));
        }

        level_summaries.push(GciLevelSummary {
            label: label.to_string(),
            mesher_kind,
            n_cells: mesh.n_cells,
            total_volume_m3,
            grid_spacing_m,
            converged: out.summary.converged,
            iterations: out.summary.iterations,
            summary: out.summary,
        });
    }

    let levels: [GciLevelSummary; 3] = level_summaries.try_into().map_err(|_| {
        CfdError::PostProcess("internal error: expected exactly 3 GCI mesh levels".into())
    })?;

    let n_coarse = levels[0].n_cells;
    let n_med = levels[1].n_cells;
    let n_fine = levels[2].n_cells;
    if !(n_coarse < n_med && n_med < n_fine) {
        return Err(CfdError::MeshTopology(format!(
            "GCI requires strictly increasing cell counts coarse < medium < fine, got {n_coarse}/{n_med}/{n_fine}"
        )));
    }

    let h_coarse = levels[0].grid_spacing_m;
    let h_med = levels[1].grid_spacing_m;
    let h_fine = levels[2].grid_spacing_m;
    let r_21 = h_med / h_fine;
    let r_32 = h_coarse / h_med;

    if r_21 < MIN_EFFECTIVE_RATIO || r_32 < MIN_EFFECTIVE_RATIO {
        return Err(CfdError::MeshTopology(format!(
            "GCI effective grid spacing ratios must be >= {MIN_EFFECTIVE_RATIO}, got r_32={r_32:.3}, r_21={r_21:.3} (cells {n_coarse}/{n_med}/{n_fine})"
        )));
    }

    // Celik (2008) fine -> medium -> coarse ordering for compute_roache_gci_named.
    let h_fmc = [h_fine, h_med, h_coarse];
    let has_inlet_outlet = resolved.patches.iter().any(|p| p.kind == PatchKind::Inlet)
        && resolved.patches.iter().any(|p| p.kind == PatchKind::Outlet);

    let mut metrics = Vec::with_capacity(3);
    if has_inlet_outlet {
        metrics.push(compute_roache_gci_named(
            "delta_p_pa",
            "Pa",
            h_fmc,
            [
                levels[2].summary.pressure_drop_pa,
                levels[1].summary.pressure_drop_pa,
                levels[0].summary.pressure_drop_pa,
            ],
            target_gci_pct,
        ));
    }
    metrics.push(compute_roache_gci_named(
        "max_velocity_m_s",
        "m/s",
        h_fmc,
        [
            levels[2].summary.max_velocity_m_s,
            levels[1].summary.max_velocity_m_s,
            levels[0].summary.max_velocity_m_s,
        ],
        target_gci_pct,
    ));

    if resolved.thermal_active() {
        if let (Some(t_f), Some(t_m), Some(t_c)) = (
            levels[2].summary.bulk_outlet_temp_k,
            levels[1].summary.bulk_outlet_temp_k,
            levels[0].summary.bulk_outlet_temp_k,
        ) {
            metrics.push(compute_roache_gci_named(
                "bulk_outlet_temp_k",
                "K",
                h_fmc,
                [t_f, t_m, t_c],
                target_gci_pct,
            ));
        }
    }

    let mut overall_status = aggregate_status(&metrics);
    if overall_status == GciStatus::Converged && levels.iter().any(|l| !l.converged) {
        overall_status = GciStatus::NeedsRefinement;
    }

    Ok(GciReport {
        case_name: resolved.name.clone(),
        variant: opts.variant,
        status: overall_status,
        requested_refinement_ratio: requested_ratio,
        target_gci_pct,
        r_21,
        r_32,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        levels,
        metrics,
        warnings,
    })
}

// ============================================================================
// 3-level geometrically similar Volume Mesh level planning
// ============================================================================

struct PlannedGciLevels {
    configs: [MeshConfig; 3],
    /// Number of refined spatial dimensions (`2` for 2D slabs where one duct axis has 1 cell,
    /// `3` for full 3D meshes; `1` if two duct axes have 1 cell).
    refined_dims: usize,
    /// Product of extents along any unrefined 1-cell slab axes (`1.0` for 3D meshes).
    slab_extent_product_m: f64,
}

fn plan_mesh_levels(
    bound: &BoundGeometry,
    base_cfg: &MeshConfig,
    r: f64,
) -> Result<PlannedGciLevels> {
    match base_cfg.strategy {
        MeshStrategy::Structured => {
            if let Some(cbox) = detect_canonical_box(bound) {
                plan_duct_levels(cbox, base_cfg, r)
            } else if let Some(pipe) = detect_canonical_pipe(bound) {
                Ok(PlannedGciLevels {
                    configs: plan_pipe_levels(pipe, base_cfg, r)?,
                    refined_dims: 3,
                    slab_extent_product_m: 1.0,
                })
            } else {
                Err(CfdError::MeshTopology(
                    "structured meshing requested for GCI, but geometry is neither a canonical box duct nor circular pipe".into(),
                ))
            }
        }
        MeshStrategy::Tet => Ok(PlannedGciLevels {
            configs: plan_tet_levels(bound, base_cfg, r)?,
            refined_dims: 3,
            slab_extent_product_m: 1.0,
        }),
        MeshStrategy::Auto => {
            if let Some(cbox) = detect_canonical_box(bound) {
                plan_duct_levels(cbox, base_cfg, r)
            } else if let Some(pipe) = detect_canonical_pipe(bound) {
                Ok(PlannedGciLevels {
                    configs: plan_pipe_levels(pipe, base_cfg, r)?,
                    refined_dims: 3,
                    slab_extent_product_m: 1.0,
                })
            } else {
                Ok(PlannedGciLevels {
                    configs: plan_tet_levels(bound, base_cfg, r)?,
                    refined_dims: 3,
                    slab_extent_product_m: 1.0,
                })
            }
        }
    }
}

fn duct_cells(d: [usize; 3]) -> usize {
    d[0].saturating_mul(d[1]).saturating_mul(d[2])
}

fn eff_ratio(n_lo: usize, n_hi: usize, dims: usize) -> f64 {
    if n_lo == 0 || n_hi <= n_lo {
        return 1.0;
    }
    ((n_hi as f64) / (n_lo as f64)).powf(1.0 / (dims.max(1) as f64))
}

fn scale_div_preserve_parity(base: usize, factor: f64, min_val: usize) -> usize {
    if base <= 1 {
        return 1;
    }
    let target = (base as f64) * factor;
    let raw = target.round().max(min_val as f64) as usize;
    if base < 4 || raw % 2 == base % 2 {
        return raw.max(min_val);
    }
    let lo = raw.saturating_sub(1);
    let hi = raw + 1;
    if lo < min_val {
        return hi;
    }
    let d_lo = (target - lo as f64).abs();
    let d_hi = (hi as f64 - target).abs();
    if (d_lo - d_hi).abs() < 1e-9 {
        if factor >= 1.0 {
            hi
        } else {
            lo
        }
    } else if d_lo < d_hi {
        lo
    } else {
        hi
    }
}

fn scale_duct_divs(base: [usize; 3], factor: f64, min_non_slab: usize) -> [usize; 3] {
    [
        scale_div_preserve_parity(base[0], factor, min_non_slab),
        scale_div_preserve_parity(base[1], factor, min_non_slab),
        scale_div_preserve_parity(base[2], factor, min_non_slab),
    ]
}

fn plan_duct_levels(
    cbox: CanonicalBox,
    base_cfg: &MeshConfig,
    r: f64,
) -> Result<PlannedGciLevels> {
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
        let h = (min_dim / 6.0).max(1e-9);
        let mut divs = [
            (size[0] / h).round().max(1.0) as usize,
            (size[1] / h).round().max(1.0) as usize,
            (size[2] / h).round().max(1.0) as usize,
        ];
        let total = duct_cells(divs);
        if total > base_cfg.max_cells && base_cfg.max_cells > 0 {
            let f = ((base_cfg.max_cells as f64) / (total as f64)).cbrt() * 0.95;
            for d in &mut divs {
                *d = ((*d as f64) * f).floor().max(1.0) as usize;
            }
        }
        divs
    };

    let refined_dims = (0..3).filter(|&i| base[i] >= 2).count().max(1);
    let mut slab_extent_product_m = 1.0_f64;
    for i in 0..3 {
        if base[i] <= 1 {
            slab_extent_product_m *= size[i].max(1e-30);
        }
    }

    // Start centered on base: [base/r, base, base*r].
    let mut coarse = scale_duct_divs(base, 1.0 / r, 2);
    let mut med = base;
    let mut fine = scale_duct_divs(base, r, 2);

    // If coarse drops any active axis below 4 cells, shift upward to [base, base*r, base*r^2]
    // when that fits within max_cells.
    let coarse_too_small = (0..3).any(|i| base[i] >= 2 && coarse[i] < 4);
    if coarse_too_small {
        let up_med = scale_duct_divs(base, r, 2);
        let up_fine = scale_duct_divs(base, r * r, 2);
        if duct_cells(up_fine) <= base_cfg.max_cells {
            coarse = base;
            med = up_med;
            fine = up_fine;
        }
    }

    // Honor max_cells: try shifting downward to [base/r^2, base/r, base], else scale proportionally.
    if duct_cells(fine) > base_cfg.max_cells {
        let down_coarse = scale_duct_divs(base, 1.0 / (r * r), 2);
        let down_med = scale_duct_divs(base, 1.0 / r, 2);
        if duct_cells(base) <= base_cfg.max_cells
            && eff_ratio(duct_cells(down_coarse), duct_cells(down_med), refined_dims)
                >= MIN_EFFECTIVE_RATIO
            && eff_ratio(duct_cells(down_med), duct_cells(base), refined_dims)
                >= MIN_EFFECTIVE_RATIO
        {
            coarse = down_coarse;
            med = down_med;
            fine = base;
        } else {
            let shrink = ((base_cfg.max_cells as f64) / (duct_cells(fine) as f64))
                .powf(1.0 / (refined_dims as f64))
                * 0.96;
            fine = scale_duct_divs(fine, shrink, 2);
            while duct_cells(fine) > base_cfg.max_cells {
                let Some(max_axis) = (0..3).filter(|&i| fine[i] > 2).max_by_key(|&i| fine[i])
                else {
                    break;
                };
                fine[max_axis] -= 1;
            }
            med = scale_duct_divs(fine, 1.0 / r, 2);
            coarse = scale_duct_divs(fine, 1.0 / (r * r), 2);
        }
    }

    // Ensure strict effective ratio >= MIN_EFFECTIVE_RATIO after integer rounding while preserving parity.
    let mut bump_guard = 0usize;
    while eff_ratio(duct_cells(coarse), duct_cells(med), refined_dims) < MIN_EFFECTIVE_RATIO
        && bump_guard < 32
    {
        bump_guard += 1;
        for i in 0..3 {
            if base[i] >= 2 {
                med[i] += if base[i] >= 4 { 2 } else { 1 };
            }
        }
    }
    bump_guard = 0;
    while eff_ratio(duct_cells(med), duct_cells(fine), refined_dims) < MIN_EFFECTIVE_RATIO
        && bump_guard < 32
    {
        bump_guard += 1;
        let mut candidate = fine;
        for i in 0..3 {
            if base[i] >= 2 {
                candidate[i] += if base[i] >= 4 { 2 } else { 1 };
            }
        }
        if duct_cells(candidate) <= base_cfg.max_cells {
            fine = candidate;
        } else {
            break;
        }
    }

    let n0 = duct_cells(coarse);
    let n1 = duct_cells(med);
    let n2 = duct_cells(fine);
    if !(n0 < n1 && n1 < n2)
        || n2 > base_cfg.max_cells
        || eff_ratio(n0, n1, refined_dims) < MIN_EFFECTIVE_RATIO
        || eff_ratio(n1, n2, refined_dims) < MIN_EFFECTIVE_RATIO
    {
        return Err(CfdError::InvalidCaseSpec(format!(
            "unable to construct 3 structured duct GCI levels within max_cells={} (got {coarse:?} -> {med:?} -> {fine:?}); increase mesh.max_cells or adjust divisions",
            base_cfg.max_cells
        )));
    }

    let make_cfg = |divs: [usize; 3]| -> MeshConfig {
        let mut c = base_cfg.clone();
        c.divisions = Some(divs);
        c.target_edge_length = None;
        c
    };

    Ok(PlannedGciLevels {
        configs: [make_cfg(coarse), make_cfg(med), make_cfg(fine)],
        refined_dims,
        slab_extent_product_m,
    })
}

fn pipe_cells(d: (usize, usize, usize)) -> usize {
    let (n_c, n_r, n_a) = d;
    n_c.saturating_mul(n_c)
        .saturating_add(4usize.saturating_mul(n_c).saturating_mul(n_r))
        .saturating_mul(n_a)
}

fn scale_pipe_divs(base: (usize, usize, usize), factor: f64) -> (usize, usize, usize) {
    // Preserve even/odd parity of core O-grid block n_c so centerline sampling stays
    // topologically self-similar across coarse, medium, and fine meshes.
    let n_c = scale_div_preserve_parity(base.0, factor, 2);
    let n_r = ((base.1 as f64) * factor).round().max(1.0) as usize;
    let n_a = ((base.2 as f64) * factor).round().max(2.0) as usize;
    (n_c, n_r, n_a)
}

fn plan_pipe_levels(
    pipe: CanonicalPipe,
    base_cfg: &MeshConfig,
    r: f64,
) -> Result<[MeshConfig; 3]> {
    let n_c = if let Some(nc_tot) = base_cfg.circumferential_divisions {
        (nc_tot / 4).max(2)
    } else if let Some(h) = base_cfg.target_edge_length {
        let circ_segs = (TAU * pipe.radius / h).round().max(16.0) as usize;
        (circ_segs / 4).max(4)
    } else {
        6
    };
    let n_r = if let Some(nr) = base_cfg.radial_divisions {
        nr.max(1)
    } else if let Some(h) = base_cfg.target_edge_length {
        ((0.5 * pipe.radius) / h).round().max(2.0) as usize
    } else {
        4
    };
    let n_a = if let Some(na) = base_cfg.axial_divisions {
        na.max(1)
    } else if let Some(h) = base_cfg.target_edge_length {
        (pipe.length / h).round().max(1.0) as usize
    } else {
        ((pipe.length / (2.0 * pipe.radius)).round() as usize).clamp(8, 40)
    };
    let base = (n_c, n_r, n_a);

    // Start centered on base: [base/r, base, base*r].
    let mut coarse = scale_pipe_divs(base, 1.0 / r);
    let mut med = base;
    let mut fine = scale_pipe_divs(base, r);

    // Shift upward if coarse drops below reasonable O-grid resolution.
    if coarse.0 < 3 || coarse.1 < 2 || coarse.2 < 4 {
        let up_med = scale_pipe_divs(base, r);
        let up_fine = scale_pipe_divs(base, r * r);
        if pipe_cells(up_fine) <= base_cfg.max_cells {
            coarse = base;
            med = up_med;
            fine = up_fine;
        }
    }

    // Honor max_cells ceiling.
    if pipe_cells(fine) > base_cfg.max_cells {
        let down_coarse = scale_pipe_divs(base, 1.0 / (r * r));
        let down_med = scale_pipe_divs(base, 1.0 / r);
        if pipe_cells(base) <= base_cfg.max_cells
            && eff_ratio(pipe_cells(down_coarse), pipe_cells(down_med), 3) >= MIN_EFFECTIVE_RATIO
            && eff_ratio(pipe_cells(down_med), pipe_cells(base), 3) >= MIN_EFFECTIVE_RATIO
        {
            coarse = down_coarse;
            med = down_med;
            fine = base;
        } else {
            let shrink = ((base_cfg.max_cells as f64) / (pipe_cells(fine) as f64)).cbrt() * 0.96;
            fine = scale_pipe_divs(fine, shrink);
            while pipe_cells(fine) > base_cfg.max_cells {
                if fine.2 > 4 {
                    fine.2 -= 1;
                } else if fine.0 > 3 {
                    fine.0 -= 1;
                } else if fine.1 > 2 {
                    fine.1 -= 1;
                } else {
                    break;
                }
            }
            med = scale_pipe_divs(fine, 1.0 / r);
            coarse = scale_pipe_divs(fine, 1.0 / (r * r));
        }
    }

    let nc_step = if base.0 >= 4 { 2 } else { 1 };
    let mut bump_guard = 0usize;
    while eff_ratio(pipe_cells(coarse), pipe_cells(med), 3) < MIN_EFFECTIVE_RATIO
        && bump_guard < 24
    {
        bump_guard += 1;
        med = (med.0 + nc_step, med.1 + 1, med.2 + 1);
    }
    bump_guard = 0;
    while eff_ratio(pipe_cells(med), pipe_cells(fine), 3) < MIN_EFFECTIVE_RATIO && bump_guard < 24 {
        bump_guard += 1;
        let candidate = (fine.0 + nc_step, fine.1 + 1, fine.2 + 1);
        if pipe_cells(candidate) <= base_cfg.max_cells {
            fine = candidate;
        } else {
            break;
        }
    }

    let n0 = pipe_cells(coarse);
    let n1 = pipe_cells(med);
    let n2 = pipe_cells(fine);
    if !(n0 < n1 && n1 < n2)
        || n2 > base_cfg.max_cells
        || eff_ratio(n0, n1, 3) < MIN_EFFECTIVE_RATIO
        || eff_ratio(n1, n2, 3) < MIN_EFFECTIVE_RATIO
    {
        return Err(CfdError::InvalidCaseSpec(format!(
            "unable to construct 3 structured pipe GCI levels within max_cells={} (got {coarse:?} -> {med:?} -> {fine:?}); increase mesh.max_cells or adjust pipe divisions",
            base_cfg.max_cells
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

    Ok([make_cfg(coarse), make_cfg(med), make_cfg(fine)])
}

fn plan_tet_levels(
    bound: &BoundGeometry,
    base_cfg: &MeshConfig,
    r: f64,
) -> Result<[MeshConfig; 3]> {
    let bb = bound.mesh.aabb();
    let size = [
        bb.max.x - bb.min.x,
        bb.max.y - bb.min.y,
        bb.max.z - bb.min.z,
    ];
    let min_dim = size[0].min(size[1]).min(size[2]);

    let h_base = if let Some(h) = base_cfg.target_edge_length {
        h
    } else {
        let d_char = (6.0 * bound.volume_m3 / bound.total_surface_area_m2).min(min_dim);
        let mut h = (d_char / 2.2).max(min_dim / 6.0).max(1e-9);
        if base_cfg.max_cells > 0 {
            let target_cells = (base_cfg.max_cells as f64 * 0.35).max(64.0);
            let min_h_for_budget = (6.0 * bound.volume_m3 / target_cells).cbrt();
            h = h.max(min_h_for_budget);
        }
        h
    };

    let mut spacings = [h_base * r, h_base, h_base / r];

    // Ensure the finest tet spacing respects max_cells budget (~6.5 * V / h^3 estimate).
    if base_cfg.max_cells > 0 {
        let budget = (base_cfg.max_cells as f64 * 0.70).max(64.0);
        let min_h_fine = (6.5 * bound.volume_m3 / budget).cbrt();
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

    Ok([
        make_cfg(spacings[0]),
        make_cfg(spacings[1]),
        make_cfg(spacings[2]),
    ])
}

// ============================================================================
// Compact formatting helpers
// ============================================================================

fn short_metric_label(name: &str) -> &str {
    match name {
        "delta_p_pa" => "dP",
        "max_velocity_m_s" => "Umax",
        "bulk_outlet_temp_k" => "T_out",
        other => other,
    }
}
