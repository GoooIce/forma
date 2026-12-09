//! Systematic 3-level Roache / Celik (2008) **Grid Convergence Index (`GCI`)**
//! Richardson-extrapolation math kernel shared across Forma CAE addons.
//!
//! References:
//! - Roache, P. J. (1994), "Perspective: A Method for Uniform Reporting of Grid
//!   Refinement Studies", *ASME J. Fluids Eng.*, 116(3), 405–413.
//! - Celik, I. B. et al. (2008), "Procedure for Estimation and Reporting of
//!   Uncertainty Due to Discretization in CFD Applications", *ASME J. Fluids Eng.*,
//!   130(7), 078001.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Three-grid Roache safety factor (`F_s = 1.25`).
pub const ROACHE_SAFETY_FACTOR: f64 = 1.25;

/// Minimum allowed linear refinement ratio `r` (`r_21 = h_2 / h_1` and `r_32 = h_3 / h_2`).
pub const MIN_GCI_REFINEMENT_RATIO: f64 = 1.15;

/// Lower clamp bound for apparent order of accuracy `p`.
const ORDER_MIN: f64 = 0.5;
/// Upper clamp bound for apparent order of accuracy `p`.
const ORDER_MAX: f64 = 4.0;
/// Maximum iterations for generalized non-integer ratio apparent-order solve.
const MAX_ORDER_ITERS: usize = 80;

/// Convergence classification for a 3-level Roache `Grid Convergence Index (GCI)` check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GciStatus {
    /// Monotonic convergence with fine-grid `GCI_fine <= target_gci_pct`.
    Converged,
    /// Sign-changing solution differences (`eps_32 / eps_21 < 0`).
    Oscillatory,
    /// Monotonic divergence or fine-grid `GCI_fine > target_gci_pct`.
    NeedsRefinement,
}

impl GciStatus {
    /// Canonical `snake_case` wire string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::Oscillatory => "oscillatory",
            Self::NeedsRefinement => "needs_refinement",
        }
    }

    /// Compact uppercase diagnostic tag.
    pub fn as_tag(self) -> &'static str {
        match self {
            Self::Converged => "CONVERGED",
            Self::Oscillatory => "OSCILLATORY",
            Self::NeedsRefinement => "NEEDS_REFINEMENT",
        }
    }
}

impl fmt::Display for GciStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Roache / Celik (2008) 3-level Grid Convergence Index diagnostics for a single metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GciMetric {
    /// Metric identifier (`"delta_p_pa"`, `"max_disp_m"`, `"p99_vm_pa"`, etc.).
    pub name: String,
    /// Display unit (`"Pa"`, `"m/s"`, `"mm"`, `"MPa"`, `"K"`, or `""`).
    pub unit: String,
    /// Metric values ordered `[coarse, medium, fine]` (`[phi_3, phi_2, phi_1]`).
    pub values: [f64; 3],
    /// Representative linear grid spacings ordered `[coarse, medium, fine]` (`[h_3, h_2, h_1]`) in metres.
    pub grid_spacings: [f64; 3],
    /// Effective fine-to-medium refinement ratio `r_21 = h_2 / h_1`.
    pub r_21: f64,
    /// Effective medium-to-coarse refinement ratio `r_32 = h_3 / h_2`.
    pub r_32: f64,
    /// Observed / apparent order of accuracy `p` (clamped safely to `[0.5, 4.0]`).
    pub apparent_order: f64,
    /// Richardson-extrapolated continuum estimate `phi_ext_21`.
    pub phi_ext: f64,
    /// Approximate relative error `|e_a21| = |(phi_1 - phi_2) / phi_1|` in percent.
    pub approx_rel_error_pct: f64,
    /// Extrapolated relative error `|e_ext21| = |(phi_ext - phi_1) / phi_ext|` in percent.
    pub ext_rel_error_pct: f64,
    /// Fine-grid convergence index `GCI_fine = GCI_21` in percent (`F_s = 1.25`).
    pub gci_fine_pct: f64,
    /// Coarse-grid convergence index `GCI_coarse = GCI_32` in percent (`F_s = 1.25`).
    pub gci_coarse_pct: f64,
    /// Asymptotic range ratio `GCI_32 / (r_21^p * GCI_21)` (~`1.0` inside asymptotic range).
    pub asymptotic_ratio: f64,
    /// Target fine-grid GCI threshold in percent.
    pub target_gci_pct: f64,
    /// Classification for this metric.
    pub status: GciStatus,
}

/// Compute Roache / Celik (2008) 3-level Grid Convergence Index (`GCI`) for three grid
/// spacings `h` and corresponding solution values `phi`.
///
/// Follows Celik (2008) indexing `[h_1, h_2, h_3]` (`h_1 < h_2 < h_3`, fine to coarse),
/// and automatically normalizes inputs passed in coarse-to-fine order by sorting ascending `h`.
/// Never produces `NaN` or `Inf` on degenerate, exact-constant, zero-valued, or oscillatory triples.
pub fn compute_roache_gci(h: [f64; 3], phi: [f64; 3], target_gci_pct: f64) -> GciMetric {
    compute_roache_gci_named("metric", "", h, phi, target_gci_pct)
}

/// Named variant of [`compute_roache_gci`] attaching canonical metric name and display unit.
pub fn compute_roache_gci_named(
    name: &str,
    unit: &str,
    h: [f64; 3],
    phi: [f64; 3],
    target_gci_pct: f64,
) -> GciMetric {
    let target = if target_gci_pct.is_finite() && target_gci_pct > 0.0 {
        target_gci_pct
    } else {
        5.0
    };

    if !h.iter().all(|v| v.is_finite() && *v > 0.0) || !phi.iter().all(|v| v.is_finite()) {
        return GciMetric {
            name: name.to_string(),
            unit: unit.to_string(),
            values: [0.0; 3],
            grid_spacings: [0.0; 3],
            r_21: 1.0,
            r_32: 1.0,
            apparent_order: ORDER_MIN,
            phi_ext: 0.0,
            approx_rel_error_pct: 100.0,
            ext_rel_error_pct: 100.0,
            gci_fine_pct: 100.0,
            gci_coarse_pct: 100.0,
            asymptotic_ratio: 0.0,
            target_gci_pct: target,
            status: GciStatus::NeedsRefinement,
        };
    }

    let mut pairs = [(h[0], phi[0]), (h[1], phi[1]), (h[2], phi[2])];
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let (h1, phi1) = pairs[0];
    let (h2, phi2) = pairs[1];
    let (h3, phi3) = pairs[2];

    let r21 = h2 / h1;
    let r32 = h3 / h2;
    let values_cmf = [phi3, phi2, phi1];
    let spacings_cmf = [h3, h2, h1];

    if r21 <= 1.0 + 1e-12 || r32 <= 1.0 + 1e-12 {
        return GciMetric {
            name: name.to_string(),
            unit: unit.to_string(),
            values: values_cmf,
            grid_spacings: spacings_cmf,
            r_21: r21.max(1.0),
            r_32: r32.max(1.0),
            apparent_order: ORDER_MIN,
            phi_ext: phi1,
            approx_rel_error_pct: 100.0,
            ext_rel_error_pct: 100.0,
            gci_fine_pct: 100.0,
            gci_coarse_pct: 100.0,
            asymptotic_ratio: 0.0,
            target_gci_pct: target,
            status: GciStatus::NeedsRefinement,
        };
    }

    let eps21 = phi2 - phi1;
    let eps32 = phi3 - phi2;
    let scale_max = phi1.abs().max(phi2.abs()).max(phi3.abs());
    let zero_tol = 1e-12 * scale_max.max(1e-30);
    let rel_denom = |v: f64| -> f64 {
        let s = scale_max.max(1e-30);
        if v.abs() > 1e-15 * s {
            v.abs()
        } else {
            s
        }
    };

    if eps21.abs() <= zero_tol {
        let p = 2.0_f64;
        let ea32 = if eps32.abs() <= zero_tol {
            0.0
        } else {
            eps32.abs() / rel_denom(phi2)
        };
        let r32_p = r32.powf(p);
        let gci_coarse_pct = if ea32 == 0.0 {
            0.0
        } else {
            ROACHE_SAFETY_FACTOR * ea32 / (r32_p - 1.0) * 100.0
        };
        return GciMetric {
            name: name.to_string(),
            unit: unit.to_string(),
            values: values_cmf,
            grid_spacings: spacings_cmf,
            r_21: r21,
            r_32: r32,
            apparent_order: p,
            phi_ext: phi1,
            approx_rel_error_pct: 0.0,
            ext_rel_error_pct: 0.0,
            gci_fine_pct: 0.0,
            gci_coarse_pct,
            asymptotic_ratio: 1.0,
            target_gci_pct: target,
            status: GciStatus::Converged,
        };
    }

    let (p, oscillatory, monotonic_diverging) = if eps32.abs() <= zero_tol {
        (ORDER_MIN, false, true)
    } else {
        let ratio = eps32 / eps21;
        if ratio < 0.0 {
            let p_osc = solve_oscillatory_order(ratio.abs(), r21, r32);
            (p_osc, true, false)
        } else {
            let div_threshold = r32.ln() / r21.ln();
            if ratio <= div_threshold {
                (ORDER_MIN, false, true)
            } else {
                let p_mono = solve_monotonic_order(ratio, r21, r32);
                (p_mono, false, false)
            }
        }
    };

    let r21_p = r21.powf(p);
    let r32_p = r32.powf(p);
    let denom_21 = (r21_p - 1.0).max(1e-12);
    let denom_32 = (r32_p - 1.0).max(1e-12);

    let phi_ext = (r21_p * phi1 - phi2) / denom_21;
    let ea21 = eps21.abs() / rel_denom(phi1);
    let ea32 = eps32.abs() / rel_denom(phi2);
    let e_ext21 = (phi_ext - phi1).abs() / rel_denom(phi_ext);

    let gci_fine_pct = ROACHE_SAFETY_FACTOR * ea21 / denom_21 * 100.0;
    let gci_coarse_pct = ROACHE_SAFETY_FACTOR * ea32 / denom_32 * 100.0;
    let asymptotic_ratio = if gci_fine_pct > 1e-15 {
        gci_coarse_pct / (r21_p * gci_fine_pct)
    } else if gci_coarse_pct <= 1e-15 {
        1.0
    } else {
        0.0
    };

    let status = if oscillatory {
        GciStatus::Oscillatory
    } else if monotonic_diverging || gci_fine_pct > target {
        GciStatus::NeedsRefinement
    } else {
        GciStatus::Converged
    };

    GciMetric {
        name: name.to_string(),
        unit: unit.to_string(),
        values: values_cmf,
        grid_spacings: spacings_cmf,
        r_21: r21,
        r_32: r32,
        apparent_order: p,
        phi_ext,
        approx_rel_error_pct: ea21 * 100.0,
        ext_rel_error_pct: e_ext21 * 100.0,
        gci_fine_pct,
        gci_coarse_pct,
        asymptotic_ratio,
        target_gci_pct: target,
        status,
    }
}

/// Solve Celik (2008) apparent order `p` for monotonic convergence (`s = +1`).
fn solve_monotonic_order(ratio: f64, r21: f64, r32: f64) -> f64 {
    let ln_ratio = ratio.ln();
    let eval = |p: f64| -> f64 {
        let a = r21.powf(p);
        let b = r32.powf(p);
        p * r21.ln() + (b - 1.0).ln() - (a - 1.0).ln() - ln_ratio
    };

    if eval(ORDER_MIN) >= 0.0 {
        return ORDER_MIN;
    }
    if eval(ORDER_MAX) <= 0.0 {
        return ORDER_MAX;
    }

    let mut lo = ORDER_MIN;
    let mut hi = ORDER_MAX;
    for _ in 0..MAX_ORDER_ITERS {
        let mid = 0.5 * (lo + hi);
        let f_mid = eval(mid);
        if f_mid.abs() < 1e-13 || (hi - lo) < 1e-12 {
            return mid;
        }
        if f_mid < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Solve Celik (2008) apparent order `p` for oscillatory triples (`s = -1`).
fn solve_oscillatory_order(abs_ratio: f64, r21: f64, r32: f64) -> f64 {
    let ln_abs_ratio = abs_ratio.ln();
    let inv_ln_r21 = 1.0 / r21.ln();
    let mut p = (ln_abs_ratio.abs() * inv_ln_r21).clamp(ORDER_MIN, ORDER_MAX);
    for _ in 0..MAX_ORDER_ITERS {
        let q = ((r21.powf(p) + 1.0) / (r32.powf(p) + 1.0)).ln();
        let p_raw = ((ln_abs_ratio + q).abs() * inv_ln_r21).clamp(ORDER_MIN, ORDER_MAX);
        let p_next = 0.5 * p + 0.5 * p_raw;
        if (p_next - p).abs() < 1e-12 {
            return p_next;
        }
        p = p_next;
    }
    p
}

/// Aggregate per-metric [`GciStatus`] outcomes into an overall status
/// (`NeedsRefinement` > `Oscillatory` > `Converged`).
pub fn aggregate_status(metrics: &[GciMetric]) -> GciStatus {
    if metrics
        .iter()
        .any(|m| m.status == GciStatus::NeedsRefinement)
    {
        GciStatus::NeedsRefinement
    } else if metrics.iter().any(|m| m.status == GciStatus::Oscillatory) {
        GciStatus::Oscillatory
    } else {
        GciStatus::Converged
    }
}
