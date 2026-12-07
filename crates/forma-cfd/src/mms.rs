//! Pure-Rust, zero-dependency Method of Manufactured Solutions (`MMS`) verification
//! toolkit and analytical Thermal Graetz Nusselt evaluators (ADR-0004).
//!
//! Inspired by `scirs2-integrate`'s clean `ExactSolution` abstraction without introducing
//! any external scientific crate dependencies:
//! - [`ExactScalarField`] represents an analytical scalar field `phi(x, y, z)` along with
//!   its exact gradient and Laplacian, from which steady thermal convection-diffusion
//!   (`q''' = rho * cp * (u . grad T) - k * laplacian T`) and viscous momentum
//!   (`S_u = rho * (u . grad u_i) - mu * laplacian u_i + dp/dx_i`) manufactured volumetric
//!   sources follow directly.
//! - [`SinCosThermalField`] and [`PolynomialField`] provide ready-to-use smooth analytical
//!   fields that also emit portable [`PhysicsHookSpec`](crate::case_spec::PhysicsHookSpec)
//!   expressions for zero-boilerplate injection into [`solve_screening`](crate::solver::solve_screening).
//! - [`compute_field_errors`] and [`observed_order`] compute volume-weighted `L1`/`L2`/`Linf`
//!   discretization error norms and observed spatial order of accuracy across refined grids.
//! - [`compute_nusselt_constant_flux`], [`compute_nusselt_constant_temp`], and
//!   [`compute_nusselt_lmtd`] evaluate fully developed internal-flow Nusselt numbers for
//!   Thermal Graetz validation.

use crate::vec3::dot3;
use crate::volume_mesh::VolumeMesh;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// Analytical fully developed laminar Nusselt number between parallel plates with
/// symmetric constant wall heat flux (`Nu = 140 / 17 = 8.2353`, `D_h = 2H`).
pub const NU_PARALLEL_PLATES_CONST_FLUX: f64 = 140.0 / 17.0;

/// Analytical fully developed laminar Nusselt number between parallel plates with
/// symmetric constant wall temperature (`Nu = 7.5407`, `D_h = 2H`).
pub const NU_PARALLEL_PLATES_CONST_TEMP: f64 = 7.5407;

/// Analytical fully developed laminar Nusselt number in a circular pipe with
/// constant wall heat flux (`Nu = 48 / 11 = 4.3636`, `D_h = D`).
pub const NU_CIRCULAR_PIPE_CONST_FLUX: f64 = 48.0 / 11.0;

/// Analytical fully developed laminar Nusselt number in a circular pipe with
/// constant wall temperature (`Nu = 3.6568`, `D_h = D`).
pub const NU_CIRCULAR_PIPE_CONST_TEMP: f64 = 3.6568;

/// Analytical scalar field with exact first and second spatial derivatives for
/// Method of Manufactured Solutions (`MMS`) code verification.
pub trait ExactScalarField {
    /// Exact scalar value `phi(x, y, z)`.
    fn value(&self, p: [f64; 3]) -> f64;

    /// Exact spatial gradient `[dphi/dx, dphi/dy, dphi/dz]` at `p`.
    fn grad(&self, p: [f64; 3]) -> [f64; 3];

    /// Exact scalar Laplacian `d^2 phi/dx^2 + d^2 phi/dy^2 + d^2 phi/dz^2` at `p`.
    fn laplacian(&self, p: [f64; 3]) -> f64;

    /// Derived steady thermal convection-diffusion volumetric heat source (`W/m^3`):
    /// `q'''(p) = rho * cp * (u . grad T) - k * laplacian T`.
    fn thermal_source(
        &self,
        p: [f64; 3],
        velocity: [f64; 3],
        rho: f64,
        cp: f64,
        k: f64,
    ) -> f64 {
        rho * cp * dot3(velocity, self.grad(p)) - k * self.laplacian(p)
    }

    /// Derived steady incompressible viscous momentum source (`N/m^3`) for a velocity component:
    /// `S_i(p) = rho * (u . grad u_i) - mu * laplacian u_i + grad_p_comp`.
    fn viscous_momentum_source(
        &self,
        p: [f64; 3],
        velocity: [f64; 3],
        rho: f64,
        mu: f64,
        grad_p_comp: f64,
    ) -> f64 {
        rho * dot3(velocity, self.grad(p)) - mu * self.laplacian(p) + grad_p_comp
    }
}

/// Smooth separable trigonometric manufactured scalar field:
///
/// `phi(x, y, z) = base + amplitude * sin(wx * x + px) * cos(wy * y + py) * cos(wz * z + pz)`
///
/// Setting `omega[k] = 0.0` and `phase[k] = 0.0` makes the field invariant along axis `k`
/// (`cos(0) = 1`), and setting `phase[0] = pi / 2` turns the X factor into `cos(wx * x)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SinCosThermalField {
    pub base: f64,
    pub amplitude: f64,
    pub omega: [f64; 3],
    pub phase: [f64; 3],
}

impl SinCosThermalField {
    /// Construct a new smooth trigonometric manufactured field.
    pub fn new(base: f64, amplitude: f64, omega: [f64; 3], phase: [f64; 3]) -> Self {
        Self {
            base,
            amplitude,
            omega,
            phase,
        }
    }

    /// Emit a portable `Physics Hook` expression for `value(x, y, z)`.
    pub fn value_expr(&self) -> String {
        let sx = trig_factor("sin", "x", self.omega[0], self.phase[0]);
        let cy = trig_factor("cos", "y", self.omega[1], self.phase[1]);
        let cz = trig_factor("cos", "z", self.omega[2], self.phase[2]);
        let prod = join_product(&[sx, cy, cz]);
        if self.base == 0.0 {
            format!("({:.17e}) * ({prod})", self.amplitude)
        } else {
            format!("({:.17e}) + ({:.17e}) * ({prod})", self.base, self.amplitude)
        }
    }

    /// Emit a portable `Physics Hook` expression for the derived steady thermal source
    /// `q''' = rho * cp * (u . grad T) - k * laplacian T` under constant velocity `velocity`.
    pub fn thermal_source_expr(
        &self,
        velocity: [f64; 3],
        rho: f64,
        cp: f64,
        k: f64,
    ) -> String {
        self.advection_diffusion_source_expr(velocity, rho * cp, k, 0.0)
    }

    /// Emit a portable `Physics Hook` expression for the derived steady viscous momentum source
    /// `S_i = rho * (u . grad u_i) - mu * laplacian u_i + grad_p_comp`.
    pub fn viscous_momentum_source_expr(
        &self,
        velocity: [f64; 3],
        rho: f64,
        mu: f64,
        grad_p_comp: f64,
    ) -> String {
        self.advection_diffusion_source_expr(velocity, rho, mu, grad_p_comp)
    }

    fn advection_diffusion_source_expr(
        &self,
        velocity: [f64; 3],
        adv_coeff: f64,
        diff_coeff: f64,
        const_offset: f64,
    ) -> String {
        let sx = trig_factor("sin", "x", self.omega[0], self.phase[0]);
        let cx = trig_factor("cos", "x", self.omega[0], self.phase[0]);
        let sy = trig_factor("sin", "y", self.omega[1], self.phase[1]);
        let cy = trig_factor("cos", "y", self.omega[1], self.phase[1]);
        let sz = trig_factor("sin", "z", self.omega[2], self.phase[2]);
        let cz = trig_factor("cos", "z", self.omega[2], self.phase[2]);

        let mut terms: Vec<String> = Vec::new();

        // Advection terms: adv_coeff * (u * dphi/dx + v * dphi/dy + w * dphi/dz)
        let c_ax = adv_coeff * velocity[0] * self.amplitude * self.omega[0];
        if c_ax.abs() > 0.0 {
            let p = join_product(&[cx, cy.clone(), cz.clone()]);
            terms.push(format!("({c_ax:.17e}) * ({p})"));
        }
        let c_ay = -adv_coeff * velocity[1] * self.amplitude * self.omega[1];
        if c_ay.abs() > 0.0 {
            let p = join_product(&[sx.clone(), sy, cz.clone()]);
            terms.push(format!("({c_ay:.17e}) * ({p})"));
        }
        let c_az = -adv_coeff * velocity[2] * self.amplitude * self.omega[2];
        if c_az.abs() > 0.0 {
            let p = join_product(&[sx.clone(), cy.clone(), sz]);
            terms.push(format!("({c_az:.17e}) * ({p})"));
        }

        // Diffusion term: -diff_coeff * laplacian = +diff_coeff * A * (wx^2 + wy^2 + wz^2) * sx * cy * cz
        let w2 = self.omega[0] * self.omega[0]
            + self.omega[1] * self.omega[1]
            + self.omega[2] * self.omega[2];
        let c_diff = diff_coeff * self.amplitude * w2;
        if c_diff.abs() > 0.0 {
            let p = join_product(&[sx, cy, cz]);
            terms.push(format!("({c_diff:.17e}) * ({p})"));
        }

        if const_offset.abs() > 0.0 {
            terms.push(format!("({const_offset:.17e})"));
        }

        if terms.is_empty() {
            "0.0".to_string()
        } else {
            terms.join(" + ")
        }
    }
}

impl ExactScalarField for SinCosThermalField {
    fn value(&self, p: [f64; 3]) -> f64 {
        let ax = self.omega[0] * p[0] + self.phase[0];
        let ay = self.omega[1] * p[1] + self.phase[1];
        let az = self.omega[2] * p[2] + self.phase[2];
        self.base + self.amplitude * ax.sin() * ay.cos() * az.cos()
    }

    fn grad(&self, p: [f64; 3]) -> [f64; 3] {
        let ax = self.omega[0] * p[0] + self.phase[0];
        let ay = self.omega[1] * p[1] + self.phase[1];
        let az = self.omega[2] * p[2] + self.phase[2];
        let (sx, cx) = ax.sin_cos();
        let (sy, cy) = ay.sin_cos();
        let (sz, cz) = az.sin_cos();
        [
            self.amplitude * self.omega[0] * cx * cy * cz,
            -self.amplitude * self.omega[1] * sx * sy * cz,
            -self.amplitude * self.omega[2] * sx * cy * sz,
        ]
    }

    fn laplacian(&self, p: [f64; 3]) -> f64 {
        let w2 = self.omega[0] * self.omega[0]
            + self.omega[1] * self.omega[1]
            + self.omega[2] * self.omega[2];
        let ax = self.omega[0] * p[0] + self.phase[0];
        let ay = self.omega[1] * p[1] + self.phase[1];
        let az = self.omega[2] * p[2] + self.phase[2];
        -w2 * self.amplitude * ax.sin() * ay.cos() * az.cos()
    }
}

/// Smooth 3D cubic + bilinear polynomial manufactured scalar field:
///
/// `phi(x, y, z) = c0 + sum_k (linear[k]*p_k + quadratic[k]*p_k^2 + cubic[k]*p_k^3)`
/// `+ cross[0]*x*y + cross[1]*y*z + cross[2]*z*x`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct PolynomialField {
    pub c0: f64,
    pub linear: [f64; 3],
    pub quadratic: [f64; 3],
    pub cubic: [f64; 3],
    /// Cross-term coefficients `[c_xy, c_yz, c_zx]`.
    pub cross: [f64; 3],
}

impl PolynomialField {
    /// Emit a portable `Physics Hook` expression for `value(x, y, z)`.
    pub fn value_expr(&self) -> String {
        let vars = ["x", "y", "z"];
        let mut terms = Vec::new();
        if self.c0 != 0.0 {
            terms.push(format!("({:.17e})", self.c0));
        }
        for (k, &v) in vars.iter().enumerate() {
            if self.linear[k] != 0.0 {
                terms.push(format!("({:.17e}) * {v}", self.linear[k]));
            }
            if self.quadratic[k] != 0.0 {
                terms.push(format!("({:.17e}) * {v} * {v}", self.quadratic[k]));
            }
            if self.cubic[k] != 0.0 {
                terms.push(format!("({:.17e}) * {v} * {v} * {v}", self.cubic[k]));
            }
        }
        let pairs = [("x", "y"), ("y", "z"), ("z", "x")];
        for (k, &(a, b)) in pairs.iter().enumerate() {
            if self.cross[k] != 0.0 {
                terms.push(format!("({:.17e}) * {a} * {b}", self.cross[k]));
            }
        }
        if terms.is_empty() {
            "0.0".to_string()
        } else {
            terms.join(" + ")
        }
    }

    /// Emit a portable `Physics Hook` expression for the derived steady thermal source
    /// `q''' = rho * cp * (u . grad T) - k * laplacian T`.
    pub fn thermal_source_expr(
        &self,
        velocity: [f64; 3],
        rho: f64,
        cp: f64,
        k: f64,
    ) -> String {
        self.advection_diffusion_source_expr(velocity, rho * cp, k, 0.0)
    }

    /// Emit a portable `Physics Hook` expression for the derived steady viscous momentum source
    /// `S_i = rho * (u . grad u_i) - mu * laplacian u_i + grad_p_comp`.
    pub fn viscous_momentum_source_expr(
        &self,
        velocity: [f64; 3],
        rho: f64,
        mu: f64,
        grad_p_comp: f64,
    ) -> String {
        self.advection_diffusion_source_expr(velocity, rho, mu, grad_p_comp)
    }

    fn advection_diffusion_source_expr(
        &self,
        velocity: [f64; 3],
        adv_coeff: f64,
        diff_coeff: f64,
        const_offset: f64,
    ) -> String {
        // Combine constant, linear, and quadratic coefficients directly.
        let c0 = adv_coeff * dot3(velocity, self.linear)
            - 2.0 * diff_coeff * (self.quadratic[0] + self.quadratic[1] + self.quadratic[2])
            + const_offset;
        let lin = [
            adv_coeff
                * (2.0 * velocity[0] * self.quadratic[0]
                    + velocity[1] * self.cross[0]
                    + velocity[2] * self.cross[2])
                - 6.0 * diff_coeff * self.cubic[0],
            adv_coeff
                * (velocity[0] * self.cross[0]
                    + 2.0 * velocity[1] * self.quadratic[1]
                    + velocity[2] * self.cross[1])
                - 6.0 * diff_coeff * self.cubic[1],
            adv_coeff
                * (velocity[0] * self.cross[2]
                    + velocity[1] * self.cross[1]
                    + 2.0 * velocity[2] * self.quadratic[2])
                - 6.0 * diff_coeff * self.cubic[2],
        ];
        let quad = [
            3.0 * adv_coeff * velocity[0] * self.cubic[0],
            3.0 * adv_coeff * velocity[1] * self.cubic[1],
            3.0 * adv_coeff * velocity[2] * self.cubic[2],
        ];
        let src_poly = PolynomialField {
            c0,
            linear: lin,
            quadratic: quad,
            cubic: [0.0; 3],
            cross: [0.0; 3],
        };
        src_poly.value_expr()
    }
}

impl ExactScalarField for PolynomialField {
    fn value(&self, p: [f64; 3]) -> f64 {
        let [x, y, z] = p;
        self.c0
            + self.linear[0] * x
            + self.linear[1] * y
            + self.linear[2] * z
            + self.quadratic[0] * x * x
            + self.quadratic[1] * y * y
            + self.quadratic[2] * z * z
            + self.cubic[0] * x * x * x
            + self.cubic[1] * y * y * y
            + self.cubic[2] * z * z * z
            + self.cross[0] * x * y
            + self.cross[1] * y * z
            + self.cross[2] * z * x
    }

    fn grad(&self, p: [f64; 3]) -> [f64; 3] {
        let [x, y, z] = p;
        [
            self.linear[0]
                + 2.0 * self.quadratic[0] * x
                + 3.0 * self.cubic[0] * x * x
                + self.cross[0] * y
                + self.cross[2] * z,
            self.linear[1]
                + 2.0 * self.quadratic[1] * y
                + 3.0 * self.cubic[1] * y * y
                + self.cross[0] * x
                + self.cross[1] * z,
            self.linear[2]
                + 2.0 * self.quadratic[2] * z
                + 3.0 * self.cubic[2] * z * z
                + self.cross[1] * y
                + self.cross[2] * x,
        ]
    }

    fn laplacian(&self, p: [f64; 3]) -> f64 {
        let [x, y, z] = p;
        2.0 * (self.quadratic[0] + self.quadratic[1] + self.quadratic[2])
            + 6.0 * (self.cubic[0] * x + self.cubic[1] * y + self.cubic[2] * z)
    }
}

/// Volume-weighted discretization error norms for an MMS comparison on a [`VolumeMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MmsErrorNorms {
    /// Volume-weighted L1 error: `sum(|e_c| * V_c) / sum(V_c)`.
    pub l1: f64,
    /// Volume-weighted L2 (RMS) error: `sqrt(sum(e_c^2 * V_c) / sum(V_c))`.
    pub l2: f64,
    /// Maximum pointwise cell-center error: `max_c |e_c|`.
    pub linf: f64,
    /// Effective 3D isotropic mesh size `(total_volume / n_cells)^(1/3)`.
    pub h_eff: f64,
    /// Number of cells included in the norm.
    pub n_cells: usize,
}

/// Compute volume-weighted `L1`, `L2`, and `Linf` discretization errors comparing
/// cell-centered numerical values `numeric` against an [`ExactScalarField`] evaluated
/// at `mesh.cell_centroids`.
pub fn compute_field_errors(
    mesh: &VolumeMesh,
    numeric: &[f64],
    exact: &dyn ExactScalarField,
) -> MmsErrorNorms {
    let n = mesh.n_cells.min(numeric.len());
    if n == 0 || mesh.cell_centroids.len() < n || mesh.cell_volumes.len() < n {
        return MmsErrorNorms {
            l1: f64::NAN,
            l2: f64::NAN,
            linf: f64::NAN,
            h_eff: f64::NAN,
            n_cells: 0,
        };
    }

    let mut vol_sum = 0.0_f64;
    let mut err_l1 = 0.0_f64;
    let mut err_l2_sq = 0.0_f64;
    let mut err_linf = 0.0_f64;

    for (c, &num_val) in numeric.iter().enumerate().take(n) {
        let vc = mesh.cell_volumes[c];
        let e = (num_val - exact.value(mesh.cell_centroids[c])).abs();
        vol_sum += vc;
        err_l1 += e * vc;
        err_l2_sq += e * e * vc;
        if !e.is_finite() {
            err_linf = f64::NAN;
        } else if e > err_linf {
            err_linf = e;
        }
    }

    if vol_sum <= 0.0 || !vol_sum.is_finite() {
        return MmsErrorNorms {
            l1: f64::NAN,
            l2: f64::NAN,
            linf: err_linf,
            h_eff: f64::NAN,
            n_cells: n,
        };
    }

    MmsErrorNorms {
        l1: err_l1 / vol_sum,
        l2: (err_l2_sq / vol_sum).sqrt(),
        linf: err_linf,
        h_eff: (vol_sum / (n as f64)).cbrt(),
        n_cells: n,
    }
}

/// Compute observed spatial order of accuracy `p = ln(err_coarse / err_fine) / ln(h_coarse / h_fine)`.
///
/// Returns `f64::NAN` if any input is non-finite, non-positive, or `h_coarse <= h_fine`.
pub fn observed_order(h_coarse: f64, err_coarse: f64, h_fine: f64, err_fine: f64) -> f64 {
    if !h_coarse.is_finite()
        || !h_fine.is_finite()
        || !err_coarse.is_finite()
        || !err_fine.is_finite()
        || h_coarse <= h_fine
        || h_fine <= 0.0
        || err_coarse <= 0.0
        || err_fine <= 0.0
    {
        return f64::NAN;
    }
    (err_coarse / err_fine).ln() / (h_coarse / h_fine).ln()
}

/// Evaluate local Nusselt number `Nu = q'' * D_h / (k * (T_w - T_b))` for internal flow
/// with prescribed constant wall heat flux `heat_flux_w_m2` (`W/m^2`).
pub fn compute_nusselt_constant_flux(
    heat_flux_w_m2: f64,
    t_wall_k: f64,
    t_bulk_k: f64,
    hydraulic_diameter_m: f64,
    k_w_m_k: f64,
) -> f64 {
    let dt = t_wall_k - t_bulk_k;
    let denom = k_w_m_k * dt;
    if !heat_flux_w_m2.is_finite()
        || !hydraulic_diameter_m.is_finite()
        || !denom.is_finite()
        || hydraulic_diameter_m <= 0.0
        || k_w_m_k <= 0.0
        || dt.abs() <= 1e-15
    {
        return f64::NAN;
    }
    heat_flux_w_m2 * hydraulic_diameter_m / denom
}

/// Evaluate local Nusselt number `Nu = q''_w * D_h / (k * (T_w - T_b))` for internal flow
/// with constant wall temperature `t_wall_k` (`K`) and local wall-normal heat flux
/// `wall_heat_flux_w_m2` (`W/m^2`, positive into the fluid).
pub fn compute_nusselt_constant_temp(
    wall_heat_flux_w_m2: f64,
    t_wall_k: f64,
    t_bulk_k: f64,
    hydraulic_diameter_m: f64,
    k_w_m_k: f64,
) -> f64 {
    compute_nusselt_constant_flux(
        wall_heat_flux_w_m2,
        t_wall_k,
        t_bulk_k,
        hydraulic_diameter_m,
        k_w_m_k,
    )
}

/// Evaluate interval-averaged Nusselt number for constant wall temperature `t_wall_k`
/// using the log-mean temperature difference (LMTD) between axial stations 1 and 2:
/// `Nu = (Q_wall / A_heated) * D_h / (k * dT_lm)`.
pub fn compute_nusselt_lmtd(
    total_heat_w: f64,
    heated_area_m2: f64,
    t_wall_k: f64,
    t_bulk_1_k: f64,
    t_bulk_2_k: f64,
    hydraulic_diameter_m: f64,
    k_w_m_k: f64,
) -> f64 {
    let dt1 = t_wall_k - t_bulk_1_k;
    let dt2 = t_wall_k - t_bulk_2_k;
    if !total_heat_w.is_finite()
        || !heated_area_m2.is_finite()
        || !hydraulic_diameter_m.is_finite()
        || !k_w_m_k.is_finite()
        || !dt1.is_finite()
        || !dt2.is_finite()
        || heated_area_m2 <= 0.0
        || hydraulic_diameter_m <= 0.0
        || k_w_m_k <= 0.0
        || dt1 == 0.0
        || dt2 == 0.0
        || dt1.signum() != dt2.signum()
    {
        return f64::NAN;
    }
    let ratio = dt1 / dt2;
    let dt_lm = if (ratio - 1.0).abs() < 1e-9 {
        0.5 * (dt1 + dt2)
    } else {
        (dt1 - dt2) / ratio.ln()
    };
    let q_avg = total_heat_w / heated_area_m2;
    compute_nusselt_constant_flux(q_avg, dt_lm, 0.0, hydraulic_diameter_m, k_w_m_k)
}

fn trig_factor(func: &str, var: &str, omega: f64, phase: f64) -> String {
    if omega == 0.0 {
        let val = if func == "sin" {
            phase.sin()
        } else {
            phase.cos()
        };
        if (val - 1.0).abs() < 1e-15 {
            return String::new();
        }
        return format!("({val:.17e})");
    }
    let mut arg = String::new();
    let _ = write!(&mut arg, "({omega:.17e}) * {var}");
    if phase != 0.0 {
        let _ = write!(&mut arg, " + ({phase:.17e})");
    }
    format!("{func}({arg})")
}

fn join_product(factors: &[String]) -> String {
    let active: Vec<&str> = factors
        .iter()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .collect();
    if active.is_empty() {
        "1.0".to_string()
    } else {
        active.join(" * ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics_hook::{CompiledExpr, HookEvalContext};
    use std::collections::BTreeMap;
    use std::f64::consts::PI;

    #[test]
    fn sin_cos_field_derivatives_and_hook_exprs_match_finite_differences() {
        let field = SinCosThermalField::new(300.0, 12.5, [1.7, 2.3, 0.9], [0.4, -0.3, 0.2]);
        let p = [0.23, -0.41, 0.17];
        let h = 1e-6;

        let g = field.grad(p);
        let gx_fd = (field.value([p[0] + h, p[1], p[2]]) - field.value([p[0] - h, p[1], p[2]]))
            / (2.0 * h);
        let gy_fd = (field.value([p[0], p[1] + h, p[2]]) - field.value([p[0], p[1] - h, p[2]]))
            / (2.0 * h);
        let gz_fd = (field.value([p[0], p[1], p[2] + h]) - field.value([p[0], p[1], p[2] - h]))
            / (2.0 * h);
        assert!((g[0] - gx_fd).abs() < 1e-6);
        assert!((g[1] - gy_fd).abs() < 1e-6);
        assert!((g[2] - gz_fd).abs() < 1e-6);

        let lap = field.laplacian(p);
        let h2 = 1e-4;
        let d2x = (field.value([p[0] + h2, p[1], p[2]]) - 2.0 * field.value(p)
            + field.value([p[0] - h2, p[1], p[2]]))
            / (h2 * h2);
        let d2y = (field.value([p[0], p[1] + h2, p[2]]) - 2.0 * field.value(p)
            + field.value([p[0], p[1] - h2, p[2]]))
            / (h2 * h2);
        let d2z = (field.value([p[0], p[1], p[2] + h2]) - 2.0 * field.value(p)
            + field.value([p[0], p[1], p[2] - h2]))
            / (h2 * h2);
        assert!((lap - (d2x + d2y + d2z)).abs() < 1e-4);

        // Verify emitted Physics Hook expressions compile and match analytical Rust evaluation.
        let empty = BTreeMap::new();
        let ctx = HookEvalContext::from_position(p);
        let val_expr = CompiledExpr::parse_and_compile(&field.value_expr(), &empty)
            .expect("compile value_expr");
        assert!((val_expr.eval(&ctx) - field.value(p)).abs() < 1e-12);

        let vel = [0.6, -0.3, 0.15];
        let q_expr = CompiledExpr::parse_and_compile(
            &field.thermal_source_expr(vel, 2.0, 5.0, 0.8),
            &empty,
        )
        .expect("compile thermal_source_expr");
        assert!(
            (q_expr.eval(&ctx) - field.thermal_source(p, vel, 2.0, 5.0, 0.8)).abs() < 1e-10
        );

        let m_expr = CompiledExpr::parse_and_compile(
            &field.viscous_momentum_source_expr(vel, 1.5, 0.04, -3.2),
            &empty,
        )
        .expect("compile viscous_momentum_source_expr");
        assert!(
            (m_expr.eval(&ctx) - field.viscous_momentum_source(p, vel, 1.5, 0.04, -3.2)).abs()
                < 1e-10
        );
    }

    #[test]
    fn polynomial_field_derivatives_and_hook_exprs_match_analytical() {
        let field = PolynomialField {
            c0: 1.2,
            linear: [0.5, -0.7, 0.3],
            quadratic: [2.0, -1.5, 0.8],
            cubic: [0.4, -0.2, 0.1],
            cross: [0.9, -0.6, 0.25],
        };
        let p = [0.35, -0.2, 0.5];
        let h = 1e-6;
        let g = field.grad(p);
        for axis in 0..3 {
            let mut pp = p;
            let mut pm = p;
            pp[axis] += h;
            pm[axis] -= h;
            let fd = (field.value(pp) - field.value(pm)) / (2.0 * h);
            assert!((g[axis] - fd).abs() < 1e-6);
        }

        let empty = BTreeMap::new();
        let ctx = HookEvalContext::from_position(p);
        let v_expr = CompiledExpr::parse_and_compile(&field.value_expr(), &empty)
            .expect("compile poly value_expr");
        assert!((v_expr.eval(&ctx) - field.value(p)).abs() < 1e-12);

        let vel = [0.4, -0.2, 0.7];
        let q_expr = CompiledExpr::parse_and_compile(
            &field.thermal_source_expr(vel, 1.2, 4.0, 0.5),
            &empty,
        )
        .expect("compile poly thermal_source_expr");
        assert!(
            (q_expr.eval(&ctx) - field.thermal_source(p, vel, 1.2, 4.0, 0.5)).abs() < 1e-11
        );
    }

    #[test]
    fn observed_order_and_nusselt_helpers_match_textbook_identities() {
        // Exact 2nd-order error reduction when h halves: err(h/2) = err(h) / 4.
        let p = observed_order(0.1, 0.04, 0.05, 0.01);
        assert!((p - 2.0).abs() < 1e-12);
        assert!(observed_order(0.05, 0.01, 0.1, 0.04).is_nan());
        assert!(observed_order(0.1, 0.0, 0.05, 0.01).is_nan());

        // Constant heat flux Nu check: q'' = 1000 W/m^2, Dh = 0.04 m, k = 0.6 W/(m K), dT = 8.095 K -> Nu ~= 8.235.
        let dt = 1000.0 * 0.04 / (0.6 * NU_PARALLEL_PLATES_CONST_FLUX);
        let nu_q = compute_nusselt_constant_flux(1000.0, 300.0 + dt, 300.0, 0.04, 0.6);
        assert!((nu_q - NU_PARALLEL_PLATES_CONST_FLUX).abs() < 1e-12);

        // Constant temperature LMTD check for exponential bulk temperature decay.
        let nu_target = NU_PARALLEL_PLATES_CONST_TEMP;
        let dh = 0.02;
        let k = 0.6;
        let tw = 350.0_f64;
        let tb1 = 310.0_f64;
        let tb2 = 330.0_f64;
        let dt_lm = ((tw - tb1) - (tw - tb2)) / ((tw - tb1) / (tw - tb2)).ln();
        let q_tot = nu_target * k / dh * dt_lm * 0.5;
        let nu_lm = compute_nusselt_lmtd(q_tot, 0.5, tw, tb1, tb2, dh, k);
        assert!((nu_lm - nu_target).abs() < 1e-12);

        // Smoke-check constant Pi usage for 2D zero-phase field.
        let f = SinCosThermalField::new(0.0, 1.0, [PI, 0.0, 0.0], [0.0, 0.0, 0.0]);
        assert!((f.value([0.5, 0.0, 0.0]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn compute_field_errors_handles_empty_input_without_panicking() {
        let empty_mesh = VolumeMesh {
            points: Vec::new(),
            faces: Vec::new(),
            owner: Vec::new(),
            neighbour: Vec::new(),
            n_cells: 0,
            cell_kinds: Vec::new(),
            patches: Vec::new(),
            cell_volumes: Vec::new(),
            cell_centroids: Vec::new(),
            face_centers: Vec::new(),
            face_area_vectors: Vec::new(),
            face_areas: Vec::new(),
            cell_faces: Vec::new(),
        };
        let exact = PolynomialField::default();
        let norms = compute_field_errors(&empty_mesh, &[], &exact);
        assert_eq!(norms.n_cells, 0);
        assert!(norms.l2.is_nan());
    }

    #[test]
    fn compute_field_errors_propagates_nan_to_linf() {
        let mesh = VolumeMesh {
            points: Vec::new(),
            faces: Vec::new(),
            owner: Vec::new(),
            neighbour: Vec::new(),
            n_cells: 2,
            cell_kinds: Vec::new(),
            patches: Vec::new(),
            cell_volumes: vec![1.0, 1.0],
            cell_centroids: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            face_centers: Vec::new(),
            face_area_vectors: Vec::new(),
            face_areas: Vec::new(),
            cell_faces: Vec::new(),
        };
        let exact = PolynomialField::default();
        let norms = compute_field_errors(&mesh, &[0.5, f64::NAN], &exact);
        assert!(norms.l1.is_nan());
        assert!(norms.l2.is_nan());
        assert!(norms.linf.is_nan(), "NaN cell error must propagate to linf, got {}", norms.linf);

        let norms_inf = compute_field_errors(&mesh, &[0.5, f64::INFINITY], &exact);
        assert!(norms_inf.linf.is_nan(), "Inf cell error must propagate to linf");
    }

    #[test]
    fn compute_nusselt_lmtd_guards_non_finite_and_tiny_dt_without_cancellation() {
        // Non-finite inputs return NaN
        assert!(compute_nusselt_lmtd(10.0, 1.0, f64::NAN, 300.0, 301.0, 0.02, 0.6).is_nan());
        assert!(compute_nusselt_lmtd(10.0, 1.0, 350.0, f64::INFINITY, 301.0, 0.02, 0.6).is_nan());
        // Opposite-sign temperature differences return NaN
        assert!(compute_nusselt_lmtd(10.0, 1.0, 310.0, 300.0, 320.0, 0.02, 0.6).is_nan());
        // Subnormal-product tiny dt1=dt2=1e-200 stays NaN via 1e-15 floor without underflow panic
        assert!(compute_nusselt_lmtd(1e-200, 1.0, 1e-200, 0.0, 0.0, 0.02, 0.6).is_nan());

        // Tiny delta-T (~1e-11 K) relative to ~300 K bulk temp must not suffer catastrophic cancellation
        let nu_target = NU_PARALLEL_PLATES_CONST_TEMP;
        let dh = 0.02_f64;
        let k = 0.6_f64;
        let tb1 = 300.0_f64;
        let dt1 = 2.0e-11_f64;
        let dt2 = 1.0e-11_f64;
        let tw = tb1 + dt1;
        let tb2 = tw - dt2;
        let actual_dt1 = tw - tb1;
        let actual_dt2 = tw - tb2;
        let dt_lm = (actual_dt1 - actual_dt2) / (actual_dt1 / actual_dt2).ln();
        let q_tot = nu_target * k / dh * dt_lm * 0.5;
        let nu_lm = compute_nusselt_lmtd(q_tot, 0.5, tw, tb1, tb2, dh, k);
        let rel_err = (nu_lm - nu_target).abs() / nu_target;
        assert!(
            rel_err < 1e-8,
            "tiny-dT LMTD Nu lost precision due to cancellation: got {nu_lm:.12} vs {nu_target:.12} (rel_err={rel_err:.2e})"
        );
    }
}
