//! Pure-Rust, zero-dependency Method of Manufactured Solutions (`MMS`) verification
//! toolkit shared across Forma CAE physics addons.

use crate::vec3::dot3;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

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

    /// Derived steady solid-conduction volumetric heat source (`W/m^3`):
    /// `q'''(p) = -k * laplacian T`.
    fn conduction_source(&self, p: [f64; 3], k: f64) -> f64 {
        -k * self.laplacian(p)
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

/// Volume-weighted discretization error norms for an MMS comparison.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MmsErrorNorms {
    /// Volume-weighted L1 error: `sum(|e_c| * w_c) / sum(w_c)`.
    pub l1: f64,
    /// Volume-weighted L2 (RMS) error: `sqrt(sum(e_c^2 * w_c) / sum(w_c))`.
    pub l2: f64,
    /// Maximum pointwise error: `max_c |e_c|`.
    pub linf: f64,
    /// Effective 3D isotropic mesh size `(total_weight / n_cells)^(1/3)`.
    pub h_eff: f64,
    /// Number of sample cells/elements/nodes included in the norm.
    pub n_cells: usize,
}

/// Compute volume/weight-averaged `L1`, `L2`, and `Linf` discretization errors comparing
/// numerical values at `points` with weights `weights` against an [`ExactScalarField`].
pub fn compute_weighted_field_errors(
    points: &[[f64; 3]],
    weights: &[f64],
    numeric: &[f64],
    exact: &dyn ExactScalarField,
) -> MmsErrorNorms {
    let n = points.len().min(weights.len()).min(numeric.len());
    if n == 0 {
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

    for c in 0..n {
        let vc = weights[c];
        let e = (numeric[c] - exact.value(points[c])).abs();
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
