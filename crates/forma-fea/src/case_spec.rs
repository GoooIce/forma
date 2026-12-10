//! Declarative TOML/JSON `CaseSpec` schema, ~12-line minimal shorthand expansion,
//! unit inheritance & engineering display conventions, strict `Boundary Patch` and
//! multi-`Load Case` validation, and `Physics Hook` compilation.

use crate::element_mesh::ElementKind;
use crate::error::{FeaError, Result};
use crate::handoff::{
    load_print_handoff, map_print_material_id, unsupported_print_material_error, PrintHandoffInfo,
};
use crate::patches::DEFAULT_FREE_PATCH_NAME;
use crate::presets::{
    solid_preset, solid_preset_names, PrintAxis, DEFAULT_REFERENCE_TEMPERATURE_K,
};
use forma_cae::expr::{CompiledExpr, HookEvalContext};
use forma_cae::gci::MIN_GCI_REFINEMENT_RATIO;
pub use forma_cae::schema::{ChartFormat, GeometrySpec, LengthUnit, ScriptDialect, SlicePlane};
use forma_cae::toml_lite::parse_toml;
use forma_cae::util::fmt_compact_num;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

const POINT_EDGE_LOAD_HINT: &str = "point, vertex, node, and edge concentrated loads are disallowed in forma-fea because they create non-physical stress singularities that invalidate GCI (hint: apply 'pressure', 'traction', or total 'force' over a named surface Boundary Patch via `| tag(\"load_face\", ...)` or `selector = \"...\"`)";

const STANDARD_GRAVITY_Z: [f64; 3] = [0.0, 0.0, -9.80665];

/// Canonical display unit labels paired with strict SI internal solving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DisplayConventions {
    pub displacement_unit: &'static str,
    pub stress_unit: &'static str,
    pub safety_factor_unit: &'static str,
    pub temperature_unit: &'static str,
}

/// Engineering display conventions (`mm`, `MPa`, `SF`, `°C`) reported alongside exact SI JSON fields.
pub const ENGINEERING_DISPLAY_UNITS: DisplayConventions = DisplayConventions {
    displacement_unit: "mm",
    stress_unit: "MPa",
    safety_factor_unit: "SF",
    temperature_unit: "°C",
};

/// Strict SI display conventions (`m`, `Pa`, `SF`, `K`).
pub const SI_DISPLAY_UNITS: DisplayConventions = DisplayConventions {
    displacement_unit: "m",
    stress_unit: "Pa",
    safety_factor_unit: "SF",
    temperature_unit: "K",
};

impl DisplayConventions {
    /// True when strict SI display units (`m`, `Pa`, `SF`, `K`) are selected.
    pub const fn is_si(self) -> bool {
        self.displacement_unit.len() == 1 && self.displacement_unit.as_bytes()[0] == b'm'
    }
}

impl<'de> Deserialize<'de> for DisplayConventions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = Value::deserialize(deserializer)?;
        resolve_display_units(Some(&val)).map_err(de::Error::custom)
    }
}

fn resolve_display_units(raw: Option<&Value>) -> Result<DisplayConventions> {
    let Some(val) = raw else {
        return Ok(ENGINEERING_DISPLAY_UNITS);
    };
    if val.is_null() {
        return Ok(ENGINEERING_DISPLAY_UNITS);
    }
    if let Some(s) = val.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "engineering" | "eng" => Ok(ENGINEERING_DISPLAY_UNITS),
            "si" => Ok(SI_DISPLAY_UNITS),
            other => Err(FeaError::InvalidCaseSpec(format!(
                "unsupported display_units '{other}' (expected \"engineering\" or \"si\")"
            ))),
        };
    }
    if let Some(map) = val.as_object() {
        let disp = map
            .get("displacement_unit")
            .and_then(Value::as_str)
            .unwrap_or("");
        let stress = map.get("stress_unit").and_then(Value::as_str).unwrap_or("");
        let sf = map
            .get("safety_factor_unit")
            .and_then(Value::as_str)
            .unwrap_or("SF");
        let temp = map
            .get("temperature_unit")
            .and_then(Value::as_str)
            .unwrap_or("");
        let allowed_keys = ["displacement_unit", "stress_unit", "safety_factor_unit", "temperature_unit"];
        if map.keys().any(|k| !allowed_keys.contains(&k.as_str())) {
            return Err(FeaError::InvalidCaseSpec(
                "display_units table contains unrecognized fields (expected \"engineering\", \"si\", or canonical DisplayConventions fields)".into(),
            ));
        }
        if disp == ENGINEERING_DISPLAY_UNITS.displacement_unit
            && stress == ENGINEERING_DISPLAY_UNITS.stress_unit
            && sf == ENGINEERING_DISPLAY_UNITS.safety_factor_unit
            && temp == ENGINEERING_DISPLAY_UNITS.temperature_unit
        {
            return Ok(ENGINEERING_DISPLAY_UNITS);
        }
        if disp == SI_DISPLAY_UNITS.displacement_unit
            && stress == SI_DISPLAY_UNITS.stress_unit
            && sf == SI_DISPLAY_UNITS.safety_factor_unit
            && temp == SI_DISPLAY_UNITS.temperature_unit
        {
            return Ok(SI_DISPLAY_UNITS);
        }
        return Err(FeaError::InvalidCaseSpec(format!(
            "unsupported display_units combination (displacement='{disp}', stress='{stress}', sf='{sf}', temperature='{temp}'); expected \"engineering\" (mm/MPa/SF/°C) or \"si\" (m/Pa/SF/K)"
        )));
    }
    Err(FeaError::InvalidCaseSpec(
        "display_units must be \"engineering\", \"si\", or a canonical DisplayConventions table"
            .into(),
    ))
}

/// Convert SI metres to engineering millimetres.
#[inline]
pub fn meters_to_mm(m: f64) -> f64 {
    m * 1.0e3
}

/// Convert SI Pascals to engineering Megapascals.
#[inline]
pub fn pa_to_mpa(pa: f64) -> f64 {
    pa * 1.0e-6
}

/// Convert SI Kelvin to engineering degrees Celsius.
#[inline]
pub fn kelvin_to_celsius(k: f64) -> f64 {
    k - 273.15
}

/// Convert engineering degrees Celsius to SI Kelvin.
#[inline]
pub fn celsius_to_kelvin(c: f64) -> f64 {
    c + 273.15
}

// ============================================================================
// Spatial expression fields (`ScalarExpr`, `Vec3Expr`) backed by `forma_cae::expr`
// ============================================================================

/// Constant numeric value or spatially varying `Physics Hook` expression (SI units).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ScalarExpr {
    Constant(f64),
    Expr {
        expr: String,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        params: BTreeMap<String, f64>,
    },
}

impl ScalarExpr {
    pub const fn constant(v: f64) -> Self {
        Self::Constant(v)
    }

    pub fn expr(source: impl Into<String>, params: BTreeMap<String, f64>) -> Self {
        Self::Expr {
            expr: source.into(),
            params,
        }
    }

    pub fn as_constant(&self) -> Option<f64> {
        match self {
            Self::Constant(v) => Some(*v),
            Self::Expr { .. } => None,
        }
    }

    pub fn is_constant(&self) -> bool {
        matches!(self, Self::Constant(_))
    }

    /// Parse, validate, and compile into a zero-allocation runtime evaluator.
    pub fn compile(&self) -> Result<CompiledScalar> {
        match self {
            Self::Constant(v) => {
                if !v.is_finite() {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "scalar value must be finite, got {v}"
                    )));
                }
                Ok(CompiledScalar::Constant(*v))
            }
            Self::Expr { expr, params } => {
                let compiled = CompiledExpr::parse_and_compile(expr, params).map_err(|e| {
                    FeaError::PhysicsHook(format!(
                        "{e} (hint: built-in vars: x,y,z,r,pi; funcs: sqrt,abs,sin,cos,exp,ln,pow,min,max,clamp,if)"
                    ))
                })?;
                Ok(CompiledScalar::Expr(compiled))
            }
        }
    }
}

impl<'de> Deserialize<'de> for ScalarExpr {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ExprTable {
            #[serde(alias = "baseline")]
            expr: String,
            #[serde(default)]
            params: BTreeMap<String, f64>,
        }

        struct ScalarExprVisitor;

        impl<'de> Visitor<'de> for ScalarExprVisitor {
            type Value = ScalarExpr;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a finite number, a Physics Hook expression string, or { expr, params }")
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Self::Value, E> {
                Ok(ScalarExpr::Constant(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
                Ok(ScalarExpr::Constant(v as f64))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
                Ok(ScalarExpr::Constant(v as f64))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(ScalarExpr::Expr {
                    expr: v.to_string(),
                    params: BTreeMap::new(),
                })
            }

            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(ScalarExpr::Expr {
                    expr: v,
                    params: BTreeMap::new(),
                })
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let tbl = ExprTable::deserialize(de::value::MapAccessDeserializer::new(map))?;
                Ok(ScalarExpr::Expr {
                    expr: tbl.expr,
                    params: tbl.params,
                })
            }
        }

        deserializer.deserialize_any(ScalarExprVisitor)
    }
}

/// Compiled scalar field ready for zero-allocation Gauss-point / centroid evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum CompiledScalar {
    Constant(f64),
    Expr(CompiledExpr),
}

impl CompiledScalar {
    #[inline]
    pub fn eval_ctx(&self, ctx: &HookEvalContext) -> f64 {
        match self {
            Self::Constant(v) => *v,
            Self::Expr(e) => e.eval(ctx),
        }
    }

    #[inline]
    pub fn eval_at(&self, pos: [f64; 3]) -> f64 {
        match self {
            Self::Constant(v) => *v,
            Self::Expr(e) => e.eval(&HookEvalContext::from_position(pos)),
        }
    }

    pub fn eval_at_checked(&self, pos: [f64; 3]) -> Result<f64> {
        match self {
            Self::Constant(v) => Ok(*v),
            Self::Expr(e) => Ok(e.eval_checked(&HookEvalContext::from_position(pos))?),
        }
    }

    pub fn as_constant(&self) -> Option<f64> {
        match self {
            Self::Constant(v) => Some(*v),
            Self::Expr(_) => None,
        }
    }
}

/// Constant 3D vector or component-wise spatial `Physics Hook` vector expression (SI units).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Vec3Expr {
    Constant([f64; 3]),
    Components([ScalarExpr; 3]),
}

impl Vec3Expr {
    pub const fn constant(v: [f64; 3]) -> Self {
        Self::Constant(v)
    }

    pub fn as_constant(&self) -> Option<[f64; 3]> {
        match self {
            Self::Constant(v) => Some(*v),
            Self::Components([x, y, z]) => Some([x.as_constant()?, y.as_constant()?, z.as_constant()?]),
        }
    }

    pub fn components(&self) -> [ScalarExpr; 3] {
        match self {
            Self::Constant([x, y, z]) => [
                ScalarExpr::Constant(*x),
                ScalarExpr::Constant(*y),
                ScalarExpr::Constant(*z),
            ],
            Self::Components(c) => c.clone(),
        }
    }

    pub fn compile(&self) -> Result<CompiledVec3> {
        match self {
            Self::Constant(v) => {
                for comp in v {
                    if !comp.is_finite() {
                        return Err(FeaError::InvalidCaseSpec(format!(
                            "vector component must be finite, got {comp}"
                        )));
                    }
                }
                Ok(CompiledVec3::Constant(*v))
            }
            Self::Components([x, y, z]) => Ok(CompiledVec3::Components(Box::new([
                x.compile()?,
                y.compile()?,
                z.compile()?,
            ]))),
        }
    }
}

impl<'de> Deserialize<'de> for Vec3Expr {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let items = <[ScalarExpr; 3]>::deserialize(deserializer)?;
        if let (Some(x), Some(y), Some(z)) = (
            items[0].as_constant(),
            items[1].as_constant(),
            items[2].as_constant(),
        ) {
            Ok(Vec3Expr::Constant([x, y, z]))
        } else {
            Ok(Vec3Expr::Components(items))
        }
    }
}

/// Compiled 3D vector field ready for zero-allocation Gauss-point / centroid evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum CompiledVec3 {
    Constant([f64; 3]),
    Components(Box<[CompiledScalar; 3]>),
}

impl CompiledVec3 {
    #[inline]
    pub fn eval_at(&self, pos: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Constant(v) => *v,
            Self::Components(comps) => {
                let [x, y, z] = comps.as_ref();
                let ctx = HookEvalContext::from_position(pos);
                [x.eval_ctx(&ctx), y.eval_ctx(&ctx), z.eval_ctx(&ctx)]
            }
        }
    }

    pub fn eval_at_checked(&self, pos: [f64; 3]) -> Result<[f64; 3]> {
        match self {
            Self::Constant(v) => Ok(*v),
            Self::Components(comps) => {
                let [x, y, z] = comps.as_ref();
                Ok([
                    x.eval_at_checked(pos)?,
                    y.eval_at_checked(pos)?,
                    z.eval_at_checked(pos)?,
                ])
            }
        }
    }

    pub fn as_constant(&self) -> Option<[f64; 3]> {
        match self {
            Self::Constant(v) => Some(*v),
            Self::Components(comps) => {
                let [x, y, z] = comps.as_ref();
                Some([x.as_constant()?, y.as_constant()?, z.as_constant()?])
            }
        }
    }
}

// ============================================================================
// Canonical FEA CaseSpec Schema Types
// ============================================================================

/// Active FEA physics regime (explicit or auto-inferred from boundary/thermal declarations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisMode {
    /// 3D isotropic linear-elastic static structural analysis.
    Structural,
    /// 3D steady-state solid heat conduction.
    Thermal,
    /// One-way coupled steady-state thermal + linear-elastic thermal stress analysis.
    ThermoElastic,
}

/// Homogeneous isotropic linear-elastic & thermal solid properties (SI units, optionally
/// instantiated from a built-in `Solid Preset`), carrying optional FDM interlayer strength
/// metadata (`yield_strength_z`, `print_axis`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialSpec {
    #[serde(default = "default_material_name")]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    #[serde(alias = "E", alias = "e")]
    pub youngs_modulus: f64,
    #[serde(alias = "nu", alias = "v")]
    pub poissons_ratio: f64,
    #[serde(alias = "rho")]
    pub density: f64,
    #[serde(alias = "yield_xy", alias = "yield_strength", alias = "sigma_y", alias = "sy")]
    pub yield_strength_xy: f64,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "yield_z",
        alias = "sigma_yz",
        alias = "sy_z"
    )]
    pub yield_strength_z: Option<f64>,
    #[serde(default = "default_solid_k", alias = "k")]
    pub thermal_conductivity: f64,
    #[serde(default = "default_solid_alpha", alias = "alpha", alias = "cte")]
    pub thermal_expansion: f64,
    #[serde(default = "default_t_ref", alias = "t_ref", alias = "T_ref")]
    pub reference_temperature: f64,
    #[serde(default)]
    pub is_fdm: bool,
    #[serde(default)]
    pub print_axis: PrintAxis,
}

impl MaterialSpec {
    /// Materialize a built-in [`SolidPreset`](crate::presets::SolidPreset) by name.
    pub fn from_preset(preset_name: &str) -> Result<Self> {
        let p = solid_preset(preset_name).ok_or_else(|| unknown_solid_preset_error(preset_name))?;
        Ok(Self {
            name: p.name.to_string(),
            preset: Some(p.name.to_string()),
            youngs_modulus: p.youngs_modulus,
            poissons_ratio: p.poissons_ratio,
            density: p.density,
            yield_strength_xy: p.yield_strength_xy,
            yield_strength_z: p.yield_strength_z,
            thermal_conductivity: p.thermal_conductivity,
            thermal_expansion: p.thermal_expansion,
            reference_temperature: p.reference_temperature,
            is_fdm: p.is_fdm,
            print_axis: p.print_axis,
        })
    }

    /// Interlayer yield strength in Pa (falls back to `yield_strength_xy` for isotropic materials).
    pub fn effective_yield_z(&self) -> f64 {
        self.yield_strength_z.unwrap_or(self.yield_strength_xy)
    }

    /// Shear modulus `G = E / (2 * (1 + nu))` in Pa.
    pub fn shear_modulus(&self) -> f64 {
        self.youngs_modulus / (2.0 * (1.0 + self.poissons_ratio))
    }

    /// First Lamé parameter `lambda = E * nu / ((1 + nu) * (1 - 2 * nu))` in Pa.
    pub fn lame_lambda(&self) -> f64 {
        self.youngs_modulus * self.poissons_ratio
            / ((1.0 + self.poissons_ratio) * (1.0 - 2.0 * self.poissons_ratio))
    }

    /// Bulk modulus `K = E / (3 * (1 - 2 * nu))` in Pa.
    pub fn bulk_modulus(&self) -> f64 {
        self.youngs_modulus / (3.0 * (1.0 - 2.0 * self.poissons_ratio))
    }
}

/// Mechanical boundary condition applied strictly over a named surface `Boundary Patch`.
///
/// Sign conventions (SI):
/// - `Pressure`: positive pressure `p` (Pa) acts INWARD along `-n_out` (compressive, matching CalculiX `*DSLOAD, P`).
/// - `Traction`: global Cartesian surface force density `[tx, ty, tz]` (Pa = N/m²).
/// - `Force`: total resultant force `[Fx, Fy, Fz]` (N) uniformly distributed over the patch area (`t = F / A`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MechanicalBc {
    /// All three translational DOFs fixed (`ux = uy = uz = 0`).
    Fixed,
    /// Component-wise prescribed displacement `[ux, uy, uz]` in SI metres (`None` = unconstrained DOF).
    Displacement {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        x: Option<ScalarExpr>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        y: Option<ScalarExpr>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        z: Option<ScalarExpr>,
    },
    /// Frictionless roller / symmetry boundary (`u · n = 0`, free tangential motion).
    /// When `normal` is `None`, uses the patch's area-weighted outward unit normal.
    #[serde(alias = "symmetry")]
    Roller {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        normal: Option<[f64; 3]>,
    },
    /// Normal surface pressure in Pa (`+p` compresses inward along `-n_out`).
    Pressure { value: ScalarExpr },
    /// Global Cartesian surface traction `[tx, ty, tz]` in Pa (N/m²).
    Traction { value: Vec3Expr },
    /// Total resultant force `[Fx, Fy, Fz]` in N uniformly distributed over the patch area.
    Force { value: [f64; 3] },
}

impl MechanicalBc {
    /// True for Dirichlet / kinematic displacement constraints shared across all `Load Cases`.
    pub fn is_constraint(&self) -> bool {
        matches!(self, Self::Fixed | Self::Displacement { .. } | Self::Roller { .. })
    }

    /// True for Neumann surface traction / pressure / force loads that may vary across `Load Cases`.
    pub fn is_load(&self) -> bool {
        matches!(self, Self::Pressure { .. } | Self::Traction { .. } | Self::Force { .. })
    }
}

/// Steady-state thermal boundary condition applied strictly over a named surface `Boundary Patch`.
///
/// Sign conventions (SI):
/// - `Temperature`: prescribed Dirichlet temperature `T` in Kelvin (`T > 0`).
/// - `HeatFlux`: inward surface heat flux `q` in W/m² (`q > 0` heats the solid).
/// - `Convection`: Newton cooling `q_in = h * (T_inf - T)` with `h > 0` W/(m²·K) and `T_inf > 0` K.
/// - Untagged exterior faces default to adiabatic (`q = 0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ThermalBc {
    Temperature { value: ScalarExpr },
    HeatFlux { value: ScalarExpr },
    Convection { h: ScalarExpr, t_inf: ScalarExpr },
}

/// Declarative surface `Boundary Patch` binding carrying shared mechanical constraints
/// and optional base thermal boundary conditions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryPatchSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<String>,
    /// Shared kinematic constraint (`Fixed`, `Displacement`, or `Roller`) applied to all `Load Cases`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<MechanicalBc>,
    /// Base steady-state thermal boundary condition (may be inherited or overridden per `Load Case`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<ThermalBc>,
}

/// Volumetric mechanical body loads (gravity acceleration and/or volumetric force density).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BodyLoadSpec {
    /// Gravitational acceleration `[gx, gy, gz]` in m/s² (multiplied by `material.density`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gravity: Option<[f64; 3]>,
    /// Volumetric body force density `[fx, fy, fz]` in N/m³ (constant or spatial `Physics Hook`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_force: Option<Vec3Expr>,
}

impl BodyLoadSpec {
    pub fn is_empty(&self) -> bool {
        self.gravity.is_none() && self.body_force.is_none()
    }
}

/// Domain-level thermal settings (volumetric heat generation or prescribed temperature / `ΔT`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalConfig {
    /// Volumetric internal heat generation `q_dot(x, y, z)` in W/m³.
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "q_dot")]
    pub volumetric_heat_source: Option<ScalarExpr>,
    /// Prescribed uniform or spatial temperature change `ΔT = T - t_ref` in K (one-way thermal stress without solving heat conduction).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_t: Option<ScalarExpr>,
    /// Prescribed uniform or spatial absolute temperature field `T(x, y, z)` in K (`ΔT = T - t_ref`).
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "temperature", alias = "T")]
    pub prescribed_temperature: Option<ScalarExpr>,
    /// Optional override for stress-free reference temperature `t_ref` in K (defaults to `material.reference_temperature`).
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "t_ref")]
    pub reference_temperature: Option<f64>,
}

impl ThermalConfig {
    pub fn has_thermal_driver(&self) -> bool {
        self.volumetric_heat_source.is_some()
            || self.delta_t.is_some()
            || self.prescribed_temperature.is_some()
    }
}

/// Named combination of mechanical surface loads, body loads, and thermal drivers evaluated
/// against the shared `Element Mesh` and shared displacement constraint set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadCaseSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Per-patch mechanical surface loads (`Pressure`, `Traction`, or `Force` ONLY).
    #[serde(default)]
    pub patch_loads: BTreeMap<String, MechanicalBc>,
    /// Per-patch thermal boundary conditions for this `Load Case` (inherits base patch thermal BCs).
    #[serde(default)]
    pub thermal_bcs: BTreeMap<String, ThermalBc>,
    #[serde(default)]
    pub body_load: BodyLoadSpec,
    /// Optional prescribed `ΔT(x, y, z)` in K for one-way thermal stress.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_t: Option<ScalarExpr>,
    /// Optional prescribed absolute temperature field `T(x, y, z)` in K (`ΔT = T - t_ref`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prescribed_temperature: Option<ScalarExpr>,
    /// Optional volumetric heat generation `q_dot(x, y, z)` in W/m³.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volumetric_heat_source: Option<ScalarExpr>,
}

impl LoadCaseSpec {
    /// True if this load case specifies any mechanical surface or volumetric load.
    pub fn has_mechanical_load(&self) -> bool {
        !self.patch_loads.is_empty() || !self.body_load.is_empty()
    }

    /// True if this load case carries any thermal boundary condition or thermal driver.
    pub fn has_thermal_load(&self) -> bool {
        !self.thermal_bcs.is_empty()
            || self.delta_t.is_some()
            || self.prescribed_temperature.is_some()
            || self.volumetric_heat_source.is_some()
    }
}

/// Physical field governed by a declarative `Physics Hook` (`[[hooks]]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeaHookField {
    Pressure,
    TractionX,
    TractionY,
    TractionZ,
    DisplacementX,
    DisplacementY,
    DisplacementZ,
    BodyForceX,
    BodyForceY,
    BodyForceZ,
    Temperature,
    HeatFlux,
    ConvectionH,
    ConvectionTInf,
    HeatSource,
    DeltaT,
}

impl FeaHookField {
    /// True if this hook field binds to a named exterior `Boundary Patch`.
    pub const fn requires_patch(self) -> bool {
        matches!(
            self,
            Self::Pressure
                | Self::TractionX
                | Self::TractionY
                | Self::TractionZ
                | Self::DisplacementX
                | Self::DisplacementY
                | Self::DisplacementZ
                | Self::Temperature
                | Self::HeatFlux
                | Self::ConvectionH
                | Self::ConvectionTInf
        )
    }

    /// True if this hook represents a thermal physics field.
    pub const fn is_thermal(self) -> bool {
        matches!(
            self,
            Self::Temperature
                | Self::HeatFlux
                | Self::ConvectionH
                | Self::ConvectionTInf
                | Self::HeatSource
                | Self::DeltaT
        )
    }
}

/// Named solver-neutral spatial `Physics Hook` declaration (`[[hooks]]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicsHookSpec {
    pub name: String,
    pub field: FeaHookField,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_case: Option<String>,
    #[serde(alias = "baseline")]
    pub expr: String,
    #[serde(default)]
    pub params: BTreeMap<String, f64>,
}

impl PhysicsHookSpec {
    /// Compile this `Physics Hook` expression using `forma_cae::expr::CompiledExpr`.
    pub fn compile(&self) -> Result<CompiledExpr> {
        CompiledExpr::parse_and_compile(&self.expr, &self.params).map_err(|e| {
            FeaError::PhysicsHook(format!(
                "Physics Hook '{}': {e} (hint: built-in vars: x,y,z,r,pi; funcs: sqrt,abs,sin,cos,exp,ln,pow,min,max,clamp,if)",
                self.name
            ))
        })
    }
}

/// Finite element discretization strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshStrategy {
    /// Default FEA strategy: unstructured `TetMeshMode::FeaSolid` promoted $O(E)$ to `C3D10`
    /// (or `C3D4` strictly when explicitly opted in).
    #[default]
    Tet,
    /// Structured hexahedral mesh (`C3D20` quadratic or `C3D8` linear) for canonical
    /// axis-aligned boxes and circular (solid or hollow) cylinders.
    #[serde(alias = "hex", alias = "structured")]
    StructuredHex,
    /// Auto-select structured hex on canonical boxes/cylinders and unstructured `C3D10` otherwise.
    Auto,
}

/// Polynomial interpolation order of the finite element basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementOrder {
    /// Quadratic 2nd-order elements (`C3D10` tet / `C3D20` hex) — mandatory default.
    #[default]
    Quadratic,
    /// Linear 1st-order elements (`C3D8` hex; `C3D4` tet strictly diagnostic opt-in only).
    Linear,
}

/// Meshing density, element selection, and FEA quality-gate thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshConfig {
    #[serde(default)]
    pub strategy: MeshStrategy,
    #[serde(default)]
    pub order: ElementOrder,
    /// Optional explicit element override (`"c3d10"`, `"c3d20"`, `"c3d8"`, or diagnostic `"c3d4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element: Option<ElementKind>,
    /// Target element edge length in SI metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_edge_length: Option<f64>,
    /// Structured hex divisions `[nx, ny, nz]` for canonical axis-aligned boxes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divisions: Option<[usize; 3]>,
    /// Structured radial divisions for canonical cylinders / thick-walled pipes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radial_divisions: Option<usize>,
    /// Structured circumferential divisions for canonical cylinders / thick-walled pipes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circumferential_divisions: Option<usize>,
    /// Structured axial divisions for canonical cylinders / thick-walled pipes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axial_divisions: Option<usize>,
    /// Maximum element count guard (default `100_000`).
    #[serde(default = "default_max_elements", alias = "max_cells")]
    pub max_elements: usize,
    /// Project quadratic boundary mid-edge nodes onto the exact CAD surface whenever every
    /// incident element retains strictly positive Gauss-point Jacobian (default `true`).
    #[serde(default = "default_true")]
    pub curved_midnodes: bool,
    /// Minimum allowed per-element Gauss Jacobian ratio `min_gp_jac / max_gp_jac` (default `0.05`).
    #[serde(default = "default_min_jacobian_ratio")]
    pub min_jacobian_ratio: f64,
    /// Maximum allowed element aspect ratio (default `50.0`).
    #[serde(default = "default_max_aspect_ratio")]
    pub max_aspect_ratio: f64,
    /// Maximum allowed `Boundary Patch` area mismatch in percent (default `5.0`).
    #[serde(default = "default_max_area_err")]
    pub max_patch_area_error_pct: f64,
    /// Maximum allowed solid volume mismatch in percent (default `5.0`).
    #[serde(default = "default_max_vol_err")]
    pub max_volume_error_pct: f64,
}

impl MeshConfig {
    /// Resolve the effective [`ElementKind`] implied by `(element, strategy, order)`.
    pub fn resolved_tet_kind(&self) -> ElementKind {
        match self.element {
            Some(ElementKind::C3D4) => ElementKind::C3D4,
            Some(ElementKind::C3D10) => ElementKind::C3D10,
            _ => match self.order {
                ElementOrder::Quadratic => ElementKind::C3D10,
                ElementOrder::Linear => ElementKind::C3D4,
            },
        }
    }

    /// Resolve the effective hexahedral [`ElementKind`] implied by `(element, order)`.
    pub fn resolved_hex_kind(&self) -> ElementKind {
        match self.element {
            Some(ElementKind::C3D8) => ElementKind::C3D8,
            Some(ElementKind::C3D20) => ElementKind::C3D20,
            _ => match self.order {
                ElementOrder::Quadratic => ElementKind::C3D20,
                ElementOrder::Linear => ElementKind::C3D8,
            },
        }
    }

    /// Resolve effective meshing strategy considering an explicit `element` override.
    pub fn effective_strategy(&self) -> MeshStrategy {
        match self.element {
            Some(ElementKind::C3D10 | ElementKind::C3D4) => MeshStrategy::Tet,
            Some(ElementKind::C3D8 | ElementKind::C3D20) => MeshStrategy::StructuredHex,
            None => self.strategy,
        }
    }
}

impl Default for MeshConfig {
    fn default() -> Self {
        Self {
            strategy: MeshStrategy::Tet,
            order: ElementOrder::Quadratic,
            element: None,
            target_edge_length: None,
            divisions: None,
            radial_divisions: None,
            circumferential_divisions: None,
            axial_divisions: None,
            max_elements: default_max_elements(),
            curved_midnodes: true,
            min_jacobian_ratio: default_min_jacobian_ratio(),
            max_aspect_ratio: default_max_aspect_ratio(),
            max_patch_area_error_pct: default_max_area_err(),
            max_volume_error_pct: default_max_vol_err(),
        }
    }
}

/// Linear algebra backend policy for the FEA `Screening Solver`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearSolverMode {
    /// RCM-reordered sparse `LDL^T` direct factorization up to `direct_dof_limit`,
    /// automatically switching to 3×3 block-SSOR PCG above the threshold.
    #[default]
    Auto,
    /// Force RCM-reordered sparse `LDL^T` direct factorization.
    DirectLdlt,
    /// Force 3×3 block-SSOR preconditioned conjugate gradient (PCG).
    BlockPcg,
}

/// FEA `Screening Solver` numerical controls and diagnostic warning thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolverConfig {
    #[serde(default)]
    pub linear_solver: LinearSolverMode,
    /// Maximum DOF count for sparse RCM+`LDL^T` direct solve before switching to block-SSOR PCG (default `25_000`).
    #[serde(default = "default_direct_dof_limit")]
    pub direct_dof_limit: usize,
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    #[serde(default = "default_residual_tol")]
    pub residual_tolerance: f64,
    /// Emit explicit yield-exceedance nonlinearity warning when `max_vm / yield > yield_warning_ratio` (default `1.0`).
    #[serde(default = "default_yield_warning_ratio")]
    pub yield_warning_ratio: f64,
    /// Emit explicit large-strain warning when max principal strain exceeds this threshold (default `0.02` = 2%).
    #[serde(default = "default_large_strain_warning")]
    pub large_strain_warning: f64,
    /// Emit automatic geometry fillet (`| bevel(...)`) hint when `max_vm / p99_vm` exceeds this ratio (default `2.5`).
    #[serde(default = "default_singularity_ratio")]
    pub singularity_ratio_threshold: f64,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            linear_solver: LinearSolverMode::Auto,
            direct_dof_limit: default_direct_dof_limit(),
            max_iterations: default_max_iterations(),
            residual_tolerance: default_residual_tol(),
            yield_warning_ratio: default_yield_warning_ratio(),
            large_strain_warning: default_large_strain_warning(),
            singularity_ratio_threshold: default_singularity_ratio(),
        }
    }
}

/// Target response quantity for 3-level Roache `Grid Convergence Index (GCI)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GciTarget {
    #[default]
    MaxDisp,
    P99Vm,
    MaxVm,
    MaxTemp,
}

/// Configuration for 3-level Roache `Grid Convergence Index (GCI)` mesh independence checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GciConfig {
    #[serde(default)]
    pub target: GciTarget,
    #[serde(default = "default_gci_refinement_ratio")]
    pub refinement_ratio: f64,
    #[serde(default = "default_gci_levels")]
    pub levels: usize,
    #[serde(default = "default_gci_target_pct")]
    pub target_gci_pct: f64,
}

impl Default for GciConfig {
    fn default() -> Self {
        Self {
            target: GciTarget::MaxDisp,
            refinement_ratio: default_gci_refinement_ratio(),
            levels: default_gci_levels(),
            target_gci_pct: default_gci_target_pct(),
        }
    }
}

/// Polymorphic `Parametric Sweep` parameter value supporting numeric scalars and categorical
/// identifiers (such as `Solid Preset` names `"al_6061_t6"`, `"steel_a36"`, `"petg_fdm"` or `print_axis`).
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

/// Configuration for single-turn `Parametric Sweep` execution (numeric scalars and categorical
/// values such as `Solid Preset` names in `[sweep.params]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepConfig {
    #[serde(default)]
    pub params: BTreeMap<String, Vec<SweepValue>>,
    #[serde(default = "default_sweep_max_points")]
    pub max_points: usize,
    #[serde(default = "default_true")]
    pub chart: bool,
}

impl Default for SweepConfig {
    fn default() -> Self {
        Self {
            params: BTreeMap::new(),
            max_points: default_sweep_max_points(),
            chart: true,
        }
    }
}

/// Reference Solver & artifact export controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportConfig {
    #[serde(default)]
    pub stl: bool,
    #[serde(default, alias = "inp")]
    pub calculix: bool,
    #[serde(default)]
    pub gmsh_geo: bool,
    #[serde(default = "default_true")]
    pub deformed_preview: bool,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self {
            stl: false,
            calculix: false,
            gmsh_geo: false,
            deformed_preview: true,
        }
    }
}

/// Headless visual chart / heatmap artifact kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChartKind {
    DeformedHeatmap,
    Slice,
    Gci,
    Sweep,
}

/// Headless reporting chart or 2D field slice request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChartSpec {
    pub kind: ChartKind,
    pub name: String,
    #[serde(default)]
    pub format: ChartFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plane: Option<SlicePlane>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<f64>,
    #[serde(default = "default_chart_width")]
    pub width: usize,
    #[serde(default = "default_chart_height")]
    pub height: usize,
}

/// Self-contained FEA `Case Spec` pairing geometry, `Solid Preset` / material properties,
/// non-overlapping surface `Boundary Patches`, optional multi-`Load Cases`, spatial
/// `Physics Hooks`, `Element Mesh` & solver controls, and visual/GCI/sweep targets.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CaseSpec {
    pub name: String,
    /// Declared geometry coordinate unit (default SI `Meter`; overridden by `Forma-Pipe` `units(...)` if present).
    pub unit: LengthUnit,
    /// Effective physics regime (auto-inferred if omitted in source TOML/JSON).
    pub mode: AnalysisMode,
    /// Fallback `Boundary Patch` name assigned to untagged exterior faces (traction-free adiabatic).
    pub default_free_patch: String,
    /// Canonical engineering display unit labels (`mm`, `MPa`, `SF`, `°C`).
    pub display_units: DisplayConventions,
    /// Optional traceability summary populated when this `Case Spec` consumed a `forma.print-handoff.v1` manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub print_handoff: Option<PrintHandoffInfo>,
    pub geometry: GeometrySpec,
    pub material: MaterialSpec,
    #[serde(default)]
    pub thermal: ThermalConfig,
    pub patches: Vec<BoundaryPatchSpec>,
    /// One or more named `Load Cases` sharing the `Element Mesh` and displacement constraint set.
    pub load_cases: Vec<LoadCaseSpec>,
    #[serde(default)]
    pub hooks: Vec<PhysicsHookSpec>,
    #[serde(default)]
    pub mesh: MeshConfig,
    #[serde(default)]
    pub solver: SolverConfig,
    #[serde(default)]
    pub export: ExportConfig,
    #[serde(default)]
    pub charts: Vec<ChartSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gci: Option<GciConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep: Option<SweepConfig>,
}

// ============================================================================
// Raw Deserialization Layer (Minimal ~12-line Shorthands + Explicit Full Tables)
// ============================================================================

#[derive(Debug)]
enum RawGeometryInput {
    InlineScript(String),
    Table(GeometrySpec),
}

impl<'de> Deserialize<'de> for RawGeometryInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct GeometryVisitor;

        impl<'de> Visitor<'de> for GeometryVisitor {
            type Value = RawGeometryInput;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a Forma-Pipe geometry script string or a [geometry] table")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(RawGeometryInput::InlineScript(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(RawGeometryInput::InlineScript(v))
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                GeometrySpec::deserialize(de::value::MapAccessDeserializer::new(map))
                    .map(RawGeometryInput::Table)
            }
        }

        deserializer.deserialize_any(GeometryVisitor)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMaterialTable {
    #[serde(default)]
    preset: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default, alias = "E", alias = "e")]
    youngs_modulus: Option<f64>,
    #[serde(default, alias = "nu", alias = "v")]
    poissons_ratio: Option<f64>,
    #[serde(default, alias = "rho")]
    density: Option<f64>,
    #[serde(
        default,
        alias = "yield_xy",
        alias = "yield_strength",
        alias = "sigma_y",
        alias = "sy"
    )]
    yield_strength_xy: Option<f64>,
    #[serde(default, alias = "yield_z", alias = "sigma_yz", alias = "sy_z")]
    yield_strength_z: Option<f64>,
    #[serde(default, alias = "k")]
    thermal_conductivity: Option<f64>,
    #[serde(default, alias = "alpha", alias = "cte")]
    thermal_expansion: Option<f64>,
    #[serde(default, alias = "t_ref", alias = "T_ref")]
    reference_temperature: Option<f64>,
    #[serde(default)]
    is_fdm: Option<bool>,
    #[serde(default)]
    print_axis: Option<PrintAxis>,
}

#[derive(Debug)]
enum RawMaterialInput {
    PresetName(String),
    Table(RawMaterialTable),
}

impl<'de> Deserialize<'de> for RawMaterialInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct MaterialVisitor;

        impl<'de> Visitor<'de> for MaterialVisitor {
            type Value = RawMaterialInput;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a Solid Preset name (e.g. \"al_6061_t6\", \"pla_fdm\") or a [material] table")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(RawMaterialInput::PresetName(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(RawMaterialInput::PresetName(v))
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                RawMaterialTable::deserialize(de::value::MapAccessDeserializer::new(map))
                    .map(RawMaterialInput::Table)
            }
        }

        deserializer.deserialize_any(MaterialVisitor)
    }
}

#[derive(Debug, Clone)]
enum RawRollerInput {
    Flag(bool),
    Normal([f64; 3]),
}

impl<'de> Deserialize<'de> for RawRollerInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct RollerVisitor;

        impl<'de> Visitor<'de> for RollerVisitor {
            type Value = RawRollerInput;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a boolean (true/false) or a 3D normal vector [nx, ny, nz]")
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Self::Value, E> {
                Ok(RawRollerInput::Flag(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                <[f64; 3]>::deserialize(de::value::SeqAccessDeserializer::new(seq))
                    .map(RawRollerInput::Normal)
            }
        }

        deserializer.deserialize_any(RollerVisitor)
    }
}

#[derive(Debug, Clone)]
enum RawGravityInput {
    Flag(bool),
    Vector([f64; 3]),
}

impl<'de> Deserialize<'de> for RawGravityInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct GravityVisitor;

        impl<'de> Visitor<'de> for GravityVisitor {
            type Value = RawGravityInput;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a boolean (true for [0, 0, -9.80665]) or a 3D acceleration vector [gx, gy, gz]")
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Self::Value, E> {
                Ok(RawGravityInput::Flag(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                <[f64; 3]>::deserialize(de::value::SeqAccessDeserializer::new(seq))
                    .map(RawGravityInput::Vector)
            }
        }

        deserializer.deserialize_any(GravityVisitor)
    }
}

/// Optional displacement component supporting number, expression string, `"free"`/`""`, or JSON `null`.
#[derive(Debug, Clone)]
struct RawDispComp(Option<ScalarExpr>);

impl<'de> Deserialize<'de> for RawDispComp {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = Value::deserialize(deserializer)?;
        match val {
            Value::Null => Ok(RawDispComp(None)),
            Value::String(ref s) if s.trim().is_empty() || s.trim().eq_ignore_ascii_case("free") => {
                Ok(RawDispComp(None))
            }
            other => {
                let expr: ScalarExpr = serde_json::from_value(other).map_err(de::Error::custom)?;
                Ok(RawDispComp(Some(expr)))
            }
        }
    }
}

#[derive(Debug, Clone)]
struct RawDispInput {
    x: Option<ScalarExpr>,
    y: Option<ScalarExpr>,
    z: Option<ScalarExpr>,
}

impl<'de> Deserialize<'de> for RawDispInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct DispMap {
            #[serde(default)]
            x: Option<RawDispComp>,
            #[serde(default)]
            y: Option<RawDispComp>,
            #[serde(default)]
            z: Option<RawDispComp>,
        }

        struct DispVisitor;

        impl<'de> Visitor<'de> for DispVisitor {
            type Value = RawDispInput;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a 3-element array [ux, uy, uz] (use \"free\" or null for unconstrained DOFs) or a table { x, y, z }")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let [dx, dy, dz] =
                    <[RawDispComp; 3]>::deserialize(de::value::SeqAccessDeserializer::new(seq))?;
                Ok(RawDispInput {
                    x: dx.0,
                    y: dy.0,
                    z: dz.0,
                })
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let tbl = DispMap::deserialize(de::value::MapAccessDeserializer::new(map))?;
                Ok(RawDispInput {
                    x: tbl.x.and_then(|c| c.0),
                    y: tbl.y.and_then(|c| c.0),
                    z: tbl.z.and_then(|c| c.0),
                })
            }
        }

        deserializer.deserialize_any(DispVisitor)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawConvectionTable {
    h: ScalarExpr,
    #[serde(alias = "T_inf", alias = "t_ambient", alias = "ambient_temperature")]
    t_inf: ScalarExpr,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBcEntry {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    tag: Option<String>,
    #[serde(default)]
    selector: Option<String>,
    #[serde(default)]
    constraint: Option<MechanicalBc>,
    #[serde(default)]
    thermal: Option<ThermalBc>,
    #[serde(default)]
    fixed: Option<bool>,
    #[serde(default, alias = "symmetry")]
    roller: Option<RawRollerInput>,
    #[serde(default, alias = "displacement")]
    disp: Option<RawDispInput>,
    #[serde(default)]
    ux: Option<ScalarExpr>,
    #[serde(default)]
    uy: Option<ScalarExpr>,
    #[serde(default)]
    uz: Option<ScalarExpr>,
    #[serde(default, alias = "p")]
    pressure: Option<ScalarExpr>,
    #[serde(default)]
    traction: Option<Vec3Expr>,
    #[serde(default, alias = "F")]
    force: Option<[f64; 3]>,
    #[serde(default, alias = "T", alias = "temp")]
    temperature: Option<ScalarExpr>,
    #[serde(default, alias = "q")]
    heat_flux: Option<ScalarExpr>,
    #[serde(default)]
    h: Option<ScalarExpr>,
    #[serde(
        default,
        alias = "T_inf",
        alias = "t_ambient",
        alias = "ambient_temperature"
    )]
    t_inf: Option<ScalarExpr>,
    #[serde(default)]
    convection: Option<RawConvectionTable>,
    #[serde(default)]
    hook: Option<String>,
    // Disallowed point/edge load keys captured explicitly for actionable diagnostics.
    #[serde(default)]
    point: Option<Value>,
    #[serde(default)]
    points: Option<Value>,
    #[serde(default)]
    vertex: Option<Value>,
    #[serde(default)]
    vertices: Option<Value>,
    #[serde(default)]
    node: Option<Value>,
    #[serde(default)]
    nodes: Option<Value>,
    #[serde(default)]
    edge: Option<Value>,
    #[serde(default)]
    edges: Option<Value>,
    #[serde(default)]
    at: Option<Value>,
    #[serde(default)]
    point_load: Option<Value>,
    #[serde(default)]
    edge_load: Option<Value>,
    #[serde(default)]
    concentrated_load: Option<Value>,
    #[serde(default)]
    concentrated_force: Option<Value>,
}

impl RawBcEntry {
    fn check_no_point_or_edge_fields(&self, context: &str) -> Result<()> {
        for (label, val) in [
            ("point", &self.point),
            ("points", &self.points),
            ("vertex", &self.vertex),
            ("vertices", &self.vertices),
            ("node", &self.node),
            ("nodes", &self.nodes),
            ("edge", &self.edge),
            ("edges", &self.edges),
            ("at", &self.at),
            ("point_load", &self.point_load),
            ("edge_load", &self.edge_load),
            ("concentrated_load", &self.concentrated_load),
            ("concentrated_force", &self.concentrated_force),
        ] {
            if val.is_some() {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "{context}.{label} is not allowed: {POINT_EDGE_LOAD_HINT}"
                )));
            }
        }
        if let Some(ref kind_str) = self.kind {
            let low = kind_str.trim().to_ascii_lowercase();
            if matches!(
                low.as_str(),
                "point"
                    | "point_load"
                    | "vertex"
                    | "node"
                    | "nodal"
                    | "edge"
                    | "edge_load"
                    | "concentrated"
            ) {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "{context}.kind = '{kind_str}' is not allowed: {POINT_EDGE_LOAD_HINT}"
                )));
            }
        }
        if let Some(ref sel) = self.selector {
            check_selector_not_point_or_edge(sel, context)?;
        }
        Ok(())
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLoadCaseEntry {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    bc: BTreeMap<String, RawBcEntry>,
    #[serde(default)]
    patch_loads: BTreeMap<String, MechanicalBc>,
    #[serde(default)]
    thermal_bcs: BTreeMap<String, ThermalBc>,
    #[serde(default)]
    body_load: Option<BodyLoadSpec>,
    #[serde(default)]
    gravity: Option<RawGravityInput>,
    #[serde(default)]
    body_force: Option<Vec3Expr>,
    #[serde(default)]
    delta_t: Option<ScalarExpr>,
    #[serde(default, alias = "temperature", alias = "T")]
    prescribed_temperature: Option<ScalarExpr>,
    #[serde(default, alias = "q_dot")]
    volumetric_heat_source: Option<ScalarExpr>,
    // Disallowed point/edge keys inside a load case.
    #[serde(default)]
    point_loads: Option<Value>,
    #[serde(default)]
    point_load: Option<Value>,
    #[serde(default)]
    edge_loads: Option<Value>,
    #[serde(default)]
    edge_load: Option<Value>,
    #[serde(default)]
    concentrated_loads: Option<Value>,
    #[serde(default)]
    nodal_loads: Option<Value>,
}

#[derive(Debug, Default)]
enum RawChartsInput {
    #[default]
    Empty,
    Auto,
    Explicit(Vec<ChartSpec>),
}

impl<'de> Deserialize<'de> for RawChartsInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ChartsVisitor;

        impl<'de> Visitor<'de> for ChartsVisitor {
            type Value = RawChartsInput;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("\"auto\" or an array of [[charts]] entries")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                if v.trim().eq_ignore_ascii_case("auto") {
                    Ok(RawChartsInput::Auto)
                } else {
                    Err(E::custom(format!(
                        "invalid charts value '{v}' (hint: use charts = \"auto\" or [[charts]] entries)"
                    )))
                }
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                Vec::<ChartSpec>::deserialize(de::value::SeqAccessDeserializer::new(seq))
                    .map(RawChartsInput::Explicit)
            }
        }

        deserializer.deserialize_any(ChartsVisitor)
    }
}

#[derive(Debug)]
enum RawPrintHandoffInput {
    Path(String),
    Resolved(PrintHandoffInfo),
}

impl<'de> Deserialize<'de> for RawPrintHandoffInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct PrintHandoffVisitor;

        impl<'de> Visitor<'de> for PrintHandoffVisitor {
            type Value = RawPrintHandoffInput;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a path string to a forma.print-handoff.v1 JSON manifest")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(RawPrintHandoffInput::Path(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(RawPrintHandoffInput::Path(v))
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                PrintHandoffInfo::deserialize(de::value::MapAccessDeserializer::new(map))
                    .map(RawPrintHandoffInput::Resolved)
            }
        }

        deserializer.deserialize_any(PrintHandoffVisitor)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCaseSpec {
    #[serde(default = "default_case_name")]
    name: String,
    #[serde(default)]
    unit: Option<LengthUnit>,
    #[serde(default)]
    mode: Option<AnalysisMode>,
    #[serde(default = "default_free_patch")]
    default_free_patch: String,
    #[serde(default)]
    display_units: Option<Value>,
    #[serde(default)]
    print_handoff: Option<RawPrintHandoffInput>,
    #[serde(default)]
    print_axis: Option<PrintAxis>,
    #[serde(default)]
    geometry: Option<RawGeometryInput>,
    #[serde(default)]
    material: Option<RawMaterialInput>,
    #[serde(default)]
    thermal: ThermalConfig,
    #[serde(default)]
    body_load: Option<BodyLoadSpec>,
    #[serde(default)]
    gravity: Option<RawGravityInput>,
    #[serde(default)]
    body_force: Option<Vec3Expr>,
    #[serde(default)]
    patches: Vec<RawBcEntry>,
    #[serde(default)]
    bc: BTreeMap<String, RawBcEntry>,
    #[serde(default)]
    load_case: BTreeMap<String, RawLoadCaseEntry>,
    #[serde(default)]
    load_cases: Vec<RawLoadCaseEntry>,
    #[serde(default)]
    hooks: Vec<PhysicsHookSpec>,
    #[serde(default)]
    mesh: MeshConfig,
    #[serde(default)]
    solver: SolverConfig,
    #[serde(default)]
    export: ExportConfig,
    #[serde(default)]
    charts: RawChartsInput,
    #[serde(default)]
    gci: Option<GciConfig>,
    #[serde(default)]
    sweep: Option<SweepConfig>,
    // Disallowed top-level point/edge/nodal load keys captured for actionable errors.
    #[serde(default)]
    point_loads: Option<Value>,
    #[serde(default)]
    point_load: Option<Value>,
    #[serde(default)]
    edge_loads: Option<Value>,
    #[serde(default)]
    edge_load: Option<Value>,
    #[serde(default)]
    concentrated_loads: Option<Value>,
    #[serde(default)]
    concentrated_load: Option<Value>,
    #[serde(default)]
    nodal_loads: Option<Value>,
    #[serde(default)]
    nodal_load: Option<Value>,
    #[serde(default)]
    vertex_loads: Option<Value>,
    #[serde(default)]
    vertex_load: Option<Value>,
}

impl<'de> Deserialize<'de> for CaseSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = RawCaseSpec::deserialize(deserializer)?;
        normalize_raw_case_spec(raw, None).map_err(de::Error::custom)
    }
}

// ============================================================================
// Normalization & Validation
// ============================================================================

fn unknown_solid_preset_error(name: &str) -> FeaError {
    FeaError::InvalidCaseSpec(format!(
        "unknown Solid Preset '{name}' (hint: valid presets are {}; or declare [material] with E, nu, rho, yield_xy)",
        solid_preset_names().join(", ")
    ))
}

fn check_selector_not_point_or_edge(sel: &str, context: &str) -> Result<()> {
    let lower = sel.trim().to_ascii_lowercase();
    for bad in ["point(", "vertex(", "node(", "edge("] {
        if lower.contains(bad) {
            return Err(FeaError::InvalidCaseSpec(format!(
                "{context}.selector '{sel}' attempts a non-surface selection: {POINT_EDGE_LOAD_HINT}"
            )));
        }
    }
    Ok(())
}

fn apply_material_table_overrides(spec: &mut MaterialSpec, tbl: &RawMaterialTable) {
    if let Some(ref name) = tbl.name {
        spec.name.clone_from(name);
    }
    if let Some(e) = tbl.youngs_modulus {
        spec.youngs_modulus = e;
    }
    if let Some(nu) = tbl.poissons_ratio {
        spec.poissons_ratio = nu;
    }
    if let Some(rho) = tbl.density {
        spec.density = rho;
    }
    if let Some(yxy) = tbl.yield_strength_xy {
        spec.yield_strength_xy = yxy;
    }
    if let Some(yz) = tbl.yield_strength_z {
        spec.yield_strength_z = Some(yz);
    }
    if let Some(k) = tbl.thermal_conductivity {
        spec.thermal_conductivity = k;
    }
    if let Some(alpha) = tbl.thermal_expansion {
        spec.thermal_expansion = alpha;
    }
    if let Some(t_ref) = tbl.reference_temperature {
        spec.reference_temperature = t_ref;
    }
    if let Some(is_fdm) = tbl.is_fdm {
        spec.is_fdm = is_fdm;
    }
    if let Some(axis) = tbl.print_axis {
        spec.print_axis = axis;
    }
}

fn resolve_handoff_base_material(material_id: &str) -> Result<MaterialSpec> {
    let preset_name = map_print_material_id(material_id)
        .ok_or_else(|| unsupported_print_material_error(material_id))?;
    MaterialSpec::from_preset(preset_name)
}

fn resolve_raw_material(
    raw: Option<RawMaterialInput>,
    top_print_axis: Option<PrintAxis>,
    handoff: Option<&PrintHandoffInfo>,
) -> Result<MaterialSpec> {
    let default_axis = handoff.map(|h| h.print_axis);
    match raw {
        None => {
            let Some(h) = handoff else {
                return Err(FeaError::InvalidCaseSpec(
                    "Case Spec is missing required field 'material' (hint: set material = \"al_6061_t6\" or supply 'print_handoff')"
                        .into(),
                ));
            };
            let mut spec = resolve_handoff_base_material(&h.material_id)?;
            spec.print_axis = top_print_axis.unwrap_or(h.print_axis);
            Ok(spec)
        }
        Some(RawMaterialInput::PresetName(preset_name)) => {
            let mut spec = MaterialSpec::from_preset(&preset_name)?;
            if let Some(ax) = top_print_axis.or(default_axis) {
                spec.print_axis = ax;
            }
            Ok(spec)
        }
        Some(RawMaterialInput::Table(tbl)) => {
            if top_print_axis.is_some() && tbl.print_axis.is_some() {
                return Err(FeaError::InvalidCaseSpec(
                    "cannot specify both top-level 'print_axis' and 'material.print_axis'".into(),
                ));
            }
            let explicit_axis = tbl.print_axis.or(top_print_axis);
            if let Some(ref preset_name) = tbl.preset {
                let mut spec = MaterialSpec::from_preset(preset_name)?;
                apply_material_table_overrides(&mut spec, &tbl);
                if let Some(ax) = explicit_axis.or(default_axis) {
                    spec.print_axis = ax;
                }
                Ok(spec)
            } else {
                let has_custom_core = tbl.youngs_modulus.is_some()
                    || tbl.poissons_ratio.is_some()
                    || tbl.density.is_some()
                    || tbl.yield_strength_xy.is_some();
                if !has_custom_core {
                    if let Some(h) = handoff {
                        let mut spec = resolve_handoff_base_material(&h.material_id)?;
                        apply_material_table_overrides(&mut spec, &tbl);
                        spec.print_axis = explicit_axis.unwrap_or(h.print_axis);
                        return Ok(spec);
                    }
                }
                let missing_hint = format!(
                    "[material] requires 'E' (youngs_modulus), 'nu' (poissons_ratio), 'rho' (density), and 'yield_xy' (hint: or use a built-in Solid Preset like material = \"al_6061_t6\"; valid presets: {})",
                    solid_preset_names().join(", ")
                );
                let youngs_modulus = tbl
                    .youngs_modulus
                    .ok_or_else(|| FeaError::InvalidCaseSpec(missing_hint.clone()))?;
                let poissons_ratio = tbl
                    .poissons_ratio
                    .ok_or_else(|| FeaError::InvalidCaseSpec(missing_hint.clone()))?;
                let density = tbl
                    .density
                    .ok_or_else(|| FeaError::InvalidCaseSpec(missing_hint.clone()))?;
                let yield_strength_xy = tbl
                    .yield_strength_xy
                    .ok_or(FeaError::InvalidCaseSpec(missing_hint))?;
                let is_fdm = tbl.is_fdm.unwrap_or(tbl.yield_strength_z.is_some());
                Ok(MaterialSpec {
                    name: tbl.name.unwrap_or_else(default_material_name),
                    preset: None,
                    youngs_modulus,
                    poissons_ratio,
                    density,
                    yield_strength_xy,
                    yield_strength_z: tbl.yield_strength_z,
                    thermal_conductivity: tbl.thermal_conductivity.unwrap_or_else(default_solid_k),
                    thermal_expansion: tbl.thermal_expansion.unwrap_or_else(default_solid_alpha),
                    reference_temperature: tbl.reference_temperature.unwrap_or_else(default_t_ref),
                    is_fdm,
                    print_axis: explicit_axis.or(default_axis).unwrap_or_default(),
                })
            }
        }
    }
}

fn resolve_body_load(
    body_load: Option<BodyLoadSpec>,
    gravity: Option<RawGravityInput>,
    body_force: Option<Vec3Expr>,
    context: &str,
) -> Result<BodyLoadSpec> {
    let mut resolved = body_load.unwrap_or_default();
    if let Some(g_in) = gravity {
        if resolved.gravity.is_some() {
            return Err(FeaError::InvalidCaseSpec(format!(
                "{context} cannot specify both 'gravity' and 'body_load.gravity'"
            )));
        }
        match g_in {
            RawGravityInput::Flag(true) => resolved.gravity = Some(STANDARD_GRAVITY_Z),
            RawGravityInput::Flag(false) => {}
            RawGravityInput::Vector(v) => resolved.gravity = Some(v),
        }
    }
    if let Some(bf) = body_force {
        if resolved.body_force.is_some() {
            return Err(FeaError::InvalidCaseSpec(format!(
                "{context} cannot specify both 'body_force' and 'body_load.body_force'"
            )));
        }
        resolved.body_force = Some(bf);
    }
    Ok(resolved)
}

fn parse_raw_bc_mechanics_and_thermal(
    entry: &RawBcEntry,
    context: &str,
) -> Result<(Option<MechanicalBc>, Option<ThermalBc>)> {
    entry.check_no_point_or_edge_fields(context)?;

    let mut mech_candidates: Vec<MechanicalBc> = Vec::new();
    if let Some(ref c) = entry.constraint {
        mech_candidates.push(c.clone());
    }
    if let Some(ref kind_str) = entry.kind {
        match kind_str.trim().to_ascii_lowercase().as_str() {
            "fixed" => mech_candidates.push(MechanicalBc::Fixed),
            "roller" | "symmetry" => mech_candidates.push(MechanicalBc::Roller { normal: None }),
            other => {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "{context}.kind = '{other}' is unsupported (expected 'fixed', 'roller', or 'symmetry', or use explicit constraint/load fields)"
                )));
            }
        }
    }
    if entry.fixed == Some(true) {
        mech_candidates.push(MechanicalBc::Fixed);
    }
    if let Some(ref roller) = entry.roller {
        match roller {
            RawRollerInput::Flag(true) => mech_candidates.push(MechanicalBc::Roller { normal: None }),
            RawRollerInput::Flag(false) => {}
            RawRollerInput::Normal(n) => {
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if !len.is_finite() || len <= 1e-12 {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "{context}.roller normal must be a finite non-zero 3D vector"
                    )));
                }
                mech_candidates.push(MechanicalBc::Roller {
                    normal: Some([n[0] / len, n[1] / len, n[2] / len]),
                });
            }
        }
    }

    let has_scalar_disp = entry.ux.is_some() || entry.uy.is_some() || entry.uz.is_some();
    if entry.disp.is_some() && has_scalar_disp {
        return Err(FeaError::InvalidCaseSpec(format!(
            "{context} cannot specify 'disp' together with 'ux'/'uy'/'uz'"
        )));
    }
    if let Some(ref d) = entry.disp {
        if d.x.is_none() && d.y.is_none() && d.z.is_none() {
            return Err(FeaError::InvalidCaseSpec(format!(
                "{context}.disp must constrain at least one DOF (x, y, or z)"
            )));
        }
        mech_candidates.push(MechanicalBc::Displacement {
            x: d.x.clone(),
            y: d.y.clone(),
            z: d.z.clone(),
        });
    } else if has_scalar_disp {
        mech_candidates.push(MechanicalBc::Displacement {
            x: entry.ux.clone(),
            y: entry.uy.clone(),
            z: entry.uz.clone(),
        });
    }

    if let Some(ref p) = entry.pressure {
        mech_candidates.push(MechanicalBc::Pressure { value: p.clone() });
    }
    if let Some(ref t) = entry.traction {
        mech_candidates.push(MechanicalBc::Traction { value: t.clone() });
    }
    if let Some(f) = entry.force {
        mech_candidates.push(MechanicalBc::Force { value: f });
    }

    if mech_candidates.len() > 1 {
        return Err(FeaError::InvalidCaseSpec(format!(
            "{context} declares multiple conflicting mechanical BCs (choose one of: fixed, roller/symmetry, disp/ux..uz, pressure, traction, or force)"
        )));
    }
    let mechanical = mech_candidates.into_iter().next();

    let mut thermal_candidates: Vec<ThermalBc> = Vec::new();
    if let Some(ref th) = entry.thermal {
        thermal_candidates.push(th.clone());
    }
    if let Some(ref temp) = entry.temperature {
        thermal_candidates.push(ThermalBc::Temperature {
            value: temp.clone(),
        });
    }
    if let Some(ref q) = entry.heat_flux {
        thermal_candidates.push(ThermalBc::HeatFlux { value: q.clone() });
    }
    if let Some(ref conv) = entry.convection {
        if entry.h.is_some() || entry.t_inf.is_some() {
            return Err(FeaError::InvalidCaseSpec(format!(
                "{context} cannot specify 'convection' table together with 'h' or 'T_inf'"
            )));
        }
        thermal_candidates.push(ThermalBc::Convection {
            h: conv.h.clone(),
            t_inf: conv.t_inf.clone(),
        });
    } else if entry.h.is_some() || entry.t_inf.is_some() {
        let h = entry.h.clone().ok_or_else(|| {
            FeaError::InvalidCaseSpec(format!(
                "{context} specifies 'T_inf' without convection coefficient 'h' (hint: set both h and T_inf in SI W/(m^2*K) and K)"
            ))
        })?;
        let t_inf = entry.t_inf.clone().ok_or_else(|| {
            FeaError::InvalidCaseSpec(format!(
                "{context} specifies convection coefficient 'h' without 'T_inf' (hint: set both h and T_inf in SI W/(m^2*K) and K)"
            ))
        })?;
        thermal_candidates.push(ThermalBc::Convection { h, t_inf });
    }

    if thermal_candidates.len() > 1 {
        return Err(FeaError::InvalidCaseSpec(format!(
            "{context} declares multiple conflicting thermal BCs (choose one of: T/temperature, q/heat_flux, or h+T_inf convection)"
        )));
    }
    let thermal = thermal_candidates.into_iter().next();

    Ok((mechanical, thermal))
}

fn normalize_raw_case_spec(raw: RawCaseSpec, base_dir: Option<&Path>) -> Result<CaseSpec> {
    let display_units = resolve_display_units(raw.display_units.as_ref())?;
    for (label, val) in [
        ("point_loads", &raw.point_loads),
        ("point_load", &raw.point_load),
        ("edge_loads", &raw.edge_loads),
        ("edge_load", &raw.edge_load),
        ("concentrated_loads", &raw.concentrated_loads),
        ("concentrated_load", &raw.concentrated_load),
        ("nodal_loads", &raw.nodal_loads),
        ("nodal_load", &raw.nodal_load),
        ("vertex_loads", &raw.vertex_loads),
        ("vertex_load", &raw.vertex_load),
    ] {
        if val.is_some() {
            return Err(FeaError::InvalidCaseSpec(format!(
                "top-level '{label}' is not allowed: {POINT_EDGE_LOAD_HINT}"
            )));
        }
    }

    let (print_handoff, handoff_unit) = match raw.print_handoff {
        Some(RawPrintHandoffInput::Path(path_str)) => {
            let resolved = load_print_handoff(&path_str, base_dir)?;
            (Some(resolved.info), Some(resolved.unit))
        }
        Some(RawPrintHandoffInput::Resolved(info)) => {
            let u = if info.units.trim() == crate::handoff::PRINT_HANDOFF_UNITS_MM {
                LengthUnit::Millimeter
            } else {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "unsupported print_handoff units '{}' (expected '{}')",
                    info.units,
                    crate::handoff::PRINT_HANDOFF_UNITS_MM
                )));
            };
            (Some(info), Some(u))
        }
        None => (None, None),
    };

    let (geometry, unit) = match raw.geometry {
        Some(RawGeometryInput::InlineScript(script)) => (
            GeometrySpec {
                script: Some(script),
                script_file: None,
                stl_file: None,
                dialect: ScriptDialect::Pipe,
                part: None,
            },
            raw.unit.or(handoff_unit).unwrap_or_default(),
        ),
        Some(RawGeometryInput::Table(tbl)) => (tbl, raw.unit.or(handoff_unit).unwrap_or_default()),
        None => {
            let Some(ref h) = print_handoff else {
                return Err(FeaError::InvalidCaseSpec(
                    "Case Spec is missing required field 'geometry' (hint: set geometry = '''...''', [geometry], or 'print_handoff')"
                        .into(),
                ));
            };
            let hu = handoff_unit.unwrap_or(LengthUnit::Millimeter);
            if let Some(declared) = raw.unit {
                if declared != hu {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "Case Spec declares unit = '{}' which conflicts with print_handoff units = '{}'",
                        declared.symbol(),
                        hu.symbol()
                    )));
                }
            }
            (
                GeometrySpec {
                    script: None,
                    script_file: None,
                    stl_file: Some(h.mesh_path.clone()),
                    dialect: ScriptDialect::Pipe,
                    part: None,
                },
                hu,
            )
        }
    };

    let material = resolve_raw_material(raw.material, raw.print_axis, print_handoff.as_ref())?;
    let base_body_load = resolve_body_load(raw.body_load, raw.gravity, raw.body_force, "top-level")?;

    // Collect top-level Boundary Patches (from both `[[patches]]` and `[bc.<name>]`).
    let mut patches: Vec<BoundaryPatchSpec> = Vec::new();
    let mut patch_index_by_name: BTreeMap<String, usize> = BTreeMap::new();
    let mut top_level_patch_loads: BTreeMap<String, MechanicalBc> = BTreeMap::new();
    let mut base_thermal_bcs: BTreeMap<String, ThermalBc> = BTreeMap::new();
    let mut explicit_patch_hook_refs: Vec<(String, String)> = Vec::new();

    let mut register_base_entry = |name: String, entry: RawBcEntry, context: &str| -> Result<()> {
        if !is_valid_identifier(&name) {
            return Err(FeaError::InvalidCaseSpec(format!(
                "Boundary Patch name '{name}' must be a non-empty ASCII identifier ([A-Za-z0-9_-])"
            )));
        }
        if patch_index_by_name.contains_key(&name) {
            return Err(FeaError::InvalidCaseSpec(format!(
                "duplicate Boundary Patch name '{name}'"
            )));
        }
        let (mech, therm) = parse_raw_bc_mechanics_and_thermal(&entry, context)?;
        if let Some(hook_name) = entry.hook {
            explicit_patch_hook_refs.push((name.clone(), hook_name));
        }
        let constraint = match mech {
            Some(bc) if bc.is_constraint() => Some(bc),
            Some(bc) => {
                top_level_patch_loads.insert(name.clone(), bc);
                None
            }
            None => None,
        };
        if let Some(ref tbc) = therm {
            base_thermal_bcs.insert(name.clone(), tbc.clone());
        }
        let idx = patches.len();
        patch_index_by_name.insert(name.clone(), idx);
        patches.push(BoundaryPatchSpec {
            name,
            tag: entry.tag,
            selector: entry.selector,
            constraint,
            thermal: therm,
        });
        Ok(())
    };

    for (i, entry) in raw.patches.into_iter().enumerate() {
        let name = entry.name.clone().ok_or_else(|| {
            FeaError::InvalidCaseSpec(format!("patches[{i}] is missing required field 'name'"))
        })?;
        let ctx = format!("patches['{name}']");
        register_base_entry(name, entry, &ctx)?;
    }

    for (name, entry) in raw.bc {
        let ctx = format!("bc.{name}");
        register_base_entry(name, entry, &ctx)?;
    }

    // Build Load Cases (either explicit `[load_case.<name>]` / `[[load_cases]]`, or single `"default"`).
    let has_explicit_load_cases = !raw.load_case.is_empty() || !raw.load_cases.is_empty();
    let mut load_cases: Vec<LoadCaseSpec> = Vec::new();

    if has_explicit_load_cases {
        if !top_level_patch_loads.is_empty() {
            return Err(FeaError::InvalidCaseSpec(
                "cannot mix top-level patch mechanical loads in [bc.<patch>] with explicit [load_case.*] blocks (hint: place shared constraints in [bc.<patch>] and per-case loads inside [load_case.<name>.bc.<patch>])".into(),
            ));
        }

        let mut raw_lcs: Vec<(String, RawLoadCaseEntry)> = Vec::new();
        for (i, lc) in raw.load_cases.into_iter().enumerate() {
            let name = lc.name.clone().ok_or_else(|| {
                FeaError::InvalidCaseSpec(format!("load_cases[{i}] is missing required field 'name'"))
            })?;
            raw_lcs.push((name, lc));
        }
        for (name, lc) in raw.load_case {
            raw_lcs.push((name, lc));
        }

        let mut lc_names: BTreeSet<String> = BTreeSet::new();
        for (lc_name, lc) in raw_lcs {
            if !is_valid_identifier(&lc_name) {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "Load Case name '{lc_name}' must be a non-empty ASCII identifier ([A-Za-z0-9_-])"
                )));
            }
            if !lc_names.insert(lc_name.clone()) {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "duplicate Load Case name '{lc_name}'"
                )));
            }
            for (label, val) in [
                ("point_loads", &lc.point_loads),
                ("point_load", &lc.point_load),
                ("edge_loads", &lc.edge_loads),
                ("edge_load", &lc.edge_load),
                ("concentrated_loads", &lc.concentrated_loads),
                ("nodal_loads", &lc.nodal_loads),
            ] {
                if val.is_some() {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "load_case.{lc_name}.{label} is not allowed: {POINT_EDGE_LOAD_HINT}"
                    )));
                }
            }

            let mut patch_loads = lc.patch_loads;
            for (pname, bc) in &patch_loads {
                if bc.is_constraint() {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "load_case.{lc_name}.patch_loads.{pname} cannot declare a displacement constraint (hint: displacement constraints are shared across all Load Cases and must be placed in top-level [bc.{pname}])"
                    )));
                }
                if !patch_index_by_name.contains_key(pname) {
                    if !is_valid_identifier(pname) {
                        return Err(FeaError::InvalidCaseSpec(format!(
                            "Boundary Patch name '{pname}' in load_case.{lc_name} must be a valid ASCII identifier"
                        )));
                    }
                    let idx = patches.len();
                    patch_index_by_name.insert(pname.clone(), idx);
                    patches.push(BoundaryPatchSpec {
                        name: pname.clone(),
                        tag: None,
                        selector: None,
                        constraint: None,
                        thermal: None,
                    });
                }
            }

            let mut thermal_bcs = base_thermal_bcs.clone();
            for (pname, tbc) in lc.thermal_bcs {
                if !patch_index_by_name.contains_key(&pname) {
                    let idx = patches.len();
                    patch_index_by_name.insert(pname.clone(), idx);
                    patches.push(BoundaryPatchSpec {
                        name: pname.clone(),
                        tag: None,
                        selector: None,
                        constraint: None,
                        thermal: None,
                    });
                }
                thermal_bcs.insert(pname, tbc);
            }

            for (pname, entry) in lc.bc {
                let ctx = format!("load_case.{lc_name}.bc.{pname}");
                let (mech, therm) = parse_raw_bc_mechanics_and_thermal(&entry, &ctx)?;
                if !patch_index_by_name.contains_key(&pname) {
                    if !is_valid_identifier(&pname) {
                        return Err(FeaError::InvalidCaseSpec(format!(
                            "Boundary Patch name '{pname}' in {ctx} must be a valid ASCII identifier"
                        )));
                    }
                    let idx = patches.len();
                    patch_index_by_name.insert(pname.clone(), idx);
                    patches.push(BoundaryPatchSpec {
                        name: pname.clone(),
                        tag: entry.tag,
                        selector: entry.selector,
                        constraint: None,
                        thermal: None,
                    });
                } else if entry.tag.is_some() || entry.selector.is_some() {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "{ctx} cannot redefine 'tag' or 'selector' on already-declared patch '{pname}'"
                    )));
                }

                if let Some(bc) = mech {
                    if bc.is_constraint() {
                        return Err(FeaError::InvalidCaseSpec(format!(
                            "{ctx} cannot declare a displacement constraint (hint: displacement constraints are shared across all Load Cases and must be placed in top-level [bc.{pname}])"
                        )));
                    }
                    if patch_loads.insert(pname.clone(), bc).is_some() {
                        return Err(FeaError::InvalidCaseSpec(format!(
                            "{ctx} duplicates a mechanical load already defined on patch '{pname}'"
                        )));
                    }
                }
                if let Some(tbc) = therm {
                    thermal_bcs.insert(pname, tbc);
                }
            }

            let lc_body_raw = resolve_body_load(
                lc.body_load,
                lc.gravity,
                lc.body_force,
                &format!("load_case.{lc_name}"),
            )?;
            let body_load = BodyLoadSpec {
                gravity: lc_body_raw.gravity.or(base_body_load.gravity),
                body_force: lc_body_raw
                    .body_force
                    .or_else(|| base_body_load.body_force.clone()),
            };

            load_cases.push(LoadCaseSpec {
                name: lc_name,
                description: lc.description,
                patch_loads,
                thermal_bcs,
                body_load,
                delta_t: lc.delta_t.or_else(|| raw.thermal.delta_t.clone()),
                prescribed_temperature: lc
                    .prescribed_temperature
                    .or_else(|| raw.thermal.prescribed_temperature.clone()),
                volumetric_heat_source: lc
                    .volumetric_heat_source
                    .or_else(|| raw.thermal.volumetric_heat_source.clone()),
            });
        }
    } else {
        load_cases.push(LoadCaseSpec {
            name: "default".to_string(),
            description: None,
            patch_loads: top_level_patch_loads,
            thermal_bcs: base_thermal_bcs,
            body_load: base_body_load,
            delta_t: raw.thermal.delta_t.clone(),
            prescribed_temperature: raw.thermal.prescribed_temperature.clone(),
            volumetric_heat_source: raw.thermal.volumetric_heat_source.clone(),
        });
    }

    // Bind explicit `[bc.<patch>] hook = "..."` references and apply `[[hooks]]` onto patches / load cases.
    let hooks = raw.hooks;
    let hook_map: BTreeMap<&str, &PhysicsHookSpec> =
        hooks.iter().map(|h| (h.name.as_str(), h)).collect();
    for (pname, hname) in explicit_patch_hook_refs {
        let Some(hook) = hook_map.get(hname.as_str()) else {
            return Err(FeaError::InvalidCaseSpec(format!(
                "Boundary Patch '{pname}' references unknown Physics Hook '{hname}'"
            )));
        };
        if let Some(ref target_patch) = hook.patch {
            if target_patch != &pname {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "Boundary Patch '{pname}' references Physics Hook '{hname}' which targets patch '{target_patch}'"
                )));
            }
        }
    }

    apply_hooks_to_spec(&hooks, &mut patches, &mut patch_index_by_name, &mut load_cases)?;

    // Infer analysis mode if not explicitly declared.
    let has_mech = patches.iter().any(|p| p.constraint.is_some())
        || load_cases.iter().any(LoadCaseSpec::has_mechanical_load);
    let has_therm = patches.iter().any(|p| p.thermal.is_some())
        || raw.thermal.has_thermal_driver()
        || load_cases.iter().any(LoadCaseSpec::has_thermal_load)
        || hooks.iter().any(|h| h.field.is_thermal());

    let mode = raw.mode.unwrap_or(match (has_mech, has_therm) {
        (true, true) => AnalysisMode::ThermoElastic,
        (false, true) => AnalysisMode::Thermal,
        _ => AnalysisMode::Structural,
    });

    let charts = match raw.charts {
        RawChartsInput::Empty => Vec::new(),
        RawChartsInput::Explicit(v) => v,
        RawChartsInput::Auto => auto_charts(mode, raw.gci.is_some(), raw.sweep.is_some()),
    };

    let spec = CaseSpec {
        name: raw.name,
        unit,
        mode,
        default_free_patch: raw.default_free_patch,
        display_units,
        print_handoff,
        geometry,
        material,
        thermal: raw.thermal,
        patches,
        load_cases,
        hooks,
        mesh: raw.mesh,
        solver: raw.solver,
        export: raw.export,
        charts,
        gci: raw.gci,
        sweep: raw.sweep,
    };
    spec.validate()?;
    Ok(spec)
}

fn apply_hooks_to_spec(
    hooks: &[PhysicsHookSpec],
    patches: &mut Vec<BoundaryPatchSpec>,
    patch_index_by_name: &mut BTreeMap<String, usize>,
    load_cases: &mut [LoadCaseSpec],
) -> Result<()> {
    for h in hooks {
        let sexpr = ScalarExpr::Expr {
            expr: h.expr.clone(),
            params: h.params.clone(),
        };

        if h.field.requires_patch() {
            let Some(ref pname) = h.patch else {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "Physics Hook '{}' with surface field {:?} must specify 'patch'",
                    h.name, h.field
                )));
            };
            if !patch_index_by_name.contains_key(pname) {
                if !is_valid_identifier(pname) {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "Physics Hook '{}' targets invalid Boundary Patch name '{pname}'",
                        h.name
                    )));
                }
                let idx = patches.len();
                patch_index_by_name.insert(pname.clone(), idx);
                patches.push(BoundaryPatchSpec {
                    name: pname.clone(),
                    tag: None,
                    selector: None,
                    constraint: None,
                    thermal: None,
                });
            }

            match h.field {
                FeaHookField::DisplacementX
                | FeaHookField::DisplacementY
                | FeaHookField::DisplacementZ => {
                    if h.load_case.is_some() {
                        return Err(FeaError::InvalidCaseSpec(format!(
                            "Physics Hook '{}' sets a displacement constraint and cannot be scoped to a single load_case",
                            h.name
                        )));
                    }
                    let pi = patch_index_by_name[pname];
                    let patch = &mut patches[pi];
                    let (mut dx, mut dy, mut dz) = match patch.constraint.take() {
                        None => (None, None, None),
                        Some(MechanicalBc::Displacement { x, y, z }) => (x, y, z),
                        Some(_) => {
                            return Err(FeaError::InvalidCaseSpec(format!(
                                "Physics Hook '{}' conflicts with existing mechanical constraint on patch '{pname}'",
                                h.name
                            )));
                        }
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
                FeaHookField::Pressure => {
                    for lc in target_load_cases_mut(load_cases, h.load_case.as_deref(), &h.name)? {
                        if lc.patch_loads.contains_key(pname) {
                            return Err(FeaError::InvalidCaseSpec(format!(
                                "Physics Hook '{}' conflicts with existing mechanical load on patch '{pname}' in Load Case '{}'",
                                h.name, lc.name
                            )));
                        }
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
                    for lc in target_load_cases_mut(load_cases, h.load_case.as_deref(), &h.name)? {
                        let mut comps = match lc.patch_loads.get(pname) {
                            None => [
                                ScalarExpr::Constant(0.0),
                                ScalarExpr::Constant(0.0),
                                ScalarExpr::Constant(0.0),
                            ],
                            Some(MechanicalBc::Traction { value }) => value.components(),
                            Some(_) => {
                                return Err(FeaError::InvalidCaseSpec(format!(
                                    "Physics Hook '{}' conflicts with non-traction mechanical load on patch '{pname}' in Load Case '{}'",
                                    h.name, lc.name
                                )));
                            }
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
                    for lc in target_load_cases_mut(load_cases, h.load_case.as_deref(), &h.name)? {
                        lc.thermal_bcs.insert(
                            pname.clone(),
                            ThermalBc::Temperature {
                                value: sexpr.clone(),
                            },
                        );
                    }
                }
                FeaHookField::HeatFlux => {
                    for lc in target_load_cases_mut(load_cases, h.load_case.as_deref(), &h.name)? {
                        lc.thermal_bcs.insert(
                            pname.clone(),
                            ThermalBc::HeatFlux {
                                value: sexpr.clone(),
                            },
                        );
                    }
                }
                FeaHookField::ConvectionH | FeaHookField::ConvectionTInf => {
                    for lc in target_load_cases_mut(load_cases, h.load_case.as_deref(), &h.name)? {
                        let existing = lc.thermal_bcs.get(pname).cloned();
                        let updated = match (h.field, existing) {
                            (FeaHookField::ConvectionH, Some(ThermalBc::Convection { t_inf, .. })) => {
                                ThermalBc::Convection {
                                    h: sexpr.clone(),
                                    t_inf,
                                }
                            }
                            (
                                FeaHookField::ConvectionTInf,
                                Some(ThermalBc::Convection { h: hh, .. }),
                            ) => ThermalBc::Convection {
                                h: hh,
                                t_inf: sexpr.clone(),
                            },
                            (FeaHookField::ConvectionH, None) => ThermalBc::Convection {
                                h: sexpr.clone(),
                                t_inf: ScalarExpr::Constant(DEFAULT_REFERENCE_TEMPERATURE_K),
                            },
                            (FeaHookField::ConvectionTInf, None) => {
                                return Err(FeaError::InvalidCaseSpec(format!(
                                    "Physics Hook '{}' sets convection_t_inf on patch '{pname}' without convection coefficient 'h'",
                                    h.name
                                )));
                            }
                            _ => {
                                return Err(FeaError::InvalidCaseSpec(format!(
                                    "Physics Hook '{}' conflicts with non-convection thermal BC on patch '{pname}'",
                                    h.name
                                )));
                            }
                        };
                        lc.thermal_bcs.insert(pname.clone(), updated);
                    }
                }
                _ => {}
            }
        } else {
            if h.patch.is_some() {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "volumetric Physics Hook '{}' ({:?}) must not specify a surface 'patch'",
                    h.name, h.field
                )));
            }
            for lc in target_load_cases_mut(load_cases, h.load_case.as_deref(), &h.name)? {
                match h.field {
                    FeaHookField::BodyForceX
                    | FeaHookField::BodyForceY
                    | FeaHookField::BodyForceZ => {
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
                    FeaHookField::HeatSource => {
                        lc.volumetric_heat_source = Some(sexpr.clone());
                    }
                    FeaHookField::DeltaT => {
                        lc.delta_t = Some(sexpr.clone());
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn target_load_cases_mut<'a>(
    load_cases: &'a mut [LoadCaseSpec],
    lc_filter: Option<&str>,
    hook_name: &str,
) -> Result<Vec<&'a mut LoadCaseSpec>> {
    if let Some(target_name) = lc_filter {
        let matched: Vec<&mut LoadCaseSpec> = load_cases
            .iter_mut()
            .filter(|lc| lc.name == target_name)
            .collect();
        if matched.is_empty() {
            return Err(FeaError::InvalidCaseSpec(format!(
                "Physics Hook '{hook_name}' references unknown Load Case '{target_name}'"
            )));
        }
        Ok(matched)
    } else {
        Ok(load_cases.iter_mut().collect())
    }
}

fn auto_charts(mode: AnalysisMode, has_gci: bool, has_sweep: bool) -> Vec<ChartSpec> {
    let mut charts = Vec::new();
    match mode {
        AnalysisMode::Structural => {
            charts.push(ChartSpec {
                kind: ChartKind::DeformedHeatmap,
                name: "deformed_von_mises".to_string(),
                format: ChartFormat::Png,
                field: Some("von_mises".to_string()),
                plane: None,
                offset: None,
                width: default_chart_width(),
                height: default_chart_height(),
            });
            charts.push(ChartSpec {
                kind: ChartKind::Slice,
                name: "midplane_von_mises".to_string(),
                format: ChartFormat::Both,
                field: Some("von_mises".to_string()),
                plane: Some(SlicePlane::Xz),
                offset: None,
                width: default_chart_width(),
                height: default_chart_height(),
            });
        }
        AnalysisMode::Thermal => {
            charts.push(ChartSpec {
                kind: ChartKind::DeformedHeatmap,
                name: "temperature_heatmap".to_string(),
                format: ChartFormat::Png,
                field: Some("temperature".to_string()),
                plane: None,
                offset: None,
                width: default_chart_width(),
                height: default_chart_height(),
            });
            charts.push(ChartSpec {
                kind: ChartKind::Slice,
                name: "midplane_temperature".to_string(),
                format: ChartFormat::Both,
                field: Some("temperature".to_string()),
                plane: Some(SlicePlane::Xz),
                offset: None,
                width: default_chart_width(),
                height: default_chart_height(),
            });
        }
        AnalysisMode::ThermoElastic => {
            charts.push(ChartSpec {
                kind: ChartKind::DeformedHeatmap,
                name: "deformed_von_mises".to_string(),
                format: ChartFormat::Png,
                field: Some("von_mises".to_string()),
                plane: None,
                offset: None,
                width: default_chart_width(),
                height: default_chart_height(),
            });
            charts.push(ChartSpec {
                kind: ChartKind::Slice,
                name: "midplane_temperature".to_string(),
                format: ChartFormat::Both,
                field: Some("temperature".to_string()),
                plane: Some(SlicePlane::Xz),
                offset: None,
                width: default_chart_width(),
                height: default_chart_height(),
            });
        }
    }
    if has_gci {
        charts.push(ChartSpec {
            kind: ChartKind::Gci,
            name: "gci_convergence".to_string(),
            format: ChartFormat::Both,
            field: None,
            plane: None,
            offset: None,
            width: default_chart_width(),
            height: default_chart_height(),
        });
    }
    if has_sweep {
        charts.push(ChartSpec {
            kind: ChartKind::Sweep,
            name: "parametric_sweep".to_string(),
            format: ChartFormat::Both,
            field: None,
            plane: None,
            offset: None,
            width: default_chart_width(),
            height: default_chart_height(),
        });
    }
    charts
}

impl CaseSpec {
    /// Parse and validate a `CaseSpec` from a TOML string (resolving relative `print_handoff`
    /// paths against the current working directory).
    pub fn from_toml_str(input: &str) -> Result<Self> {
        Self::from_toml_str_with_base_dir(input, None)
    }

    /// Parse and validate a `CaseSpec` from a TOML string, resolving relative `print_handoff`
    /// paths against `base_dir` when provided.
    pub fn from_toml_str_with_base_dir(input: &str, base_dir: Option<&Path>) -> Result<Self> {
        let val = parse_toml(input)?;
        let raw: RawCaseSpec = serde_json::from_value(val).map_err(|e| {
            FeaError::InvalidCaseSpec(format!(
                "failed to parse TOML Case Spec: {e} (hint: run `forma-fea spec` for valid syntax)"
            ))
        })?;
        normalize_raw_case_spec(raw, base_dir)
    }

    /// Parse and validate a `CaseSpec` from a JSON string (resolving relative `print_handoff`
    /// paths against the current working directory).
    pub fn from_json_str(input: &str) -> Result<Self> {
        Self::from_json_str_with_base_dir(input, None)
    }

    /// Parse and validate a `CaseSpec` from a JSON string, resolving relative `print_handoff`
    /// paths against `base_dir` when provided.
    pub fn from_json_str_with_base_dir(input: &str, base_dir: Option<&Path>) -> Result<Self> {
        let raw: RawCaseSpec = serde_json::from_str(input).map_err(|e| {
            FeaError::InvalidCaseSpec(format!(
                "failed to parse JSON Case Spec: {e} (hint: run `forma-fea spec` for valid syntax)"
            ))
        })?;
        normalize_raw_case_spec(raw, base_dir)
    }

    /// Auto-detect JSON (`{...}`) vs TOML, parse, and validate.
    pub fn from_str_auto(input: &str) -> Result<Self> {
        Self::from_str_auto_with_base_dir(input, None)
    }

    /// Auto-detect JSON (`{...}`) vs TOML, parse, and validate with an optional base directory.
    pub fn from_str_auto_with_base_dir(input: &str, base_dir: Option<&Path>) -> Result<Self> {
        let trimmed = input.trim_start_matches('\u{feff}').trim_start();
        if trimmed.starts_with('{') {
            Self::from_json_str_with_base_dir(input, base_dir)
        } else {
            Self::from_toml_str_with_base_dir(input, base_dir)
        }
    }

    /// Load and validate a `CaseSpec` from a `.toml` or `.json` file on disk,
    /// resolving relative `print_handoff` paths against the Case Spec file's parent directory.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let base_dir = path.parent().filter(|p| !p.as_os_str().is_empty());
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("json") => Self::from_json_str_with_base_dir(&text, base_dir),
            Some("toml") => Self::from_toml_str_with_base_dir(&text, base_dir),
            _ => Self::from_str_auto_with_base_dir(&text, base_dir),
        }
    }

    /// Compile all named `Physics Hooks` declared in `self.hooks`.
    pub fn compile_hooks(&self) -> Result<BTreeMap<String, CompiledExpr>> {
        let mut out = BTreeMap::new();
        for h in &self.hooks {
            out.insert(h.name.clone(), h.compile()?);
        }
        Ok(out)
    }

    /// Look up a declared `BoundaryPatchSpec` by name.
    pub fn patch_by_name(&self, name: &str) -> Option<&BoundaryPatchSpec> {
        self.patches.iter().find(|p| p.name == name)
    }

    /// Look up a `LoadCaseSpec` by name.
    pub fn load_case_by_name(&self, name: &str) -> Option<&LoadCaseSpec> {
        self.load_cases.iter().find(|lc| lc.name == name)
    }

    /// Effective stress-free reference temperature `t_ref` in Kelvin.
    pub fn effective_t_ref(&self) -> f64 {
        self.thermal
            .reference_temperature
            .unwrap_or(self.material.reference_temperature)
    }

    /// Validate structural integrity, physical positivity, expression syntax, and FEA contracts.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(FeaError::InvalidCaseSpec(
                "case name must not be empty".into(),
            ));
        }
        if !is_valid_identifier(&self.default_free_patch) {
            return Err(FeaError::InvalidCaseSpec(format!(
                "default_free_patch '{}' must be a non-empty ASCII identifier ([A-Za-z0-9_-])",
                self.default_free_patch
            )));
        }

        // Geometry source: exactly one non-empty source required.
        let mut sources = 0usize;
        for (label, opt) in [
            ("geometry.script", &self.geometry.script),
            ("geometry.script_file", &self.geometry.script_file),
            ("geometry.stl_file", &self.geometry.stl_file),
        ] {
            if let Some(s) = opt {
                if s.trim().is_empty() {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "{label} must not be empty"
                    )));
                }
                sources += 1;
            }
        }
        if sources != 1 {
            return Err(FeaError::InvalidCaseSpec(format!(
                "geometry must specify exactly one of 'script', 'script_file', or 'stl_file' (found {sources}) (hint: set geometry = '''...''' or [geometry] script = '''...''')"
            )));
        }

        // Material properties (SI positivity and physical elasticity bounds).
        check_positive(self.material.youngs_modulus, "material.youngs_modulus")?;
        if !self.material.poissons_ratio.is_finite()
            || self.material.poissons_ratio < 0.0
            || self.material.poissons_ratio >= 0.5
        {
            return Err(FeaError::InvalidCaseSpec(format!(
                "material.poissons_ratio must be in [0.0, 0.5), got {}",
                self.material.poissons_ratio
            )));
        }
        check_positive(self.material.density, "material.density")?;
        check_positive(self.material.yield_strength_xy, "material.yield_strength_xy")?;
        if let Some(yz) = self.material.yield_strength_z {
            check_positive(yz, "material.yield_strength_z")?;
        }
        check_positive(
            self.material.thermal_conductivity,
            "material.thermal_conductivity",
        )?;
        if !self.material.thermal_expansion.is_finite() || self.material.thermal_expansion < 0.0 {
            return Err(FeaError::InvalidCaseSpec(format!(
                "material.thermal_expansion must be finite and >= 0, got {}",
                self.material.thermal_expansion
            )));
        }
        check_positive(
            self.material.reference_temperature,
            "material.reference_temperature",
        )?;

        if let Some(t_ref) = self.thermal.reference_temperature {
            check_positive(t_ref, "thermal.reference_temperature")?;
        }
        if let Some(ref qd) = self.thermal.volumetric_heat_source {
            qd.compile()?;
        }
        if let Some(ref dt) = self.thermal.delta_t {
            dt.compile()?;
        }
        if let Some(ref pt) = self.thermal.prescribed_temperature {
            validate_temperature_expr(pt, "thermal.prescribed_temperature")?;
        }

        // Validate hooks.
        let mut hook_names = BTreeSet::new();
        for h in &self.hooks {
            if !is_valid_identifier(&h.name) {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "Physics Hook name '{}' must be a non-empty ASCII identifier ([A-Za-z0-9_-])",
                    h.name
                )));
            }
            if !hook_names.insert(h.name.as_str()) {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "duplicate Physics Hook name '{}'",
                    h.name
                )));
            }
            h.compile()?;
        }

        // Validate Boundary Patches.
        let mut patch_names = BTreeSet::new();
        for p in &self.patches {
            if !is_valid_identifier(&p.name) {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "Boundary Patch name '{}' must be a non-empty ASCII identifier ([A-Za-z0-9_-])",
                    p.name
                )));
            }
            if !patch_names.insert(p.name.as_str()) {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "duplicate Boundary Patch name '{}'",
                    p.name
                )));
            }
            if let Some(ref sel) = p.selector {
                check_selector_not_point_or_edge(sel, &format!("patch '{}'", p.name))?;
            }
            if let Some(ref bc) = p.constraint {
                if !bc.is_constraint() {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "patch '{}'.constraint must be Fixed, Displacement, or Roller",
                        p.name
                    )));
                }
                validate_mechanical_bc(bc, &format!("patch '{}'", p.name))?;
            }
            if let Some(ref tbc) = p.thermal {
                validate_thermal_bc(tbc, &format!("patch '{}'", p.name))?;
            }
        }

        // Validate Load Cases.
        if self.load_cases.is_empty() {
            return Err(FeaError::InvalidCaseSpec(
                "Case Spec must contain at least one Load Case".into(),
            ));
        }
        let mut lc_names = BTreeSet::new();
        for lc in &self.load_cases {
            if !is_valid_identifier(&lc.name) {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "Load Case name '{}' must be a non-empty ASCII identifier ([A-Za-z0-9_-])",
                    lc.name
                )));
            }
            if !lc_names.insert(lc.name.as_str()) {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "duplicate Load Case name '{}'",
                    lc.name
                )));
            }
            for (pname, bc) in &lc.patch_loads {
                if !patch_names.contains(pname.as_str()) {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "Load Case '{}' references undeclared Boundary Patch '{pname}'",
                        lc.name
                    )));
                }
                if !bc.is_load() {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "Load Case '{}' patch '{pname}' must carry a load (pressure, traction, or force), not a displacement constraint",
                        lc.name
                    )));
                }
                validate_mechanical_bc(bc, &format!("load_case.{}.bc.{pname}", lc.name))?;
            }
            for (pname, tbc) in &lc.thermal_bcs {
                if !patch_names.contains(pname.as_str()) {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "Load Case '{}' thermal BC references undeclared Boundary Patch '{pname}'",
                        lc.name
                    )));
                }
                validate_thermal_bc(tbc, &format!("load_case.{}.bc.{pname}", lc.name))?;
            }
            if let Some(g) = lc.body_load.gravity {
                for comp in g {
                    check_finite(comp, &format!("load_case.{}.body_load.gravity", lc.name))?;
                }
            }
            if let Some(ref bf) = lc.body_load.body_force {
                bf.compile()?;
            }
            if let Some(ref dt) = lc.delta_t {
                dt.compile()?;
            }
            if let Some(ref pt) = lc.prescribed_temperature {
                validate_temperature_expr(
                    pt,
                    &format!("load_case.{}.prescribed_temperature", lc.name),
                )?;
            }
            if let Some(ref qd) = lc.volumetric_heat_source {
                qd.compile()?;
            }
            if lc.delta_t.is_some() && lc.prescribed_temperature.is_some() {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "Load Case '{}' cannot specify both 'delta_t' and 'prescribed_temperature'",
                    lc.name
                )));
            }
        }

        // Mode-level sanity checks.
        match self.mode {
            AnalysisMode::Thermal => {
                let any_thermal = self.patches.iter().any(|p| p.thermal.is_some())
                    || self.load_cases.iter().any(LoadCaseSpec::has_thermal_load);
                if !any_thermal {
                    return Err(FeaError::InvalidCaseSpec(
                        "thermal analysis mode requires at least one thermal Boundary Patch condition (T, q, or h+T_inf) or volumetric heat source".into(),
                    ));
                }
            }
            AnalysisMode::ThermoElastic => {
                let any_thermal = self.patches.iter().any(|p| p.thermal.is_some())
                    || self.thermal.has_thermal_driver()
                    || self.load_cases.iter().any(LoadCaseSpec::has_thermal_load);
                if !any_thermal {
                    return Err(FeaError::InvalidCaseSpec(
                        "thermo_elastic analysis mode requires thermal BCs, delta_t, or prescribed_temperature".into(),
                    ));
                }
            }
            AnalysisMode::Structural => {}
        }

        // Mesh config validation.
        if let Some(h) = self.mesh.target_edge_length {
            check_positive(h, "mesh.target_edge_length")?;
        }
        if let Some([nx, ny, nz]) = self.mesh.divisions {
            if nx == 0 || ny == 0 || nz == 0 {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "mesh.divisions must all be >= 1, got [{nx}, {ny}, {nz}]"
                )));
            }
        }
        if let Some(nr) = self.mesh.radial_divisions {
            if nr == 0 {
                return Err(FeaError::InvalidCaseSpec(
                    "mesh.radial_divisions must be >= 1".into(),
                ));
            }
        }
        if let Some(nc) = self.mesh.circumferential_divisions {
            if nc < 4 {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "mesh.circumferential_divisions must be >= 4, got {nc}"
                )));
            }
        }
        if let Some(na) = self.mesh.axial_divisions {
            if na == 0 {
                return Err(FeaError::InvalidCaseSpec(
                    "mesh.axial_divisions must be >= 1".into(),
                ));
            }
        }
        if self.mesh.max_elements == 0 {
            return Err(FeaError::InvalidCaseSpec(
                "mesh.max_elements must be >= 1".into(),
            ));
        }
        if !self.mesh.min_jacobian_ratio.is_finite()
            || self.mesh.min_jacobian_ratio <= 0.0
            || self.mesh.min_jacobian_ratio > 1.0
        {
            return Err(FeaError::InvalidCaseSpec(format!(
                "mesh.min_jacobian_ratio must be in (0, 1], got {}",
                self.mesh.min_jacobian_ratio
            )));
        }
        check_positive(self.mesh.max_aspect_ratio, "mesh.max_aspect_ratio")?;
        check_positive(
            self.mesh.max_patch_area_error_pct,
            "mesh.max_patch_area_error_pct",
        )?;
        check_positive(self.mesh.max_volume_error_pct, "mesh.max_volume_error_pct")?;

        // Solver config validation.
        if self.solver.direct_dof_limit == 0 {
            return Err(FeaError::InvalidCaseSpec(
                "solver.direct_dof_limit must be >= 1".into(),
            ));
        }
        if self.solver.max_iterations == 0 {
            return Err(FeaError::InvalidCaseSpec(
                "solver.max_iterations must be >= 1".into(),
            ));
        }
        check_positive(self.solver.residual_tolerance, "solver.residual_tolerance")?;
        check_positive(
            self.solver.yield_warning_ratio,
            "solver.yield_warning_ratio",
        )?;
        check_positive(
            self.solver.large_strain_warning,
            "solver.large_strain_warning",
        )?;
        check_positive(
            self.solver.singularity_ratio_threshold,
            "solver.singularity_ratio_threshold",
        )?;

        // Charts validation.
        for c in &self.charts {
            if c.name.trim().is_empty() {
                return Err(FeaError::InvalidCaseSpec(
                    "chart name must not be empty".into(),
                ));
            }
            if c.width < 64 || c.height < 64 {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "chart '{}' dimensions must be >= 64x64, got {}x{}",
                    c.name, c.width, c.height
                )));
            }
            if let Some(off) = c.offset {
                check_finite(off, &format!("chart '{}'.offset", c.name))?;
            }
            if c.kind == ChartKind::Slice && c.plane.is_none() {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "slice chart '{}' must specify a plane (xy, xz, or yz)",
                    c.name
                )));
            }
        }

        // GCI config validation.
        if let Some(ref gci) = self.gci {
            if !gci.refinement_ratio.is_finite() || gci.refinement_ratio < MIN_GCI_REFINEMENT_RATIO
            {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "gci.refinement_ratio must be finite and >= {MIN_GCI_REFINEMENT_RATIO}, got {} (hint: recommended 1.3-1.5)",
                    gci.refinement_ratio
                )));
            }
            if gci.levels != 3 {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "gci.levels must be exactly 3 for 3-level Roache Richardson extrapolation, got {}",
                    gci.levels
                )));
            }
            check_positive(gci.target_gci_pct, "gci.target_gci_pct")?;
        }

        // Sweep config validation.
        if let Some(ref sweep) = self.sweep {
            if sweep.params.is_empty() {
                return Err(FeaError::InvalidCaseSpec(
                    "sweep.params must declare at least one parameter list (hint: e.g. [sweep.params] \"geom.t\" = [4.0, 6.0, 8.0])".into(),
                ));
            }
            if sweep.max_points == 0 {
                return Err(FeaError::InvalidCaseSpec(
                    "sweep.max_points must be >= 1".into(),
                ));
            }
            for (key, values) in &sweep.params {
                if !is_valid_sweep_key(key) {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "sweep.params key '{key}' must be a valid identifier or dotted path"
                    )));
                }
                if values.is_empty() {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "sweep.params.{key} must contain at least one value"
                    )));
                }
                for v in values {
                    match v {
                        SweepValue::Number(n) => {
                            check_finite(*n, &format!("sweep.params.{key}"))?;
                        }
                        SweepValue::Text(s) => {
                            if s.trim().is_empty() {
                                return Err(FeaError::InvalidCaseSpec(format!(
                                    "sweep.params.{key} contains an empty string value"
                                )));
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

fn validate_mechanical_bc(bc: &MechanicalBc, context: &str) -> Result<()> {
    match bc {
        MechanicalBc::Fixed => Ok(()),
        MechanicalBc::Displacement { x, y, z } => {
            if x.is_none() && y.is_none() && z.is_none() {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "{context} displacement BC must constrain at least one component (x, y, or z)"
                )));
            }
            if let Some(s) = x {
                s.compile()?;
            }
            if let Some(s) = y {
                s.compile()?;
            }
            if let Some(s) = z {
                s.compile()?;
            }
            Ok(())
        }
        MechanicalBc::Roller { normal } => {
            if let Some(n) = normal {
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if !len.is_finite() || len <= 1e-12 {
                    return Err(FeaError::InvalidCaseSpec(format!(
                        "{context} roller normal must be finite and non-zero"
                    )));
                }
            }
            Ok(())
        }
        MechanicalBc::Pressure { value } => {
            value.compile()?;
            Ok(())
        }
        MechanicalBc::Traction { value } => {
            value.compile()?;
            Ok(())
        }
        MechanicalBc::Force { value } => {
            for comp in value {
                check_finite(*comp, &format!("{context}.force"))?;
            }
            Ok(())
        }
    }
}

fn validate_temperature_expr(expr: &ScalarExpr, label: &str) -> Result<()> {
    if let Some(v) = expr.as_constant() {
        check_positive(v, label)?;
    } else {
        expr.compile()?;
    }
    Ok(())
}

fn validate_thermal_bc(tbc: &ThermalBc, context: &str) -> Result<()> {
    match tbc {
        ThermalBc::Temperature { value } => {
            validate_temperature_expr(value, &format!("{context}.temperature"))
        }
        ThermalBc::HeatFlux { value } => {
            value.compile()?;
            Ok(())
        }
        ThermalBc::Convection { h, t_inf } => {
            if let Some(hv) = h.as_constant() {
                check_positive(hv, &format!("{context}.h"))?;
            } else {
                h.compile()?;
            }
            validate_temperature_expr(t_inf, &format!("{context}.t_inf"))
        }
    }
}

fn check_positive(v: f64, label: &str) -> Result<()> {
    if !v.is_finite() || v <= 0.0 {
        return Err(FeaError::InvalidCaseSpec(format!(
            "{label} must be finite and > 0, got {v}"
        )));
    }
    Ok(())
}

fn check_finite(v: f64, label: &str) -> Result<()> {
    if !v.is_finite() {
        return Err(FeaError::InvalidCaseSpec(format!(
            "{label} must be finite, got {v}"
        )));
    }
    Ok(())
}

fn is_valid_identifier(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_valid_sweep_key(s: &str) -> bool {
    !s.is_empty()
        && s.split('.')
            .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'))
}

// ============================================================================
// Defaults
// ============================================================================

fn default_case_name() -> String {
    "fea_case".to_string()
}

fn default_free_patch() -> String {
    DEFAULT_FREE_PATCH_NAME.to_string()
}

fn default_material_name() -> String {
    "custom_solid".to_string()
}

fn default_solid_k() -> f64 {
    50.0
}

fn default_solid_alpha() -> f64 {
    12.0e-6
}

fn default_t_ref() -> f64 {
    DEFAULT_REFERENCE_TEMPERATURE_K
}

fn default_true() -> bool {
    true
}

fn default_max_elements() -> usize {
    100_000
}

fn default_min_jacobian_ratio() -> f64 {
    0.05
}

fn default_max_aspect_ratio() -> f64 {
    50.0
}

fn default_max_area_err() -> f64 {
    5.0
}

fn default_max_vol_err() -> f64 {
    5.0
}

fn default_direct_dof_limit() -> usize {
    25_000
}

fn default_max_iterations() -> usize {
    5_000
}

fn default_residual_tol() -> f64 {
    1.0e-9
}

fn default_yield_warning_ratio() -> f64 {
    1.0
}

fn default_large_strain_warning() -> f64 {
    0.02
}

fn default_singularity_ratio() -> f64 {
    2.5
}

fn default_gci_refinement_ratio() -> f64 {
    1.5
}

fn default_gci_levels() -> usize {
    3
}

fn default_gci_target_pct() -> f64 {
    5.0
}

fn default_sweep_max_points() -> usize {
    16
}

fn default_chart_width() -> usize {
    800
}

fn default_chart_height() -> usize {
    600
}
