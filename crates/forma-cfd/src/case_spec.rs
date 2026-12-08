//! Declarative TOML/JSON `CaseSpec` schema and physical/structural validation.

use crate::error::{CfdError, Result};
use crate::patches::BoundGeometry;
use crate::physics_hook::CompiledHook;
use crate::presets::{
    expand_profile_shorthand, fluid_preset, fluid_preset_names, resolve_parabolic_hook_for_patch,
    try_parse_uniform, ExpandedProfile, PARAM_U_AVG,
};
use crate::toml_lite::parse_toml;
use forma_core::Unit;
use forma_lang::Dialect;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

/// Model coordinate unit declared on a `CaseSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LengthUnit {
    #[serde(rename = "um", alias = "micron", alias = "micrometer", alias = "micrometre")]
    Micrometer,
    #[serde(rename = "mm", alias = "millimeter", alias = "millimetre")]
    Millimeter,
    #[serde(rename = "cm", alias = "centimeter", alias = "centimetre")]
    Centimeter,
    #[default]
    #[serde(rename = "m", alias = "meter", alias = "metre")]
    Meter,
    #[serde(rename = "in", alias = "inch")]
    Inch,
    #[serde(rename = "ft", alias = "foot")]
    Foot,
}

impl LengthUnit {
    pub fn to_forma_unit(self) -> Unit {
        match self {
            Self::Micrometer => Unit::Micrometer,
            Self::Millimeter => Unit::Millimeter,
            Self::Centimeter => Unit::Centimeter,
            Self::Meter => Unit::Meter,
            Self::Inch => Unit::Inch,
            Self::Foot => Unit::Foot,
        }
    }

    pub fn from_forma_unit(u: Unit) -> Self {
        match u {
            Unit::Micrometer => Self::Micrometer,
            Unit::Millimeter => Self::Millimeter,
            Unit::Centimeter => Self::Centimeter,
            Unit::Meter => Self::Meter,
            Unit::Inch => Self::Inch,
            Unit::Foot => Self::Foot,
        }
    }

    pub fn meters_per_unit(self) -> f64 {
        self.to_forma_unit().meters_per_unit()
    }

    pub fn symbol(self) -> &'static str {
        self.to_forma_unit().symbol()
    }
}

/// Forma modeling dialect for inline or external geometry scripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScriptDialect {
    #[default]
    #[serde(alias = "forma-pipe")]
    Pipe,
    #[serde(alias = "dsl", alias = "forma-dsl")]
    Compact,
}

impl ScriptDialect {
    pub fn to_forma_dialect(self) -> Dialect {
        match self {
            Self::Pipe => Dialect::Pipe,
            Self::Compact => Dialect::Compact,
        }
    }
}

/// Geometry input source for a CFD case (exactly one source must be specified).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometrySpec {
    #[serde(default)]
    pub script: Option<String>,
    #[serde(default)]
    pub script_file: Option<String>,
    #[serde(default)]
    pub stl_file: Option<String>,
    #[serde(default)]
    pub dialect: ScriptDialect,
    #[serde(default)]
    pub part: Option<String>,
}

/// Incompressible single-phase fluid & thermal material properties (SI units).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FluidSpec {
    #[serde(default = "default_fluid_name")]
    pub name: String,
    #[serde(alias = "rho")]
    pub density: f64,
    #[serde(alias = "mu", alias = "dynamic_viscosity")]
    pub viscosity: f64,
    #[serde(default = "default_cp", alias = "cp")]
    pub specific_heat: f64,
    #[serde(default = "default_k", alias = "k")]
    pub thermal_conductivity: f64,
    #[serde(default = "default_t_ref", alias = "t_ref")]
    pub reference_temperature: f64,
    #[serde(default, alias = "p_ref")]
    pub reference_pressure: f64,
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Thermal energy equation settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalSpec {
    #[serde(default, skip_serializing_if = "is_false")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub explicitly_disabled: bool,
    #[serde(default = "default_t_ref")]
    pub initial_temperature: f64,
    #[serde(default, alias = "q_dot")]
    pub volumetric_heat_source: Option<f64>,
}

impl Default for ThermalSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            explicitly_disabled: false,
            initial_temperature: default_t_ref(),
            volumetric_heat_source: None,
        }
    }
}

/// Physical classification of a `Boundary Patch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchKind {
    Inlet,
    Outlet,
    Wall,
    Symmetry,
}

/// Declarative `Boundary Patch` binding and boundary condition specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryPatchSpec {
    pub name: String,
    pub kind: PatchKind,
    #[serde(default)]
    pub tag: Option<String>,
    #[serde(default)]
    pub selector: Option<String>,
    #[serde(default)]
    pub velocity: Option<[f64; 3]>,
    #[serde(default)]
    pub velocity_magnitude: Option<f64>,
    #[serde(default)]
    pub pressure: Option<f64>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub heat_flux: Option<f64>,
    #[serde(default)]
    pub slip: bool,
    #[serde(default)]
    pub hook: Option<String>,
}

/// Target slot where a `Physics Hook` attaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookTarget {
    BoundaryProfile,
    VolumetricSource,
    MaterialProperty,
    WallHeatFlux,
    Adjust,
}

/// Physical quantity governed by a `Physics Hook`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookField {
    Velocity,
    VelocityX,
    VelocityY,
    VelocityZ,
    Temperature,
    Pressure,
    HeatSource,
    MomentumSourceX,
    MomentumSourceY,
    MomentumSourceZ,
    Viscosity,
    Density,
    ThermalConductivity,
    HeatFlux,
}

/// Single-source dual-variant (`baseline` + optional `variant`) `Physics Hook` declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicsHookSpec {
    pub name: String,
    pub target: HookTarget,
    pub field: HookField,
    #[serde(default)]
    pub patch: Option<String>,
    pub baseline: String,
    #[serde(default)]
    pub variant: Option<String>,
    #[serde(default)]
    pub params: BTreeMap<String, f64>,
    #[serde(default)]
    pub variant_params: BTreeMap<String, f64>,
    #[serde(default)]
    pub fluent_udf_name: Option<String>,
}

impl PhysicsHookSpec {
    pub fn has_variant(&self) -> bool {
        self.variant.is_some() || !self.variant_params.is_empty()
    }
}

/// Volume meshing strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshStrategy {
    #[default]
    Auto,
    Structured,
    Tet,
}

/// Meshing density and quality-gate thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshConfig {
    #[serde(default)]
    pub strategy: MeshStrategy,
    #[serde(default)]
    pub target_edge_length: Option<f64>,
    #[serde(default)]
    pub divisions: Option<[usize; 3]>,
    #[serde(default)]
    pub radial_divisions: Option<usize>,
    #[serde(default)]
    pub circumferential_divisions: Option<usize>,
    #[serde(default)]
    pub axial_divisions: Option<usize>,
    #[serde(default = "default_max_non_ortho")]
    pub max_non_orthogonality_deg: f64,
    #[serde(default = "default_max_skewness")]
    pub max_skewness: f64,
    #[serde(default = "default_max_patch_area_err")]
    pub max_patch_area_error_pct: f64,
    #[serde(default = "default_max_cells")]
    pub max_cells: usize,
}

impl Default for MeshConfig {
    fn default() -> Self {
        Self {
            strategy: MeshStrategy::Auto,
            target_edge_length: None,
            divisions: None,
            radial_divisions: None,
            circumferential_divisions: None,
            axial_divisions: None,
            max_non_orthogonality_deg: default_max_non_ortho(),
            max_skewness: default_max_skewness(),
            max_patch_area_error_pct: default_max_patch_area_err(),
            max_cells: default_max_cells(),
        }
    }
}

/// Screening Solver numerical controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolverConfig {
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    #[serde(default = "default_residual_tol")]
    pub residual_tolerance: f64,
    #[serde(default = "default_relax_u")]
    pub relaxation_u: f64,
    #[serde(default = "default_relax_p")]
    pub relaxation_p: f64,
    #[serde(default = "default_relax_t")]
    pub relaxation_t: f64,
    #[serde(default = "default_laminar_re")]
    pub laminar_re_limit: f64,
    #[serde(default)]
    pub run_variant: Option<bool>,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            max_iterations: default_max_iterations(),
            residual_tolerance: default_residual_tol(),
            relaxation_u: default_relax_u(),
            relaxation_p: default_relax_p(),
            relaxation_t: default_relax_t(),
            laminar_re_limit: default_laminar_re(),
            run_variant: None,
        }
    }
}

/// Reference Solver & geometry export controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportConfig {
    #[serde(default = "default_true")]
    pub stl: bool,
    #[serde(default)]
    pub fluent: bool,
    #[serde(default)]
    pub openfoam: bool,
    #[serde(default = "default_mpi_ranks")]
    pub mpi_ranks: usize,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self {
            stl: true,
            fluent: false,
            openfoam: false,
            mpi_ranks: default_mpi_ranks(),
        }
    }
}

/// Headless chart type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChartKind {
    Residuals,
    Comparison,
    Slice,
}

/// Output image format for headless charts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChartFormat {
    Svg,
    Png,
    #[default]
    Both,
}

/// Axis-aligned slice plane for 2D field contours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SlicePlane {
    Xy,
    Xz,
    Yz,
}

/// Reporting chart or 2D field slice request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChartSpec {
    pub kind: ChartKind,
    pub name: String,
    #[serde(default)]
    pub format: ChartFormat,
    #[serde(default)]
    pub field: Option<String>,
    #[serde(default)]
    pub plane: Option<SlicePlane>,
    #[serde(default)]
    pub offset: Option<f64>,
    #[serde(default = "default_chart_width")]
    pub width: usize,
    #[serde(default = "default_chart_height")]
    pub height: usize,
}

/// Configuration for 3-level Roache `Grid Convergence Index (GCI)` checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GciConfig {
    /// Linear mesh refinement ratio `r` between successive grids (`> 1.0`, default `1.5`).
    #[serde(default = "default_gci_refinement_ratio")]
    pub refinement_ratio: f64,
    /// Number of refinement levels (`>= 3`, default `3`).
    #[serde(default = "default_gci_levels")]
    pub levels: usize,
    /// Target fine-grid discretization uncertainty threshold in percent (default `5.0`).
    #[serde(default = "default_gci_target_pct")]
    pub target_gci_pct: f64,
}

impl Default for GciConfig {
    fn default() -> Self {
        Self {
            refinement_ratio: default_gci_refinement_ratio(),
            levels: default_gci_levels(),
            target_gci_pct: default_gci_target_pct(),
        }
    }
}

/// Configuration for single-turn `Parametric Sweep` execution over `Forma-Pipe` geometry
/// scalars, `Boundary Patch` values, or `Physics Hook` parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepConfig {
    /// Parameter name -> list of finite sweep values (Cartesian product across entries).
    #[serde(default)]
    pub params: BTreeMap<String, Vec<f64>>,
    /// Safety cap on total sweep points executed in one turn (default `16`).
    #[serde(default = "default_sweep_max_points")]
    pub max_points: usize,
    /// Render SVG/PNG parametric trend charts when `out_dir` is provided (default `true`).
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

/// Self-contained CFD `Case Spec` pairing geometry, Boundary Patches, physical
/// properties, dual-variant Physics Hooks, meshing/solver controls, and charts.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CaseSpec {
    #[serde(default = "default_case_name")]
    pub name: String,
    #[serde(default)]
    pub unit: LengthUnit,
    #[serde(default = "default_wall_patch")]
    pub default_wall_patch: String,
    pub geometry: GeometrySpec,
    pub fluid: FluidSpec,
    #[serde(default)]
    pub thermal: ThermalSpec,
    pub patches: Vec<BoundaryPatchSpec>,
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
// Backward-compatible v1 + minimalist v2 raw deserialization layer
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
struct RawFluidTable {
    #[serde(default)]
    preset: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default, alias = "rho")]
    density: Option<f64>,
    #[serde(default, alias = "mu", alias = "dynamic_viscosity")]
    viscosity: Option<f64>,
    #[serde(default, alias = "cp")]
    specific_heat: Option<f64>,
    #[serde(default, alias = "k")]
    thermal_conductivity: Option<f64>,
    #[serde(default, alias = "t_ref")]
    reference_temperature: Option<f64>,
    #[serde(default, alias = "p_ref")]
    reference_pressure: Option<f64>,
}

#[derive(Debug)]
enum RawFluidInput {
    PresetName(String),
    Table(RawFluidTable),
}

impl<'de> Deserialize<'de> for RawFluidInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct FluidVisitor;

        impl<'de> Visitor<'de> for FluidVisitor {
            type Value = RawFluidInput;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "a Fluid Preset name (\"water\", \"air\", \"glycol50\", \"oil\") or a [fluid] table",
                )
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(RawFluidInput::PresetName(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(RawFluidInput::PresetName(v))
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                RawFluidTable::deserialize(de::value::MapAccessDeserializer::new(map))
                    .map(RawFluidInput::Table)
            }
        }

        deserializer.deserialize_any(FluidVisitor)
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawThermalSpec {
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    explicitly_disabled: bool,
    #[serde(default)]
    initial_temperature: Option<f64>,
    #[serde(default, alias = "q_dot")]
    volumetric_heat_source: Option<f64>,
}

#[derive(Debug, Clone)]
enum RawBcVelocity {
    Scalar(f64),
    Vector([f64; 3]),
    Expr(String),
}

impl<'de> Deserialize<'de> for RawBcVelocity {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct VelVisitor;

        impl<'de> Visitor<'de> for VelVisitor {
            type Value = RawBcVelocity;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "a scalar speed, a 3D velocity vector [ux, uy, uz], or a profile string (e.g. \"parabolic(0.015)\")",
                )
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Self::Value, E> {
                Ok(RawBcVelocity::Scalar(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
                Ok(RawBcVelocity::Scalar(v as f64))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
                Ok(RawBcVelocity::Scalar(v as f64))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(RawBcVelocity::Expr(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(RawBcVelocity::Expr(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                <[f64; 3]>::deserialize(de::value::SeqAccessDeserializer::new(seq))
                    .map(RawBcVelocity::Vector)
            }
        }

        deserializer.deserialize_any(VelVisitor)
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBcEntry {
    #[serde(default)]
    kind: Option<PatchKind>,
    #[serde(default)]
    tag: Option<String>,
    #[serde(default)]
    selector: Option<String>,
    #[serde(default)]
    u: Option<RawBcVelocity>,
    #[serde(default)]
    u_variant: Option<RawBcVelocity>,
    #[serde(default)]
    velocity: Option<[f64; 3]>,
    #[serde(default)]
    velocity_magnitude: Option<f64>,
    #[serde(default, alias = "p")]
    pressure: Option<f64>,
    #[serde(default, alias = "T", alias = "temp")]
    temperature: Option<f64>,
    #[serde(default, alias = "q")]
    heat_flux: Option<f64>,
    #[serde(default)]
    slip: bool,
    #[serde(default)]
    hook: Option<String>,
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

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCaseSpec {
    #[serde(default = "default_case_name")]
    name: String,
    #[serde(default)]
    unit: LengthUnit,
    #[serde(default = "default_wall_patch")]
    default_wall_patch: String,
    geometry: RawGeometryInput,
    fluid: RawFluidInput,
    #[serde(default)]
    thermal: Option<RawThermalSpec>,
    #[serde(default)]
    patches: Vec<BoundaryPatchSpec>,
    #[serde(default)]
    bc: BTreeMap<String, RawBcEntry>,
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
}

impl<'de> Deserialize<'de> for CaseSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = RawCaseSpec::deserialize(deserializer)?;
        normalize_raw_case_spec(raw).map_err(de::Error::custom)
    }
}

fn infer_patch_kind_from_name(name: &str) -> PatchKind {
    let lower = name.trim().to_ascii_lowercase();
    if lower.starts_with("inlet") {
        PatchKind::Inlet
    } else if lower.starts_with("outlet") {
        PatchKind::Outlet
    } else if lower.starts_with("sym") {
        PatchKind::Symmetry
    } else {
        PatchKind::Wall
    }
}

fn unknown_fluid_preset_error(name: &str) -> CfdError {
    CfdError::InvalidCaseSpec(format!(
        "unknown fluid preset '{name}' (hint: valid presets are {}; or declare [fluid] with density and viscosity)",
        fluid_preset_names().join(", ")
    ))
}

fn resolve_raw_fluid(raw: RawFluidInput) -> Result<FluidSpec> {
    match raw {
        RawFluidInput::PresetName(preset_name) => fluid_preset(&preset_name)
            .map(|p| p.to_fluid_spec())
            .ok_or_else(|| unknown_fluid_preset_error(&preset_name)),
        RawFluidInput::Table(tbl) => {
            if let Some(ref preset_name) = tbl.preset {
                let mut spec = fluid_preset(preset_name)
                    .map(|p| p.to_fluid_spec())
                    .ok_or_else(|| unknown_fluid_preset_error(preset_name))?;
                if let Some(name) = tbl.name {
                    spec.name = name;
                }
                if let Some(rho) = tbl.density {
                    spec.density = rho;
                }
                if let Some(mu) = tbl.viscosity {
                    spec.viscosity = mu;
                }
                if let Some(cp) = tbl.specific_heat {
                    spec.specific_heat = cp;
                }
                if let Some(k) = tbl.thermal_conductivity {
                    spec.thermal_conductivity = k;
                }
                if let Some(t_ref) = tbl.reference_temperature {
                    spec.reference_temperature = t_ref;
                }
                if let Some(p_ref) = tbl.reference_pressure {
                    spec.reference_pressure = p_ref;
                }
                Ok(spec)
            } else {
                let density = tbl.density.ok_or_else(|| {
                    CfdError::InvalidCaseSpec(format!(
                        "[fluid] requires 'density' and 'viscosity' (hint: or use a built-in Fluid Preset like fluid = \"water\"; valid presets: {})",
                        fluid_preset_names().join(", ")
                    ))
                })?;
                let viscosity = tbl.viscosity.ok_or_else(|| {
                    CfdError::InvalidCaseSpec(format!(
                        "[fluid] requires 'density' and 'viscosity' (hint: or use a built-in Fluid Preset like fluid = \"water\"; valid presets: {})",
                        fluid_preset_names().join(", ")
                    ))
                })?;
                Ok(FluidSpec {
                    name: tbl.name.unwrap_or_else(default_fluid_name),
                    density,
                    viscosity,
                    specific_heat: tbl.specific_heat.unwrap_or_else(default_cp),
                    thermal_conductivity: tbl.thermal_conductivity.unwrap_or_else(default_k),
                    reference_temperature: tbl.reference_temperature.unwrap_or_else(default_t_ref),
                    reference_pressure: tbl.reference_pressure.unwrap_or(0.0),
                })
            }
        }
    }
}

fn expand_bc_velocity_for_hook(
    patch_name: &str,
    field_label: &str,
    val: RawBcVelocity,
) -> Result<ExpandedProfile> {
    match val {
        RawBcVelocity::Scalar(v) => {
            if !v.is_finite() || v < 0.0 {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "bc.{patch_name}.{field_label} must be finite and >= 0, got {v}"
                )));
            }
            let mut params = BTreeMap::new();
            params.insert(PARAM_U_AVG.to_string(), v);
            Ok(ExpandedProfile {
                expression: PARAM_U_AVG.to_string(),
                params,
                geometry_hint: None,
            })
        }
        RawBcVelocity::Expr(expr) => expand_profile_shorthand(&expr),
        RawBcVelocity::Vector(_) => Err(CfdError::InvalidCaseSpec(format!(
            "bc.{patch_name}.{field_label} cannot use a 3D vector in a dual-variant velocity shorthand (hint: use scalar speed, \"parabolic(...)\", \"uniform(...)\", or declare [[hooks]] with field = \"velocity_x\")"
        ))),
    }
}

fn allocate_unique_hook_name(base: &str, existing: &[PhysicsHookSpec]) -> String {
    let candidate = format!("bc_{}_vel", crate::sanitize_slug(base));
    if !existing.iter().any(|h| h.name == candidate) {
        return candidate;
    }
    let mut suffix = 1usize;
    loop {
        let numbered = format!("{candidate}_{suffix}");
        if !existing.iter().any(|h| h.name == numbered) {
            return numbered;
        }
        suffix += 1;
    }
}

fn synthesize_bc_velocity_hook(
    patch_name: &str,
    base: ExpandedProfile,
    var: Option<ExpandedProfile>,
    hooks: &mut Vec<PhysicsHookSpec>,
) -> String {
    let hook_name = allocate_unique_hook_name(patch_name, hooks);
    let mut params = base.params;
    let mut variant_params = BTreeMap::new();
    let variant = if let Some(v) = var {
        for (k, val) in v.params {
            if let Some(&existing) = params.get(&k) {
                if (existing - val).abs() > 0.0 {
                    variant_params.insert(k, val);
                }
            } else {
                params.insert(k, val);
            }
        }
        if v.expression != base.expression || variant_params.is_empty() {
            Some(v.expression)
        } else {
            None
        }
    } else {
        None
    };

    hooks.push(PhysicsHookSpec {
        name: hook_name.clone(),
        target: HookTarget::BoundaryProfile,
        field: HookField::Velocity,
        patch: Some(patch_name.to_string()),
        baseline: base.expression,
        variant,
        params,
        variant_params,
        fluent_udf_name: None,
    });
    hook_name
}

fn normalize_bc_entries(
    bc: BTreeMap<String, RawBcEntry>,
    patches: &mut Vec<BoundaryPatchSpec>,
    hooks: &mut Vec<PhysicsHookSpec>,
) -> Result<()> {
    for (name, entry) in bc {
        let kind = entry
            .kind
            .unwrap_or_else(|| infer_patch_kind_from_name(&name));

        if entry.u.is_some() && (entry.velocity.is_some() || entry.velocity_magnitude.is_some()) {
            return Err(CfdError::InvalidCaseSpec(format!(
                "bc.{name} cannot specify 'u' together with 'velocity' or 'velocity_magnitude'"
            )));
        }

        let mut velocity = entry.velocity;
        let mut velocity_magnitude = entry.velocity_magnitude;
        let mut hook = entry.hook;

        if let Some(u_var) = entry.u_variant {
            if hook.is_some() {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "bc.{name} cannot specify both 'u_variant' and an explicit 'hook'"
                )));
            }
            let base_vel = match (entry.u, velocity.take(), velocity_magnitude.take()) {
                (Some(u), None, None) => u,
                (None, None, Some(vm)) => RawBcVelocity::Scalar(vm),
                (None, Some(v), None) => RawBcVelocity::Vector(v),
                _ => {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "bc.{name}.u_variant requires a baseline velocity 'u' (hint: e.g. u = \"uniform(0.015)\" and u_variant = \"parabolic(0.015)\")"
                    )));
                }
            };
            let base_exp = expand_bc_velocity_for_hook(&name, "u", base_vel)?;
            let var_exp = expand_bc_velocity_for_hook(&name, "u_variant", u_var)?;
            hook = Some(synthesize_bc_velocity_hook(&name, base_exp, Some(var_exp), hooks));
        } else if let Some(u_val) = entry.u {
            match u_val {
                RawBcVelocity::Scalar(v) => {
                    if kind == PatchKind::Wall {
                        return Err(CfdError::InvalidCaseSpec(format!(
                            "moving wall patch '{name}' requires a 3D velocity vector u = [ux, uy, uz], not scalar {v} (hint: e.g. u = [{v}, 0.0, 0.0])"
                        )));
                    }
                    velocity_magnitude = Some(v);
                }
                RawBcVelocity::Vector(v) => {
                    velocity = Some(v);
                }
                RawBcVelocity::Expr(expr) => {
                    if hook.is_some() {
                        return Err(CfdError::InvalidCaseSpec(format!(
                            "bc.{name} cannot combine an inline velocity profile string 'u' with an explicit 'hook'"
                        )));
                    }
                    if kind == PatchKind::Inlet {
                        if let Some(u_res) = try_parse_uniform(&expr) {
                            velocity_magnitude = Some(u_res?);
                        } else {
                            let exp = expand_profile_shorthand(&expr)?;
                            hook = Some(synthesize_bc_velocity_hook(&name, exp, None, hooks));
                        }
                    } else {
                        let exp = expand_profile_shorthand(&expr)?;
                        hook = Some(synthesize_bc_velocity_hook(&name, exp, None, hooks));
                    }
                }
            }
        }

        patches.push(BoundaryPatchSpec {
            name,
            kind,
            tag: entry.tag,
            selector: entry.selector,
            velocity,
            velocity_magnitude,
            pressure: entry.pressure,
            temperature: entry.temperature,
            heat_flux: entry.heat_flux,
            slip: entry.slip,
            hook,
        });
    }
    Ok(())
}

fn has_thermal_declarations(
    thermal: &ThermalSpec,
    patches: &[BoundaryPatchSpec],
    hooks: &[PhysicsHookSpec],
) -> bool {
    thermal.volumetric_heat_source.is_some()
        || patches
            .iter()
            .any(|p| p.temperature.is_some() || p.heat_flux.is_some())
        || hooks.iter().any(|h| {
            h.target == HookTarget::WallHeatFlux
                || matches!(
                    h.field,
                    HookField::Temperature
                        | HookField::HeatSource
                        | HookField::HeatFlux
                        | HookField::ThermalConductivity
                )
        })
}

fn build_auto_charts(thermal_active: bool, has_variant: bool) -> Vec<ChartSpec> {
    let mut charts = vec![
        ChartSpec {
            kind: ChartKind::Residuals,
            name: "residuals".into(),
            format: ChartFormat::Both,
            field: None,
            plane: None,
            offset: None,
            width: default_chart_width(),
            height: default_chart_height(),
        },
        ChartSpec {
            kind: ChartKind::Slice,
            name: "midplane_vel".into(),
            format: ChartFormat::Both,
            field: Some("|U|".into()),
            plane: Some(SlicePlane::Xy),
            offset: None,
            width: default_chart_width(),
            height: default_chart_height(),
        },
    ];
    if thermal_active {
        charts.push(ChartSpec {
            kind: ChartKind::Slice,
            name: "midplane_temp".into(),
            format: ChartFormat::Both,
            field: Some("T".into()),
            plane: Some(SlicePlane::Xy),
            offset: None,
            width: default_chart_width(),
            height: default_chart_height(),
        });
    }
    if has_variant {
        charts.push(ChartSpec {
            kind: ChartKind::Comparison,
            name: "ab_metrics".into(),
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

fn normalize_raw_case_spec(raw: RawCaseSpec) -> Result<CaseSpec> {
    let geometry = match raw.geometry {
        RawGeometryInput::InlineScript(script) => GeometrySpec {
            script: Some(script),
            script_file: None,
            stl_file: None,
            dialect: ScriptDialect::Pipe,
            part: None,
        },
        RawGeometryInput::Table(g) => g,
    };

    let fluid = resolve_raw_fluid(raw.fluid)?;
    let mut patches = raw.patches;
    let mut hooks = raw.hooks;
    normalize_bc_entries(raw.bc, &mut patches, &mut hooks)?;

    let raw_thermal = raw.thermal.unwrap_or_default();
    let mut thermal = ThermalSpec {
        enabled: false,
        explicitly_disabled: false,
        initial_temperature: raw_thermal
            .initial_temperature
            .unwrap_or(fluid.reference_temperature),
        volumetric_heat_source: raw_thermal.volumetric_heat_source,
    };
    let declared_thermal = has_thermal_declarations(&thermal, &patches, &hooks);
    match raw_thermal.enabled {
        Some(false) => {
            thermal.enabled = false;
            thermal.explicitly_disabled = true;
        }
        Some(true) => {
            thermal.enabled = true;
            thermal.explicitly_disabled = false;
        }
        None if raw_thermal.explicitly_disabled => {
            thermal.enabled = false;
            thermal.explicitly_disabled = true;
        }
        None => {
            thermal.enabled = declared_thermal;
            thermal.explicitly_disabled = false;
        }
    }

    let thermal_active = !thermal.explicitly_disabled && (thermal.enabled || declared_thermal);
    let has_variant = raw
        .solver
        .run_variant
        .unwrap_or_else(|| hooks.iter().any(PhysicsHookSpec::has_variant));

    let charts = match raw.charts {
        RawChartsInput::Empty => Vec::new(),
        RawChartsInput::Auto => build_auto_charts(thermal_active, has_variant),
        RawChartsInput::Explicit(v) => v,
    };

    Ok(CaseSpec {
        name: raw.name,
        unit: raw.unit,
        default_wall_patch: raw.default_wall_patch,
        geometry,
        fluid,
        thermal,
        patches,
        hooks,
        mesh: raw.mesh,
        solver: raw.solver,
        export: raw.export,
        charts,
        gci: raw.gci,
        sweep: raw.sweep,
    })
}

fn default_case_name() -> String {
    "cfd_case".into()
}
fn default_wall_patch() -> String {
    "wall".into()
}
fn default_fluid_name() -> String {
    "fluid".into()
}
fn default_cp() -> f64 {
    4182.0
}
fn default_k() -> f64 {
    0.6
}
fn default_t_ref() -> f64 {
    300.0
}
fn default_max_non_ortho() -> f64 {
    70.0
}
fn default_max_skewness() -> f64 {
    4.0
}
fn default_max_patch_area_err() -> f64 {
    5.0
}
fn default_max_cells() -> usize {
    200_000
}
fn default_max_iterations() -> usize {
    500
}
fn default_residual_tol() -> f64 {
    1e-5
}
fn default_relax_u() -> f64 {
    0.7
}
fn default_relax_p() -> f64 {
    0.3
}
fn default_relax_t() -> f64 {
    0.8
}
fn default_laminar_re() -> f64 {
    2300.0
}
fn default_true() -> bool {
    true
}
fn default_mpi_ranks() -> usize {
    4
}
fn default_chart_width() -> usize {
    800
}
fn default_chart_height() -> usize {
    500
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

fn is_valid_identifier(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_valid_sweep_key(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && !name.ends_with('.')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn check_positive(val: f64, label: &str) -> Result<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(CfdError::InvalidCaseSpec(format!(
            "{label} must be finite and > 0, got {val}"
        )));
    }
    Ok(())
}

fn check_finite(val: f64, label: &str) -> Result<()> {
    if !val.is_finite() {
        return Err(CfdError::InvalidCaseSpec(format!(
            "{label} must be finite, got {val}"
        )));
    }
    Ok(())
}

fn check_relaxation(val: f64, label: &str) -> Result<()> {
    if !val.is_finite() || val <= 0.0 || val > 1.0 {
        return Err(CfdError::InvalidCaseSpec(format!(
            "{label} must be in (0, 1], got {val}"
        )));
    }
    Ok(())
}

impl CaseSpec {
    /// Parse and validate a `CaseSpec` from TOML text.
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let val = parse_toml(input)?;
        let raw: RawCaseSpec = serde_json::from_value(val).map_err(CfdError::JsonParse)?;
        let spec = normalize_raw_case_spec(raw)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Parse and validate a `CaseSpec` from JSON text.
    pub fn from_json_str(input: &str) -> Result<Self> {
        let raw: RawCaseSpec = serde_json::from_str(input)?;
        let spec = normalize_raw_case_spec(raw)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Specialize any geometry-dependent profile shorthands (such as `parabolic(u_avg)`)
    /// using the resolved `Boundary Patch` orientations, centroids, shapes, and extents.
    ///
    /// Idempotent: specs without unresolved shorthands are returned unchanged.
    pub fn resolve_for_geometry(&self, bound: &BoundGeometry) -> Self {
        let mut resolved = self.clone();
        for hook in &mut resolved.hooks {
            if let Some(ref patch_name) = hook.patch {
                if let Some(bp) = bound.patch_by_name(patch_name) {
                    resolve_parabolic_hook_for_patch(hook, bp, &bound.mesh);
                }
            }
        }
        resolved
    }

    /// Auto-detect JSON (`{...}`) vs TOML, parse, and validate.
    pub fn from_str_auto(input: &str) -> Result<Self> {
        let trimmed = input.trim_start_matches('\u{feff}').trim_start();
        if trimmed.starts_with('{') {
            Self::from_json_str(input)
        } else {
            Self::from_toml_str(input)
        }
    }

    /// Load and validate a `CaseSpec` from a `.toml` or `.json` file on disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("json") => Self::from_json_str(&text),
            Some("toml") => Self::from_toml_str(&text),
            _ => Self::from_str_auto(&text),
        }
    }

    /// Validate structural integrity and physical positivity constraints.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(CfdError::InvalidCaseSpec(
                "case name must not be empty".into(),
            ));
        }
        if !is_valid_identifier(&self.default_wall_patch) {
            return Err(CfdError::InvalidCaseSpec(format!(
                "default_wall_patch '{}' must be a non-empty ASCII identifier ([A-Za-z0-9_-])",
                self.default_wall_patch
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
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "{label} must not be empty"
                    )));
                }
                sources += 1;
            }
        }
        if sources != 1 {
            return Err(CfdError::InvalidCaseSpec(format!(
                "geometry must specify exactly one of 'script', 'script_file', or 'stl_file' (found {sources}) (hint: set geometry = '''...''' or [geometry] script = '''...''')"
            )));
        }

        // Fluid & thermal properties.
        check_positive(self.fluid.density, "fluid.density")?;
        check_positive(self.fluid.viscosity, "fluid.viscosity")?;
        check_positive(self.fluid.specific_heat, "fluid.specific_heat")?;
        check_positive(
            self.fluid.thermal_conductivity,
            "fluid.thermal_conductivity",
        )?;
        check_positive(
            self.fluid.reference_temperature,
            "fluid.reference_temperature",
        )?;
        check_finite(self.fluid.reference_pressure, "fluid.reference_pressure")?;
        check_positive(
            self.thermal.initial_temperature,
            "thermal.initial_temperature",
        )?;
        if let Some(q) = self.thermal.volumetric_heat_source {
            check_finite(q, "thermal.volumetric_heat_source")?;
        }

        // Collect hook names first for cross-referencing from patches.
        let mut hook_names: BTreeSet<&str> = BTreeSet::new();
        for h in &self.hooks {
            if !is_valid_identifier(&h.name) {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "hook name '{}' must be a non-empty ASCII identifier ([A-Za-z0-9_-])",
                    h.name
                )));
            }
            if !hook_names.insert(h.name.as_str()) {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "duplicate Physics Hook name '{}'",
                    h.name
                )));
            }
        }

        // Boundary Patches (open inlet+outlet OR enclosed moving-wall / momentum-source cavity).
        let mut patch_names: BTreeSet<&str> = BTreeSet::new();
        let mut has_inlet = false;
        let mut has_outlet = false;
        let mut has_moving_wall = false;
        let has_momentum_source = self.hooks.iter().any(|h| {
            h.target == HookTarget::VolumetricSource
                && matches!(
                    h.field,
                    HookField::MomentumSourceX
                        | HookField::MomentumSourceY
                        | HookField::MomentumSourceZ
                )
        });

        for p in &self.patches {
            if !is_valid_identifier(&p.name) {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "Boundary Patch name '{}' must be a non-empty ASCII identifier ([A-Za-z0-9_-])",
                    p.name
                )));
            }
            if !patch_names.insert(p.name.as_str()) {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "duplicate Boundary Patch name '{}'",
                    p.name
                )));
            }
            if p.kind == PatchKind::Inlet {
                has_inlet = true;
            }
            if p.kind == PatchKind::Outlet {
                has_outlet = true;
            }
            if let Some(v) = p.velocity {
                for (axis, comp) in ['x', 'y', 'z'].into_iter().zip(v) {
                    check_finite(comp, &format!("patch '{}'.velocity.{axis}", p.name))?;
                }
                if p.kind == PatchKind::Wall && (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] > 0.0) {
                    has_moving_wall = true;
                }
            }
            if p.kind == PatchKind::Wall
                && self.hooks.iter().any(|h| {
                    h.target == HookTarget::BoundaryProfile
                        && h.patch.as_deref() == Some(p.name.as_str())
                        && matches!(
                            h.field,
                            HookField::Velocity
                                | HookField::VelocityX
                                | HookField::VelocityY
                                | HookField::VelocityZ
                        )
                })
            {
                has_moving_wall = true;
            }
            if let Some(vmag) = p.velocity_magnitude {
                if !vmag.is_finite() || vmag < 0.0 {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "patch '{}'.velocity_magnitude must be finite and >= 0, got {vmag}",
                        p.name
                    )));
                }
            }
            if p.velocity.is_some() && p.velocity_magnitude.is_some() {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "patch '{}' cannot specify both 'velocity' and 'velocity_magnitude'",
                    p.name
                )));
            }
            if let Some(pr) = p.pressure {
                check_finite(pr, &format!("patch '{}'.pressure", p.name))?;
            }
            if let Some(temp) = p.temperature {
                check_positive(temp, &format!("patch '{}'.temperature", p.name))?;
            }
            if let Some(hf) = p.heat_flux {
                check_finite(hf, &format!("patch '{}'.heat_flux", p.name))?;
            }
            if p.temperature.is_some() && p.heat_flux.is_some() {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "patch '{}' cannot specify both 'temperature' and 'heat_flux'",
                    p.name
                )));
            }
            if let Some(ref hook_name) = p.hook {
                if !hook_names.contains(hook_name.as_str()) {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "patch '{}' references unknown Physics Hook '{hook_name}'",
                        p.name
                    )));
                }
            }
            if p.kind == PatchKind::Inlet {
                let targeted_by_hook = self
                    .hooks
                    .iter()
                    .any(|h| h.patch.as_deref() == Some(p.name.as_str()));
                if p.velocity.is_none()
                    && p.velocity_magnitude.is_none()
                    && p.pressure.is_none()
                    && p.hook.is_none()
                    && !targeted_by_hook
                {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "inlet patch '{}' must specify velocity, velocity_magnitude, pressure, or a Physics Hook (hint: add u = 0.01, u = \"parabolic(0.01)\", or p = 10.0)",
                        p.name
                    )));
                }
            }
            if p.kind == PatchKind::Symmetry
                && (p.velocity.is_some()
                    || p.velocity_magnitude.is_some()
                    || p.pressure.is_some()
                    || p.temperature.is_some()
                    || p.heat_flux.is_some())
            {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "symmetry patch '{}' cannot carry velocity, pressure, temperature, or heat_flux values",
                    p.name
                )));
            }
        }

        if has_inlet && !has_outlet {
            return Err(CfdError::InvalidCaseSpec(
                "Case Spec must declare at least one 'outlet' Boundary Patch (hint: add [bc.outlet] with p = 0.0, or [[patches]] kind = \"outlet\")".into(),
            ));
        }
        if !has_inlet && has_outlet {
            return Err(CfdError::InvalidCaseSpec(
                "Case Spec must declare at least one 'inlet' Boundary Patch (hint: add [bc.inlet] with u = 0.01 or u = \"parabolic(0.01)\", or [[patches]] kind = \"inlet\")".into(),
            ));
        }
        if !has_inlet && !has_outlet && !has_moving_wall && !has_momentum_source {
            return Err(CfdError::InvalidCaseSpec(
                "Case Spec must declare an inlet+outlet Boundary Patch pair or an enclosed driving source (hint: add [bc.inlet] + [bc.outlet], a moving wall [bc.lid] u = [1.0, 0.0, 0.0], or a volumetric momentum_source hook)".into(),
            ));
        }

        // Physics Hooks.
        for h in &self.hooks {
            if h.baseline.trim().is_empty() {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "Physics Hook '{}' baseline expression must not be empty",
                    h.name
                )));
            }
            if let Some(ref v) = h.variant {
                if v.trim().is_empty() {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "Physics Hook '{}' variant expression must not be empty",
                        h.name
                    )));
                }
            }
            for (k, &v) in &h.params {
                check_finite(v, &format!("hook '{}'.params.{k}", h.name))?;
            }
            for (k, &v) in &h.variant_params {
                check_finite(v, &format!("hook '{}'.variant_params.{k}", h.name))?;
            }
            if matches!(
                h.target,
                HookTarget::BoundaryProfile | HookTarget::WallHeatFlux
            ) && h.patch.is_none()
            {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "Physics Hook '{}' with target {:?} must specify a 'patch'",
                    h.name, h.target
                )));
            }
            if let Some(ref pname) = h.patch {
                if !patch_names.contains(pname.as_str()) {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "Physics Hook '{}' targets undeclared Boundary Patch '{pname}'",
                        h.name
                    )));
                }
            }
            if let Err(err) = CompiledHook::compile(h) {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "{err} (hint: built-in vars: x,y,z,r,t,T,p,u,v,w,pi; funcs: sqrt,abs,sin,cos,exp,ln,pow,min,max,clamp,if)"
                )));
            }
        }

        // Mesh config.
        if let Some(h) = self.mesh.target_edge_length {
            check_positive(h, "mesh.target_edge_length")?;
        }
        if let Some([nx, ny, nz]) = self.mesh.divisions {
            if nx == 0 || ny == 0 || nz == 0 {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "mesh.divisions must all be >= 1, got [{nx}, {ny}, {nz}]"
                )));
            }
        }
        if let Some(nr) = self.mesh.radial_divisions {
            if nr == 0 {
                return Err(CfdError::InvalidCaseSpec(
                    "mesh.radial_divisions must be >= 1".into(),
                ));
            }
        }
        if let Some(nc) = self.mesh.circumferential_divisions {
            if nc < 4 {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "mesh.circumferential_divisions must be >= 4, got {nc}"
                )));
            }
        }
        if let Some(na) = self.mesh.axial_divisions {
            if na == 0 {
                return Err(CfdError::InvalidCaseSpec(
                    "mesh.axial_divisions must be >= 1".into(),
                ));
            }
        }
        if !self.mesh.max_non_orthogonality_deg.is_finite()
            || self.mesh.max_non_orthogonality_deg <= 0.0
            || self.mesh.max_non_orthogonality_deg >= 90.0
        {
            return Err(CfdError::InvalidCaseSpec(format!(
                "mesh.max_non_orthogonality_deg must be in (0, 90), got {}",
                self.mesh.max_non_orthogonality_deg
            )));
        }
        check_positive(self.mesh.max_skewness, "mesh.max_skewness")?;
        check_positive(
            self.mesh.max_patch_area_error_pct,
            "mesh.max_patch_area_error_pct",
        )?;
        if self.mesh.max_cells == 0 {
            return Err(CfdError::InvalidCaseSpec(
                "mesh.max_cells must be >= 1".into(),
            ));
        }

        // Solver config.
        if self.solver.max_iterations == 0 {
            return Err(CfdError::InvalidCaseSpec(
                "solver.max_iterations must be >= 1".into(),
            ));
        }
        check_positive(self.solver.residual_tolerance, "solver.residual_tolerance")?;
        check_relaxation(self.solver.relaxation_u, "solver.relaxation_u")?;
        check_relaxation(self.solver.relaxation_p, "solver.relaxation_p")?;
        check_relaxation(self.solver.relaxation_t, "solver.relaxation_t")?;
        check_positive(self.solver.laminar_re_limit, "solver.laminar_re_limit")?;

        // Export config.
        if self.export.mpi_ranks == 0 {
            return Err(CfdError::InvalidCaseSpec(
                "export.mpi_ranks must be >= 1".into(),
            ));
        }

        // Charts.
        for c in &self.charts {
            if c.name.trim().is_empty() {
                return Err(CfdError::InvalidCaseSpec(
                    "chart name must not be empty".into(),
                ));
            }
            if c.width < 64 || c.height < 64 {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "chart '{}' dimensions must be >= 64x64, got {}x{}",
                    c.name, c.width, c.height
                )));
            }
            if let Some(off) = c.offset {
                check_finite(off, &format!("chart '{}'.offset", c.name))?;
            }
            if c.kind == ChartKind::Slice && c.plane.is_none() {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "slice chart '{}' must specify a plane (xy, xz, or yz)",
                    c.name
                )));
            }
        }

        // Optional 3-level Roache GCI config.
        if let Some(ref gci) = self.gci {
            let min_r = crate::gci::MIN_GCI_REFINEMENT_RATIO;
            if !gci.refinement_ratio.is_finite() || gci.refinement_ratio < min_r {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "gci.refinement_ratio must be finite and >= {min_r}, got {} (hint: recommended 1.3-1.5)",
                    gci.refinement_ratio
                )));
            }
            if gci.levels != 3 {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "gci.levels must be exactly 3 for 3-level Roache Richardson extrapolation, got {}",
                    gci.levels
                )));
            }
            check_positive(gci.target_gci_pct, "gci.target_gci_pct")?;
        }

        // Optional Parametric Sweep config.
        if let Some(ref sweep) = self.sweep {
            if sweep.params.is_empty() {
                return Err(CfdError::InvalidCaseSpec(
                    "sweep.params must declare at least one parameter list (hint: e.g. [sweep.params] u_in = [0.01, 0.02, 0.04])".into(),
                ));
            }
            if sweep.max_points == 0 {
                return Err(CfdError::InvalidCaseSpec(
                    "sweep.max_points must be >= 1".into(),
                ));
            }
            for (key, values) in &sweep.params {
                if !is_valid_sweep_key(key) {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "sweep.params key '{key}' must be a valid parameter identifier or dotted path"
                    )));
                }
                if values.is_empty() {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "sweep.params.{key} must contain at least one value"
                    )));
                }
                for &v in values {
                    check_finite(v, &format!("sweep.params.{key}"))?;
                }
            }
        }

        Ok(())
    }

    pub fn has_variant(&self) -> bool {
        self.solver
            .run_variant
            .unwrap_or_else(|| self.hooks.iter().any(PhysicsHookSpec::has_variant))
    }

    pub fn thermal_active(&self) -> bool {
        if self.thermal.explicitly_disabled {
            return false;
        }
        self.thermal.enabled || has_thermal_declarations(&self.thermal, &self.patches, &self.hooks)
    }
}
