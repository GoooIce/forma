//! Declarative TOML/JSON `CaseSpec` schema and physical/structural validation.

use crate::error::{CfdError, Result};
use crate::toml_lite::from_toml_str;
use forma_core::Unit;
use forma_lang::Dialect;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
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

/// Thermal energy equation settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalSpec {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_t_ref")]
    pub initial_temperature: f64,
    #[serde(default, alias = "q_dot")]
    pub volumetric_heat_source: Option<f64>,
}

impl Default for ThermalSpec {
    fn default() -> Self {
        Self {
            enabled: false,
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

/// Self-contained CFD `Case Spec` pairing geometry, Boundary Patches, physical
/// properties, dual-variant Physics Hooks, meshing/solver controls, and charts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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

fn is_valid_identifier(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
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
        let spec: Self = from_toml_str(input)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Parse and validate a `CaseSpec` from JSON text.
    pub fn from_json_str(input: &str) -> Result<Self> {
        let spec: Self = serde_json::from_str(input)?;
        spec.validate()?;
        Ok(spec)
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
                "geometry must specify exactly one of 'script', 'script_file', or 'stl_file' (found {sources})"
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

        // Boundary Patches.
        if self.patches.is_empty() {
            return Err(CfdError::InvalidCaseSpec(
                "at least one inlet and one outlet Boundary Patch must be declared".into(),
            ));
        }
        let mut patch_names: BTreeSet<&str> = BTreeSet::new();
        let mut has_inlet = false;
        let mut has_outlet = false;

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
                        "inlet patch '{}' must specify velocity, velocity_magnitude, pressure, or a Physics Hook",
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

        if !has_inlet {
            return Err(CfdError::InvalidCaseSpec(
                "Case Spec must declare at least one 'inlet' Boundary Patch".into(),
            ));
        }
        if !has_outlet {
            return Err(CfdError::InvalidCaseSpec(
                "Case Spec must declare at least one 'outlet' Boundary Patch".into(),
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

        Ok(())
    }

    pub fn has_variant(&self) -> bool {
        self.solver
            .run_variant
            .unwrap_or_else(|| self.hooks.iter().any(PhysicsHookSpec::has_variant))
    }

    pub fn thermal_active(&self) -> bool {
        self.thermal.enabled
            || self.thermal.volumetric_heat_source.is_some()
            || self
                .patches
                .iter()
                .any(|p| p.temperature.is_some() || p.heat_flux.is_some())
            || self.hooks.iter().any(|h| {
                matches!(
                    h.field,
                    HookField::Temperature
                        | HookField::HeatSource
                        | HookField::HeatFlux
                        | HookField::ThermalConductivity
                )
            })
    }
}
