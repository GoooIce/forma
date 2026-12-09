//! Built-in structural & thermal `Solid Preset` catalog covering 6 engineering metals
//! and 5 FDM thermoplastics with in-plane (`yield_strength_xy`) and conservative
//! interlayer (`yield_strength_z`) strength metadata along `print_axis`.

use serde::{Deserialize, Serialize};

/// Standard reference temperature (20 °C = 293.15 K).
pub const DEFAULT_REFERENCE_TEMPERATURE_K: f64 = 293.15;

/// FDM build (layer-stacking) axis along which conservative interlayer `yield_strength_z`
/// governs out-of-plane / interlayer tension and safety factor `SF_z`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrintAxis {
    #[serde(alias = "+x", alias = "X", alias = "+X", alias = "-x", alias = "-X")]
    X,
    #[serde(alias = "+y", alias = "Y", alias = "+Y", alias = "-y", alias = "-Y")]
    Y,
    #[default]
    #[serde(alias = "+z", alias = "Z", alias = "+Z", alias = "-z", alias = "-Z")]
    Z,
}

impl PrintAxis {
    /// Zero-based Cartesian axis index (`0` = X, `1` = Y, `2` = Z).
    pub const fn axis_index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    /// Positive unit direction vector along the build axis.
    pub const fn unit_vector(self) -> [f64; 3] {
        match self {
            Self::X => [1.0, 0.0, 0.0],
            Self::Y => [0.0, 1.0, 0.0],
            Self::Z => [0.0, 0.0, 1.0],
        }
    }

    /// Canonical lowercase label (`"x"`, `"y"`, or `"z"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
}

/// Built-in structural and thermal `Solid Preset` definition in strict SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolidPreset {
    pub name: &'static str,
    pub description: &'static str,
    /// Young's modulus `E` in Pa.
    pub youngs_modulus: f64,
    /// Poisson's ratio `nu` (dimensionless, `0 <= nu < 0.5`).
    pub poissons_ratio: f64,
    /// Mass density `rho` in kg/m³.
    pub density: f64,
    /// Isotropic or in-plane (XY) yield strength in Pa.
    pub yield_strength_xy: f64,
    /// Conservative interlayer (Z / build-axis) yield strength in Pa for FDM polymers.
    /// `None` for isotropic metals.
    pub yield_strength_z: Option<f64>,
    /// Thermal conductivity `k` in W/(m·K).
    pub thermal_conductivity: f64,
    /// Linear coefficient of thermal expansion `alpha` in 1/K.
    pub thermal_expansion: f64,
    /// Stress-free reference temperature `t_ref` in K.
    pub reference_temperature: f64,
    /// True for FDM 3D-printed thermoplastics requiring dual `SF_xy` / `SF_z` reporting
    /// and mandatory interlayer anisotropy warnings.
    pub is_fdm: bool,
    /// Default build axis (`+Z`).
    pub print_axis: PrintAxis,
}

impl SolidPreset {
    /// Conservative interlayer yield strength in Pa (falls back to `yield_strength_xy` for isotropic metals).
    pub const fn effective_yield_z(self) -> f64 {
        match self.yield_strength_z {
            Some(yz) => yz,
            None => self.yield_strength_xy,
        }
    }
}

/// Built-in SI `Solid Preset` catalog (6 engineering metals + 5 FDM thermoplastics).
const SOLID_PRESETS: [SolidPreset; 11] = [
    // --- Engineering Metals (6) ---
    SolidPreset {
        name: "steel_a36",
        description: "ASTM A36 structural carbon steel (isotropic)",
        youngs_modulus: 200.0e9,
        poissons_ratio: 0.26,
        density: 7850.0,
        yield_strength_xy: 250.0e6,
        yield_strength_z: None,
        thermal_conductivity: 50.0,
        thermal_expansion: 11.7e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: false,
        print_axis: PrintAxis::Z,
    },
    SolidPreset {
        name: "steel_304",
        description: "AISI 304 austenitic stainless steel (isotropic)",
        youngs_modulus: 193.0e9,
        poissons_ratio: 0.29,
        density: 8000.0,
        yield_strength_xy: 215.0e6,
        yield_strength_z: None,
        thermal_conductivity: 16.2,
        thermal_expansion: 17.3e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: false,
        print_axis: PrintAxis::Z,
    },
    SolidPreset {
        name: "al_6061_t6",
        description: "Aluminum 6061-T6 structural alloy (isotropic)",
        youngs_modulus: 68.9e9,
        poissons_ratio: 0.33,
        density: 2700.0,
        yield_strength_xy: 276.0e6,
        yield_strength_z: None,
        thermal_conductivity: 167.0,
        thermal_expansion: 23.6e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: false,
        print_axis: PrintAxis::Z,
    },
    SolidPreset {
        name: "al_7075_t6",
        description: "Aluminum 7075-T6 aerospace alloy (isotropic)",
        youngs_modulus: 71.7e9,
        poissons_ratio: 0.33,
        density: 2810.0,
        yield_strength_xy: 503.0e6,
        yield_strength_z: None,
        thermal_conductivity: 130.0,
        thermal_expansion: 23.4e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: false,
        print_axis: PrintAxis::Z,
    },
    SolidPreset {
        name: "ti_6al_4v",
        description: "Titanium Ti-6Al-4V Grade 5 alloy (isotropic)",
        youngs_modulus: 113.8e9,
        poissons_ratio: 0.342,
        density: 4430.0,
        yield_strength_xy: 880.0e6,
        yield_strength_z: None,
        thermal_conductivity: 6.7,
        thermal_expansion: 8.6e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: false,
        print_axis: PrintAxis::Z,
    },
    SolidPreset {
        name: "brass_c360",
        description: "Free-machining Brass C36000 half-hard (isotropic)",
        youngs_modulus: 97.0e9,
        poissons_ratio: 0.31,
        density: 8500.0,
        yield_strength_xy: 310.0e6,
        yield_strength_z: None,
        thermal_conductivity: 115.0,
        thermal_expansion: 20.5e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: false,
        print_axis: PrintAxis::Z,
    },
    // --- FDM Thermoplastics (5) ---
    SolidPreset {
        name: "pla_fdm",
        description: "FDM printed PLA thermoplastic (anisotropic interlayer knockdown)",
        youngs_modulus: 2.8e9,
        poissons_ratio: 0.36,
        density: 1240.0,
        yield_strength_xy: 45.0e6,
        yield_strength_z: Some(22.0e6),
        thermal_conductivity: 0.13,
        thermal_expansion: 68.0e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: true,
        print_axis: PrintAxis::Z,
    },
    SolidPreset {
        name: "petg_fdm",
        description: "FDM printed PETG thermoplastic (anisotropic interlayer knockdown)",
        youngs_modulus: 2.1e9,
        poissons_ratio: 0.38,
        density: 1270.0,
        yield_strength_xy: 42.0e6,
        yield_strength_z: Some(24.0e6),
        thermal_conductivity: 0.19,
        thermal_expansion: 60.0e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: true,
        print_axis: PrintAxis::Z,
    },
    SolidPreset {
        name: "abs_fdm",
        description: "FDM printed ABS thermoplastic (anisotropic interlayer knockdown)",
        youngs_modulus: 2.0e9,
        poissons_ratio: 0.37,
        density: 1040.0,
        yield_strength_xy: 36.0e6,
        yield_strength_z: Some(18.0e6),
        thermal_conductivity: 0.17,
        thermal_expansion: 90.0e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: true,
        print_axis: PrintAxis::Z,
    },
    SolidPreset {
        name: "asa_fdm",
        description: "FDM printed ASA UV-resistant thermoplastic (anisotropic interlayer knockdown)",
        youngs_modulus: 2.1e9,
        poissons_ratio: 0.37,
        density: 1070.0,
        yield_strength_xy: 38.0e6,
        yield_strength_z: Some(20.0e6),
        thermal_conductivity: 0.18,
        thermal_expansion: 85.0e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: true,
        print_axis: PrintAxis::Z,
    },
    SolidPreset {
        name: "pa_cf",
        description: "FDM printed carbon-fiber reinforced Nylon PA-CF (strong interlayer anisotropy)",
        youngs_modulus: 6.5e9,
        poissons_ratio: 0.35,
        density: 1220.0,
        yield_strength_xy: 68.0e6,
        yield_strength_z: Some(25.0e6),
        thermal_conductivity: 0.35,
        thermal_expansion: 25.0e-6,
        reference_temperature: DEFAULT_REFERENCE_TEMPERATURE_K,
        is_fdm: true,
        print_axis: PrintAxis::Z,
    },
];

const SOLID_PRESET_NAMES: [&str; 11] = [
    "steel_a36",
    "steel_304",
    "al_6061_t6",
    "al_7075_t6",
    "ti_6al_4v",
    "brass_c360",
    "pla_fdm",
    "petg_fdm",
    "abs_fdm",
    "asa_fdm",
    "pa_cf",
];

/// Return the full catalog of built-in `Solid Presets` (6 engineering metals + 5 FDM polymers).
pub fn list_solid_presets() -> &'static [SolidPreset] {
    &SOLID_PRESETS
}

/// Return the canonical names of all built-in `Solid Presets`.
pub fn solid_preset_names() -> &'static [&'static str] {
    &SOLID_PRESET_NAMES
}

/// Look up a built-in `Solid Preset` by name (case-insensitive, trimmed, accepts `-` or `_`
/// separators and common unambiguous engineering shorthands).
pub fn solid_preset(name: &str) -> Option<SolidPreset> {
    let key = name.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "steel_a36" | "a36" | "steel" => Some(SOLID_PRESETS[0]),
        "steel_304" | "ss304" | "304" | "stainless_304" => Some(SOLID_PRESETS[1]),
        "al_6061_t6" | "al_6061" | "al6061" | "6061_t6" | "aluminum_6061" => Some(SOLID_PRESETS[2]),
        "al_7075_t6" | "al_7075" | "al7075" | "7075_t6" | "aluminum_7075" => Some(SOLID_PRESETS[3]),
        "ti_6al_4v" | "ti6al4v" | "titanium_g5" | "ti_grade5" => Some(SOLID_PRESETS[4]),
        "brass_c360" | "c360" | "brass" => Some(SOLID_PRESETS[5]),
        "pla_fdm" | "pla" => Some(SOLID_PRESETS[6]),
        "petg_fdm" | "petg" => Some(SOLID_PRESETS[7]),
        "abs_fdm" | "abs" => Some(SOLID_PRESETS[8]),
        "asa_fdm" | "asa" => Some(SOLID_PRESETS[9]),
        "pa_cf" | "pacf" | "pa_cf_fdm" | "nylon_cf" => Some(SOLID_PRESETS[10]),
        _ => None,
    }
}
