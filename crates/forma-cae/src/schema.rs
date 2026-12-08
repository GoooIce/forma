//! Domain-neutral CAE schema types shared across `Case Spec` definitions (`forma-cfd`, `forma-fea`).

use forma_core::Unit;
use forma_lang::Dialect;
use serde::{Deserialize, Serialize};

/// Model coordinate unit declared on a `Case Spec`.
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

/// Geometry input source for a CAE case (exactly one source must be specified).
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
