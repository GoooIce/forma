//! Consumer for versioned `forma.print-handoff.v1` manifests emitted by `forma-print orient`
//! and MCP `print_prep`.
//!
//! Resolves oriented mesh geometry (relative to the manifest directory or absolute), validates
//! schema version, millimeter units, build axis (`print_axis`), and deterministically maps the
//! 5 shared FDM materials (`PLA`, `PETG`, `ABS`, `ASA`, `PA_CF`) to `forma-fea` `Solid Presets`
//! while failing loudly with actionable missing-property instructions for unmapped materials.

use crate::error::{FeaError, Result};
use crate::presets::PrintAxis;
use forma_cae::schema::LengthUnit;
use forma_core::PolyMesh;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Supported versioned schema identifier emitted by `forma-print`.
pub const PRINT_HANDOFF_SCHEMA_V1: &str = "forma.print-handoff.v1";

/// Physical coordinate unit required by `forma.print-handoff.v1`.
pub const PRINT_HANDOFF_UNITS_MM: &str = "mm";

/// Traceability summary preserved on `CaseSpec`, `FeaPipelineReport`, `FeaInspectReport`,
/// and `FeaExportReport` when a case was backed by a `forma.print-handoff.v1` manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrintHandoffInfo {
    pub schema: String,
    #[serde(default)]
    pub manifest_path: String,
    pub mesh_path: String,
    pub units: String,
    pub print_axis: PrintAxis,
    #[serde(default)]
    pub printer_id: String,
    pub material_id: String,
    #[serde(default)]
    pub rotated_from_input: bool,
    #[serde(default)]
    pub printable: bool,
    #[serde(default)]
    pub overhang_area_pct: f64,
    #[serde(default)]
    pub floating_islands: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_mm: Option<[f64; 3]>,
}

impl PrintHandoffInfo {
    /// Emit a single-line compact handoff traceability summary shared across pipeline,
    /// inspect, and export reports.
    pub fn compact_line(&self) -> String {
        format!(
            "handoff: printer={} mat={} axis={} printable={} overhang={:.1}% islands={}",
            self.printer_id,
            self.material_id,
            self.print_axis.as_str(),
            self.printable,
            self.overhang_area_pct,
            self.floating_islands
        )
    }
}

/// Validated handoff manifest resolution payload consumed during `CaseSpec` normalization.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedPrintHandoff {
    pub info: PrintHandoffInfo,
    pub unit: LengthUnit,
    pub resolved_mesh_path: PathBuf,
}

#[derive(Debug, Deserialize)]
struct RawPrintHandoffRotation {
    #[serde(default)]
    rotated_from_input: bool,
}

#[derive(Debug, Deserialize)]
struct RawPrintHandoffPrintability {
    #[serde(default)]
    printable: bool,
    #[serde(default)]
    overhang_area_pct: f64,
    #[serde(default)]
    floating_islands: usize,
    #[serde(default)]
    size_mm: Option<[f64; 3]>,
}

#[derive(Debug, Deserialize)]
struct RawPrintHandoffV1 {
    schema: String,
    units: String,
    mesh_path: String,
    print_axis: String,
    #[serde(default)]
    printer_id: String,
    material_id: String,
    #[serde(default)]
    rotation: Option<RawPrintHandoffRotation>,
    #[serde(default)]
    printability: Option<RawPrintHandoffPrintability>,
}

/// Deterministically map one of the 5 shared `forma-print` FDM material IDs to its matching
/// `forma-fea` anisotropic FDM `Solid Preset`.
///
/// Unmapped print materials (`TPU`, `RESIN_STD`, `RESIN_TOUGH`, `SLS_PA12`, etc.) return `None`
/// and must never be silently estimated or defaulted.
pub fn map_print_material_id(material_id: &str) -> Option<&'static str> {
    let normalized = material_id.trim().to_ascii_uppercase().replace('-', "_");
    match normalized.as_str() {
        "PLA" => Some("pla_fdm"),
        "PETG" => Some("petg_fdm"),
        "ABS" => Some("abs_fdm"),
        "ASA" => Some("asa_fdm"),
        "PA_CF" => Some("pa_cf"),
        _ => None,
    }
}

/// Build an actionable validation error when a `print_handoff` manifest declares an unmapped
/// print material and no explicit `[material]` override was supplied in the `Case Spec`.
pub fn unsupported_print_material_error(material_id: &str) -> FeaError {
    FeaError::InvalidCaseSpec(format!(
        "print_handoff material_id '{material_id}' has no built-in forma-fea Solid Preset (supported FDM handoff materials: PLA -> pla_fdm, PETG -> petg_fdm, ABS -> abs_fdm, ASA -> asa_fdm, PA_CF -> pa_cf); provide an explicit [material] override with structural properties E, nu, rho, yield_xy, and yield_z (for anisotropic interlayer SF_z)"
    ))
}

/// Parse a `print_axis` string declared in a `forma.print-handoff.v1` manifest.
pub fn parse_handoff_print_axis(raw: &str, manifest_path: &Path) -> Result<PrintAxis> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "x" | "+x" | "-x" => Ok(PrintAxis::X),
        "y" | "+y" | "-y" => Ok(PrintAxis::Y),
        "z" | "+z" | "-z" => Ok(PrintAxis::Z),
        _ => Err(FeaError::InvalidCaseSpec(format!(
            "invalid print_handoff print_axis '{}' in '{}' (expected 'x', 'y', or 'z')",
            raw,
            manifest_path.display()
        ))),
    }
}

/// Load and strictly validate a `forma.print-handoff.v1` JSON manifest referenced by a `Case Spec`.
///
/// - `raw_path` is resolved relative to `base_dir` (the `Case Spec` file directory) if non-absolute,
///   or relative to the current working directory when `base_dir` is `None`.
/// - `manifest.mesh_path` is resolved relative to the manifest's parent directory if non-absolute.
pub fn load_print_handoff(
    raw_path: &str,
    base_dir: Option<&Path>,
) -> Result<ResolvedPrintHandoff> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err(FeaError::InvalidCaseSpec(
            "print_handoff path must not be empty".into(),
        ));
    }

    let raw = Path::new(trimmed);
    let manifest_path = if raw.is_absolute() {
        raw.to_path_buf()
    } else if let Some(dir) = base_dir.filter(|d| !d.as_os_str().is_empty()) {
        dir.join(raw)
    } else {
        raw.to_path_buf()
    };

    let text = std::fs::read_to_string(&manifest_path).map_err(|e| {
        FeaError::InvalidCaseSpec(format!(
            "failed to read print_handoff manifest '{}': {e}",
            manifest_path.display()
        ))
    })?;

    let val: Value = serde_json::from_str(&text).map_err(|e| {
        FeaError::InvalidCaseSpec(format!(
            "invalid print_handoff manifest JSON '{}': {e}",
            manifest_path.display()
        ))
    })?;

    let obj = val.as_object().ok_or_else(|| {
        FeaError::InvalidCaseSpec(format!(
            "print_handoff manifest '{}' must be a JSON object",
            manifest_path.display()
        ))
    })?;

    let schema = obj
        .get("schema")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            FeaError::InvalidCaseSpec(format!(
                "print_handoff manifest '{}' is missing required string field 'schema' (expected '{PRINT_HANDOFF_SCHEMA_V1}')",
                manifest_path.display()
            ))
        })?;
    if schema != PRINT_HANDOFF_SCHEMA_V1 {
        return Err(FeaError::InvalidCaseSpec(format!(
            "unsupported print_handoff schema '{schema}' in '{}' (expected '{PRINT_HANDOFF_SCHEMA_V1}')",
            manifest_path.display()
        )));
    }

    let raw_manifest: RawPrintHandoffV1 = serde_json::from_value(val).map_err(|e| {
        FeaError::InvalidCaseSpec(format!(
            "invalid print_handoff v1 manifest '{}': {e}",
            manifest_path.display()
        ))
    })?;

    let units_trimmed = raw_manifest.units.trim();
    let unit = if units_trimmed == PRINT_HANDOFF_UNITS_MM {
        LengthUnit::Millimeter
    } else {
        return Err(FeaError::InvalidCaseSpec(format!(
            "unsupported print_handoff units '{}' in '{}' (expected '{PRINT_HANDOFF_UNITS_MM}')",
            raw_manifest.units,
            manifest_path.display()
        )));
    };

    let print_axis = parse_handoff_print_axis(&raw_manifest.print_axis, &manifest_path)?;

    let mesh_str = raw_manifest.mesh_path.trim();
    if mesh_str.is_empty() {
        return Err(FeaError::InvalidCaseSpec(format!(
            "print_handoff manifest '{}' has empty 'mesh_path'",
            manifest_path.display()
        )));
    }

    let mesh_rel = Path::new(mesh_str);
    let resolved_mesh = if mesh_rel.is_absolute() {
        mesh_rel.to_path_buf()
    } else {
        match manifest_path.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir.join(mesh_rel),
            _ => mesh_rel.to_path_buf(),
        }
    };

    let canonical_mesh =
        validate_handoff_mesh_path(&resolved_mesh, mesh_str, Some(&manifest_path))?;
    let canonical_manifest = std::fs::canonicalize(&manifest_path).unwrap_or(manifest_path);

    let rotated_from_input = raw_manifest
        .rotation
        .as_ref()
        .is_some_and(|r| r.rotated_from_input);
    let (printable, overhang_area_pct, floating_islands, size_mm) = match raw_manifest.printability
    {
        Some(p) => {
            if !p.overhang_area_pct.is_finite() {
                return Err(FeaError::InvalidCaseSpec(format!(
                    "print_handoff manifest '{}' has non-finite printability.overhang_area_pct",
                    canonical_manifest.display()
                )));
            }
            if let Some(sz) = p.size_mm {
                validate_size_mm(sz, Some(&canonical_manifest))?;
            }
            (p.printable, p.overhang_area_pct, p.floating_islands, p.size_mm)
        }
        None => (false, 0.0, 0, None),
    };

    let info = PrintHandoffInfo {
        schema: raw_manifest.schema,
        manifest_path: canonical_manifest.display().to_string(),
        mesh_path: canonical_mesh.display().to_string(),
        units: units_trimmed.to_string(),
        print_axis,
        printer_id: raw_manifest.printer_id,
        material_id: raw_manifest.material_id,
        rotated_from_input,
        printable,
        overhang_area_pct,
        floating_islands,
        size_mm,
    };

    Ok(ResolvedPrintHandoff {
        info,
        unit,
        resolved_mesh_path: canonical_mesh,
    })
}

fn validate_size_mm(size_mm: [f64; 3], manifest_path: Option<&Path>) -> Result<()> {
    if size_mm.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Ok(());
    }
    match manifest_path {
        Some(p) => Err(FeaError::InvalidCaseSpec(format!(
            "print_handoff manifest '{}' has invalid printability.size_mm {:?} (all 3 axes must be finite and > 0)",
            p.display(),
            size_mm
        ))),
        None => Err(FeaError::InvalidCaseSpec(format!(
            "print_handoff has invalid size_mm {size_mm:?} (all 3 axes must be finite and > 0)"
        ))),
    }
}

fn validate_handoff_mesh_path(
    resolved_mesh: &Path,
    raw_mesh_str: &str,
    manifest_path: Option<&Path>,
) -> Result<PathBuf> {
    if !resolved_mesh.is_file() {
        return match manifest_path {
            Some(mp) => Err(FeaError::InvalidCaseSpec(format!(
                "print_handoff referenced mesh file not found: '{}' (resolved from mesh_path='{}' in '{}')",
                resolved_mesh.display(),
                raw_mesh_str,
                mp.display()
            ))),
            None => Err(FeaError::InvalidCaseSpec(format!(
                "print_handoff referenced mesh file not found: '{}' (resolved from mesh_path='{}')",
                resolved_mesh.display(),
                raw_mesh_str
            ))),
        };
    }

    let ext = resolved_mesh
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if !matches!(ext.as_str(), "stl" | "obj" | "glb") {
        return Err(FeaError::InvalidCaseSpec(format!(
            "print_handoff mesh '{}' has unsupported format '.{ext}' for forma-fea import (supported: .stl, .obj, .glb; re-run `forma-print orient --out <file>.stl --handoff ...`)",
            resolved_mesh.display()
        )));
    }

    Ok(std::fs::canonicalize(resolved_mesh).unwrap_or_else(|_| resolved_mesh.to_path_buf()))
}

/// Strictly validate an inline (already-deserialized) `PrintHandoffInfo` map provided
/// directly inside a TOML/JSON `Case Spec` (`schema`, `units`, finite metadata, mesh file
/// existence, and supported `.stl`/`.obj`/`.glb` extension).
pub fn validate_print_handoff_info(
    mut info: PrintHandoffInfo,
    base_dir: Option<&Path>,
) -> Result<ResolvedPrintHandoff> {
    if info.schema != PRINT_HANDOFF_SCHEMA_V1 {
        return Err(FeaError::InvalidCaseSpec(format!(
            "unsupported print_handoff schema '{}' (expected '{PRINT_HANDOFF_SCHEMA_V1}')",
            info.schema
        )));
    }

    let units_trimmed = info.units.trim();
    let unit = if units_trimmed == PRINT_HANDOFF_UNITS_MM {
        LengthUnit::Millimeter
    } else {
        return Err(FeaError::InvalidCaseSpec(format!(
            "unsupported print_handoff units '{}' (expected '{PRINT_HANDOFF_UNITS_MM}')",
            info.units
        )));
    };

    if !info.overhang_area_pct.is_finite() {
        return Err(FeaError::InvalidCaseSpec(
            "print_handoff has non-finite overhang_area_pct".into(),
        ));
    }
    if let Some(sz) = info.size_mm {
        validate_size_mm(sz, None)?;
    }

    let mesh_str = info.mesh_path.trim();
    if mesh_str.is_empty() {
        return Err(FeaError::InvalidCaseSpec(
            "print_handoff has empty 'mesh_path'".into(),
        ));
    }
    let mesh_rel = Path::new(mesh_str);
    let resolved_mesh = if mesh_rel.is_absolute() {
        mesh_rel.to_path_buf()
    } else if let Some(dir) = base_dir.filter(|d| !d.as_os_str().is_empty()) {
        dir.join(mesh_rel)
    } else if let Some(dir) = Path::new(info.manifest_path.trim())
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
    {
        dir.join(mesh_rel)
    } else {
        mesh_rel.to_path_buf()
    };

    let canonical_mesh = validate_handoff_mesh_path(&resolved_mesh, mesh_str, None)?;
    info.units = units_trimmed.to_string();
    info.mesh_path = canonical_mesh.display().to_string();

    Ok(ResolvedPrintHandoff {
        info,
        unit,
        resolved_mesh_path: canonical_mesh,
    })
}

/// Verify that a loaded oriented mesh's bounding-box dimensions (converted to `mm`) match
/// the manifest's declared `printability.size_mm` within a combined absolute+relative tolerance
/// (`max(0.05 mm, 2% relative)` per axis), catching 1000x metre/mm rescaling or stale/replaced
/// STL/OBJ/GLB files before meshing or solving.
pub fn verify_handoff_mesh_extent(
    mesh: &PolyMesh,
    effective_unit: LengthUnit,
    handoff: &PrintHandoffInfo,
) -> Result<()> {
    let Some(expected_mm) = handoff.size_mm else {
        return Ok(());
    };
    if mesh.verts.is_empty() {
        return Ok(());
    }
    let aabb = mesh.aabb();
    let sz = aabb.size();
    let to_mm = effective_unit.meters_per_unit() * 1_000.0;
    let actual_mm = [sz.x * to_mm, sz.y * to_mm, sz.z * to_mm];

    for axis in 0..3 {
        let exp = expected_mm[axis];
        let act = actual_mm[axis];
        let tol = 0.05_f64.max(0.02 * exp.abs());
        if !act.is_finite() || (act - exp).abs() > tol {
            return Err(FeaError::InvalidCaseSpec(format!(
                "print_handoff mesh '{}' bounding-box extent [{:.3}, {:.3}, {:.3}] mm does not match manifest printability.size_mm [{:.3}, {:.3}, {:.3}] mm (possible unit/scale mismatch such as m vs mm, or stale/replaced mesh file; re-run `forma-print orient --out ... --handoff ...`)",
                handoff.mesh_path,
                actual_mm[0],
                actual_mm[1],
                actual_mm[2],
                expected_mm[0],
                expected_mm[1],
                expected_mm[2],
            )));
        }
    }
    Ok(())
}
