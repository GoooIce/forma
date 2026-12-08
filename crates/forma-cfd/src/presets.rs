//! Built-in thermo-physical `Fluid Preset` catalog and boundary velocity profile
//! shorthand expansion (`parabolic(...)`, `uniform(...)`).

use crate::case_spec::{FluidSpec, HookTarget, PhysicsHookSpec};
use crate::error::{CfdError, Result};
use crate::patches::BoundPatch;
use forma_core::PolyMesh;
use std::collections::BTreeMap;

/// Built-in thermo-physical `Fluid Preset` definition at standard reference temperature (SI units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidPreset {
    pub name: &'static str,
    pub description: &'static str,
    pub density: f64,
    pub viscosity: f64,
    pub specific_heat: f64,
    pub thermal_conductivity: f64,
    pub reference_temperature: f64,
}

impl FluidPreset {
    /// Materialize this `Fluid Preset` into a canonical [`FluidSpec`].
    pub fn to_fluid_spec(self) -> FluidSpec {
        FluidSpec {
            name: self.name.to_string(),
            density: self.density,
            viscosity: self.viscosity,
            specific_heat: self.specific_heat,
            thermal_conductivity: self.thermal_conductivity,
            reference_temperature: self.reference_temperature,
            reference_pressure: 0.0,
        }
    }
}

/// Built-in SI `Fluid Preset` catalog at 300 K.
const FLUID_PRESETS: [FluidPreset; 4] = [
    FluidPreset {
        name: "water",
        description: "Liquid water at 300 K, 1 atm",
        density: 998.2,
        viscosity: 1.002e-3,
        specific_heat: 4182.0,
        thermal_conductivity: 0.60,
        reference_temperature: 300.0,
    },
    FluidPreset {
        name: "air",
        description: "Dry air at 300 K, 1 atm",
        density: 1.177,
        viscosity: 1.846e-5,
        specific_heat: 1005.0,
        thermal_conductivity: 0.0263,
        reference_temperature: 300.0,
    },
    FluidPreset {
        name: "glycol50",
        description: "50/50 ethylene glycol-water coolant at 300 K",
        density: 1065.0,
        viscosity: 3.8e-3,
        specific_heat: 3300.0,
        thermal_conductivity: 0.40,
        reference_temperature: 300.0,
    },
    FluidPreset {
        name: "oil",
        description: "Synthetic heat-transfer oil at 300 K",
        density: 870.0,
        viscosity: 0.045,
        specific_heat: 1900.0,
        thermal_conductivity: 0.145,
        reference_temperature: 300.0,
    },
];

const FLUID_PRESET_NAMES: [&str; 4] = ["water", "air", "glycol50", "oil"];

/// Return the full catalog of built-in `Fluid Presets`.
pub fn list_fluid_presets() -> &'static [FluidPreset] {
    &FLUID_PRESETS
}

/// Return the canonical names of all built-in `Fluid Presets`.
pub fn fluid_preset_names() -> &'static [&'static str] {
    &FLUID_PRESET_NAMES
}

/// Look up a built-in `Fluid Preset` by name (case-insensitive, trimmed).
pub fn fluid_preset(name: &str) -> Option<FluidPreset> {
    let key = name.trim().to_ascii_lowercase();
    match key.as_str() {
        "water" => Some(FLUID_PRESETS[0]),
        "air" => Some(FLUID_PRESETS[1]),
        "glycol50" | "glycol_50" | "glycol-50" => Some(FLUID_PRESETS[2]),
        "oil" | "thermal_oil" | "thermal-oil" => Some(FLUID_PRESETS[3]),
        _ => None,
    }
}

/// Deferred geometry-adaptation metadata for `parabolic(...)` profile shorthands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParabolicHint {
    /// `parabolic(u_avg)` — derive transverse axes, circular vs rectangular shape,
    /// center, and radius / half-extents automatically from the bound `Boundary Patch`.
    Auto { u_avg: f64 },
    /// `parabolic(u_avg, r)` — use explicit radius / half-width `r` with transverse axes
    /// adapted to the bound `Boundary Patch`.
    Radius { u_avg: f64, radius: f64 },
    /// `parabolic(u_avg, half_a, half_b)` — explicit rectangular half-extents along the
    /// transverse axes of the bound `Boundary Patch`.
    Rect {
        u_avg: f64,
        half_a: f64,
        half_b: f64,
    },
}

/// Canonical expansion of a profile shorthand string (`parabolic(...)`, `uniform(...)`,
/// or a raw `Physics Hook` expression).
#[derive(Debug, Clone, PartialEq)]
pub struct ExpandedProfile {
    /// Compilable `Physics Hook` expression string.
    pub expression: String,
    /// Named parameters referenced by `expression`.
    pub params: BTreeMap<String, f64>,
    /// Present when `expression` came from `parabolic(...)` and can be specialized
    /// to a bound `Boundary Patch`'s orientation, centroid, and cross-section shape.
    pub geometry_hint: Option<ParabolicHint>,
}

pub(crate) const PARAM_U_AVG: &str = "u_avg";
pub(crate) const PARAM_R_AUTO: &str = "r_auto";
pub(crate) const PARAM_R_REF: &str = "r_ref";
pub(crate) const PARAM_HALF_A_REF: &str = "half_a_ref";
pub(crate) const PARAM_HALF_B_REF: &str = "half_b_ref";

pub(crate) const EXPR_PARABOLIC_AUTO: &str =
    "2.0 * u_avg * max(0.0, 1.0 - (r / r_auto) * (r / r_auto))";
pub(crate) const EXPR_PARABOLIC_RADIUS: &str =
    "2.0 * u_avg * max(0.0, 1.0 - (r / r_ref) * (r / r_ref))";
pub(crate) const EXPR_PARABOLIC_RECT: &str =
    "2.25 * u_avg * max(0.0, 1.0 - (x / half_a_ref) * (x / half_a_ref)) * max(0.0, 1.0 - (y / half_b_ref) * (y / half_b_ref))";

const PROFILE_HINT: &str =
    "hint: use parabolic(u_avg), parabolic(u_avg, r), parabolic(u_avg, half_a, half_b), uniform(u), or a valid Physics Hook expression";

fn parse_call_args(raw: &str, fn_name: &str) -> Option<Result<Vec<f64>>> {
    let rest = raw.strip_prefix(fn_name)?;
    let rest = rest.trim_start();
    let inner = rest.strip_prefix('(')?;
    let Some(body) = inner.strip_suffix(')') else {
        return Some(Err(CfdError::InvalidCaseSpec(format!(
            "unterminated '{fn_name}(...)' profile shorthand '{raw}' ({PROFILE_HINT})"
        ))));
    };
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Some(Ok(Vec::new()));
    }
    let mut args = Vec::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        let val = match tok.parse::<f64>() {
            Ok(v) if v.is_finite() => v,
            _ => {
                return Some(Err(CfdError::InvalidCaseSpec(format!(
                    "invalid numeric argument '{tok}' in '{raw}' ({PROFILE_HINT})"
                ))));
            }
        };
        args.push(val);
    }
    Some(Ok(args))
}

/// If `raw` is a `uniform(u)` shorthand, return `Some(Ok(u))` (or `Some(Err(..))` on invalid syntax).
pub(crate) fn try_parse_uniform(raw: &str) -> Option<Result<f64>> {
    let trimmed = raw.trim();
    let args = match parse_call_args(trimmed, "uniform")? {
        Ok(a) => a,
        Err(e) => return Some(Err(e)),
    };
    if args.len() != 1 {
        return Some(Err(CfdError::InvalidCaseSpec(format!(
            "uniform(...) expects exactly 1 argument, got {} in '{trimmed}' ({PROFILE_HINT})",
            args.len()
        ))));
    }
    let u = args[0];
    if !u.is_finite() || u < 0.0 {
        return Some(Err(CfdError::InvalidCaseSpec(format!(
            "uniform(u) velocity must be finite and >= 0, got {u} ({PROFILE_HINT})"
        ))));
    }
    Some(Ok(u))
}

/// Expand a velocity profile shorthand (`parabolic(...)`, `uniform(...)`) or pass through
/// a raw `Physics Hook` expression string unchanged.
///
/// Supported shorthands:
/// - `uniform(u)` -> constant speed `u`
/// - `parabolic(u_avg)` -> parabolic laminar profile whose radius/half-extents and transverse
///   axes auto-resolve from the bound `Boundary Patch` (and compile cleanly statically)
/// - `parabolic(u_avg, r)` -> parabolic profile with explicit radius/half-width `r`
/// - `parabolic(u_avg, half_a, half_b)` -> rectangular parabolic profile with explicit half-extents
pub fn expand_profile_shorthand(raw: &str) -> Result<ExpandedProfile> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CfdError::InvalidCaseSpec(format!(
            "velocity profile string must not be empty ({PROFILE_HINT})"
        )));
    }

    if let Some(u_res) = try_parse_uniform(trimmed) {
        let u = u_res?;
        let mut params = BTreeMap::new();
        params.insert(PARAM_U_AVG.to_string(), u);
        return Ok(ExpandedProfile {
            expression: PARAM_U_AVG.to_string(),
            params,
            geometry_hint: None,
        });
    }

    if let Some(args_res) = parse_call_args(trimmed, "parabolic") {
        let args = args_res?;
        match args.as_slice() {
            [u_avg] => {
                if *u_avg < 0.0 {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "parabolic(u_avg) mean velocity must be >= 0, got {u_avg} ({PROFILE_HINT})"
                    )));
                }
                let mut params = BTreeMap::new();
                params.insert(PARAM_U_AVG.to_string(), *u_avg);
                params.insert(PARAM_R_AUTO.to_string(), 1.0);
                return Ok(ExpandedProfile {
                    expression: EXPR_PARABOLIC_AUTO.to_string(),
                    params,
                    geometry_hint: Some(ParabolicHint::Auto { u_avg: *u_avg }),
                });
            }
            [u_avg, r] => {
                if *u_avg < 0.0 {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "parabolic(u_avg, r) mean velocity must be >= 0, got {u_avg} ({PROFILE_HINT})"
                    )));
                }
                if *r <= 0.0 {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "parabolic(u_avg, r) radius/half-width must be > 0, got {r} ({PROFILE_HINT})"
                    )));
                }
                let mut params = BTreeMap::new();
                params.insert(PARAM_U_AVG.to_string(), *u_avg);
                params.insert(PARAM_R_REF.to_string(), *r);
                return Ok(ExpandedProfile {
                    expression: EXPR_PARABOLIC_RADIUS.to_string(),
                    params,
                    geometry_hint: Some(ParabolicHint::Radius {
                        u_avg: *u_avg,
                        radius: *r,
                    }),
                });
            }
            [u_avg, half_a, half_b] => {
                if *u_avg < 0.0 {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "parabolic(u_avg, half_a, half_b) mean velocity must be >= 0, got {u_avg} ({PROFILE_HINT})"
                    )));
                }
                if *half_a <= 0.0 || *half_b <= 0.0 {
                    return Err(CfdError::InvalidCaseSpec(format!(
                        "parabolic(u_avg, half_a, half_b) half-extents must be > 0, got ({half_a}, {half_b}) ({PROFILE_HINT})"
                    )));
                }
                let mut params = BTreeMap::new();
                params.insert(PARAM_U_AVG.to_string(), *u_avg);
                params.insert(PARAM_HALF_A_REF.to_string(), *half_a);
                params.insert(PARAM_HALF_B_REF.to_string(), *half_b);
                return Ok(ExpandedProfile {
                    expression: EXPR_PARABOLIC_RECT.to_string(),
                    params,
                    geometry_hint: Some(ParabolicHint::Rect {
                        u_avg: *u_avg,
                        half_a: *half_a,
                        half_b: *half_b,
                    }),
                });
            }
            _ => {
                return Err(CfdError::InvalidCaseSpec(format!(
                    "parabolic(...) expects 1, 2, or 3 arguments, got {} in '{trimmed}' ({PROFILE_HINT})",
                    args.len()
                )));
            }
        }
    }

    Ok(ExpandedProfile {
        expression: trimmed.to_string(),
        params: BTreeMap::new(),
        geometry_hint: None,
    })
}

#[derive(Debug, Clone, Copy)]
struct PatchCrossSection {
    axis_a: &'static str,
    axis_b: &'static str,
    center_a: f64,
    center_b: f64,
    half_a: f64,
    half_b: f64,
    is_circular: bool,
}

fn analyze_patch_cross_section(patch: &BoundPatch, mesh: &PolyMesh) -> Option<PatchCrossSection> {
    if patch.face_indices.is_empty() {
        return None;
    }

    let mut avg_n = [0.0_f64; 3];
    for &fi in &patch.face_indices {
        let area = mesh.face_area(fi);
        let n = mesh.face_normal(fi);
        avg_n[0] += n.x * area;
        avg_n[1] += n.y * area;
        avg_n[2] += n.z * area;
    }

    let ax = avg_n[0].abs();
    let ay = avg_n[1].abs();
    let az = avg_n[2].abs();
    let (idx_a, idx_b, axis_a, axis_b) = if ax >= ay && ax >= az {
        (1usize, 2usize, "y", "z")
    } else if ay >= ax && ay >= az {
        (0usize, 2usize, "x", "z")
    } else {
        (0usize, 1usize, "x", "y")
    };

    let mut min_a = f64::INFINITY;
    let mut max_a = f64::NEG_INFINITY;
    let mut min_b = f64::INFINITY;
    let mut max_b = f64::NEG_INFINITY;

    for &fi in &patch.face_indices {
        for &vi in &mesh.faces[fi].verts {
            let v = mesh.verts[vi];
            let coords = [v.x, v.y, v.z];
            min_a = min_a.min(coords[idx_a]);
            max_a = max_a.max(coords[idx_a]);
            min_b = min_b.min(coords[idx_b]);
            max_b = max_b.max(coords[idx_b]);
        }
    }

    let half_a = 0.5 * (max_a - min_a);
    let half_b = 0.5 * (max_b - min_b);
    if !half_a.is_finite() || !half_b.is_finite() || half_a <= 1e-12 || half_b <= 1e-12 {
        return None;
    }

    let center_a = 0.5 * (min_a + max_a);
    let center_b = 0.5 * (min_b + max_b);
    let bbox_area = (2.0 * half_a) * (2.0 * half_b);
    let fill_ratio = patch.area_m2 / bbox_area;
    let aspect_diff = (half_a - half_b).abs() / half_a.max(half_b);
    // Regular inscribed N-gon (N >= 12) has fill_ratio in [0.75, pi/4 ~= 0.7854],
    // whereas axis-aligned rectangles have fill_ratio ~= 1.0.
    let is_circular = aspect_diff < 0.05 && fill_ratio > 0.65 && fill_ratio < 0.88;

    Some(PatchCrossSection {
        axis_a,
        axis_b,
        center_a,
        center_b,
        half_a,
        half_b,
        is_circular,
    })
}

fn format_shifted_axis(axis: &str, center: f64) -> String {
    if center.abs() < 1e-12 {
        axis.to_string()
    } else if center > 0.0 {
        format!("({axis} - {center})")
    } else {
        format!("({axis} + {})", -center)
    }
}

fn circular_parabolic_expr(cs: &PatchCrossSection) -> String {
    let da = format_shifted_axis(cs.axis_a, cs.center_a);
    let db = format_shifted_axis(cs.axis_b, cs.center_b);
    format!("2.0 * u_avg * max(0.0, 1.0 - ({da} * {da} + {db} * {db}) / (r_pipe * r_pipe))")
}

fn rectangular_parabolic_expr(cs: &PatchCrossSection) -> String {
    let da = format_shifted_axis(cs.axis_a, cs.center_a);
    let db = format_shifted_axis(cs.axis_b, cs.center_b);
    format!(
        "2.25 * u_avg * max(0.0, 1.0 - ({da} / half_a) * ({da} / half_a)) * max(0.0, 1.0 - ({db} / half_b) * ({db} / half_b))"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParabolicExprKind {
    Auto,
    Radius,
    Rect,
}

fn classify_parabolic_expr(expr: &str) -> Option<ParabolicExprKind> {
    if expr == EXPR_PARABOLIC_AUTO {
        Some(ParabolicExprKind::Auto)
    } else if expr == EXPR_PARABOLIC_RADIUS {
        Some(ParabolicExprKind::Radius)
    } else if expr == EXPR_PARABOLIC_RECT {
        Some(ParabolicExprKind::Rect)
    } else {
        None
    }
}

/// Adapt any deferred `parabolic(...)` shorthand hook to the actual bound `Boundary Patch`
/// orientation, centroid, circular-vs-rectangular cross-section, and radius/half-extents.
///
/// Idempotent: already-resolved hooks and user-written expressions are returned untouched.
pub(crate) fn resolve_parabolic_hook_for_patch(
    hook: &mut PhysicsHookSpec,
    patch: &BoundPatch,
    mesh: &PolyMesh,
) {
    if hook.target != HookTarget::BoundaryProfile {
        return;
    }

    let base_kind = classify_parabolic_expr(&hook.baseline);
    let var_kind = hook.variant.as_deref().and_then(classify_parabolic_expr);
    if base_kind.is_none() && var_kind.is_none() {
        return;
    }

    let Some(cs) = analyze_patch_cross_section(patch, mesh) else {
        return;
    };

    let circ_expr = circular_parabolic_expr(&cs);
    let rect_expr = rectangular_parabolic_expr(&cs);
    let auto_radius = 0.5 * (cs.half_a + cs.half_b);

    let base_r_ref = hook.params.remove(PARAM_R_REF);
    let var_r_ref = hook.variant_params.remove(PARAM_R_REF);
    let base_ha_ref = hook.params.remove(PARAM_HALF_A_REF);
    let base_hb_ref = hook.params.remove(PARAM_HALF_B_REF);
    let var_ha_ref = hook.variant_params.remove(PARAM_HALF_A_REF);
    let var_hb_ref = hook.variant_params.remove(PARAM_HALF_B_REF);
    hook.params.remove(PARAM_R_AUTO);
    hook.variant_params.remove(PARAM_R_AUTO);

    // 1. Resolve baseline placeholder independently into `hook.baseline` and `hook.params`.
    if let Some(kind) = base_kind {
        match kind {
            ParabolicExprKind::Auto => {
                if cs.is_circular {
                    hook.params.insert("r_pipe".to_string(), auto_radius);
                    hook.baseline = circ_expr.clone();
                } else {
                    hook.params.insert("half_a".to_string(), cs.half_a);
                    hook.params.insert("half_b".to_string(), cs.half_b);
                    hook.baseline = rect_expr.clone();
                }
            }
            ParabolicExprKind::Radius => {
                if let Some(r_val) = base_r_ref {
                    if cs.is_circular {
                        hook.params.insert("r_pipe".to_string(), r_val);
                        hook.baseline = circ_expr.clone();
                    } else {
                        hook.params.insert("half_a".to_string(), r_val);
                        hook.params.insert("half_b".to_string(), r_val);
                        hook.baseline = rect_expr.clone();
                    }
                }
            }
            ParabolicExprKind::Rect => {
                if let (Some(ha), Some(hb)) = (base_ha_ref, base_hb_ref) {
                    hook.params.insert("half_a".to_string(), ha);
                    hook.params.insert("half_b".to_string(), hb);
                    hook.baseline = rect_expr.clone();
                }
            }
        }
    }

    // 2. Resolve variant placeholder independently into `hook.variant` and `hook.variant_params`
    //    without overwriting baseline's `r_pipe`/`half_a`/`half_b`.
    if let Some(kind) = var_kind {
        match kind {
            ParabolicExprKind::Auto => {
                if cs.is_circular {
                    hook.variant_params
                        .insert("r_pipe".to_string(), auto_radius);
                    hook.variant = Some(circ_expr);
                } else {
                    hook.variant_params.insert("half_a".to_string(), cs.half_a);
                    hook.variant_params.insert("half_b".to_string(), cs.half_b);
                    hook.variant = Some(rect_expr);
                }
            }
            ParabolicExprKind::Radius => {
                if let Some(vr) = var_r_ref.or(base_r_ref) {
                    if cs.is_circular {
                        hook.variant_params.insert("r_pipe".to_string(), vr);
                        hook.variant = Some(circ_expr);
                    } else {
                        hook.variant_params.insert("half_a".to_string(), vr);
                        hook.variant_params.insert("half_b".to_string(), vr);
                        hook.variant = Some(rect_expr);
                    }
                }
            }
            ParabolicExprKind::Rect => {
                if let (Some(vha), Some(vhb)) =
                    (var_ha_ref.or(base_ha_ref), var_hb_ref.or(base_hb_ref))
                {
                    hook.variant_params.insert("half_a".to_string(), vha);
                    hook.variant_params.insert("half_b".to_string(), vhb);
                    hook.variant = Some(rect_expr);
                }
            }
        }
    } else if hook.variant.is_none() {
        // Variant shares baseline expression and overrides placeholder parameters only.
        match base_kind {
            Some(ParabolicExprKind::Radius) => {
                if let Some(vr) = var_r_ref {
                    if cs.is_circular {
                        hook.variant_params.insert("r_pipe".to_string(), vr);
                    } else {
                        hook.variant_params.insert("half_a".to_string(), vr);
                        hook.variant_params.insert("half_b".to_string(), vr);
                    }
                }
            }
            Some(ParabolicExprKind::Rect) => {
                if let Some(vha) = var_ha_ref {
                    hook.variant_params.insert("half_a".to_string(), vha);
                }
                if let Some(vhb) = var_hb_ref {
                    hook.variant_params.insert("half_b".to_string(), vhb);
                }
            }
            _ => {}
        }
    }
}
