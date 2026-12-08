//! CalculiX `.frd` (ASCII) and `.dat` (tabular) result parsers, normalized FEA run
//! summaries, quantitative comparison engine (`fea_compare`), and headless pure-Rust
//! SVG/PNG metric delta charts via `forma_cae::canvas`.

use crate::error::{FeaError, Result};
use forma_cae::canvas::{
    escape_xml, format_tick, nice_ticks, validate_dimensions, ChartOptions, RgbaCanvas,
    AXIS_COLOR, BG_COLOR, GRID_COLOR, MUTED_TEXT_COLOR, PLOT_BG_COLOR, TEXT_COLOR, TOL_COLOR,
};
use forma_cae::util::fmt_compact_num;
use forma_cae::vec3::{norm3, sub3};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// Compute the 3D von Mises equivalent stress from Cauchy stress components
/// `[sxx, syy, szz, sxy, syz, szx]` (symmetric across shear components).
#[inline]
pub fn von_mises_stress(s: [f64; 6]) -> f64 {
    let d1 = s[0] - s[1];
    let d2 = s[1] - s[2];
    let d3 = s[2] - s[0];
    let shear_sq = s[3] * s[3] + s[4] * s[4] + s[5] * s[5];
    (0.5 * (d1 * d1 + d2 * d2 + d3 * d3 + 6.0 * shear_sq)).max(0.0).sqrt()
}

/// Compute exact linear-interpolated percentile `p` (`0.0..=100.0`) over finite values.
pub fn percentile_of(values: &[f64], p: f64) -> Option<f64> {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(f64::total_cmp);
    if finite.len() == 1 {
        return Some(finite[0]);
    }
    let clamped = p.clamp(0.0, 100.0) / 100.0;
    let pos = clamped * ((finite.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        Some(finite[lo])
    } else {
        let frac = pos - (lo as f64);
        Some(finite[lo] + frac * (finite[hi] - finite[lo]))
    }
}

/// Parsed CalculiX output results extracted from an ASCII `.frd` or tabular `.dat` file.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CalculixResult {
    /// Source format (`"calculix_frd"` or `"calculix_dat"`).
    pub source_format: String,
    /// Step time of the latest parsed result block (if present).
    pub step_time: Option<f64>,
    /// Parsed nodal coordinates keyed by 1-based CalculiX node ID (populated from `.frd`).
    pub nodes: BTreeMap<usize, [f64; 3]>,
    /// Nodal displacement vectors `[ux, uy, uz]` in SI metres keyed by 1-based node ID.
    pub displacements: BTreeMap<usize, [f64; 3]>,
    /// Stress tensors `[sxx, syy, szz, sxy, syz, szx]` in SI Pa.
    /// Keyed by 1-based node ID (`.frd`) or sequential integration-point index (`.dat`).
    pub stresses: BTreeMap<usize, [f64; 6]>,
    /// Nodal or element strains `[exx, eyy, ezz, exy, eyz, ezx]` keyed by 1-based node ID.
    pub strains: BTreeMap<usize, [f64; 6]>,
    /// Nodal temperatures in Kelvin keyed by 1-based node ID.
    pub temperatures: BTreeMap<usize, f64>,
    /// Nodal reaction forces `[fx, fy, fz]` in N keyed by 1-based node ID.
    pub reaction_forces: BTreeMap<usize, [f64; 3]>,
    /// Heat flux vectors `[qx, qy, qz]` in W/m².
    pub heat_fluxes: BTreeMap<usize, [f64; 3]>,
    /// Maximum Euclidean nodal displacement magnitude in SI metres.
    pub max_disp_m: Option<f64>,
    /// Maximum von Mises equivalent stress in SI Pa.
    pub max_von_mises_pa: Option<f64>,
    /// 99th-percentile von Mises equivalent stress in SI Pa.
    pub p99_von_mises_pa: Option<f64>,
    /// Minimum nodal temperature in Kelvin.
    pub min_temp_k: Option<f64>,
    /// Maximum nodal temperature in Kelvin.
    pub max_temp_k: Option<f64>,
    /// Total resultant reaction force `[Fx, Fy, Fz]` in N.
    pub total_reaction_force_n: Option<[f64; 3]>,
    /// Per-set resultant reaction forces parsed from `.dat` `total force ... for set <NAME>` tables.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub patch_reactions: BTreeMap<String, [f64; 3]>,
    /// Maximum heat flux magnitude `|q|` in W/m².
    pub max_heat_flux_w_m2: Option<f64>,
}

impl CalculixResult {
    fn recompute_summaries(&mut self, explicit_total_rf: Option<[f64; 3]>) {
        self.max_disp_m = self
            .displacements
            .values()
            .map(|&u| norm3(u))
            .filter(|v| v.is_finite())
            .reduce(f64::max);

        let vm_vals: Vec<f64> = self
            .stresses
            .values()
            .map(|&s| von_mises_stress(s))
            .filter(|v| v.is_finite())
            .collect();
        self.max_von_mises_pa = vm_vals.iter().copied().reduce(f64::max);
        self.p99_von_mises_pa = percentile_of(&vm_vals, 99.0);

        self.min_temp_k = self
            .temperatures
            .values()
            .copied()
            .filter(|v| v.is_finite())
            .reduce(f64::min);
        self.max_temp_k = self
            .temperatures
            .values()
            .copied()
            .filter(|v| v.is_finite())
            .reduce(f64::max);

        if let Some(rf) = explicit_total_rf {
            self.total_reaction_force_n = Some(rf);
        } else if !self.reaction_forces.is_empty() {
            let mut sum = [0.0_f64; 3];
            for f in self.reaction_forces.values() {
                sum[0] += f[0];
                sum[1] += f[1];
                sum[2] += f[2];
            }
            self.total_reaction_force_n = Some(sum);
        }

        self.max_heat_flux_w_m2 = self
            .heat_fluxes
            .values()
            .map(|&q| norm3(q))
            .filter(|v| v.is_finite())
            .reduce(f64::max);
    }
}

/// Parse a CalculiX ASCII `.frd` result file from disk.
pub fn parse_calculix_frd_file(path: &Path) -> Result<CalculixResult> {
    let text = std::fs::read_to_string(path)?;
    parse_calculix_frd(&text)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrdBlockKind {
    None,
    Nodes,
    Skip,
    ResultHeader,
    Disp,
    Stress,
    Strain,
    Temp,
    Force,
    HeatFlux,
}

/// Parse a CalculiX ASCII `.frd` result string (`2C` nodes, `100C` / `-4` blocks:
/// `DISP`, `STRESS`, `NDTEMP`, `FORC`, `TOSTRAIN`, `HFL`/`FLUX`).
pub fn parse_calculix_frd(input: &str) -> Result<CalculixResult> {
    let mut res = CalculixResult {
        source_format: "calculix_frd".into(),
        ..Default::default()
    };

    let mut block = FrdBlockKind::None;
    let mut any_data = false;

    for raw_line in input.lines() {
        let line = raw_line.trim_end_matches(&['\r', '\n'][..]);
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "9999" {
            break;
        }

        // End of block marker (` -3` or `-3`)
        if trimmed == "-3" {
            block = FrdBlockKind::None;
            continue;
        }

        // Detect block header records.
        if trimmed.starts_with("2C") {
            block = FrdBlockKind::Nodes;
            continue;
        }
        if trimmed.starts_with("3C") {
            block = FrdBlockKind::Skip;
            continue;
        }
        if trimmed.starts_with("100C") {
            // Try to extract step time from the `100C` header line (3rd whitespace token typically).
            let toks: Vec<&str> = trimmed.split_whitespace().collect();
            for tok in toks.iter().skip(1) {
                if tok.contains('.') || tok.contains('E') || tok.contains('e') {
                    if let Ok(t) = tok.parse::<f64>() {
                        if t.is_finite() {
                            res.step_time = Some(t);
                            break;
                        }
                    }
                }
            }
            block = FrdBlockKind::ResultHeader;
            continue;
        }

        if block == FrdBlockKind::Skip {
            continue;
        }

        // Dataset name line `-4  <NAME> ...`
        if let Some(rest) = trimmed.strip_prefix("-4") {
            let name = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_uppercase();
            block = match name.as_str() {
                "DISP" | "DISPR" => {
                    res.displacements.clear();
                    FrdBlockKind::Disp
                }
                "STRESS" | "STRESSR" => {
                    res.stresses.clear();
                    FrdBlockKind::Stress
                }
                "TOSTRAIN" | "MESTRAIN" | "STRAIN" => {
                    res.strains.clear();
                    FrdBlockKind::Strain
                }
                "NDTEMP" | "TEMP" => {
                    res.temperatures.clear();
                    FrdBlockKind::Temp
                }
                "FORC" | "FORCR" => {
                    res.reaction_forces.clear();
                    FrdBlockKind::Force
                }
                "HFL" | "FLUX" => {
                    res.heat_fluxes.clear();
                    FrdBlockKind::HeatFlux
                }
                _ => FrdBlockKind::Skip,
            };
            continue;
        }

        // Component metadata line `-5 ...`
        if trimmed.starts_with("-5") {
            continue;
        }

        // Data record line `-1` (columns 0..3 = " -1", 3..13 = 10-char node ID, 13.. = 12-char floats)
        if trimmed.starts_with("-1") {
            let Some((node_id, vals)) = parse_frd_minus_one_record(line) else {
                continue;
            };
            match block {
                FrdBlockKind::Nodes if vals.len() >= 3 => {
                    res.nodes.insert(node_id, [vals[0], vals[1], vals[2]]);
                    any_data = true;
                }
                FrdBlockKind::Disp if vals.len() >= 3 => {
                    res.displacements.insert(node_id, [vals[0], vals[1], vals[2]]);
                    any_data = true;
                }
                FrdBlockKind::Stress if vals.len() >= 6 => {
                    res.stresses.insert(
                        node_id,
                        [vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]],
                    );
                    any_data = true;
                }
                FrdBlockKind::Strain if vals.len() >= 6 => {
                    res.strains.insert(
                        node_id,
                        [vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]],
                    );
                    any_data = true;
                }
                FrdBlockKind::Temp if !vals.is_empty() => {
                    res.temperatures.insert(node_id, vals[0]);
                    any_data = true;
                }
                FrdBlockKind::Force if vals.len() >= 3 => {
                    res.reaction_forces
                        .insert(node_id, [vals[0], vals[1], vals[2]]);
                    any_data = true;
                }
                FrdBlockKind::HeatFlux if vals.len() >= 3 => {
                    res.heat_fluxes.insert(node_id, [vals[0], vals[1], vals[2]]);
                    any_data = true;
                }
                _ => {}
            }
        }
    }

    if !any_data {
        return Err(FeaError::PostProcess(
            "no recognizable CalculiX .frd node or result blocks (DISP/STRESS/NDTEMP/FORC) found"
                .into(),
        ));
    }

    res.recompute_summaries(None);
    Ok(res)
}

/// Parse a CalculiX `.frd` `-1` nodal data line supporting standard fixed-width 12-char
/// scientific fields (even when negative signs touch the preceding float without whitespace)
/// as well as relaxed whitespace-delimited lines.
fn parse_frd_minus_one_record(line: &str) -> Option<(usize, Vec<f64>)> {
    let bytes = line.as_bytes();
    // Standard CalculiX fixed-width layout: cols 0..3 = " -1", cols 3..13 = 10-char node ID, cols 13.. = 12-char floats.
    if bytes.len() >= 25 && line.starts_with(" -1") {
        if let Ok(node_id) = line[3..13].trim().parse::<usize>() {
            let rest = &line[13..];
            if let Some(fixed) = parse_fixed_width_12_floats(rest) {
                if !fixed.is_empty() {
                    return Some((node_id, fixed));
                }
            }
            let loose = parse_glued_floats(rest);
            if !loose.is_empty() {
                return Some((node_id, loose));
            }
        }
    }

    // Relaxed fallback: strip leading `-1`, read node ID, then parse remaining floats.
    let after_tag = line.trim_start().strip_prefix("-1")?.trim_start();
    let split_idx = after_tag
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after_tag.len());
    let node_id: usize = after_tag[..split_idx].parse().ok()?;
    let rest = &after_tag[split_idx..];
    let vals = parse_glued_floats(rest);
    if vals.is_empty() {
        None
    } else {
        Some((node_id, vals))
    }
}

fn parse_fixed_width_12_floats(rest: &str) -> Option<Vec<f64>> {
    let trimmed_end = rest.trim_end();
    if trimmed_end.is_empty() {
        return None;
    }
    let mut vals = Vec::new();
    let mut pos = 0usize;
    while pos < trimmed_end.len() {
        let end = (pos + 12).min(trimmed_end.len());
        let chunk = trimmed_end[pos..end].trim();
        if chunk.is_empty() {
            break;
        }
        let v = chunk.parse::<f64>().ok()?;
        if !v.is_finite() {
            return None;
        }
        vals.push(v);
        pos += 12;
    }
    Some(vals)
}

/// Tokenize floats even when a minus sign is glued directly after an exponent (`1.0E-04-2.0E-04`).
fn parse_glued_floats(s: &str) -> Vec<f64> {
    let mut out = Vec::new();
    for raw_tok in s.split_whitespace() {
        if let Ok(v) = raw_tok.parse::<f64>() {
            if v.is_finite() {
                out.push(v);
            }
            continue;
        }
        // Split glued signed numbers like `1.00000E-04-2.00000E-04`.
        let b = raw_tok.as_bytes();
        let mut start = 0usize;
        for i in 1..b.len() {
            if (b[i] == b'-' || b[i] == b'+')
                && !matches!(b[i - 1], b'e' | b'E' | b'd' | b'D')
            {
                if let Ok(v) = raw_tok[start..i].replace(['d', 'D'], "e").parse::<f64>() {
                    if v.is_finite() {
                        out.push(v);
                    }
                }
                start = i;
            }
        }
        if start < b.len() {
            if let Ok(v) = raw_tok[start..].replace(['d', 'D'], "e").parse::<f64>() {
                if v.is_finite() {
                    out.push(v);
                }
            }
        }
    }
    out
}

/// Parse a CalculiX `.dat` tabular output file from disk.
pub fn parse_calculix_dat_file(path: &Path) -> Result<CalculixResult> {
    let text = std::fs::read_to_string(path)?;
    parse_calculix_dat(&text)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DatSection {
    None,
    Displacements,
    Forces,
    TotalForce,
    Stresses { sxz_before_syz: bool },
    Temperatures,
    HeatFlux,
}

/// Parse CalculiX `.dat` tabular print output (`*NODE PRINT` / `*EL PRINT` sections:
/// displacements, stresses, temperatures, nodal forces, total force, heat flux).
pub fn parse_calculix_dat(input: &str) -> Result<CalculixResult> {
    let mut res = CalculixResult {
        source_format: "calculix_dat".into(),
        ..Default::default()
    };

    let mut section = DatSection::None;
    let mut current_set_name: Option<String> = None;
    let mut explicit_total_rf: Option<[f64; 3]> = None;
    let mut stress_ip_seq = 0usize;
    let mut hfl_ip_seq = 0usize;
    let mut any_data = false;

    for raw_line in input.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();

        // Recognize CalculiX .dat section headers.
        if lower.contains("for set") && lower.contains("and time") {
            current_set_name = lower.find("for set").and_then(|s_pos| {
                let after = &trimmed[s_pos + "for set".len()..];
                let after_low = &lower[s_pos + "for set".len()..];
                let end = after_low.find("and time")?;
                let name = after[..end].trim();
                (!name.is_empty()).then(|| name.to_string())
            });
            if let Some(t_pos) = lower.rfind("and time") {
                if let Some(t_tok) = trimmed[t_pos + 8..].split_whitespace().next() {
                    if let Ok(t) = t_tok.parse::<f64>() {
                        if t.is_finite() {
                            res.step_time = Some(t);
                        }
                    }
                }
            }
            if lower.starts_with("displacements") {
                section = DatSection::Displacements;
                continue;
            }
            if lower.starts_with("total force") {
                section = DatSection::TotalForce;
                continue;
            }
            if lower.starts_with("forces") {
                section = DatSection::Forces;
                continue;
            }
            if lower.starts_with("stresses") {
                let sxz_before_syz = lower.contains("sxz,syz") || lower.contains("sxz, syz");
                section = DatSection::Stresses { sxz_before_syz };
                continue;
            }
            if lower.starts_with("temperatures") {
                section = DatSection::Temperatures;
                continue;
            }
            if lower.starts_with("heat flux") {
                section = DatSection::HeatFlux;
                continue;
            }
            section = DatSection::None;
            continue;
        }

        // Parse tabular numeric rows under the active section.
        let toks: Vec<&str> = trimmed.split_whitespace().collect();
        match section {
            DatSection::None => {}
            DatSection::Displacements if toks.len() >= 4 => {
                if let (Ok(nid), Ok(vx), Ok(vy), Ok(vz)) = (
                    toks[0].parse::<usize>(),
                    toks[1].parse::<f64>(),
                    toks[2].parse::<f64>(),
                    toks[3].parse::<f64>(),
                ) {
                    res.displacements.insert(nid, [vx, vy, vz]);
                    any_data = true;
                }
            }
            DatSection::Forces if toks.len() >= 4 => {
                if let (Ok(nid), Ok(fx), Ok(fy), Ok(fz)) = (
                    toks[0].parse::<usize>(),
                    toks[1].parse::<f64>(),
                    toks[2].parse::<f64>(),
                    toks[3].parse::<f64>(),
                ) {
                    res.reaction_forces.insert(nid, [fx, fy, fz]);
                    any_data = true;
                }
            }
            DatSection::TotalForce if toks.len() >= 3 => {
                if let (Ok(fx), Ok(fy), Ok(fz)) = (
                    toks[0].parse::<f64>(),
                    toks[1].parse::<f64>(),
                    toks[2].parse::<f64>(),
                ) {
                    if let Some(ref sname) = current_set_name {
                        res.patch_reactions.insert(sname.clone(), [fx, fy, fz]);
                    }
                    explicit_total_rf = Some([fx, fy, fz]);
                    any_data = true;
                }
            }
            DatSection::Stresses { sxz_before_syz }
                if toks.len() >= 8
                    && toks[0].parse::<usize>().is_ok()
                    && toks[1].parse::<usize>().is_ok() =>
            {
                if let (Ok(sxx), Ok(syy), Ok(szz), Ok(sxy), Ok(s5), Ok(s6)) = (
                    toks[2].parse::<f64>(),
                    toks[3].parse::<f64>(),
                    toks[4].parse::<f64>(),
                    toks[5].parse::<f64>(),
                    toks[6].parse::<f64>(),
                    toks[7].parse::<f64>(),
                ) {
                    let (syz, szx) = if sxz_before_syz { (s6, s5) } else { (s5, s6) };
                    stress_ip_seq += 1;
                    res.stresses.insert(stress_ip_seq, [sxx, syy, szz, sxy, syz, szx]);
                    any_data = true;
                }
            }
            DatSection::Temperatures if toks.len() >= 2 => {
                if let (Ok(nid), Ok(t)) = (toks[0].parse::<usize>(), toks[1].parse::<f64>()) {
                    res.temperatures.insert(nid, t);
                    any_data = true;
                }
            }
            DatSection::HeatFlux
                if toks.len() >= 5
                    && toks[0].parse::<usize>().is_ok()
                    && toks[1].parse::<usize>().is_ok() =>
            {
                if let (Ok(qx), Ok(qy), Ok(qz)) = (
                    toks[2].parse::<f64>(),
                    toks[3].parse::<f64>(),
                    toks[4].parse::<f64>(),
                ) {
                    hfl_ip_seq += 1;
                    res.heat_fluxes.insert(hfl_ip_seq, [qx, qy, qz]);
                    any_data = true;
                }
            }
            _ => {}
        }
    }

    if !any_data {
        return Err(FeaError::PostProcess(
            "no recognizable CalculiX .dat print tables (displacements/stresses/temperatures/forces) found".into(),
        ));
    }

    res.recompute_summaries(explicit_total_rf);
    Ok(res)
}

// ============================================================================
// Normalized FEA Run Summary & Quantitative Comparison Engine
// ============================================================================

/// Solver-agnostic normalized FEA run summary metrics in SI units (`m`, `Pa`, `K`, `N`, `SF`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FeaRunMetrics {
    pub label: String,
    pub solver: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_nodes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_disp_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_von_mises_pa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p99_von_mises_pa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_safety_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_temp_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temp_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_reaction_force_n: Option<[f64; 3]>,
    /// Optional per-node displacement vectors `[ux, uy, uz]` (SI m) keyed by 1-based node ID.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub node_disp_m: BTreeMap<usize, [f64; 3]>,
    /// Optional per-node von Mises equivalent stresses (SI Pa) keyed by 1-based node ID.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub node_von_mises_pa: BTreeMap<usize, f64>,
    /// Optional per-node temperatures (SI K) keyed by 1-based node ID.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub node_temp_k: BTreeMap<usize, f64>,
    /// Optional per-`Boundary Patch` resultant reaction force vectors `[Fx, Fy, Fz]` (SI N).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub patch_reactions: BTreeMap<String, [f64; 3]>,
    /// Optional per-`Boundary Patch` integrated heat flows (SI W).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub patch_heat_flows: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_metrics: BTreeMap<String, f64>,
}

impl FeaRunMetrics {
    /// Construct normalized [`FeaRunMetrics`] directly from a [`crate::solver::FeaSolveResult`].
    pub fn from_solve_result(res: &crate::solver::FeaSolveResult) -> Self {
        let structural_active = matches!(
            res.mode,
            crate::case_spec::AnalysisMode::Structural
                | crate::case_spec::AnalysisMode::ThermoElastic
        );
        let governing_lc = res
            .load_cases
            .iter()
            .find(|lc| lc.name == res.envelope.governing_load_case)
            .or_else(|| res.load_cases.first());
        let st_opt = governing_lc.and_then(|lc| lc.structural.as_ref());
        let th_opt = governing_lc.and_then(|lc| lc.thermal.as_ref());
        let total_reaction_force_n = st_opt.map(|st| st.total_reaction_force_n);
        let node_disp_m: BTreeMap<usize, [f64; 3]> = st_opt
            .map(|st| {
                st.node_disp_m
                    .iter()
                    .enumerate()
                    .map(|(i, &u)| (i + 1, u))
                    .collect()
            })
            .unwrap_or_default();
        let node_von_mises_pa: BTreeMap<usize, f64> = st_opt
            .map(|st| {
                st.node_von_mises_pa
                    .iter()
                    .enumerate()
                    .map(|(i, &vm)| (i + 1, vm))
                    .collect()
            })
            .unwrap_or_default();
        let node_temp_k: BTreeMap<usize, f64> = th_opt
            .map(|th| {
                th.node_temp_k
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (i + 1, t))
                    .collect()
            })
            .unwrap_or_default();
        let patch_reactions: BTreeMap<String, [f64; 3]> = st_opt
            .map(|st| {
                st.patch_reactions
                    .iter()
                    .map(|pr| (pr.patch_name.clone(), pr.force_n))
                    .collect()
            })
            .unwrap_or_default();
        let patch_heat_flows: BTreeMap<String, f64> = th_opt
            .map(|th| {
                th.patch_heat_flows
                    .iter()
                    .map(|ph| (ph.patch_name.clone(), ph.heat_in_w))
                    .collect()
            })
            .unwrap_or_default();
        let min_safety_factor = if structural_active && res.envelope.min_safety_factor.is_finite() {
            Some(res.envelope.min_safety_factor)
        } else {
            None
        };
        Self {
            label: res.case_name.clone(),
            solver: "forma-fea".into(),
            n_nodes: Some(res.n_nodes),
            max_disp_m: structural_active.then_some(res.envelope.max_disp_m),
            max_von_mises_pa: structural_active.then_some(res.envelope.max_von_mises_pa),
            p99_von_mises_pa: structural_active.then_some(res.envelope.p99_von_mises_pa),
            min_safety_factor,
            min_temp_k: res.envelope.min_temp_k,
            max_temp_k: res.envelope.max_temp_k,
            total_reaction_force_n,
            node_disp_m,
            node_von_mises_pa,
            node_temp_k,
            patch_reactions,
            patch_heat_flows,
            extra_metrics: BTreeMap::new(),
        }
    }

    /// Construct normalized [`FeaRunMetrics`] from a parsed [`CalculixResult`].
    /// If `yield_strength_pa` is provided and `max_von_mises_pa > 0`, computes `min_safety_factor`.
    pub fn from_calculix_result(
        label: impl Into<String>,
        res: &CalculixResult,
        yield_strength_pa: Option<f64>,
    ) -> Self {
        let min_safety_factor = match (yield_strength_pa, res.max_von_mises_pa) {
            (Some(sy), Some(vm)) if sy.is_finite() && sy > 0.0 && vm.is_finite() && vm > 1e-30 => {
                Some(sy / vm)
            }
            _ => None,
        };
        let n_nodes = if !res.nodes.is_empty() {
            Some(res.nodes.len())
        } else if !res.displacements.is_empty() {
            Some(res.displacements.len())
        } else if !res.temperatures.is_empty() {
            Some(res.temperatures.len())
        } else {
            None
        };
        // CalculiX `.frd` STRESS blocks are keyed by 1-based node IDs; `.dat` STRESS blocks are
        // keyed by sequential integration-point index, so only populate nodal vM from `.frd`.
        let node_von_mises_pa: BTreeMap<usize, f64> = if res.source_format == "calculix_frd" {
            res.stresses
                .iter()
                .map(|(&nid, &s)| (nid, von_mises_stress(s)))
                .collect()
        } else {
            BTreeMap::new()
        };
        Self {
            label: label.into(),
            solver: res.source_format.clone(),
            n_nodes,
            max_disp_m: res.max_disp_m,
            max_von_mises_pa: res.max_von_mises_pa,
            p99_von_mises_pa: res.p99_von_mises_pa,
            min_safety_factor,
            min_temp_k: res.min_temp_k,
            max_temp_k: res.max_temp_k,
            total_reaction_force_n: res.total_reaction_force_n,
            node_disp_m: res.displacements.clone(),
            node_von_mises_pa,
            node_temp_k: res.temperatures.clone(),
            patch_reactions: res.patch_reactions.clone(),
            patch_heat_flows: BTreeMap::new(),
            extra_metrics: BTreeMap::new(),
        }
    }

    fn has_any_metric_or_field(&self) -> bool {
        self.max_disp_m.is_some()
            || self.max_von_mises_pa.is_some()
            || self.p99_von_mises_pa.is_some()
            || self.min_safety_factor.is_some()
            || self.min_temp_k.is_some()
            || self.max_temp_k.is_some()
            || !self.node_disp_m.is_empty()
            || !self.node_von_mises_pa.is_empty()
            || !self.node_temp_k.is_empty()
            || !self.patch_reactions.is_empty()
            || !self.patch_heat_flows.is_empty()
            || !self.extra_metrics.is_empty()
    }

    /// Parse [`FeaRunMetrics`] flexibly from a `forma-fea` JSON summary (supports direct
    /// [`FeaRunMetrics`] schema, flat solver JSON reports, and nested `summary`/`load_cases` JSON).
    pub fn from_json_str(default_label: &str, input: &str) -> Result<Self> {
        let val: Value = serde_json::from_str(input)?;
        for candidate in [
            Some(&val),
            val.get("summary").filter(|v| v.is_object()),
            val.get("report")
                .and_then(|r| r.get("summary"))
                .filter(|v| v.is_object()),
        ]
        .into_iter()
        .flatten()
        {
            if let Ok(mut direct) = serde_json::from_value::<Self>(candidate.clone()) {
                if direct.has_any_metric_or_field() {
                    if direct.label.trim().is_empty() {
                        direct.label = val
                            .get("case_name")
                            .and_then(Value::as_str)
                            .unwrap_or(default_label)
                            .to_string();
                    }
                    if direct.solver.trim().is_empty() {
                        direct.solver = "json".into();
                    }
                    backfill_patch_maps_from_report_json(&val, &mut direct);
                    return Ok(direct);
                }
            }
        }

        // Flexible extraction for Screening Solver / pipeline JSON envelopes.
        let root = val
            .get("summary")
            .filter(|v| v.is_object())
            .or_else(|| {
                val.get("report")
                    .and_then(|r| r.get("summary"))
                    .filter(|v| v.is_object())
            })
            .or_else(|| val.get("envelope").filter(|v| v.is_object()))
            .or_else(|| {
                val.get("solve")
                    .and_then(|s| s.get("envelope"))
                    .filter(|v| v.is_object())
            })
            .or_else(|| {
                val.get("load_cases")
                    .and_then(|lc| lc.as_array())
                    .and_then(|a| a.first())
                    .filter(|v| v.is_object())
            })
            .unwrap_or(&val);

        let label = val
            .get("label")
            .or_else(|| val.get("case_name"))
            .or_else(|| root.get("name"))
            .and_then(Value::as_str)
            .unwrap_or(default_label)
            .to_string();
        let solver = val
            .get("solver")
            .and_then(Value::as_str)
            .unwrap_or("forma-fea")
            .to_string();

        let pick_f64 = |keys: &[&str]| -> Option<f64> {
            for &k in keys {
                if let Some(v) = root.get(k).or_else(|| val.get(k)).and_then(Value::as_f64) {
                    if v.is_finite() {
                        return Some(v);
                    }
                }
            }
            None
        };

        let max_disp_m = pick_f64(&["max_disp_m", "max_displacement_m", "max_disp"])
            .or_else(|| pick_f64(&["max_disp_mm"]).map(|v| v * 1.0e-3));
        let max_von_mises_pa = pick_f64(&["max_von_mises_pa", "max_vm_pa", "max_von_mises"])
            .or_else(|| pick_f64(&["max_vm_mpa", "max_von_mises_mpa"]).map(|v| v * 1.0e6));
        let p99_von_mises_pa = pick_f64(&["p99_von_mises_pa", "p99_vm_pa", "p99_von_mises"])
            .or_else(|| pick_f64(&["p99_vm_mpa", "p99_von_mises_mpa"]).map(|v| v * 1.0e6));
        let min_safety_factor = pick_f64(&[
            "min_safety_factor",
            "min_sf",
            "safety_factor",
            "governing_sf",
            "sf_min",
        ]);
        let min_temp_k = pick_f64(&["min_temp_k", "min_temperature_k"])
            .or_else(|| pick_f64(&["min_temp_c"]).map(|v| v + 273.15));
        let max_temp_k = pick_f64(&["max_temp_k", "max_temperature_k"])
            .or_else(|| pick_f64(&["max_temp_c"]).map(|v| v + 273.15));

        let n_nodes = root
            .get("n_nodes")
            .or_else(|| val.get("n_nodes"))
            .and_then(Value::as_u64)
            .map(|n| n as usize);

        let total_reaction_force_n = root
            .get("total_reaction_force_n")
            .or_else(|| root.get("reaction_force_n"))
            .and_then(Value::as_array)
            .and_then(|arr| {
                if arr.len() >= 3 {
                    Some([arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?])
                } else {
                    None
                }
            });

        if max_disp_m.is_none()
            && max_von_mises_pa.is_none()
            && p99_von_mises_pa.is_none()
            && min_safety_factor.is_none()
            && min_temp_k.is_none()
            && max_temp_k.is_none()
        {
            return Err(FeaError::PostProcess(format!(
                "JSON report '{default_label}' contains no recognizable FEA metrics"
            )));
        }

        let mut parsed = Self {
            label,
            solver,
            n_nodes,
            max_disp_m,
            max_von_mises_pa,
            p99_von_mises_pa,
            min_safety_factor,
            min_temp_k,
            max_temp_k,
            total_reaction_force_n,
            node_disp_m: BTreeMap::new(),
            node_von_mises_pa: BTreeMap::new(),
            node_temp_k: BTreeMap::new(),
            patch_reactions: BTreeMap::new(),
            patch_heat_flows: BTreeMap::new(),
            extra_metrics: BTreeMap::new(),
        };
        backfill_patch_maps_from_report_json(&val, &mut parsed);
        Ok(parsed)
    }

    /// Parse [`FeaRunMetrics`] from a CSV summary (`metric,value` key-value rows or header+data table).
    pub fn from_csv_str(label: impl Into<String>, input: &str) -> Result<Self> {
        let lines: Vec<&str> = input
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();
        if lines.is_empty() {
            return Err(FeaError::PostProcess("CSV FEA summary is empty".into()));
        }

        let mut kv: BTreeMap<String, f64> = BTreeMap::new();
        let first_cols: Vec<&str> = lines[0].split(',').map(str::trim).collect();
        let is_kv_header = first_cols.len() == 2
            && matches!(
                first_cols[0].to_ascii_lowercase().as_str(),
                "metric" | "key" | "name" | "quantity"
            );

        if is_kv_header || (first_cols.len() == 2 && first_cols[1].parse::<f64>().is_ok()) {
            let start = if is_kv_header { 1 } else { 0 };
            for line in &lines[start..] {
                let cols: Vec<&str> = line.split(',').map(str::trim).collect();
                if cols.len() >= 2 {
                    if let Ok(v) = cols[1].parse::<f64>() {
                        if v.is_finite() {
                            kv.insert(cols[0].to_ascii_lowercase(), v);
                        }
                    }
                }
            }
        } else if lines.len() >= 2 {
            // Header + rows: take last numeric row.
            let headers: Vec<String> = first_cols
                .iter()
                .map(|h| h.to_ascii_lowercase())
                .collect();
            if let Some(last_line) = lines.last() {
                let cols: Vec<&str> = last_line.split(',').map(str::trim).collect();
                for (h, c) in headers.iter().zip(cols.iter()) {
                    if let Ok(v) = c.parse::<f64>() {
                        if v.is_finite() {
                            kv.insert(h.clone(), v);
                        }
                    }
                }
            }
        }

        if kv.is_empty() {
            return Err(FeaError::PostProcess(
                "no numeric FEA metrics found in CSV input".into(),
            ));
        }

        let mut out = Self {
            label: label.into(),
            solver: "csv".into(),
            ..Default::default()
        };
        for (k, v) in kv {
            match k.as_str() {
                "max_disp_m" | "max_disp" | "max_displacement_m" => out.max_disp_m = Some(v),
                "max_disp_mm" => out.max_disp_m = Some(v * 1.0e-3),
                "max_von_mises_pa" | "max_vm_pa" | "max_vm" => out.max_von_mises_pa = Some(v),
                "max_vm_mpa" | "max_von_mises_mpa" => out.max_von_mises_pa = Some(v * 1.0e6),
                "p99_von_mises_pa" | "p99_vm_pa" | "p99_vm" => out.p99_von_mises_pa = Some(v),
                "p99_vm_mpa" | "p99_von_mises_mpa" => out.p99_von_mises_pa = Some(v * 1.0e6),
                "min_safety_factor" | "min_sf" | "safety_factor" | "sf" => {
                    out.min_safety_factor = Some(v);
                }
                "min_temp_k" => out.min_temp_k = Some(v),
                "min_temp_c" => out.min_temp_k = Some(v + 273.15),
                "max_temp_k" => out.max_temp_k = Some(v),
                "max_temp_c" => out.max_temp_k = Some(v + 273.15),
                _ => {
                    out.extra_metrics.insert(k, v);
                }
            }
        }
        Ok(out)
    }
}

/// Load normalized [`FeaRunMetrics`] from a `.frd`, `.dat`, `.json`, or `.csv` file on disk.
pub fn load_fea_metrics_file(path: &Path) -> Result<FeaRunMetrics> {
    let label = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("run")
        .to_string();
    let text = std::fs::read_to_string(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);

    match ext.as_deref() {
        Some("frd") => {
            let parsed = parse_calculix_frd(&text)?;
            Ok(FeaRunMetrics::from_calculix_result(label, &parsed, None))
        }
        Some("dat") => {
            let parsed = parse_calculix_dat(&text)?;
            Ok(FeaRunMetrics::from_calculix_result(label, &parsed, None))
        }
        Some("json") => FeaRunMetrics::from_json_str(&label, &text),
        Some("csv") => FeaRunMetrics::from_csv_str(label, &text),
        _ => {
            let trimmed = text.trim_start();
            if trimmed.starts_with('{') {
                FeaRunMetrics::from_json_str(&label, &text)
            } else if text.contains("100C") || text.contains("-4  DISP") || text.contains("-4  STRESS") {
                let parsed = parse_calculix_frd(&text)?;
                Ok(FeaRunMetrics::from_calculix_result(label, &parsed, None))
            } else if text.to_ascii_lowercase().contains("for set")
                && text.to_ascii_lowercase().contains("and time")
            {
                let parsed = parse_calculix_dat(&text)?;
                Ok(FeaRunMetrics::from_calculix_result(label, &parsed, None))
            } else {
                FeaRunMetrics::from_csv_str(label, &text)
            }
        }
    }
}

/// Relative percentage tolerances governing `Pass` / `Warn` / `Fail` classification in [`compare_fea_runs`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FeaCompareTolerance {
    /// Metrics with `|rel_delta_pct| <= warn_rel_delta_pct` are marked `Pass` (default `2.0%`).
    pub warn_rel_delta_pct: f64,
    /// Metrics with `|rel_delta_pct| > max_rel_delta_pct` are marked `Fail` (default `5.0%`).
    pub max_rel_delta_pct: f64,
}

impl Default for FeaCompareTolerance {
    fn default() -> Self {
        Self {
            warn_rel_delta_pct: 2.0,
            max_rel_delta_pct: 5.0,
        }
    }
}

/// Agreement status for a single compared FEA metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeaMetricStatus {
    Pass,
    Warn,
    Fail,
    Info,
}

impl FeaMetricStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Warn => "WARN",
            Self::Fail => "FAIL",
            Self::Info => "INFO",
        }
    }
}

/// Quantitative comparison of one FEA scalar metric (`variant` minus `baseline`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaMetricDelta {
    pub name: String,
    pub unit: String,
    pub baseline: f64,
    pub variant: f64,
    pub abs_delta: f64,
    pub rel_delta_pct: Option<f64>,
    pub status: FeaMetricStatus,
}

impl FeaMetricDelta {
    pub fn compute(
        name: impl Into<String>,
        unit: impl Into<String>,
        baseline: f64,
        variant: f64,
        tol: FeaCompareTolerance,
    ) -> Self {
        let abs_delta = variant - baseline;
        let rel_delta_pct =
            if baseline.is_finite() && variant.is_finite() && baseline.abs() > 1e-15 {
                Some(100.0 * abs_delta / baseline.abs())
            } else {
                None
            };
        let status = match rel_delta_pct {
            Some(pct) => {
                let ap = pct.abs();
                if ap <= tol.warn_rel_delta_pct {
                    FeaMetricStatus::Pass
                } else if ap <= tol.max_rel_delta_pct {
                    FeaMetricStatus::Warn
                } else {
                    FeaMetricStatus::Fail
                }
            }
            None => {
                if baseline.abs() <= 1e-15 && variant.abs() <= 1e-15 {
                    FeaMetricStatus::Pass
                } else {
                    FeaMetricStatus::Info
                }
            }
        };
        Self {
            name: name.into(),
            unit: unit.into(),
            baseline,
            variant,
            abs_delta,
            rel_delta_pct,
            status,
        }
    }
}

/// Per-node field comparison across matched 1-based node IDs (`variant` minus `baseline`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeFieldDelta {
    /// Field identifier (`"node_disp_m"`, `"node_von_mises_pa"`, or `"node_temp_k"`).
    pub field: String,
    /// SI unit (`"m"`, `"Pa"`, `"K"`).
    pub unit: String,
    /// Number of matched 1-based node IDs present in both baseline and variant.
    pub n_matched_nodes: usize,
    /// Root-mean-square error across matched nodes.
    pub rms_abs_delta: f64,
    /// Relative RMS error as a percentage of baseline RMS (`None` if baseline RMS is ~0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_rel_delta_pct: Option<f64>,
    /// Maximum absolute pointwise delta across matched nodes.
    pub max_abs_delta: f64,
    /// 1-based node ID where `max_abs_delta` occurred.
    pub max_delta_node_id: usize,
    /// Relative max-abs error as a percentage of baseline peak magnitude (`None` if baseline peak is ~0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rel_delta_pct: Option<f64>,
    pub status: FeaMetricStatus,
}

/// Per-`Boundary Patch` reaction force or integrated heat-flow delta (`variant` minus `baseline`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchMetricDelta {
    /// Canonical `Boundary Patch` name.
    pub patch: String,
    /// Quantity identifier (`"reaction_force_mag_n"` or `"heat_flow_w"`).
    pub metric: String,
    /// SI unit (`"N"` or `"W"`).
    pub unit: String,
    pub baseline: f64,
    pub variant: f64,
    pub abs_delta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rel_delta_pct: Option<f64>,
    /// Component-wise reaction force delta `[dFx, dFy, dFz]` in N (when comparing patch reactions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector_abs_delta: Option<[f64; 3]>,
    pub status: FeaMetricStatus,
}

/// Structured comparison report returned by [`compare_fea_runs`] and [`compare_fea_files`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaCompareReport {
    pub baseline_label: String,
    pub variant_label: String,
    pub passed: bool,
    pub max_rel_delta_pct: Option<f64>,
    pub tolerance_pct: f64,
    pub metrics: Vec<FeaMetricDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub node_deltas: Vec<NodeFieldDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patch_deltas: Vec<PatchMetricDelta>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

impl FeaCompareReport {
    pub fn metric(&self, name: &str) -> Option<&FeaMetricDelta> {
        self.metrics.iter().find(|m| m.name == name)
    }

    pub fn node_delta(&self, field: &str) -> Option<&NodeFieldDelta> {
        self.node_deltas.iter().find(|d| d.field == field)
    }

    pub fn patch_delta(&self, patch: &str, metric: &str) -> Option<&PatchMetricDelta> {
        let key = canonical_patch_key(patch);
        self.patch_deltas
            .iter()
            .find(|p| canonical_patch_key(&p.patch) == key && p.metric == metric)
    }

    /// Compact token-efficient engineering comparison summary for CLI / MCP output.
    pub fn format_compact(&self) -> String {
        let any_warn = self.metrics.iter().any(|m| m.status == FeaMetricStatus::Warn)
            || self
                .node_deltas
                .iter()
                .any(|d| d.status == FeaMetricStatus::Warn)
            || self
                .patch_deltas
                .iter()
                .any(|p| p.status == FeaMetricStatus::Warn);
        let status = if self.passed {
            if any_warn {
                "WARN"
            } else {
                "PASS"
            }
        } else {
            "FAIL"
        };
        let mut out = String::with_capacity(320);
        let _ = write!(
            out,
            "FEA compare {status} ({} vs {}, tol={:.1}%):",
            self.variant_label, self.baseline_label, self.tolerance_pct
        );
        for m in &self.metrics {
            let short = short_fea_metric_name(&m.name);
            let sign = if m.abs_delta >= 0.0 { "+" } else { "" };
            if let Some(pct) = m.rel_delta_pct {
                let psign = if pct >= 0.0 { "+" } else { "" };
                let _ = write!(
                    out,
                    "\n  {short}: {psign}{pct:.2}% ({sign}{}{}) [{}]",
                    fmt_compact_num(m.abs_delta),
                    m.unit,
                    m.status.as_str()
                );
            } else {
                let _ = write!(
                    out,
                    "\n  {short}: {sign}{}{} [{}]",
                    fmt_compact_num(m.abs_delta),
                    m.unit,
                    m.status.as_str()
                );
            }
        }
        for nd in &self.node_deltas {
            let rel_str = nd
                .rms_rel_delta_pct
                .map(|p| format!(" ({p:.2}%)"))
                .unwrap_or_default();
            let _ = write!(
                out,
                "\n  nodes({}, n={}): rms={}{}{rel_str}, max={}{}@#{} [{}]",
                nd.field,
                nd.n_matched_nodes,
                fmt_compact_num(nd.rms_abs_delta),
                nd.unit,
                fmt_compact_num(nd.max_abs_delta),
                nd.unit,
                nd.max_delta_node_id,
                nd.status.as_str()
            );
        }
        for pd in &self.patch_deltas {
            let short_m = match pd.metric.as_str() {
                "reaction_force_mag_n" => "reaction_F",
                "heat_flow_w" => "heat_Q",
                other => other,
            };
            let sign = if pd.abs_delta >= 0.0 { "+" } else { "" };
            if let Some(pct) = pd.rel_delta_pct {
                let psign = if pct >= 0.0 { "+" } else { "" };
                let _ = write!(
                    out,
                    "\n  patch({}.{short_m}): {psign}{pct:.2}% ({sign}{}{}) [{}]",
                    pd.patch,
                    fmt_compact_num(pd.abs_delta),
                    pd.unit,
                    pd.status.as_str()
                );
            } else {
                let _ = write!(
                    out,
                    "\n  patch({}.{short_m}): {sign}{}{} [{}]",
                    pd.patch,
                    fmt_compact_num(pd.abs_delta),
                    pd.unit,
                    pd.status.as_str()
                );
            }
        }
        if !self.warnings.is_empty() {
            let _ = write!(out, "\n  warn: {}", self.warnings.join("; "));
        }
        out
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn to_json_compact(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

fn backfill_patch_maps_from_report_json(val: &Value, metrics: &mut FeaRunMetrics) {
    let lc_opt = val
        .get("solve")
        .and_then(|s| {
            let gov = s
                .get("envelope")
                .and_then(|e| e.get("governing_load_case"))
                .and_then(Value::as_str);
            let lcs = s.get("load_cases").and_then(Value::as_array)?;
            gov.and_then(|name| {
                lcs.iter()
                    .find(|lc| lc.get("name").and_then(Value::as_str) == Some(name))
            })
            .or_else(|| lcs.first())
        })
        .or_else(|| {
            val.get("load_cases")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
        });
    let Some(lc) = lc_opt else {
        return;
    };
    if metrics.patch_reactions.is_empty() {
        if let Some(arr) = lc.get("patch_reactions").and_then(Value::as_array) {
            for item in arr {
                if let (Some(name), Some(f)) = (
                    item.get("patch_name").and_then(Value::as_str),
                    item.get("force_n").and_then(Value::as_array),
                ) {
                    if f.len() >= 3 {
                        if let (Some(fx), Some(fy), Some(fz)) =
                            (f[0].as_f64(), f[1].as_f64(), f[2].as_f64())
                        {
                            metrics.patch_reactions.insert(name.to_string(), [fx, fy, fz]);
                        }
                    }
                }
            }
        }
    }
    if metrics.patch_heat_flows.is_empty() {
        if let Some(arr) = lc.get("patch_heat_flows").and_then(Value::as_array) {
            for item in arr {
                if let (Some(name), Some(q)) = (
                    item.get("patch_name").and_then(Value::as_str),
                    item.get("heat_in_w")
                        .or_else(|| item.get("heat_flow_w"))
                        .and_then(Value::as_f64),
                ) {
                    if q.is_finite() {
                        metrics.patch_heat_flows.insert(name.to_string(), q);
                    }
                }
            }
        }
    }
}

fn canonical_patch_key(name: &str) -> String {
    let trimmed = name.trim();
    let lower = trimmed.to_ascii_lowercase();
    lower
        .strip_prefix("patch_")
        .unwrap_or(lower.as_str())
        .to_string()
}

fn classify_rel_pct(
    rel_pct: Option<f64>,
    baseline_scale: f64,
    abs_err: f64,
    full_match: bool,
    tol: FeaCompareTolerance,
) -> FeaMetricStatus {
    if !full_match {
        return FeaMetricStatus::Info;
    }
    match rel_pct {
        Some(pct) => {
            let ap = pct.abs();
            if ap <= tol.warn_rel_delta_pct {
                FeaMetricStatus::Pass
            } else if ap <= tol.max_rel_delta_pct {
                FeaMetricStatus::Warn
            } else {
                FeaMetricStatus::Fail
            }
        }
        None => {
            if baseline_scale <= 1e-15 && abs_err <= 1e-15 {
                FeaMetricStatus::Pass
            } else {
                FeaMetricStatus::Info
            }
        }
    }
}

fn compare_node_vec3_field(
    field: &str,
    unit: &str,
    base: &BTreeMap<usize, [f64; 3]>,
    var: &BTreeMap<usize, [f64; 3]>,
    tol: FeaCompareTolerance,
) -> Option<NodeFieldDelta> {
    if base.is_empty() || var.is_empty() {
        return None;
    }
    let mut n_matched = 0usize;
    let mut sum_sq_err = 0.0_f64;
    let mut sum_sq_base = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut max_node = 0usize;
    let mut max_base = 0.0_f64;
    for (&nid, &bv) in base {
        let Some(&vv) = var.get(&nid) else {
            continue;
        };
        let err = norm3(sub3(vv, bv));
        let bmag = norm3(bv);
        if !err.is_finite() || !bmag.is_finite() {
            continue;
        }
        n_matched += 1;
        sum_sq_err += err * err;
        sum_sq_base += bmag * bmag;
        max_base = max_base.max(bmag);
        if err > max_abs || n_matched == 1 {
            max_abs = err;
            max_node = nid;
        }
    }
    if n_matched == 0 {
        return None;
    }
    let rms_abs = (sum_sq_err / (n_matched as f64)).sqrt();
    let rms_base = (sum_sq_base / (n_matched as f64)).sqrt();
    let rms_rel = (rms_base > 1e-15).then_some(100.0 * rms_abs / rms_base);
    let max_rel = (max_base > 1e-15).then_some(100.0 * max_abs / max_base);
    let full_match = n_matched == base.len() && n_matched == var.len();
    let status = classify_rel_pct(rms_rel.or(max_rel), rms_base.max(max_base), max_abs, full_match, tol);
    Some(NodeFieldDelta {
        field: field.to_string(),
        unit: unit.to_string(),
        n_matched_nodes: n_matched,
        rms_abs_delta: rms_abs,
        rms_rel_delta_pct: rms_rel,
        max_abs_delta: max_abs,
        max_delta_node_id: max_node,
        max_rel_delta_pct: max_rel,
        status,
    })
}

fn compare_node_scalar_field(
    field: &str,
    unit: &str,
    base: &BTreeMap<usize, f64>,
    var: &BTreeMap<usize, f64>,
    tol: FeaCompareTolerance,
) -> Option<NodeFieldDelta> {
    if base.is_empty() || var.is_empty() {
        return None;
    }
    let mut n_matched = 0usize;
    let mut sum_sq_err = 0.0_f64;
    let mut sum_sq_base = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut max_node = 0usize;
    let mut max_base = 0.0_f64;
    for (&nid, &bv) in base {
        let Some(&vv) = var.get(&nid) else {
            continue;
        };
        let err = (vv - bv).abs();
        let bmag = bv.abs();
        if !err.is_finite() || !bmag.is_finite() {
            continue;
        }
        n_matched += 1;
        sum_sq_err += err * err;
        sum_sq_base += bmag * bmag;
        max_base = max_base.max(bmag);
        if err > max_abs || n_matched == 1 {
            max_abs = err;
            max_node = nid;
        }
    }
    if n_matched == 0 {
        return None;
    }
    let rms_abs = (sum_sq_err / (n_matched as f64)).sqrt();
    let rms_base = (sum_sq_base / (n_matched as f64)).sqrt();
    let rms_rel = (rms_base > 1e-15).then_some(100.0 * rms_abs / rms_base);
    let max_rel = (max_base > 1e-15).then_some(100.0 * max_abs / max_base);
    let full_match = n_matched == base.len() && n_matched == var.len();
    let status = classify_rel_pct(rms_rel.or(max_rel), rms_base.max(max_base), max_abs, full_match, tol);
    Some(NodeFieldDelta {
        field: field.to_string(),
        unit: unit.to_string(),
        n_matched_nodes: n_matched,
        rms_abs_delta: rms_abs,
        rms_rel_delta_pct: rms_rel,
        max_abs_delta: max_abs,
        max_delta_node_id: max_node,
        max_rel_delta_pct: max_rel,
        status,
    })
}

fn short_fea_metric_name(name: &str) -> &str {
    match name {
        "max_disp_m" => "max_disp",
        "max_von_mises_pa" => "max_vm",
        "p99_von_mises_pa" => "p99_vm",
        "min_safety_factor" => "min_sf",
        "min_temp_k" => "min_temp",
        "max_temp_k" => "max_temp",
        "reaction_force_mag_n" => "reaction_F",
        other => other,
    }
}

/// Quantitatively compare `variant` against `baseline` (e.g. `Screening Solver` vs CalculiX `Reference Solver`),
/// including global summary metrics, per-node field RMS/max-abs deltas, and per-`Boundary Patch` deltas.
pub fn compare_fea_runs(
    baseline: &FeaRunMetrics,
    variant: &FeaRunMetrics,
    tol: FeaCompareTolerance,
) -> FeaCompareReport {
    let mut metrics = Vec::new();
    let mut node_deltas = Vec::new();
    let mut patch_deltas = Vec::new();
    let mut warnings = Vec::new();

    if let (Some(b), Some(v)) = (baseline.max_disp_m, variant.max_disp_m) {
        metrics.push(FeaMetricDelta::compute("max_disp_m", "m", b, v, tol));
    }
    if let (Some(b), Some(v)) = (baseline.max_von_mises_pa, variant.max_von_mises_pa) {
        metrics.push(FeaMetricDelta::compute("max_von_mises_pa", "Pa", b, v, tol));
    }
    if let (Some(b), Some(v)) = (baseline.p99_von_mises_pa, variant.p99_von_mises_pa) {
        metrics.push(FeaMetricDelta::compute("p99_von_mises_pa", "Pa", b, v, tol));
    }
    if let (Some(b), Some(v)) = (baseline.min_safety_factor, variant.min_safety_factor) {
        metrics.push(FeaMetricDelta::compute("min_safety_factor", "SF", b, v, tol));
    }
    if let (Some(b), Some(v)) = (baseline.min_temp_k, variant.min_temp_k) {
        metrics.push(FeaMetricDelta::compute("min_temp_k", "K", b, v, tol));
    }
    if let (Some(b), Some(v)) = (baseline.max_temp_k, variant.max_temp_k) {
        metrics.push(FeaMetricDelta::compute("max_temp_k", "K", b, v, tol));
    }
    if let (Some(bf), Some(vf)) = (baseline.total_reaction_force_n, variant.total_reaction_force_n) {
        metrics.push(FeaMetricDelta::compute(
            "reaction_force_mag_n",
            "N",
            norm3(bf),
            norm3(vf),
            tol,
        ));
    }
    for (k, &b_val) in &baseline.extra_metrics {
        if let Some(&v_val) = variant.extra_metrics.get(k) {
            metrics.push(FeaMetricDelta::compute(k.clone(), "", b_val, v_val, tol));
        }
    }

    // Per-node RMS & max-abs deltas across matched 1-based node IDs.
    if let Some(d) = compare_node_vec3_field(
        "node_disp_m",
        "m",
        &baseline.node_disp_m,
        &variant.node_disp_m,
        tol,
    ) {
        node_deltas.push(d);
    }
    if let Some(d) = compare_node_scalar_field(
        "node_von_mises_pa",
        "Pa",
        &baseline.node_von_mises_pa,
        &variant.node_von_mises_pa,
        tol,
    ) {
        node_deltas.push(d);
    }
    if let Some(d) = compare_node_scalar_field(
        "node_temp_k",
        "K",
        &baseline.node_temp_k,
        &variant.node_temp_k,
        tol,
    ) {
        node_deltas.push(d);
    }

    // Per-Boundary-Patch reaction force & heat flow deltas (canonicalizing `PATCH_` prefix).
    let var_patch_rf: BTreeMap<String, (&str, [f64; 3])> = variant
        .patch_reactions
        .iter()
        .map(|(k, &v)| (canonical_patch_key(k), (k.as_str(), v)))
        .collect();
    for (b_name, &bf) in &baseline.patch_reactions {
        let key = canonical_patch_key(b_name);
        if let Some(&(_v_name, vf)) = var_patch_rf.get(&key) {
            let delta = FeaMetricDelta::compute(
                "reaction_force_mag_n",
                "N",
                norm3(bf),
                norm3(vf),
                tol,
            );
            patch_deltas.push(PatchMetricDelta {
                patch: key,
                metric: delta.name,
                unit: delta.unit,
                baseline: delta.baseline,
                variant: delta.variant,
                abs_delta: delta.abs_delta,
                rel_delta_pct: delta.rel_delta_pct,
                vector_abs_delta: Some(sub3(vf, bf)),
                status: delta.status,
            });
        }
    }

    let var_patch_q: BTreeMap<String, (&str, f64)> = variant
        .patch_heat_flows
        .iter()
        .map(|(k, &v)| (canonical_patch_key(k), (k.as_str(), v)))
        .collect();
    for (b_name, &bq) in &baseline.patch_heat_flows {
        let key = canonical_patch_key(b_name);
        if let Some(&(_v_name, vq)) = var_patch_q.get(&key) {
            let delta = FeaMetricDelta::compute("heat_flow_w", "W", bq, vq, tol);
            patch_deltas.push(PatchMetricDelta {
                patch: key,
                metric: delta.name,
                unit: delta.unit,
                baseline: delta.baseline,
                variant: delta.variant,
                abs_delta: delta.abs_delta,
                rel_delta_pct: delta.rel_delta_pct,
                vector_abs_delta: None,
                status: delta.status,
            });
        }
    }

    if metrics.is_empty() && node_deltas.is_empty() && patch_deltas.is_empty() {
        warnings.push("no overlapping comparable FEA metrics found between baseline and variant".into());
    }

    let max_rel_delta_pct = metrics
        .iter()
        .filter_map(|m| m.rel_delta_pct.map(f64::abs))
        .chain(
            node_deltas
                .iter()
                .filter(|d| d.status != FeaMetricStatus::Info)
                .filter_map(|d| d.rms_rel_delta_pct.map(f64::abs)),
        )
        .chain(patch_deltas.iter().filter_map(|p| p.rel_delta_pct.map(f64::abs)))
        .reduce(f64::max);
    let has_any = !metrics.is_empty() || !node_deltas.is_empty() || !patch_deltas.is_empty();
    let passed = has_any
        && metrics.iter().all(|m| m.status != FeaMetricStatus::Fail)
        && node_deltas.iter().all(|d| d.status != FeaMetricStatus::Fail)
        && patch_deltas.iter().all(|p| p.status != FeaMetricStatus::Fail);

    FeaCompareReport {
        baseline_label: baseline.label.clone(),
        variant_label: variant.label.clone(),
        passed,
        max_rel_delta_pct,
        tolerance_pct: tol.max_rel_delta_pct,
        metrics,
        node_deltas,
        patch_deltas,
        warnings,
    }
}

/// Load two FEA result files (`.frd`, `.dat`, `.json`, or `.csv`) from disk and compare them.
pub fn compare_fea_files(
    baseline_path: &Path,
    variant_path: &Path,
    tol: FeaCompareTolerance,
) -> Result<FeaCompareReport> {
    let baseline = load_fea_metrics_file(baseline_path)?;
    let variant = load_fea_metrics_file(variant_path)?;
    Ok(compare_fea_runs(&baseline, &variant, tol))
}

// ============================================================================
// Headless SVG & PNG Comparison Charts via `forma_cae::canvas`
// ============================================================================

fn status_colors(status: FeaMetricStatus) -> ([u8; 4], &'static str) {
    match status {
        FeaMetricStatus::Pass => ([5, 150, 105, 255], "#059669"), // emerald
        FeaMetricStatus::Warn => ([217, 119, 6, 255], "#d97706"), // amber
        FeaMetricStatus::Fail => ([220, 38, 38, 255], "#dc2626"), // red
        FeaMetricStatus::Info => ([37, 99, 235, 255], "#2563eb"), // blue
    }
}

struct PreparedCompareBars<'a> {
    rows: Vec<(&'a FeaMetricDelta, f64)>,
    x_max: f64,
    x_ticks: Vec<f64>,
    tol_pct: f64,
}

fn prepare_compare_bars<'a>(
    report: &'a FeaCompareReport,
    opts: &ChartOptions,
) -> Result<PreparedCompareBars<'a>> {
    validate_dimensions(opts.width, opts.height)?;
    let rows: Vec<(&FeaMetricDelta, f64)> = report
        .metrics
        .iter()
        .filter_map(|m| m.rel_delta_pct.map(|p| (m, p.abs())))
        .collect();
    if rows.is_empty() {
        return Err(FeaError::PostProcess(
            "cannot render FEA comparison chart with zero relative-delta metrics".into(),
        ));
    }
    let tol_pct = opts
        .tolerance_line
        .unwrap_or(report.tolerance_pct)
        .max(0.0);
    let data_max = rows
        .iter()
        .map(|&(_, v)| v)
        .fold(tol_pct, f64::max)
        .max(1.0);
    let (_, x_max, x_ticks) = nice_ticks(0.0, data_max * 1.15, 5);
    Ok(PreparedCompareBars {
        rows,
        x_max: x_max.max(1.0),
        x_ticks,
        tol_pct,
    })
}

/// Render a deterministic pure-Rust SVG horizontal bar chart of relative FEA metric deltas.
pub fn render_compare_svg(report: &FeaCompareReport, opts: &ChartOptions) -> Result<String> {
    let prep = prepare_compare_bars(report, opts)?;
    let w = opts.width;
    let h = opts.height;
    let pad_l = 124.0_f64;
    let pad_r = 72.0_f64;
    let pad_t = 52.0_f64;
    let pad_b = 54.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(24.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(24.0);

    let map_x = |v: f64| -> f64 { pad_l + (v / prep.x_max).clamp(0.0, 1.0) * plot_w };

    let mut svg = String::with_capacity(2048);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">"
    );
    let _ = writeln!(svg, "<rect width=\"{w}\" height=\"{h}\" fill=\"#fcfdff\"/>");
    let _ = writeln!(
        svg,
        "<rect x=\"{pad_l:.1}\" y=\"{pad_t:.1}\" width=\"{plot_w:.1}\" height=\"{plot_h:.1}\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>"
    );
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"28\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"15\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        w as f64 * 0.5,
        escape_xml(&opts.title)
    );

    // X-axis gridlines & ticks
    for &tick in &prep.x_ticks {
        if tick < 0.0 || tick > prep.x_max + 1e-9 {
            continue;
        }
        let px = map_x(tick);
        if opts.show_grid {
            let _ = writeln!(
                svg,
                "<line x1=\"{px:.1}\" y1=\"{pad_t:.1}\" x2=\"{px:.1}\" y2=\"{:.1}\" stroke=\"#e2e8f0\" stroke-width=\"1\"/>",
                pad_t + plot_h
            );
        }
        let _ = writeln!(
            svg,
            "<text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"11\" fill=\"#475569\">{}%</text>",
            pad_t + plot_h + 18.0,
            format_tick(tick)
        );
    }

    // Horizontal bars
    let n = prep.rows.len();
    let slot_h = plot_h / (n as f64);
    let bar_h = (slot_h * 0.56).clamp(8.0, 38.0);
    for (idx, &(delta, abs_pct)) in prep.rows.iter().enumerate() {
        let cy = pad_t + (idx as f64 + 0.5) * slot_h;
        let by = cy - bar_h * 0.5;
        let bw = (map_x(abs_pct) - pad_l).max(1.0);
        let (_, hex) = status_colors(delta.status);
        let _ = writeln!(
            svg,
            "<rect x=\"{pad_l:.1}\" y=\"{by:.1}\" width=\"{bw:.1}\" height=\"{bar_h:.1}\" rx=\"3\" fill=\"{hex}\"/>"
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace,sans-serif\" font-size=\"12\" fill=\"#0f172a\">{}</text>",
            pad_l - 8.0,
            cy + 4.0,
            escape_xml(short_fea_metric_name(&delta.name))
        );
        let signed = delta.rel_delta_pct.unwrap_or(0.0);
        let sign = if signed >= 0.0 { "+" } else { "" };
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"start\" font-family=\"monospace,sans-serif\" font-size=\"11\" fill=\"#0f172a\">{sign}{signed:.2}%</text>",
            pad_l + bw + 6.0,
            cy + 4.0
        );
    }

    // Tolerance dashed reference line
    if prep.tol_pct > 0.0 && prep.tol_pct <= prep.x_max {
        let tx = map_x(prep.tol_pct);
        let _ = writeln!(
            svg,
            "<line x1=\"{tx:.1}\" y1=\"{pad_t:.1}\" x2=\"{tx:.1}\" y2=\"{:.1}\" stroke=\"#b45309\" stroke-width=\"1.5\" stroke-dasharray=\"5,4\"/>",
            pad_t + plot_h
        );
    }

    let x_lbl = opts
        .x_label
        .as_deref()
        .unwrap_or("Absolute Relative Delta (%)");
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace,sans-serif\" font-size=\"12\" fill=\"#475569\">{}</text>",
        pad_l + plot_w * 0.5,
        h as f64 - 12.0,
        escape_xml(x_lbl)
    );
    let _ = writeln!(svg, "</svg>");
    Ok(svg)
}

/// Render a deterministic pure-Rust zero-GPU RGBA PNG horizontal bar chart of relative FEA deltas.
pub fn render_compare_png(report: &FeaCompareReport, opts: &ChartOptions) -> Result<Vec<u8>> {
    let prep = prepare_compare_bars(report, opts)?;
    let w = opts.width;
    let h = opts.height;
    let pad_l = 124.0_f64;
    let pad_r = 72.0_f64;
    let pad_t = 52.0_f64;
    let pad_b = 54.0_f64;
    let plot_w = (w as f64 - pad_l - pad_r).max(24.0);
    let plot_h = (h as f64 - pad_t - pad_b).max(24.0);

    let map_x = |v: f64| -> f64 { pad_l + (v / prep.x_max).clamp(0.0, 1.0) * plot_w };

    let mut canvas = RgbaCanvas::new(w, h, BG_COLOR);
    canvas.fill_rect(
        pad_l.round() as i32,
        pad_t.round() as i32,
        plot_w.round() as i32,
        plot_h.round() as i32,
        PLOT_BG_COLOR,
    );
    canvas.stroke_rect(
        pad_l.round() as i32,
        pad_t.round() as i32,
        plot_w.round() as i32,
        plot_h.round() as i32,
        AXIS_COLOR,
    );
    canvas.draw_text_center((w / 2) as i32, 16, &opts.title, 2, TEXT_COLOR);

    for &tick in &prep.x_ticks {
        if tick < 0.0 || tick > prep.x_max + 1e-9 {
            continue;
        }
        let px = map_x(tick);
        if opts.show_grid {
            canvas.draw_line(px, pad_t + 1.0, px, pad_t + plot_h - 1.0, 1, GRID_COLOR);
        }
        let lbl = format!("{}%", format_tick(tick));
        canvas.draw_text_center(px.round() as i32, (pad_t + plot_h + 10.0) as i32, &lbl, 1, MUTED_TEXT_COLOR);
    }

    let n = prep.rows.len();
    let slot_h = plot_h / (n as f64);
    let bar_h = (slot_h * 0.56).clamp(8.0, 38.0);
    for (idx, &(delta, abs_pct)) in prep.rows.iter().enumerate() {
        let cy = pad_t + (idx as f64 + 0.5) * slot_h;
        let by = (cy - bar_h * 0.5).round() as i32;
        let bw = (map_x(abs_pct) - pad_l).round().max(1.0) as i32;
        let (rgba, _) = status_colors(delta.status);
        canvas.fill_rect(pad_l.round() as i32, by, bw, bar_h.round() as i32, rgba);
        canvas.draw_text_right(
            (pad_l - 8.0) as i32,
            (cy - 3.0) as i32,
            short_fea_metric_name(&delta.name),
            1,
            TEXT_COLOR,
        );
        let signed = delta.rel_delta_pct.unwrap_or(0.0);
        let sign = if signed >= 0.0 { "+" } else { "" };
        let val_lbl = format!("{sign}{signed:.2}%");
        canvas.draw_text(
            pad_l.round() as i32 + bw + 6,
            (cy - 3.0) as i32,
            &val_lbl,
            1,
            TEXT_COLOR,
        );
    }

    if prep.tol_pct > 0.0 && prep.tol_pct <= prep.x_max {
        let tx = map_x(prep.tol_pct);
        canvas.draw_dashed_line(
            (tx, pad_t),
            (tx, pad_t + plot_h),
            2,
            (5.0, 4.0),
            TOL_COLOR,
        );
    }

    let x_lbl = opts
        .x_label
        .as_deref()
        .unwrap_or("Absolute Relative Delta (%)");
    canvas.draw_text_center(
        (pad_l + plot_w * 0.5).round() as i32,
        (h as i32) - 16,
        x_lbl,
        1,
        MUTED_TEXT_COLOR,
    );

    Ok(canvas.encode_png())
}
