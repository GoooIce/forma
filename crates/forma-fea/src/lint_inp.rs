//! Pure-Rust offline CalculiX (`.inp`) static deck auditor (`fea_lint_inp`).
//!
//! Audits arbitrary Forma-exported or user/agent-authored CalculiX / Abaqus `.inp` files
//! completely offline (zero `ccx` installation required) across four categories:
//! 1. Syntax, keyword pairing (`*STEP`..`*END STEP`), and ID/set/material reference integrity;
//! 2. Exact `C3D10`/`C3D4`/`C3D8`/`C3D20` right-handed node ordering & Gauss-point Jacobian audit;
//! 3. 6-DOF rigid-body under-constraint detection (via exact 6×6 Gram matrix eigendecomposition,
//!    including `*TRANSFORM` local coordinate systems) and unconstrained floating-temperature detection;
//! 4. Material positivity, mm/m unit-mismatch heuristics, `C3D4` shear-locking warnings, and
//!    Fortran user-subroutine detection.

use crate::element_mesh::{c3d4_jacobian_det, element_jacobian_stats, ElementKind};
use crate::error::Result;
use forma_cae::vec3::{cross3, dot3, norm3, normalize3, scale3, sub3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::Path;

const MAX_DETAILED_ELEMENT_ERRORS: usize = 5;

/// Severity of a static `.inp` audit finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InpLintSeverity {
    Error,
    Warning,
}

/// Single line-numbered finding emitted by [`lint_calculix_inp`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InpLintIssue {
    pub rule_id: String,
    pub severity: InpLintSeverity,
    pub line: usize,
    pub message: String,
    pub suggestion: String,
}

/// Structural & geometric audit summary extracted from a CalculiX `.inp` deck.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InpDeckSummary {
    pub n_nodes: usize,
    pub n_elements: usize,
    pub element_types: BTreeMap<String, usize>,
    pub n_nsets: usize,
    pub n_elsets: usize,
    pub n_surfaces: usize,
    pub materials: Vec<String>,
    pub n_steps: usize,
    pub step_kinds: Vec<String>,
    pub inverted_elements: usize,
    pub nonpositive_jacobian_elements: usize,
    pub unconstrained_rigid_modes: Vec<String>,
}

/// Complete offline static audit report returned by [`lint_calculix_inp`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InpLintReport {
    pub passed: bool,
    pub error_count: usize,
    pub warning_count: usize,
    pub issues: Vec<InpLintIssue>,
    pub summary: InpDeckSummary,
}

impl InpLintReport {
    /// True if the `.inp` deck passed with zero errors and zero warnings.
    pub fn is_clean(&self) -> bool {
        self.error_count == 0 && self.warning_count == 0
    }

    /// Compact token-efficient multi-line diagnostic report suitable for CLI and MCP responses.
    pub fn format_compact(&self) -> String {
        let status = if self.passed {
            if self.warning_count == 0 {
                "OK"
            } else {
                "WARN"
            }
        } else {
            "FAIL"
        };
        let mut out = String::with_capacity(256);
        let _ = write!(
            out,
            "INP lint {status}: {} error(s), {} warning(s) | nodes={} elems={} steps={}",
            self.error_count,
            self.warning_count,
            self.summary.n_nodes,
            self.summary.n_elements,
            self.summary.n_steps
        );
        if !self.summary.unconstrained_rigid_modes.is_empty() {
            let _ = write!(
                out,
                " free_rbm=[{}]",
                self.summary.unconstrained_rigid_modes.join(",")
            );
        }
        for issue in &self.issues {
            let sev = match issue.severity {
                InpLintSeverity::Error => "ERR",
                InpLintSeverity::Warning => "WARN",
            };
            let _ = write!(
                out,
                "\n  [{sev} L{} {}] {} (hint: {})",
                issue.line, issue.rule_id, issue.message, issue.suggestion
            );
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

/// Statically audit a CalculiX `.inp` file on disk offline without `ccx` installed.
pub fn lint_calculix_inp_file(path: &Path) -> Result<InpLintReport> {
    let text = std::fs::read_to_string(path)?;
    Ok(lint_calculix_inp(&text))
}

#[derive(Debug, Clone)]
struct ParsedElement {
    id: usize,
    line: usize,
    raw_type: String,
    kind: Option<ElementKind>,
    node_ids: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
struct ParsedMaterial {
    name: String,
    line: usize,
    elastic: Option<(usize, f64, f64)>,
    density: Option<(usize, f64)>,
    conductivity: Option<(usize, f64)>,
    expansion: Option<(usize, f64)>,
}

#[derive(Debug, Clone)]
struct ParsedSection {
    line: usize,
    elset: String,
    material: String,
}

#[derive(Debug, Clone)]
struct ParsedTransform {
    nset: String,
    basis: [[f64; 3]; 3],
}

#[derive(Debug, Clone)]
struct ParsedBoundaryRow {
    line: usize,
    target: String,
    first_dof: usize,
    last_dof: usize,
}

#[derive(Debug, Clone)]
struct ParsedSurfaceEntry {
    line: usize,
    elem_or_elset: String,
    face_label: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepKind {
    Static,
    HeatTransfer,
    CoupledThermalStructural,
    UncoupledThermalStructural,
    Other,
}

impl StepKind {
    fn label(self) -> &'static str {
        match self {
            Self::Static => "STATIC",
            Self::HeatTransfer => "HEAT TRANSFER",
            Self::CoupledThermalStructural => "COUPLED TEMPERATURE-DISPLACEMENT",
            Self::UncoupledThermalStructural => "UNCOUPLED TEMPERATURE-DISPLACEMENT",
            Self::Other => "OTHER",
        }
    }

    fn has_mechanical(self) -> bool {
        matches!(
            self,
            Self::Static | Self::CoupledThermalStructural | Self::UncoupledThermalStructural
        )
    }

    fn has_thermal(self) -> bool {
        matches!(
            self,
            Self::HeatTransfer | Self::CoupledThermalStructural | Self::UncoupledThermalStructural
        )
    }
}

#[derive(Debug, Clone)]
struct ParsedFilmEntry {
    line: usize,
    target: String,
    label: String,
    h: Option<f64>,
}

#[derive(Debug, Clone)]
struct ParsedStep {
    line: usize,
    kind: Option<StepKind>,
    closed: bool,
    boundary_op_new: bool,
    boundaries: Vec<ParsedBoundaryRow>,
    has_positive_film: bool,
    has_temperature_card: bool,
    cload_targets: Vec<(usize, String)>,
    dsload_entries: Vec<(usize, String, String)>,
    dload_entries: Vec<(usize, String, String)>,
    dflux_entries: Vec<(usize, String, String)>,
    film_entries: Vec<ParsedFilmEntry>,
}

impl ParsedStep {
    fn new(line: usize) -> Self {
        Self {
            line,
            kind: None,
            closed: false,
            boundary_op_new: false,
            boundaries: Vec::new(),
            has_positive_film: false,
            has_temperature_card: false,
            cload_targets: Vec::new(),
            dsload_entries: Vec::new(),
            dload_entries: Vec::new(),
            dflux_entries: Vec::new(),
            film_entries: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
enum SectionState {
    None,
    Heading,
    Node { nset: Option<String> },
    Element {
        raw_type: String,
        kind: Option<ElementKind>,
        elset: Option<String>,
        pending_line: usize,
        pending_ids: Vec<usize>,
    },
    Nset { name: String, generate: bool },
    Elset { name: String, generate: bool },
    Surface { name: String, is_element: bool },
    Transform { nset: String, is_rect: bool },
    Material,
    Elastic,
    Density,
    Conductivity,
    Expansion,
    Boundary,
    Cload,
    Dsload,
    Dload,
    Dflux,
    Film,
    Temperature,
    Other,
}

/// Statically audit arbitrary CalculiX (`.inp`) source text completely offline.
pub fn lint_calculix_inp(source: &str) -> InpLintReport {
    let mut issues: Vec<InpLintIssue> = Vec::new();

    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node_id_to_idx: HashMap<usize, usize> = HashMap::new();
    let mut elements: Vec<ParsedElement> = Vec::new();
    let mut elem_id_to_idx: HashMap<usize, usize> = HashMap::new();
    let mut element_types: BTreeMap<String, usize> = BTreeMap::new();

    let mut nsets: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut elsets: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut surfaces: BTreeMap<String, (bool, Vec<ParsedSurfaceEntry>)> = BTreeMap::new();
    let mut transforms: Vec<ParsedTransform> = Vec::new();

    let mut materials: BTreeMap<String, ParsedMaterial> = BTreeMap::new();
    let mut current_material: Option<String> = None;
    let mut solid_sections: Vec<ParsedSection> = Vec::new();

    let mut model_boundaries: Vec<ParsedBoundaryRow> = Vec::new();
    let mut steps: Vec<ParsedStep> = Vec::new();
    let mut in_step = false;

    let mut state = SectionState::None;

    let flush_pending_element = |state: &mut SectionState,
                                 elements: &mut Vec<ParsedElement>,
                                 elem_id_to_idx: &mut HashMap<usize, usize>,
                                 element_types: &mut BTreeMap<String, usize>,
                                 elsets: &mut BTreeMap<String, BTreeSet<usize>>,
                                 issues: &mut Vec<InpLintIssue>| {
        if let SectionState::Element {
            raw_type,
            kind,
            elset,
            pending_line,
            pending_ids,
        } = state
        {
            if !pending_ids.is_empty() {
                let mut tables = ElementTablesMut {
                    elements,
                    elem_id_to_idx,
                    element_types,
                    elsets,
                    issues,
                };
                finalize_parsed_element(
                    *pending_line,
                    raw_type,
                    *kind,
                    elset.as_deref(),
                    std::mem::take(pending_ids),
                    &mut tables,
                );
            }
        }
    };

    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with("**") {
            continue;
        }

        if trimmed.starts_with('*') {
            flush_pending_element(
                &mut state,
                &mut elements,
                &mut elem_id_to_idx,
                &mut element_types,
                &mut elsets,
                &mut issues,
            );

            let (kw, params) = parse_keyword_line(trimmed);
            match kw.as_str() {
                "*HEADING" => {
                    state = SectionState::Heading;
                }
                "*NODE" => {
                    let nset = params.get("NSET").cloned();
                    if let Some(ref ns) = nset {
                        nsets.entry(ns.clone()).or_default();
                    }
                    state = SectionState::Node { nset };
                }
                "*ELEMENT" => {
                    let raw_type = params.get("TYPE").cloned().unwrap_or_default();
                    if raw_type.is_empty() {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-ELEMENT-TYPE".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*ELEMENT keyword is missing required TYPE parameter".into(),
                            suggestion: "specify e.g. `*ELEMENT, TYPE=C3D10, ELSET=EALL`".into(),
                        });
                    }
                    let kind = map_calculix_element_type(&raw_type);
                    let elset = params.get("ELSET").cloned();
                    if let Some(ref es) = elset {
                        elsets.entry(es.clone()).or_default();
                    }
                    state = SectionState::Element {
                        raw_type,
                        kind,
                        elset,
                        pending_line: line_no,
                        pending_ids: Vec::new(),
                    };
                }
                "*NSET" => {
                    if let Some(name) = params.get("NSET").cloned() {
                        nsets.entry(name.clone()).or_default();
                        let generate = params.contains_key("GENERATE");
                        state = SectionState::Nset { name, generate };
                    } else {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-SET-NAME".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*NSET keyword is missing NSET=<name> parameter".into(),
                            suggestion: "add `NSET=<name>` to the *NSET card".into(),
                        });
                        state = SectionState::Other;
                    }
                }
                "*ELSET" => {
                    if let Some(name) = params.get("ELSET").cloned() {
                        elsets.entry(name.clone()).or_default();
                        let generate = params.contains_key("GENERATE");
                        state = SectionState::Elset { name, generate };
                    } else {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-SET-NAME".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*ELSET keyword is missing ELSET=<name> parameter".into(),
                            suggestion: "add `ELSET=<name>` to the *ELSET card".into(),
                        });
                        state = SectionState::Other;
                    }
                }
                "*SURFACE" => {
                    if let Some(name) = params.get("NAME").cloned() {
                        let is_element = params
                            .get("TYPE")
                            .map(|v| v != "NODE")
                            .unwrap_or(true);
                        surfaces
                            .entry(name.clone())
                            .or_insert_with(|| (is_element, Vec::new()));
                        state = SectionState::Surface { name, is_element };
                    } else {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-SURFACE-NAME".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*SURFACE keyword is missing NAME=<name> parameter".into(),
                            suggestion: "add `NAME=<name>, TYPE=ELEMENT` to *SURFACE".into(),
                        });
                        state = SectionState::Other;
                    }
                }
                "*TRANSFORM" => {
                    let nset = params.get("NSET").cloned().unwrap_or_default();
                    let is_rect = params.get("TYPE").map(|t| t == "R").unwrap_or(true);
                    if nset.is_empty() {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-TRANSFORM".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*TRANSFORM keyword is missing NSET=<name> parameter".into(),
                            suggestion: "specify `NSET=<set_name>, TYPE=R` on *TRANSFORM".into(),
                        });
                        state = SectionState::Other;
                    } else {
                        state = SectionState::Transform { nset, is_rect };
                    }
                }
                "*MATERIAL" => {
                    if let Some(name) = params.get("NAME").cloned() {
                        materials.entry(name.clone()).or_insert_with(|| ParsedMaterial {
                            name: name.clone(),
                            line: line_no,
                            ..Default::default()
                        });
                        current_material = Some(name);
                        state = SectionState::Material;
                    } else {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-MATERIAL".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*MATERIAL keyword is missing NAME=<name> parameter".into(),
                            suggestion: "specify `*MATERIAL, NAME=<mat_name>`".into(),
                        });
                        state = SectionState::Other;
                    }
                }
                "*ELASTIC" => state = SectionState::Elastic,
                "*DENSITY" => state = SectionState::Density,
                "*CONDUCTIVITY" => state = SectionState::Conductivity,
                "*EXPANSION" => state = SectionState::Expansion,
                "*SOLID SECTION" => {
                    let elset = params.get("ELSET").cloned().unwrap_or_default();
                    let material = params.get("MATERIAL").cloned().unwrap_or_default();
                    if elset.is_empty() || material.is_empty() {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-SOLID-SECTION".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*SOLID SECTION requires both ELSET and MATERIAL parameters"
                                .into(),
                            suggestion:
                                "write `*SOLID SECTION, ELSET=EALL, MATERIAL=<mat_name>`".into(),
                        });
                    } else {
                        solid_sections.push(ParsedSection {
                            line: line_no,
                            elset,
                            material,
                        });
                    }
                    state = SectionState::Other;
                }
                "*STEP" => {
                    if in_step {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-NESTED-STEP".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*STEP opened while previous *STEP was not closed".into(),
                            suggestion: "insert `*END STEP` before opening a new `*STEP`".into(),
                        });
                    }
                    steps.push(ParsedStep::new(line_no));
                    in_step = true;
                    state = SectionState::Other;
                }
                "*END STEP" => {
                    if !in_step {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-STRAY-END-STEP".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*END STEP encountered without a matching open *STEP".into(),
                            suggestion: "remove stray `*END STEP` or add a preceding `*STEP`"
                                .into(),
                        });
                    } else if let Some(step) = steps.last_mut() {
                        step.closed = true;
                        in_step = false;
                    }
                    state = SectionState::None;
                }
                "*STATIC" => {
                    if let Some(step) = steps.last_mut().filter(|_| in_step) {
                        step.kind = Some(StepKind::Static);
                    } else {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-STEP-OUTSIDE".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*STATIC procedure must appear inside a *STEP block".into(),
                            suggestion: "wrap `*STATIC` between `*STEP` and `*END STEP`".into(),
                        });
                    }
                    state = SectionState::Other;
                }
                "*HEAT TRANSFER" => {
                    if let Some(step) = steps.last_mut().filter(|_| in_step) {
                        step.kind = Some(StepKind::HeatTransfer);
                    } else {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-STEP-OUTSIDE".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: "*HEAT TRANSFER procedure must appear inside a *STEP block"
                                .into(),
                            suggestion: "wrap `*HEAT TRANSFER, STEADY STATE` inside `*STEP`..`*END STEP`".into(),
                        });
                    }
                    state = SectionState::Other;
                }
                "*COUPLED TEMPERATURE-DISPLACEMENT" | "*UNCOUPLED TEMPERATURE-DISPLACEMENT" => {
                    if let Some(step) = steps.last_mut().filter(|_| in_step) {
                        step.kind = Some(if kw == "*UNCOUPLED TEMPERATURE-DISPLACEMENT" {
                            StepKind::UncoupledThermalStructural
                        } else {
                            StepKind::CoupledThermalStructural
                        });
                    } else {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-STEP-OUTSIDE".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: format!("{kw} procedure must appear inside a *STEP block"),
                            suggestion: format!(
                                "wrap `{kw}, STEADY STATE` between `*STEP` and `*END STEP`"
                            ),
                        });
                    }
                    state = SectionState::Other;
                }
                "*BOUNDARY" => {
                    let op_new = params.get("OP").map(|v| v == "NEW").unwrap_or(false);
                    if in_step {
                        if let Some(step) = steps.last_mut() {
                            if op_new {
                                step.boundary_op_new = true;
                            }
                        }
                    }
                    state = SectionState::Boundary;
                }
                "*CLOAD" => {
                    if params.contains_key("USER") {
                        emit_fortran_warning(line_no, "*CLOAD, USER", &mut issues);
                    }
                    state = SectionState::Cload;
                }
                "*DSLOAD" => {
                    if params.contains_key("USER") {
                        emit_fortran_warning(line_no, "*DSLOAD, USER", &mut issues);
                    }
                    state = SectionState::Dsload;
                }
                "*DLOAD" => {
                    if params.contains_key("USER") {
                        emit_fortran_warning(line_no, "*DLOAD, USER", &mut issues);
                    }
                    state = SectionState::Dload;
                }
                "*DFLUX" => {
                    if params.contains_key("USER") {
                        emit_fortran_warning(line_no, "*DFLUX, USER", &mut issues);
                    }
                    state = SectionState::Dflux;
                }
                "*FILM" => {
                    if params.contains_key("USER") {
                        emit_fortran_warning(line_no, "*FILM, USER", &mut issues);
                    }
                    state = SectionState::Film;
                }
                "*TEMPERATURE" => {
                    if in_step {
                        if let Some(step) = steps.last_mut() {
                            step.has_temperature_card = true;
                        }
                    }
                    state = SectionState::Temperature;
                }
                "*USER ELEMENT" | "*USER MATERIAL" => {
                    emit_fortran_warning(line_no, &kw, &mut issues);
                    state = SectionState::Other;
                }
                _ => {
                    if in_step && kw.starts_with("*FREQUENCY") || kw.starts_with("*BUCKLE") {
                        if let Some(step) = steps.last_mut() {
                            step.kind = Some(StepKind::Other);
                        }
                    }
                    state = SectionState::Other;
                }
            }
            continue;
        }

        // Parse data lines belonging to the active keyword section.
        match &mut state {
            SectionState::None | SectionState::Heading | SectionState::Material | SectionState::Other => {}
            SectionState::Node { nset } => {
                let cols: Vec<&str> = trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                if cols.len() < 4 {
                    issues.push(InpLintIssue {
                        rule_id: "INP-SYNTAX-NODE".into(),
                        severity: InpLintSeverity::Error,
                        line: line_no,
                        message: format!("malformed *NODE row (expected `id, x, y, z`): '{trimmed}'"),
                        suggestion: "provide 1-based node ID followed by 3 finite coordinates".into(),
                    });
                    continue;
                }
                let Ok(nid) = cols[0].parse::<usize>() else {
                    issues.push(InpLintIssue {
                        rule_id: "INP-SYNTAX-NODE".into(),
                        severity: InpLintSeverity::Error,
                        line: line_no,
                        message: format!("invalid node ID '{}'", cols[0]),
                        suggestion: "use a positive integer 1-based node ID".into(),
                    });
                    continue;
                };
                if nid == 0 {
                    issues.push(InpLintIssue {
                        rule_id: "INP-SYNTAX-NODE".into(),
                        severity: InpLintSeverity::Error,
                        line: line_no,
                        message: "node ID 0 is invalid in CalculiX (node IDs must be >= 1)".into(),
                        suggestion: "use 1-based positive integer node IDs".into(),
                    });
                    continue;
                }
                let (Ok(x), Ok(y), Ok(z)) = (
                    cols[1].parse::<f64>(),
                    cols[2].parse::<f64>(),
                    cols[3].parse::<f64>(),
                ) else {
                    issues.push(InpLintIssue {
                        rule_id: "INP-SYNTAX-NODE".into(),
                        severity: InpLintSeverity::Error,
                        line: line_no,
                        message: format!("non-numeric coordinates on *NODE {nid}"),
                        suggestion: "ensure x, y, z are valid floating-point numbers".into(),
                    });
                    continue;
                };
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    issues.push(InpLintIssue {
                        rule_id: "INP-SYNTAX-NODE".into(),
                        severity: InpLintSeverity::Error,
                        line: line_no,
                        message: format!("non-finite coordinate on *NODE {nid}"),
                        suggestion: "replace NaN/Inf node coordinates with finite SI metres".into(),
                    });
                    continue;
                }
                if node_id_to_idx.contains_key(&nid) {
                    issues.push(InpLintIssue {
                        rule_id: "INP-MESH-DUPLICATE-NODE".into(),
                        severity: InpLintSeverity::Error,
                        line: line_no,
                        message: format!("duplicate node ID {nid}"),
                        suggestion: "assign every node a unique positive integer ID".into(),
                    });
                    continue;
                }
                let dense = nodes.len();
                nodes.push([x, y, z]);
                node_id_to_idx.insert(nid, dense);
                if let Some(ns) = nset {
                    nsets.entry(ns.clone()).or_default().insert(nid);
                }
            }
            SectionState::Element {
                raw_type,
                kind,
                elset,
                pending_line,
                pending_ids,
            } => {
                let trailing_comma = trimmed.ends_with(',');
                if pending_ids.is_empty() {
                    *pending_line = line_no;
                }
                let mut parse_ok = true;
                for tok in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    if let Ok(v) = tok.parse::<usize>() {
                        pending_ids.push(v);
                    } else {
                        parse_ok = false;
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-ELEMENT".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: format!("non-integer token '{tok}' inside *ELEMENT"),
                            suggestion: "list comma-separated positive integer IDs: `elem_id, n1, n2, ...`".into(),
                        });
                    }
                }
                if !trailing_comma && parse_ok {
                    let mut tables = ElementTablesMut {
                        elements: &mut elements,
                        elem_id_to_idx: &mut elem_id_to_idx,
                        element_types: &mut element_types,
                        elsets: &mut elsets,
                        issues: &mut issues,
                    };
                    finalize_parsed_element(
                        *pending_line,
                        raw_type,
                        *kind,
                        elset.as_deref(),
                        std::mem::take(pending_ids),
                        &mut tables,
                    );
                }
            }
            SectionState::Nset { name, generate } => {
                parse_set_data_line(trimmed, *generate, line_no, nsets.entry(name.clone()).or_default(), &mut issues);
            }
            SectionState::Elset { name, generate } => {
                parse_set_data_line(trimmed, *generate, line_no, elsets.entry(name.clone()).or_default(), &mut issues);
            }
            SectionState::Surface { name, is_element } => {
                let cols: Vec<&str> = trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                if let Some(&first) = cols.first() {
                    let face_label = cols.get(1).map(|s| s.to_ascii_uppercase());
                    surfaces
                        .entry(name.clone())
                        .or_insert_with(|| (*is_element, Vec::new()))
                        .1
                        .push(ParsedSurfaceEntry {
                            line: line_no,
                            elem_or_elset: first.to_ascii_uppercase(),
                            face_label,
                        });
                }
            }
            SectionState::Transform { nset, is_rect } => {
                let vals: Vec<f64> = trimmed
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<f64>().ok())
                    .collect();
                if *is_rect && vals.len() >= 6 {
                    let a = [vals[0], vals[1], vals[2]];
                    let b = [vals[3], vals[4], vals[5]];
                    let e1 = normalize3(a);
                    let b_orth = sub3(b, scale3(e1, dot3(b, e1)));
                    let e2 = normalize3(b_orth);
                    let e3 = cross3(e1, e2);
                    if norm3(e1) > 0.5 && norm3(e2) > 0.5 && norm3(e3) > 0.5 {
                        transforms.push(ParsedTransform {
                            nset: nset.clone(),
                            basis: [e1, e2, e3],
                        });
                    } else {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-TRANSFORM".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: format!("*TRANSFORM for set '{nset}' defines collinear or zero basis vectors"),
                            suggestion: "provide two linearly independent vectors `ax, ay, az, bx, by, bz`".into(),
                        });
                    }
                }
            }
            SectionState::Elastic => {
                if let Some(ref mname) = current_material {
                    let vals: Vec<f64> = trimmed
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .filter_map(|s| s.parse::<f64>().ok())
                        .collect();
                    if vals.len() >= 2 {
                        if let Some(mat) = materials.get_mut(mname) {
                            mat.elastic = Some((line_no, vals[0], vals[1]));
                        }
                    } else {
                        issues.push(InpLintIssue {
                            rule_id: "INP-MAT-INVALID-ELASTIC".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: format!("*ELASTIC for material '{mname}' requires `E, nu`"),
                            suggestion: "provide Young's modulus E (Pa) and Poisson's ratio nu".into(),
                        });
                    }
                }
            }
            SectionState::Density => {
                if let Some(ref mname) = current_material {
                    if let Some(val) = trimmed
                        .split(',')
                        .next()
                        .and_then(|s| s.trim().parse::<f64>().ok())
                    {
                        if let Some(mat) = materials.get_mut(mname) {
                            mat.density = Some((line_no, val));
                        }
                    }
                }
            }
            SectionState::Conductivity => {
                if let Some(ref mname) = current_material {
                    if let Some(val) = trimmed
                        .split(',')
                        .next()
                        .and_then(|s| s.trim().parse::<f64>().ok())
                    {
                        if let Some(mat) = materials.get_mut(mname) {
                            mat.conductivity = Some((line_no, val));
                        }
                    }
                }
            }
            SectionState::Expansion => {
                if let Some(ref mname) = current_material {
                    if let Some(val) = trimmed
                        .split(',')
                        .next()
                        .and_then(|s| s.trim().parse::<f64>().ok())
                    {
                        if let Some(mat) = materials.get_mut(mname) {
                            mat.expansion = Some((line_no, val));
                        }
                    }
                }
            }
            SectionState::Boundary => {
                if let Some(row) = parse_boundary_row(trimmed, line_no, &mut issues) {
                    if in_step {
                        if let Some(step) = steps.last_mut() {
                            step.boundaries.push(row);
                        }
                    } else {
                        model_boundaries.push(row);
                    }
                }
            }
            SectionState::Cload => {
                let cols: Vec<&str> = trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                if let Some(&target) = cols.first() {
                    if let Some(step) = steps.last_mut().filter(|_| in_step) {
                        step.cload_targets.push((line_no, target.to_ascii_uppercase()));
                    }
                }
            }
            SectionState::Dsload => {
                let cols: Vec<&str> = trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                if cols.len() >= 2 {
                    let target = cols[0].to_ascii_uppercase();
                    let label = cols[1].to_ascii_uppercase();
                    if is_fortran_load_label(&label) {
                        emit_fortran_warning(line_no, &format!("*DSLOAD label '{label}'"), &mut issues);
                    }
                    if let Some(step) = steps.last_mut().filter(|_| in_step) {
                        step.dsload_entries.push((line_no, target, label));
                    }
                }
            }
            SectionState::Dload => {
                let cols: Vec<&str> = trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                if cols.len() >= 2 {
                    let target = cols[0].to_ascii_uppercase();
                    let label = cols[1].to_ascii_uppercase();
                    if is_fortran_load_label(&label) {
                        emit_fortran_warning(line_no, &format!("*DLOAD label '{label}'"), &mut issues);
                    }
                    if let Some(step) = steps.last_mut().filter(|_| in_step) {
                        step.dload_entries.push((line_no, target, label));
                    }
                }
            }
            SectionState::Dflux => {
                let cols: Vec<&str> = trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                if cols.len() >= 2 {
                    let target = cols[0].to_ascii_uppercase();
                    let label = cols[1].to_ascii_uppercase();
                    if is_fortran_load_label(&label) {
                        emit_fortran_warning(line_no, &format!("*DFLUX label '{label}'"), &mut issues);
                    }
                    if let Some(step) = steps.last_mut().filter(|_| in_step) {
                        step.dflux_entries.push((line_no, target, label));
                    }
                }
            }
            SectionState::Film => {
                let cols: Vec<&str> = trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                if cols.len() >= 2 {
                    let target = cols[0].to_ascii_uppercase();
                    let label = cols[1].to_ascii_uppercase();
                    if is_fortran_load_label(&label) {
                        emit_fortran_warning(line_no, &format!("*FILM label '{label}'"), &mut issues);
                    }
                    let h = cols.get(3).and_then(|s| s.parse::<f64>().ok());
                    if let Some(step) = steps.last_mut().filter(|_| in_step) {
                        if h.is_some_and(|hv| hv.is_finite() && hv > 0.0) {
                            step.has_positive_film = true;
                        }
                        step.film_entries.push(ParsedFilmEntry {
                            line: line_no,
                            target,
                            label,
                            h,
                        });
                    }
                }
            }
            SectionState::Temperature => {}
        }
    }

    flush_pending_element(
        &mut state,
        &mut elements,
        &mut elem_id_to_idx,
        &mut element_types,
        &mut elsets,
        &mut issues,
    );

    // =========================================================================
    // Category 1: Structural & Reference Integrity
    // =========================================================================
    if nodes.is_empty() {
        issues.push(InpLintIssue {
            rule_id: "INP-STRUCT-MISSING-NODES".into(),
            severity: InpLintSeverity::Error,
            line: 0,
            message: "deck contains no *NODE definitions".into(),
            suggestion: "add a `*NODE` block with 1-based node coordinates in SI metres".into(),
        });
    }
    if elements.is_empty() {
        issues.push(InpLintIssue {
            rule_id: "INP-STRUCT-MISSING-ELEMENTS".into(),
            severity: InpLintSeverity::Error,
            line: 0,
            message: "deck contains no *ELEMENT definitions".into(),
            suggestion: "add an `*ELEMENT, TYPE=C3D10, ELSET=EALL` block".into(),
        });
    }
    if materials.is_empty() {
        issues.push(InpLintIssue {
            rule_id: "INP-STRUCT-MISSING-MATERIAL".into(),
            severity: InpLintSeverity::Error,
            line: 0,
            message: "deck defines no *MATERIAL".into(),
            suggestion: "add `*MATERIAL, NAME=<mat>` with `*ELASTIC` / `*CONDUCTIVITY`".into(),
        });
    }
    if solid_sections.is_empty() {
        issues.push(InpLintIssue {
            rule_id: "INP-STRUCT-MISSING-SECTION".into(),
            severity: InpLintSeverity::Error,
            line: 0,
            message: "deck has no *SOLID SECTION assigning a material to elements".into(),
            suggestion: "add `*SOLID SECTION, ELSET=EALL, MATERIAL=<mat>`".into(),
        });
    }
    for sec in &solid_sections {
        if !elsets.contains_key(&sec.elset) {
            issues.push(InpLintIssue {
                rule_id: "INP-REF-MISSING-SET".into(),
                severity: InpLintSeverity::Error,
                line: sec.line,
                message: format!("*SOLID SECTION references undefined ELSET '{}'", sec.elset),
                suggestion: "define the ELSET on `*ELEMENT, ELSET=...` or `*ELSET`".into(),
            });
        }
        if !materials.contains_key(&sec.material) {
            issues.push(InpLintIssue {
                rule_id: "INP-REF-MISSING-MATERIAL".into(),
                severity: InpLintSeverity::Error,
                line: sec.line,
                message: format!(
                    "*SOLID SECTION references undefined MATERIAL '{}'",
                    sec.material
                ),
                suggestion: format!("define `*MATERIAL, NAME={}`", sec.material),
            });
        }
    }

    if steps.is_empty() {
        issues.push(InpLintIssue {
            rule_id: "INP-STRUCT-MISSING-STEP".into(),
            severity: InpLintSeverity::Error,
            line: 0,
            message: "deck contains no *STEP analysis block".into(),
            suggestion: "add `*STEP` ... `*STATIC` (or `*HEAT TRANSFER, STEADY STATE`) ... `*END STEP`".into(),
        });
    }
    for (si, step) in steps.iter().enumerate() {
        if !step.closed {
            issues.push(InpLintIssue {
                rule_id: "INP-SYNTAX-UNCLOSED-STEP".into(),
                severity: InpLintSeverity::Error,
                line: step.line,
                message: format!("*STEP #{} is missing a closing *END STEP", si + 1),
                suggestion: "append `*END STEP` at the end of the step block".into(),
            });
        }
        if step.kind.is_none() {
            issues.push(InpLintIssue {
                rule_id: "INP-SYNTAX-MISSING-PROCEDURE".into(),
                severity: InpLintSeverity::Error,
                line: step.line,
                message: format!(
                    "*STEP #{} has no recognized analysis procedure (*STATIC, *HEAT TRANSFER, or *UNCOUPLED TEMPERATURE-DISPLACEMENT)",
                    si + 1
                ),
                suggestion: "add `*STATIC`, `*HEAT TRANSFER, STEADY STATE`, or `*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE` inside the step".into(),
            });
        }
    }

    // Validate *NSET / *ELSET / *SURFACE references.
    for (sname, ids) in &nsets {
        for &nid in ids {
            if !node_id_to_idx.contains_key(&nid) {
                issues.push(InpLintIssue {
                    rule_id: "INP-REF-MISSING-NODE".into(),
                    severity: InpLintSeverity::Error,
                    line: 0,
                    message: format!("*NSET '{sname}' references undefined node ID {nid}"),
                    suggestion: "ensure all node IDs in *NSET exist under *NODE".into(),
                });
                break;
            }
        }
    }
    for (sname, ids) in &elsets {
        for &eid in ids {
            if !elem_id_to_idx.contains_key(&eid) {
                issues.push(InpLintIssue {
                    rule_id: "INP-REF-MISSING-ELEMENT".into(),
                    severity: InpLintSeverity::Error,
                    line: 0,
                    message: format!("*ELSET '{sname}' references undefined element ID {eid}"),
                    suggestion: "ensure all element IDs in *ELSET exist under *ELEMENT".into(),
                });
                break;
            }
        }
    }
    for (surf_name, (is_element, entries)) in &surfaces {
        if !*is_element {
            continue;
        }
        for ent in entries {
            if let Ok(eid) = ent.elem_or_elset.parse::<usize>() {
                let Some(&eidx) = elem_id_to_idx.get(&eid) else {
                    issues.push(InpLintIssue {
                        rule_id: "INP-REF-MISSING-ELEMENT".into(),
                        severity: InpLintSeverity::Error,
                        line: ent.line,
                        message: format!(
                            "*SURFACE '{surf_name}' references undefined element ID {eid}"
                        ),
                        suggestion: "verify element IDs match `*ELEMENT`".into(),
                    });
                    continue;
                };
                if let Some(ref face_lbl) = ent.face_label {
                    validate_face_label(
                        face_lbl,
                        elements[eidx].kind,
                        ent.line,
                        &format!("*SURFACE '{surf_name}' element {eid}"),
                        &mut issues,
                    );
                }
            } else if !elsets.contains_key(&ent.elem_or_elset) {
                issues.push(InpLintIssue {
                    rule_id: "INP-REF-MISSING-SET".into(),
                    severity: InpLintSeverity::Error,
                    line: ent.line,
                    message: format!(
                        "*SURFACE '{surf_name}' references undefined ELSET '{}'",
                        ent.elem_or_elset
                    ),
                    suggestion: "define the referenced ELSET or use 1-based element IDs".into(),
                });
            }
        }
    }

    // =========================================================================
    // Category 2: Right-Handed Element Orientation & Positive Gauss Jacobian Check
    // =========================================================================
    let mut inverted_elements = 0usize;
    let mut nonpositive_jacobian_elements = 0usize;
    let mut detailed_elem_errors = 0usize;

    for el in &elements {
        // Verify node references & node count first.
        let mut missing_node = false;
        let mut dense_conn = Vec::with_capacity(el.node_ids.len());
        for &nid in &el.node_ids {
            if let Some(&didx) = node_id_to_idx.get(&nid) {
                dense_conn.push(didx);
            } else {
                missing_node = true;
                if detailed_elem_errors < MAX_DETAILED_ELEMENT_ERRORS {
                    detailed_elem_errors += 1;
                    issues.push(InpLintIssue {
                        rule_id: "INP-REF-MISSING-NODE".into(),
                        severity: InpLintSeverity::Error,
                        line: el.line,
                        message: format!(
                            "element {} ({}) references undefined node ID {nid}",
                            el.id, el.raw_type
                        ),
                        suggestion: "ensure all element connectivity node IDs exist under *NODE"
                            .into(),
                    });
                }
                break;
            }
        }
        if missing_node {
            continue;
        }

        let Some(kind) = el.kind else {
            continue;
        };
        let expected_n = kind.nodes_per_element();
        if dense_conn.len() != expected_n {
            if detailed_elem_errors < MAX_DETAILED_ELEMENT_ERRORS {
                detailed_elem_errors += 1;
                issues.push(InpLintIssue {
                    rule_id: "INP-MESH-NODE-COUNT".into(),
                    severity: InpLintSeverity::Error,
                    line: el.line,
                    message: format!(
                        "element {} ({}) has {} nodes, expected {expected_n}",
                        el.id,
                        el.raw_type,
                        dense_conn.len()
                    ),
                    suggestion: "wrap C3D20 rows onto 2 lines using a trailing comma after node 15"
                        .into(),
                });
            }
            continue;
        }

        match kind {
            ElementKind::C3D4 | ElementKind::C3D10 => {
                let corners = [
                    nodes[dense_conn[0]],
                    nodes[dense_conn[1]],
                    nodes[dense_conn[2]],
                    nodes[dense_conn[3]],
                ];
                let corner_det = c3d4_jacobian_det(&corners);
                if !corner_det.is_finite() || corner_det <= 0.0 {
                    inverted_elements += 1;
                    if detailed_elem_errors < MAX_DETAILED_ELEMENT_ERRORS {
                        detailed_elem_errors += 1;
                        issues.push(InpLintIssue {
                            rule_id: "INP-MESH-INVERTED-ELEMENT".into(),
                            severity: InpLintSeverity::Error,
                            line: el.line,
                            message: format!(
                                "element {} ({}) has non-positive right-handed corner orientation (det={corner_det:.3e}); CalculiX will fail with nonpositive Jacobian",
                                el.id, el.raw_type
                            ),
                            suggestion: if kind == ElementKind::C3D10 {
                                "swap corner nodes 2 and 3 (and mid-edge nodes 5<->7, 9<->10 in 1-based local order) to restore right-handed CalculiX C3D10 ordering".into()
                            } else {
                                "swap corner nodes 2 and 3 to restore right-handed C3D4 orientation".into()
                            },
                        });
                    }
                    continue;
                }
                if kind == ElementKind::C3D10 {
                    let (min_j, _, vol) = element_jacobian_stats(kind, &nodes, &dense_conn);
                    if !min_j.is_finite() || min_j <= 0.0 || !vol.is_finite() || vol <= 0.0 {
                        nonpositive_jacobian_elements += 1;
                        if detailed_elem_errors < MAX_DETAILED_ELEMENT_ERRORS {
                            detailed_elem_errors += 1;
                            issues.push(InpLintIssue {
                                rule_id: "INP-MESH-NONPOSITIVE-JACOBIAN".into(),
                                severity: InpLintSeverity::Error,
                                line: el.line,
                                message: format!(
                                    "C3D10 element {} has non-positive Gauss/corner Jacobian (min_j={min_j:.3e}, vol={vol:.3e}) despite positive corners",
                                    el.id
                                ),
                                suggestion: "verify C3D10 mid-edge node ordering 5:(1,2), 6:(2,3), 7:(3,1), 8:(1,4), 9:(2,4), 10:(3,4) and straighten over-curved mid-nodes".into(),
                            });
                        }
                    }
                }
            }
            ElementKind::C3D8 | ElementKind::C3D20 => {
                let (min_j, _, vol) = element_jacobian_stats(kind, &nodes, &dense_conn);
                if !vol.is_finite() || vol <= 0.0 {
                    inverted_elements += 1;
                    if detailed_elem_errors < MAX_DETAILED_ELEMENT_ERRORS {
                        detailed_elem_errors += 1;
                        issues.push(InpLintIssue {
                            rule_id: "INP-MESH-INVERTED-ELEMENT".into(),
                            severity: InpLintSeverity::Error,
                            line: el.line,
                            message: format!(
                                "element {} ({}) is inverted (integrated volume={vol:.3e}, min_j={min_j:.3e})",
                                el.id, el.raw_type
                            ),
                            suggestion: "order bottom face 1-2-3-4 CCW looking from +zeta and top face 5-6-7-8 directly above".into(),
                        });
                    }
                } else if !min_j.is_finite() || min_j <= 0.0 {
                    nonpositive_jacobian_elements += 1;
                    if detailed_elem_errors < MAX_DETAILED_ELEMENT_ERRORS {
                        detailed_elem_errors += 1;
                        issues.push(InpLintIssue {
                            rule_id: "INP-MESH-NONPOSITIVE-JACOBIAN".into(),
                            severity: InpLintSeverity::Error,
                            line: el.line,
                            message: format!(
                                "element {} ({}) has non-positive Gauss/corner Jacobian (min_j={min_j:.3e})",
                                el.id, el.raw_type
                            ),
                            suggestion: "check hexahedral distortion and C3D20 mid-edge node placement".into(),
                        });
                    }
                }
            }
        }
    }

    if inverted_elements > MAX_DETAILED_ELEMENT_ERRORS {
        issues.push(InpLintIssue {
            rule_id: "INP-MESH-INVERTED-ELEMENT".into(),
            severity: InpLintSeverity::Error,
            line: 0,
            message: format!(
                "{inverted_elements} total inverted/left-handed elements detected (showing first {MAX_DETAILED_ELEMENT_ERRORS})"
            ),
            suggestion: "re-orient all inverted elements to right-handed CalculiX connectivity".into(),
        });
    }
    if nonpositive_jacobian_elements > MAX_DETAILED_ELEMENT_ERRORS {
        issues.push(InpLintIssue {
            rule_id: "INP-MESH-NONPOSITIVE-JACOBIAN".into(),
            severity: InpLintSeverity::Error,
            line: 0,
            message: format!(
                "{nonpositive_jacobian_elements} total elements have non-positive Gauss Jacobians"
            ),
            suggestion: "revert distorted quadratic mid-edge nodes to straight edge midpoints".into(),
        });
    }

    // =========================================================================
    // Category 3: Rigid-Body Under-Constraint & Floating Thermal Checks + Step Refs
    // =========================================================================
    // Map node_id -> local orthonormal transform basis (for *TRANSFORM, TYPE=R).
    let mut node_transform: HashMap<usize, [[f64; 3]; 3]> = HashMap::new();
    for tr in &transforms {
        if let Some(ids) = nsets.get(&tr.nset) {
            for &nid in ids {
                node_transform.insert(nid, tr.basis);
            }
        } else {
            issues.push(InpLintIssue {
                rule_id: "INP-REF-MISSING-SET".into(),
                severity: InpLintSeverity::Error,
                line: 0,
                message: format!("*TRANSFORM references undefined NSET '{}'", tr.nset),
                suggestion: "define the NSET before referencing it in *TRANSFORM".into(),
            });
        }
    }

    let mut active_mech_bcs: Vec<ParsedBoundaryRow> = model_boundaries
        .iter()
        .filter(|b| b.first_dof <= 3)
        .cloned()
        .collect();
    let mut active_therm_bcs: Vec<ParsedBoundaryRow> = model_boundaries
        .iter()
        .filter(|b| b.first_dof <= 11 && b.last_dof >= 11)
        .cloned()
        .collect();

    // Validate model-level boundary targets.
    for row in &model_boundaries {
        validate_node_or_nset_ref(&row.target, row.line, "*BOUNDARY", &node_id_to_idx, &nsets, &mut issues);
    }

    let mut worst_rigid_modes: Vec<String> = Vec::new();
    let mut any_mechanical_step = false;
    let mut any_thermal_step = false;
    let mut any_thermo_elastic = false;
    let mut seen_heat_transfer = false;

    for (si, step) in steps.iter().enumerate() {
        let step_num = si + 1;
        let kind = step.kind.unwrap_or(StepKind::Other);
        if kind.has_mechanical() {
            any_mechanical_step = true;
            if seen_heat_transfer || step.has_temperature_card {
                any_thermo_elastic = true;
            }
        }
        if kind.has_thermal() {
            any_thermal_step = true;
            seen_heat_transfer = true;
        }
        if matches!(
            kind,
            StepKind::CoupledThermalStructural | StepKind::UncoupledThermalStructural
        ) {
            any_thermo_elastic = true;
        }

        let deck_refs = DeckRefTables {
            elements: &elements,
            elem_id_to_idx: &elem_id_to_idx,
            elsets: &elsets,
            surfaces: &surfaces,
        };

        // Validate boundary and load references inside this step.
        for row in &step.boundaries {
            validate_node_or_nset_ref(&row.target, row.line, "*BOUNDARY", &node_id_to_idx, &nsets, &mut issues);
        }
        for &(line, ref target) in &step.cload_targets {
            validate_node_or_nset_ref(target, line, "*CLOAD", &node_id_to_idx, &nsets, &mut issues);
        }
        for &(line, ref target, ref label) in &step.dsload_entries {
            validate_dsload_entry(target, label, line, &surfaces, &mut issues);
        }
        for &(line, ref target, ref label) in &step.dload_entries {
            if label != "GRAV" && label != "CENTRIF" && label != "NEWTON" {
                validate_surface_or_elem_load(target, label, line, "*DLOAD", &deck_refs, &mut issues);
            } else {
                validate_elem_or_elset_ref(target, line, "*DLOAD", &elem_id_to_idx, &elsets, &mut issues);
            }
        }
        for &(line, ref target, ref label) in &step.dflux_entries {
            if label == "BF" {
                validate_elem_or_elset_ref(target, line, "*DFLUX", &elem_id_to_idx, &elsets, &mut issues);
            } else {
                validate_surface_or_elem_load(target, label, line, "*DFLUX", &deck_refs, &mut issues);
            }
        }
        for film in &step.film_entries {
            validate_surface_or_elem_load(
                &film.target,
                &film.label,
                film.line,
                "*FILM",
                &deck_refs,
                &mut issues,
            );
            if let Some(h_val) = film.h {
                if !h_val.is_finite() || h_val <= 0.0 {
                    issues.push(InpLintIssue {
                        rule_id: "INP-BC-INVALID-FILM".into(),
                        severity: InpLintSeverity::Error,
                        line: film.line,
                        message: format!("*FILM convection coefficient h must be > 0, got {h_val}"),
                        suggestion: "use CalculiX *FILM argument order: `target, F[face], T_inf, h` with h > 0".into(),
                    });
                }
            }
        }

        // Update active BCs for this step respecting OP=NEW.
        if step.boundary_op_new {
            if kind.has_mechanical() {
                active_mech_bcs.clear();
            }
            if kind.has_thermal() {
                active_therm_bcs.clear();
            }
        }
        for row in &step.boundaries {
            if row.first_dof <= 3 {
                active_mech_bcs.push(row.clone());
            }
            if row.first_dof <= 11 && row.last_dof >= 11 {
                active_therm_bcs.push(row.clone());
            }
        }

        // Check 6 rigid-body modes on mechanical steps.
        if kind.has_mechanical() && !nodes.is_empty() {
            let free_modes = detect_unconstrained_rigid_modes(
                &nodes,
                &node_id_to_idx,
                &nsets,
                &node_transform,
                &active_mech_bcs,
            );
            if !free_modes.is_empty() {
                if free_modes.len() > worst_rigid_modes.len() {
                    worst_rigid_modes = free_modes.clone();
                }
                issues.push(InpLintIssue {
                    rule_id: "INP-BC-RIGID-BODY-MODE".into(),
                    severity: InpLintSeverity::Error,
                    line: step.line,
                    message: format!(
                        "*STEP #{step_num} ({}) is under-constrained: {} unconstrained rigid-body mode(s) [{}]",
                        kind.label(),
                        free_modes.len(),
                        free_modes.join(", ")
                    ),
                    suggestion: "constrain all 6 rigid-body modes (e.g. fix a non-collinear surface patch with DOFs 1..3, or apply 3 non-coplanar roller/displacement constraints)".into(),
                });
            }
        }

        // Check floating-temperature nullspace on steady-state thermal steps.
        if kind.has_thermal() {
            let has_dirichlet_temp = active_therm_bcs.iter().any(|row| {
                resolve_target_node_ids(&row.target, &node_id_to_idx, &nsets)
                    .map(|ids| !ids.is_empty())
                    .unwrap_or(false)
            });
            if !has_dirichlet_temp && !step.has_positive_film {
                issues.push(InpLintIssue {
                    rule_id: "INP-BC-UNCONSTRAINED-THERMAL".into(),
                    severity: InpLintSeverity::Error,
                    line: step.line,
                    message: format!(
                        "*STEP #{step_num} ({}) has floating temperature nullspace: neither fixed temperature (*BOUNDARY DOF 11) nor positive convection (*FILM h > 0)",
                        kind.label()
                    ),
                    suggestion: "add a `*BOUNDARY` temperature constraint (DOF 11) or a `*FILM` convective boundary with h > 0".into(),
                });
            }
        }
    }

    // =========================================================================
    // Category 4: Physical Properties, Unit Plausibility & Element Warnings
    // =========================================================================
    let bbox_extent = compute_max_bbox_extent(&nodes);

    for mat in materials.values() {
        if let Some((eline, e_mod, nu)) = mat.elastic {
            if !e_mod.is_finite() || e_mod <= 0.0 {
                issues.push(InpLintIssue {
                    rule_id: "INP-MAT-INVALID-ELASTIC".into(),
                    severity: InpLintSeverity::Error,
                    line: eline,
                    message: format!(
                        "material '{}' has invalid Young's modulus E = {e_mod} (must be > 0)",
                        mat.name
                    ),
                    suggestion: "provide positive Young's modulus in SI Pascals (e.g. 200e9 for steel)".into(),
                });
            }
            if !nu.is_finite() || nu <= -1.0 || nu >= 0.5 {
                issues.push(InpLintIssue {
                    rule_id: "INP-MAT-INVALID-POISSON".into(),
                    severity: InpLintSeverity::Error,
                    line: eline,
                    message: format!(
                        "material '{}' has invalid Poisson's ratio nu = {nu} (must satisfy -1 < nu < 0.5)",
                        mat.name
                    ),
                    suggestion: "use a physically valid isotropic Poisson's ratio (typically 0.25..0.40)".into(),
                });
            } else if nu < 0.0 {
                issues.push(InpLintIssue {
                    rule_id: "INP-MAT-NEGATIVE-POISSON".into(),
                    severity: InpLintSeverity::Warning,
                    line: eline,
                    message: format!(
                        "material '{}' has negative auxetic Poisson's ratio nu = {nu}",
                        mat.name
                    ),
                    suggestion: "verify that auxetic behavior is intentional".into(),
                });
            }

            // Unit mismatch heuristic (SI metres + Pa vs mm + MPa or mixed).
            if e_mod.is_finite() && e_mod > 0.0 && bbox_extent > 0.0 {
                let e_looks_mpa = (1.0e3..=5.0e6).contains(&e_mod);
                let e_looks_si_pa = e_mod >= 5.0e8;
                if e_looks_mpa && bbox_extent >= 5.0 {
                    issues.push(InpLintIssue {
                        rule_id: "INP-UNIT-MISMATCH".into(),
                        severity: InpLintSeverity::Warning,
                        line: eline,
                        message: format!(
                            "material '{}' has E={e_mod:.3e} paired with model extent {bbox_extent:.2} (resembles mm/MPa units rather than Forma SI m/Pa)",
                            mat.name
                        ),
                        suggestion: "verify consistent unit system: Forma-FEA exports SI (m, N, Pa); scale coords by 1e-3 and E by 1e6 if converting from mm/MPa".into(),
                    });
                } else if e_looks_mpa && bbox_extent < 2.0 {
                    issues.push(InpLintIssue {
                        rule_id: "INP-UNIT-MISMATCH".into(),
                        severity: InpLintSeverity::Warning,
                        line: eline,
                        message: format!(
                            "material '{}' has small E={e_mod:.3e} (MPa scale) paired with small extent {bbox_extent:.3} (metre scale): likely mixed mm/m units",
                            mat.name
                        ),
                        suggestion: "convert Young's modulus to SI Pascals (multiply MPa by 1e6)".into(),
                    });
                } else if e_looks_si_pa && bbox_extent >= 50.0 {
                    issues.push(InpLintIssue {
                        rule_id: "INP-UNIT-MISMATCH".into(),
                        severity: InpLintSeverity::Warning,
                        line: eline,
                        message: format!(
                            "material '{}' has SI Pa modulus E={e_mod:.3e} paired with large model extent {bbox_extent:.1} (possible unscaled mm geometry)",
                            mat.name
                        ),
                        suggestion: "confirm geometry coordinates are in SI metres (not unscaled millimetres)".into(),
                    });
                }
            }
        } else if any_mechanical_step {
            issues.push(InpLintIssue {
                rule_id: "INP-MAT-MISSING-ELASTIC".into(),
                severity: InpLintSeverity::Error,
                line: mat.line,
                message: format!("material '{}' is missing *ELASTIC for structural analysis", mat.name),
                suggestion: "add `*ELASTIC` with `E, nu` under `*MATERIAL`".into(),
            });
        }

        if let Some((dline, rho)) = mat.density {
            if !rho.is_finite() || rho <= 0.0 {
                issues.push(InpLintIssue {
                    rule_id: "INP-MAT-INVALID-DENSITY".into(),
                    severity: InpLintSeverity::Error,
                    line: dline,
                    message: format!("material '{}' has invalid *DENSITY = {rho} (must be > 0)", mat.name),
                    suggestion: "provide positive mass density in kg/m^3".into(),
                });
            }
        }

        if let Some((kline, k)) = mat.conductivity {
            if !k.is_finite() || k <= 0.0 {
                issues.push(InpLintIssue {
                    rule_id: "INP-MAT-INVALID-CONDUCTIVITY".into(),
                    severity: InpLintSeverity::Error,
                    line: kline,
                    message: format!(
                        "material '{}' has invalid *CONDUCTIVITY = {k} (must be > 0)",
                        mat.name
                    ),
                    suggestion: "provide positive thermal conductivity in W/(m*K)".into(),
                });
            }
        } else if any_thermal_step {
            issues.push(InpLintIssue {
                rule_id: "INP-MAT-MISSING-CONDUCTIVITY".into(),
                severity: InpLintSeverity::Error,
                line: mat.line,
                message: format!(
                    "material '{}' is missing *CONDUCTIVITY required for *HEAT TRANSFER",
                    mat.name
                ),
                suggestion: "add `*CONDUCTIVITY` with positive k in W/(m*K)".into(),
            });
        }

        if any_thermo_elastic && mat.expansion.is_none() {
            issues.push(InpLintIssue {
                rule_id: "INP-MAT-MISSING-EXPANSION".into(),
                severity: InpLintSeverity::Warning,
                line: mat.line,
                message: format!(
                    "material '{}' has no *EXPANSION card in a thermo-elastic deck (thermal strain will be zero)",
                    mat.name
                ),
                suggestion: "add `*EXPANSION, ZERO=<t_ref>` with thermal expansion coefficient alpha (1/K)".into(),
            });
        }
    }

    if any_mechanical_step && element_types.get("C3D4").copied().unwrap_or(0) > 0 {
        issues.push(InpLintIssue {
            rule_id: "INP-ELEM-C3D4-LOCKING".into(),
            severity: InpLintSeverity::Warning,
            line: 0,
            message: "linear tetrahedral elements (C3D4) exhibit severe shear and volumetric locking under bending".into(),
            suggestion: "switch to quadratic 10-node tetrahedra (`C3D10`) for accurate screening and CalculiX verification".into(),
        });
    }

    issues.sort_by(|a, b| {
        a.severity
            .cmp(&b.severity)
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.rule_id.cmp(&b.rule_id))
    });

    let error_count = issues
        .iter()
        .filter(|i| i.severity == InpLintSeverity::Error)
        .count();
    let warning_count = issues
        .iter()
        .filter(|i| i.severity == InpLintSeverity::Warning)
        .count();

    let summary = InpDeckSummary {
        n_nodes: nodes.len(),
        n_elements: elements.len(),
        element_types,
        n_nsets: nsets.len(),
        n_elsets: elsets.len(),
        n_surfaces: surfaces.len(),
        materials: materials.keys().cloned().collect(),
        n_steps: steps.len(),
        step_kinds: steps
            .iter()
            .map(|s| s.kind.map(StepKind::label).unwrap_or("UNKNOWN").to_string())
            .collect(),
        inverted_elements,
        nonpositive_jacobian_elements,
        unconstrained_rigid_modes: worst_rigid_modes,
    };

    InpLintReport {
        passed: error_count == 0,
        error_count,
        warning_count,
        issues,
        summary,
    }
}

struct ElementTablesMut<'a> {
    elements: &'a mut Vec<ParsedElement>,
    elem_id_to_idx: &'a mut HashMap<usize, usize>,
    element_types: &'a mut BTreeMap<String, usize>,
    elsets: &'a mut BTreeMap<String, BTreeSet<usize>>,
    issues: &'a mut Vec<InpLintIssue>,
}

fn finalize_parsed_element(
    line_no: usize,
    raw_type: &str,
    kind: Option<ElementKind>,
    elset: Option<&str>,
    ids: Vec<usize>,
    tables: &mut ElementTablesMut<'_>,
) {
    if ids.len() < 2 {
        tables.issues.push(InpLintIssue {
            rule_id: "INP-SYNTAX-ELEMENT".into(),
            severity: InpLintSeverity::Error,
            line: line_no,
            message: "incomplete *ELEMENT connectivity line".into(),
            suggestion: "provide `elem_id, n1, n2, ...`".into(),
        });
        return;
    }
    let eid = ids[0];
    if eid == 0 {
        tables.issues.push(InpLintIssue {
            rule_id: "INP-SYNTAX-ELEMENT".into(),
            severity: InpLintSeverity::Error,
            line: line_no,
            message: "element ID 0 is invalid in CalculiX (must be >= 1)".into(),
            suggestion: "use 1-based positive integer element IDs".into(),
        });
        return;
    }
    if tables.elem_id_to_idx.contains_key(&eid) {
        tables.issues.push(InpLintIssue {
            rule_id: "INP-MESH-DUPLICATE-ELEMENT".into(),
            severity: InpLintSeverity::Error,
            line: line_no,
            message: format!("duplicate element ID {eid}"),
            suggestion: "assign every element a unique positive integer ID".into(),
        });
        return;
    }
    let eidx = tables.elements.len();
    tables.elem_id_to_idx.insert(eid, eidx);
    *tables.element_types.entry(raw_type.to_string()).or_insert(0) += 1;
    if let Some(es) = elset {
        tables.elsets.entry(es.to_string()).or_default().insert(eid);
    }
    tables.elements.push(ParsedElement {
        id: eid,
        line: line_no,
        raw_type: raw_type.to_string(),
        kind,
        node_ids: ids[1..].to_vec(),
    });
}

fn parse_keyword_line(line: &str) -> (String, BTreeMap<String, String>) {
    let mut parts = line.split(',');
    let kw = parts
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_uppercase();
    let mut params = BTreeMap::new();
    for part in parts {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((k, v)) = p.split_once('=') {
            params.insert(k.trim().to_ascii_uppercase(), v.trim().to_ascii_uppercase());
        } else {
            params.insert(p.to_ascii_uppercase(), String::new());
        }
    }
    (kw, params)
}

fn map_calculix_element_type(raw_type: &str) -> Option<ElementKind> {
    match raw_type.trim().to_ascii_uppercase().as_str() {
        "C3D10" | "C3D10T" => Some(ElementKind::C3D10),
        "C3D4" => Some(ElementKind::C3D4),
        "C3D8" | "C3D8R" | "C3D8I" => Some(ElementKind::C3D8),
        "C3D20" | "C3D20R" => Some(ElementKind::C3D20),
        _ => None,
    }
}

fn parse_set_data_line(
    trimmed: &str,
    generate: bool,
    line_no: usize,
    target: &mut BTreeSet<usize>,
    issues: &mut Vec<InpLintIssue>,
) {
    let vals: Vec<usize> = trimmed
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<usize>().ok())
        .collect();
    if generate {
        if vals.len() >= 2 {
            let start = vals[0];
            let stop = vals[1];
            let step = vals.get(2).copied().unwrap_or(1).max(1);
            if stop >= start && (stop - start) / step <= 5_000_000 {
                let mut cur = start;
                while cur <= stop {
                    target.insert(cur);
                    match cur.checked_add(step) {
                        Some(next) => cur = next,
                        None => break,
                    }
                }
            }
        } else {
            issues.push(InpLintIssue {
                rule_id: "INP-SYNTAX-SET".into(),
                severity: InpLintSeverity::Error,
                line: line_no,
                message: "GENERATE set line requires `start, stop[, step]`".into(),
                suggestion: "provide at least start and stop integer IDs".into(),
            });
        }
    } else {
        for id in vals {
            target.insert(id);
        }
    }
}

fn parse_boundary_row(
    trimmed: &str,
    line_no: usize,
    issues: &mut Vec<InpLintIssue>,
) -> Option<ParsedBoundaryRow> {
    let cols: Vec<&str> = trimmed
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if cols.len() < 2 {
        issues.push(InpLintIssue {
            rule_id: "INP-SYNTAX-BOUNDARY".into(),
            severity: InpLintSeverity::Error,
            line: line_no,
            message: format!("malformed *BOUNDARY row: '{trimmed}'"),
            suggestion: "use `node_or_nset, first_dof[, last_dof[, value]]`".into(),
        });
        return None;
    }
    let target = cols[0].to_ascii_uppercase();
    let second = cols[1].to_ascii_uppercase();
    let (first_dof, last_dof) = match second.as_str() {
        "ENCASTRE" => (1, 6),
        "PINNED" => (1, 3),
        "XSYMM" => (1, 1),
        "YSYMM" => (2, 2),
        "ZSYMM" => (3, 3),
        _ => {
            let Ok(d1) = second.parse::<usize>() else {
                issues.push(InpLintIssue {
                    rule_id: "INP-SYNTAX-BOUNDARY".into(),
                    severity: InpLintSeverity::Error,
                    line: line_no,
                    message: format!("invalid DOF specifier '{second}' in *BOUNDARY"),
                    suggestion: "use integer DOFs 1..3 (displacement) or 11 (temperature)".into(),
                });
                return None;
            };
            let d2 = if let Some(s2) = cols.get(2) {
                if let Ok(v) = s2.parse::<usize>() {
                    v
                } else {
                    d1
                }
            } else {
                d1
            };
            if let Some(s3) = cols.get(3) {
                match s3.parse::<f64>() {
                    Ok(v) if v.is_finite() => {
                        if d1 <= 11 && d2 >= 11 && v < -273.15 {
                            issues.push(InpLintIssue {
                                rule_id: "INP-BC-INVALID-TEMPERATURE".into(),
                                severity: InpLintSeverity::Warning,
                                line: line_no,
                                message: format!("*BOUNDARY DOF 11 temperature {v} is below absolute zero"),
                                suggestion: "provide temperatures in SI Kelvin (e.g. 293.15 K)".into(),
                            });
                        }
                    }
                    _ => {
                        issues.push(InpLintIssue {
                            rule_id: "INP-SYNTAX-BOUNDARY".into(),
                            severity: InpLintSeverity::Error,
                            line: line_no,
                            message: format!("invalid non-finite *BOUNDARY value '{s3}'"),
                            suggestion: "provide a finite numeric boundary value".into(),
                        });
                    }
                }
            }
            if d2 < d1 {
                issues.push(InpLintIssue {
                    rule_id: "INP-SYNTAX-BOUNDARY".into(),
                    severity: InpLintSeverity::Error,
                    line: line_no,
                    message: format!("*BOUNDARY last_dof ({d2}) < first_dof ({d1})"),
                    suggestion: "ensure first_dof <= last_dof (e.g. `1, 3, 0.0`)".into(),
                });
                return None;
            }
            (d1, d2)
        }
    };
    Some(ParsedBoundaryRow {
        line: line_no,
        target,
        first_dof,
        last_dof,
    })
}

fn validate_node_or_nset_ref(
    target: &str,
    line: usize,
    card: &str,
    node_id_to_idx: &HashMap<usize, usize>,
    nsets: &BTreeMap<String, BTreeSet<usize>>,
    issues: &mut Vec<InpLintIssue>,
) {
    if let Ok(nid) = target.parse::<usize>() {
        if !node_id_to_idx.contains_key(&nid) {
            issues.push(InpLintIssue {
                rule_id: "INP-REF-MISSING-NODE".into(),
                severity: InpLintSeverity::Error,
                line,
                message: format!("{card} references undefined node ID {nid}"),
                suggestion: "ensure node IDs match `*NODE`".into(),
            });
        }
    } else if !nsets.contains_key(target) {
        issues.push(InpLintIssue {
            rule_id: "INP-REF-MISSING-SET".into(),
            severity: InpLintSeverity::Error,
            line,
            message: format!("{card} references undefined NSET '{target}'"),
            suggestion: format!("define `*NSET, NSET={target}` before referencing it"),
        });
    }
}

fn validate_elem_or_elset_ref(
    target: &str,
    line: usize,
    card: &str,
    elem_id_to_idx: &HashMap<usize, usize>,
    elsets: &BTreeMap<String, BTreeSet<usize>>,
    issues: &mut Vec<InpLintIssue>,
) {
    if let Ok(eid) = target.parse::<usize>() {
        if !elem_id_to_idx.contains_key(&eid) {
            issues.push(InpLintIssue {
                rule_id: "INP-REF-MISSING-ELEMENT".into(),
                severity: InpLintSeverity::Error,
                line,
                message: format!("{card} references undefined element ID {eid}"),
                suggestion: "ensure element IDs match `*ELEMENT`".into(),
            });
        }
    } else if !elsets.contains_key(target) {
        issues.push(InpLintIssue {
            rule_id: "INP-REF-MISSING-SET".into(),
            severity: InpLintSeverity::Error,
            line,
            message: format!("{card} references undefined ELSET '{target}'"),
            suggestion: format!("define `*ELSET, ELSET={target}` or `*ELEMENT, ELSET={target}`"),
        });
    }
}

struct DeckRefTables<'a> {
    elements: &'a [ParsedElement],
    elem_id_to_idx: &'a HashMap<usize, usize>,
    elsets: &'a BTreeMap<String, BTreeSet<usize>>,
    surfaces: &'a BTreeMap<String, (bool, Vec<ParsedSurfaceEntry>)>,
}

/// Validate a `*DSLOAD` data line. In CalculiX (`ccx`), `*DSLOAD` ONLY accepts `*SURFACE` names
/// (`<surface_name>, P, <val>`); per-element face pressures (`<elem_id>, P<face>, <val>`) MUST
/// be placed under `*DLOAD`.
fn validate_dsload_entry(
    target: &str,
    label: &str,
    line: usize,
    surfaces: &BTreeMap<String, (bool, Vec<ParsedSurfaceEntry>)>,
    issues: &mut Vec<InpLintIssue>,
) {
    if let Ok(eid) = target.parse::<usize>() {
        issues.push(InpLintIssue {
            rule_id: "INP-LOAD-DSLOAD-ELEMENT-ID".into(),
            severity: InpLintSeverity::Error,
            line,
            message: format!(
                "*DSLOAD requires a *SURFACE name, not element ID {eid} (found `{eid}, {label}`)"
            ),
            suggestion: format!(
                "move per-element face pressure `{eid}, {label}, <val>` under `*DLOAD`, or reference a `*SURFACE` name with label `P` under `*DSLOAD`"
            ),
        });
        return;
    }
    if !surfaces.contains_key(target) {
        issues.push(InpLintIssue {
            rule_id: "INP-REF-MISSING-SET".into(),
            severity: InpLintSeverity::Error,
            line,
            message: format!("*DSLOAD references undefined *SURFACE '{target}'"),
            suggestion: format!("define `*SURFACE, NAME={target}, TYPE=ELEMENT` before using it in `*DSLOAD`"),
        });
        return;
    }
    let bytes = label.as_bytes();
    if bytes.len() >= 2 && bytes[0] == b'P' && label[1..].parse::<usize>().is_ok() {
        issues.push(InpLintIssue {
            rule_id: "INP-LOAD-DSLOAD-FACE-LABEL".into(),
            severity: InpLintSeverity::Error,
            line,
            message: format!(
                "*DSLOAD surface '{target}' uses element-face label '{label}' instead of surface pressure label 'P'"
            ),
            suggestion: "use `<surface_name>, P, <val>` under `*DSLOAD`, or `<elem_id>, P<face>, <val>` under `*DLOAD`".into(),
        });
    }
}

fn validate_surface_or_elem_load(
    target: &str,
    label: &str,
    line: usize,
    card: &str,
    refs: &DeckRefTables<'_>,
    issues: &mut Vec<InpLintIssue>,
) {
    if let Ok(eid) = target.parse::<usize>() {
        let Some(&eidx) = refs.elem_id_to_idx.get(&eid) else {
            issues.push(InpLintIssue {
                rule_id: "INP-REF-MISSING-ELEMENT".into(),
                severity: InpLintSeverity::Error,
                line,
                message: format!("{card} references undefined element ID {eid}"),
                suggestion: "ensure element IDs match `*ELEMENT`".into(),
            });
            return;
        };
        validate_face_label(
            label,
            refs.elements[eidx].kind,
            line,
            &format!("{card} element {eid}"),
            issues,
        );
    } else if !refs.surfaces.contains_key(target) && !refs.elsets.contains_key(target) {
        issues.push(InpLintIssue {
            rule_id: "INP-REF-MISSING-SET".into(),
            severity: InpLintSeverity::Error,
            line,
            message: format!("{card} references undefined surface/ELSET '{target}'"),
            suggestion: format!("define `*SURFACE, NAME={target}, TYPE=ELEMENT`"),
        });
    }
}

fn validate_face_label(
    label: &str,
    kind: Option<ElementKind>,
    line: usize,
    context: &str,
    issues: &mut Vec<InpLintIssue>,
) {
    let Some(ekind) = kind else {
        return;
    };
    let max_face: usize = if ekind.is_tet() { 4 } else { 6 };
    // Match S<k>, P<k>, F<k> where <k> is an integer face index.
    let bytes = label.as_bytes();
    if bytes.len() >= 2 && matches!(bytes[0], b'S' | b'P' | b'F') {
        if let Ok(face_num) = label[1..].parse::<usize>() {
            if face_num == 0 || face_num > max_face {
                issues.push(InpLintIssue {
                    rule_id: "INP-REF-INVALID-FACE".into(),
                    severity: InpLintSeverity::Error,
                    line,
                    message: format!(
                        "{context} uses invalid face identifier '{label}' for {} (valid: 1..={max_face})",
                        ekind.calculix_type()
                    ),
                    suggestion: format!(
                        "use face IDs {}1..={}{max_face} for {}",
                        label.chars().next().unwrap_or('S'),
                        label.chars().next().unwrap_or('S'),
                        ekind.calculix_type()
                    ),
                });
            }
        }
    }
}

fn is_fortran_load_label(label: &str) -> bool {
    let up = label.trim().to_ascii_uppercase();
    up == "USER"
        || up == "PNEW"
        || up == "DLOAD"
        || up == "DFLUX"
        || up.ends_with("NU")
        || up.starts_with("U") && up.len() <= 2
}

fn emit_fortran_warning(line: usize, what: &str, issues: &mut Vec<InpLintIssue>) {
    issues.push(InpLintIssue {
        rule_id: "INP-FORTRAN-SUBROUTINE".into(),
        severity: InpLintSeverity::Warning,
        line,
        message: format!(
            "{what} invokes a CalculiX Fortran user subroutine (requires custom `gfortran` rebuild of `ccx`)"
        ),
        suggestion: "discretize spatial loads into static per-element `*DLOAD`/`*DFLUX`/`*FILM`, uniform `*DSLOAD`, or consistent nodal `*CLOAD` cards".into(),
    });
}

fn resolve_target_node_ids(
    target: &str,
    node_id_to_idx: &HashMap<usize, usize>,
    nsets: &BTreeMap<String, BTreeSet<usize>>,
) -> Option<Vec<usize>> {
    if let Ok(nid) = target.parse::<usize>() {
        if node_id_to_idx.contains_key(&nid) {
            return Some(vec![nid]);
        }
        return None;
    }
    nsets.get(target).map(|s| s.iter().copied().collect())
}

fn compute_max_bbox_extent(nodes: &[[f64; 3]]) -> f64 {
    if nodes.is_empty() {
        return 0.0;
    }
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for p in nodes {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
    }
    (bmax[0] - bmin[0])
        .max(bmax[1] - bmin[1])
        .max(bmax[2] - bmin[2])
}

/// Detect unconstrained 3D rigid-body modes (`Tx, Ty, Tz, Rx, Ry, Rz`) by assembling the exact
/// 6×6 symmetric constraint Gram matrix and computing its eigenvalues via Jacobi eigendecomposition.
fn detect_unconstrained_rigid_modes(
    nodes: &[[f64; 3]],
    node_id_to_idx: &HashMap<usize, usize>,
    nsets: &BTreeMap<String, BTreeSet<usize>>,
    node_transform: &HashMap<usize, [[f64; 3]; 3]>,
    mech_bcs: &[ParsedBoundaryRow],
) -> Vec<String> {
    if nodes.is_empty() {
        return Vec::new();
    }

    let mut centroid = [0.0_f64; 3];
    for p in nodes {
        centroid[0] += p[0];
        centroid[1] += p[1];
        centroid[2] += p[2];
    }
    let inv_n = 1.0 / (nodes.len() as f64);
    centroid = scale3(centroid, inv_n);
    let char_len = compute_max_bbox_extent(nodes).max(1e-12);

    // Deduplicate `(node_id, local_dof_0based)` constraints before building Gram matrix.
    let mut constrained_dofs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for row in mech_bcs {
        let Some(node_ids) = resolve_target_node_ids(&row.target, node_id_to_idx, nsets) else {
            continue;
        };
        let lo = row.first_dof.max(1);
        let hi = row.last_dof.min(3);
        if lo > hi {
            continue;
        }
        for nid in node_ids {
            for dof in lo..=hi {
                constrained_dofs.insert((nid, dof - 1));
            }
        }
    }

    if constrained_dofs.is_empty() {
        return vec![
            "Tx".into(),
            "Ty".into(),
            "Tz".into(),
            "Rx".into(),
            "Ry".into(),
            "Rz".into(),
        ];
    }

    let mut gram = [[0.0_f64; 6]; 6];
    let global_axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for (nid, dof_idx) in constrained_dofs {
        let Some(&dense_idx) = node_id_to_idx.get(&nid) else {
            continue;
        };
        let d = match node_transform.get(&nid) {
            Some(basis) => basis[dof_idx],
            None => global_axes[dof_idx],
        };
        let dx = scale3(sub3(nodes[dense_idx], centroid), 1.0 / char_len);
        let m = cross3(dx, d);
        let r = [d[0], d[1], d[2], m[0], m[1], m[2]];
        for a in 0..6 {
            for b in 0..6 {
                gram[a][b] += r[a] * r[b];
            }
        }
    }

    let trace: f64 = (0..6).map(|i| gram[i][i]).sum();
    if trace <= 1e-30 {
        return vec![
            "Tx".into(),
            "Ty".into(),
            "Tz".into(),
            "Rx".into(),
            "Ry".into(),
            "Rz".into(),
        ];
    }
    for row in &mut gram {
        for cell in row.iter_mut() {
            *cell /= trace;
        }
    }

    let (eigvals, eigvecs) = jacobi_eigen_6x6(gram);
    let tol = 1e-9;
    let mut modes = Vec::new();
    for (idx, &lam) in eigvals.iter().enumerate() {
        if lam <= tol {
            let v = [
                eigvecs[0][idx],
                eigvecs[1][idx],
                eigvecs[2][idx],
                eigvecs[3][idx],
                eigvecs[4][idx],
                eigvecs[5][idx],
            ];
            modes.push(classify_rigid_mode(v));
        }
    }
    modes.sort();
    modes
}

fn classify_rigid_mode(v: [f64; 6]) -> String {
    let r_norm2 = v[3] * v[3] + v[4] * v[4] + v[5] * v[5];
    if r_norm2 > 1e-6 {
        let axes = ["Rx", "Ry", "Rz"];
        let mut best = 0;
        for k in 1..3 {
            if v[3 + k].abs() > v[3 + best].abs() {
                best = k;
            }
        }
        axes[best].to_string()
    } else {
        let axes = ["Tx", "Ty", "Tz"];
        let mut best = 0;
        for k in 1..3 {
            if v[k].abs() > v[best].abs() {
                best = k;
            }
        }
        axes[best].to_string()
    }
}

/// Classical Jacobi eigendecomposition of a 6×6 symmetric matrix.
/// Returns `(eigenvalues, eigenvectors_columns)` where column `j` is eigenvector `j`.
fn jacobi_eigen_6x6(mut a: [[f64; 6]; 6]) -> ([f64; 6], [[f64; 6]; 6]) {
    let mut v = [[0.0_f64; 6]; 6];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _ in 0..80 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0_f64;
        for (i, row) in a.iter().enumerate() {
            for (j, &val) in row.iter().enumerate().skip(i + 1) {
                if val.abs() > max_off {
                    max_off = val.abs();
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        let mut row_p = a[p];
        let mut row_q = a[q];
        for (k, row) in a.iter_mut().enumerate() {
            if k != p && k != q {
                let akp = row[p];
                let akq = row[q];
                let np = c * akp - s * akq;
                let nq = s * akp + c * akq;
                row[p] = np;
                row[q] = nq;
                row_p[k] = np;
                row_q[k] = nq;
            }
        }
        a[p] = row_p;
        a[q] = row_q;
        for row in &mut v {
            let vkp = row[p];
            let vkq = row[q];
            row[p] = c * vkp - s * vkq;
            row[q] = s * vkp + c * vkq;
        }
    }

    let mut evals = [0.0_f64; 6];
    for (i, ev) in evals.iter_mut().enumerate() {
        *ev = a[i][i];
    }
    (evals, v)
}
