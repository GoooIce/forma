//! ANSYS Fluent legacy ASCII `.msh` serializer, round-trip structural parser/validator,
//! and complete headless bundle exporter (`.msh`, `.stl`, dual MPI C UDFs, `.jou`).

use crate::case_spec::{BoundaryPatchSpec, CaseSpec, HookField, PatchKind};
use crate::error::{CfdError, Result};
use crate::patches::BoundGeometry;
use crate::physics_hook::{CompiledHookSet, HookVariant};
use crate::udf_codegen::{emit_fluent_udf_pair, FluentUdfPair, FluentUdfSymbol};
use crate::udf_lint::{lint_fluent_udf, UdfLintReport};
use crate::volume_mesh::VolumeMesh;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Summary of a single cell or face zone parsed from an ANSYS Fluent `.msh` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FluentZoneSummary {
    pub zone_id: usize,
    pub zone_type: String,
    pub name: String,
    pub bc_type: Option<u32>,
    pub first_index: usize,
    pub last_index: usize,
    pub count: usize,
}

/// Structural summary returned by [`validate_fluent_msh`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FluentMshSummary {
    pub dimension: usize,
    pub n_points: usize,
    pub n_cells: usize,
    pub n_faces: usize,
    pub n_internal_faces: usize,
    pub n_boundary_faces: usize,
    pub cell_zones: Vec<FluentZoneSummary>,
    pub face_zones: Vec<FluentZoneSummary>,
    pub named_zones: BTreeMap<usize, (String, String)>,
}

/// Complete headless ANSYS Fluent export bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FluentBundle {
    pub case_name: String,
    pub active_variant: HookVariant,
    pub msh_filename: String,
    pub msh_content: String,
    pub msh_summary: FluentMshSummary,
    pub stl_filename: String,
    pub stl_bytes: Vec<u8>,
    pub journal_filename: String,
    pub journal_content: String,
    pub udf_pair: FluentUdfPair,
    pub active_udf_filename: String,
    pub active_udf_symbols: Vec<FluentUdfSymbol>,
    pub baseline_udf_lint: UdfLintReport,
    pub variant_udf_lint: Option<UdfLintReport>,
}

impl FluentBundle {
    /// Persist `.msh`, multi-solid `.stl`, MPI C UDF(s), and `.jou` into `dir`.
    pub fn write_to_dir(&self, dir: &Path) -> Result<Vec<PathBuf>> {
        std::fs::create_dir_all(dir)?;
        let mut written = Vec::with_capacity(5);

        let msh_path = dir.join(&self.msh_filename);
        std::fs::write(&msh_path, self.msh_content.as_bytes())?;
        written.push(msh_path);

        let stl_path = dir.join(&self.stl_filename);
        std::fs::write(&stl_path, &self.stl_bytes)?;
        written.push(stl_path);

        let jou_path = dir.join(&self.journal_filename);
        std::fs::write(&jou_path, self.journal_content.as_bytes())?;
        written.push(jou_path);

        let base_udf_path = dir.join(&self.udf_pair.baseline.filename);
        std::fs::write(&base_udf_path, self.udf_pair.baseline.source.as_bytes())?;
        written.push(base_udf_path);

        if let Some(ref var_udf) = self.udf_pair.variant {
            let var_udf_path = dir.join(&var_udf.filename);
            std::fs::write(&var_udf_path, var_udf.source.as_bytes())?;
            written.push(var_udf_path);
        }

        Ok(written)
    }
}

/// Serialize a canonical `VolumeMesh` to legacy ASCII ANSYS Fluent `.msh` format.
pub fn export_fluent_msh_string(mesh: &VolumeMesh) -> Result<String> {
    export_fluent_msh_internal(mesh, None)
}

/// Serialize a canonical `VolumeMesh` to legacy ASCII ANSYS Fluent `.msh` format,
/// using `spec` to distinguish `pressure-inlet` vs `velocity-inlet` zones.
pub fn export_fluent_msh_string_with_spec(mesh: &VolumeMesh, spec: &CaseSpec) -> Result<String> {
    export_fluent_msh_internal(mesh, Some(spec))
}

/// Map a `Boundary Patch` kind and optional declarative spec to ANSYS Fluent's
/// `(bc_type_id, zone_type_name)`, consistently distinguishing `pressure-inlet` vs `velocity-inlet`.
pub(crate) fn fluent_bc_for_patch_spec(
    kind: PatchKind,
    pspec: Option<&BoundaryPatchSpec>,
    has_velocity_hook: bool,
) -> (u32, &'static str) {
    match kind {
        PatchKind::Wall => (3, "wall"),
        PatchKind::Outlet => (5, "pressure-outlet"),
        PatchKind::Symmetry => (7, "symmetry"),
        PatchKind::Inlet => {
            let is_pressure_inlet = pspec.is_some_and(|p| {
                p.kind == PatchKind::Inlet
                    && p.pressure.is_some()
                    && p.velocity.is_none()
                    && p.velocity_magnitude.is_none()
                    && !has_velocity_hook
            });
            if is_pressure_inlet {
                (4, "pressure-inlet")
            } else {
                (10, "velocity-inlet")
            }
        }
    }
}

fn patch_has_velocity_hook(name: &str, spec: &CaseSpec) -> bool {
    spec.hooks.iter().any(|h| {
        h.patch.as_deref() == Some(name)
            && matches!(
                h.field,
                HookField::Velocity
                    | HookField::VelocityX
                    | HookField::VelocityY
                    | HookField::VelocityZ
            )
    })
}

fn fluent_bc_for_patch(
    name: &str,
    kind: PatchKind,
    spec: Option<&CaseSpec>,
) -> (u32, &'static str) {
    let pspec = spec.and_then(|cs| cs.patches.iter().find(|p| p.name == name));
    let has_vel_hook = spec.is_some_and(|cs| patch_has_velocity_hook(name, cs));
    fluent_bc_for_patch_spec(kind, pspec, has_vel_hook)
}

fn is_pressure_inlet_patch(name: &str, spec: &CaseSpec) -> bool {
    fluent_bc_for_patch(name, PatchKind::Inlet, Some(spec)).0 == 4
}

fn classify_face_zone_type(faces: &[Vec<usize>]) -> u32 {
    if faces.is_empty() {
        return 0;
    }
    let first_len = faces[0].len();
    let uniform = faces.iter().all(|f| f.len() == first_len);
    if uniform && first_len == 3 {
        3
    } else if uniform && first_len == 4 {
        4
    } else if faces.iter().all(|f| f.len() > 4) {
        5
    } else {
        0
    }
}

fn export_fluent_msh_internal(mesh: &VolumeMesh, spec: Option<&CaseSpec>) -> Result<String> {
    mesh.validate()?;

    let n_points = mesh.points.len();
    let n_cells = mesh.n_cells;
    let n_faces = mesh.faces.len();
    let n_internal = mesh.n_internal_faces();

    let mut out = String::with_capacity(n_points * 48 + n_faces * 28 + 1024);

    // Header comment & 3D dimension.
    let _ = writeln!(
        out,
        "(0 \"forma-cfd legacy ASCII ANSYS Fluent mesh (SI metres)\")"
    );
    let _ = writeln!(out, "(2 3)");
    let _ = writeln!(out);

    // Nodes: declaration (zone 0) + coordinates (zone 1).
    let _ = writeln!(out, "(0 \"Nodes\")");
    let _ = writeln!(out, "(10 (0 1 {n_points:x} 0 3))");
    let _ = writeln!(out, "(10 (1 1 {n_points:x} 1 3)(");
    for pt in &mesh.points {
        let _ = writeln!(out, "{:.12e} {:.12e} {:.12e}", pt[0], pt[1], pt[2]);
    }
    let _ = writeln!(out, "))");
    let _ = writeln!(out);

    // Cells: declaration (zone 0) + fluid cell zone (zone 2).
    let _ = writeln!(out, "(0 \"Cells\")");
    let _ = writeln!(out, "(12 (0 1 {n_cells:x} 0))");
    let first_kind = mesh.cell_kinds[0];
    let homogeneous_cells = mesh.cell_kinds.iter().all(|&k| k == first_kind);
    if homogeneous_cells {
        let elem_type = first_kind.fluent_cell_type();
        let _ = writeln!(out, "(12 (2 1 {n_cells:x} 1 {elem_type:x}))");
    } else {
        let _ = writeln!(out, "(12 (2 1 {n_cells:x} 1 0)(");
        for (idx, kind) in mesh.cell_kinds.iter().enumerate() {
            if idx > 0 {
                if idx % 16 == 0 {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            let _ = write!(out, "{:x}", kind.fluent_cell_type());
        }
        let _ = writeln!(out);
        let _ = writeln!(out, "))");
    }
    let _ = writeln!(out);

    // Faces: declaration (zone 0) + interior zone (zone 3 if present) + boundary patch zones (4..).
    let _ = writeln!(out, "(0 \"Faces\")");
    let _ = writeln!(out, "(13 (0 1 {n_faces:x} 0))");

    let mut named_zones: Vec<(usize, &'static str, String)> = Vec::new();
    named_zones.push((2, "fluid", "fluid".to_string()));

    if n_internal > 0 {
        let face_type = classify_face_zone_type(&mesh.faces[0..n_internal]);
        let include_nv = face_type == 0 || face_type == 5;
        let _ = writeln!(out, "(13 (3 1 {n_internal:x} 2 {face_type:x})(");
        for fi in 0..n_internal {
            write_face_record(
                &mut out,
                &mesh.faces[fi],
                mesh.owner[fi] + 1,
                mesh.neighbour[fi] + 1,
                include_nv,
            );
        }
        let _ = writeln!(out, "))");
        named_zones.push((3, "interior", "interior".to_string()));
    }

    let mut next_zone_id = 4usize;
    for patch in &mesh.patches {
        if patch.n_faces == 0 {
            continue;
        }
        let zone_id = next_zone_id;
        next_zone_id += 1;

        let start0 = patch.start_face;
        let end0 = patch.start_face + patch.n_faces;
        let first1 = start0 + 1;
        let last1 = end0;
        let (bc_type, bc_name) = fluent_bc_for_patch(&patch.name, patch.kind, spec);
        let face_type = classify_face_zone_type(&mesh.faces[start0..end0]);
        let include_nv = face_type == 0 || face_type == 5;

        let _ = writeln!(
            out,
            "(13 ({zone_id:x} {first1:x} {last1:x} {bc_type:x} {face_type:x})("
        );
        for fi in start0..end0 {
            write_face_record(&mut out, &mesh.faces[fi], mesh.owner[fi] + 1, 0, include_nv);
        }
        let _ = writeln!(out, "))");
        named_zones.push((zone_id, bc_name, patch.name.clone()));
    }
    let _ = writeln!(out);

    // Zone specifications (45 (<decimal-zone-id> <type> <name>)()).
    let _ = writeln!(out, "(0 \"Zones\")");
    for (zone_id, ztype, zname) in &named_zones {
        let _ = writeln!(out, "(45 ({zone_id} {ztype} {zname})())");
    }

    Ok(out)
}

fn write_face_record(out: &mut String, verts: &[usize], c0: usize, c1: usize, include_nv: bool) {
    let mut need_space = false;
    if include_nv {
        let _ = write!(out, "{:x}", verts.len());
        need_space = true;
    }
    for &vi in verts {
        if need_space {
            out.push(' ');
        }
        let _ = write!(out, "{:x}", vi + 1);
        need_space = true;
    }
    let _ = writeln!(out, " {c0:x} {c1:x}");
}

// ============================================================================
// Pure-Rust Legacy ASCII Fluent `.msh` Structural Parser / Validator
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MshTok<'a> {
    LParen,
    RParen,
    Str(&'a str),
    Atom(&'a str),
}

struct MshLexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> MshLexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'\n' {
                self.line += 1;
                self.pos += 1;
            } else if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn next_tok(&mut self) -> Result<Option<(MshTok<'a>, usize)>> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Ok(None);
        }
        let line = self.line;
        let b = self.bytes[self.pos];
        if b == b'(' {
            self.pos += 1;
            return Ok(Some((MshTok::LParen, line)));
        }
        if b == b')' {
            self.pos += 1;
            return Ok(Some((MshTok::RParen, line)));
        }
        if b == b'"' {
            self.pos += 1;
            let start = self.pos;
            while self.pos < self.bytes.len() {
                let c = self.bytes[self.pos];
                if c == b'\\' && self.pos + 1 < self.bytes.len() {
                    if self.bytes[self.pos + 1] == b'\n' {
                        self.line += 1;
                    }
                    self.pos += 2;
                    continue;
                }
                if c == b'"' {
                    let s = &self.src[start..self.pos];
                    self.pos += 1;
                    return Ok(Some((MshTok::Str(s), line)));
                }
                if c == b'\n' {
                    self.line += 1;
                }
                self.pos += 1;
            }
            return Err(CfdError::Export(format!(
                "Fluent .msh: unterminated string literal starting at line {line}"
            )));
        }
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let c = self.bytes[self.pos];
            if c.is_ascii_whitespace() || c == b'(' || c == b')' || c == b'"' {
                break;
            }
            self.pos += 1;
        }
        Ok(Some((MshTok::Atom(&self.src[start..self.pos]), line)))
    }

    fn expect_lparen(&mut self, ctx: &str) -> Result<usize> {
        match self.next_tok()? {
            Some((MshTok::LParen, line)) => Ok(line),
            Some((other, line)) => Err(CfdError::Export(format!(
                "Fluent .msh line {line}: expected '(' for {ctx}, got {other:?}"
            ))),
            None => Err(CfdError::Export(format!(
                "Fluent .msh: unexpected EOF expecting '(' for {ctx}"
            ))),
        }
    }

    fn expect_rparen(&mut self, ctx: &str) -> Result<usize> {
        match self.next_tok()? {
            Some((MshTok::RParen, line)) => Ok(line),
            Some((other, line)) => Err(CfdError::Export(format!(
                "Fluent .msh line {line}: expected ')' closing {ctx}, got {other:?}"
            ))),
            None => Err(CfdError::Export(format!(
                "Fluent .msh: unexpected EOF expecting ')' closing {ctx}"
            ))),
        }
    }

    fn expect_atom(&mut self, ctx: &str) -> Result<(&'a str, usize)> {
        match self.next_tok()? {
            Some((MshTok::Atom(a), line)) => Ok((a, line)),
            Some((other, line)) => Err(CfdError::Export(format!(
                "Fluent .msh line {line}: expected atom for {ctx}, got {other:?}"
            ))),
            None => Err(CfdError::Export(format!(
                "Fluent .msh: unexpected EOF expecting {ctx}"
            ))),
        }
    }

    /// Skip tokens until the matching `)` at the current open list depth.
    fn skip_rest_of_list(&mut self, ctx: &str) -> Result<()> {
        let mut depth = 1usize;
        while depth > 0 {
            match self.next_tok()? {
                Some((MshTok::LParen, _)) => depth += 1,
                Some((MshTok::RParen, _)) => depth -= 1,
                Some((MshTok::Atom(_) | MshTok::Str(_), _)) => {}
                None => {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh: unclosed '(' inside {ctx}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Parse a flat `(a0 a1 ...)` header list of hex `usize` integers.
    fn parse_hex_header(&mut self, ctx: &str) -> Result<Vec<usize>> {
        self.expect_lparen(ctx)?;
        let mut vals = Vec::new();
        loop {
            match self.next_tok()? {
                Some((MshTok::RParen, _)) => break,
                Some((MshTok::Atom(a), line)) => {
                    let v = usize::from_str_radix(a, 16).map_err(|_| {
                        CfdError::Export(format!(
                            "Fluent .msh line {line}: invalid hex integer '{a}' in {ctx}"
                        ))
                    })?;
                    vals.push(v);
                }
                Some((other, line)) => {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh line {line}: unexpected token {other:?} in {ctx}"
                    )));
                }
                None => {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh: unexpected EOF inside {ctx}"
                    )));
                }
            }
        }
        Ok(vals)
    }
}

fn parse_hex_usize(atom: &str, line: usize, ctx: &str) -> Result<usize> {
    usize::from_str_radix(atom, 16).map_err(|_| {
        CfdError::Export(format!(
            "Fluent .msh line {line}: invalid hex integer '{atom}' in {ctx}"
        ))
    })
}

fn expected_zone_type_for_bc(bc_type: u32) -> Option<&'static str> {
    match bc_type {
        2 => Some("interior"),
        3 => Some("wall"),
        4 => Some("pressure-inlet"),
        5 => Some("pressure-outlet"),
        7 => Some("symmetry"),
        10 => Some("velocity-inlet"),
        _ => None,
    }
}

fn check_contiguous_coverage(
    ranges: &[(usize, usize)],
    expected_total: usize,
    label: &str,
) -> Result<()> {
    if expected_total == 0 {
        return Err(CfdError::Export(format!(
            "Fluent .msh: declared {label} count is 0"
        )));
    }
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    let mut cursor = 1usize;
    for &(first, last) in &sorted {
        if first == 0 || last < first {
            return Err(CfdError::Export(format!(
                "Fluent .msh: invalid {label} range {first}..={last}"
            )));
        }
        if first != cursor {
            return Err(CfdError::Export(format!(
                "Fluent .msh: {label} ranges have gap or overlap at index {cursor} (got {first}..={last})"
            )));
        }
        cursor = last + 1;
    }
    if cursor != expected_total + 1 {
        return Err(CfdError::Export(format!(
            "Fluent .msh: {label} zones cover 1..={}, expected 1..={expected_total}",
            cursor - 1
        )));
    }
    Ok(())
}

/// Parse and structurally validate a legacy ASCII ANSYS Fluent `.msh` file.
pub fn validate_fluent_msh(msh: &str) -> Result<FluentMshSummary> {
    let mut lex = MshLexer::new(msh);

    let mut dimension: Option<usize> = None;
    let mut declared_points: Option<usize> = None;
    let mut declared_cells: Option<usize> = None;
    let mut declared_faces: Option<usize> = None;

    let mut node_ranges: Vec<(usize, usize)> = Vec::new();
    let mut cell_ranges: Vec<(usize, usize)> = Vec::new();
    let mut face_ranges: Vec<(usize, usize)> = Vec::new();

    let mut cell_zones: Vec<FluentZoneSummary> = Vec::new();
    let mut face_zones: Vec<FluentZoneSummary> = Vec::new();
    let mut named_zones: BTreeMap<usize, (String, String)> = BTreeMap::new();
    let mut seen_topo_zone_ids: BTreeSet<usize> = BTreeSet::new();

    let mut n_internal_faces = 0usize;
    let mut n_boundary_faces = 0usize;
    let mut cell_face_counts: Vec<usize> = Vec::new();

    while let Some((tok, line)) = lex.next_tok()? {
        if tok != MshTok::LParen {
            return Err(CfdError::Export(format!(
                "Fluent .msh line {line}: expected top-level '(' section, got {tok:?}"
            )));
        }
        let (sec_atom, sec_line) = lex.expect_atom("section index")?;
        let sec_id: usize = sec_atom.parse().map_err(|_| {
            CfdError::Export(format!(
                "Fluent .msh line {sec_line}: invalid section index '{sec_atom}'"
            ))
        })?;

        match sec_id {
            0 => {
                // Comment section: (0 "...")
                lex.skip_rest_of_list("comment section (0)")?;
            }
            2 => {
                // Dimension section: (2 3)
                let (dim_atom, dline) = lex.expect_atom("dimension")?;
                let dim: usize = dim_atom.parse().map_err(|_| {
                    CfdError::Export(format!(
                        "Fluent .msh line {dline}: invalid dimension '{dim_atom}'"
                    ))
                })?;
                if dim != 3 {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh line {dline}: expected 3D dimension (2 3), got {dim}"
                    )));
                }
                dimension = Some(dim);
                lex.expect_rparen("dimension section (2)")?;
            }
            10 => {
                // Nodes section
                let hdr = lex.parse_hex_header("node section (10) header")?;
                if hdr.len() < 4 || hdr.len() > 5 {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh line {sec_line}: node header must have 4 or 5 elements, got {}",
                        hdr.len()
                    )));
                }
                let zone_id = hdr[0];
                let first = hdr[1];
                let last = hdr[2];
                let nd = if hdr.len() == 5 { hdr[4] } else { 3 };
                if nd != 3 {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh line {sec_line}: node section ND must be 3, got {nd}"
                    )));
                }
                if first == 0 || last < first {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh line {sec_line}: invalid node range {first}..={last}"
                    )));
                }
                if zone_id == 0 {
                    if first != 1 {
                        return Err(CfdError::Export(format!(
                            "Fluent .msh line {sec_line}: node declaration first index must be 1, got {first}"
                        )));
                    }
                    declared_points = Some(last);
                    lex.expect_rparen("node declaration (10)")?;
                } else {
                    let count = last - first + 1;
                    lex.expect_lparen("node coordinate body")?;
                    for idx in 0..count {
                        for comp in 0..nd {
                            let (a, cline) = lex.expect_atom("node coordinate")?;
                            let val: f64 = a.parse().map_err(|_| {
                                CfdError::Export(format!(
                                    "Fluent .msh line {cline}: invalid coordinate '{a}' at node {}",
                                    first + idx
                                ))
                            })?;
                            if !val.is_finite() {
                                return Err(CfdError::Export(format!(
                                    "Fluent .msh line {cline}: non-finite coordinate at node {} comp {comp}",
                                    first + idx
                                )));
                            }
                        }
                    }
                    lex.expect_rparen("node coordinate body")?;
                    lex.expect_rparen("node section (10)")?;
                    node_ranges.push((first, last));
                }
            }
            12 => {
                // Cells section
                let hdr = lex.parse_hex_header("cell section (12) header")?;
                if hdr.len() < 4 || hdr.len() > 5 {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh line {sec_line}: cell header must have 4 or 5 elements, got {}",
                        hdr.len()
                    )));
                }
                let zone_id = hdr[0];
                let first = hdr[1];
                let last = hdr[2];
                if first == 0 || last < first {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh line {sec_line}: invalid cell range {first}..={last}"
                    )));
                }
                if zone_id == 0 {
                    if first != 1 {
                        return Err(CfdError::Export(format!(
                            "Fluent .msh line {sec_line}: cell declaration first index must be 1, got {first}"
                        )));
                    }
                    declared_cells = Some(last);
                    cell_face_counts = vec![0usize; last];
                    lex.expect_rparen("cell declaration (12)")?;
                } else {
                    if !seen_topo_zone_ids.insert(zone_id) {
                        return Err(CfdError::Export(format!(
                            "Fluent .msh line {sec_line}: duplicate topology zone id {zone_id}"
                        )));
                    }
                    let count = last - first + 1;
                    let elem_type = if hdr.len() == 5 { hdr[4] } else { 0 };
                    if elem_type == 0 {
                        // Mixed cell element-type list
                        lex.expect_lparen("mixed cell element-type body")?;
                        for i in 0..count {
                            let (a, eline) = lex.expect_atom("cell element type")?;
                            let et = parse_hex_usize(a, eline, "cell element type")?;
                            if !(1..=7).contains(&et) {
                                return Err(CfdError::Export(format!(
                                    "Fluent .msh line {eline}: invalid mixed cell element type {et} at cell {}",
                                    first + i
                                )));
                            }
                        }
                        lex.expect_rparen("mixed cell element-type body")?;
                        lex.expect_rparen("cell section (12)")?;
                    } else {
                        if !(1..=7).contains(&elem_type) {
                            return Err(CfdError::Export(format!(
                                "Fluent .msh line {sec_line}: invalid cell element type {elem_type}"
                            )));
                        }
                        lex.expect_rparen("cell section (12)")?;
                    }
                    cell_ranges.push((first, last));
                    cell_zones.push(FluentZoneSummary {
                        zone_id,
                        zone_type: String::new(),
                        name: String::new(),
                        bc_type: None,
                        first_index: first,
                        last_index: last,
                        count,
                    });
                }
            }
            13 => {
                // Faces section
                let hdr = lex.parse_hex_header("face section (13) header")?;
                if hdr.len() < 4 || hdr.len() > 5 {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh line {sec_line}: face header must have 4 or 5 elements, got {}",
                        hdr.len()
                    )));
                }
                let zone_id = hdr[0];
                let first = hdr[1];
                let last = hdr[2];
                let bc_type = hdr[3] as u32;
                if first == 0 || last < first {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh line {sec_line}: invalid face range {first}..={last}"
                    )));
                }
                if zone_id == 0 {
                    if first != 1 {
                        return Err(CfdError::Export(format!(
                            "Fluent .msh line {sec_line}: face declaration first index must be 1, got {first}"
                        )));
                    }
                    declared_faces = Some(last);
                    lex.expect_rparen("face declaration (13)")?;
                } else {
                    if !seen_topo_zone_ids.insert(zone_id) {
                        return Err(CfdError::Export(format!(
                            "Fluent .msh line {sec_line}: duplicate topology zone id {zone_id}"
                        )));
                    }
                    let n_pts = declared_points.ok_or_else(|| {
                        CfdError::Export(
                            "Fluent .msh: face section (13) appeared before node declaration (10)"
                                .into(),
                        )
                    })?;
                    let n_cls = declared_cells.ok_or_else(|| {
                        CfdError::Export(
                            "Fluent .msh: face section (13) appeared before cell declaration (12)"
                                .into(),
                        )
                    })?;
                    let face_type = if hdr.len() == 5 { hdr[4] } else { 0 };
                    let count = last - first + 1;

                    lex.expect_lparen("face connectivity body")?;
                    let mut seen_verts = Vec::with_capacity(8);
                    for i in 0..count {
                        let face_no = first + i;
                        let nv = match face_type {
                            3 => 3usize,
                            4 => 4usize,
                            0 | 5 => {
                                let (a, fline) = lex.expect_atom("face vertex count")?;
                                let k = parse_hex_usize(a, fline, "face vertex count")?;
                                if k < 3 {
                                    return Err(CfdError::Export(format!(
                                        "Fluent .msh line {fline}: face {face_no} has fewer than 3 vertices ({k})"
                                    )));
                                }
                                k
                            }
                            other => {
                                return Err(CfdError::Export(format!(
                                    "Fluent .msh line {sec_line}: unsupported face type {other}"
                                )));
                            }
                        };

                        seen_verts.clear();
                        for _ in 0..nv {
                            let (a, fline) = lex.expect_atom("face vertex index")?;
                            let vi = parse_hex_usize(a, fline, "face vertex index")?;
                            if vi == 0 || vi > n_pts {
                                return Err(CfdError::Export(format!(
                                    "Fluent .msh line {fline}: face {face_no} vertex index {vi} out of bounds (1..={n_pts})"
                                )));
                            }
                            if seen_verts.contains(&vi) {
                                return Err(CfdError::Export(format!(
                                    "Fluent .msh line {fline}: face {face_no} contains duplicate vertex index {vi}"
                                )));
                            }
                            seen_verts.push(vi);
                        }

                        let (c0_a, c0_line) = lex.expect_atom("face c0 cell index")?;
                        let (c1_a, c1_line) = lex.expect_atom("face c1 cell index")?;
                        let c0 = parse_hex_usize(c0_a, c0_line, "face c0")?;
                        let c1 = parse_hex_usize(c1_a, c1_line, "face c1")?;

                        if bc_type == 2 {
                            // Interior face: both cells must be valid and distinct.
                            if c0 == 0 || c0 > n_cls || c1 == 0 || c1 > n_cls || c0 == c1 {
                                return Err(CfdError::Export(format!(
                                    "Fluent .msh line {c0_line}: interior face {face_no} has invalid cell refs c0={c0}, c1={c1} (n_cells={n_cls})"
                                )));
                            }
                            cell_face_counts[c0 - 1] += 1;
                            cell_face_counts[c1 - 1] += 1;
                        } else {
                            // Boundary face: c0 in 1..=n_cells, c1 == 0.
                            if c0 == 0 || c0 > n_cls || c1 != 0 {
                                return Err(CfdError::Export(format!(
                                    "Fluent .msh line {c0_line}: boundary face {face_no} (zone {zone_id}) must have c0 in 1..={n_cls} and c1=0, got c0={c0}, c1={c1}"
                                )));
                            }
                            cell_face_counts[c0 - 1] += 1;
                        }
                    }
                    lex.expect_rparen("face connectivity body")?;
                    lex.expect_rparen("face section (13)")?;

                    if bc_type == 2 {
                        n_internal_faces += count;
                    } else {
                        n_boundary_faces += count;
                    }
                    face_ranges.push((first, last));
                    face_zones.push(FluentZoneSummary {
                        zone_id,
                        zone_type: String::new(),
                        name: String::new(),
                        bc_type: Some(bc_type),
                        first_index: first,
                        last_index: last,
                        count,
                    });
                }
            }
            45 | 39 => {
                // Zone declaration: (45 (<decimal_zone_id> <type> <name>)())
                lex.expect_lparen("zone (45) spec")?;
                let (zid_a, zline) = lex.expect_atom("zone (45) decimal id")?;
                let zone_id: usize = zid_a.parse().map_err(|_| {
                    CfdError::Export(format!(
                        "Fluent .msh line {zline}: invalid decimal zone id '{zid_a}' in section (45)"
                    ))
                })?;
                let (ztype_a, _) = lex.expect_atom("zone (45) type")?;
                let (zname_a, _) = lex.expect_atom("zone (45) name")?;
                lex.expect_rparen("zone (45) spec")?;
                // Trailing empty/property list `()` and closing `)` of section (45).
                lex.expect_lparen("zone (45) properties")?;
                lex.skip_rest_of_list("zone (45) properties")?;
                lex.expect_rparen("zone section (45)")?;

                if named_zones
                    .insert(zone_id, (ztype_a.to_string(), zname_a.to_string()))
                    .is_some()
                {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh line {zline}: duplicate zone (45) declaration for zone id {zone_id}"
                    )));
                }
            }
            _ => {
                lex.skip_rest_of_list("auxiliary Fluent section")?;
            }
        }
    }

    let dim = dimension.ok_or_else(|| {
        CfdError::Export("Fluent .msh: missing dimension section (2 3)".into())
    })?;
    let n_points = declared_points.ok_or_else(|| {
        CfdError::Export("Fluent .msh: missing node declaration section (10 (0 ...))".into())
    })?;
    let n_cells = declared_cells.ok_or_else(|| {
        CfdError::Export("Fluent .msh: missing cell declaration section (12 (0 ...))".into())
    })?;
    let n_faces = declared_faces.ok_or_else(|| {
        CfdError::Export("Fluent .msh: missing face declaration section (13 (0 ...))".into())
    })?;

    check_contiguous_coverage(&node_ranges, n_points, "node")?;
    check_contiguous_coverage(&cell_ranges, n_cells, "cell")?;
    check_contiguous_coverage(&face_ranges, n_faces, "face")?;

    if n_internal_faces + n_boundary_faces != n_faces {
        return Err(CfdError::Export(format!(
            "Fluent .msh: internal ({n_internal_faces}) + boundary ({n_boundary_faces}) != declared faces ({n_faces})"
        )));
    }

    for (idx, &fc) in cell_face_counts.iter().enumerate() {
        if fc < 4 {
            return Err(CfdError::Export(format!(
                "Fluent .msh: cell {} is referenced by only {fc} face(s) (minimum 4 for closed 3D cell)",
                idx + 1
            )));
        }
    }

    // Cross-check every cell zone and face zone against (45 ...) named zone declarations.
    for cz in &mut cell_zones {
        let Some((ztype, zname)) = named_zones.get(&cz.zone_id) else {
            return Err(CfdError::Export(format!(
                "Fluent .msh: cell zone {} missing named zone declaration (45 ...)",
                cz.zone_id
            )));
        };
        cz.zone_type = ztype.clone();
        cz.name = zname.clone();
    }

    for fz in &mut face_zones {
        let Some((ztype, zname)) = named_zones.get(&fz.zone_id) else {
            return Err(CfdError::Export(format!(
                "Fluent .msh: face zone {} missing named zone declaration (45 ...)",
                fz.zone_id
            )));
        };
        if let Some(bc) = fz.bc_type {
            if let Some(expected_ty) = expected_zone_type_for_bc(bc) {
                if ztype != expected_ty {
                    return Err(CfdError::Export(format!(
                        "Fluent .msh: face zone {} ('{zname}') has bc-type {bc} ('{expected_ty}') but section (45) declares '{ztype}'",
                        fz.zone_id
                    )));
                }
            }
        }
        fz.zone_type = ztype.clone();
        fz.name = zname.clone();
    }

    Ok(FluentMshSummary {
        dimension: dim,
        n_points,
        n_cells,
        n_faces,
        n_internal_faces,
        n_boundary_faces,
        cell_zones,
        face_zones,
        named_zones,
    })
}

fn hook_field_label(field: HookField) -> &'static str {
    match field {
        HookField::Velocity => "velocity",
        HookField::VelocityX => "velocity_x",
        HookField::VelocityY => "velocity_y",
        HookField::VelocityZ => "velocity_z",
        HookField::Temperature => "temperature",
        HookField::Pressure => "pressure",
        HookField::HeatSource => "heat_source",
        HookField::MomentumSourceX => "momentum_source_x",
        HookField::MomentumSourceY => "momentum_source_y",
        HookField::MomentumSourceZ => "momentum_source_z",
        HookField::Viscosity => "viscosity",
        HookField::Density => "density",
        HookField::ThermalConductivity => "thermal_conductivity",
        HookField::HeatFlux => "heat_flux",
    }
}

/// Emit a complete headless ANSYS Fluent bundle (`.msh`, named `.stl`, dual MPI UDFs, `.jou`).
pub fn export_fluent_bundle(
    spec: &CaseSpec,
    bound: &BoundGeometry,
    mesh: &VolumeMesh,
    hooks: &CompiledHookSet,
    variant: HookVariant,
) -> Result<FluentBundle> {
    spec.validate()?;

    let slug = crate::sanitize_slug(&spec.name);
    let msh_filename = format!("{slug}.msh");
    let stl_filename = format!("{slug}.stl");
    let journal_filename = "run.jou".to_string();

    let msh_content = export_fluent_msh_string_with_spec(mesh, spec)?;
    let msh_summary = validate_fluent_msh(&msh_content)?;
    let stl_bytes = bound.export_tagged_stl_bytes()?;

    let udf_pair = emit_fluent_udf_pair(hooks)?;
    let baseline_udf_lint = lint_fluent_udf(&udf_pair.baseline.source);
    if !baseline_udf_lint.passed {
        return Err(CfdError::Export(format!(
            "generated baseline Fluent UDF failed static MPI lint: {}",
            baseline_udf_lint.summary_line()
        )));
    }
    let variant_udf_lint = match udf_pair.variant {
        Some(ref v) => {
            let report = lint_fluent_udf(&v.source);
            if !report.passed {
                return Err(CfdError::Export(format!(
                    "generated variant Fluent UDF failed static MPI lint: {}",
                    report.summary_line()
                )));
            }
            Some(report)
        }
        None => None,
    };

    let active_udf = match variant {
        HookVariant::Baseline => &udf_pair.baseline,
        HookVariant::Variant => udf_pair.variant.as_ref().unwrap_or(&udf_pair.baseline),
    };

    let journal_content = render_fluent_solver_journal(&JournalInputs {
        spec,
        mesh,
        slug: &slug,
        msh_filename: &msh_filename,
        stl_filename: &stl_filename,
        variant,
        active_udf_filename: &active_udf.filename,
        symbols: &active_udf.exported_symbols,
        variant_udf_filename: udf_pair.variant.as_ref().map(|v| v.filename.as_str()),
    });

    Ok(FluentBundle {
        case_name: spec.name.clone(),
        active_variant: variant,
        msh_filename,
        msh_content,
        msh_summary,
        stl_filename,
        stl_bytes,
        journal_filename,
        journal_content,
        active_udf_filename: active_udf.filename.clone(),
        active_udf_symbols: active_udf.exported_symbols.clone(),
        udf_pair,
        baseline_udf_lint,
        variant_udf_lint,
    })
}

struct JournalInputs<'a> {
    spec: &'a CaseSpec,
    mesh: &'a VolumeMesh,
    slug: &'a str,
    msh_filename: &'a str,
    stl_filename: &'a str,
    variant: HookVariant,
    active_udf_filename: &'a str,
    symbols: &'a [FluentUdfSymbol],
    variant_udf_filename: Option<&'a str>,
}

fn render_fluent_solver_journal(ctx: &JournalInputs<'_>) -> String {
    let spec = ctx.spec;
    let mesh = ctx.mesh;
    let slug = ctx.slug;
    let msh_filename = ctx.msh_filename;
    let stl_filename = ctx.stl_filename;
    let variant = ctx.variant;
    let active_udf_filename = ctx.active_udf_filename;
    let symbols = ctx.symbols;
    let variant_udf_filename = ctx.variant_udf_filename;
    let thermal = spec.thermal_active();
    let mut out = String::with_capacity(4096);

    let _ = writeln!(out, "; ==========================================================================");
    let _ = writeln!(
        out,
        "; ANSYS Fluent headless TUI journal generated by forma-cfd"
    );
    let _ = writeln!(
        out,
        "; Case: {} | Variant: {} | MPI ranks: {} | Thermal: {}",
        spec.name,
        variant.as_str(),
        spec.export.mpi_ranks,
        thermal
    );
    let _ = writeln!(
        out,
        "; Companion surface STL: {stl_filename} (SI metres)"
    );
    if let Some(vf) = variant_udf_filename {
        let _ = writeln!(out, "; Dual-variant UDFs included: forma_hooks_baseline.c & {vf}");
    }
    let _ = writeln!(out, "; ==========================================================================");
    let _ = writeln!(out, "/file/set-tui-version \"24.1\"");
    let _ = writeln!(out, "/file/read-case \"{msh_filename}\"");
    let _ = writeln!(out, "/mesh/check");
    let _ = writeln!(out);

    // Physical models
    let _ = writeln!(out, "; Physical models (v1 steady laminar incompressible)");
    let _ = writeln!(out, "/define/models/solver/pressure-based yes");
    let _ = writeln!(out, "/define/models/viscous/laminar yes");
    if thermal {
        let _ = writeln!(out, "/define/models/energy yes no no no no");
    } else {
        let _ = writeln!(out, "/define/models/energy no");
    }
    let _ = writeln!(out);

    // Compile and load active MPI-safe UDF library
    let _ = writeln!(out, "; Compile and load MPI-parallel C UDF library");
    let _ = writeln!(
        out,
        "/define/user-defined/compiled-functions compile \"libudf\" yes \"{active_udf_filename}\" \"\" \"\""
    );
    let _ = writeln!(
        out,
        "/define/user-defined/compiled-functions load \"libudf\""
    );
    let _ = writeln!(out);

    // Fluid material properties (with optional DEFINE_PROPERTY UDF bindings)
    let rho_sym = symbols
        .iter()
        .find(|s| s.macro_kind == "DEFINE_PROPERTY" && s.field == HookField::Density);
    let mu_sym = symbols
        .iter()
        .find(|s| s.macro_kind == "DEFINE_PROPERTY" && s.field == HookField::Viscosity);
    let k_sym = symbols
        .iter()
        .find(|s| s.macro_kind == "DEFINE_PROPERTY" && s.field == HookField::ThermalConductivity);

    let _ = writeln!(out, "; Fluid material '{}' (SI units)", spec.fluid.name);
    let mat_name = crate::sanitize_slug(&spec.fluid.name);
    let rho_arg = match rho_sym {
        Some(s) => format!("yes user-defined \"{}::libudf\"", s.c_name),
        None => format!("yes constant {:.8e}", spec.fluid.density),
    };
    let cp_arg = if thermal {
        format!("yes constant {:.8e}", spec.fluid.specific_heat)
    } else {
        "no".to_string()
    };
    let k_arg = if thermal {
        match k_sym {
            Some(s) => format!("yes user-defined \"{}::libudf\"", s.c_name),
            None => format!("yes constant {:.8e}", spec.fluid.thermal_conductivity),
        }
    } else {
        "no".to_string()
    };
    let mu_arg = match mu_sym {
        Some(s) => format!("yes user-defined \"{}::libudf\"", s.c_name),
        None => format!("yes constant {:.8e}", spec.fluid.viscosity),
    };
    let _ = writeln!(
        out,
        "/define/materials/change-create air {mat_name} {rho_arg} {cp_arg} {k_arg} {mu_arg} no no no"
    );
    let _ = writeln!(
        out,
        "/define/boundary-conditions/fluid fluid yes {mat_name} no no no no 0 no 0 no 0 no 0 no 0 no 1 no no no no no"
    );
    let _ = writeln!(out);

    // Volumetric source hooks (DEFINE_SOURCE) & constant volumetric heat source
    let source_syms: Vec<&FluentUdfSymbol> = symbols
        .iter()
        .filter(|s| s.macro_kind == "DEFINE_SOURCE")
        .collect();
    if !source_syms.is_empty() || spec.thermal.volumetric_heat_source.is_some() {
        let _ = writeln!(out, "; Cell-zone volumetric sources on 'fluid'");
        for sym in &source_syms {
            let field_lbl = hook_field_label(sym.field);
            let _ = writeln!(
                out,
                "; Hook '{}' ({} -> {})",
                sym.hook_name, sym.macro_kind, field_lbl
            );
            let eqn_key = match sym.field {
                HookField::HeatSource => "energy",
                HookField::MomentumSourceX => "x-momentum",
                HookField::MomentumSourceY => "y-momentum",
                HookField::MomentumSourceZ => "z-momentum",
                _ => "energy",
            };
            let _ = writeln!(
                out,
                "/define/boundary-conditions/set/fluid fluid () sources? yes {eqn_key} (yes . \"{}::libudf\") q",
                sym.c_name
            );
        }
        if let Some(q_dot) = spec.thermal.volumetric_heat_source {
            let has_heat_src_hook = source_syms.iter().any(|s| s.field == HookField::HeatSource);
            if !has_heat_src_hook {
                let _ = writeln!(
                    out,
                    "/define/boundary-conditions/set/fluid fluid () sources? yes energy (no . {:.8e}) q",
                    q_dot
                );
            }
        }
        let _ = writeln!(out);
    }

    // Adjust hooks (DEFINE_ADJUST)
    let adjust_syms: Vec<&FluentUdfSymbol> = symbols
        .iter()
        .filter(|s| s.macro_kind == "DEFINE_ADJUST")
        .collect();
    if !adjust_syms.is_empty() {
        let _ = writeln!(out, "; User-defined adjust hooks");
        for sym in &adjust_syms {
            let _ = writeln!(
                out,
                "; Hook '{}' (DEFINE_ADJUST, field={})",
                sym.hook_name,
                hook_field_label(sym.field)
            );
            let _ = writeln!(
                out,
                "/define/user-defined/function-hooks/adjust \"{}::libudf\" \"\"",
                sym.c_name
            );
        }
        let _ = writeln!(out);
    }

    // Boundary Patch conditions (with DEFINE_PROFILE UDF wiring)
    let _ = writeln!(out, "; Boundary Patch conditions");
    for patch in &mesh.patches {
        let pspec = spec.patches.iter().find(|p| p.name == patch.name);
        let patch_profiles: Vec<&FluentUdfSymbol> = symbols
            .iter()
            .filter(|s| {
                s.macro_kind == "DEFINE_PROFILE" && s.patch.as_deref() == Some(patch.name.as_str())
            })
            .collect();

        match patch.kind {
            PatchKind::Inlet => {
                let is_p_inlet = is_pressure_inlet_patch(&patch.name, spec);
                if is_p_inlet {
                    let p_hook = patch_profiles
                        .iter()
                        .find(|s| s.field == HookField::Pressure);
                    let p_val = pspec.and_then(|p| p.pressure).unwrap_or(0.0);
                    if let Some(sym) = p_hook {
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/pressure-inlet {} () gauge-total-pressure yes \"{}::libudf\" q",
                            patch.name, sym.c_name
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/pressure-inlet {} () gauge-total-pressure no {:.8e} q",
                            patch.name, p_val
                        );
                    }
                } else {
                    let vel_hooks: Vec<&FluentUdfSymbol> = patch_profiles
                        .iter()
                        .copied()
                        .filter(|s| {
                            matches!(
                                s.field,
                                HookField::Velocity
                                    | HookField::VelocityX
                                    | HookField::VelocityY
                                    | HookField::VelocityZ
                            )
                        })
                        .collect();
                    if !vel_hooks.is_empty() {
                        for sym in vel_hooks {
                            let _ = writeln!(
                                out,
                                "; Hook '{}' (DEFINE_PROFILE, patch='{}', field={})",
                                sym.hook_name,
                                patch.name,
                                hook_field_label(sym.field)
                            );
                            match sym.field {
                                HookField::Velocity => {
                                    let _ = writeln!(
                                        out,
                                        "/define/boundary-conditions/set/velocity-inlet {} () vmag yes \"{}::libudf\" q",
                                        patch.name, sym.c_name
                                    );
                                }
                                HookField::VelocityX => {
                                    let _ = writeln!(
                                        out,
                                        "/define/boundary-conditions/set/velocity-inlet {} () velocity-spec \"Components\" x-velocity yes \"{}::libudf\" q",
                                        patch.name, sym.c_name
                                    );
                                }
                                HookField::VelocityY => {
                                    let _ = writeln!(
                                        out,
                                        "/define/boundary-conditions/set/velocity-inlet {} () velocity-spec \"Components\" y-velocity yes \"{}::libudf\" q",
                                        patch.name, sym.c_name
                                    );
                                }
                                HookField::VelocityZ => {
                                    let _ = writeln!(
                                        out,
                                        "/define/boundary-conditions/set/velocity-inlet {} () velocity-spec \"Components\" z-velocity yes \"{}::libudf\" q",
                                        patch.name, sym.c_name
                                    );
                                }
                                _ => {}
                            }
                        }
                    } else if let Some(vel) = pspec.and_then(|p| p.velocity) {
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/velocity-inlet {} () velocity-spec \"Components\" x-velocity no {:.8e} y-velocity no {:.8e} z-velocity no {:.8e} q",
                            patch.name, vel[0], vel[1], vel[2]
                        );
                    } else {
                        let vmag = pspec.and_then(|p| p.velocity_magnitude).unwrap_or(0.0);
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/velocity-inlet {} () vmag no {:.8e} q",
                            patch.name, vmag
                        );
                    }
                }

                if thermal {
                    let t_hook = patch_profiles
                        .iter()
                        .find(|s| s.field == HookField::Temperature);
                    let bc_cmd = if is_p_inlet {
                        "pressure-inlet"
                    } else {
                        "velocity-inlet"
                    };
                    if let Some(sym) = t_hook {
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/{bc_cmd} {} () temperature yes \"{}::libudf\" q",
                            patch.name, sym.c_name
                        );
                    } else {
                        let temp = pspec
                            .and_then(|p| p.temperature)
                            .unwrap_or(spec.thermal.initial_temperature);
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/{bc_cmd} {} () temperature no {:.8e} q",
                            patch.name, temp
                        );
                    }
                }
            }
            PatchKind::Outlet => {
                let p_hook = patch_profiles
                    .iter()
                    .find(|s| s.field == HookField::Pressure);
                let p_val = pspec.and_then(|p| p.pressure).unwrap_or(0.0);
                if let Some(sym) = p_hook {
                    let _ = writeln!(
                        out,
                        "/define/boundary-conditions/set/pressure-outlet {} () gauge-pressure yes \"{}::libudf\" q",
                        patch.name, sym.c_name
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "/define/boundary-conditions/set/pressure-outlet {} () gauge-pressure no {:.8e} q",
                        patch.name, p_val
                    );
                }
                if thermal {
                    let backflow_t = pspec
                        .and_then(|p| p.temperature)
                        .unwrap_or(spec.thermal.initial_temperature);
                    let _ = writeln!(
                        out,
                        "/define/boundary-conditions/set/pressure-outlet {} () t0 no {:.8e} q",
                        patch.name, backflow_t
                    );
                }
            }
            PatchKind::Wall => {
                let slip = pspec.is_some_and(|p| p.slip);
                if slip {
                    let _ = writeln!(
                        out,
                        "/define/boundary-conditions/set/wall {} () shear-bc \"Specified Shear\" q",
                        patch.name
                    );
                }
                if thermal {
                    let t_hook = patch_profiles
                        .iter()
                        .find(|s| s.field == HookField::Temperature);
                    let q_hook = patch_profiles
                        .iter()
                        .find(|s| s.field == HookField::HeatFlux);
                    if let Some(sym) = t_hook {
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/wall {} () thermal-bc \"Temperature\" temperature yes \"{}::libudf\" q",
                            patch.name, sym.c_name
                        );
                    } else if let Some(sym) = q_hook {
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/wall {} () thermal-bc \"Heat Flux\" q-dot yes \"{}::libudf\" q",
                            patch.name, sym.c_name
                        );
                    } else if let Some(temp) = pspec.and_then(|p| p.temperature) {
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/wall {} () thermal-bc \"Temperature\" temperature no {:.8e} q",
                            patch.name, temp
                        );
                    } else if let Some(hf) = pspec.and_then(|p| p.heat_flux) {
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/wall {} () thermal-bc \"Heat Flux\" q-dot no {:.8e} q",
                            patch.name, hf
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "/define/boundary-conditions/set/wall {} () thermal-bc \"Heat Flux\" q-dot no 0.0 q",
                            patch.name
                        );
                    }
                }
            }
            PatchKind::Symmetry => {
                let _ = writeln!(out, "; Symmetry patch '{}' (zero normal flux)", patch.name);
            }
        }
    }
    let _ = writeln!(out);

    // Numerics, relaxation, and residual convergence controls
    let _ = writeln!(out, "; Solver controls & convergence criteria");
    let _ = writeln!(out, "/solve/set/p-v-coupling 20");
    let _ = writeln!(
        out,
        "/solve/set/under-relaxation/pressure {:.4}",
        spec.solver.relaxation_p
    );
    let _ = writeln!(
        out,
        "/solve/set/under-relaxation/mom {:.4}",
        spec.solver.relaxation_u
    );
    if thermal {
        let _ = writeln!(
            out,
            "/solve/set/under-relaxation/temperature {:.4}",
            spec.solver.relaxation_t
        );
    }
    let tol = spec.solver.residual_tolerance;
    if thermal {
        let _ = writeln!(
            out,
            "/solve/monitors/residual/convergence-criteria {tol:.3e} {tol:.3e} {tol:.3e} {tol:.3e} {tol:.3e}"
        );
    } else {
        let _ = writeln!(
            out,
            "/solve/monitors/residual/convergence-criteria {tol:.3e} {tol:.3e} {tol:.3e} {tol:.3e}"
        );
    }
    let _ = writeln!(
        out,
        "/solve/monitors/residual/plot? no"
    );
    let _ = writeln!(out);

    // Report definitions and residual/summary exports
    let _ = writeln!(out, "; Surface & volume report definitions");
    for patch in &mesh.patches {
        if matches!(patch.kind, PatchKind::Inlet | PatchKind::Outlet) {
            let _ = writeln!(
                out,
                "/solve/report-definitions/add p_avg_{name} surface-areaavg field pressure surface-names {name} () q",
                name = patch.name
            );
            let _ = writeln!(
                out,
                "/solve/report-definitions/add mdot_{name} surface-massflowrate surface-names {name} () q",
                name = patch.name
            );
            if thermal {
                let _ = writeln!(
                    out,
                    "/solve/report-definitions/add t_avg_{name} surface-massavg field temperature surface-names {name} () q",
                    name = patch.name
                );
            }
        }
    }
    let _ = writeln!(
        out,
        "/solve/report-files/add residuals_report file-name \"residuals.out\" q"
    );
    let _ = writeln!(out);

    // Initialize and iterate
    let _ = writeln!(out, "; Initialize and solve");
    let _ = writeln!(out, "/solve/initialize/hyb-initialization");
    let _ = writeln!(out, "/solve/iterate {}", spec.solver.max_iterations);
    let _ = writeln!(out);

    // Execute DEFINE_ON_DEMAND monitors
    for sym in symbols.iter().filter(|s| s.macro_kind == "DEFINE_ON_DEMAND") {
        let _ = writeln!(
            out,
            "/define/user-defined/execute-on-demand \"{}::libudf\"",
            sym.c_name
        );
    }

    // Export flux/report summaries and final case/data
    let _ = writeln!(out, "/report/fluxes/mass-flow yes \"mass_flux.out\"");
    if thermal {
        let _ = writeln!(out, "/report/fluxes/heat-transfer yes \"heat_flux.out\"");
    }
    let _ = writeln!(
        out,
        "/file/write-case-data \"{slug}_{}.cas.h5\" yes",
        variant.as_str()
    );
    let _ = writeln!(out, "/exit yes");

    out
}
