//! Compiler-free CalculiX (`ccx`) Abaqus-compatible `.inp` deck and run-bundle exporter.
//!
//! Exports clean, deterministic SI-unit `.inp` decks directly from `(&CaseSpec, &ElementMesh)`
//! for `C3D10`, `C3D8`, `C3D20`, and `C3D4` meshes across structural, steady-state thermal,
//! one-way thermo-elastic, and multi-`Load Case` analyses. Any spatially varying `Physics Hook`
//! is discretized directly into static `*DSLOAD`, consistent nodal `*CLOAD`, `*DLOAD`, `*DFLUX`,
//! `*FILM`, `*BOUNDARY`, or `*TEMPERATURE` cards—never generating Fortran user subroutines.

use crate::case_spec::{
    AnalysisMode, CaseSpec, CompiledVec3, LoadCaseSpec, MechanicalBc, ScalarExpr, ThermalBc,
};
use crate::element_mesh::{
    quad4_shape_and_derivs, quad8_shape_and_derivs, tri6_shape_and_derivs, ElementKind,
    ElementMesh, FacetKind, MeshPatchGroup, SurfaceFacet, GAUSS_1D_2, GAUSS_1D_3, TRI_GAUSS_3,
};
use crate::error::{FeaError, Result};
use forma_cae::util::sanitize_slug;
use forma_cae::vec3::{add3, cross3, dot3, norm3, normalize3, scale3, sub3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Summary metrics for an exported CalculiX (`.inp`) deck.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalculixExportSummary {
    pub case_name: String,
    pub slug: String,
    pub analysis_mode: AnalysisMode,
    pub element_kind: ElementKind,
    pub n_nodes: usize,
    pub n_elements: usize,
    pub n_patches: usize,
    pub n_steps: usize,
    pub n_cload_entries: usize,
    pub n_dsload_entries: usize,
    pub n_dload_entries: usize,
    pub n_dflux_entries: usize,
    pub n_film_entries: usize,
    pub n_transform_sets: usize,
    pub uses_fortran_subroutines: bool,
}

/// In-memory exported CalculiX `.inp` deck and companion POSIX launcher script.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalculixExport {
    pub case_name: String,
    pub slug: String,
    pub inp_filename: String,
    pub inp_content: String,
    pub run_script_filename: String,
    pub run_script_content: String,
    pub summary: CalculixExportSummary,
}

/// On-disk CalculiX case bundle produced by [`export_calculix_bundle`] or [`CalculixExport::write_to_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalculixBundle {
    pub dir: PathBuf,
    pub inp_path: PathBuf,
    pub run_script_path: PathBuf,
    pub summary: CalculixExportSummary,
}

impl CalculixExport {
    /// Persist `<slug>.inp` and `run_ccx.sh` under `dir`.
    pub fn write_to_dir(&self, dir: &Path) -> Result<CalculixBundle> {
        std::fs::create_dir_all(dir)?;
        let inp_path = dir.join(&self.inp_filename);
        let run_script_path = dir.join(&self.run_script_filename);
        std::fs::write(&inp_path, self.inp_content.as_bytes())?;
        std::fs::write(&run_script_path, self.run_script_content.as_bytes())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&run_script_path)?.permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&run_script_path, perms)?;
        }
        Ok(CalculixBundle {
            dir: dir.to_path_buf(),
            inp_path,
            run_script_path,
            summary: self.summary.clone(),
        })
    }
}

struct PatchSetNames {
    nset: String,
    elset: String,
    surface: String,
}

struct ObliqueTransform {
    nset_name: String,
    nodes_1based: Vec<usize>,
    axis1: [f64; 3],
    axis2: [f64; 3],
}

/// Export a self-contained, deterministic SI-unit CalculiX (`.inp`) deck in memory
/// from a validated [`CaseSpec`] and [`ElementMesh`].
pub fn export_calculix_inp(spec: &CaseSpec, mesh: &ElementMesh) -> Result<CalculixExport> {
    spec.validate()?;
    mesh.validate()?;

    let slug = sanitize_slug(&spec.name, "fea_case");
    let mat_name = sanitize_ccx_ident(&spec.material.name, "MAT");

    // Assign deterministic, collision-free uppercase CalculiX set names for every patch.
    let mut used_slugs: BTreeSet<String> = BTreeSet::new();
    let mut patch_names: BTreeMap<String, PatchSetNames> = BTreeMap::new();
    for patch in &mesh.patches {
        let base = sanitize_ccx_ident(&patch.name, "PATCH");
        let mut unique = base.clone();
        let mut suffix = 2usize;
        while !used_slugs.insert(unique.clone()) {
            unique = format!("{base}_{suffix}");
            suffix += 1;
        }
        patch_names.insert(
            patch.name.clone(),
            PatchSetNames {
                nset: format!("PATCH_{unique}"),
                elset: format!("ELPATCH_{unique}"),
                surface: format!("SURF_{unique}"),
            },
        );
    }

    // Verify every declared Boundary Patch in spec exists in the ElementMesh.
    for p in &spec.patches {
        if mesh.patch_by_name(&p.name).is_none() {
            return Err(FeaError::Export(format!(
                "CaseSpec Boundary Patch '{}' is missing from ElementMesh",
                p.name
            )));
        }
    }

    // Pre-scan mechanical constraints for oblique rollers that need `*TRANSFORM, TYPE=R`.
    let mut oblique_transforms: BTreeMap<String, ObliqueTransform> = BTreeMap::new();
    let mut transformed_nodes: BTreeSet<usize> = BTreeSet::new();
    for p_spec in &spec.patches {
        if let Some(MechanicalBc::Roller { normal }) = &p_spec.constraint {
            let mesh_patch = mesh.patch_by_name(&p_spec.name).ok_or_else(|| {
                FeaError::Export(format!("missing mesh patch '{}'", p_spec.name))
            })?;
            let unit_n = resolve_roller_normal(*normal, mesh_patch)?;
            if aligned_cartesian_dof(unit_n).is_none() {
                let nodes_1based: Vec<usize> = mesh_patch
                    .node_indices
                    .iter()
                    .copied()
                    .filter(|ni| transformed_nodes.insert(*ni))
                    .map(|ni| ni + 1)
                    .collect();
                if nodes_1based.is_empty() {
                    continue;
                }
                let axis2 = orthogonal_unit_vector(unit_n);
                let set_stem = patch_names[&p_spec.name]
                    .nset
                    .strip_prefix("PATCH_")
                    .unwrap_or(&p_spec.name);
                oblique_transforms.insert(
                    p_spec.name.clone(),
                    ObliqueTransform {
                        nset_name: format!("TR_{set_stem}"),
                        nodes_1based,
                        axis1: unit_n,
                        axis2,
                    },
                );
            }
        }
    }

    let mut inp = String::with_capacity(mesh.n_nodes() * 48 + mesh.n_elements() * 64 + 2048);

    // 1. Heading & metadata comments
    let _ = writeln!(inp, "*HEADING");
    let _ = writeln!(
        inp,
        "Forma-FEA Case: {} | Mode: {:?} | Element: {} | Units: SI (m, N, Pa, kg, K, W)",
        spec.name,
        spec.mode,
        mesh.kind.calculix_type()
    );
    let _ = writeln!(
        inp,
        "** Generated by forma-fea (compiler-free static cards; zero Fortran user subroutines)"
    );
    let _ = writeln!(
        inp,
        "** Material: {} (E={} Pa, nu={}, rho={} kg/m^3, k={} W/mK, alpha={} 1/K, t_ref={} K)",
        spec.material.name,
        fmt_f64(spec.material.youngs_modulus),
        fmt_f64(spec.material.poissons_ratio),
        fmt_f64(spec.material.density),
        fmt_f64(spec.material.thermal_conductivity),
        fmt_f64(spec.material.thermal_expansion),
        fmt_f64(spec.effective_t_ref()),
    );
    let _ = writeln!(inp);

    // 2. Nodes (1-based IDs, exact SI metres)
    let _ = writeln!(inp, "*NODE, NSET=NALL");
    for (idx, p) in mesh.nodes.iter().enumerate() {
        let _ = writeln!(
            inp,
            "{}, {}, {}, {}",
            idx + 1,
            fmt_f64(p[0]),
            fmt_f64(p[1]),
            fmt_f64(p[2])
        );
    }
    let _ = writeln!(inp);

    // 3. Elements (1-based IDs, exact CalculiX right-handed ordering, <= 16 entries per line)
    let _ = writeln!(
        inp,
        "*ELEMENT, TYPE={}, ELSET=EALL",
        mesh.kind.calculix_type()
    );
    for (ei, conn) in mesh.elements.iter().enumerate() {
        write_element_row(&mut inp, ei + 1, conn);
    }
    let _ = writeln!(inp);

    // 4. Boundary Patch sets (*NSET, *ELSET, *SURFACE)
    let mut emitted_patches = 0usize;
    for patch in &mesh.patches {
        if patch.facet_indices.is_empty() && patch.node_indices.is_empty() {
            let _ = writeln!(inp, "** Boundary Patch '{}' has 0 exterior facets", patch.name);
            continue;
        }
        emitted_patches += 1;
        let names = &patch_names[&patch.name];
        let _ = writeln!(
            inp,
            "** Boundary Patch '{}' (area={} m^2, facets={}, nodes={})",
            patch.name,
            fmt_f64(patch.area_m2),
            patch.facet_indices.len(),
            patch.node_indices.len()
        );

        let n_ids: Vec<usize> = patch.node_indices.iter().map(|&ni| ni + 1).collect();
        let _ = writeln!(inp, "*NSET, NSET={}", names.nset);
        write_id_list_wrapped(&mut inp, &n_ids, 16);

        let e_ids: BTreeSet<usize> = patch
            .facet_indices
            .iter()
            .map(|&fi| mesh.boundary_facets[fi].element + 1)
            .collect();
        let e_vec: Vec<usize> = e_ids.into_iter().collect();
        let _ = writeln!(inp, "*ELSET, ELSET={}", names.elset);
        write_id_list_wrapped(&mut inp, &e_vec, 16);

        let _ = writeln!(inp, "*SURFACE, NAME={}, TYPE=ELEMENT", names.surface);
        for &fi in &patch.facet_indices {
            let f = &mesh.boundary_facets[fi];
            let _ = writeln!(inp, "{}, S{}", f.element + 1, f.local_face);
        }
        let _ = writeln!(inp);
    }

    // 5. Local coordinate transforms for oblique rollers
    for tr in oblique_transforms.values() {
        let _ = writeln!(inp, "*NSET, NSET={}", tr.nset_name);
        write_id_list_wrapped(&mut inp, &tr.nodes_1based, 16);
        let _ = writeln!(inp, "*TRANSFORM, NSET={}, TYPE=R", tr.nset_name);
        let _ = writeln!(
            inp,
            "{}, {}, {}, {}, {}, {}",
            fmt_f64(tr.axis1[0]),
            fmt_f64(tr.axis1[1]),
            fmt_f64(tr.axis1[2]),
            fmt_f64(tr.axis2[0]),
            fmt_f64(tr.axis2[1]),
            fmt_f64(tr.axis2[2])
        );
        let _ = writeln!(inp);
    }

    // 6. Material & Solid Section
    let _ = writeln!(inp, "*MATERIAL, NAME={mat_name}");
    let _ = writeln!(inp, "*ELASTIC");
    let _ = writeln!(
        inp,
        "{}, {}",
        fmt_f64(spec.material.youngs_modulus),
        fmt_f64(spec.material.poissons_ratio)
    );
    let _ = writeln!(inp, "*DENSITY");
    let _ = writeln!(inp, "{}", fmt_f64(spec.material.density));
    if spec.material.thermal_conductivity > 0.0
        || matches!(spec.mode, AnalysisMode::Thermal | AnalysisMode::ThermoElastic)
    {
        let _ = writeln!(inp, "*CONDUCTIVITY");
        let _ = writeln!(inp, "{}", fmt_f64(spec.material.thermal_conductivity));
    }
    if spec.material.thermal_expansion > 0.0 || spec.mode == AnalysisMode::ThermoElastic {
        let _ = writeln!(
            inp,
            "*EXPANSION, ZERO={}",
            fmt_f64(spec.effective_t_ref())
        );
        let _ = writeln!(inp, "{}", fmt_f64(spec.material.thermal_expansion));
    }
    let _ = writeln!(
        inp,
        "*SOLID SECTION, ELSET=EALL, MATERIAL={mat_name}"
    );
    let _ = writeln!(inp);

    // 7. Initial reference temperature for ThermoElastic analysis
    if spec.mode == AnalysisMode::ThermoElastic {
        let _ = writeln!(inp, "*INITIAL CONDITIONS, TYPE=TEMPERATURE");
        let _ = writeln!(inp, "NALL, {}", fmt_f64(spec.effective_t_ref()));
        let _ = writeln!(inp);
    }

    // 8. Analysis Steps (*STEP ... *END STEP)
    let mut stats = StepEmitStats::default();
    let mut prev_state = PriorStepLoadState::default();

    for lc in &spec.load_cases {
        match spec.mode {
            AnalysisMode::Structural => {
                emit_static_step(
                    &mut inp,
                    spec,
                    mesh,
                    lc,
                    &patch_names,
                    &oblique_transforms,
                    None,
                    false,
                    &mut stats,
                    &mut prev_state,
                )?;
            }
            AnalysisMode::Thermal => {
                emit_thermal_step(
                    &mut inp,
                    spec,
                    mesh,
                    lc,
                    &patch_names,
                    &mut stats,
                    &mut prev_state,
                )?;
            }
            AnalysisMode::ThermoElastic => {
                let eff_thermal_bcs = effective_thermal_bcs(spec, lc);
                let eff_qdot = lc
                    .volumetric_heat_source
                    .as_ref()
                    .or(spec.thermal.volumetric_heat_source.as_ref());
                let prescribed_temp = resolve_prescribed_temperature(spec, lc);

                let need_conduction_step = !eff_thermal_bcs.is_empty() || eff_qdot.is_some();
                if need_conduction_step {
                    emit_thermal_step(
                        &mut inp,
                        spec,
                        mesh,
                        lc,
                        &patch_names,
                        &mut stats,
                        &mut prev_state,
                    )?;
                }
                emit_static_step(
                    &mut inp,
                    spec,
                    mesh,
                    lc,
                    &patch_names,
                    &oblique_transforms,
                    prescribed_temp,
                    need_conduction_step,
                    &mut stats,
                    &mut prev_state,
                )?;
            }
        }
    }

    let inp_filename = format!("{slug}.inp");
    let run_script_filename = "run_ccx.sh".to_string();
    let run_script_content = format!(
        "#!/usr/bin/env sh\nset -eu\nexport OMP_NUM_THREADS=\"${{OMP_NUM_THREADS:-4}}\"\nccx -i {slug}\n"
    );

    let summary = CalculixExportSummary {
        case_name: spec.name.clone(),
        slug: slug.clone(),
        analysis_mode: spec.mode,
        element_kind: mesh.kind,
        n_nodes: mesh.n_nodes(),
        n_elements: mesh.n_elements(),
        n_patches: emitted_patches,
        n_steps: stats.n_steps,
        n_cload_entries: stats.n_cload_entries,
        n_dsload_entries: stats.n_dsload_entries,
        n_dload_entries: stats.n_dload_entries,
        n_dflux_entries: stats.n_dflux_entries,
        n_film_entries: stats.n_film_entries,
        n_transform_sets: oblique_transforms.len(),
        uses_fortran_subroutines: false,
    };

    Ok(CalculixExport {
        case_name: spec.name.clone(),
        slug,
        inp_filename,
        inp_content: inp,
        run_script_filename,
        run_script_content,
        summary,
    })
}

/// Export and persist a CalculiX `.inp` bundle (`<slug>.inp` + `run_ccx.sh`) under `out_dir`.
pub fn export_calculix_bundle(
    spec: &CaseSpec,
    mesh: &ElementMesh,
    out_dir: &Path,
) -> Result<CalculixBundle> {
    let exported = export_calculix_inp(spec, mesh)?;
    exported.write_to_dir(out_dir)
}

#[derive(Default)]
struct StepEmitStats {
    n_steps: usize,
    n_cload_entries: usize,
    n_dsload_entries: usize,
    n_dload_entries: usize,
    n_dflux_entries: usize,
    n_film_entries: usize,
}

#[derive(Default)]
struct PriorStepLoadState {
    any_mech_step: bool,
    any_therm_step: bool,
    had_cload: bool,
    had_dsload: bool,
    had_dload: bool,
    had_temp_card: bool,
    had_dflux: bool,
    had_film: bool,
}

#[derive(Clone)]
enum PrescribedTempSpec<'a> {
    DeltaT(&'a ScalarExpr),
    Absolute(&'a ScalarExpr),
}

fn resolve_prescribed_temperature<'a>(
    spec: &'a CaseSpec,
    lc: &'a LoadCaseSpec,
) -> Option<PrescribedTempSpec<'a>> {
    if let Some(ref pt) = lc.prescribed_temperature {
        return Some(PrescribedTempSpec::Absolute(pt));
    }
    if let Some(ref dt) = lc.delta_t {
        return Some(PrescribedTempSpec::DeltaT(dt));
    }
    if let Some(ref pt) = spec.thermal.prescribed_temperature {
        return Some(PrescribedTempSpec::Absolute(pt));
    }
    if let Some(ref dt) = spec.thermal.delta_t {
        return Some(PrescribedTempSpec::DeltaT(dt));
    }
    None
}

fn effective_thermal_bcs<'a>(
    spec: &'a CaseSpec,
    lc: &'a LoadCaseSpec,
) -> BTreeMap<&'a str, &'a ThermalBc> {
    let mut map: BTreeMap<&'a str, &'a ThermalBc> = BTreeMap::new();
    for p in &spec.patches {
        if let Some(ref tbc) = p.thermal {
            map.insert(p.name.as_str(), tbc);
        }
    }
    for (pname, tbc) in &lc.thermal_bcs {
        map.insert(pname.as_str(), tbc);
    }
    map
}

#[expect(
    clippy::too_many_arguments,
    reason = "static step emission threads explicit read-only mesh/spec context and mutable step counters"
)]
fn emit_static_step(
    inp: &mut String,
    spec: &CaseSpec,
    mesh: &ElementMesh,
    lc: &LoadCaseSpec,
    patch_names: &BTreeMap<String, PatchSetNames>,
    oblique_transforms: &BTreeMap<String, ObliqueTransform>,
    prescribed_temp: Option<PrescribedTempSpec<'_>>,
    follows_heat_transfer: bool,
    stats: &mut StepEmitStats,
    prev: &mut PriorStepLoadState,
) -> Result<()> {
    stats.n_steps += 1;
    let reset_op = if prev.any_mech_step { ", OP=NEW" } else { "" };

    let _ = writeln!(inp, "*STEP");
    let _ = writeln!(inp, "** Load Case: {} (Static Structural)", lc.name);
    if let Some(ref desc) = lc.description {
        let _ = writeln!(inp, "** Description: {desc}");
    }
    if follows_heat_transfer && prescribed_temp.is_none() {
        let _ = writeln!(
            inp,
            "** One-way thermo-elastic step using steady-state nodal temperatures from preceding *HEAT TRANSFER step"
        );
    }
    let _ = writeln!(inp, "*STATIC");

    // 1. Mechanical *BOUNDARY constraints
    let mut bc_lines: Vec<String> = Vec::new();
    for p_spec in &spec.patches {
        let Some(ref constraint) = p_spec.constraint else {
            continue;
        };
        let mesh_patch = mesh.patch_by_name(&p_spec.name).ok_or_else(|| {
            FeaError::Export(format!("missing mesh patch '{}'", p_spec.name))
        })?;
        let names = &patch_names[&p_spec.name];
        match constraint {
            MechanicalBc::Fixed => {
                bc_lines.push(format!("{}, 1, 3, 0.0", names.nset));
            }
            MechanicalBc::Roller { normal } => {
                let unit_n = resolve_roller_normal(*normal, mesh_patch)?;
                if let Some(dof) = aligned_cartesian_dof(unit_n) {
                    bc_lines.push(format!("{}, {dof}, {dof}, 0.0", names.nset));
                } else if let Some(tr) = oblique_transforms.get(&p_spec.name) {
                    bc_lines.push(format!("{}, 1, 1, 0.0", tr.nset_name));
                }
            }
            MechanicalBc::Displacement { x, y, z } => {
                for (dof, opt_expr) in [(1usize, x), (2usize, y), (3usize, z)] {
                    let Some(expr) = opt_expr else {
                        continue;
                    };
                    if let Some(v) = expr.as_constant() {
                        bc_lines.push(format!("{}, {dof}, {dof}, {}", names.nset, fmt_f64(v)));
                    } else {
                        let compiled = expr.compile()?;
                        for &ni in &mesh_patch.node_indices {
                            let val = compiled.eval_at_checked(mesh.nodes[ni])?;
                            bc_lines.push(format!("{}, {dof}, {dof}, {}", ni + 1, fmt_f64(val)));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if !bc_lines.is_empty() || prev.any_mech_step {
        let _ = writeln!(inp, "*BOUNDARY{reset_op}");
        for line in &bc_lines {
            let _ = writeln!(inp, "{line}");
        }
    }

    // 2. Mechanical surface loads -> *DSLOAD (pressure) and consistent nodal *CLOAD (traction/force)
    let mut dsload_lines: Vec<String> = Vec::new();
    let mut nodal_forces: BTreeMap<usize, [f64; 3]> = BTreeMap::new();

    for (pname, load) in &lc.patch_loads {
        let mesh_patch = mesh.patch_by_name(pname).ok_or_else(|| {
            FeaError::Export(format!(
                "Load Case '{}' references missing mesh patch '{pname}'",
                lc.name
            ))
        })?;
        let names = &patch_names[pname];
        match load {
            MechanicalBc::Pressure { value } => {
                if let Some(p_const) = value.as_constant() {
                    dsload_lines.push(format!("{}, P, {}", names.surface, fmt_f64(p_const)));
                } else {
                    let compiled = value.compile()?;
                    for &fi in &mesh_patch.facet_indices {
                        let facet = &mesh.boundary_facets[fi];
                        let p_val = compiled.eval_at_checked(facet.centroid)?;
                        dsload_lines.push(format!(
                            "{}, P{}, {}",
                            facet.element + 1,
                            facet.local_face,
                            fmt_f64(p_val)
                        ));
                    }
                }
            }
            MechanicalBc::Traction { value } => {
                let compiled = value.compile()?;
                for &fi in &mesh_patch.facet_indices {
                    integrate_facet_traction(
                        &mesh.boundary_facets[fi],
                        &mesh.nodes,
                        &compiled,
                        &mut nodal_forces,
                    )?;
                }
            }
            MechanicalBc::Force { value } => {
                if mesh_patch.area_m2 <= 1e-18 {
                    return Err(FeaError::Export(format!(
                        "Boundary Patch '{pname}' has zero area; cannot distribute total force"
                    )));
                }
                let uniform_traction = CompiledVec3::Constant(scale3(*value, 1.0 / mesh_patch.area_m2));
                for &fi in &mesh_patch.facet_indices {
                    integrate_facet_traction(
                        &mesh.boundary_facets[fi],
                        &mesh.nodes,
                        &uniform_traction,
                        &mut nodal_forces,
                    )?;
                }
            }
            _ => {}
        }
    }

    if !dsload_lines.is_empty() {
        let _ = writeln!(inp, "*DSLOAD{reset_op}");
        for line in &dsload_lines {
            let _ = writeln!(inp, "{line}");
        }
        stats.n_dsload_entries += dsload_lines.len();
        prev.had_dsload = true;
    } else if prev.had_dsload {
        let _ = writeln!(inp, "*DSLOAD, OP=NEW");
        prev.had_dsload = false;
    }

    let mut cload_lines: Vec<String> = Vec::new();
    for (node_idx, f) in &nodal_forces {
        for (dof, &comp) in f.iter().enumerate() {
            if comp.abs() > 1e-30 {
                cload_lines.push(format!("{}, {}, {}", node_idx + 1, dof + 1, fmt_f64(comp)));
            }
        }
    }
    if !cload_lines.is_empty() {
        let _ = writeln!(inp, "*CLOAD{reset_op}");
        for line in &cload_lines {
            let _ = writeln!(inp, "{line}");
        }
        stats.n_cload_entries += cload_lines.len();
        prev.had_cload = true;
    } else if prev.had_cload {
        let _ = writeln!(inp, "*CLOAD, OP=NEW");
        prev.had_cload = false;
    }

    // 3. Body loads (*DLOAD: GRAV for gravity and density-normalized volumetric body_force)
    let mut dload_lines: Vec<String> = Vec::new();
    if let Some(g) = lc.body_load.gravity {
        let mag = norm3(g);
        if mag > 1e-30 {
            let dir = scale3(g, 1.0 / mag);
            dload_lines.push(format!(
                "EALL, GRAV, {}, {}, {}, {}",
                fmt_f64(mag),
                fmt_f64(dir[0]),
                fmt_f64(dir[1]),
                fmt_f64(dir[2])
            ));
        }
    }
    if let Some(ref bf) = lc.body_load.body_force {
        let rho = spec.material.density;
        if let Some(b_const) = bf.as_constant() {
            let mag = norm3(b_const);
            if mag > 1e-30 {
                let dir = scale3(b_const, 1.0 / mag);
                dload_lines.push(format!(
                    "EALL, GRAV, {}, {}, {}, {}",
                    fmt_f64(mag / rho),
                    fmt_f64(dir[0]),
                    fmt_f64(dir[1]),
                    fmt_f64(dir[2])
                ));
            }
        } else {
            let compiled = bf.compile()?;
            for ei in 0..mesh.n_elements() {
                let centroid = mesh.element_centroid(ei);
                let b_val = compiled.eval_at_checked(centroid)?;
                let mag = norm3(b_val);
                if mag > 1e-30 {
                    let dir = scale3(b_val, 1.0 / mag);
                    dload_lines.push(format!(
                        "{}, GRAV, {}, {}, {}, {}",
                        ei + 1,
                        fmt_f64(mag / rho),
                        fmt_f64(dir[0]),
                        fmt_f64(dir[1]),
                        fmt_f64(dir[2])
                    ));
                }
            }
        }
    }
    if !dload_lines.is_empty() {
        let _ = writeln!(inp, "*DLOAD{reset_op}");
        for line in &dload_lines {
            let _ = writeln!(inp, "{line}");
        }
        stats.n_dload_entries += dload_lines.len();
        prev.had_dload = true;
    } else if prev.had_dload {
        let _ = writeln!(inp, "*DLOAD, OP=NEW");
        prev.had_dload = false;
    }

    // 4. Prescribed temperature field for one-way thermo-elastic thermal stress (*TEMPERATURE)
    if let Some(temp_spec) = prescribed_temp {
        let t_ref = spec.effective_t_ref();
        let temp_op = if prev.had_temp_card { ", OP=NEW" } else { "" };
        let _ = writeln!(inp, "*TEMPERATURE{temp_op}");
        match temp_spec {
            PrescribedTempSpec::Absolute(expr) => {
                if let Some(t_val) = expr.as_constant() {
                    let _ = writeln!(inp, "NALL, {}", fmt_f64(t_val));
                } else {
                    let compiled = expr.compile()?;
                    for (ni, &pos) in mesh.nodes.iter().enumerate() {
                        let t_val = compiled.eval_at_checked(pos)?;
                        let _ = writeln!(inp, "{}, {}", ni + 1, fmt_f64(t_val));
                    }
                }
            }
            PrescribedTempSpec::DeltaT(expr) => {
                if let Some(dt_val) = expr.as_constant() {
                    let _ = writeln!(inp, "NALL, {}", fmt_f64(t_ref + dt_val));
                } else {
                    let compiled = expr.compile()?;
                    for (ni, &pos) in mesh.nodes.iter().enumerate() {
                        let dt_val = compiled.eval_at_checked(pos)?;
                        let _ = writeln!(inp, "{}, {}", ni + 1, fmt_f64(t_ref + dt_val));
                    }
                }
            }
        }
        prev.had_temp_card = true;
    } else if prev.had_temp_card && !follows_heat_transfer {
        let _ = writeln!(inp, "*TEMPERATURE, OP=NEW");
        let _ = writeln!(inp, "NALL, {}", fmt_f64(spec.effective_t_ref()));
        prev.had_temp_card = false;
    }

    // 5. Output requests (.frd binary/ASCII + .dat tabular)
    let _ = writeln!(inp, "*NODE FILE");
    let _ = writeln!(inp, "U, RF");
    let _ = writeln!(inp, "*EL FILE");
    let _ = writeln!(inp, "S, E");
    let _ = writeln!(inp, "*NODE PRINT, NSET=NALL");
    let _ = writeln!(inp, "U, RF");
    let _ = writeln!(inp, "*EL PRINT, ELSET=EALL");
    let _ = writeln!(inp, "S");
    let _ = writeln!(inp, "*END STEP");
    let _ = writeln!(inp);

    prev.any_mech_step = true;
    Ok(())
}

fn emit_thermal_step(
    inp: &mut String,
    spec: &CaseSpec,
    mesh: &ElementMesh,
    lc: &LoadCaseSpec,
    patch_names: &BTreeMap<String, PatchSetNames>,
    stats: &mut StepEmitStats,
    prev: &mut PriorStepLoadState,
) -> Result<()> {
    stats.n_steps += 1;
    let reset_op = if prev.any_therm_step { ", OP=NEW" } else { "" };

    let _ = writeln!(inp, "*STEP");
    let _ = writeln!(inp, "** Load Case: {} (Steady-State Heat Transfer)", lc.name);
    let _ = writeln!(inp, "*HEAT TRANSFER, STEADY STATE");
    let _ = writeln!(inp, "1.0, 1.0");

    let eff_bcs = effective_thermal_bcs(spec, lc);
    let mut temp_bc_lines: Vec<String> = Vec::new();
    let mut dflux_lines: Vec<String> = Vec::new();
    let mut film_lines: Vec<String> = Vec::new();

    for (pname, tbc) in eff_bcs {
        let mesh_patch = mesh.patch_by_name(pname).ok_or_else(|| {
            FeaError::Export(format!(
                "thermal Boundary Patch '{pname}' is missing from ElementMesh"
            ))
        })?;
        let names = &patch_names[pname];
        match tbc {
            ThermalBc::Temperature { value } => {
                if let Some(t_const) = value.as_constant() {
                    temp_bc_lines.push(format!("{}, 11, 11, {}", names.nset, fmt_f64(t_const)));
                } else {
                    let compiled = value.compile()?;
                    for &ni in &mesh_patch.node_indices {
                        let t_val = compiled.eval_at_checked(mesh.nodes[ni])?;
                        temp_bc_lines.push(format!("{}, 11, 11, {}", ni + 1, fmt_f64(t_val)));
                    }
                }
            }
            ThermalBc::HeatFlux { value } => {
                if let Some(q_const) = value.as_constant() {
                    dflux_lines.push(format!("{}, S, {}", names.surface, fmt_f64(q_const)));
                } else {
                    let compiled = value.compile()?;
                    for &fi in &mesh_patch.facet_indices {
                        let facet = &mesh.boundary_facets[fi];
                        let q_val = compiled.eval_at_checked(facet.centroid)?;
                        dflux_lines.push(format!(
                            "{}, S{}, {}",
                            facet.element + 1,
                            facet.local_face,
                            fmt_f64(q_val)
                        ));
                    }
                }
            }
            ThermalBc::Convection { h, t_inf } => {
                if let (Some(h_c), Some(t_c)) = (h.as_constant(), t_inf.as_constant()) {
                    // CalculiX *FILM argument order: surface/element, F[face], sink_temp (T_inf), film_coeff (h)
                    film_lines.push(format!(
                        "{}, F, {}, {}",
                        names.surface,
                        fmt_f64(t_c),
                        fmt_f64(h_c)
                    ));
                } else {
                    let ch = h.compile()?;
                    let ct = t_inf.compile()?;
                    for &fi in &mesh_patch.facet_indices {
                        let facet = &mesh.boundary_facets[fi];
                        let h_val = ch.eval_at_checked(facet.centroid)?;
                        let t_val = ct.eval_at_checked(facet.centroid)?;
                        film_lines.push(format!(
                            "{}, F{}, {}, {}",
                            facet.element + 1,
                            facet.local_face,
                            fmt_f64(t_val),
                            fmt_f64(h_val)
                        ));
                    }
                }
            }
        }
    }

    // Volumetric heat generation q_dot (W/m^3) -> *DFLUX BF
    if let Some(qdot) = lc
        .volumetric_heat_source
        .as_ref()
        .or(spec.thermal.volumetric_heat_source.as_ref())
    {
        if let Some(q_const) = qdot.as_constant() {
            dflux_lines.push(format!("EALL, BF, {}", fmt_f64(q_const)));
        } else {
            let compiled = qdot.compile()?;
            for ei in 0..mesh.n_elements() {
                let centroid = mesh.element_centroid(ei);
                let q_val = compiled.eval_at_checked(centroid)?;
                if q_val.abs() > 1e-30 {
                    dflux_lines.push(format!("{}, BF, {}", ei + 1, fmt_f64(q_val)));
                }
            }
        }
    }

    if !temp_bc_lines.is_empty() {
        let _ = writeln!(inp, "*BOUNDARY{reset_op}");
        for line in &temp_bc_lines {
            let _ = writeln!(inp, "{line}");
        }
    } else if prev.any_therm_step {
        let _ = writeln!(inp, "*BOUNDARY, OP=NEW");
    }

    if !dflux_lines.is_empty() {
        let _ = writeln!(inp, "*DFLUX{reset_op}");
        for line in &dflux_lines {
            let _ = writeln!(inp, "{line}");
        }
        stats.n_dflux_entries += dflux_lines.len();
        prev.had_dflux = true;
    } else if prev.had_dflux {
        let _ = writeln!(inp, "*DFLUX, OP=NEW");
        prev.had_dflux = false;
    }

    if !film_lines.is_empty() {
        let _ = writeln!(inp, "*FILM{reset_op}");
        for line in &film_lines {
            let _ = writeln!(inp, "{line}");
        }
        stats.n_film_entries += film_lines.len();
        prev.had_film = true;
    } else if prev.had_film {
        let _ = writeln!(inp, "*FILM, OP=NEW");
        prev.had_film = false;
    }

    let _ = writeln!(inp, "*NODE FILE");
    let _ = writeln!(inp, "NT");
    let _ = writeln!(inp, "*EL FILE");
    let _ = writeln!(inp, "HFL");
    let _ = writeln!(inp, "*NODE PRINT, NSET=NALL");
    let _ = writeln!(inp, "NT");
    let _ = writeln!(inp, "*EL PRINT, ELSET=EALL");
    let _ = writeln!(inp, "HFL");
    let _ = writeln!(inp, "*END STEP");
    let _ = writeln!(inp);

    prev.any_therm_step = true;
    Ok(())
}

/// Integrate exact consistent nodal forces `f_a = \int N_a(x) t(x) dA` over a surface facet
/// using `Tri3` / `Tri6` / `Quad4` / `Quad8` isoparametric shape functions and Gauss quadrature.
fn integrate_facet_traction(
    facet: &SurfaceFacet,
    nodes: &[[f64; 3]],
    traction: &CompiledVec3,
    nodal_forces: &mut BTreeMap<usize, [f64; 3]>,
) -> Result<()> {
    match facet.kind {
        FacetKind::Tri3 => {
            let a = nodes[facet.nodes[0]];
            let b = nodes[facet.nodes[1]];
            let c = nodes[facet.nodes[2]];
            let j = norm3(cross3(sub3(b, a), sub3(c, a)));
            for &([u, v], w) in &TRI_GAUSS_3 {
                let n = [1.0 - u - v, u, v];
                let pos = add3(
                    add3(scale3(a, n[0]), scale3(b, n[1])),
                    scale3(c, n[2]),
                );
                let t = traction.eval_at_checked(pos)?;
                let da = w * j;
                for (k, &nk) in n.iter().enumerate() {
                    let entry = nodal_forces.entry(facet.nodes[k]).or_insert([0.0; 3]);
                    let coeff = nk * da;
                    entry[0] += coeff * t[0];
                    entry[1] += coeff * t[1];
                    entry[2] += coeff * t[2];
                }
            }
        }
        FacetKind::Tri6 => {
            for &([u, v], w) in &TRI_GAUSS_3 {
                let (n, dn) = tri6_shape_and_derivs(u, v);
                let mut pos = [0.0; 3];
                let mut tu = [0.0; 3];
                let mut tv = [0.0; 3];
                for k in 0..6 {
                    let p = nodes[facet.nodes[k]];
                    pos = add3(pos, scale3(p, n[k]));
                    tu = add3(tu, scale3(p, dn[k][0]));
                    tv = add3(tv, scale3(p, dn[k][1]));
                }
                let da = w * norm3(cross3(tu, tv));
                let t = traction.eval_at_checked(pos)?;
                for (k, &nk) in n.iter().enumerate() {
                    let entry = nodal_forces.entry(facet.nodes[k]).or_insert([0.0; 3]);
                    let coeff = nk * da;
                    entry[0] += coeff * t[0];
                    entry[1] += coeff * t[1];
                    entry[2] += coeff * t[2];
                }
            }
        }
        FacetKind::Quad4 => {
            for &(xi, wx) in &GAUSS_1D_2 {
                for &(eta, wy) in &GAUSS_1D_2 {
                    let w = wx * wy;
                    let (n, dn) = quad4_shape_and_derivs(xi, eta);
                    let mut pos = [0.0; 3];
                    let mut t1 = [0.0; 3];
                    let mut t2 = [0.0; 3];
                    for k in 0..4 {
                        let p = nodes[facet.nodes[k]];
                        pos = add3(pos, scale3(p, n[k]));
                        t1 = add3(t1, scale3(p, dn[k][0]));
                        t2 = add3(t2, scale3(p, dn[k][1]));
                    }
                    let da = w * norm3(cross3(t1, t2));
                    let t = traction.eval_at_checked(pos)?;
                    for (k, &nk) in n.iter().enumerate() {
                        let entry = nodal_forces.entry(facet.nodes[k]).or_insert([0.0; 3]);
                        let coeff = nk * da;
                        entry[0] += coeff * t[0];
                        entry[1] += coeff * t[1];
                        entry[2] += coeff * t[2];
                    }
                }
            }
        }
        FacetKind::Quad8 => {
            for &(xi, wx) in &GAUSS_1D_3 {
                for &(eta, wy) in &GAUSS_1D_3 {
                    let w = wx * wy;
                    let (n, dn) = quad8_shape_and_derivs(xi, eta);
                    let mut pos = [0.0; 3];
                    let mut t1 = [0.0; 3];
                    let mut t2 = [0.0; 3];
                    for k in 0..8 {
                        let p = nodes[facet.nodes[k]];
                        pos = add3(pos, scale3(p, n[k]));
                        t1 = add3(t1, scale3(p, dn[k][0]));
                        t2 = add3(t2, scale3(p, dn[k][1]));
                    }
                    let da = w * norm3(cross3(t1, t2));
                    let t = traction.eval_at_checked(pos)?;
                    for (k, &nk) in n.iter().enumerate() {
                        let entry = nodal_forces.entry(facet.nodes[k]).or_insert([0.0; 3]);
                        let coeff = nk * da;
                        entry[0] += coeff * t[0];
                        entry[1] += coeff * t[1];
                        entry[2] += coeff * t[2];
                    }
                }
            }
        }
    }
    Ok(())
}

fn resolve_roller_normal(explicit: Option<[f64; 3]>, patch: &MeshPatchGroup) -> Result<[f64; 3]> {
    let raw = explicit.unwrap_or(patch.avg_normal);
    let unit = normalize3(raw);
    if norm3(unit) <= 0.5 {
        return Err(FeaError::Export(format!(
            "roller Boundary Patch '{}' has degenerate normal vector",
            patch.name
        )));
    }
    Ok(unit)
}

fn aligned_cartesian_dof(unit_n: [f64; 3]) -> Option<usize> {
    for (axis, &c) in unit_n.iter().enumerate() {
        if (c.abs() - 1.0).abs() < 1e-6 {
            return Some(axis + 1);
        }
    }
    None
}

fn orthogonal_unit_vector(unit_n: [f64; 3]) -> [f64; 3] {
    let ref_axis = if unit_n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let proj = scale3(unit_n, dot3(ref_axis, unit_n));
    normalize3(sub3(ref_axis, proj))
}

fn sanitize_ccx_ident(name: &str, prefix: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_uppercase());
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        prefix.to_string()
    } else if trimmed.as_bytes()[0].is_ascii_digit() {
        format!("{prefix}_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

fn write_element_row(out: &mut String, elem_id_1based: usize, conn_0based: &[usize]) {
    // CalculiX supports at most 16 entries per line (element ID + up to 15 nodes on line 1,
    // trailing comma to continue onto subsequent lines).
    let mut entries: Vec<usize> = Vec::with_capacity(conn_0based.len() + 1);
    entries.push(elem_id_1based);
    for &ni in conn_0based {
        entries.push(ni + 1);
    }
    let chunks: Vec<&[usize]> = entries.chunks(16).collect();
    for (ci, chunk) in chunks.iter().enumerate() {
        for (j, &id) in chunk.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{id}");
        }
        if ci + 1 < chunks.len() {
            out.push(',');
        }
        out.push('\n');
    }
}

fn write_id_list_wrapped(out: &mut String, ids: &[usize], per_line: usize) {
    let width = per_line.max(1);
    for chunk in ids.chunks(width) {
        for (j, &id) in chunk.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{id}");
        }
        out.push('\n');
    }
}

fn fmt_f64(v: f64) -> String {
    if !v.is_finite() {
        return "0.0".to_string();
    }
    if v == 0.0 {
        return "0.0".to_string();
    }
    let av = v.abs();
    if (1e-3..1e6).contains(&av) {
        let mut s = format!("{v:.10}");
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.push('0');
            }
        }
        if s == "-0.0" {
            "0.0".to_string()
        } else {
            s
        }
    } else {
        format!("{v:.12e}")
    }
}
