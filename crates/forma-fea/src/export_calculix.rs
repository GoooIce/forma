//! Compiler-free CalculiX (`ccx`) Abaqus-compatible `.inp` deck and run-bundle exporter.
//!
//! Exports clean, deterministic SI-unit `.inp` decks directly from `(&CaseSpec, &ElementMesh)`
//! for `C3D10`, `C3D8`, `C3D20`, and `C3D4` meshes across structural, steady-state thermal,
//! coupled steady-state thermo-elastic (`*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE`),
//! prescribed-temperature thermo-elastic, and multi-`Load Case` analyses. Any spatially varying
//! `Physics Hook` is discretized directly into static `*DLOAD` (per-element face pressures &
//! body loads), `*DSLOAD` (uniform surface pressures), consistent nodal `*CLOAD`, `*DFLUX`,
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
    locked_dofs: usize,
}

#[derive(Default)]
struct RollerPlan {
    transforms: Vec<ObliqueTransform>,
    transformed_nodes: BTreeSet<usize>,
    fully_fixed_roller_nodes_1based: Vec<usize>,
    cartesian_roller_subsets: BTreeMap<String, (String, Vec<usize>)>,
}

struct StepEmitCtx<'a> {
    spec: &'a CaseSpec,
    mesh: &'a ElementMesh,
    patch_names: &'a BTreeMap<String, PatchSetNames>,
    roller_plan: &'a RollerPlan,
}

struct StepEmitState<'a> {
    inp: &'a mut String,
    stats: &'a mut StepEmitStats,
    prev: &'a mut PriorStepLoadState,
}

fn quantize_unit_vec(v: [f64; 3]) -> [i64; 3] {
    [
        (v[0] * 1.0e6).round() as i64,
        (v[1] * 1.0e6).round() as i64,
        (v[2] * 1.0e6).round() as i64,
    ]
}

fn build_roller_plan(
    spec: &CaseSpec,
    mesh: &ElementMesh,
    patch_names: &BTreeMap<String, PatchSetNames>,
) -> Result<RollerPlan> {
    let mut fixed_nodes: BTreeSet<usize> = BTreeSet::new();
    let mut roller_patches: Vec<(&str, [f64; 3], Option<usize>, &MeshPatchGroup)> = Vec::new();
    let mut oblique_nodes: BTreeSet<usize> = BTreeSet::new();

    for p_spec in &spec.patches {
        let Some(ref constraint) = p_spec.constraint else {
            continue;
        };
        let mesh_patch = mesh.patch_by_name(&p_spec.name).ok_or_else(|| {
            FeaError::Export(format!("missing mesh patch '{}'", p_spec.name))
        })?;
        match constraint {
            MechanicalBc::Fixed => {
                fixed_nodes.extend(mesh_patch.node_indices.iter().copied());
            }
            MechanicalBc::Roller { normal } => {
                let unit_n = resolve_roller_normal(*normal, mesh_patch)?;
                let cart_dof = aligned_cartesian_dof(unit_n);
                if cart_dof.is_none() {
                    oblique_nodes.extend(mesh_patch.node_indices.iter().copied());
                }
                roller_patches.push((p_spec.name.as_str(), unit_n, cart_dof, mesh_patch));
            }
            _ => {}
        }
    }

    if oblique_nodes.is_empty() {
        return Ok(RollerPlan::default());
    }

    // Build reverse lookup for nodes on Displacement patches to validate/combine with oblique rollers.
    let mut disp_patches: Vec<(&str, &MechanicalBc, BTreeSet<usize>)> = Vec::new();
    for p_spec in &spec.patches {
        if let Some(bc @ MechanicalBc::Displacement { .. }) = &p_spec.constraint {
            let mesh_patch = mesh.patch_by_name(&p_spec.name).ok_or_else(|| {
                FeaError::Export(format!("missing mesh patch '{}'", p_spec.name))
            })?;
            let nodes: BTreeSet<usize> = mesh_patch.node_indices.iter().copied().collect();
            disp_patches.push((p_spec.name.as_str(), bc, nodes));
        }
    }

    let roller_node_sets: Vec<BTreeSet<usize>> = roller_patches
        .iter()
        .map(|(_, _, _, mp)| mp.node_indices.iter().copied().collect())
        .collect();

    type TransformGroupKey = ([i64; 3], [i64; 3], usize);
    struct TransformGroupAccum {
        axis1: [f64; 3],
        axis2: [f64; 3],
        locked_dofs: usize,
        nodes_1based: Vec<usize>,
        oblique_patches: BTreeSet<String>,
    }

    let mut groups: BTreeMap<TransformGroupKey, TransformGroupAccum> = BTreeMap::new();
    let mut transformed_nodes: BTreeSet<usize> = BTreeSet::new();
    let mut fully_fixed_roller_nodes_1based: Vec<usize> = Vec::new();

    for &ni in &oblique_nodes {
        if fixed_nodes.contains(&ni) {
            continue;
        }
        let mut incident_normals: Vec<[f64; 3]> = Vec::new();
        let mut incident_oblique_patches: BTreeSet<String> = BTreeSet::new();
        for ((pname, unit_n, cart_dof, _), node_set) in
            roller_patches.iter().zip(roller_node_sets.iter())
        {
            if node_set.contains(&ni) {
                incident_normals.push(*unit_n);
                if cart_dof.is_none() {
                    incident_oblique_patches.insert((*pname).to_string());
                }
            }
        }
        for (pname, bc, node_set) in &disp_patches {
            if !node_set.contains(&ni) {
                continue;
            }
            if let MechanicalBc::Displacement { x, y, z } = bc {
                let axes = [([1.0, 0.0, 0.0], x), ([0.0, 1.0, 0.0], y), ([0.0, 0.0, 1.0], z)];
                for (axis_vec, opt_expr) in axes {
                    let Some(expr) = opt_expr else {
                        continue;
                    };
                    if expr.as_constant() == Some(0.0) {
                        incident_normals.push(axis_vec);
                    } else {
                        return Err(FeaError::Export(format!(
                            "node {} shares an oblique roller with non-zero or spatial displacement on patch '{pname}'; CalculiX *TRANSFORM cannot combine global non-zero displacement on an oblique-roller node",
                            ni + 1
                        )));
                    }
                }
            }
        }

        // Gram-Schmidt orthonormalization of all incident constraint normals on node `ni`.
        let mut basis: Vec<[f64; 3]> = Vec::new();
        for n in incident_normals {
            let mut v = n;
            for b in &basis {
                v = sub3(v, scale3(*b, dot3(v, *b)));
            }
            let len = norm3(v);
            if len > 1e-6 {
                basis.push(scale3(v, 1.0 / len));
            }
        }

        if basis.len() >= 3 {
            fully_fixed_roller_nodes_1based.push(ni + 1);
            continue;
        }
        if basis.is_empty() {
            continue;
        }
        let axis1 = basis[0];
        let axis2 = if basis.len() == 2 {
            basis[1]
        } else {
            orthogonal_unit_vector(axis1)
        };
        let locked_dofs = basis.len();
        let key = (quantize_unit_vec(axis1), quantize_unit_vec(axis2), locked_dofs);
        let entry = groups.entry(key).or_insert_with(|| TransformGroupAccum {
            axis1,
            axis2,
            locked_dofs,
            nodes_1based: Vec::new(),
            oblique_patches: BTreeSet::new(),
        });
        entry.nodes_1based.push(ni + 1);
        entry.oblique_patches.extend(incident_oblique_patches);
        transformed_nodes.insert(ni);
    }

    let mut used_tr_names: BTreeSet<String> = BTreeSet::new();
    let mut shared_counter = 1usize;
    let mut transforms = Vec::with_capacity(groups.len());
    for accum in groups.into_values() {
        let base_name = if accum.locked_dofs == 1 && accum.oblique_patches.len() == 1 {
            let pname = accum.oblique_patches.iter().next().map(String::as_str).unwrap_or("OBL");
            let set_stem = patch_names
                .get(pname)
                .and_then(|pn| pn.nset.strip_prefix("PATCH_"))
                .unwrap_or(pname);
            format!("TR_{set_stem}")
        } else {
            let name = format!("TR_SHARED_{shared_counter}");
            shared_counter += 1;
            name
        };
        let mut unique = base_name.clone();
        let mut suffix = 2usize;
        while !used_tr_names.insert(unique.clone()) {
            unique = format!("{base_name}_{suffix}");
            suffix += 1;
        }
        transforms.push(ObliqueTransform {
            nset_name: unique,
            nodes_1based: accum.nodes_1based,
            axis1: accum.axis1,
            axis2: accum.axis2,
            locked_dofs: accum.locked_dofs,
        });
    }

    let mut cartesian_roller_subsets = BTreeMap::new();
    for (pname, _unit_n, cart_dof, mesh_patch) in &roller_patches {
        if cart_dof.is_none() {
            continue;
        }
        if mesh_patch
            .node_indices
            .iter()
            .any(|ni| transformed_nodes.contains(ni))
        {
            let untransformed: Vec<usize> = mesh_patch
                .node_indices
                .iter()
                .copied()
                .filter(|ni| !transformed_nodes.contains(ni))
                .map(|ni| ni + 1)
                .collect();
            let sub_name = format!("{}_CART", patch_names[*pname].nset);
            cartesian_roller_subsets.insert((*pname).to_string(), (sub_name, untransformed));
        }
    }

    Ok(RollerPlan {
        transforms,
        transformed_nodes,
        fully_fixed_roller_nodes_1based,
        cartesian_roller_subsets,
    })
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

    // Pre-scan mechanical constraints for oblique rollers (including shared/intersecting edges).
    let roller_plan = build_roller_plan(spec, mesh, &patch_names)?;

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

    // 5. Local coordinate transforms for oblique rollers (including shared-node rank-2/3 frames)
    for tr in &roller_plan.transforms {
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
    if !roller_plan.fully_fixed_roller_nodes_1based.is_empty() {
        let _ = writeln!(inp, "*NSET, NSET=ROLLER_LOCKED");
        write_id_list_wrapped(&mut inp, &roller_plan.fully_fixed_roller_nodes_1based, 16);
        let _ = writeln!(inp);
    }
    for (sub_nset, nodes) in roller_plan.cartesian_roller_subsets.values() {
        if !nodes.is_empty() {
            let _ = writeln!(inp, "*NSET, NSET={sub_nset}");
            write_id_list_wrapped(&mut inp, nodes, 16);
            let _ = writeln!(inp);
        }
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
    let ctx = StepEmitCtx {
        spec,
        mesh,
        patch_names: &patch_names,
        roller_plan: &roller_plan,
    };
    let mut state = StepEmitState {
        inp: &mut inp,
        stats: &mut stats,
        prev: &mut prev_state,
    };

    for lc in &spec.load_cases {
        match spec.mode {
            AnalysisMode::Structural => {
                emit_static_step(&ctx, lc, None, &mut state)?;
            }
            AnalysisMode::Thermal => {
                emit_thermal_step(&ctx, lc, &mut state)?;
            }
            AnalysisMode::ThermoElastic => {
                let eff_thermal_bcs = effective_thermal_bcs(spec, lc);
                let eff_qdot = lc
                    .volumetric_heat_source
                    .as_ref()
                    .or(spec.thermal.volumetric_heat_source.as_ref());
                let prescribed_temp = resolve_prescribed_temperature(spec, lc);

                let need_conduction = !eff_thermal_bcs.is_empty() || eff_qdot.is_some();
                if need_conduction && prescribed_temp.is_none() {
                    emit_thermo_elastic_step(&ctx, lc, &mut state)?;
                } else {
                    emit_static_step(&ctx, lc, prescribed_temp, &mut state)?;
                }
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
        n_transform_sets: roller_plan.transforms.len(),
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

fn collect_mechanical_boundaries(ctx: &StepEmitCtx<'_>) -> Result<Vec<String>> {
    let mut bc_lines: Vec<String> = Vec::new();
    for p_spec in &ctx.spec.patches {
        let Some(ref constraint) = p_spec.constraint else {
            continue;
        };
        let mesh_patch = ctx.mesh.patch_by_name(&p_spec.name).ok_or_else(|| {
            FeaError::Export(format!("missing mesh patch '{}'", p_spec.name))
        })?;
        let names = &ctx.patch_names[&p_spec.name];
        match constraint {
            MechanicalBc::Fixed => {
                bc_lines.push(format!("{}, 1, 3, 0.0", names.nset));
            }
            MechanicalBc::Roller { normal } => {
                let unit_n = resolve_roller_normal(*normal, mesh_patch)?;
                if let Some(dof) = aligned_cartesian_dof(unit_n) {
                    if let Some((sub_nset, nodes)) =
                        ctx.roller_plan.cartesian_roller_subsets.get(&p_spec.name)
                    {
                        if !nodes.is_empty() {
                            bc_lines.push(format!("{sub_nset}, {dof}, {dof}, 0.0"));
                        }
                    } else {
                        bc_lines.push(format!("{}, {dof}, {dof}, 0.0", names.nset));
                    }
                }
            }
            MechanicalBc::Displacement { x, y, z } => {
                let any_transformed = mesh_patch
                    .node_indices
                    .iter()
                    .any(|ni| ctx.roller_plan.transformed_nodes.contains(ni));
                for (dof, opt_expr) in [(1usize, x), (2usize, y), (3usize, z)] {
                    let Some(expr) = opt_expr else {
                        continue;
                    };
                    if let Some(v) = expr.as_constant() {
                        if !any_transformed {
                            bc_lines.push(format!("{}, {dof}, {dof}, {}", names.nset, fmt_f64(v)));
                        } else {
                            for &ni in &mesh_patch.node_indices {
                                if !ctx.roller_plan.transformed_nodes.contains(&ni) {
                                    bc_lines.push(format!(
                                        "{}, {dof}, {dof}, {}",
                                        ni + 1,
                                        fmt_f64(v)
                                    ));
                                }
                            }
                        }
                    } else {
                        let compiled = expr.compile()?;
                        for &ni in &mesh_patch.node_indices {
                            if !ctx.roller_plan.transformed_nodes.contains(&ni) {
                                let val = compiled.eval_at_checked(ctx.mesh.nodes[ni])?;
                                bc_lines
                                    .push(format!("{}, {dof}, {dof}, {}", ni + 1, fmt_f64(val)));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for tr in &ctx.roller_plan.transforms {
        bc_lines.push(format!("{}, 1, {}, 0.0", tr.nset_name, tr.locked_dofs));
    }
    if !ctx.roller_plan.fully_fixed_roller_nodes_1based.is_empty() {
        bc_lines.push("ROLLER_LOCKED, 1, 3, 0.0".to_string());
    }
    Ok(bc_lines)
}

struct MechanicalLoadCards {
    dsload_lines: Vec<String>,
    cload_lines: Vec<String>,
    dload_lines: Vec<String>,
}

fn collect_mechanical_loads(
    ctx: &StepEmitCtx<'_>,
    lc: &LoadCaseSpec,
) -> Result<MechanicalLoadCards> {
    // Surface loads:
    // - Uniform patch pressure -> *DSLOAD (`SURF_<patch>, P, <val>`)
    // - Spatially varying per-element face pressure -> *DLOAD (`<elem_id>, P<face>, <val>`)
    // - Traction & total force -> consistent nodal *CLOAD
    let mut dsload_lines: Vec<String> = Vec::new();
    let mut dload_lines: Vec<String> = Vec::new();
    let mut nodal_forces: BTreeMap<usize, [f64; 3]> = BTreeMap::new();

    for (pname, load) in &lc.patch_loads {
        let mesh_patch = ctx.mesh.patch_by_name(pname).ok_or_else(|| {
            FeaError::Export(format!(
                "Load Case '{}' references missing mesh patch '{pname}'",
                lc.name
            ))
        })?;
        let names = &ctx.patch_names[pname];
        match load {
            MechanicalBc::Pressure { value } => {
                if let Some(p_const) = value.as_constant() {
                    dsload_lines.push(format!("{}, P, {}", names.surface, fmt_f64(p_const)));
                } else {
                    let compiled = value.compile()?;
                    for &fi in &mesh_patch.facet_indices {
                        let facet = &ctx.mesh.boundary_facets[fi];
                        let p_val = compiled.eval_at_checked(facet.centroid)?;
                        dload_lines.push(format!(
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
                        &ctx.mesh.boundary_facets[fi],
                        &ctx.mesh.nodes,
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
                let uniform_traction =
                    CompiledVec3::Constant(scale3(*value, 1.0 / mesh_patch.area_m2));
                for &fi in &mesh_patch.facet_indices {
                    integrate_facet_traction(
                        &ctx.mesh.boundary_facets[fi],
                        &ctx.mesh.nodes,
                        &uniform_traction,
                        &mut nodal_forces,
                    )?;
                }
            }
            _ => {}
        }
    }

    let mut cload_lines: Vec<String> = Vec::new();
    for (node_idx, f) in &nodal_forces {
        for (dof, &comp) in f.iter().enumerate() {
            if comp.abs() > 1e-30 {
                cload_lines.push(format!("{}, {}, {}", node_idx + 1, dof + 1, fmt_f64(comp)));
            }
        }
    }

    // Body loads (*DLOAD: GRAV for gravity and density-normalized volumetric body_force)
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
        let rho = ctx.spec.material.density;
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
            for ei in 0..ctx.mesh.n_elements() {
                let centroid = ctx.mesh.element_centroid(ei);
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

    Ok(MechanicalLoadCards {
        dsload_lines,
        cload_lines,
        dload_lines,
    })
}

fn write_mechanical_load_cards(
    loads: &MechanicalLoadCards,
    reset_op: &str,
    state: &mut StepEmitState<'_>,
) {
    if !loads.dsload_lines.is_empty() {
        let _ = writeln!(state.inp, "*DSLOAD{reset_op}");
        for line in &loads.dsload_lines {
            let _ = writeln!(state.inp, "{line}");
        }
        state.stats.n_dsload_entries += loads.dsload_lines.len();
        state.prev.had_dsload = true;
    } else if state.prev.had_dsload {
        let _ = writeln!(state.inp, "*DSLOAD, OP=NEW");
        state.prev.had_dsload = false;
    }

    if !loads.cload_lines.is_empty() {
        let _ = writeln!(state.inp, "*CLOAD{reset_op}");
        for line in &loads.cload_lines {
            let _ = writeln!(state.inp, "{line}");
        }
        state.stats.n_cload_entries += loads.cload_lines.len();
        state.prev.had_cload = true;
    } else if state.prev.had_cload {
        let _ = writeln!(state.inp, "*CLOAD, OP=NEW");
        state.prev.had_cload = false;
    }

    if !loads.dload_lines.is_empty() {
        let _ = writeln!(state.inp, "*DLOAD{reset_op}");
        for line in &loads.dload_lines {
            let _ = writeln!(state.inp, "{line}");
        }
        state.stats.n_dload_entries += loads.dload_lines.len();
        state.prev.had_dload = true;
    } else if state.prev.had_dload {
        let _ = writeln!(state.inp, "*DLOAD, OP=NEW");
        state.prev.had_dload = false;
    }
}

struct ThermalCards {
    temp_bc_lines: Vec<String>,
    dflux_lines: Vec<String>,
    film_lines: Vec<String>,
}

fn collect_thermal_cards(ctx: &StepEmitCtx<'_>, lc: &LoadCaseSpec) -> Result<ThermalCards> {
    let eff_bcs = effective_thermal_bcs(ctx.spec, lc);
    let mut temp_bc_lines: Vec<String> = Vec::new();
    let mut dflux_lines: Vec<String> = Vec::new();
    let mut film_lines: Vec<String> = Vec::new();

    for (pname, tbc) in eff_bcs {
        let mesh_patch = ctx.mesh.patch_by_name(pname).ok_or_else(|| {
            FeaError::Export(format!(
                "thermal Boundary Patch '{pname}' is missing from ElementMesh"
            ))
        })?;
        let names = &ctx.patch_names[pname];
        match tbc {
            ThermalBc::Temperature { value } => {
                if let Some(t_const) = value.as_constant() {
                    temp_bc_lines.push(format!("{}, 11, 11, {}", names.nset, fmt_f64(t_const)));
                } else {
                    let compiled = value.compile()?;
                    for &ni in &mesh_patch.node_indices {
                        let t_val = compiled.eval_at_checked(ctx.mesh.nodes[ni])?;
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
                        let facet = &ctx.mesh.boundary_facets[fi];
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
                        let facet = &ctx.mesh.boundary_facets[fi];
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
        .or(ctx.spec.thermal.volumetric_heat_source.as_ref())
    {
        if let Some(q_const) = qdot.as_constant() {
            dflux_lines.push(format!("EALL, BF, {}", fmt_f64(q_const)));
        } else {
            let compiled = qdot.compile()?;
            for ei in 0..ctx.mesh.n_elements() {
                let centroid = ctx.mesh.element_centroid(ei);
                let q_val = compiled.eval_at_checked(centroid)?;
                if q_val.abs() > 1e-30 {
                    dflux_lines.push(format!("{}, BF, {}", ei + 1, fmt_f64(q_val)));
                }
            }
        }
    }

    Ok(ThermalCards {
        temp_bc_lines,
        dflux_lines,
        film_lines,
    })
}

fn write_thermal_load_cards(
    cards: &ThermalCards,
    reset_op: &str,
    state: &mut StepEmitState<'_>,
) {
    if !cards.dflux_lines.is_empty() {
        let _ = writeln!(state.inp, "*DFLUX{reset_op}");
        for line in &cards.dflux_lines {
            let _ = writeln!(state.inp, "{line}");
        }
        state.stats.n_dflux_entries += cards.dflux_lines.len();
        state.prev.had_dflux = true;
    } else if state.prev.had_dflux {
        let _ = writeln!(state.inp, "*DFLUX, OP=NEW");
        state.prev.had_dflux = false;
    }

    if !cards.film_lines.is_empty() {
        let _ = writeln!(state.inp, "*FILM{reset_op}");
        for line in &cards.film_lines {
            let _ = writeln!(state.inp, "{line}");
        }
        state.stats.n_film_entries += cards.film_lines.len();
        state.prev.had_film = true;
    } else if state.prev.had_film {
        let _ = writeln!(state.inp, "*FILM, OP=NEW");
        state.prev.had_film = false;
    }
}

fn emit_static_step(
    ctx: &StepEmitCtx<'_>,
    lc: &LoadCaseSpec,
    prescribed_temp: Option<PrescribedTempSpec<'_>>,
    state: &mut StepEmitState<'_>,
) -> Result<()> {
    state.stats.n_steps += 1;
    let any_prev = state.prev.any_mech_step || state.prev.any_therm_step;
    let reset_op = if any_prev { ", OP=NEW" } else { "" };

    let _ = writeln!(state.inp, "*STEP");
    let _ = writeln!(state.inp, "** Load Case: {} (Static Structural)", lc.name);
    if let Some(ref desc) = lc.description {
        let _ = writeln!(state.inp, "** Description: {desc}");
    }
    let _ = writeln!(state.inp, "*STATIC");

    let bc_lines = collect_mechanical_boundaries(ctx)?;
    if !bc_lines.is_empty() || any_prev {
        let _ = writeln!(state.inp, "*BOUNDARY{reset_op}");
        for line in &bc_lines {
            let _ = writeln!(state.inp, "{line}");
        }
    }

    let loads = collect_mechanical_loads(ctx, lc)?;
    write_mechanical_load_cards(&loads, reset_op, state);

    // Prescribed temperature field for direct delta_t / temperature thermal stress (*TEMPERATURE)
    if let Some(temp_spec) = prescribed_temp {
        let t_ref = ctx.spec.effective_t_ref();
        let temp_op = if state.prev.had_temp_card { ", OP=NEW" } else { "" };
        let _ = writeln!(state.inp, "*TEMPERATURE{temp_op}");
        match temp_spec {
            PrescribedTempSpec::Absolute(expr) => {
                if let Some(t_val) = expr.as_constant() {
                    let _ = writeln!(state.inp, "NALL, {}", fmt_f64(t_val));
                } else {
                    let compiled = expr.compile()?;
                    for (ni, &pos) in ctx.mesh.nodes.iter().enumerate() {
                        let t_val = compiled.eval_at_checked(pos)?;
                        let _ = writeln!(state.inp, "{}, {}", ni + 1, fmt_f64(t_val));
                    }
                }
            }
            PrescribedTempSpec::DeltaT(expr) => {
                if let Some(dt_val) = expr.as_constant() {
                    let _ = writeln!(state.inp, "NALL, {}", fmt_f64(t_ref + dt_val));
                } else {
                    let compiled = expr.compile()?;
                    for (ni, &pos) in ctx.mesh.nodes.iter().enumerate() {
                        let dt_val = compiled.eval_at_checked(pos)?;
                        let _ = writeln!(state.inp, "{}, {}", ni + 1, fmt_f64(t_ref + dt_val));
                    }
                }
            }
        }
        state.prev.had_temp_card = true;
    } else if state.prev.had_temp_card {
        let _ = writeln!(state.inp, "*TEMPERATURE, OP=NEW");
        let _ = writeln!(state.inp, "NALL, {}", fmt_f64(ctx.spec.effective_t_ref()));
        state.prev.had_temp_card = false;
    }

    let _ = writeln!(state.inp, "*NODE FILE");
    let _ = writeln!(state.inp, "U, RF");
    let _ = writeln!(state.inp, "*EL FILE");
    let _ = writeln!(state.inp, "S, E");
    let _ = writeln!(state.inp, "*NODE PRINT, NSET=NALL");
    let _ = writeln!(state.inp, "U, RF");
    let _ = writeln!(state.inp, "*EL PRINT, ELSET=EALL");
    let _ = writeln!(state.inp, "S");
    let _ = writeln!(state.inp, "*END STEP");
    let _ = writeln!(state.inp);

    state.prev.any_mech_step = true;
    Ok(())
}

fn emit_thermal_step(
    ctx: &StepEmitCtx<'_>,
    lc: &LoadCaseSpec,
    state: &mut StepEmitState<'_>,
) -> Result<()> {
    state.stats.n_steps += 1;
    let reset_op = if state.prev.any_therm_step { ", OP=NEW" } else { "" };

    let _ = writeln!(state.inp, "*STEP");
    let _ = writeln!(
        state.inp,
        "** Load Case: {} (Steady-State Heat Transfer)",
        lc.name
    );
    let _ = writeln!(state.inp, "*HEAT TRANSFER, STEADY STATE");
    let _ = writeln!(state.inp, "1.0, 1.0");

    let cards = collect_thermal_cards(ctx, lc)?;
    if !cards.temp_bc_lines.is_empty() {
        let _ = writeln!(state.inp, "*BOUNDARY{reset_op}");
        for line in &cards.temp_bc_lines {
            let _ = writeln!(state.inp, "{line}");
        }
    } else if state.prev.any_therm_step {
        let _ = writeln!(state.inp, "*BOUNDARY, OP=NEW");
    }

    write_thermal_load_cards(&cards, reset_op, state);

    let _ = writeln!(state.inp, "*NODE FILE");
    let _ = writeln!(state.inp, "NT");
    let _ = writeln!(state.inp, "*EL FILE");
    let _ = writeln!(state.inp, "HFL");
    let _ = writeln!(state.inp, "*NODE PRINT, NSET=NALL");
    let _ = writeln!(state.inp, "NT");
    let _ = writeln!(state.inp, "*EL PRINT, ELSET=EALL");
    let _ = writeln!(state.inp, "HFL");
    let _ = writeln!(state.inp, "*END STEP");
    let _ = writeln!(state.inp);

    state.prev.any_therm_step = true;
    Ok(())
}

/// Emit a native CalculiX `*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE` step so
/// steady-state nodal temperatures solved in the thermal pass automatically drive thermal
/// strains against `*EXPANSION, ZERO=<t_ref>` in the structural pass.
fn emit_thermo_elastic_step(
    ctx: &StepEmitCtx<'_>,
    lc: &LoadCaseSpec,
    state: &mut StepEmitState<'_>,
) -> Result<()> {
    state.stats.n_steps += 1;
    let any_prev = state.prev.any_mech_step || state.prev.any_therm_step;
    let reset_op = if any_prev { ", OP=NEW" } else { "" };

    let _ = writeln!(state.inp, "*STEP");
    let _ = writeln!(
        state.inp,
        "** Load Case: {} (Steady-State Uncoupled Temperature-Displacement)",
        lc.name
    );
    if let Some(ref desc) = lc.description {
        let _ = writeln!(state.inp, "** Description: {desc}");
    }
    let _ = writeln!(state.inp, "*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE");
    let _ = writeln!(state.inp, "1.0, 1.0");

    // Combine mechanical constraints (DOFs 1..3) and thermal Dirichlet BCs (DOF 11) in one
    // *BOUNDARY card so OP=NEW on multi-Load-Case decks never clears the other physics set.
    let mut bc_lines = collect_mechanical_boundaries(ctx)?;
    let thermal_cards = collect_thermal_cards(ctx, lc)?;
    bc_lines.extend(thermal_cards.temp_bc_lines.iter().cloned());
    if !bc_lines.is_empty() || any_prev {
        let _ = writeln!(state.inp, "*BOUNDARY{reset_op}");
        for line in &bc_lines {
            let _ = writeln!(state.inp, "{line}");
        }
    }

    let mech_loads = collect_mechanical_loads(ctx, lc)?;
    write_mechanical_load_cards(&mech_loads, reset_op, state);
    write_thermal_load_cards(&thermal_cards, reset_op, state);

    let _ = writeln!(state.inp, "*NODE FILE");
    let _ = writeln!(state.inp, "U, NT, RF");
    let _ = writeln!(state.inp, "*EL FILE");
    let _ = writeln!(state.inp, "S, E, HFL");
    let _ = writeln!(state.inp, "*NODE PRINT, NSET=NALL");
    let _ = writeln!(state.inp, "U, NT, RF");
    let _ = writeln!(state.inp, "*EL PRINT, ELSET=EALL");
    let _ = writeln!(state.inp, "S, HFL");
    let _ = writeln!(state.inp, "*END STEP");
    let _ = writeln!(state.inp);

    state.prev.any_mech_step = true;
    state.prev.any_therm_step = true;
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
