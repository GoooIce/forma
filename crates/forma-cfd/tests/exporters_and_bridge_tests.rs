use forma_cfd::bridge::{
    execute_verify, is_tool_available, plan_verify, BridgeMode, SshConfig, VerifyBackend,
    VerifyRequest,
};
use forma_cfd::case_spec::{CaseSpec, PatchKind};
use forma_cfd::export_fluent::{
    export_fluent_bundle, export_fluent_msh_string, export_fluent_msh_string_with_spec,
    validate_fluent_msh,
};
use forma_cfd::export_openfoam::{export_openfoam_case, validate_openfoam_case};
use forma_cfd::mesher::{generate_volume_mesh, MeshOutcome};
use forma_cfd::patches::bind_case_geometry;
use forma_cfd::physics_hook::{CompiledHookSet, HookVariant};
use forma_cfd::udf_lint::lint_fluent_udf;
use forma_cfd::volume_mesh::{CellKind, MeshPatch, VolumeMesh};
use forma_core::import::read_stl_bytes;
use std::collections::BTreeSet;
use std::time::{SystemTime, UNIX_EPOCH};

fn duct_case_toml() -> &'static str {
    r#"
name = "heated_duct"
unit = "m"

[geometry]
script = """
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces=min_x)
  | tag("outlet", faces=max_x)
  | tag("heated_wall", faces=min_z)
"""

[fluid]
name = "water"
density = 998.0
viscosity = 0.001
specific_heat = 4182.0
thermal_conductivity = 0.6

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.1, 0.0, 0.0]
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "heated_wall"
kind = "wall"
heat_flux = 5000.0

[mesh]
strategy = "structured"
divisions = [6, 3, 3]
"#
}

fn pipe_case_toml() -> &'static str {
    r#"
name = "poiseuille_pipe"
unit = "m"

[geometry]
script = """
pipe = cyl(0.01, 0.1)
  | tag("inlet", faces=min_z)
  | tag("outlet", faces=max_z)
"""

[fluid]
name = "water"
density = 1000.0
viscosity = 0.001

[[patches]]
name = "inlet"
kind = "inlet"
velocity_magnitude = 0.05

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[mesh]
strategy = "structured"
radial_divisions = 2
circumferential_divisions = 12
axial_divisions = 4
"#
}

fn pressure_inlet_tet_case_toml() -> &'static str {
    r#"
name = "tet_pressure_duct"
unit = "m"

[geometry]
script = """
duct = box(0.06, 0.04, 0.04)
  | tag("inlet", faces=min_x)
  | tag("outlet", faces=max_x)
  | tag("sym", faces=max_y)
"""

[fluid]
name = "air"
density = 1.2
viscosity = 1.8e-5

[[patches]]
name = "inlet"
kind = "inlet"
pressure = 12.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "sym"
kind = "symmetry"

[mesh]
strategy = "tet"
target_edge_length = 0.025
max_non_orthogonality_deg = 80.0
max_skewness = 6.0
"#
}

fn mesh_from_toml(toml: &str) -> (CaseSpec, forma_cfd::BoundGeometry, VolumeMesh) {
    let spec = CaseSpec::from_toml_str(toml).expect("valid CaseSpec");
    let bound = bind_case_geometry(&spec, None).expect("geometry binds");
    let outcome = generate_volume_mesh(&bound, &spec.mesh).expect("mesher runs");
    match outcome {
        MeshOutcome::Ready { mesh, .. } => (spec, bound, mesh),
        MeshOutcome::Fallback { reason, .. } => panic!("unexpected fallback: {reason}"),
    }
}

fn single_hex_mesh() -> VolumeMesh {
    let points = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    // Outward right-hand-rule faces of unit cube
    let faces = vec![
        vec![0, 4, 7, 3], // min_x (-X)
        vec![1, 2, 6, 5], // max_x (+X)
        vec![0, 1, 5, 4], // min_y (-Y)
        vec![3, 7, 6, 2], // max_y (+Y)
        vec![0, 3, 2, 1], // min_z (-Z)
        vec![4, 5, 6, 7], // max_z (+Z)
    ];
    let owner = vec![0; 6];
    let neighbour = vec![];
    let patches = vec![
        MeshPatch {
            name: "inlet".into(),
            kind: PatchKind::Inlet,
            start_face: 0,
            n_faces: 1,
            area: 1.0,
        },
        MeshPatch {
            name: "outlet".into(),
            kind: PatchKind::Outlet,
            start_face: 1,
            n_faces: 1,
            area: 1.0,
        },
        MeshPatch {
            name: "wall".into(),
            kind: PatchKind::Wall,
            start_face: 2,
            n_faces: 4,
            area: 4.0,
        },
    ];
    VolumeMesh::from_topology_validated(
        points,
        faces,
        owner,
        neighbour,
        1,
        vec![CellKind::Hex],
        patches,
    )
    .expect("single hex valid")
}

#[test]
fn fluent_msh_roundtrip_structured_duct_exact_counts_and_zones() {
    let (_spec, _bound, mesh) = mesh_from_toml(duct_case_toml());
    let msh = export_fluent_msh_string(&mesh).expect("export .msh");
    let summary = validate_fluent_msh(&msh).expect("validate .msh");

    assert_eq!(summary.dimension, 3);
    assert_eq!(summary.n_points, mesh.points.len());
    assert_eq!(summary.n_cells, mesh.n_cells);
    assert_eq!(summary.n_faces, mesh.faces.len());
    assert_eq!(summary.n_internal_faces, mesh.n_internal_faces());
    assert_eq!(summary.n_boundary_faces, mesh.n_boundary_faces());

    // Fluid zone + interior zone + every Boundary Patch declared in (45 ...)
    assert!(summary
        .named_zones
        .values()
        .any(|(ty, name)| ty == "fluid" && name == "fluid"));
    assert!(summary
        .named_zones
        .values()
        .any(|(ty, name)| ty == "interior" && name == "interior"));
    for patch in &mesh.patches {
        let fz = summary
            .face_zones
            .iter()
            .find(|z| z.name == patch.name)
            .unwrap_or_else(|| panic!("missing face zone '{}'", patch.name));
        assert_eq!(fz.count, patch.n_faces);
    }
}

#[test]
fn fluent_msh_roundtrip_pipe_ogrid_and_tet_with_pressure_inlet_and_symmetry() {
    let (_pspec, _pbound, pipe_mesh) = mesh_from_toml(pipe_case_toml());
    let pipe_msh = export_fluent_msh_string(&pipe_mesh).expect("pipe .msh");
    let pipe_sum = validate_fluent_msh(&pipe_msh).expect("validate pipe .msh");
    assert_eq!(pipe_sum.n_cells, pipe_mesh.n_cells);
    assert_eq!(pipe_sum.n_internal_faces, pipe_mesh.n_internal_faces());
    assert_eq!(pipe_sum.n_boundary_faces, pipe_mesh.n_boundary_faces());

    let (tspec, _tbound, tet_mesh) = mesh_from_toml(pressure_inlet_tet_case_toml());
    let tet_msh = export_fluent_msh_string_with_spec(&tet_mesh, &tspec).expect("tet .msh");
    let tet_sum = validate_fluent_msh(&tet_msh).expect("validate tet .msh");
    assert_eq!(tet_sum.n_points, tet_mesh.points.len());
    assert_eq!(tet_sum.n_cells, tet_mesh.n_cells);
    assert_eq!(tet_sum.n_faces, tet_mesh.faces.len());

    let inlet_zone = tet_sum
        .face_zones
        .iter()
        .find(|z| z.name == "inlet")
        .expect("inlet zone");
    assert_eq!(inlet_zone.bc_type, Some(4));
    assert_eq!(inlet_zone.zone_type, "pressure-inlet");

    let sym_zone = tet_sum
        .face_zones
        .iter()
        .find(|z| z.name == "sym")
        .expect("sym zone");
    assert_eq!(sym_zone.bc_type, Some(7));
    assert_eq!(sym_zone.zone_type, "symmetry");
}

#[test]
fn fluent_msh_handles_single_cell_and_heterogeneous_cell_kinds() {
    let single = single_hex_mesh();
    let msh = export_fluent_msh_string(&single).expect("single cell .msh");
    let sum = validate_fluent_msh(&msh).expect("validate single cell .msh");
    assert_eq!(sum.n_cells, 1);
    assert_eq!(sum.n_internal_faces, 0);
    assert_eq!(sum.n_boundary_faces, 6);

    // Heterogeneous mesh: take duct mesh and mark cell 0 as Polyhedron while rest remain Hex
    let (_spec, _bound, mut mixed) = mesh_from_toml(duct_case_toml());
    mixed.cell_kinds[0] = CellKind::Polyhedron;
    let mixed_msh = export_fluent_msh_string(&mixed).expect("mixed .msh");
    assert!(
        mixed_msh.contains("(12 (2 1 "),
        "mixed cell zone must emit section 12"
    );
    let mixed_sum = validate_fluent_msh(&mixed_msh).expect("validate mixed .msh");
    assert_eq!(mixed_sum.n_cells, mixed.n_cells);
    assert_eq!(mixed_sum.n_faces, mixed.faces.len());
}

#[test]
fn fluent_msh_validator_rejects_corrupted_inputs() {
    let single = single_hex_mesh();
    let good = export_fluent_msh_string(&single).expect("good .msh");

    // 1. Unbalanced parentheses
    let unbalanced = format!("{good}(");
    assert!(validate_fluent_msh(&unbalanced).is_err());

    // 2. Missing named zone (45 ...)
    let no_zone_45: String = good
        .lines()
        .filter(|l| !l.trim_start().starts_with("(45 (4 "))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(validate_fluent_msh(&no_zone_45).is_err());

    // 3. Out-of-bounds vertex index (ff > 8)
    let bad_node = good.replacen("1 5 8 4 1 0", "1 ff 8 4 1 0", 1);
    assert_ne!(bad_node, good);
    assert!(validate_fluent_msh(&bad_node).is_err());

    // 4. Boundary face with non-zero c1
    let bad_bc_c1 = good.replacen("1 5 8 4 1 0", "1 5 8 4 1 1", 1);
    assert_ne!(bad_bc_c1, good);
    assert!(validate_fluent_msh(&bad_bc_c1).is_err());
}

fn dual_variant_heated_duct_toml() -> &'static str {
    r#"
name = "dual_heated_duct"
unit = "m"

[geometry]
script = """
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces=min_x)
  | tag("outlet", faces=max_x)
  | tag("heated_wall", faces=min_z)
"""

[fluid]
name = "water"
density = 998.0
viscosity = 0.001
specific_heat = 4182.0
thermal_conductivity = 0.6

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
temperature = 300.0
hook = "inlet_vel"

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "heated_wall"
kind = "wall"
heat_flux = 6000.0

[[hooks]]
name = "inlet_vel"
target = "boundary_profile"
field = "velocity_x"
patch = "inlet"
baseline = "u0 * (1.0 - (y / half_h)^2)"
variant = "u0 * (1.0 - (y / half_h)^2)"
params = { u0 = 0.12, half_h = 0.02 }
variant_params = { u0 = 0.24 }

[[hooks]]
name = "core_heating"
target = "volumetric_source"
field = "heat_source"
baseline = "q0"
variant = "q0 * 1.5"
params = { q0 = 15000.0 }

[[hooks]]
name = "temp_viscosity"
target = "material_property"
field = "viscosity"
baseline = "mu0 * exp(-0.01 * (T - 300.0))"
params = { mu0 = 0.001 }

[[hooks]]
name = "thermal_audit"
target = "adjust"
field = "temperature"
baseline = "T - 300.0"

[mesh]
strategy = "structured"
divisions = [6, 3, 3]

[solver]
max_iterations = 250
residual_tolerance = 1e-6

[export]
stl = true
fluent = true
openfoam = true
mpi_ranks = 4
"#
}

fn unique_temp_dir(prefix: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "forma_cfd_{prefix}_{}_{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn fluent_bundle_emits_valid_msh_stl_lint_clean_dual_udfs_and_wired_journal() {
    let (spec, bound, mesh) = mesh_from_toml(dual_variant_heated_duct_toml());
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");

    for variant in [HookVariant::Baseline, HookVariant::Variant] {
        let bundle = export_fluent_bundle(&spec, &bound, &mesh, &hooks, variant)
            .expect("export fluent bundle");

        // 1. Validated .msh matches VolumeMesh exactly
        let msh_check = validate_fluent_msh(&bundle.msh_content).expect("valid .msh");
        assert_eq!(msh_check, bundle.msh_summary);
        assert_eq!(msh_check.n_points, mesh.points.len());
        assert_eq!(msh_check.n_cells, mesh.n_cells);
        assert_eq!(msh_check.n_internal_faces, mesh.n_internal_faces());
        assert_eq!(msh_check.n_boundary_faces, mesh.n_boundary_faces());

        // 2. Named multi-solid ASCII STL preserves every Boundary Patch name
        let stl_mesh = read_stl_bytes(&bundle.stl_bytes).expect("parse multi-solid STL");
        let stl_tags: BTreeSet<String> = stl_mesh
            .faces
            .iter()
            .flat_map(|f| f.tags.iter().cloned())
            .collect();
        for patch in &mesh.patches {
            assert!(
                stl_tags.contains(&patch.name),
                "STL missing Boundary Patch tag '{}', found {:?}",
                patch.name,
                stl_tags
            );
        }

        // 3. Dual parallel C UDFs pass static UDF linter with 0 errors and 0 warnings
        assert!(bundle.baseline_udf_lint.is_clean());
        assert!(lint_fluent_udf(&bundle.udf_pair.baseline.source).is_clean());
        let var_udf = bundle
            .udf_pair
            .variant
            .as_ref()
            .expect("dual-variant case emits variant UDF");
        assert!(bundle
            .variant_udf_lint
            .as_ref()
            .expect("variant lint report")
            .is_clean());
        assert!(lint_fluent_udf(&var_udf.source).is_clean());

        // 4. Headless .jou journal wires .msh, active UDF file, every exported symbol, laminar/thermal & reports
        let jou = &bundle.journal_content;
        assert!(jou.contains(&bundle.msh_filename));
        assert!(jou.contains(&bundle.active_udf_filename));
        assert!(jou.contains("/define/models/viscous/laminar"));
        assert!(jou.contains("/define/models/energy"));
        assert!(jou.contains("/solve/iterate 250"));
        assert!(jou.contains("residuals"));

        for sym in &bundle.active_udf_symbols {
            assert!(
                jou.contains(&sym.c_name),
                "journal missing UDF symbol '{}' ({})",
                sym.c_name,
                sym.macro_kind
            );
            if let Some(ref pname) = sym.patch {
                assert!(
                    jou.contains(pname),
                    "journal missing patch '{}' for symbol '{}'",
                    pname,
                    sym.c_name
                );
            }
        }

        // 5. write_to_dir persists all bundle artifacts cleanly
        let out_dir = unique_temp_dir(variant.as_str());
        let written = bundle.write_to_dir(&out_dir).expect("write fluent bundle");
        assert!(written.len() >= 5, "expected msh, stl, jou, baseline+variant C UDFs");
        assert!(out_dir.join(&bundle.msh_filename).is_file());
        assert!(out_dir.join(&bundle.stl_filename).is_file());
        assert!(out_dir.join(&bundle.journal_filename).is_file());
        assert!(out_dir.join(&bundle.udf_pair.baseline.filename).is_file());
        assert!(out_dir.join(&var_udf.filename).is_file());
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}

#[test]
fn openfoam_case_emits_complete_valid_polymesh_fields_and_parallel_coded_hooks() {
    let (spec, bound, mesh) = mesh_from_toml(dual_variant_heated_duct_toml());
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");

    let base_case = export_openfoam_case(&spec, &bound, &mesh, &hooks, HookVariant::Baseline)
        .expect("export baseline openfoam case");
    let var_case = export_openfoam_case(&spec, &bound, &mesh, &hooks, HookVariant::Variant)
        .expect("export variant openfoam case");

    for (variant, case) in [
        (HookVariant::Baseline, &base_case),
        (HookVariant::Variant, &var_case),
    ] {
        let sum = validate_openfoam_case(case).expect("validate openfoam case");
        assert_eq!(sum, case.summary);
        assert_eq!(sum.n_points, mesh.points.len());
        assert_eq!(sum.n_cells, mesh.n_cells);
        assert_eq!(sum.n_faces, mesh.faces.len());
        assert_eq!(sum.n_internal_faces, mesh.n_internal_faces());
        assert_eq!(sum.n_boundary_faces, mesh.n_boundary_faces());
        assert!(sum.has_temperature);
        assert_eq!(sum.patches.len(), mesh.patches.len());
        for (op, mp) in sum.patches.iter().zip(mesh.patches.iter()) {
            assert_eq!(op.name, mp.name);
            assert_eq!(op.start_face, mp.start_face);
            assert_eq!(op.n_faces, mp.n_faces);
        }

        // Required files exist
        for req in [
            "constant/polyMesh/points",
            "constant/polyMesh/faces",
            "constant/polyMesh/owner",
            "constant/polyMesh/neighbour",
            "constant/polyMesh/boundary",
            "0/U",
            "0/p",
            "0/T",
            "constant/transportProperties",
            "constant/physicalProperties",
            "constant/fvOptions",
            "system/controlDict",
            "system/fvSchemes",
            "system/fvSolution",
            "system/decomposeParDict",
            "system/snappyHexMeshDict",
        ] {
            assert!(
                case.file(req).is_some(),
                "OpenFOAM case missing required file '{req}'"
            );
        }

        // Embedded parallel coded hooks & monitor functionObject
        let u_file = case.file("0/U").expect("0/U");
        assert!(u_file.contains("codedFixedValue"));
        assert!(u_file.contains(&format!("forma_inlet_vel_{}", variant.as_str())));
        assert!(u_file.contains("returnReduce"));

        let fv_opts = case.file("constant/fvOptions").expect("constant/fvOptions");
        assert!(fv_opts.contains("scalarCodedSource"));
        assert!(fv_opts.contains(&format!("forma_core_heating_{}", variant.as_str())));

        let ctrl = case.file("system/controlDict").expect("system/controlDict");
        assert!(ctrl.contains(&format!("forma_cfd_monitor_{}", variant.as_str())));
        assert!(ctrl.contains(&format!("forma_thermal_audit_{}", variant.as_str())));
        assert!(ctrl.contains("postProcessing") || ctrl.contains("surfaceFieldValue"));

        assert!(sum.coded_fixed_value_count >= 1);
        assert!(sum.coded_source_count >= 1);
        assert!(sum.coded_function_object_count >= 2);

        // STL inside constant/triSurface parses cleanly with all Boundary Patch tags
        assert!(case.stl_relative_path.starts_with("constant/triSurface/"));
        let stl_mesh = read_stl_bytes(&case.stl_bytes).expect("parse triSurface STL");
        let stl_tags: BTreeSet<String> = stl_mesh
            .faces
            .iter()
            .flat_map(|f| f.tags.iter().cloned())
            .collect();
        for patch in &mesh.patches {
            assert!(stl_tags.contains(&patch.name));
        }
    }

    // Baseline vs variant 0/U and fvOptions differ in parameter/expression values
    assert_ne!(base_case.file("0/U"), var_case.file("0/U"));
    assert_ne!(
        base_case.file("constant/fvOptions"),
        var_case.file("constant/fvOptions")
    );

    // write_to_dir writes the full nested OpenFOAM directory layout
    let out_dir = unique_temp_dir("of_case");
    let written = base_case
        .write_to_dir(&out_dir)
        .expect("write openfoam case");
    assert!(written.len() >= 17);
    assert!(out_dir.join("constant/polyMesh/points").is_file());
    assert!(out_dir.join("0/U").is_file());
    assert!(out_dir.join("0/T").is_file());
    assert!(out_dir.join(&base_case.stl_relative_path).is_file());
    assert!(out_dir.join("system/controlDict").is_file());
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn openfoam_case_isothermal_omits_0_t_and_validator_rejects_corruptions() {
    let (spec, bound, mesh) = mesh_from_toml(pipe_case_toml());
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile empty hooks");
    let case = export_openfoam_case(&spec, &bound, &mesh, &hooks, HookVariant::Baseline)
        .expect("export isothermal pipe case");

    let sum = validate_openfoam_case(&case).expect("validate isothermal case");
    assert!(!sum.has_temperature);
    assert!(case.file("0/T").is_none());
    assert_eq!(sum.n_cells, mesh.n_cells);

    // 1. Missing required file rejected
    let mut missing = case.clone();
    missing.text_files.remove("system/fvSolution");
    assert!(validate_openfoam_case(&missing).is_err());

    // 2. Unbalanced braces rejected
    let mut bad_braces = case.clone();
    if let Some(u) = bad_braces.text_files.get_mut("0/U") {
        u.push_str("\n{\n");
    }
    assert!(validate_openfoam_case(&bad_braces).is_err());

    // 3. Corrupt owner index out of bounds rejected
    let mut bad_owner = case.clone();
    if let Some(own) = bad_owner.text_files.get_mut("constant/polyMesh/owner") {
        *own = own.replacen("\n0\n", "\n999999\n", 1);
    }
    assert!(validate_openfoam_case(&bad_owner).is_err());

    // 4. Non-contiguous boundary startFace rejected
    let mut bad_boundary = case;
    if let Some(bnd) = bad_boundary.text_files.get_mut("constant/polyMesh/boundary") {
        *bnd = bnd.replacen(
            &format!("startFace       {};", mesh.patches[0].start_face),
            &format!("startFace       {};", mesh.patches[0].start_face + 1),
            1,
        );
    }
    assert!(validate_openfoam_case(&bad_boundary).is_err());
}

#[test]
fn bridge_dry_run_builds_deterministic_docker_openfoam_and_ssh_fluent_plans() {
    // 1. Dry-run OpenFOAM defaults to reproducible Docker command plan
    let mut of_req = VerifyRequest::new(
        VerifyBackend::OpenFoam,
        BridgeMode::DryRun,
        "/tmp/forma_case_of",
    );
    of_req.mpi_ranks = 4;

    let of_res = execute_verify(&of_req).expect("openfoam dry-run succeeds offline");
    assert!(!of_res.executed);
    assert!(of_res.succeeded);
    assert!(of_res.step_outputs.is_empty());
    assert_eq!(of_res.plan.required_tools, vec!["docker"]);
    assert_eq!(of_res.plan.steps.len(), 1);
    let step = &of_res.plan.steps[0];
    assert_eq!(step.program, "docker");
    assert!(step.shell_preview.contains("docker run --rm -v"));
    assert!(step.shell_preview.contains("opencfd/openfoam-default:2406"));
    assert!(step.shell_preview.contains("checkMesh"));
    assert!(step.shell_preview.contains("decomposePar"));
    assert!(step.shell_preview.contains("mpirun"));
    assert!(step.shell_preview.contains("simpleFoam"));
    assert!(step.shell_preview.contains("reconstructPar"));

    // 2. Local OpenFOAM plan (serial vs parallel)
    let mut of_local_serial = VerifyRequest::new(
        VerifyBackend::OpenFoam,
        BridgeMode::Local,
        "/tmp/forma_case_of",
    );
    of_local_serial.mpi_ranks = 1;
    let serial_plan = plan_verify(&of_local_serial).expect("local serial openfoam plan");
    assert_eq!(serial_plan.steps.len(), 2);
    assert_eq!(serial_plan.steps[0].program, "checkMesh");
    assert_eq!(serial_plan.steps[1].program, "simpleFoam");

    // 3. Local Fluent plan
    let mut fl_local = VerifyRequest::new(
        VerifyBackend::Fluent,
        BridgeMode::DryRun,
        "/tmp/forma_case_fl",
    );
    fl_local.mpi_ranks = 8;
    let fl_local_res = execute_verify(&fl_local).expect("fluent local dry-run");
    assert!(!fl_local_res.executed);
    assert!(fl_local_res.succeeded);
    assert_eq!(fl_local_res.plan.steps.len(), 1);
    assert_eq!(fl_local_res.plan.steps[0].program, "fluent");
    assert_eq!(
        fl_local_res.plan.steps[0].shell_preview,
        "fluent 3ddp -g -t8 -i run.jou"
    );

    // 4. Remote SSH Fluent plan (upload + ssh fluent + download results)
    let mut fl_ssh = VerifyRequest::new(
        VerifyBackend::Fluent,
        BridgeMode::DryRun,
        "/tmp/my case/fluent_bundle",
    );
    fl_ssh.mpi_ranks = 16;
    fl_ssh.ssh = Some(SshConfig {
        host: "hpc.example.internal".into(),
        user: Some("cfduser".into()),
        port: Some(2222),
        remote_dir: "/scratch/cfduser/duct run".into(),
        identity_file: Some("/home/user/.ssh/id_ed25519".into()),
    });
    fl_ssh.results_dir = Some("/tmp/my case/results".into());

    let ssh_res = execute_verify(&fl_ssh).expect("fluent ssh dry-run");
    assert!(!ssh_res.executed);
    assert!(ssh_res.succeeded);
    assert_eq!(ssh_res.plan.required_tools, vec!["ssh", "scp"]);
    assert_eq!(ssh_res.plan.steps.len(), 4);
    assert_eq!(ssh_res.plan.steps[0].program, "ssh");
    assert_eq!(ssh_res.plan.steps[1].program, "scp");
    assert_eq!(ssh_res.plan.steps[2].program, "ssh");
    assert_eq!(ssh_res.plan.steps[3].program, "scp");
    assert!(ssh_res.plan.steps[1].shell_preview.contains("-P 2222"));
    assert!(ssh_res.plan.steps[2].shell_preview.contains("-p 2222"));
    assert!(ssh_res.plan.steps[2]
        .shell_preview
        .contains("fluent 3ddp -g -t16 -i 'run.jou'"));
    assert!(ssh_res.plan.steps[2]
        .shell_preview
        .contains("'/scratch/cfduser/duct run'"));
}

#[test]
fn bridge_validates_invalid_configs_and_fails_gracefully_when_tool_missing() {
    // Reject mpi_ranks == 0
    let mut zero_ranks = VerifyRequest::new(
        VerifyBackend::Fluent,
        BridgeMode::DryRun,
        "/tmp/case",
    );
    zero_ranks.mpi_ranks = 0;
    assert!(plan_verify(&zero_ranks).is_err());

    // Reject Fluent + Docker
    let fl_docker = VerifyRequest::new(
        VerifyBackend::Fluent,
        BridgeMode::Docker,
        "/tmp/case",
    );
    assert!(plan_verify(&fl_docker).is_err());

    // Reject SSH mode without SshConfig
    let missing_ssh = VerifyRequest::new(
        VerifyBackend::Fluent,
        BridgeMode::Ssh,
        "/tmp/case",
    );
    assert!(plan_verify(&missing_ssh).is_err());

    // Nonexistent tool check returns false cleanly
    assert!(!is_tool_available("forma_cfd_nonexistent_solver_binary_xyz"));

    // Live execution fails with actionable CfdError::Bridge when binary is unavailable
    let case_dir = unique_temp_dir("bridge_missing_tool");
    let mut live_req = VerifyRequest::new(
        VerifyBackend::Fluent,
        BridgeMode::Local,
        &case_dir,
    );
    live_req.fluent_executable = Some("forma_cfd_nonexistent_fluent_xyz".into());
    let err = execute_verify(&live_req).expect_err("missing executable must error cleanly");
    let msg = err.to_string();
    assert!(
        msg.contains("forma_cfd_nonexistent_fluent_xyz") && msg.contains("dry_run"),
        "expected actionable diagnostic mentioning missing tool and dry_run, got: {msg}"
    );
    let _ = std::fs::remove_dir_all(&case_dir);

    // Live execution fails cleanly when case_dir does not exist
    let missing_dir_req = VerifyRequest::new(
        VerifyBackend::OpenFoam,
        BridgeMode::Docker,
        "/nonexistent/forma_cfd_missing_case_dir_xyz",
    );
    let err2 = execute_verify(&missing_dir_req).expect_err("missing case dir must error");
    assert!(err2.to_string().contains("does not exist"));
}

#[test]
fn fluent_and_openfoam_handle_mixed_polygon_prism_mesh_and_vector_coded_source() {
    // Triangular prism (wedge): 6 points, 5 faces (2 triangles + 3 quads) in a mixed boundary zone
    let points = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let faces = vec![
        vec![0, 2, 1],    // z=0 tri (inlet)
        vec![3, 4, 5],    // z=1 tri (outlet)
        vec![0, 1, 4, 3], // y=0 quad (wall)
        vec![1, 2, 5, 4], // hyp quad (wall)
        vec![2, 0, 3, 5], // x=0 quad (wall)
    ];
    // Combine one tri + quads in a single zone to force mixed face-type (0) in Fluent .msh
    let patches = vec![
        MeshPatch {
            name: "inlet".into(),
            kind: PatchKind::Inlet,
            start_face: 0,
            n_faces: 1,
            area: 0.5,
        },
        MeshPatch {
            name: "wall".into(),
            kind: PatchKind::Wall,
            start_face: 1,
            n_faces: 4,
            area: 0.5 + 1.0 + 1.0 + 2.0_f64.sqrt(),
        },
    ];
    let prism = VolumeMesh::from_topology_validated(
        points,
        faces,
        vec![0; 5],
        vec![],
        1,
        vec![CellKind::Prism],
        patches,
    )
    .expect("prism mesh valid");

    let msh = export_fluent_msh_string(&prism).expect("export mixed-face prism .msh");
    // Zone 5 ('wall') mixes a triangle (3 verts) and quads (4 verts), so face_type must be 0
    assert!(msh.contains("(13 (5 2 5 3 0)("));
    let sum = validate_fluent_msh(&msh).expect("validate mixed-face prism .msh");
    assert_eq!(sum.n_cells, 1);
    assert_eq!(sum.n_faces, 5);
    assert_eq!(sum.n_internal_faces, 0);
    assert_eq!(sum.n_boundary_faces, 5);

    // Also exercise vectorCodedSource + wall codedFixedValue in OpenFOAM
    let toml = r#"
name = "vector_source_duct"
unit = "m"

[geometry]
script = """
duct = box(0.1, 0.04, 0.04)
  | tag("inlet", faces=min_x)
  | tag("outlet", faces=max_x)
  | tag("hot_wall", faces=min_z)
"""

[fluid]
name = "water"
density = 998.0
viscosity = 0.001

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.1, 0.0, 0.0]
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "hot_wall"
kind = "wall"
hook = "wall_temp"

[[hooks]]
name = "wall_temp"
target = "boundary_profile"
field = "temperature"
patch = "hot_wall"
baseline = "310.0 + 20.0 * x"

[[hooks]]
name = "body_force_x"
target = "volumetric_source"
field = "momentum_source_x"
baseline = "10.0"

[mesh]
strategy = "structured"
divisions = [4, 2, 2]
"#;
    let (spec, bound, mesh) = mesh_from_toml(toml);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let of_case = export_openfoam_case(&spec, &bound, &mesh, &hooks, HookVariant::Baseline)
        .expect("export openfoam case");
    let of_sum = validate_openfoam_case(&of_case).expect("validate openfoam case");
    assert_eq!(of_sum.coded_fixed_value_count, 1);
    assert_eq!(of_sum.coded_source_count, 1);
    assert!(of_case
        .file("constant/fvOptions")
        .expect("fvOptions")
        .contains("vectorCodedSource"));
    assert!(of_case.file("0/T").expect("0/T").contains("codedFixedValue"));
}

#[test]
fn bridge_plans_parallel_local_openfoam_and_ssh_openfoam() {
    let mut local_par = VerifyRequest::new(
        VerifyBackend::OpenFoam,
        BridgeMode::Local,
        "/tmp/of_par",
    );
    local_par.mpi_ranks = 4;
    let plan = plan_verify(&local_par).expect("parallel local openfoam plan");
    assert_eq!(plan.steps.len(), 4);
    assert_eq!(plan.steps[0].program, "checkMesh");
    assert_eq!(plan.steps[1].program, "decomposePar");
    assert_eq!(plan.steps[2].program, "mpirun");
    assert_eq!(plan.steps[3].program, "reconstructPar");

    let mut ssh_of = VerifyRequest::new(
        VerifyBackend::OpenFoam,
        BridgeMode::Ssh,
        "/tmp/of_ssh",
    );
    ssh_of.mpi_ranks = 2;
    ssh_of.ssh = Some(SshConfig {
        host: "compute.local".into(),
        user: None,
        port: None,
        remote_dir: "/work/of_run".into(),
        identity_file: None,
    });
    let ssh_plan = plan_verify(&ssh_of).expect("ssh openfoam plan");
    assert_eq!(ssh_plan.steps.len(), 4);
    assert!(ssh_plan.steps[2].shell_preview.contains("mpirun -np 2"));
    assert!(ssh_plan.steps[2].shell_preview.contains("simpleFoam -parallel"));

    #[cfg(unix)]
    assert!(is_tool_available("sh"));
}

#[test]
fn openfoam_wall_heat_flux_hook_emits_neumann_coded_mixed_gradient_over_k() {
    let toml = r#"
name = "wall_flux_coded_mixed"
unit = "m"

[geometry]
script = """
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces=min_x)
  | tag("outlet", faces=max_x)
  | tag("heated_wall", faces=min_z)
"""

[fluid]
name = "water"
density = 998.0
viscosity = 0.001
specific_heat = 4182.0
thermal_conductivity = 0.6

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.1, 0.0, 0.0]
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[patches]]
name = "heated_wall"
kind = "wall"
hook = "spatial_flux"

[[hooks]]
name = "spatial_flux"
target = "wall_heat_flux"
field = "heat_flux"
patch = "heated_wall"
baseline = "q0 * (1.0 + 0.5 * x)"
params = { q0 = 5000.0 }

[mesh]
strategy = "structured"
divisions = [4, 2, 2]
"#;
    let (spec, bound, mesh) = mesh_from_toml(toml);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let case = export_openfoam_case(&spec, &bound, &mesh, &hooks, HookVariant::Baseline)
        .expect("export openfoam case");
    let sum = validate_openfoam_case(&case).expect("validate openfoam case");

    let t_file = case.file("0/T").expect("0/T");
    assert!(
        t_file.contains("type            codedMixed;"),
        "WallHeatFlux must emit codedMixed in 0/T:\n{t_file}"
    );
    assert!(
        !t_file.contains("codedFixedValue"),
        "WallHeatFlux must NOT emit Dirichlet codedFixedValue in 0/T:\n{t_file}"
    );
    assert!(t_file.contains("refValue        uniform 0;"), "0/T:\n{t_file}");
    assert!(t_file.contains("refGradient     uniform 0;"), "0/T:\n{t_file}");
    assert!(t_file.contains("valueFraction   uniform 0;"), "0/T:\n{t_file}");
    assert!(t_file.contains("this->refGrad()"), "0/T:\n{t_file}");
    assert!(t_file.contains("const scalar _forma_k = 0.6;"), "0/T:\n{t_file}");
    assert!(t_file.contains("_forma_val / _forma_k"), "0/T:\n{t_file}");
    assert_eq!(sum.coded_fixed_value_count, 0);
    assert_eq!(sum.coded_mixed_count, 1);
}

#[test]
fn openfoam_coded_sources_and_pressure_hooks_apply_exact_kinematic_scaling() {
    let toml = r#"
name = "kinematic_scaling_case"
unit = "m"

[geometry]
script = """
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces=min_x)
  | tag("outlet", faces=max_x)
"""

[fluid]
name = "water"
density = 998.0
viscosity = 0.001
specific_heat = 4182.0
thermal_conductivity = 0.6
reference_pressure = 101325.0

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
pressure = 101400.0
temperature = 300.0
hook = "inlet_p"

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 101325.0

[[hooks]]
name = "inlet_p"
target = "boundary_profile"
field = "pressure"
patch = "inlet"
baseline = "p0 + 10.0 * y"
params = { p0 = 101400.0 }

[[hooks]]
name = "vol_heat"
target = "volumetric_source"
field = "heat_source"
baseline = "q_dot"
params = { q_dot = 25000.0 }

[[hooks]]
name = "drag_x"
target = "volumetric_source"
field = "momentum_source_x"
baseline = "-12.0 * u"

[mesh]
strategy = "structured"
divisions = [4, 2, 2]
"#;
    let (spec, bound, mesh) = mesh_from_toml(toml);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let case = export_openfoam_case(&spec, &bound, &mesh, &hooks, HookVariant::Baseline)
        .expect("export openfoam case");
    validate_openfoam_case(&case).expect("validate openfoam case");

    let fv_opts = case.file("constant/fvOptions").expect("constant/fvOptions");
    assert!(
        fv_opts.contains("const scalar _forma_rho = 998.0;")
            && fv_opts.contains("const scalar _forma_cp = 4182.0;")
            && fv_opts.contains("(_forma_val / (_forma_rho * _forma_cp)) * _forma_V[_forma_i]"),
        "HeatSource scalarCodedSource must divide by (rho * cp):\n{fv_opts}"
    );
    assert!(
        fv_opts.contains("(_forma_val / _forma_rho) * _forma_V[_forma_i]"),
        "MomentumSource vectorCodedSource must divide by rho:\n{fv_opts}"
    );

    let p_file = case.file("0/p").expect("0/p");
    assert!(
        p_file.contains("const scalar _forma_rho = 998.0;")
            && p_file.contains("const scalar _forma_pRef = 101325.0;")
            && p_file.contains("(_forma_val - _forma_pRef) / _forma_rho"),
        "Pressure codedFixedValue in 0/p must scale to kinematic gauge pressure (p - p_ref) / rho:\n{p_file}"
    );
}

#[test]
fn openfoam_combines_multiple_velocity_component_hooks_on_one_patch_in_0_u() {
    let toml = r#"
name = "multi_vel_component_inlet"
unit = "m"

[geometry]
script = """
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces=min_x)
  | tag("outlet", faces=max_x)
"""

[fluid]
name = "water"
density = 998.0
viscosity = 0.001

[[patches]]
name = "inlet"
kind = "inlet"
hook = "inlet_ux"

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[hooks]]
name = "inlet_ux"
target = "boundary_profile"
field = "velocity_x"
patch = "inlet"
baseline = "u0 * (1.0 - (y / half_h)^2)"
params = { u0 = 0.2, half_h = 0.02 }

[[hooks]]
name = "inlet_uy"
target = "boundary_profile"
field = "velocity_y"
patch = "inlet"
baseline = "u0 * sin(pi * y / half_h)"
params = { u0 = 0.05, half_h = 0.02 }

[mesh]
strategy = "structured"
divisions = [4, 2, 2]
"#;
    let (spec, bound, mesh) = mesh_from_toml(toml);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let case = export_openfoam_case(&spec, &bound, &mesh, &hooks, HookVariant::Baseline)
        .expect("export openfoam case");
    let sum = validate_openfoam_case(&case).expect("validate openfoam case");

    assert_eq!(
        sum.coded_fixed_value_count, 1,
        "inlet must have exactly one combined codedFixedValue entry in 0/U"
    );
    let u_file = case.file("0/U").expect("0/U");
    assert!(u_file.contains("0.2"), "missing VelocityX param u0=0.2 in 0/U:\n{u_file}");
    assert!(u_file.contains("0.05"), "missing VelocityY param u0=0.05 in 0/U:\n{u_file}");
    assert!(
        u_file.contains("Foam::pow("),
        "missing VelocityX expression in 0/U:\n{u_file}"
    );
    assert!(
        u_file.contains("Foam::sin("),
        "missing VelocityY expression in 0/U:\n{u_file}"
    );
    assert!(
        u_file.contains("vector(_forma_vx, _forma_vy, _forma_vz)"),
        "combined hook must assign all three components simultaneously:\n{u_file}"
    );
}

#[test]
fn openfoam_material_property_hooks_update_nu_dt_and_kappa_fields_in_control_dict() {
    let toml = r#"
name = "variable_props_case"
unit = "m"

[geometry]
script = """
duct = box(0.2, 0.04, 0.04)
  | tag("inlet", faces=min_x)
  | tag("outlet", faces=max_x)
"""

[fluid]
name = "water"
density = 998.0
viscosity = 0.001
specific_heat = 4182.0
thermal_conductivity = 0.6

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
velocity = [0.1, 0.0, 0.0]
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[hooks]]
name = "temp_viscosity"
target = "material_property"
field = "viscosity"
baseline = "mu0 * exp(-0.01 * (T - 300.0))"
params = { mu0 = 0.001 }

[[hooks]]
name = "temp_conductivity"
target = "material_property"
field = "thermal_conductivity"
baseline = "k0 * (1.0 + 0.002 * (T - 300.0))"
params = { k0 = 0.6 }

[mesh]
strategy = "structured"
divisions = [4, 2, 2]
"#;
    let (spec, bound, mesh) = mesh_from_toml(toml);
    let hooks = CompiledHookSet::compile(&spec.hooks).expect("compile hooks");
    let case = export_openfoam_case(&spec, &bound, &mesh, &hooks, HookVariant::Baseline)
        .expect("export openfoam case");
    validate_openfoam_case(&case).expect("validate openfoam case");

    let ctrl = case.file("system/controlDict").expect("system/controlDict");
    assert!(
        ctrl.contains("executeAtStart  true;"),
        "MaterialProperty coded functionObject must executeAtStart true:\n{ctrl}"
    );
    assert!(
        ctrl.contains("foundObject<volScalarField>(\"nu\")")
            && ctrl.contains("lookupObjectRef<volScalarField>(\"nu\")")
            && ctrl.contains("_forma_val / _forma_rho"),
        "Viscosity MaterialProperty hook must update volScalarField 'nu' = mu(T) / rho:\n{ctrl}"
    );
    assert!(
        ctrl.contains("foundObject<volScalarField>(\"DT\")")
            && ctrl.contains("lookupObjectRef<volScalarField>(\"DT\")")
            && ctrl.contains("_forma_val / (_forma_rho * _forma_cp)"),
        "ThermalConductivity MaterialProperty hook must update volScalarField 'DT' = k(T) / (rho * cp):\n{ctrl}"
    );
    assert!(
        ctrl.contains("foundObject<volScalarField>(\"kappa\")")
            && ctrl.contains("lookupObjectRef<volScalarField>(\"kappa\")"),
        "ThermalConductivity MaterialProperty hook must also update 'kappa' when present:\n{ctrl}"
    );
    assert!(
        ctrl.contains("correctBoundaryConditions()"),
        "MaterialProperty field update must call correctBoundaryConditions():\n{ctrl}"
    );
    assert!(
        ctrl.contains("returnReduce("),
        "MaterialProperty functionObject must retain parallel returnReduce logging:\n{ctrl}"
    );
}
