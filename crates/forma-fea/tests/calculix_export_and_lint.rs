use forma_fea::case_spec::CaseSpec;
use forma_fea::element_mesh::{generate_element_mesh, ElementKind, MeshOutcome};
use forma_fea::export_calculix::{export_calculix_bundle, export_calculix_inp};
use forma_fea::lint_inp::{lint_calculix_inp, lint_calculix_inp_file, InpLintSeverity};
use forma_fea::patches::bind_case_surface;

fn build_spec_and_mesh(toml: &str) -> (CaseSpec, forma_fea::ElementMesh) {
    let spec = CaseSpec::from_toml_str(toml).expect("parse CaseSpec");
    let surf = bind_case_surface(&spec, None).expect("bind surface");
    match generate_element_mesh(&surf, &spec.mesh).expect("generate mesh") {
        MeshOutcome::Ready { mesh, .. } => (spec, mesh),
        MeshOutcome::Fallback { reason, .. } => {
            panic!("expected Ready ElementMesh, got Fallback: {reason}")
        }
    }
}

#[test]
fn export_c3d10_structural_cantilever_conserves_force_and_preserves_patches() {
    let toml = r#"
name = "cantilever_c3d10"
geometry = '''
units("mm")
beam = box(100, 20, 20)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"

[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.02

[bc.root]
fixed = true

[bc.tip]
force = [0.0, 0.0, -500.0]
"#;
    let (spec, mesh) = build_spec_and_mesh(toml);
    assert_eq!(mesh.kind, ElementKind::C3D10);

    let exported = export_calculix_inp(&spec, &mesh).expect("export C3D10 .inp");
    let inp = &exported.inp_content;

    assert!(inp.contains("*HEADING"));
    assert!(inp.contains("SI (m, N, Pa, kg, K, W)"));
    assert!(inp.contains("*NODE, NSET=NALL"));
    assert!(inp.contains("*ELEMENT, TYPE=C3D10, ELSET=EALL"));
    assert!(inp.contains("*NSET, NSET=PATCH_ROOT"));
    assert!(inp.contains("*NSET, NSET=PATCH_TIP"));
    assert!(inp.contains("*SURFACE, NAME=SURF_ROOT, TYPE=ELEMENT"));
    assert!(inp.contains("*SURFACE, NAME=SURF_TIP, TYPE=ELEMENT"));
    assert!(inp.contains("*MATERIAL, NAME=AL_6061_T6"));
    assert!(inp.contains("*ELASTIC"));
    assert!(inp.contains("*DENSITY"));
    assert!(inp.contains("*SOLID SECTION, ELSET=EALL, MATERIAL=AL_6061_T6"));
    assert!(inp.contains("*STEP"));
    assert!(inp.contains("*STATIC"));
    assert!(inp.contains("PATCH_ROOT, 1, 3, 0.0"));
    assert!(inp.contains("*CLOAD"));
    assert!(inp.contains("*NODE FILE"));
    assert!(inp.contains("*EL FILE"));
    assert!(inp.contains("*END STEP"));
    assert!(!exported.summary.uses_fortran_subroutines);
    assert!(!inp.contains("dload.f"));
    assert!(!inp.contains("dflux.f"));

    // Verify exact total nodal *CLOAD force conservation against [-500 N] on Z.
    let mut in_cload = false;
    let mut sum_f = [0.0_f64; 3];
    for line in inp.lines() {
        let t = line.trim();
        if t.starts_with("**") || t.is_empty() {
            continue;
        }
        if t.starts_with('*') {
            in_cload = t.to_ascii_uppercase().starts_with("*CLOAD");
            continue;
        }
        if in_cload {
            let cols: Vec<&str> = t.split(',').map(str::trim).collect();
            assert_eq!(cols.len(), 3, "unexpected *CLOAD row: {t}");
            let dof: usize = cols[1].parse().expect("dof");
            let val: f64 = cols[2].parse().expect("force value");
            sum_f[dof - 1] += val;
        }
    }
    assert!(sum_f[0].abs() < 1e-9, "Fx sum = {}", sum_f[0]);
    assert!(sum_f[1].abs() < 1e-9, "Fy sum = {}", sum_f[1]);
    assert!(
        (sum_f[2] - (-500.0)).abs() < 1e-6,
        "Fz consistent *CLOAD sum must equal -500.0 N, got {}",
        sum_f[2]
    );
    assert_eq!(exported.summary.n_nodes, mesh.n_nodes());
    assert_eq!(exported.summary.n_elements, mesh.n_elements());
    assert_eq!(exported.summary.n_steps, 1);
}

#[test]
fn export_c3d20_wraps_20_node_connectivity_at_16_entries_per_line() {
    let toml = r#"
name = "hex20_block"
geometry = '''
box(0.1, 0.05, 0.04)
  | tag("base", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "steel_a36"

[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [2, 1, 1]

[bc.base]
fixed = true

[bc.top]
pressure = 1.0e6
"#;
    let (spec, mesh) = build_spec_and_mesh(toml);
    assert_eq!(mesh.kind, ElementKind::C3D20);

    let exported = export_calculix_inp(&spec, &mesh).expect("export C3D20 .inp");
    let inp = &exported.inp_content;
    assert!(inp.contains("*ELEMENT, TYPE=C3D20, ELSET=EALL"));
    assert!(inp.contains("*DSLOAD"));
    assert!(inp.contains("SURF_TOP, P,"));

    // Check every data line inside *ELEMENT has <= 16 numeric entries and continuation lines end with ','.
    let mut in_elem = false;
    let mut elem_lines = Vec::new();
    for line in inp.lines() {
        let t = line.trim();
        if t.starts_with("**") || t.is_empty() {
            continue;
        }
        if t.starts_with('*') {
            in_elem = t.to_ascii_uppercase().starts_with("*ELEMENT");
            continue;
        }
        if in_elem {
            elem_lines.push(t);
        }
    }
    assert_eq!(elem_lines.len(), mesh.n_elements() * 2);
    for pair in elem_lines.chunks_exact(2) {
        assert!(
            pair[0].ends_with(','),
            "C3D20 first line must end with continuation comma: {}",
            pair[0]
        );
        let first_count = pair[0]
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .count();
        let second_count = pair[1]
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .count();
        assert_eq!(first_count, 16, "C3D20 line 1 should have eid + 15 nodes");
        assert_eq!(second_count, 5, "C3D20 line 2 should have remaining 5 nodes");
        assert!(!pair[1].ends_with(','));
    }
}

#[test]
fn export_spatial_hooks_discretize_without_fortran_and_support_multiloadcase_and_thermoelastic() {
    // 1. Multi-load-case with spatial pressure hook, spatial traction hook, gravity & spatial body_force
    let multi_toml = r#"
name = "multi_lc_hooks"
geometry = '''
box(0.2, 0.1, 0.05)
  | tag("left", faces="min_x")
  | tag("top", faces="max_z")
  | tag("right", faces="max_x")
'''
material = "steel_304"

[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [4, 2, 1]

[bc.left]
fixed = true

[load_case.lc_pressure.bc.top]
pressure = "1e5 * (1.0 + 5.0 * x)"

[load_case.lc_pressure]
gravity = true

[load_case.lc_traction.bc.right]
traction = ["0.0", "0.0", "-2e5 * (1.0 + 2.0 * y)"]

[load_case.lc_traction]
body_force = ["0.0", "0.0", "-1e4 * (1.0 + x)"]
"#;
    let (spec, mesh) = build_spec_and_mesh(multi_toml);
    assert_eq!(mesh.kind, ElementKind::C3D8);
    let exp = export_calculix_inp(&spec, &mesh).expect("export multi-load-case");
    let inp = &exp.inp_content;

    assert_eq!(exp.summary.n_steps, 2);
    assert!(!exp.summary.uses_fortran_subroutines);
    // Spatially varying per-element face pressures MUST go under *DLOAD (NOT *DSLOAD)!
    assert_eq!(exp.summary.n_dsload_entries, 0);
    assert!(!inp.contains("*DSLOAD"));
    assert!(inp.contains("*DLOAD"));
    assert!(inp.contains("GRAV"));
    // Step 2 must clear step 1 loads via OP=NEW so load cases do not accumulate!
    assert!(inp.contains("OP=NEW"));
    assert!(exp.summary.n_cload_entries > 0);
    assert!(exp.summary.n_dload_entries >= 9); // >= 8 spatial P<face> facets + GRAV + body_force

    // Verify per-facet pressures vary spatially across top facets under *DLOAD (not collapsed to one constant).
    let mut facet_pressures = Vec::new();
    let mut in_dload = false;
    for line in inp.lines() {
        let t = line.trim();
        if t.starts_with("**") || t.is_empty() {
            continue;
        }
        if t.starts_with('*') {
            in_dload = t.to_ascii_uppercase().starts_with("*DLOAD");
            continue;
        }
        if in_dload {
            let cols: Vec<&str> = t.split(',').map(str::trim).collect();
            if cols.len() == 3 && cols[1].starts_with('P') {
                assert!(
                    cols[0].parse::<usize>().is_ok(),
                    "spatial *DLOAD pressure must target 1-based element ID, got '{t}'"
                );
                facet_pressures.push(cols[2].parse::<f64>().expect("pressure float"));
            }
        }
    }
    assert!(facet_pressures.len() >= 8);
    let min_p = facet_pressures.iter().copied().fold(f64::INFINITY, f64::min);
    let max_p = facet_pressures
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_p > min_p * 1.1,
        "spatial pressure hook should vary across facets: min={min_p}, max={max_p}"
    );
    let multi_lint = lint_calculix_inp(inp);
    assert!(
        multi_lint.passed,
        "multi-load-case spatial *DLOAD deck must pass lint: {:?}",
        multi_lint.issues
    );

    // 2. Thermo-elastic coupled export uses native *UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE
    let te_toml = r#"
name = "thermo_elastic_bar"
geometry = '''
box(0.1, 0.02, 0.02)
  | tag("hot", faces="min_x")
  | tag("cold", faces="max_x")
  | tag("top", faces="max_z")
'''
material = "al_6061_t6"

[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [3, 1, 1]

[thermal]
q_dot = "5000.0 * (1.0 + x)"

[bc.hot]
fixed = true
temperature = 350.0

[bc.cold]
h = 25.0
t_inf = 300.0

[bc.top]
heat_flux = "1000.0 + 2000.0 * x"
"#;
    let (te_spec, te_mesh) = build_spec_and_mesh(te_toml);
    let te_exp = export_calculix_inp(&te_spec, &te_mesh).expect("export thermo-elastic");
    let te_inp = &te_exp.inp_content;
    assert!(te_inp.contains("*CONDUCTIVITY"));
    assert!(te_inp.contains("*EXPANSION, ZERO="));
    assert!(te_inp.contains("*INITIAL CONDITIONS, TYPE=TEMPERATURE"));
    assert!(te_inp.contains("*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE"));
    assert!(!te_inp.contains("*HEAT TRANSFER"));
    assert!(!te_inp.contains("*STATIC"));
    assert!(te_inp.contains("U, NT"));
    assert!(te_inp.contains("S, E, HFL"));
    assert!(te_inp.contains("PATCH_HOT, 11, 11,"));
    assert!(te_inp.contains("PATCH_HOT, 1, 3, 0.0"));
    assert!(te_inp.contains("*FILM"));
    assert!(te_inp.contains("SURF_COLD, F,"));
    assert!(te_inp.contains("*DFLUX"));
    assert!(te_inp.contains(", BF,"));
    assert_eq!(te_exp.summary.n_steps, 1);
    let te_lint = lint_calculix_inp(te_inp);
    assert!(
        te_lint.passed && te_lint.warning_count == 0,
        "coupled thermo-elastic deck must pass lint cleanly: {:?}",
        te_lint.issues
    );
    assert_eq!(
        te_lint.summary.step_kinds,
        vec!["UNCOUPLED TEMPERATURE-DISPLACEMENT".to_string()]
    );

    // 3. Oblique roller uses *TRANSFORM + local DOF 1 *BOUNDARY and writes clean bundle to disk
    let roller_toml = r#"
name = "oblique_roller_case"
geometry = '''
box(0.1, 0.1, 0.1)
  | tag("base", faces="min_z")
  | tag("side", faces="max_x")
'''
material = "pla_fdm"

[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [1, 1, 1]

[bc.base]
fixed = true

[bc.side]
roller = [0.7071067811865476, 0.7071067811865476, 0.0]
"#;
    let (r_spec, r_mesh) = build_spec_and_mesh(roller_toml);
    let r_exp = export_calculix_inp(&r_spec, &r_mesh).expect("export oblique roller");
    assert!(r_exp.inp_content.contains("*TRANSFORM, NSET="));
    assert!(r_exp.inp_content.contains("TYPE=R"));
    assert!(r_exp.summary.n_transform_sets >= 1);

    let tmp_dir = std::env::temp_dir().join(format!(
        "forma_fea_export_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let bundle = export_calculix_bundle(&r_spec, &r_mesh, &tmp_dir).expect("write bundle");
    assert!(bundle.inp_path.is_file());
    assert!(bundle.run_script_path.is_file());
    let script = std::fs::read_to_string(&bundle.run_script_path).expect("read run_ccx.sh");
    assert!(script.contains("ccx -i oblique_roller_case"));
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn all_valid_exported_decks_pass_lint_inp_with_zero_errors() {
    let cases = [
        // 1. C3D10 structural cantilever
        (
            "c3d10_cantilever",
            r#"
name = "c3d10_cantilever"
geometry = '''
units("mm")
beam = box(100, 20, 20)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.02
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -500.0]
"#,
            0usize,
        ),
        // 2. C3D20 structured hex with spatial pressure
        (
            "c3d20_plate",
            r#"
name = "c3d20_plate"
geometry = '''
box(0.1, 0.08, 0.02)
  | tag("base", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "quadratic"
divisions = [2, 2, 1]
[bc.base]
fixed = true
[bc.top]
pressure = "1e6 * (1.0 + 2.0 * x)"
"#,
            0usize,
        ),
        // 3. C3D8 3-plane orthogonal symmetry rollers + tension
        (
            "c3d8_symmetry",
            r#"
name = "c3d8_symmetry"
geometry = '''
box(0.1, 0.1, 0.1)
  | tag("sym_x", faces="min_x")
  | tag("sym_y", faces="min_y")
  | tag("sym_z", faces="min_z")
  | tag("pull", faces="max_x")
'''
material = "ti_6al_4v"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [2, 2, 2]
[bc.sym_x]
roller = true
[bc.sym_y]
roller = true
[bc.sym_z]
roller = true
[bc.pull]
pressure = -1.0e7
"#,
            0usize,
        ),
        // 4. Pure thermal steady-state conduction with convection
        (
            "thermal_block",
            r#"
name = "thermal_block"
mode = "thermal"
geometry = '''
box(0.1, 0.05, 0.05)
  | tag("hot", faces="min_x")
  | tag("conv", faces="max_x")
'''
material = "al_6061_t6"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [3, 1, 1]
[bc.hot]
heat_flux = 5000.0
[bc.conv]
h = 40.0
t_inf = 295.0
"#,
            0usize,
        ),
        // 5. Thermo-elastic direct delta_t constrained bar
        (
            "thermo_delta_t",
            r#"
name = "thermo_delta_t"
geometry = '''
box(0.2, 0.02, 0.02)
  | tag("end_a", faces="min_x")
  | tag("end_b", faces="max_x")
'''
material = "steel_304"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [4, 1, 1]
[thermal]
delta_t = 50.0
[bc.end_a]
fixed = true
[bc.end_b]
disp = [0.0, "free", "free"]
"#,
            0usize,
        ),
        // 6. Thermo-elastic coupled heat transfer + static
        (
            "thermo_coupled",
            r#"
name = "thermo_coupled"
geometry = '''
box(0.1, 0.02, 0.02)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "brass_c360"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [3, 1, 1]
[bc.root]
fixed = true
temperature = 350.0
[bc.tip]
h = 30.0
t_inf = 293.15
"#,
            0usize,
        ),
        // 7. Oblique 45-deg roller (*TRANSFORM) combined with X and Z rollers constrains all 6 RBMs
        (
            "oblique_transform_roller",
            r#"
name = "oblique_transform_roller"
geometry = '''
box(0.1, 0.1, 0.1)
  | tag("sym_z", faces="min_z")
  | tag("sym_x", faces="min_x")
  | tag("oblique", faces="max_x")
  | tag("top", faces="max_z")
'''
material = "steel_a36"
[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [1, 1, 1]
[bc.sym_z]
roller = true
[bc.sym_x]
roller = true
[bc.oblique]
roller = [0.7071067811865476, 0.7071067811865476, 0.0]
[bc.top]
pressure = 1.0e5
"#,
            0usize,
        ),
        // 8. C3D4 diagnostic opt-in passes with 0 errors and emits shear-locking warning
        (
            "c3d4_warn_only",
            r#"
name = "c3d4_warn_only"
geometry = '''
box(0.1, 0.02, 0.02)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "steel_a36"
[mesh]
strategy = "tet"
order = "linear"
target_edge_length = 0.025
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -100.0]
"#,
            1usize,
        ),
    ];

    for (label, toml, expected_warnings) in cases {
        let (spec, mesh) = build_spec_and_mesh(toml);
        let exported = export_calculix_inp(&spec, &mesh)
            .unwrap_or_else(|e| panic!("export '{label}' failed: {e}"));
        let report = lint_calculix_inp(&exported.inp_content);
        assert!(
            report.passed,
            "exported '{label}' must pass lint_inp with 0 errors; got issues: {:?}",
            report.issues
        );
        assert_eq!(
            report.warning_count, expected_warnings,
            "exported '{label}' expected {expected_warnings} warning(s), got {:?}",
            report.issues
        );
    }
}

#[test]
fn lint_inp_catches_inverted_c3d10_and_nonpositive_midnode_jacobian() {
    // Single right-handed C3D10 tet vs inverted C3D10 tet (corners 2 and 3 swapped).
    let inverted_c3d10 = r#"
*HEADING
Inverted C3D10 test
*NODE, NSET=NALL
1, 0.0, 0.0, 0.0
2, 0.1, 0.0, 0.0
3, 0.0, 0.1, 0.0
4, 0.0, 0.0, 0.1
5, 0.05, 0.0, 0.0
6, 0.05, 0.05, 0.0
7, 0.0, 0.05, 0.0
8, 0.0, 0.0, 0.05
9, 0.05, 0.0, 0.05
10, 0.0, 0.05, 0.05
*ELEMENT, TYPE=C3D10, ELSET=EALL
1, 1, 3, 2, 4, 7, 6, 5, 8, 10, 9
*NSET, NSET=BASE
1, 2, 3, 5, 6, 7
*MATERIAL, NAME=STEEL
*ELASTIC
2.0e11, 0.3
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
*STEP
*STATIC
*BOUNDARY
BASE, 1, 3, 0.0
*END STEP
"#;
    let rep = lint_calculix_inp(inverted_c3d10);
    assert!(!rep.passed);
    assert_eq!(rep.summary.inverted_elements, 1);
    assert!(
        rep.issues
            .iter()
            .any(|i| i.rule_id == "INP-MESH-INVERTED-ELEMENT"
                && i.severity == InpLintSeverity::Error),
        "expected INP-MESH-INVERTED-ELEMENT, got {:?}",
        rep.issues
    );

    // Right-handed corners, but mid-edge node 5 shifted past the 3/4 point along edge (1,2)
    // -> quadratic C3D10 fold-over causing negative Jacobian even with positive corners!
    let bad_midnode_c3d10 = r#"
*HEADING
Bad midnode C3D10
*NODE, NSET=NALL
1, 0.0, 0.0, 0.0
2, 0.1, 0.0, 0.0
3, 0.0, 0.1, 0.0
4, 0.0, 0.0, 0.1
5, 0.095, 0.0, 0.0
6, 0.05, 0.05, 0.0
7, 0.0, 0.05, 0.0
8, 0.0, 0.0, 0.05
9, 0.05, 0.0, 0.05
10, 0.0, 0.05, 0.05
*ELEMENT, TYPE=C3D10, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
*NSET, NSET=BASE
1, 2, 3, 5, 6, 7
*MATERIAL, NAME=STEEL
*ELASTIC
2.0e11, 0.3
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
*STEP
*STATIC
*BOUNDARY
BASE, 1, 3, 0.0
*END STEP
"#;
    let rep2 = lint_calculix_inp(bad_midnode_c3d10);
    assert!(!rep2.passed);
    assert!(rep2.summary.nonpositive_jacobian_elements >= 1);
    assert!(
        rep2.issues
            .iter()
            .any(|i| i.rule_id == "INP-MESH-NONPOSITIVE-JACOBIAN"
                && i.severity == InpLintSeverity::Error),
        "expected INP-MESH-NONPOSITIVE-JACOBIAN, got {:?}",
        rep2.issues
    );

    // Inverted C3D8 hexahedron (top and bottom faces swapped -> negative volume)
    let inverted_c3d8 = r#"
*HEADING
Inverted C3D8
*NODE, NSET=NALL
1, 0.0, 0.0, 0.0
2, 0.1, 0.0, 0.0
3, 0.1, 0.1, 0.0
4, 0.0, 0.1, 0.0
5, 0.0, 0.0, 0.1
6, 0.1, 0.0, 0.1
7, 0.1, 0.1, 0.1
8, 0.0, 0.1, 0.1
*ELEMENT, TYPE=C3D8, ELSET=EALL
1, 5, 6, 7, 8, 1, 2, 3, 4
*MATERIAL, NAME=STEEL
*ELASTIC
2.0e11, 0.3
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
*STEP
*STATIC
*BOUNDARY
1, 1, 3, 0.0
2, 1, 3, 0.0
3, 1, 3, 0.0
*END STEP
"#;
    let rep3 = lint_calculix_inp(inverted_c3d8);
    assert!(!rep3.passed);
    assert_eq!(rep3.summary.inverted_elements, 1);
    assert!(rep3
        .issues
        .iter()
        .any(|i| i.rule_id == "INP-MESH-INVERTED-ELEMENT"));
}

#[test]
fn lint_inp_catches_rigid_body_underconstraint_and_floating_thermal_modes() {
    let base_hex = r#"
*HEADING
Unit cube C3D8
*NODE, NSET=NALL
1, 0.0, 0.0, 0.0
2, 0.1, 0.0, 0.0
3, 0.1, 0.1, 0.0
4, 0.0, 0.1, 0.0
5, 0.0, 0.0, 0.1
6, 0.1, 0.0, 0.1
7, 0.1, 0.1, 0.1
8, 0.0, 0.1, 0.1
*ELEMENT, TYPE=C3D8, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*MATERIAL, NAME=STEEL
*ELASTIC
2.0e11, 0.3
*CONDUCTIVITY
50.0
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
"#;

    // 1. Zero BCs -> all 6 rigid modes unconstrained.
    let zero_bc = format!("{base_hex}\n*STEP\n*STATIC\n*END STEP\n");
    let r0 = lint_calculix_inp(&zero_bc);
    assert!(!r0.passed);
    assert_eq!(r0.summary.unconstrained_rigid_modes.len(), 6);
    assert!(r0
        .issues
        .iter()
        .any(|i| i.rule_id == "INP-BC-RIGID-BODY-MODE"));

    // 2. Single fixed node -> 3 rotational rigid modes remain unconstrained!
    let one_node = format!(
        "{base_hex}\n*STEP\n*STATIC\n*BOUNDARY\n1, 1, 3, 0.0\n*END STEP\n"
    );
    let r1 = lint_calculix_inp(&one_node);
    assert!(!r1.passed);
    assert_eq!(
        r1.summary.unconstrained_rigid_modes.len(),
        3,
        "single fixed node leaves 3 rotational modes free: {:?}",
        r1.summary.unconstrained_rigid_modes
    );

    // 3. Two collinear fixed nodes along X -> 1 rotation mode (Rx) remains unconstrained!
    let collinear = format!(
        "{base_hex}\n*STEP\n*STATIC\n*BOUNDARY\n1, 1, 3, 0.0\n2, 1, 3, 0.0\n*END STEP\n"
    );
    let r2 = lint_calculix_inp(&collinear);
    assert!(!r2.passed);
    assert_eq!(
        r2.summary.unconstrained_rigid_modes.len(),
        1,
        "collinear nodes along X leave Rx free: {:?}",
        r2.summary.unconstrained_rigid_modes
    );

    // 4. Missing Z constraint on face -> Tz unconstrained.
    let no_z = format!(
        "{base_hex}\n*STEP\n*STATIC\n*BOUNDARY\n1, 1, 2, 0.0\n2, 1, 2, 0.0\n3, 1, 2, 0.0\n4, 1, 2, 0.0\n*END STEP\n"
    );
    let r3 = lint_calculix_inp(&no_z);
    assert!(!r3.passed);
    assert!(r3
        .summary
        .unconstrained_rigid_modes
        .iter()
        .any(|m| m.contains("Tz")));

    // 5. Thermal floating temperature (only *DFLUX, no DOF 11 and no *FILM) -> error!
    let floating_therm = format!(
        "{base_hex}\n*STEP\n*HEAT TRANSFER, STEADY STATE\n1.0, 1.0\n*DFLUX\n1, BF, 1000.0\n*END STEP\n"
    );
    let rt = lint_calculix_inp(&floating_therm);
    assert!(!rt.passed);
    assert!(rt
        .issues
        .iter()
        .any(|i| i.rule_id == "INP-BC-UNCONSTRAINED-THERMAL"));
}

#[test]
fn lint_inp_catches_syntax_material_unit_mismatch_and_fortran_issues() {
    let broken = r#"
*HEADING
Broken deck
*NODE, NSET=NALL
1, 0.0, 0.0, 0.0
2, 100.0, 0.0, 0.0
3, 0.0, 100.0, 0.0
4, 0.0, 0.0, 100.0
*ELEMENT, TYPE=C3D4, ELSET=EALL
1, 1, 2, 3, 4
*SURFACE, NAME=S_BAD, TYPE=ELEMENT
1, S6
*MATERIAL, NAME=BADMAT
*ELASTIC
210000.0, 0.55
*SOLID SECTION, ELSET=EALL, MATERIAL=MISSING_MAT
*STEP
*STATIC
*BOUNDARY
1, 1, 3, 0.0
2, 1, 3, 0.0
3, 1, 3, 0.0
*DSLOAD
S_BAD, PNEW, 100.0
"#;
    let rep = lint_calculix_inp(broken);
    assert!(!rep.passed);
    let ids: Vec<&str> = rep.issues.iter().map(|i| i.rule_id.as_str()).collect();
    assert!(ids.contains(&"INP-MAT-INVALID-POISSON"), "got {ids:?}");
    assert!(ids.contains(&"INP-REF-MISSING-MATERIAL"), "got {ids:?}");
    assert!(ids.contains(&"INP-SYNTAX-UNCLOSED-STEP"), "got {ids:?}");
    assert!(ids.contains(&"INP-REF-INVALID-FACE"), "got {ids:?}");
    assert!(ids.contains(&"INP-UNIT-MISMATCH"), "got {ids:?}");
    assert!(ids.contains(&"INP-ELEM-C3D4-LOCKING"), "got {ids:?}");
    assert!(ids.contains(&"INP-FORTRAN-SUBROUTINE"), "got {ids:?}");

    let compact = rep.format_compact();
    assert!(compact.contains("INP lint FAIL"));
    assert!(compact.contains("INP-MAT-INVALID-POISSON"));

    // Verify file-based entrypoint works cleanly too.
    let tmp = std::env::temp_dir().join(format!("forma_fea_lint_{}.inp", std::process::id()));
    std::fs::write(&tmp, broken).expect("write temp inp");
    let file_rep = lint_calculix_inp_file(&tmp).expect("lint file");
    assert_eq!(file_rep.error_count, rep.error_count);
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn lint_inp_rejects_element_id_under_dsload_and_accepts_spatial_dload() {
    let base_hex = r#"
*HEADING
Pressure card test
*NODE, NSET=NALL
1, 0.0, 0.0, 0.0
2, 0.1, 0.0, 0.0
3, 0.1, 0.1, 0.0
4, 0.0, 0.1, 0.0
5, 0.0, 0.0, 0.1
6, 0.1, 0.0, 0.1
7, 0.1, 0.1, 0.1
8, 0.0, 0.1, 0.1
*ELEMENT, TYPE=C3D8, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*NSET, NSET=BASE
1, 2, 3, 4
*SURFACE, NAME=SURF_TOP, TYPE=ELEMENT
1, S2
*MATERIAL, NAME=STEEL
*ELASTIC
2.0e11, 0.3
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
"#;

    // 1. Invalid: element ID + P2 under *DSLOAD MUST be rejected!
    let bad_dsload_elem = format!(
        "{base_hex}\n*STEP\n*STATIC\n*BOUNDARY\nBASE, 1, 3, 0.0\n*DSLOAD\n1, P2, 1.0e5\n*END STEP\n"
    );
    let r_bad = lint_calculix_inp(&bad_dsload_elem);
    assert!(!r_bad.passed, "element ID under *DSLOAD must fail lint");
    assert!(
        r_bad
            .issues
            .iter()
            .any(|i| i.rule_id == "INP-LOAD-DSLOAD-ELEMENT-ID"),
        "expected INP-LOAD-DSLOAD-ELEMENT-ID, got {:?}",
        r_bad.issues
    );

    // 2. Invalid: *SURFACE with face-numbered label P2 under *DSLOAD MUST be rejected!
    let bad_dsload_label = format!(
        "{base_hex}\n*STEP\n*STATIC\n*BOUNDARY\nBASE, 1, 3, 0.0\n*DSLOAD\nSURF_TOP, P2, 1.0e5\n*END STEP\n"
    );
    let r_bad_lbl = lint_calculix_inp(&bad_dsload_label);
    assert!(!r_bad_lbl.passed);
    assert!(
        r_bad_lbl
            .issues
            .iter()
            .any(|i| i.rule_id == "INP-LOAD-DSLOAD-FACE-LABEL"),
        "expected INP-LOAD-DSLOAD-FACE-LABEL, got {:?}",
        r_bad_lbl.issues
    );

    // 3. Valid: element ID + P2 under *DLOAD AND uniform SURF_TOP, P under *DSLOAD pass cleanly!
    let valid_both = format!(
        "{base_hex}\n*STEP\n*STATIC\n*BOUNDARY\nBASE, 1, 3, 0.0\n*DSLOAD\nSURF_TOP, P, 1.0e5\n*DLOAD\n1, P2, 2.0e5\n*END STEP\n"
    );
    let r_ok = lint_calculix_inp(&valid_both);
    assert!(
        r_ok.passed && r_ok.warning_count == 0,
        "valid *DSLOAD surface + *DLOAD element face must pass cleanly: {:?}",
        r_ok.issues
    );
}

#[test]
fn export_and_lint_multi_load_case_coupled_thermo_elastic_and_constraint_checks() {
    let mlc_te_toml = r#"
name = "multi_lc_thermo_elastic"
geometry = '''
box(0.1, 0.02, 0.02)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"

[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [3, 1, 1]

[bc.root]
fixed = true
temperature = 350.0

[load_case.mild.bc.tip]
h = 30.0
t_inf = 300.0

[load_case.hot.bc.tip]
temperature = 420.0
pressure = 1.0e6
"#;
    let (spec, mesh) = build_spec_and_mesh(mlc_te_toml);
    let exp = export_calculix_inp(&spec, &mesh).expect("export multi-LC thermo-elastic");
    assert_eq!(exp.summary.n_steps, 2);
    assert_eq!(
        exp.inp_content
            .matches("*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE")
            .count(),
        2
    );
    assert!(exp.inp_content.contains("*BOUNDARY, OP=NEW"));
    assert!(exp.inp_content.contains("*FILM, OP=NEW"));
    assert!(exp.inp_content.contains("U, NT"));
    assert!(exp.inp_content.contains("S, E, HFL"));

    let lint = lint_calculix_inp(&exp.inp_content);
    assert!(
        lint.passed && lint.warning_count == 0,
        "multi-LC coupled thermo-elastic deck must pass cleanly: {:?}",
        lint.issues
    );

    // Verify lint_inp checks BOTH structural RBMs AND thermal constraints in *UNCOUPLED TEMPERATURE-DISPLACEMENT!
    let base_te = r#"
*HEADING
Uncoupled check
*NODE, NSET=NALL
1, 0.0, 0.0, 0.0
2, 0.1, 0.0, 0.0
3, 0.1, 0.1, 0.0
4, 0.0, 0.1, 0.0
5, 0.0, 0.0, 0.1
6, 0.1, 0.0, 0.1
7, 0.1, 0.1, 0.1
8, 0.0, 0.1, 0.1
*ELEMENT, TYPE=C3D8, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*NSET, NSET=BASE
1, 2, 3, 4
*MATERIAL, NAME=AL
*ELASTIC
6.9e10, 0.33
*CONDUCTIVITY
167.0
*EXPANSION, ZERO=293.15
2.36e-5
*SOLID SECTION, ELSET=EALL, MATERIAL=AL
*INITIAL CONDITIONS, TYPE=TEMPERATURE
NALL, 293.15
"#;
    // Missing thermal constraint (only mechanical BASE, 1, 3, 0.0) -> must fail INP-BC-UNCONSTRAINED-THERMAL!
    let missing_therm = format!(
        "{base_te}\n*STEP\n*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE\n1.0, 1.0\n*BOUNDARY\nBASE, 1, 3, 0.0\n*END STEP\n"
    );
    let r_mt = lint_calculix_inp(&missing_therm);
    assert!(!r_mt.passed);
    assert!(r_mt
        .issues
        .iter()
        .any(|i| i.rule_id == "INP-BC-UNCONSTRAINED-THERMAL"));

    // Missing structural constraint (only thermal BASE, 11, 11, 350.0) -> must fail INP-BC-RIGID-BODY-MODE!
    let missing_mech = format!(
        "{base_te}\n*STEP\n*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE\n1.0, 1.0\n*BOUNDARY\nBASE, 11, 11, 350.0\n*END STEP\n"
    );
    let r_mm = lint_calculix_inp(&missing_mech);
    assert!(!r_mm.passed);
    assert!(r_mm
        .issues
        .iter()
        .any(|i| i.rule_id == "INP-BC-RIGID-BODY-MODE"));
}

#[test]
fn export_shared_oblique_roller_nodes_preserve_both_normal_constraints() {
    // Two intersecting oblique rollers (min_x and min_y share an edge) + Cartesian min_z roller.
    // Shared edge between min_x and min_y gets a rank-2 orthonormal *TRANSFORM locking local DOFs 1..2;
    // corner shared by all 3 non-coplanar rollers gets locked in all 3 DOFs (ROLLER_LOCKED, 1, 3, 0.0)!
    let toml = r#"
name = "dual_oblique_rollers"
geometry = '''
box(0.1, 0.1, 0.1)
  | tag("oblique_a", faces="min_x")
  | tag("oblique_b", faces="min_y")
  | tag("sym_z", faces="min_z")
  | tag("top", faces="max_z")
'''
material = "steel_a36"

[mesh]
strategy = "structured_hex"
order = "linear"
divisions = [2, 2, 2]

[bc.oblique_a]
roller = [0.8, 0.6, 0.0]

[bc.oblique_b]
roller = [0.0, 0.8, 0.6]

[bc.sym_z]
roller = true

[bc.top]
pressure = 1.0e5
"#;
    let (spec, mesh) = build_spec_and_mesh(toml);
    let exp = export_calculix_inp(&spec, &mesh).expect("export dual oblique rollers");
    let inp = &exp.inp_content;

    // Must emit distinct transform sets: single-patch oblique_a, single-patch oblique_b,
    // AND shared rank-2 transform set locking BOTH normals (1, 2, 0.0) without dropping either!
    assert!(
        exp.summary.n_transform_sets >= 3,
        "expected >= 3 transform sets (patch A, patch B, shared edge), got {}:\n{inp}",
        exp.summary.n_transform_sets
    );
    assert!(
        inp.contains("TR_SHARED_"),
        "shared oblique roller edge must get a dedicated TR_SHARED_* transform:\n{inp}"
    );
    assert!(
        inp.contains(", 1, 2, 0.0"),
        "shared rank-2 oblique roller nodes must lock local DOFs 1..2:\n{inp}"
    );
    assert!(
        inp.contains("ROLLER_LOCKED, 1, 3, 0.0"),
        "corner shared by 3 linearly independent rollers must lock all 3 DOFs:\n{inp}"
    );

    let lint = lint_calculix_inp(inp);
    assert!(
        lint.passed && lint.warning_count == 0,
        "dual oblique roller deck must pass lint cleanly with 0 unconstrained RBMs: {:?}",
        lint.issues
    );
}

