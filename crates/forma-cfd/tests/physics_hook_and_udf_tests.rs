use std::collections::BTreeMap;

use forma_cfd::case_spec::{CaseSpec, HookField, HookTarget, PhysicsHookSpec};
use forma_cfd::physics_hook::{CompiledHook, CompiledHookSet, HookEvalContext, HookVariant};
use forma_cfd::udf_codegen::{
    emit_fluent_udf, emit_fluent_udf_pair, emit_openfoam_coded_hooks_pair, OpenFoamHookKind,
};
use forma_cfd::udf_lint::{lint_fluent_udf, UdfLintSeverity};

fn make_hook(
    name: &str,
    target: HookTarget,
    field: HookField,
    patch: Option<&str>,
    baseline: &str,
    params: &[(&str, f64)],
) -> PhysicsHookSpec {
    PhysicsHookSpec {
        name: name.to_string(),
        target,
        field,
        patch: patch.map(str::to_string),
        baseline: baseline.to_string(),
        variant: None,
        params: params
            .iter()
            .map(|(k, v)| ((*k).to_string(), *v))
            .collect::<BTreeMap<_, _>>(),
        variant_params: BTreeMap::new(),
        fluent_udf_name: None,
    }
}

fn with_variant(
    mut spec: PhysicsHookSpec,
    variant: Option<&str>,
    variant_params: &[(&str, f64)],
) -> PhysicsHookSpec {
    spec.variant = variant.map(str::to_string);
    spec.variant_params = variant_params
        .iter()
        .map(|(k, v)| ((*k).to_string(), *v))
        .collect::<BTreeMap<_, _>>();
    spec
}

#[test]
fn compiles_and_evaluates_parabolic_pipe_profile_for_baseline_and_variant() {
    // Hagen-Poiseuille parabolic profile: u(r) = u_max * (1 - (r / R)^2)
    // Variant overrides both u_max and exponent via variant expression + variant_params.
    let spec = with_variant(
        make_hook(
            "inlet_vel",
            HookTarget::BoundaryProfile,
            HookField::VelocityX,
            Some("inlet"),
            "u_max * (1.0 - (r / R)^2)",
            &[("u_max", 0.5), ("R", 0.01)],
        ),
        Some("u_max * (1.0 - (r / R)^4)"),
        &[("u_max", 0.8)],
    );

    let hook = CompiledHook::compile(&spec).expect("parabolic profile should compile");
    assert!(hook.has_variant());

    let ctx_center = HookEvalContext::from_position([0.0, 0.0, 0.0]);
    let ctx_mid = HookEvalContext::from_position([0.005, 0.0, 0.0]);
    let ctx_wall = HookEvalContext::from_position([0.01, 0.0, 0.0]);

    // Independent analytical expectations:
    // Baseline: center = 0.5, mid (r/R = 0.5) = 0.5 * 0.75 = 0.375, wall = 0.0
    assert!((hook.eval(HookVariant::Baseline, &ctx_center) - 0.5).abs() < 1e-12);
    assert!((hook.eval(HookVariant::Baseline, &ctx_mid) - 0.375).abs() < 1e-12);
    assert!(hook.eval(HookVariant::Baseline, &ctx_wall).abs() < 1e-12);

    // Variant: u_max=0.8, R=0.01 inherited; center = 0.8, mid (r/R = 0.5) = 0.8 * (1 - 1/16) = 0.75, wall = 0.0
    assert!((hook.eval(HookVariant::Variant, &ctx_center) - 0.8).abs() < 1e-12);
    assert!((hook.eval(HookVariant::Variant, &ctx_mid) - 0.75).abs() < 1e-12);
    assert!(hook.eval(HookVariant::Variant, &ctx_wall).abs() < 1e-12);
}

#[test]
fn supports_all_context_variables_precedence_and_variant_param_only_override() {
    // Baseline has no separate variant expression, only variant_params overriding gain.
    let spec = with_variant(
        make_hook(
            "field_combo",
            HookTarget::VolumetricSource,
            HookField::HeatSource,
            None,
            "-x^2 + 2.0 * y - z / 4.0 + r + t + (T - 300.0) + (temp - 300.0) + p * 1e-3 + u + 2*v + 3*w + gain * pi",
            &[("gain", 1.0)],
        ),
        None,
        &[("gain", 2.0)],
    );

    let set = CompiledHookSet::compile(&[spec]).expect("hook set should compile");
    assert!(set.has_variant());
    assert_eq!(set.len(), 1);

    let ctx = HookEvalContext {
        x: 3.0,
        y: 4.0,
        z: 8.0,
        r: 5.0,
        t: 1.5,
        temp: 310.0,
        p: 2000.0,
        u: 0.25,
        v: 0.5,
        w: 1.0,
    };

    // -9 + 8 - 2 + 5 + 1.5 + 10 + 10 + 2 + 0.25 + 1 + 3 = 29.75
    let expected_base = 29.75 + std::f64::consts::PI;
    let expected_var = 29.75 + 2.0 * std::f64::consts::PI;

    let actual_base = set
        .eval("field_combo", HookVariant::Baseline, &ctx)
        .expect("baseline eval");
    let actual_var = set
        .eval("field_combo", HookVariant::Variant, &ctx)
        .expect("variant eval");

    assert!((actual_base - expected_base).abs() < 1e-11);
    assert!((actual_var - expected_var).abs() < 1e-11);
}

#[test]
fn evaluates_math_functions_and_temperature_dependent_viscosity() {
    // Exponential viscosity law + all standard math functions.
    let visc_spec = with_variant(
        make_hook(
            "temp_viscosity",
            HookTarget::MaterialProperty,
            HookField::Viscosity,
            None,
            "clamp(mu0 * exp(-beta * (T - T_ref)), mu_min, mu_max)",
            &[
                ("mu0", 1.0e-3),
                ("beta", 0.02),
                ("T_ref", 300.0),
                ("mu_min", 2.0e-4),
                ("mu_max", 2.0e-3),
            ],
        ),
        Some("mu0 * pow(T / T_ref, -1.5)"),
        &[],
    );

    let hook = CompiledHook::compile(&visc_spec).expect("viscosity hook should compile");
    let ctx_350 = HookEvalContext::default().with_temperature(350.0);
    let expected_base = (1.0e-3 * (-0.02_f64 * 50.0).exp()).clamp(2.0e-4, 2.0e-3);
    let expected_var = 1.0e-3 * (350.0_f64 / 300.0).powf(-1.5);
    assert!((hook.eval(HookVariant::Baseline, &ctx_350) - expected_base).abs() < 1e-12);
    assert!((hook.eval(HookVariant::Variant, &ctx_350) - expected_var).abs() < 1e-12);

    // Clamping floor at very high temperature (600K -> exp(-6) * 1e-3 ~ 2.48e-6 -> clamped to 2e-4)
    let ctx_600 = HookEvalContext::default().with_temperature(600.0);
    assert!((hook.eval(HookVariant::Baseline, &ctx_600) - 2.0e-4).abs() < 1e-12);

    // Remaining math builtins: sqrt, abs, sin, cos, ln, min, max
    let math_spec = make_hook(
        "math_suite",
        HookTarget::VolumetricSource,
        HookField::HeatSource,
        None,
        "sqrt(abs(x)) + sin(pi / 2.0) + cos(0.0) + ln(exp(2.5)) + min(3.0, 5.0) + max(-2.0, 4.0)",
        &[],
    );
    let mhook = CompiledHook::compile(&math_spec).expect("math suite should compile");
    let ctx = HookEvalContext::from_position([-9.0, 0.0, 0.0]);
    // sqrt(9)=3 + sin(pi/2)=1 + cos(0)=1 + ln(e^2.5)=2.5 + min=3 + max=4 = 14.5
    assert!((mhook.eval(HookVariant::Baseline, &ctx) - 14.5).abs() < 1e-12);
}

#[test]
fn evaluates_conditional_step_profile_with_comparisons_logic_and_short_circuiting() {
    // Conditional heater strip with safe short-circuit division by r.
    let spec = make_hook(
        "step_heater",
        HookTarget::WallHeatFlux,
        HookField::HeatFlux,
        Some("heater"),
        "if(x >= x_start && x <= x_end, if(r > 0.0, q_base / r, q_base), if(x == 0.0 || !(y != 0.0), 10.0, 0.0))",
        &[("x_start", 0.1), ("x_end", 0.3), ("q_base", 50.0)],
    );

    let hook = CompiledHook::compile(&spec).expect("conditional hook should compile");

    // Inside strip with r > 0: 50 / 0.5 = 100
    let c1 = HookEvalContext::from_position([0.2, 0.0, 0.0]).with_radial(0.5);
    assert!((hook.eval(HookVariant::Baseline, &c1) - 100.0).abs() < 1e-12);

    // Inside strip with r == 0: short-circuits else branch -> 50 (no division by zero!)
    let c2 = HookEvalContext::from_position([0.2, 0.0, 0.0]).with_radial(0.0);
    assert!((hook.eval_checked(HookVariant::Baseline, &c2).expect("finite") - 50.0).abs() < 1e-12);

    // Outside strip at x == 0.0: 10.0
    let c3 = HookEvalContext::from_position([0.0, 0.5, 0.0]);
    assert!((hook.eval(HookVariant::Baseline, &c3) - 10.0).abs() < 1e-12);

    // Outside strip at x = 0.5, y = 0.5: 0.0
    let c4 = HookEvalContext::from_position([0.5, 0.5, 0.0]);
    assert!(hook.eval(HookVariant::Baseline, &c4).abs() < 1e-12);
}

#[test]
fn rejects_invalid_unsafe_div_zero_and_non_finite_hook_expressions() {
    type InvalidCase<'a> = (&'a str, &'a [(&'a str, f64)], &'a str);
    let cases: &[InvalidCase<'_>] = &[
        ("", &[], "empty expression"),
        ("unknown_var + 1.0", &[], "unknown identifier"),
        ("system(1)", &[], "unknown function"),
        ("x + 1; printf(0)", &[], "disallowed C punctuation"),
        ("1.0 / 0", &[], "division by integer literal zero"),
        ("x / 0.0", &[], "division by float literal zero"),
        ("x / (2.0 - 2.0)", &[], "division by constant-zero expression"),
        ("x / denom", &[("denom", 0.0)], "division by zero param"),
        ("1e999", &[], "overflow non-finite literal"),
        ("NaN + x", &[], "NaN constant"),
        ("inf * x", &[], "inf constant"),
        ("x + a", &[("a", f64::NAN)], "NaN param"),
        ("x + a", &[("a", f64::INFINITY)], "infinite param"),
        ("x + 1", &[("x", 2.0)], "shadowed builtin variable"),
        ("sqrt(1, 2)", &[], "wrong arity"),
        ("if(x + 1, 2, 3)", &[], "non-boolean condition in if"),
        ("x > 0", &[], "bare boolean top-level expression"),
        ("(x + 1", &[], "unclosed parenthesis"),
        ("x + * 2", &[], "malformed binary operator"),
        ("0 < x < 1", &[], "chained comparison"),
    ];

    for &(expr, params, desc) in cases {
        let spec = make_hook(
            "bad_hook",
            HookTarget::VolumetricSource,
            HookField::HeatSource,
            None,
            expr,
            params,
        );
        assert!(
            CompiledHook::compile(&spec).is_err(),
            "expected error for case '{desc}' (expr='{expr}')"
        );
    }

    // Duplicate hook names rejected in CompiledHookSet.
    let h1 = make_hook("dup", HookTarget::VolumetricSource, HookField::HeatSource, None, "1.0", &[]);
    let h2 = make_hook("dup", HookTarget::VolumetricSource, HookField::HeatSource, None, "2.0", &[]);
    assert!(CompiledHookSet::compile(&[h1, h2]).is_err());

    // Runtime non-finite evaluation caught by eval_checked.
    let sqrt_spec = make_hook("rt_nan", HookTarget::VolumetricSource, HookField::HeatSource, None, "sqrt(x)", &[]);
    let hook = CompiledHook::compile(&sqrt_spec).expect("compiles cleanly");
    assert!(hook
        .eval_checked(HookVariant::Baseline, &HookEvalContext::from_position([-1.0, 0.0, 0.0]))
        .is_err());
}

#[test]
fn udf_linter_passes_clean_parallel_fluent_udf_with_zero_false_positives() {
    let clean_udf = r#"
#include "udf.h"
#include <math.h>
/* Comment mentioning begin_c_loop(c, t), fopen("a","w"), C_T(c, t) must be ignored */
// Line comment: Message("begin_c_loop")

DEFINE_PROFILE(inlet_vel, f_thread, i)
{
#if !RP_HOST
    face_t f;
    real pos[ND_ND];
    begin_f_loop(f, f_thread)
    {
        F_CENTROID(pos, f, f_thread);
        F_PROFILE(f, f_thread, i) = 0.5 * (1.0 - (pos[0] * pos[0] + pos[1] * pos[1]) / 1e-4);
    }
    end_f_loop(f, f_thread)
#endif
}

DEFINE_ON_DEMAND(parallel_monitor)
{
    real total_vol = 0.0;
    real max_temp = -1.0e30;
    real min_temp = 1.0e30;
#if !RP_HOST
    Domain *d = Get_Domain(1);
    Thread *t;
    cell_t c;
    thread_loop_c(t, d)
    {
        if (FLUID_CELL_THREAD_P(t))
        {
            begin_c_loop_int(c, t)
            {
                real vol = C_VOLUME(c, t);
                real temp = C_T(c, t);
                total_vol += vol;
                if (temp > max_temp) max_temp = temp;
                if (temp < min_temp) min_temp = temp;
            }
            end_c_loop_int(c, t)
        }
    }
#if RP_NODE
    total_vol = PRF_GRSUM1(total_vol);
    max_temp = PRF_GRHIGH1(max_temp);
    min_temp = PRF_GRLOW1(min_temp);
#endif
    Message0("node0 check: begin_c_loop string ignored, vol=%g\n", total_vol);
#endif
    node_to_host_real_3(total_vol, max_temp, min_temp);
#if !RP_NODE
    {
        FILE *fp = fopen("summary.txt", "w");
        if (fp != NULL)
        {
            fprintf(fp, "vol=%g max=%g min=%g\n", total_vol, max_temp, min_temp);
            fclose(fp);
        }
        Message("Host summary: vol=%g max=%g min=%g\n", total_vol, max_temp, min_temp);
    }
#endif
}
"#;

    let report = lint_fluent_udf(clean_udf);
    assert!(
        report.passed && report.error_count == 0 && report.warning_count == 0,
        "expected clean report, got: {:?}",
        report.issues
    );
}

#[test]
fn udf_linter_detects_unguarded_host_mesh_access_and_node_io() {
    let buggy_udf = r#"#include "udf.h"
DEFINE_ADJUST(bad_adjust, d)
{
    Thread *t;
    cell_t c;
    thread_loop_c(t, d)
    {
        begin_c_loop_int(c, t)
        {
            real temp = C_T(c, t);
            (void)temp;
        }
        end_c_loop_int(c, t)
    }
}

DEFINE_EXECUTE_AT_END(bad_io)
{
#if !RP_HOST
    FILE *fp = fopen("out.csv", "w");
    fprintf(fp, "rank spam\n");
    Message("every compute node prints this\n");
#endif
}
"#;

    let report = lint_fluent_udf(buggy_udf);
    assert!(!report.passed);
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.rule_id == "MPI-HOST-MESH"
                && i.severity == UdfLintSeverity::Error
                && (i.line == 6 || i.line == 8)),
        "expected MPI-HOST-MESH error around line 6..8, got {:?}",
        report.issues
    );
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.rule_id == "MPI-NODE-IO"
                && i.severity == UdfLintSeverity::Error
                && i.line == 20),
        "expected MPI-NODE-IO Error for fopen on line 20, got {:?}",
        report.issues
    );
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.rule_id == "MPI-NODE-IO"
                && i.severity == UdfLintSeverity::Warning
                && i.line == 22),
        "expected MPI-NODE-IO Warning for Message on line 22, got {:?}",
        report.issues
    );
}

#[test]
fn udf_linter_detects_missing_prf_reduction_and_halo_double_counting() {
    let buggy_udf = r#"#include "udf.h"
DEFINE_ON_DEMAND(bad_reduction)
{
    real sum_q = 0.0;
    real peak_t = -1e30;
    real low_t = 1e30;
#if !RP_HOST
    Domain *d = Get_Domain(1);
    Thread *t;
    cell_t c;
    thread_loop_c(t, d)
    {
        begin_c_loop(c, t)
        {
            sum_q += C_VOLUME(c, t);
            if (C_T(c, t) > peak_t) peak_t = C_T(c, t);
            if (C_T(c, t) < low_t) low_t = C_T(c, t);
        }
        end_c_loop(c, t)
    }
#endif
}
"#;

    let report = lint_fluent_udf(buggy_udf);
    assert!(!report.passed);
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.rule_id == "MPI-HALO-DOUBLE-COUNT"
                && i.severity == UdfLintSeverity::Error
                && i.line == 13),
        "expected MPI-HALO-DOUBLE-COUNT on line 13, got {:?}",
        report.issues
    );
    let missing_reductions: Vec<_> = report
        .issues
        .iter()
        .filter(|i| i.rule_id == "MPI-MISSING-REDUCTION" && i.severity == UdfLintSeverity::Error)
        .collect();
    assert!(
        missing_reductions.len() >= 3,
        "expected missing reductions for sum_q, peak_t, low_t; got {:?}",
        report.issues
    );
    assert!(missing_reductions.iter().any(|i| i.suggestion.contains("PRF_GRSUM1")));
    assert!(missing_reductions.iter().any(|i| i.suggestion.contains("PRF_GRHIGH1")));
    assert!(missing_reductions.iter().any(|i| i.suggestion.contains("PRF_GRLOW1")));
}

#[test]
fn udf_linter_detects_mismatched_loops_and_unmatched_preprocessor_directives() {
    let broken_udf = r#"#include "udf.h"
DEFINE_ON_DEMAND(broken_macros)
{
#if !RP_HOST
    Domain *d = Get_Domain(1);
    Thread *t;
    cell_t c;
    thread_loop_c(t, d)
    {
        begin_c_loop_int(c, t)
        {
            real v = C_VOLUME(c, t);
            (void)v;
        }
        end_c_loop(c, t)
    }
#endif
#endif
}
"#;

    let report = lint_fluent_udf(broken_udf);
    assert!(!report.passed);
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.rule_id == "MACRO-LOOP-MISMATCH"
                && i.severity == UdfLintSeverity::Error
                && i.line == 15),
        "expected MACRO-LOOP-MISMATCH on line 15, got {:?}",
        report.issues
    );
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.rule_id == "PREPROC-UNMATCHED-IF"
                && i.severity == UdfLintSeverity::Error
                && i.line == 18),
        "expected PREPROC-UNMATCHED-IF on line 18, got {:?}",
        report.issues
    );

    // Also detect unclosed #if and unclosed begin_c_loop_int at EOF.
    let unclosed = r#"#include "udf.h"
DEFINE_ON_DEMAND(unclosed_fn)
{
#if !RP_HOST
    begin_c_loop_int(c, t)
    {
    }
}
"#;
    let r2 = lint_fluent_udf(unclosed);
    assert!(r2.issues.iter().any(|i| i.rule_id == "MACRO-LOOP-MISMATCH" && i.line == 5));
    assert!(r2.issues.iter().any(|i| i.rule_id == "PREPROC-UNMATCHED-IF" && i.line == 4));
}

#[test]
fn udf_linter_handles_else_branch_inversion_node_zero_blocks_and_message0_pitfall() {
    let udf = r#"#include "udf.h"
DEFINE_SOURCE(clean_src, c, t, dS, eqn)
{
    real temp = C_T(c, t);
    dS[eqn] = 0.0;
    return 100.0 * (temp - 300.0);
}

DEFINE_ON_DEMAND(else_and_node_zero)
{
    real max_t = -1e30;
#if RP_HOST
    Message("host branch is safe\n");
    Message0("pitfall: silent on host\n");
#else
    Domain *d = Get_Domain(1);
    Thread *t;
    cell_t c;
    thread_loop_c(t, d)
    {
        begin_c_loop_int(c, t)
        {
            real temp = C_T(c, t);
            if (temp > max_t)
            {
                max_t = temp;
            }
        }
        end_c_loop_int(c, t)
    }
    max_t = PRF_GRHIGH1(max_t);
    if (I_AM_NODE_ZERO_P)
    {
        FILE *fp = fopen("node0.txt", "w");
        if (fp) { fprintf(fp, "%g\n", max_t); fclose(fp); }
    }
#endif
}
"#;

    let report = lint_fluent_udf(udf);
    // Only issue should be the Message0-on-RP_HOST warning on line 14!
    assert!(report.passed, "expected 0 errors, got {:?}", report.issues);
    assert_eq!(report.error_count, 0, "unexpected errors: {:?}", report.issues);
    assert_eq!(
        report.warning_count, 1,
        "expected exactly 1 warning for Message0 on RP_HOST, got {:?}",
        report.issues
    );
    assert_eq!(report.issues[0].rule_id, "MPI-NODE-IO");
    assert_eq!(report.issues[0].line, 14);
}

fn assert_balanced_delimiters(text: &str, label: &str) {
    let mut brace = 0i32;
    let mut paren = 0i32;
    let mut code_blocks = 0i32;
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_str = !in_str;
            i += 1;
            continue;
        }
        if !in_str {
            if b == b'#' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                code_blocks += 1;
                i += 2;
                continue;
            }
            if b == b'#' && i + 1 < bytes.len() && bytes[i + 1] == b'}' {
                code_blocks -= 1;
                assert!(code_blocks >= 0, "{label}: unmatched '#}}' delimiter");
                i += 2;
                continue;
            }
            match b {
                b'{' => brace += 1,
                b'}' => {
                    brace -= 1;
                    assert!(brace >= 0, "{label}: unmatched '}}'");
                }
                b'(' => paren += 1,
                b')' => {
                    paren -= 1;
                    assert!(paren >= 0, "{label}: unmatched ')'");
                }
                _ => {}
            }
        }
        i += 1;
    }
    assert_eq!(brace, 0, "{label}: unbalanced '{{'/'}}'");
    assert_eq!(paren, 0, "{label}: unbalanced '('/')'");
    assert_eq!(code_blocks, 0, "{label}: unbalanced '#{{'/'#}}'");
}

fn build_multi_target_hook_set() -> CompiledHookSet {
    let mut inlet = with_variant(
        make_hook(
            "inlet_vel",
            HookTarget::BoundaryProfile,
            HookField::VelocityX,
            Some("inlet"),
            "u_max * (1.0 - (r / R)^2)",
            &[("u_max", 0.5), ("R", 0.01)],
        ),
        Some("u_max * (1.0 - (r / R)^4)"),
        &[("u_max", 0.8)],
    );
    inlet.fluent_udf_name = Some("custom_inlet_profile".to_string());

    let heat_src = with_variant(
        make_hook(
            "vol_heater",
            HookTarget::VolumetricSource,
            HookField::HeatSource,
            None,
            "if(x >= 0.05 && x <= 0.15, q_dot, 0.0)",
            &[("q_dot", 2.5e5)],
        ),
        None,
        &[("q_dot", 5.0e5)],
    );

    let mom_src = make_hook(
        "drag_x",
        HookTarget::VolumetricSource,
        HookField::MomentumSourceX,
        None,
        "-c_drag * abs(u) * u",
        &[("c_drag", 12.0)],
    );

    let visc = with_variant(
        make_hook(
            "temp_visc",
            HookTarget::MaterialProperty,
            HookField::Viscosity,
            None,
            "clamp(mu0 * exp(-beta * (T - T_ref)), mu_min, mu_max)",
            &[
                ("mu0", 1.0e-3),
                ("beta", 0.02),
                ("T_ref", 300.0),
                ("mu_min", 2.0e-4),
                ("mu_max", 2.0e-3),
            ],
        ),
        Some("mu0 * pow(T / T_ref, -1.5)"),
        &[],
    );

    let wall_flux = make_hook(
        "wall_flux",
        HookTarget::WallHeatFlux,
        HookField::HeatFlux,
        Some("heater"),
        "q0 * (1.0 + 0.2 * sin(2.0 * pi * x / L))",
        &[("q0", 1500.0), ("L", 0.2)],
    );

    let adjust = make_hook(
        "thermal_metric",
        HookTarget::Adjust,
        HookField::Temperature,
        None,
        "ln(max(T, 1.0)) + sqrt(abs(p)) + cos(0.0)",
        &[],
    );

    CompiledHookSet::compile(&[inlet, heat_src, mom_src, visc, wall_flux, adjust])
        .expect("multi-target hook set should compile")
}

#[test]
fn emits_dual_variant_fluent_mpi_udfs_that_pass_static_lint_cleanly() {
    let hooks = build_multi_target_hook_set();
    let pair = emit_fluent_udf_pair(&hooks).expect("Fluent UDF pair should emit");

    let variant_udf = pair
        .variant
        .as_ref()
        .expect("pair should include variant UDF when hooks define variants");

    assert_ne!(pair.baseline.source, variant_udf.source);
    assert_eq!(pair.baseline.filename, "forma_hooks_baseline.c");
    assert_eq!(variant_udf.filename, "forma_hooks_variant.c");

    // Verify baseline vs variant reflect their distinct params/expressions.
    assert!(pair.baseline.source.contains("0.5"));
    assert!(variant_udf.source.contains("0.8"));
    assert!(pair.baseline.source.contains("250000"));
    assert!(variant_udf.source.contains("500000"));
    // Custom fluent_udf_name honored for baseline and suffixed cleanly for variant.
    assert!(pair.baseline.source.contains("DEFINE_PROFILE(custom_inlet_profile"));

    for udf in [&pair.baseline, variant_udf] {
        let src = &udf.source;
        assert!(src.contains("#include \"udf.h\""));
        assert!(src.contains("DEFINE_PROFILE("));
        assert!(src.contains("DEFINE_SOURCE("));
        assert!(src.contains("DEFINE_PROPERTY("));
        assert!(src.contains("DEFINE_ADJUST("));
        assert!(src.contains("DEFINE_ON_DEMAND("));
        assert!(src.contains("#if !RP_HOST"));
        assert!(src.contains("#if RP_NODE"));
        assert!(src.contains("#if !RP_NODE"));
        assert!(src.contains("begin_c_loop_int("));
        assert!(src.contains("end_c_loop_int("));
        assert!(src.contains("PRF_GRSUM1("));
        assert!(src.contains("PRF_GRHIGH1("));
        assert!(src.contains("PRF_GRLOW1("));
        assert!(src.contains("Message("));
        assert_balanced_delimiters(src, &udf.filename);

        let lint = lint_fluent_udf(src);
        assert!(
            lint.is_clean(),
            "generated Fluent UDF '{}' MUST pass udf_lint with 0 errors and 0 warnings, got: {:?}",
            udf.filename,
            lint.issues
        );
    }

    // Baseline-only hook set emits variant = None, and single-variant emit still passes lint.
    let single = make_hook(
        "simple_inlet",
        HookTarget::BoundaryProfile,
        HookField::Velocity,
        Some("inlet"),
        "0.25",
        &[],
    );
    let set_single = CompiledHookSet::compile(&[single]).expect("single compiles");
    let pair_single = emit_fluent_udf_pair(&set_single).expect("single pair emits");
    assert!(pair_single.variant.is_none());
    let single_lint = lint_fluent_udf(&pair_single.baseline.source);
    assert!(single_lint.is_clean(), "single lint: {:?}", single_lint.issues);

    // Explicit single-variant call also works cleanly.
    let explicit = emit_fluent_udf(&set_single, HookVariant::Baseline).expect("explicit emit");
    assert!(lint_fluent_udf(&explicit.source).is_clean());
}

#[test]
fn emits_dual_variant_openfoam_parallel_coded_hooks_with_balanced_syntax() {
    let hooks = build_multi_target_hook_set();
    let pair = emit_openfoam_coded_hooks_pair(&hooks).expect("OpenFOAM hooks pair should emit");
    let variant_of = pair
        .variant
        .as_ref()
        .expect("OpenFOAM pair should include variant hooks");

    assert_eq!(pair.baseline.hooks.len(), 6);
    assert_eq!(variant_of.hooks.len(), 6);

    for generated in [&pair.baseline, variant_of] {
        // Check hook kinds emitted.
        assert!(generated
            .hooks
            .iter()
            .any(|h| h.dict_kind == OpenFoamHookKind::CodedFixedValue && h.patch.as_deref() == Some("inlet")));
        assert!(generated.hooks.iter().any(|h| {
            h.dict_kind == OpenFoamHookKind::CodedMixed
                && h.patch.as_deref() == Some("heater")
                && h.dict_block.contains("codedMixed")
                && h.dict_block.contains("this->refGrad()")
        }));
        assert!(generated
            .hooks
            .iter()
            .any(|h| h.dict_kind == OpenFoamHookKind::CodedSource && h.dict_block.contains("scalarCodedSource")));
        assert!(generated
            .hooks
            .iter()
            .any(|h| h.dict_kind == OpenFoamHookKind::CodedSource && h.dict_block.contains("vectorCodedSource")));
        assert!(generated
            .hooks
            .iter()
            .any(|h| h.dict_kind == OpenFoamHookKind::CodedFunctionObject));

        for h in &generated.hooks {
            assert_balanced_delimiters(&h.dict_block, &h.entry_name);
            assert!(
                h.dict_block.contains("returnReduce(") || h.dict_block.contains("Pstream::master()"),
                "OpenFOAM hook '{}' should include parallel reduction/Pstream guard",
                h.entry_name
            );
        }

        // Monitor functionObject must be balanced and include sum/min/max returnReduce + Pstream::master().
        assert_balanced_delimiters(&generated.monitor_function_object, "monitor_function_object");
        assert!(generated.monitor_function_object.contains("returnReduce("));
        assert!(generated.monitor_function_object.contains("sumOp<scalar>()"));
        assert!(generated.monitor_function_object.contains("maxOp<scalar>()"));
        assert!(generated.monitor_function_object.contains("minOp<scalar>()"));
        assert!(generated.monitor_function_object.contains("Pstream::master()"));
    }

    // Verify Foam:: math translations & baseline vs variant differences.
    let base_all: String = pair
        .baseline
        .hooks
        .iter()
        .map(|h| h.dict_block.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let var_all: String = variant_of
        .hooks
        .iter()
        .map(|h| h.dict_block.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    assert_ne!(base_all, var_all);
    assert!(base_all.contains("Foam::exp("));
    assert!(var_all.contains("Foam::pow("));
    assert!(base_all.contains("Foam::sin("));
    assert!(base_all.contains("Foam::cos("));
    assert!(base_all.contains("Foam::sqrt("));
    assert!(base_all.contains("Foam::mag("));
    assert!(base_all.contains("Foam::log("));
    assert!(base_all.contains("Foam::min("));
    assert!(base_all.contains("Foam::max("));
    assert!(base_all.contains("Foam::constant::mathematical::pi"));
}

#[test]
fn end_to_end_case_spec_hooks_compile_evaluate_codegen_and_lint_cleanly() {
    let toml_case = r#"
name = "heated_pipe_dual_hook"
unit = "m"

[geometry]
script = "pipe = cyl(0.01, 0.2) | tag(\"inlet\", faces=min_z) | tag(\"outlet\", faces=max_z)"

[fluid]
density = 998.2
viscosity = 0.001003
specific_heat = 4182.0
thermal_conductivity = 0.6

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
tag = "inlet"
temperature = 300.0
hook = "parabolic_inlet"

[[patches]]
name = "outlet"
kind = "outlet"
tag = "outlet"
pressure = 0.0

[[hooks]]
name = "parabolic_inlet"
target = "boundary_profile"
field = "velocity_z"
patch = "inlet"
baseline = "u_max * max(0.0, 1.0 - (r / R)^2)"
variant = "u_max * max(0.0, 1.0 - (r / R)^2)"
params = { u_max = 0.2, R = 0.01 }
variant_params = { u_max = 0.35 }

[[hooks]]
name = "heater_source"
target = "volumetric_source"
field = "heat_source"
baseline = "if(z >= -0.05 && z <= 0.05, q0, 0.0)"
params = { q0 = 1.0e5 }
variant_params = { q0 = 2.0e5 }
"#;

    let spec = CaseSpec::from_toml_str(toml_case).expect("CaseSpec TOML should parse");
    assert!(spec.has_variant());

    let hooks = CompiledHookSet::compile(&spec.hooks).expect("CaseSpec hooks should compile");
    assert!(hooks.has_variant());

    let inlet_hook = hooks
        .find_for_patch("inlet", HookField::VelocityZ)
        .expect("inlet hook lookup");
    let src_hook = hooks
        .find_by_target_and_field(HookTarget::VolumetricSource, HookField::HeatSource)
        .expect("source hook lookup");

    let center = HookEvalContext::from_position([0.0, 0.0, 0.0]);
    assert!((inlet_hook.eval(HookVariant::Baseline, &center) - 0.2).abs() < 1e-12);
    assert!((inlet_hook.eval(HookVariant::Variant, &center) - 0.35).abs() < 1e-12);
    assert!((src_hook.eval(HookVariant::Baseline, &center) - 1.0e5).abs() < 1e-9);
    assert!((src_hook.eval(HookVariant::Variant, &center) - 2.0e5).abs() < 1e-9);

    let fluent_pair = emit_fluent_udf_pair(&hooks).expect("Fluent pair");
    let of_pair = emit_openfoam_coded_hooks_pair(&hooks).expect("OpenFOAM pair");

    let base_lint = lint_fluent_udf(&fluent_pair.baseline.source);
    let var_lint = lint_fluent_udf(&fluent_pair.variant.as_ref().expect("variant").source);
    assert!(base_lint.is_clean(), "base lint: {:?}", base_lint.issues);
    assert!(var_lint.is_clean(), "var lint: {:?}", var_lint.issues);
    assert_eq!(base_lint.summary_line(), "UDF lint OK: 0 errors, 0 warnings");

    // Verify JSON serialization for downstream MCP/CLI consumers (#15/#17).
    let lint_json = serde_json::to_string(&base_lint).expect("serialize lint report");
    assert!(lint_json.contains("\"passed\":true"));
    let of_json = serde_json::to_string(&of_pair).expect("serialize OpenFOAM pair");
    assert!(of_json.contains("coded_fixed_value"));
    assert!(of_json.contains("coded_source"));
}

#[test]
fn fluent_monitor_udf_guards_temperature_storage_for_isothermal_cases_and_lints_cleanly() {
    let hooks = CompiledHookSet::compile(&[]).expect("empty isothermal hook set");
    let udf = emit_fluent_udf(&hooks, HookVariant::Baseline).expect("emit monitor UDF");
    let src = &udf.source;

    assert!(
        src.contains("FLUID_THREAD_P("),
        "monitor UDF must guard fluid cell threads with FLUID_THREAD_P:\n{src}"
    );
    let sv_t_pos = src
        .find("NNULLP(THREAD_STORAGE(")
        .expect("monitor UDF must guard temperature access with NNULLP(THREAD_STORAGE(..., SV_T))");
    assert!(
        src[sv_t_pos..].contains("SV_T"),
        "THREAD_STORAGE check must test SV_T:\n{src}"
    );
    let ct_pos = src.find("C_T(").expect("monitor UDF reads C_T when SV_T exists");
    assert!(
        sv_t_pos < ct_pos,
        "NNULLP(THREAD_STORAGE(..., SV_T)) guard must precede C_T(...) access"
    );

    assert_balanced_delimiters(src, &udf.filename);
    let lint = lint_fluent_udf(src);
    assert!(
        lint.is_clean(),
        "isothermal-safe monitor UDF must lint cleanly with 0 errors and 0 warnings, got: {:?}",
        lint.issues
    );
}
