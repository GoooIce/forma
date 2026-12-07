//! Compact ~350-token zero-shot `forma-cfd` specification reference for AI agents.

/// Compact zero-shot `forma-cfd` Case Spec, CLI, and MCP reference (`<= 2,000` bytes).
pub const SPEC_CFD: &str = r#"# forma-cfd v2 Spec (SI, laminar Re<=2300 Screening Solver)

```toml
name = "heated_duct"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x") | tag("outlet", faces="max_x") | tag("heater", faces="min_z")
'''
fluid = "water"
charts = "auto"
[bc.inlet]
u = "parabolic(0.015)"
T = 300.0
[bc.outlet]
p = 0.0
[bc.heater]
q = 25000.0
```

## Case Spec (TOML/JSON; v1 `[[patches]]`/`[[charts]]` supported)
- `geometry`: `Forma-Pipe` string or `[geometry] script|script_file|stl_file, dialect, part`.
- `fluid`: `"water"|"air"|"glycol50"|"oil"` (300K SI), `{ preset="air", t_ref=350 }`, or `[fluid] density, viscosity [, cp, k, t_ref, p_ref]`.
- `[bc.<name>]`: kind inferred (`inlet*`->inlet, `outlet*`->outlet, `sym*`->symmetry, else wall; `kind` overrides). Keys: `u` (scalar|`[ux,uy,uz]`|`"parabolic(u_avg[,r|ha,hb])"`|`"uniform(u)"`|expr), `u_variant`, `p`, `T`/`temp`, `q`, `slip`, `tag`, `selector`, `hook`. Untagged->`wall`.
- Cavity: omit inlet/outlet with moving wall (`[bc.lid] u=[1,0,0]`) or `momentum_source_*` hook.
- Auto: `thermal.enabled` infers from `T`/`q`/thermal hooks (`enabled=false` overrides). `charts = "auto"` -> residuals + `|U|` (+ `T` if thermal, + `ab_metrics` if variant).

## Hooks (`[[hooks]]`), `[gci]`, `[sweep]`
- `target`: `boundary_profile|volumetric_source|material_property|wall_heat_flux|adjust`; `baseline` + optional `variant`/`params`/`variant_params`.
- Vars: `x,y,z,r,t,T,p,u,v,w,pi`; funcs: `sqrt,abs,sin,cos,exp,ln,pow,min,max,clamp,if`.
- `[gci]`: `refinement_ratio=1.5`, `levels=3`, `target_gci_pct=5.0`.
- `[sweep]`: `max_points=16`, `chart=true`, `[sweep.params] k=[...]`.

## CLI & MCP (`forma-cfd --mcp`)
- CLI: `forma-cfd spec|run <case|-> [-o D] [--gci] [--json]|sweep <case>|inspect <case> [--mesh]|export <case> -o D|compare <a> [b]|lint-udf <f.c>|verify <dir>`
- MCP: `cfd_run` (`gci`,`sweep`), `cfd_inspect` (`spec=true`), `cfd_lint_udf`, `cfd_compare` (`verbose=true` JSON).
"#;
