//! Compact ~350-token zero-shot `forma-cfd` specification reference for AI agents.

/// Compact zero-shot `forma-cfd` Case Spec, CLI, and MCP reference (`<= 2,000` bytes).
pub const SPEC_CFD: &str = r#"# forma-cfd v2 Spec (SI, laminar Re<=2300)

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

## Case Spec (TOML/JSON; v1 `[[patches]]`/`[[charts]]` ok)
- `geometry`: `Forma-Pipe` string or `[geometry] script|script_file|stl_file,dialect,part`.
- `fluid`: `"water"|"air"|"glycol50"|"oil"` (300K), `{preset="air",t_ref=350}`, or `[fluid] density,viscosity[,cp,k,t_ref,p_ref]`.
- `[bc.<name>]`: kind inferred (`inlet*`/`outlet*`/`sym*`/else wall; `kind` overrides). Keys: `u` (num|`[ux,uy,uz]`|`"parabolic(u_avg[,r|ha,hb])"`|`"uniform(u)"`|expr), `u_variant`,`p`,`T`/`temp`,`q`,`slip`,`tag`,`selector`,`hook`. Untagged->`wall`.
- Cavity: omit inlet/outlet with moving wall (`[bc.lid] u=[1,0,0]`) or `momentum_source_*` hook.
- Auto: `thermal.enabled` infers from `T`/`q`/hooks (`enabled=false` overrides). `charts = "auto"` -> residuals,`|U|` (+`T` thermal,+`ab_metrics` variant).

## Hooks (`[[hooks]]`), `[gci]`, `[sweep]`
- `name`,`field`,`patch` (boundary/wall),`target` (`boundary_profile|volumetric_source|material_property|wall_heat_flux|adjust`),`baseline` [,`variant`,`params`,`variant_params`].
- Vars: `x,y,z,r,t,T,p,u,v,w,pi`; funcs: `sqrt,abs,sin,cos,exp,ln,pow,min,max,clamp,if`.
- `[gci]` (3-level Roache): `refinement_ratio=1.5` (>=1.15), `target_gci_pct=5.0`.
- `[sweep]`: `max_points=16`,`chart=true`; `[sweep.params]`: `bc.<p>.<u|q|T|p>`,`fluid.<k>`,`hooks.<h>.<p>`,`geom.<v>` (or bare var).

## CLI & MCP (`forma-cfd --mcp`)
- CLI: `forma-cfd spec|run <f|-> [-o D] [--gci] [--json]|sweep <f>|inspect <f> [--mesh]|export <f> -o D|compare <a> [b]|lint-udf <f.c>|verify <d>`
- MCP: `cfd_run` (`gci`,`sweep`), `cfd_inspect` (`spec=true`), `cfd_lint_udf`, `cfd_compare` (`verbose=true` JSON).
"#;
