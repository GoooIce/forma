//! Compact ~350-token zero-shot `forma-fea` specification reference for AI agents.

/// Compact zero-shot `forma-fea` Case Spec, Solid Presets, CLI, and MCP reference (`<= 2,200` bytes).
pub const SPEC_FEA: &str = r#"# forma-fea v1 Spec (SI solve; summary mm/MPa/SF/°C)

```toml
name = "cantilever"
geometry = '''
units("mm")
beam = box(100, 10, 10)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"
charts = "auto"
[bc.root]
fixed = true
[bc.tip]
force = [0.0, 0.0, -500.0]
```

## Case Spec (TOML/JSON; explicit `[geometry]`/`[material]`/`[[patches]]`/`[[load_cases]]` ok)
- `geometry`: `Forma-Pipe` string or `[geometry] script|script_file|stl_file,dialect,part`.
- `unit`: inherits `units(...)` or `"m"|"mm"|"cm"|"in"` (default `"m"`). Physical inputs: SI (`Pa,N,m,K,W`).
- `material`: preset, `{preset="pla_fdm",print_axis="x",yield_z=20e6}`, or `[material] E,nu,rho,yield_xy[,yield_z,k,alpha,t_ref]`.
  - Metals: `steel_a36`,`steel_304`,`al_6061_t6`,`al_7075_t6`,`ti_6al_4v`,`brass_c360`.
  - FDM (`yield_xy`+`yield_z`, `print_axis="z"`): `pla_fdm`,`petg_fdm`,`abs_fdm`,`asa_fdm`,`pa_cf`.
- `mode`: auto (`structural`|`thermal`|`thermo_elastic`).
- `[bc.<patch>]` (surface only; point/edge loads & overlaps error; untagged=free adiabatic):
  - Shared constraints: `fixed=true`, `roller=true|[nx,ny,nz]` (`symmetry`), `ux/uy/uz` or `disp=[x,y,z]` (`"free"` omits DOF).
  - Loads: `pressure`/`p` (+inward Pa), `traction=[tx,ty,tz]`, `force`/`F=[Fx,Fy,Fz]`.
  - Thermal: `T`/`temp` (K), `q` (W/m²), `h`+`T_inf`. Bind: `tag`,`selector`,`hook`.
- Body/Thermal: `gravity=true|[gx,gy,gz]`, `[body_load] gravity,body_force`, `[thermal] delta_t,temperature,q_dot`.
- Multi-`Load Case`: `[load_case.<name>.bc.<patch>]` + `body_load`/`delta_t` (reuses mesh & constraints).
- Hooks: inline expr or `[[hooks]] name,field,patch,expr,params` (`x,y,z,r,pi`; `sqrt,abs,sin,cos,exp,ln,pow,min,max,clamp,if`).
- `[mesh]`: default `C3D10` (`strategy="tet"|"structured_hex"|"auto"`, `order="quadratic"|"linear"`, `element`).
- `[gci]`: `target="max_disp"|"p99_vm"|"max_vm"`, `refinement_ratio=1.5`, `target_gci_pct=5.0`. `[sweep]`: `max_points=16`, `[sweep.params]`.
- CLI/MCP: `forma-fea spec|run|sweep|inspect|export|compare|lint-inp|verify|--mcp` (`fea_run`,`fea_inspect`,`fea_compare`,`fea_lint_inp`).
"#;
