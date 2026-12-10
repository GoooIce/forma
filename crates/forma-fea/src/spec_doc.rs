//! Compact `<= 450`-token zero-shot `forma-fea` specification reference for AI agents.

/// Compact zero-shot `forma-fea` Case Spec, Solid Presets, CLI, and MCP reference (`<= 1,680` bytes).
pub const SPEC_FEA: &str = r#"# forma-fea v1 Spec (SI solve; mm/MPa/SF/°C)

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

## Case Spec (TOML/JSON; `[geometry]`/`[material]`/`[[patches]]`/`[[load_cases]]` ok)
- `geometry`: `Forma-Pipe`, `[geometry] script|script_file|stl_file,dialect,part`, or `print_handoff="file.json"`.
- `unit`: `units(...)` or `"m"|"mm"|"cm"|"in"`; SI (`Pa,N,m,K,W`); `display_units="engineering"|"si"`.
- `material`: preset, `{preset="pla_fdm",print_axis="x",yield_z=20e6}`, or `E,nu,rho,yield_xy[,yield_z,k,alpha,t_ref]`.
  - Metals: `steel_a36`,`steel_304`,`al_6061_t6`,`al_7075_t6`,`ti_6al_4v`,`brass_c360`.
  - FDM (`yield_xy`+`yield_z`,`print_axis="z"`): `pla_fdm`,`petg_fdm`,`abs_fdm`,`asa_fdm`,`pa_cf`.
- `mode`: auto (`structural`|`thermal`|`thermo_elastic`).
- `[bc.<patch>]` (surface only; no point/edge loads or overlaps; untagged=free):
  - `fixed=true`, `roller=true|[nx,ny,nz]` (`symmetry`), `ux/uy/uz`|`disp=[x,y,z]` (`"free"`).
  - `pressure`/`p` (+inward Pa), `traction`, `force`/`F`; thermal `T`(K), `q`(W/m²), `h`+`T_inf`.
- Drivers: `gravity`, `[body_load]`, `[thermal] delta_t,temperature,q_dot`, `[load_case.<lc>.bc.<p>]`.
- Hooks: inline or `[[hooks]]` (`x,y,z,r,pi`; `sqrt,abs,sin,cos,exp,ln,pow,min,max,clamp,if`).
- `[mesh]` (`C3D10`; `tet|structured_hex|auto`), `[export] calculix=true,stl=true`, `[gci]`, `[sweep]`.
- CLI/MCP: `spec|run|sweep|inspect|export|compare|lint-inp|verify|--mcp` (`fea_run`,`fea_inspect`,`fea_compare`,`fea_lint_inp`).
"#;
