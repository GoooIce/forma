# `forma-fea`

**A pure-Rust, zero-C-FFI structural and solid-thermal FEA `Optional Addon` for [Forma](../../README.md) that turns a ~12-line declarative `Case Spec` into a quadratic `C3D10` `Element Mesh`, millisecond `Screening Solver` results, 3-level Roache `Grid Convergence Index (GCI)`, single-turn `Parametric Sweeps`, compiler-free CalculiX (`.inp`) decks with offline `.inp` auditing, and zero-GPU deformed 4-view stress/temperature PNGs in one turn.**

- **Zero footprint on Forma core:** Excluded alongside shared internal `forma-cae` from `default-members` in [`Cargo.toml`](../../Cargo.toml) (`0` bytes on `forma` / `forma.wasm`, `0` tokens on core `forma-mcp`, `0` added external Cargo dependencies).
- **Minimalist & agent-first:** Author a structural, thermal, or thermo-elastic case in ~12 lines using `Solid Presets` (6 metals + 5 FDM thermoplastics), `[bc.<patch>]` surface declarations, `charts = "auto"`, and a compact zero-shot `forma-fea spec` reference.
- **Zero Python, zero GPU, offline-first:** Runs end-to-end on macOS, Linux, and Windows without CalculiX (`ccx`), Gmsh, Python, or a GPU.

---

## Architecture & Engineering Contracts

1. **Shared pure-Rust CAE base (`forma-cae`) & quadratic `Element Mesh`:** Reuses `forma-cae` for TOML parsing, surface pre-subdivision, thin-wall-hardened tetrahedralization, `Boundary Patch` binding, `Physics Hook` expressions, Roache `GCI` / `MMS` kernels, headless canvas/slice rendering, and verification transport. Raw tetrahedra promote in $O(E)$ time to locking-free 10-node quadratic `C3D10` elements (plus canonical structured `C3D8`/`C3D20` hexahedral baselines and opt-in diagnostic `C3D4`). Walls with `< 2` elements through thickness emit a mandatory warning; quality-gate failures emit a clean boundary-tagged multi-solid ASCII STL + Gmsh `.geo` fallback bundle (`FeaPipelineStatus::MeshFallback`).
2. **Dual-mode pure-Rust `Screening Solver`:** Solves 3D isotropic linear-elastic statics, 3D steady-state solid heat conduction, and one-way thermo-elastic thermal stress in strict SI (`m`, `Pa`, `N`, `kg`, `K`, `W`), reporting engineering units (`mm`, `MPa`, `SF`, `°C`) alongside full SI JSON fields. Uses RCM-reordered sparse symmetric `LDL^T` direct factorization up to ~25,000 DOFs (reusing a single factorization across all declared `Load Cases`), automatically switching to 3×3 block-SSOR PCG above the direct limit, and SGS-PCG for scalar thermal solves.
3. **Strict boundary, constraint, and diagnostic honesty:**
   - Loads and constraints bind strictly to non-overlapping named surface `Boundary Patches`; untagged exterior faces default to traction-free adiabatic surfaces (`free`). Point/edge concentrated loads and overlapping patches are hard errors.
   - Under-constrained rigid-body modes hard-fail with missing translational/rotational DOF diagnostics (`Tx`/`Ty`/`Tz`/`Rx`/`Ry`/`Rz`); no silent weak springs are injected.
   - Stress reporting pairs conservative `max_vm` (governing `SF`) with singularity-resilient `p99_vm` and `max_disp`, emitting an automatic `| bevel(...)` fillet hint whenever `max_vm / p99_vm > 2.5`.
   - Linear-elastic exceedance ($\sigma_{\text{vM},\max} > \sigma_y$ or max principal strain $> 2\%$) emits explicit nonlinearity warnings steering high-stakes checks to CalculiX.
4. **`Solid Presets` (metals & FDM thermoplastics):**
   - **Metals (6):** `steel_a36`, `steel_304`, `al_6061_t6`, `al_7075_t6`, `ti_6al_4v`, `brass_c360`.
   - **FDM polymers (5):** `pla_fdm`, `petg_fdm`, `abs_fdm`, `asa_fdm`, `pa_cf` — each carries in-plane `yield_xy`, conservative interlayer `yield_z`, and configurable `print_axis` (default `z`), reporting both `SF_xy` and `SF_z` (`min(SF_xy, SF_z)` governs pass/fail) with a mandatory anisotropy warning.
5. **Compiler-free CalculiX `Reference Solver` bridge:** Exports self-contained Abaqus-compatible `.inp` decks discretizing spatial `Physics Hook` loads directly into static `*DSLOAD`/`*DLOAD`/`*CLOAD`/`*DFLUX`/`*FILM` cards (zero Fortran compilation), audits `.inp` files offline (`lint-inp` / `fea_lint_inp`), ingests `.frd`/`.dat` results for quantitative comparison (`compare` / `fea_compare`), and plans/dispatches `ccx` in `DryRun` (default), `Local`, `Docker`, or `Ssh` modes (`verify`).

---

## Verified 7-Benchmark Offline V&V Suite

Measured 100% offline without CalculiX installed via `cargo test --locked --release -p forma-fea --test vv_benchmarks -- --nocapture` (all 7 benchmarks pass in `1.50 s` total):

| # | Verification / Validation Benchmark | Mesh | Measured Result (Release) | Gate |
|---|---|---|---|---|
| **VV-1** | **Timoshenko 3D Cantilever Beam** ($L/H = 10$) | `C3D10` (`1,384` elems) vs coarse `C3D4` | `C3D10`: $\delta = 2.8941\text{ mm}$ vs `2.9254 mm` (**`1.073%`** err), $\sigma_{\text{root}} = 150.00\text{ MPa}$ (**`0.002%`** err; near-root top fiber **`0.023%`**); negative-contrast `C3D4`: $\delta = 2.1400\text{ mm}$ (**`26.85%`** shear-locking err, `1.37×` too stiff) | `< 2%` (`C3D10`), locking contrast (`C3D4`) |
| **VV-2** | **Lamé Thick-Walled Pressurized Cylinder** | `C3D20` (`256` elems) & `C3D10` quarter (`1,378` elems) | `C3D20`: $\sigma_\theta(a) = 167.393\text{ MPa}$ vs `166.667 MPa` (**`0.436%`** err), max GP $\sigma_\theta$ err **`1.325%`**, max $u_r$ err **`0.027%`**; `C3D10`: $u_r(a)$ err **`0.036%`**, $\sigma_\theta$ $L_2$ err **`0.616%`** | `< 2%` |
| **VV-3** | **Kirsch Plate with Circular Hole** ($D/W = 0.125$) | `C3D20` (`384` elems, `7,071` DOFs) | Measured $K_t = 3.0665$ vs Howland finite-width ref `3.0421` (**`0.804%`** err; infinite baseline `3.0`); side compression $\sigma_{yy}/\sigma_0 = -1.0551$ | `< 3%` |
| **VV-4** | **NAFEMS LE10 Thick Elliptic Plate** | `C3D20` (`512` elems, `8,331` DOFs) | $\sigma_{yy}(D) = -5.4863\text{ MPa}$ vs official `-5.380 MPa` (**`1.976%`** err); global force balance $F_z = -5.449\times 10^6\text{ N}$, $R_z = +5.449\times 10^6\text{ N}$ | `< 3%` |
| **VV-5** | **3D Elastic & Steady-State Thermal `MMS`** | `C3D20` (`2->4->8`) & `C3D10` (`2->4->6`) | `C3D20`: disp $L_2$ **`p = 3.160`**, stress $L_2$ **`p = 2.102`**, temp $L_2$ **`p = 3.429`**, flux $L_2$ **`p = 2.232`**; `C3D10`: disp **`p = 2.989`**, stress **`p = 1.870`**, temp **`p = 3.001`**, flux **`p = 1.912`** | disp/temp $\ge 2.5$, stress/flux $\ge 1.7$ |
| **VV-6** | **Constrained Thermal Expansion Bar** ($\sigma = -E\alpha\Delta T$) | `C3D10` & `C3D20` (prescribed + coupled) | `-234.0000 MPa` vs `-234.0000 MPa` (**`0.000000%`** err across all three modes) | `< 0.1%` |
| **VV-7** | **3-Level Roache `GCI` & Offline `.inp` Audit** | `C3D10` (`240/532/2009` elems, `1539/3009/9738` DOFs) | `max_disp` **`GCI_fine = 0.269%`** ($p = 1.63$, $\phi_{\text{ext}} = 2.9077\text{ mm}$); `fea_lint_inp` `0` errors on clean `C3D10`/`C3D20` decks and catches inverted `C3D10` (`INP-MESH-INVERTED-ELEMENT`) and unconstrained rigid-body modes (`INP-BC-RIGID-BODY-MODE`) | `GCI_fine < 5%` + lint catches both faults |

---

## Quickstart

### 1. Build the Optional Addon & Read the Zero-Shot Spec

```bash
cargo build --locked --release -p forma-fea
# Optional: also build core `forma` so `forma fea ...` dispatches directly
cargo build --locked --release -p forma-cli

# Print the compact zero-shot Case Spec guide
target/release/forma-fea spec           # or: forma fea spec
target/release/forma-fea spec --presets # include full Solid Preset table
```

### 2. Author a ~12-Line `Case Spec` (`cantilever.toml`)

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
force = [0.0, 0.0, -250.0]
```

### 3. Run, Verify Mesh Independence (`--gci`), Export CalculiX, and Sweep

```bash
# Single-turn C3D10 solve + deformed 4-view PNG + 2D slice + CalculiX .inp (+ lint) + 3-level GCI
target/release/forma-fea run cantilever.toml --out-dir out --export --gci

# Single-turn Parametric Sweep (add [sweep.params], e.g. "geom.h" = [8, 10, 14])
target/release/forma-fea sweep cantilever.toml --out-dir sweep_out
```

Real single-turn output captured from `target/release/forma-fea run cantilever.toml --out-dir out --export --gci` (`499.8 ms` total including 3-level GCI up to 17,622 DOFs, CalculiX export + lint, and 5 visual artifacts):

```text
FEA OK [cantilever] (499.8ms) mode=structural elem=C3D10 mat=al_6061_t6 nodes=2202 elems=1191 dofs=6606 mass=0.027kg
  stress: max_vm=153.79MPa p99_vm=120.77MPa disp=1.4495mm SF=1.79
  ccx_lint=clean(0E/0W) | out: 9 files (calculix:2, charts:5, report:2)
FEA-GCI CONVERGED [cantilever] (C3D10) elems=353/1191/3431 dofs=2088/6606/17622 r=1.50/1.42 target=5.0%
 *max_disp: GCI=0.29% p=1.64 ext=1.455mm AR=1.00 [converged]
  p99_vm: GCI=1.77% p=4.00 ext=128.09MPa AR=0.01 [oscillatory]
  max_vm: GCI=4.96% p=2.55 ext=169.70MPa AR=0.16 [oscillatory]
```

Generated artifact layout under `out/`:

```text
out/
├── fea_report.json                 # Structured SI + engineering report (consumable by `compare`)
├── gci_report.json                 # 3-level Roache GCI report (when --gci is set)
├── deformed_heatmap.png            # Zero-GPU deformed 4-view stress/temperature PNG + legend strip
├── calculix/                       # Compiler-free <slug>.inp + run_ccx.sh (when --export is set)
└── charts/                         # 2D cross-section slices + GCI convergence SVG & PNG
```

---

## CLI & Opt-In 4-Tool MCP Server

### CLI Commands (`forma-fea` or `forma fea ...`)

| Command | Purpose |
|---|---|
| `forma-fea spec [--presets]` | Print compact zero-shot `SPEC_FEA` (optionally with full `Solid Preset` table) |
| `forma-fea run <case\|inline\|-> [--out-dir DIR] [--export] [--gci] [--gci-target ...] [--gci-ratio R] [--no-solve] [--no-export] [--no-charts] [--json]` | Single-turn fused run: `Element Mesh`, `Screening Solver`, CalculiX `.inp` + lint, zero-GPU visuals, optional 3-level `GCI` |
| `forma-fea sweep <case\|inline\|-> [--out-dir DIR] [--max-points N] [--target-sf SF] [--no-chart] [--json]` | Single-turn `Parametric Sweep` over geometry scalars, `Solid Presets`, loads, or `Physics Hooks` with ranked table & SVG/PNG chart |
| `forma-fea inspect <case\|inline\|-> [--mesh] [--stl FILE] [--json]` | Validate `Case Spec`, `Boundary Patches`, optional tagged STL, and optional `Element Mesh` quality & through-thickness check without solving |
| `forma-fea export <case\|inline\|-> --out-dir DIR [--target all\|calculix\|stl\|gmsh] [--json]` | Export CalculiX `.inp` bundle (with automatic offline lint), STL, or Gmsh `.geo` without running the solver |
| `forma-fea compare <base.(json\|csv\|frd\|dat)> <var.(...)> [--tol PCT] [--chart-svg FILE] [--chart-png FILE] [--strict] [--json]` | Quantitatively compare two runs or `Screening Solver` vs CalculiX `.frd`/`.dat` results with optional delta charts |
| `forma-fea lint-inp <file.inp\|inline\|-> [--json]` | Offline static audit of any CalculiX `.inp` deck (`C3D10` orientation, Jacobians, 6-DOF rigid-body modes, units; exits `3` on errors) |
| `forma-fea verify <case_dir> [--case-stem STEM] [--mode dry-run\|local\|docker\|ssh] [--omp-threads N] [--json]` | Plan (default `dry-run`) or dispatch optional external CalculiX (`ccx`) verification |
| `forma-fea --mcp` | Start the opt-in JSON-RPC 2.0 stdio MCP server |

### Opt-In MCP Configuration (`forma-fea --mcp`)

Register `forma-fea` separately only for FEA workflows so core `forma-mcp` keeps **`0`** extra tool tokens. `forma-fea --mcp` exposes **4 compact tools** (`1,446` bytes compact JSON, `<= 380 o200k` tokens):

```json
{
  "mcpServers": {
    "forma-fea": {
      "command": "/path/to/forma-fea",
      "args": ["--mcp"]
    }
  }
}
```

| MCP Tool | Purpose | Default Response |
|---|---|---|
| `fea_run` | Run `Case Spec` (inline TOML/JSON or path); optional `gci`, `gci_target`, `gci_ratio`, or `sweep` / `sweep_params` (`max_points`) | Compact engineering summary (`mm`/`MPa`/`SF`/`°C`) + warnings + artifact dir (`verbose: true` for full JSON) |
| `fea_inspect` | Validate `Case Spec`, patches, optional STL & mesh quality — or pass `{"spec": true}` for `SPEC_FEA` + `Solid Presets` | Compact patch/quality summary or zero-shot spec + preset catalog |
| `fea_compare` | Compare baseline vs variant FEA JSON/CSV or CalculiX `.frd`/`.dat` outputs; optional SVG/PNG chart | Compact `%` delta & PASS/WARN/FAIL table |
| `fea_lint_inp` | Audit CalculiX `.inp` (inline or path) offline for `C3D10` ordering, rigid-body modes, and units | Compact pass/fail + line-numbered rule diagnostics |

---

## Scope & Validity Boundaries (v1)

- **Covered in v1:** Single watertight homogeneous solid domain; 3D isotropic linear-elastic statics (with FDM interlayer strength knockdowns along `print_axis` and mandatory anisotropy warnings); 3D steady-state solid heat conduction; one-way thermo-elastic thermal stress; multiple `Load Cases` reusing one factorization; compiler-free CalculiX (`ccx`) `.inp` export, offline linting, `.frd`/`.dat` comparison, and dry-run/local/Docker/SSH bridge.
- **Not in v1:** Modal/eigenvalue vibration, buckling, multi-body bonded (`*TIE`) or frictional contact assemblies, heterogeneous multi-material domains, material plasticity/creep/hyperelasticity, geometric large-strain nonlinearity, transient structural/thermal dynamics, and CalculiX Fortran user subroutines (`dload.f`/`dflux.f`). High-stress nonlinear checks are flagged explicitly and routed to the CalculiX `Reference Solver`.
- **Governance:** Domain vocabulary and architectural decisions follow [`GLOSSARY.md`](../../GLOSSARY.md) and [`ADR-0005`](../../docs/adr/0005-forma-fea-optional-addon-and-shared-cae-base.md).

## License

`GPL-3.0-or-later` — see [`LICENSE`](../../LICENSE).
