# Forma Benchmarks & Verification Suite

Independent geometric verification, LLM benchmark harnesses, and archived evaluation logs for Forma.

## Requirements

- **Offline Simulation E2E Benchmark (`eval_sim_suite.py`):** Python 3.9+ **standard library only** (zero external Python dependencies, zero network calls, zero API keys). Optional locally cached `tiktoken` (`o200k_base`) is used automatically when already cached offline; otherwise the runner deterministically falls back to `offline_o200k_div3_upper_bound` (`ceil(utf8_bytes / 3)`, matching Forma's Rust MCP token-ceiling tests) and records the exact backend in JSON and Markdown outputs.
- **Compiled core & simulation binaries:**
  ```bash
  cargo build --locked --release -p forma-cli -p forma-mcp -p forma-print -p forma-cfd -p forma-fea
  ```
- **Geometric / LLM comparison scripts (`verify.py`, `gate_verify.py`, `eval_*.py`):** Python 3.10+ with `trimesh`, `scipy`, `numpy`, `tiktoken` (and `matplotlib` for chart generation).
- Optional: local Blender executable for `bpy` comparison / `.blend` import checks. Set `BLENDER_BIN=/path/to/blender` if `blender` is not on `PATH`.
- Optional: `OPENROUTER_API_KEY` for running LLM evaluation matrices (`eval_baseline.py`, `eval_ablation.py`, `eval_matrix.py`).

## Key Scripts

| Script | Purpose |
|---|---|
| `eval_sim_suite.py` | **Offline Engineering-Simulation Agent E2E Benchmark Suite** (`forma.sim-suite-benchmark.v1`). Runs `forma doctor --json` preflight and executes curated black-box CFD, FEA, and print-to-FEA handoff tasks across compiled CLI and MCP stdio processes (`forma`, `forma-mcp`, `forma-print`, `forma-cfd`, `forma-fea`), reporting first-pass success rate, per-stage/total/median latency, and `o200k` token budgets. |
| `test_eval_sim_suite.py` | Unit and black-box integration tests covering offline tokenizer fallback, `forma doctor --json` preflight (missing/unhealthy binaries), report/Markdown schema, and full compiled-binary suite execution (`python3 -m unittest bench/test_eval_sim_suite.py`). |
| `verify.py` | Independent mesh verifier (`trimesh` + `scipy` Chamfer, Hausdorff-99, Generalized Winding Number IoU, watertight/non-manifold checks, 16-layer slicing, Blender import check). |
| `tasks.py` | Canonical 12-task exact-dimension benchmark definitions and Blender reference generators (`ref_meshes/*.glb`). |
| `gate_verify.py` | End-to-end automated verification gate across all 12 canonical geometries, MCP token budget, binary footprint, and fuzz suite. |
| `verify_tier1_parity.py` | Parity checks for deformers, curves, LSCM UV packing, QEM decimation, and Surface Nets remeshing against Blender. |
| `eval_baseline.py` / `eval_ablation.py` / `eval_matrix.py` | Multi-model LLM evaluation harnesses (`bpy` vs `Forma-Pipe` / `Forma-DSL`). |

Run scripts directly from the repository root (e.g. `python3 bench/eval_sim_suite.py`).

## Offline Engineering-Simulation E2E Benchmark (`eval_sim_suite.py`)

### Invocation

```bash
# 1. Build core + Optional Addon release binaries (offline with --locked)
cargo build --locked --release -p forma-cli -p forma-mcp -p forma-print -p forma-cfd -p forma-fea

# 2. Run all 3 tracks (CFD, FEA, Print-to-FEA) and print compact Markdown summary to stdout
python3 bench/eval_sim_suite.py

# 3. Emit both machine-readable JSON and Markdown reports into an ephemeral directory (do not commit generated outputs)
python3 bench/eval_sim_suite.py --out-dir /tmp/forma-sim-bench

# 4. Run a single track or force the stdlib offline tokenizer explicitly
python3 bench/eval_sim_suite.py --tracks print_to_fea --tokenizer offline --json-out /tmp/handoff.json --md-out /tmp/handoff.md

# 5. Run the harness unit and black-box integration tests
python3 -m unittest -v bench/test_eval_sim_suite.py
```

### Curated Track Coverage (7 Reference Tasks)

| Track | Tasks | Surfaces | Verified Engineering & Protocol Contracts |
|---|---|---|---|
| `cfd` | `cfd_cli_heated_duct`, `cfd_mcp_heated_duct` | CLI + `forma-cfd --mcp` | Zero-shot `spec` / `cfd_inspect(spec=true)`, `Volume Mesh` quality gate, `Screening Solver` convergence, mass (`< 1%`) and energy (`< 5%`) conservation, positive pressure drop & outlet heating, compact MCP response size. |
| `fea` | `fea_cli_cantilever_c3d10`, `fea_mcp_cantilever_c3d10` | CLI + `forma-fea --mcp` | Zero-shot `spec` / `fea_inspect(spec=true)`, quadratic `C3D10` `Element Mesh`, `al_6061_t6` cantilever displacement / von Mises stress / safety factor checks, CalculiX `.inp` export and offline `lint-inp` / `fea_lint_inp` (0 errors). |
| `print_to_fea` | `print_to_fea_cli_handoff_chain`, `print_to_fea_mcp_handoff_chain`, `print_to_fea_unsupported_material_guardrail` | Core `forma` / `forma-mcp` -> `forma-print` -> `forma-fea` (CLI + MCP) | Watertight `Forma-Pipe` export -> `forma-print orient` / `print_prep` emitting `forma.print-handoff.v1` -> `forma-fea` consuming `print_handoff` in `mm` with `print_axis = "z"`, dual `SF_xy` / `SF_z` (`SF_z < SF_xy`) + `fdm_anisotropy` warning for shared FDM `Solid Presets` (`PLA`, `PETG`), explicit rejection of unmapped `TPU` naming required custom fields (`E`, `nu`, `rho`, `yield_xy`, `yield_z`), and recovery with an explicit `[material]` override. |

### Release-Gate Interpretation

- **Exit code `0` (`PASS`):** `forma doctor --json` confirmed all 5 binaries healthy offline, `100%` (`7/7`) first-pass task success across all 3 tracks, core `forma-mcp` `tools/list` schema is `<= 1,000` `o200k` tokens ([ADR-0006](../docs/adr/0006-optional-addon-governance-and-scope-boundaries.md)), and `forma-fea --mcp` schema is `<= 380` tokens.
- **Exit code `1` (`FAIL`):** Preflight succeeded, but one or more reference tasks or MCP token-ceiling checks failed; inspect `summary`, `tasks[*].errors`, and `token_budgets.mcp_servers` in `sim_suite_report.json` or the `## Failures` section of `sim_suite_report.md`.
- **Exit code `2` (Preflight / usage error):** Missing or version-mismatched workspace binary reported by `forma doctor --json` (rebuild using the printed `cargo build --locked --release ...` command) or invalid CLI flags.
- **Tokenizer provenance:** Check `tokenizer.backend` (`tiktoken:o200k_base` when locally cached vs `offline_o200k_div3_upper_bound` conservative `3.0 B/token` upper bound) and exact `compact_bytes` when comparing token budgets across machines. Keep generated `--out-dir` / `--json-out` / `--md-out` files outside git-tracked directories.

## Archived Optimization Scripts & Results

- `results/` stores the raw JSON/JSONL trial logs referenced by [`docs/EXTENDED_BENCHMARK_REPORT.md`](../docs/EXTENDED_BENCHMARK_REPORT.md) and the archived reports in `docs/`.
- `colab_autoresearch.py`, `colab_autoresearch_w2.py`, `colab_autoresearch_w3.py`, and [`notebooks/forma_autoresearch_colab.ipynb`](../notebooks/forma_autoresearch_colab.ipynb) are **historical optimization scripts** written against earlier intermediate commits (their embedded source patches have already been integrated into `crates/forma-core` and are not intended to be re-applied on `main`).
