# Contributing to Forma

Contributions are very welcome! Check [`ROADMAP.md`](ROADMAP.md) or the blueprints in [`contribute/`](contribute/README.md) to see what's planned.

*(If you're an AI agent, see [`AGENTS.md`](AGENTS.md) and [`SKILL.md`](SKILL.md).)*

## Build & Test

```bash
cargo test                # core unit, integration & fuzz-invariant tests
cargo build --release     # native CLI + MCP binaries
npm run build:wasm && npm test   # WASM bundle + npm smoke tests
```

Optional crates (excluded from `default-members` for `0` bytes core footprint; `forma-cae` is an internal shared library used by `forma-cfd` and `forma-fea`):

```bash
cargo build --locked --release -p forma-print -p forma-cfd -p forma-fea -p forma-server
cargo test  --locked --release -p forma-print -p forma-cae -p forma-cfd -p forma-fea -p forma-server
```

## Repo Layout (10 Workspace Crates)

- `crates/forma-core` — mesh kernel, booleans, ops, UVs, spatial queries, preview renderer, import/export
- `crates/forma-lang` — `Forma-Pipe` and `Forma-DSL` modeling languages, parsers, evaluator, GBNF grammar
- `crates/forma-cli` / `forma-mcp` / `forma-wasm` — native CLI, stdio MCP server, and `forma-3d` `WASM Distribution`
- `crates/forma-server` — opt-in headless HTTP worker (`Optional Addon`)
- `crates/forma-print` — opt-in 3D printing DFM, auto-orientation (`forma.print-handoff.v1`), and multi-color `.3mf` (`Optional Addon`)
- `crates/forma-cae` — internal opt-in shared pure-Rust CAE base (`mesher`, `Boundary Patch`, `Physics Hook`, `GCI`/`MMS`, `charts`/`slice`, verification bridge; [`ADR-0005`](docs/adr/0005-forma-fea-optional-addon-and-shared-cae-base.md))
- `crates/forma-cfd` — opt-in laminar CFD `Screening Solver` & Fluent/OpenFOAM exporter (`Optional Addon`; [`ADR-0003`](docs/adr/0003-forma-cfd-optional-addon-and-unified-fvm.md), [`ADR-0004`](docs/adr/0004-minimalist-agent-cfd-and-self-contained-vv.md))
- `crates/forma-fea` — opt-in `C3D10` structural/thermal FEA `Screening Solver` & CalculiX exporter (`Optional Addon`; [`ADR-0005`](docs/adr/0005-forma-fea-optional-addon-and-shared-cae-base.md))
- `GLOSSARY.md` & `docs/adr/` — canonical domain vocabulary and Architecture Decision Records (`ADR-0001`–`ADR-0006`)
- `contribute/` — blueprints and upstream-tracked design notes for features and addons

## Four Rules to Keep in Mind

1. **Keep core tiny:** Core `forma` stays ~1.7–1.8 MB native / ~0.8 MB WASM (pure Rust, minimal deps).
2. **Keep MCP compact:** Core `forma-mcp` stays at or below **1,000 `o200k` tokens** across its 4 tools (enforced by automated tests; see [`ADR-0006`](docs/adr/0006-optional-addon-governance-and-scope-boundaries.md)).
3. **Strict watertightness by default:** `--strict` must reject non-manifold, open-boundary, inverted-winding, `NaN`, or zero-volume results and roll back cleanly.
4. **Domain pipelines live in opt-in crates:** Big domain workflows (3D printing, CFD, FEA, UE5, etc.) go in their own workspace crate excluded from `default-members` (`0` bytes / `0` tokens added to core native or `WASM Distribution` outputs). Per [`ADR-0006`](docs/adr/0006-optional-addon-governance-and-scope-boundaries.md), core-crate edits made on behalf of an `Optional Addon` are restricted to `forma-cli` subcommand dispatch hints plus ADR-approved domain-neutral primitives (such as `| tag(...)`). Rigging, animation, map baking, and full PBR/EEVEE-class rendering are separate `Companion Apps`, not part of core Forma.

## Sending Changes

- **Bug fix or small improvement?** Just open a PR with a test covering the change.
- **Big new feature, op, or addon crate?** Open a quick GitHub Issue first so we agree on the shape before you spend time building it.
- License: `GPL-3.0-or-later` ([`LICENSE`](LICENSE)).
