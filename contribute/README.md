# Blueprints, Delivered Addons & Design Notes

Architecture index and design blueprints for `GoooIce/forma` (`v0.4.6`, 10-crate workspace). Want to pick something up? Check [`CONTRIBUTING.md`](../CONTRIBUTING.md), [`ROADMAP.md`](../ROADMAP.md), and [`ADR-0006`](../docs/adr/0006-optional-addon-governance-and-scope-boundaries.md) (core `forma-mcp` stays `<= 1,000 o200k` tokens with `0` addon tokens, and core-crate edits for an `Optional Addon` are limited to `forma-cli` subcommand dispatch hints plus ADR-approved domain-neutral primitives), and open a quick issue before starting a big PR.

## Delivered Pure-Rust Simulation & Print Crates (`v0.4.6`)

Excluded from `default-members` (`0 bytes` core native/`WASM Distribution` footprint, `0` core MCP tokens):

- [`crates/forma-cae`](../crates/forma-cae/Cargo.toml) — **Shared CAE Base** (internal opt-in library shared by `forma-cfd` and `forma-fea`; [`ADR-0005`](../docs/adr/0005-forma-fea-optional-addon-and-shared-cae-base.md))
- [`crates/forma-cfd`](../crates/forma-cfd/README.md) — **CFD `Optional Addon` (v2 + 10 offline V&V)** (`Volume Mesh`, laminar & forced-convection FVM `Screening Solver`, `Physics Hooks`, `GCI`, `Parametric Sweep`, Fluent/OpenFOAM export; [`ADR-0003`](../docs/adr/0003-forma-cfd-optional-addon-and-unified-fvm.md), [`ADR-0004`](../docs/adr/0004-minimalist-agent-cfd-and-self-contained-vv.md))
- [`crates/forma-fea`](../crates/forma-fea/README.md) — **FEA `Optional Addon` (v1 + 7 offline V&V)** (`C3D10` `Element Mesh`, linear-elastic + thermal + thermo-elastic `Screening Solver`, 11 `Solid Presets`, `GCI`, `Parametric Sweep`, CalculiX export; [`ADR-0005`](../docs/adr/0005-forma-fea-optional-addon-and-shared-cae-base.md))
- [`crates/forma-print`](../crates/forma-print/Cargo.toml) — **3D Printing `Optional Addon` (Tier 1 + `forma.print-handoff.v1`)** (DFM checks, printer profiles, auto-orient + handoff manifest, multi-color `.3mf`; blueprint below)

## Blueprints & Upstream-Tracked Design Notes

- [`forma-print.md`](forma-print.md) — **3D Printing `Optional Addon`** (Tier 1 shipped + `forma.print-handoff.v1`; remaining Tier 1/2/3 `Planned / Upstream-Tracked`)
- [`craftsmanship.md`](craftsmanship.md) — **Core craftsmanship** (`--critique` lint & `def` macros implemented; `forma doctor` active; remaining core features `Deferred / Upstream-Tracked`)
- [`forma-ue.md`](forma-ue.md) — **Unreal Engine addon** (`Deferred / Upstream-Tracked` per [`ADR-0006`](../docs/adr/0006-optional-addon-governance-and-scope-boundaries.md); upstream [`wrong-nebula/forma#87`](https://github.com/wrong-nebula/forma/issues/87))
- [`retopo.md`](retopo.md) — **Quad retopology** (`Deferred / Feasibility Note`)
