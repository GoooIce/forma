# Blueprints & Notes

Design notes for upcoming features and opt-in addons. Want to pick something up? Check [`CONTRIBUTING.md`](../CONTRIBUTING.md) and [`ADR-0006`](../docs/adr/0006-optional-addon-governance-and-scope-boundaries.md) (core `forma-mcp` stays `<= 1,000 o200k` tokens with `0` addon tokens, and core-crate edits for an `Optional Addon` are limited to `forma-cli` subcommand dispatch hints plus ADR-approved domain-neutral primitives), and open a quick issue before starting a big PR.

- [`forma-print.md`](forma-print.md) — **3D Printing addon** (DFM checks, printer profiles, auto-orient, multi-color `.3mf`)
- [`forma-ue.md`](forma-ue.md) — **Unreal Engine addon** (`UCX_`/`UBX_` collision, UV2, LODs, `.usda`)
- [`craftsmanship.md`](craftsmanship.md) — **Core craftsmanship** (`--critique` lint, `assert` contracts, `def` macros, preview modes)
- [`retopo.md`](retopo.md) — **Quad retopology** (deferred feasibility note)
