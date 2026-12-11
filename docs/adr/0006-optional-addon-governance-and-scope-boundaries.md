---
status: accepted
---

# Optional Addon Governance, Core MCP Token Ceiling, and Long-Term Scope Boundaries

To keep Forma's core engine predictable as the repository grows around pure-Rust engineering simulation `Optional Addons`, core `forma-mcp` locks its tool-schema ceiling at `<= 1,000 o200k tokens` (enforced by automated tests) and restricts core-crate edits made on behalf of an `Optional Addon` to `forma-cli` subcommand dispatch hints plus ADR-approved domain-neutral primitives (such as `| tag(...)`). Each `Optional Addon` stays an independent opt-in binary and stateless stdio MCP server relying on compact zero-shot `spec` commands and `inspect({ spec: true })` rather than MCP `prompts`/`resources` or coupling to `examples/goal-planner`, while local binary and environment discovery is served by a strictly offline `forma doctor` command. Static Cargo feature merging into core binaries (`--features print`) is rejected, and `forma-ue` is deferred as `Upstream-Tracked` rather than implemented in this repository.

## Considered Options

- **Compressing core `forma-mcp` back under the legacy `< 800` / `900` prose budgets**: Rejected because fused single-turn `eval(out=[...])`, batched `export(paths=[...])`, and `inspect(part/lint)` demonstrably reduce agent round-trips; locking `<= 1,000 o200k tokens` with a regression test preserves current ergonomics while preventing further schema drift.
- **Implementing MCP `prompts` and `resources` across all four MCP servers (`forma-mcp`, `forma-print`, `forma-cfd`, `forma-fea`)**: Rejected because most MCP hosts do not reliably surface prompts automatically, whereas existing `spec` CLI commands and `inspect({ spec: true })` already deliver compact zero-shot authoring guides on demand with minimal protocol surface.
- **Registering `forma-print`, `forma-cfd`, and `forma-fea` into `examples/goal-planner` or building a unified MCP proxy**: Rejected because `examples/goal-planner` is an upstream Python multi-engine orchestration example targeting external `Companion Apps` (`Hullyeah`, `BoneDry`, `Jolteon`, `RootCause`); coupling pure-Rust simulation addons to it would add Python runtime assumptions and upstream merge friction.
- **Supporting static Cargo feature flags (`--features print` in `forma-cli` / `forma-server`) and `bin/forma.mjs` native subcommand forwarding**: Rejected because static feature merging undermines the `0 bytes` workspace isolation contract and duplicates Git-style `forma <subcmd>` binary dispatch, while the `WASM Distribution` CLI does not invoke native host binaries.
- **Building `forma-ue` (`contribute/forma-ue.md`) in this repository**: Deferred because Unreal Engine 5 already ships built-in Nanite and Auto Convex Collision pipelines, UE 5.4–5.6 Interchange glTF collision/LOD contracts remain version-fragile, offline end-to-end verification without Unreal Editor is weak, and upstream `wrong-nebula/forma#87` already tracks it.

## Consequences

- Automated tests must gate core `forma-mcp` `tools/list` schema size at `<= 1,000 o200k tokens`, and all governance docs (`CONTRIBUTING.md`, `README.md`, `AGENTS.md`, and `contribute/*.md`) must cite this single ceiling.
- Every `Optional Addon` remains excluded from `default-members` (`0` bytes on core native/`WASM Distribution`, `0` core MCP tokens) and ships as a standalone executable discovered via `forma <subcmd>` and audited offline by `forma doctor`.
- `examples/goal-planner` remains documented strictly as an upstream `Companion App` orchestration example, distinct from this repository's `Optional Addons`.
- `contribute/forma-ue.md` and unimplemented upstream-active core items in `contribute/craftsmanship.md` / `contribute/forma-print.md` remain marked `Deferred / Upstream-Tracked` so contributors do not duplicate upstream work or build removed integration surfaces.
