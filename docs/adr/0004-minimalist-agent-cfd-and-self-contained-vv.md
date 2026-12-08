---
status: accepted
---

# Minimalist Agent CFD Ergonomics, Self-Contained Mathematical V&V, and OpenFOAM Decoupling

To keep `forma-cfd` aligned with Forma's minimalist, zero-dependency, agent-first philosophy, the next evolution focuses on three pillars without adding external Cargo crates or coupling to external solver ecosystems: (1) shrinking typical `Case Spec` authoring from ~75 lines to ~10–15 lines via backward-compatible Fluid Presets, compact `[bc.*]` and profile shorthands (`parabolic(...)`), automatic thermal/chart defaults, and a ~350-token zero-shot `forma-cfd spec` command with inline error hints; (2) upgrading solver verification from external-tool dependence to self-contained OpenFOAM/ASME-style mathematical V&V (Method of Manufactured Solutions inspired by `cool-japan/scirs`'s `ExactSolution` abstraction, 3-level Roache Grid Convergence Index, Ghia 1982 Lid-Driven Cavity, Thermal Graetz Nusselt numbers, and laminar Backward-Facing Step) while exposing GCI and single-turn Parametric Sweeps as first-class CLI/MCP capabilities; and (3) staying decoupled from OpenFOAM multi-dialect runtime churn (fixing only the mismatched default Docker image in `bridge.rs` while keeping `export_openfoam` / `export_fluent` lean and single-dialect).

## Considered Options

- **Coupling CI and exporters to live Docker OpenFOAM and multi-dialect (`OpenFoamDialect::{Esi, Foundation}`) + automatic RANS turbulence dictionary generation**: Rejected because tracking diverging OpenFOAM Foundation (`foamRun` / `momentumTransport`) vs ESI (`simpleFoam` / `turbulenceProperties`) releases and full turbulence wall-function fields pulls maintenance budget away from the core mission of making AI agents fast and reliable at CFD.
- **Adding `cool-japan/scirs` (`scirs2-integrate`, `scirs2-sparse`) or `oxiblas` as Cargo dependencies**: Rejected because pulling a 33-crate SciPy-scale dependency tree breaks `forma-cfd`'s zero-added-dependency footprint and fast compile times, and `scirs2-integrate`'s FVM module only covers 1D hyperbolic conservation laws rather than 3D unstructured SIMPLE; instead, we borrow the clean `ExactSolution` MMS pattern with zero external dependencies.
- **Reopening ADR-0003 to invent a bespoke `Forma-CFD` pipe DSL**: Rejected because Fluid Presets plus compact TOML/JSON shorthand achieve ~10-line authoring with 100% backward compatibility and zero new parser/GBNF maintenance.
- **Adding RANS turbulence or conjugate heat transfer to the v1 `Screening Solver`**: Deferred so the built-in solver stays small, analytically verifiable, and honest about its laminar internal-flow validity envelope ($Re \le 2300$).
- **Aggressive feature deletion (removing `bridge.rs` or exporters) to cut binary size**: Rejected in favor of targeted refactoring (deduplicating `[f64; 3]` vector helpers, tightening chart label layout on `ab_metrics.png` and residual `TOL` overlays, and replacing raw status strings with enums) that preserves all existing tests and export surfaces.

## Consequences

- `forma-cfd` preserves its zero-added-external-crate discipline (`Cargo.lock` remains minimal) and zero impact on core `forma` / `forma.wasm` / `forma-mcp`.
- Both full `Case Spec` tables and compact Fluid Preset / `[bc.*]` / shorthand syntax must deserialize into the same canonical `CaseSpec` model with strict validation and actionable inline hints.
- `forma-cfd` exposes a compact `spec` command (~350 tokens) alongside first-class GCI (`--gci`) and Parametric Sweep capabilities in CLI and MCP without exceeding compact tool-schema budgets.
- `tests/vv_benchmarks.rs` and `tests/vv_extended.rs` expand to gate the `Screening Solver` on MMS spatial convergence order, 3-level GCI uncertainty, Lid-Driven Cavity ($Re=100$), Thermal Graetz $Nu$, and laminar Backward-Facing Step ($Re=100$) completely offline.
- `export_openfoam` and `export_fluent` remain lean baseline handoff exporters (fixing the `bridge.rs` default image mismatch to match `simpleFoam`), without multi-dialect OpenFOAM abstraction layers.
