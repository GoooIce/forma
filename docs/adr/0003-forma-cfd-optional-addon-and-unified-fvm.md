---
status: accepted
---

# Forma-CFD Optional Addon, Unified Face-Based FVM, and Single-Source Physics Hooks

CFD acceleration for AI agents will be built as a pure-Rust Optional Addon (`crates/forma-cfd`, excluded from `default-members` for zero byte and zero token impact on core `forma` / `forma.wasm` / `forma-mcp`) using a two-tier solver architecture: a built-in Screening Solver targeting 3D incompressible single-phase internal flow and heat transfer in v1, paired with direct case export to ANSYS Fluent and OpenFOAM Reference Solvers. Both tiers share a single face-based unstructured Volume Mesh topology (`points`, `faces`, `owner`, `neighbour`, `Boundary Patches`), pure-Rust meshing adapted from MIT/Apache-2.0 algorithms (such as `fieldcraft-mesh`) without external C/C++ FFI or monolithic git dependencies, `Forma-Pipe` geometry extended only with a generic `| tag(...)` operator plus a structured TOML/JSON Case Spec and opt-in 4-tool MCP (`forma-cfd --mcp`), declarative Physics Hooks compiled to Rust, MPI-safe Fluent C UDFs, and OpenFOAM parallel C++ (plus a static raw-UDF linter), and built-in headless pure-Rust charting and field slicing.

## Considered Options

- **Separate Companion App repository**: Rejected because keeping `forma-cfd` as an Optional Addon reuses `forma-core`'s in-memory `PolyMesh`, `FaceSelector`, face tags, and software renderer directly while preserving zero core footprint via the `forma-print` workspace isolation pattern.
- **External mesher FFI (`gmsh-sys`, `tritet`) or direct Cargo git dependency on `tangency-labs/fieldcraft`**: Rejected to avoid C/C++ toolchain dependencies, AGPL constraints (TetGen), broken single-binary/WASM portability, and coupling to a fast-moving external application workspace; algorithms are ported/adapted into the canonical Volume Mesh IR, with boundary-tagged multi-solid ASCII STL plus `snappyHexMeshDict`/`.jou` export as the explicit fallback for extreme geometry.
- **Decoupled voxel LBM Screening Solver + separate unstructured export**: Rejected because maintaining two mesh engines and unit systems breaks cell-for-cell comparison against Reference Solvers and weakens accuracy on high-aspect-ratio internal ducts and wall heat transfer; face-based unstructured FVM is the shared topology of both Fluent `.msh` and OpenFOAM `polyMesh`.
- **Full pure-Rust replacement of ANSYS Fluent**: Rejected because industrial RANS turbulence, multiphase, and compiled C UDF ABI parity require multi-year effort; a Screening Solver plus Reference Solver export achieves Forma-speed agent iteration without sacrificing commercial-grade verification.
- **New `Forma-CFD` pipe DSL / GBNF or CFD keywords inside core `Forma-Pipe`**: Rejected to avoid maintaining a second language parser and inflating core `forma-mcp` token cost; structured TOML/JSON Case Specs provide deterministic schema validation alongside existing `Forma-Pipe` geometry.
- **Strictly offline-only export or mandatory local Fluent/OpenFOAM**: Rejected in favor of an offline-first core with an optional verification/dispatch bridge (`forma cfd verify --backend openfoam|fluent`) so local Docker OpenFOAM can serve as a license-free CI baseline and remote SSH Fluent remains reachable without blocking air-gapped agent runs.

## Consequences

- `crates/forma-cfd` must remain excluded from `default-members` in `Cargo.toml`, dispatch via `forma cfd ...`, and expose a separate opt-in 4-tool MCP server (`cfd_run`, `cfd_inspect`, `cfd_lint_udf`, `cfd_compare`) with zero bytes and zero tokens added to core distributions.
- `forma-lang` gains only one domain-neutral `| tag(name, faces=...)` operator, and multi-solid ASCII STL grouped by Boundary Patch is supported; no CFD keywords enter core `Forma-Pipe` or `forma-mcp`.
- Overlapping Boundary Patch assignments on the same face are a strict error; untagged faces fall back to `wall` with explicit area reporting.
- The Screening Solver must enforce a quantitative V&V gate before v1 sign-off (3D laminar Poiseuille pipe flow `<5%` error vs analytical solution, 3D forced-convection heated duct `<1%` energy balance error, and dual-variant Physics Hook parity across Fluent MPI static lint and OpenFOAM `coded*` runs) and emit explicit regime-boundary warnings (such as $Re > 2300$ under laminar-only v1) in compact diagnostics.
- Post-processing and visualization stay zero-Python and zero-GPU, emitting both compact token-budget diagnostics and deterministic SVG/PNG charts and 2D field slices.
