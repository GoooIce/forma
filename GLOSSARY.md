# Forma

A pure-Rust headless 3D polyhedral modeling engine designed for AI agents, distributed as native binaries, a WebAssembly package, and optional specialized addons.

## Language

### Modeling Languages

**Forma-Pipe**:
Forma's primary declarative pipe modeling language for constructing, inspecting, and exporting 3D geometry.
_Avoid_: Forma script, DSL

**Forma-DSL**:
Forma's compact positional line-oriented modeling dialect designed for minimal token output.
_Avoid_: Pipe dialect, compact script

### Distribution & Packaging

**Desktop Core Bundle**:
The prebuilt native release archive for macOS and Windows that packages the `forma` CLI and `forma-mcp` server together.
_Avoid_: Desktop installer, core zip, single binary

**Offline Sandbox Kit**:
The self-contained Linux release archive intended for air-gapped agent VMs and serverless sandboxes without outbound network access.
_Avoid_: Sandbox package, desktop bundle

**WASM Distribution**:
The zero-dependency `forma-3d` npm package that runs Forma's WebAssembly engine across operating systems, Node.js, browsers, and edge runtimes.
_Avoid_: JS build, Node binary

**Optional Addon**:
An opt-in Forma tool shipped independently of the core distribution so it adds no footprint to core installs, such as 3D printing printability auditing or the HTTP worker.
_Avoid_: Companion app, plugin

**Companion App**:
A separate application outside Forma that consumes Forma's exported models for downstream workflows such as PBR rendering or character animation.
_Avoid_: Optional addon, core tool

### CFD Simulation

**Screening Solver**:
Forma's built-in fluid and thermal solver used for rapid design-space iteration and convergence checks before high-fidelity external verification.
_Avoid_: Production solver, Fluent replacement, surrogate

**Reference Solver**:
An external industrial CFD solver, such as ANSYS Fluent or OpenFOAM, that receives exported cases from Forma for high-fidelity verification.
_Avoid_: Downstream solver, commercial backend

**Boundary Patch**:
A named, non-overlapping subset of a domain's exterior faces that carries a single physical boundary condition.
_Avoid_: Face zone, named selection, BC group

**Volume Mesh**:
A cell-and-face discretization of a closed simulation domain shared across the Screening Solver and exported Reference Solver cases.
_Avoid_: Fluid grid, tet mesh, polyMesh

**Physics Hook**:
A solver-neutral specification of custom boundary profiles, volumetric sources, or variable material properties that targets both the Screening Solver and parallel Reference Solver extensions.
_Avoid_: UDF, custom C script, physics plugin

**Case Spec**:
A self-contained simulation definition pairing geometry, Boundary Patches, physical properties, Physics Hooks, solver targets, and reporting charts.
_Avoid_: Run config, Fluent journal, case deck
