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

### Physics Simulation

**Screening Solver**:
Forma's built-in pure-Rust physics solver used for rapid design-space iteration and convergence checks before high-fidelity external verification.
_Avoid_: Production solver, Fluent replacement, CalculiX replacement, surrogate

**Reference Solver**:
An external industrial physics solver, such as ANSYS Fluent, OpenFOAM, or CalculiX, that receives exported cases from Forma for high-fidelity verification.
_Avoid_: Downstream solver, commercial backend

**Boundary Patch**:
A named, non-overlapping subset of a domain's exterior faces that carries a single physical boundary condition.
_Avoid_: Face zone, named selection, BC group, surface set

**Volume Mesh**:
A cell-and-face finite-volume discretization of a closed simulation domain shared across the CFD Screening Solver and exported CFD Reference Solver cases.
_Avoid_: Fluid grid, tet mesh, polyMesh

**Element Mesh**:
A node-and-element finite-element discretization of a solid simulation domain shared across the FEA Screening Solver and exported FEA Reference Solver cases.
_Avoid_: FEA grid, node mesh, tet mesh, inp mesh

**Physics Hook**:
A solver-neutral specification of custom boundary profiles, volumetric sources, or variable material properties that targets both the Screening Solver and external Reference Solver extensions.
_Avoid_: UDF, custom C script, physics plugin

**Case Spec**:
A self-contained simulation definition pairing geometry, Boundary Patches, physical properties, Physics Hooks, solver targets, and reporting charts.
_Avoid_: Run config, Fluent journal, case deck, input deck

**Load Case**:
A named combination of mechanical or thermal loads evaluated against a shared Element Mesh and displacement constraint set in a single structural solve.
_Avoid_: Force group, subcase, load step

**Fluid Preset**:
A built-in named thermo-physical fluid definition (such as water, air, glycol-water, or thermal oil) referenced by name in a CFD Case Spec with optional per-property overrides.
_Avoid_: Fluid template, material library, preset dict

**Solid Preset**:
A built-in named structural and thermal solid material definition (such as structural steel, aluminum alloy, titanium, or FDM thermoplastics) referenced by name in an FEA Case Spec with optional per-property overrides.
_Avoid_: Solid material, alloy template, material card

**Grid Convergence Index (GCI)**:
A three-level mesh refinement check using Richardson extrapolation that estimates discretization uncertainty and apparent order of accuracy for a simulation metric.
_Avoid_: Mesh sensitivity script, refinement check

**Parametric Sweep**:
A single-turn multi-point execution over declared geometry scalars, material overrides, or boundary and Physics Hook parameters that produces a comparison table and trend chart.
_Avoid_: Batch loop, parameter scan, DOE script

**Manufactured Solution (MMS)**:
An analytical target field with derived volumetric source terms used to verify numerical discretization order of accuracy without relying on an external solver.
_Avoid_: Synthetic test, fake field
