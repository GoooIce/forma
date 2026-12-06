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
