# Forma Documentation

Forma (`v0.4.6`) is a headless, pure-Rust 3D polyhedral modeling engine and engineering simulation suite (`10`-crate Cargo workspace) built for AI agents, edge runtimes, CI pipelines, and developers. It ships as prebuilt native releases across macOS Apple Silicon (`Desktop Core Bundle`), Windows x64 (`Desktop Core Bundle` with static CRT), and Linux static `musl`, alongside the zero-dependency `WASM Distribution` (`forma-3d` for Node.js, Cloudflare Workers, Edge, and browsers), opt-in `Optional Addon` binaries (`forma-print`, `forma-cfd`, `forma-fea`, and `forma-server`, with shared internal pure-Rust CAE base `forma-cae`), and the Linux-only `Offline Sandbox Kit` (`sandbox/forma.py`).

```mermaid
flowchart LR
  subgraph Callers
    A["AI Agent (MCP / CLI)"]
    B["JS / Edge / Browser App"]
    C["HTTP Client / Sandbox"]
  end
  subgraph Surfaces["Runtime Surfaces"]
    S1["forma-cli / forma-mcp"]
    S2["forma-3d (WASM / workerd / edge)"]
    S3["forma-server (HTTP / scratch)"]
  end
  subgraph Core["Shared Pure-Rust Core"]
    L["forma-lang (Pipe / DSL / GBNF)"]
    K["forma-core (f64 PolyMesh + CoW + Invariants)"]
  end
  subgraph Outputs["Verified Artifacts"]
    O1["GLB / STEP / 3MF / STL / OBJ"]
    O2["4-View PNG / 3-View SVG"]
  end
  A --> S1
  A --> S2
  B --> S2
  C --> S3
  S1 --> L
  S2 --> L
  S3 --> L
  L --> K
  K --> O1
  K --> O2
```

## Choose a starting point

| If you want to... | Start here |
| --- | --- |
| Let a coding agent install and verify Forma for you | [Agent-driven setup runbook (`docs/agent-setup.md`)](agent-setup.md) |
| Build and verify your first 3D part from scratch | [Tutorial: Build your first watertight part](tutorials/first-part.md) |
| Connect Claude Code, Cursor, Codex, ChatGPT VM, or a local LLM | [How to connect AI agents (MCP, CLI, GBNF, and Sandboxes)](how-to/connect-ai-agents.md) |
| Embed `forma-3d` in Node.js, Cloudflare Workers, Edge, or browsers | [How to embed forma-3d in JS, Edge, and Browsers](how-to/embed-wasm-js.md) |
| Deploy to AWS, Cloudflare, Docker, `boat.dev`, or air-gapped VMs | [How to deploy Forma (HTTP, Docker, Cloud, and Sandboxes)](how-to/deploy-http-server.md) |
| Model in millimeters/inches or clean up existing meshes | [How to work with units and process existing meshes](how-to/units-and-mesh-processing.md) |
| Look up CLI flags, exit codes, and native vs WASM parity | [Reference: CLI (forma and forma-3d)](reference/cli.md) |
| Look up `Forma-Pipe`, `Forma-DSL`, spec topics, and formats | [Reference: Language, units, and formats](reference/language-and-formats.md) |
| Look up MCP tool schemas, JS/TS/Edge API, and HTTP endpoints | [Reference: MCP, JS/TS, and HTTP APIs](reference/apis.md) |
| Understand why Forma uses polyhedral invariants and strict budgets | [Explanation: Why Forma exists](explanation/why-forma.md) |
| Understand the 10-crate workspace and transactional kernel | [Explanation: Architecture](explanation/architecture.md) |
| Run 3D laminar CFD, `GCI`, `Parametric Sweeps`, and Fluent/OpenFOAM export | [`forma-cfd` README (`crates/forma-cfd/README.md`)](../crates/forma-cfd/README.md) |
| Run 3D `C3D10` structural/thermal FEA, `GCI`, sweeps, and CalculiX export | [`forma-fea` README (`crates/forma-fea/README.md`)](../crates/forma-fea/README.md) |
| Look up domain terminology and architectural decisions (`ADR-0001`–`0006`) | [`GLOSSARY.md`](../GLOSSARY.md) · [`ADR-0001`](adr/0001-cross-platform-native-distribution.md) · [`ADR-0002`](adr/0002-forma-pipe-raw-string-literals.md) · [`ADR-0003`](adr/0003-forma-cfd-optional-addon-and-unified-fvm.md) · [`ADR-0004`](adr/0004-minimalist-agent-cfd-and-self-contained-vv.md) · [`ADR-0005`](adr/0005-forma-fea-optional-addon-and-shared-cae-base.md) · [`ADR-0006`](adr/0006-optional-addon-governance-and-scope-boundaries.md) |

## Agent entry points

These root files are packaged inside the `forma-3d` npm tarball and tuned for coding agents:

- [`docs/agent-setup.md`](agent-setup.md): Self-contained interactive setup runbook for coding agents (with truncation guard and per-step checks).
- [`SKILL.md`](../SKILL.md): Drop-in agent skill with five smoke-tested `Forma-Pipe` recipes.
- [`AGENTS.md`](../AGENTS.md): Compact agent workflow rules and CLI/MCP invocation guide.
- [`llms.txt`](../llms.txt): Self-contained machine-readable language cheat sheet and repository index.
- [`grammar/forma_pipe.gbnf`](../grammar/forma_pipe.gbnf): Formal GBNF grammar for constrained local-LLM decoding.

## Contributor docs and blueprints

- [`CONTRIBUTING.md`](../CONTRIBUTING.md): Hard budgets for binary size, MCP tokens (`<= 1,000 o200k`), strict manifoldness, and opt-in crates (`ADR-0006`).
- [`ROADMAP.md`](../ROADMAP.md): `GoooIce/forma` engineering simulation roadmap (`v0.4.6`, delivered `forma-cae`/`forma-cfd`/`forma-fea`/`forma-print`), active closure phase, and `Upstream-Tracked` tracks.
- [`contribute/README.md`](../contribute/README.md): Delivered pure-Rust simulation/print crates and design blueprints (`forma-print`, `craftsmanship`, `Deferred / Upstream-Tracked` `forma-ue`, and `retopo` feasibility).
- **Architecture Decision Records (`docs/adr/`):** [`ADR-0001`](adr/0001-cross-platform-native-distribution.md) (cross-platform native release matrix), [`ADR-0002`](adr/0002-forma-pipe-raw-string-literals.md) (raw `Forma-Pipe` string literals), [`ADR-0003`](adr/0003-forma-cfd-optional-addon-and-unified-fvm.md) & [`ADR-0004`](adr/0004-minimalist-agent-cfd-and-self-contained-vv.md) (`forma-cfd` FVM & offline V&V), [`ADR-0005`](adr/0005-forma-fea-optional-addon-and-shared-cae-base.md) (`forma-fea` + shared `forma-cae`), and [`ADR-0006`](adr/0006-optional-addon-governance-and-scope-boundaries.md) (`Optional Addon` governance & `<= 1,000 o200k` core MCP ceiling).

## Archived benchmark and engineering reports

Historical phase reports and verification records remain at their original paths:

- [Extended Benchmark Report (12 models across 10 labs)](EXTENDED_BENCHMARK_REPORT.md)
- [Independent Automated Verification Report](VERIFICATION_REPORT.md)
- [Phase 1.1: Blender 5.3 Architecture Audit](PHASE1_ARCHITECTURE_AUDIT.md)
- [Phase 1.2: Headless Blender Baseline Report](PHASE1_BASELINE_REPORT.md)
- [Phase 2.4: Command Language Ablation](PHASE2_LANGUAGE_ABLATION.md)
- [Autoresearch Hill-Climb Log](AUTORESEARCH_HILLCLIMB.md)
- [Interactive HTML Showcase (`docs/showcase.html`)](showcase.html)
