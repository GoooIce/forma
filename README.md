# Forma

**A ~1.7 MB native / ~0.8 MB WASM pure-Rust headless 3D polyhedral modeling engine built for AI agents — CLI, WASM, and MCP server.**

<p align="center">
  <img src="assets/readme_hero.png" alt="Forma — Pure-Rust Rewrite of Headless Blender for AI Agents" width="100%" />
</p>

Forma replaces headless Blender's 3D mesh modeling, boolean, and studio-preview workflow for AI agents with a single pure-Rust binary—trading the 953 MB desktop stack and brittle `bpy` scripting for a compact declarative pipe language (`Forma-Pipe`), semantic edge/face selectors, strict-by-default manifold CSG booleans, transactional snapshots, and a built-in zero-GPU studio renderer.

| Metric | Stock Headless Blender 5.3 (`bpy`) | **Forma** | Improvement |
|---|---:|---:|---:|
| **Cold-Start Eval + GLB Export** | 1,306.8 ms | **15.3 ms** 8-model suite (`3.9 ms` batch flange) | **~77×–89× faster** |
| **Completion Tokens (12-model avg)** | 294,661 total | **84,551 total** | **3.49× fewer** (up to **15.5×**) |
| **Pass Rate (12 models / 9 labs)** | 79.1% (`bpy`) | **95.5% – 100%** | **+16.4 pp** |
| **Binary / Install Footprint** | 953 MB | **~1.7–1.8 MB** native (**~0.8–0.99 MB** WASM) | **~530× smaller** |
| **Peak Memory RSS** | 223 MB | **~6–14 MB** (`6.1 MB` macOS / `13.5 MB` Linux) | **~16×–36× less RAM** |
| **MCP Tool Schema Budget** | — | **<= 1,000 `o200k` tokens** (4 tools, Native = WASM) | Fused 1-turn `eval+out[]` |

---

## Features

- **Declarative `Forma-Pipe` Language:** Chain primitives and ops cleanly (`box | bevel | shell | cut`) with semantic selectors (`vertical`, `top_rim`, `bottom_rim`, `outer_rim`, `top`, `sides`)—zero fragile integer vertex indices.
- **Fast, Watertight Pure-Rust Kernel:** Double-precision polyhedral mesh kernel (watertight manifold polygons/triangles), BVH-localized booleans with automatic batch chunking & fallback for multi-hole patterns, Link-Condition coplanar mesh simplification, ring-preserving bevels, shell/solidify, crease-aware Catmull-Clark subsurf, `pipe`, `loft` (`segs` 8..128), helical `thread`, `sweep`, `text3d`, and `pattern_linear`/`pattern_radial`.
- **Spatial Constraints, Feature Queries & Deterministic Craftsmanship Lint:** Relational placement (`| on(base)`, `| align(axis, min|center|max, val)`), BVH-accelerated 3D `clearance(a, b)`, 2D `section(part, z)` loop/area queries, deterministic `features(part)` geometric fact extraction (planes, bores/bosses, symmetry, `min`/`p01`/`med` wall thickness — cached lazily per part and available via `forma inspect <mesh>` or MCP `inspect(part=...)`), Euler genus (`g`) diagnostics, and `forma lint` / `--critique` / MCP `inspect({ lint: true })` (zero-ML-weight craftsmanship checks + pairwise assembly contact graph: `INTERSECTING`, `CONTACT`, `NEAR_GAP`, `DISJOINT`; emits 0 extra tokens on clean builds).
- **Zero-GPU Rendering & Blueprints:** Built-in 4-view (`quad`) or single-view (`front|back|right|left|top|iso`) studio PNG renderer with branchless SSAO-lite + depth silhouettes + L1-streaming pure-Rust Deflate compression (`~20–75 KB` PNG in ~2.8 ms), plus dimensioned 1200×900 vector SVG technical blueprints (`forma draw`).
- **Universal Import, Decimation & Export:** Pure-Rust `.glb` (glTF 2.0 Y-up), `.obj`, and `.stl` importers (`load("item.glb")`), topology-preserving QEM mesh decimation (`| decimate(0.5)`), native `.glb` (PBR + LSCM/triplanar UVs), faceted ISO 10303-21 `.step` (watertight planar-face solid; no analytic cylinders/NURBS), `.3mf`, `.stl`, `.obj`, `.svg`, `.png`, and `.blend` (via optional Blender `Companion App` bridge with macOS and Windows auto-discovery). Declare your model unit with `units("mm")` (or `forma eval --unit mm`; default metres) and `.3mf`/`.step` carry it, `.glb` is scaled to metres.
- **Prebuilt Cross-Platform Releases & Optional Addons:** Unified GitHub Releases ship prebuilt `Desktop Core Bundle` archives (`forma` + `forma-mcp`) for macOS Apple Silicon and Windows x64 (static CRT, no Visual C++ Redistributable required), static `musl` archives for Linux (`x86_64` and `aarch64`), `SHA256SUMS.txt` checksums, and opt-in `Optional Addon` archives — `forma-print` (3D printing printability auditing & multi-color `.3mf`), `forma-server` (HTTP/1.1 worker, `< 5 MB` scratch `Dockerfile`), `forma-cfd` (pure-Rust CFD `Screening Solver` + Fluent/OpenFOAM export), and `forma-fea` (pure-Rust structural & thermal FEA `Screening Solver` + CalculiX export) — with zero footprint added to core installs or the `WASM Distribution`.

---

## Quickstart

### Option 1 — Prebuilt Native Binaries (`Desktop Core Bundle` & Linux `musl`)

Download checksum-verified native executables directly from [GitHub Releases](https://github.com/wrong-nebula/forma/releases/latest) (or [`GoooIce/forma` GitHub Releases](https://github.com/GoooIce/forma/releases/latest) for the `GoooIce/forma`-exclusive `forma-cfd` and `forma-fea` simulation addons) — no Rust toolchain, no Visual C++ Redistributable, and no remote installer script required:

| Platform | Core Archive | Optional Addons (`forma-print`, `forma-server`; `forma-cfd`, `forma-fea` via `GoooIce/forma`) | Notes |
|---|---|---|---|
| **macOS Apple Silicon** (`arm64`) | `forma-macos-arm64.tar.gz` (`Desktop Core Bundle`: `forma` + `forma-mcp`) | `forma-print-macos-arm64.tar.gz`, `forma-server-macos-arm64.tar.gz`, `forma-cfd-macos-arm64.tar.gz`, `forma-fea-macos-arm64.tar.gz` | Ad-hoc signed (`aarch64-apple-darwin`) |
| **Windows x64** (`x86_64`) | `forma-windows-x86_64.zip` (`Desktop Core Bundle`: `forma.exe` + `forma-mcp.exe`) | `forma-print-windows-x86_64.zip`, `forma-server-windows-x86_64.zip`, `forma-cfd-windows-x86_64.zip`, `forma-fea-windows-x86_64.zip` | Static MSVC CRT (`+crt-static`, unsigned) |
| **Linux static `musl`** (`x86_64`, `aarch64`) | `forma-linux-{arch}-musl.tar.gz`, `forma-mcp-linux-{arch}-musl.tar.gz` | `forma-print-linux-{arch}-musl.tar.gz`, `forma-server-linux-{arch}-musl.tar.gz`, `forma-cfd-linux-{arch}-musl.tar.gz`, `forma-fea-linux-{arch}-musl.tar.gz` | Plus Linux-only `Offline Sandbox Kit` (`forma-sandbox-linux-{arch}.zip`) |
| **Checksums** | `SHA256SUMS.txt` | Covered in `SHA256SUMS.txt` | Verify before extracting |

> **Intel macOS (`x86_64`) & Windows on ARM (`arm64`):** Prebuilt native archives target macOS Apple Silicon, Windows x64, and Linux `musl`. Use Option 2 (`WASM Distribution`: `npx -y forma-3d`) or Option 3 (build from source with Cargo).

**macOS Apple Silicon (`curl` + `shasum -a 256` + `tar`):**

```bash
BASE="https://github.com/wrong-nebula/forma/releases/latest/download"
curl -fLO "$BASE/forma-macos-arm64.tar.gz"
curl -fLO "$BASE/SHA256SUMS.txt"
grep ' forma-macos-arm64\.tar\.gz$' SHA256SUMS.txt | shasum -a 256 -c -

mkdir -p "$HOME/.local/bin"
tar -xzf forma-macos-arm64.tar.gz -C "$HOME/.local/bin"
"$HOME/.local/bin/forma" --version
```

**Windows x64 PowerShell (`Invoke-WebRequest` + `Get-FileHash` + `Expand-Archive`):**

```powershell
$base = "https://github.com/wrong-nebula/forma/releases/latest/download"
$archive = "forma-windows-x86_64.zip"
Invoke-WebRequest "$base/$archive" -OutFile $archive
Invoke-WebRequest "$base/SHA256SUMS.txt" -OutFile SHA256SUMS.txt

$match = Select-String -Path SHA256SUMS.txt -Pattern "\s$([regex]::Escape($archive))$"
if (-not $match) { throw "Missing checksum entry for $archive" }
$expected = ($match.Line.Trim() -split '\s+')[0].ToLower()
$actual = (Get-FileHash -Path $archive -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $expected) { throw "SHA-256 mismatch: expected $expected, got $actual" }

$dest = Join-Path $env:LOCALAPPDATA "forma"
Expand-Archive -Path $archive -DestinationPath $dest -Force
& (Join-Path $dest "forma.exe") --version
```

**Linux static `musl` (`curl` + `sha256sum` + `tar`):**

```bash
ARCH=$(uname -m) # x86_64 or aarch64
BASE="https://github.com/wrong-nebula/forma/releases/latest/download"
curl -fLO "$BASE/forma-linux-${ARCH}-musl.tar.gz"
curl -fLO "$BASE/forma-mcp-linux-${ARCH}-musl.tar.gz"
curl -fLO "$BASE/SHA256SUMS.txt"
grep -E " (forma|forma-mcp)-linux-${ARCH}-musl\.tar\.gz$" SHA256SUMS.txt | sha256sum -c -

mkdir -p "$HOME/.local/bin"
tar -xzf "forma-linux-${ARCH}-musl.tar.gz" -C "$HOME/.local/bin"
tar -xzf "forma-mcp-linux-${ARCH}-musl.tar.gz" -C "$HOME/.local/bin"
"$HOME/.local/bin/forma" --version
```

> **OS trust notes (Gatekeeper & SmartScreen):** Forma's prebuilt binaries are not commercially notarized or Authenticode-signed in this phase (macOS uses the Apple linker's ad-hoc signature; Windows ships unsigned). Downloading with `curl` or PowerShell `Invoke-WebRequest` avoids browser quarantine and Mark-of-the-Web flags. If you download an archive through a web browser, verify it against `SHA256SUMS.txt` first, then allow execution safely:
> - **macOS Gatekeeper:** Clear quarantine on the verified binaries (`xattr -d com.apple.quarantine "$HOME/.local/bin/forma" "$HOME/.local/bin/forma-mcp"`) or approve via **System Settings → Privacy & Security → Open Anyway**.
> - **Windows SmartScreen:** Unblock the verified archive before extracting (`Unblock-File -Path .\forma-windows-x86_64.zip`) or select **More info → Run anyway** if SmartScreen prompts.

To install an `Optional Addon` (`forma-print`, `forma-server`, `forma-cfd`, or `forma-fea`), substitute its archive name from the table above using the same download, `SHA256SUMS.txt` check, and extract commands — note that `forma-cfd` and `forma-fea` are `GoooIce/forma`-exclusive `Optional Addons` not published on `wrong-nebula/forma/releases`, so download them (and their matching `SHA256SUMS.txt`) from `BASE="https://github.com/GoooIce/forma/releases/latest/download"` ([`GoooIce/forma` Releases](https://github.com/GoooIce/forma/releases/latest)). Placing `forma-print`, `forma-cfd`, or `forma-fea` alongside `forma` (or on `PATH`) enables `forma print`, `forma cfd`, and `forma fea` dispatch automatically. (Internal library crate `forma-cae` is compiled into `forma-cfd` and `forma-fea` with no standalone archive.) See [`crates/forma-cfd/README.md`](crates/forma-cfd/README.md) and [`crates/forma-fea/README.md`](crates/forma-fea/README.md) for copy-paste addon install commands.

### Option 2 — Zero-Install `WASM Distribution` via npm (`forma-3d`)

Works across macOS (Apple Silicon & Intel), Windows (x64 & ARM), Linux, Node.js 18+, browsers, and edge runtimes:

```bash
npx -y forma-3d eval --strict --out flange.glb --render flange.png --draw flange.svg <<'EOF'
flange = box(4, 2, 0.4)
  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1))
  | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
EOF
```

### Option 3 — Build Native Rust Binary from Source (~1.7–1.8 MB)

```bash
git clone https://github.com/wrong-nebula/forma.git
cd forma
cargo build --release
# Optional addons: cargo build --release -p forma-print -p forma-server -p forma-cfd -p forma-fea
./target/release/forma eval --strict --out flange.glb --render flange.png --draw flange.svg <<'EOF'
flange = box(4, 2, 0.4)
  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1))
  | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
EOF
```

<p align="center">
  <img src="assets/readme_quad_views.png" alt="Built-In Pure-Rust 4-View Studio Renders" width="100%" />
</p>

---

## For AI Agents

Forma is designed for drop-in agent use via **MCP**, **CLI**, **Agent Skills**, or **GBNF constrained decoding**:

- **Let your coding agent set Forma up:** paste into Claude Code, Codex, Cursor, or Antigravity:
  ```text
  Run `curl -fsSL https://raw.githubusercontent.com/wrong-nebula/forma/main/docs/agent-setup.md`, read all of it, and set up Forma for me.
  ```
- **Agent setup runbook:** [`docs/agent-setup.md`](docs/agent-setup.md)
- **LLM Agent Skill:** [`SKILL.md`](SKILL.md)
- **Machine-readable index:** [`llms.txt`](llms.txt)
- **Full agent integration guide:** [`AGENTS.md`](AGENTS.md)
- **Constrained-decoding grammar:** [`grammar/forma_pipe.gbnf`](grammar/forma_pipe.gbnf) (`forma spec --gbnf`)

### Cross-engine goal planner (upstream `Companion App` orchestration example)

`examples/goal-planner` is an optional upstream Python orchestration example that coordinates separate downstream `Companion Apps` outside Forma core—working backward from requested outputs to select producers and reuse shared prerequisites (such as rigid-assembly or animation workflows). See the [Goal planner guide](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md).

Available engines in that upstream example include Forma for geometry and CAD export, [Hullyeah](https://github.com/wrong-nebula/hullyeah) for mesh conditioning and collision hulls, [BoneDry](https://github.com/wrong-nebula/bonedry) for rigging and animation, [Jolteon](https://github.com/wrong-nebula/jolteon) for lighting and rendering, and [RootCause](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md#rootcause-environments) for optional world generation. Per [`ADR-0006`](docs/adr/0006-optional-addon-governance-and-scope-boundaries.md), this `Companion App` example is distinct from `GoooIce/forma`'s pure-Rust `Optional Addons` (`forma-print`, `forma-cfd`, `forma-fea`, `forma-server`), which run as standalone zero-Python workspace binaries and opt-in stdio MCP servers.

### MCP Server Setup (`forma-mcp` / `npx -p forma-3d forma-3d-mcp`)

Add Forma's MCP server (4 tools: `eval`, `inspect`, `tx`, `export` — **<= 1,000 `o200k` tokens** ceiling enforced by automated tests per [`ADR-0006`](docs/adr/0006-optional-addon-governance-and-scope-boundaries.md), with fused `eval(out=[])`, batched `export(paths=[])`, named `view`, `inspect(part/lint)`, delta-first `observe()`, staleness `sync:`, and opt-in `--log` JSONL session journaling across native & WASM) to any MCP client:

**Native binary (recommended on Windows, macOS Apple Silicon, and Linux):**

```json
{
  "mcpServers": {
    "forma": {
      "command": "C:\\Users\\user\\AppData\\Local\\forma\\forma-mcp.exe"
    }
  }
}
```
*(On macOS/Linux, point `"command"` at `"/Users/user/.local/bin/forma-mcp"` or `"/home/user/.local/bin/forma-mcp"`.)*

**Zero-install `WASM Distribution` (`forma-3d`):**

```json
{
  "mcpServers": {
    "forma": {
      "command": "npx",
      "args": ["-y", "-p", "forma-3d", "forma-3d-mcp"]
    }
  }
}
```

On Windows, prefer the native `forma-mcp.exe` path above; if you use the `WASM Distribution` in a Windows MCP host that does not resolve npm's `npx.cmd` shim directly, wrap `npx` via `cmd /c`:

```json
{
  "mcpServers": {
    "forma": {
      "command": "cmd",
      "args": ["/c", "npx", "-y", "-p", "forma-3d", "forma-3d-mcp"]
    }
  }
}
```

Or invoke directly from any shell-capable agent:
```bash
forma spec                                                # ~485-token language reference
forma eval --strict --critique --out out.glb script.forma # transactional eval + 0-tok clean critique
forma inspect part.stl                                    # invariants + compiled CAD facts (planes, bores, wall thickness)
forma lint --json script.forma                            # Layer A geometric lint + contact graph
forma render --out preview.png script.forma               # 4-view studio PNG (~2.8 ms, zero GPU)
forma draw --out blueprint.svg script.forma               # dimensioned vector engineering blueprint
```

---

## npm Package (`forma-3d`)

[![npm version](https://img.shields.io/npm/v/forma-3d?color=7ae08c&label=npm%20forma-3d)](https://www.npmjs.com/package/forma-3d)

Install or run Forma's zero-dependency WebAssembly engine directly from npm ([**npmjs.com/package/forma-3d**](https://www.npmjs.com/package/forma-3d)) on macOS, Linux, Windows, or in JavaScript/TypeScript:

```bash
npm install forma-3d          # JS/TS ESM + WASM library + CLI + MCP server
npx -y forma-3d eval --strict --out part.glb script.forma
npx -y -p forma-3d forma-3d-mcp  # stdio MCP server
```

```js
import { evalPipe, exportMesh, renderPng } from "forma-3d";

const obs = await evalPipe(`flange = box(4, 2, 0.4) | cut(cyl(0.5, 1))`, { strict: true });
const glb = await exportMesh(`flange = box(4, 2, 0.4) | cut(cyl(0.5, 1))`, "glb");
const png = await renderPng(`flange = box(4, 2, 0.4) | cut(cyl(0.5, 1))`, 512);
```

---

## Where Forma Runs (Edge, Cloud, Agent VMs & Air-Gapped Sandboxes)

Because `wasm/forma.wasm` is a **~0.8 MB zero-import WebAssembly module** (zero WASI, zero top-level `node:*` imports) and native releases ship for **macOS Apple Silicon**, **Windows x64** (static CRT), and **Linux `musl`** (`x86_64` & `aarch64`, no GPU, ~6–14 MB RAM), Forma runs almost anywhere:

| Environment | Providers / Runtimes | How to Run |
|---|---|---|
| **Desktops & Workstations** | macOS Apple Silicon, Windows x64, Linux (`x86_64` & `aarch64`); Intel macOS & Windows ARM | Prebuilt `Desktop Core Bundle` (`forma-macos-arm64.tar.gz`, `forma-windows-x86_64.zip`), Linux `musl` archives, `WASM Distribution` (`forma-3d`), or `cargo build --release` |
| **Edge & Browsers** | Cloudflare Workers, Vercel Edge, Netlify Edge, Deno Deploy, Supabase Edge Functions, Fastly Compute, Chrome/Safari/Firefox | Zero-boilerplate on Cloudflare Workers (`workerd` auto-imports `forma.wasm`); `forma-3d/edge` + `forma-3d/forma.wasm` (or `fetch()`) everywhere else |
| **Serverless & Containers** | AWS Lambda (`x86_64` & Graviton `aarch64`), ECS/Fargate, App Runner, Cloudflare Containers, Google Cloud Run, Fly.io, Azure, Railway, Render | `npm install forma-3d` on Node runtimes, static `musl` binary, or the `< 5 MB` `FROM scratch` [`Dockerfile`](Dockerfile) (`forma-server`) |
| **Agent VMs & Notebooks** | `boat.dev`, Modal, E2B, Daytona, Google Colab, Kaggle, Codespaces, Gitpod | `npx -y forma-3d`, `cargo build --release`, or static Linux binary |
| **No-Network Sandboxes (Linux-only)** | ChatGPT VM (Code Interpreter / Custom GPTs), air-gapped AWS Lambda & containers | Upload the Linux-only `Offline Sandbox Kit` (`forma-sandbox-linux-{x86_64,aarch64}.zip`) from GitHub Releases (static `forma` + zero-dep [`sandbox/forma.py`](sandbox/forma.py) + `SKILL.md`) |

### Cloudflare Workers / Edge / Browsers

`forma-3d` has zero top-level `node:*` imports. On Cloudflare Workers, the `workerd` export condition automatically selects [`lib/workerd.mjs`](lib/workerd.mjs) (which statically imports `../wasm/forma.wasm` for Wrangler's built-in `CompiledWasm` rule and auto-recovers the cached WASM instance if an isolate ever traps):

```js
// Cloudflare Worker (zero boilerplate, no nodejs_compat required)
import { exportMesh } from "forma-3d";

export default {
  async fetch(req) {
    const glb = await exportMesh(await req.text(), "glb", { strict: true });
    return new Response(glb, { headers: { "content-type": "model/gltf-binary" } });
  },
};
```

```js
// Vercel Edge / Netlify Edge / Fastly (import ends in .wasm to match bundler rules)
import formaWasm from "forma-3d/forma.wasm";
import { exportMesh } from "forma-3d";
const glb = await exportMesh("a = box(1, 1, 1)", "glb", { wasm: formaWasm });

// Browser / Web Worker
import { loadForma } from "forma-3d/edge";
const engine = await loadForma(fetch("/forma.wasm"));
```

### No-Network Sandboxes (Linux-only: ChatGPT VM & AWS Lambda Python)

GitHub Releases include static `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` binaries (`forma`, `forma-mcp`, `forma-print`, `forma-server`, plus `forma-cfd` and `forma-fea` on [`GoooIce/forma` Releases](https://github.com/GoooIce/forma/releases/latest)) plus the Linux-only `Offline Sandbox Kit` (`forma-sandbox-linux-x86_64.zip` and `forma-sandbox-linux-aarch64.zip`, containing `forma`, [`sandbox/forma.py`](sandbox/forma.py), and `SKILL.md`). `sandbox/forma.py` automatically copies the binary to `/tmp/forma` with `chmod +x` when mounted on a `noexec` volume (such as `/mnt/data` in ChatGPT's VM):

```python
import sys, zipfile
zipfile.ZipFile("/mnt/data/forma-sandbox-linux-x86_64.zip").extractall("/tmp/forma_kit")
sys.path.insert(0, "/tmp/forma_kit")
import forma

print(forma.eval_pipe(
    "flange = box(4, 2, 0.4) | cut(cyl(0.5, 1))",
    out="/mnt/data/flange.glb",
    render="/mnt/data/flange.png",
))
```

---

## Documentation

Start from the [**Documentation Hub (`docs/README.md`)**](docs/README.md) or jump straight to a guide:

| Goal | Guide |
|---|---|
| Build your first watertight 3D part step by step | [Tutorial: Build your first watertight 3D part](docs/tutorials/first-part.md) |
| Connect Claude Code, Cursor, Codex, ChatGPT VM, or local LLMs | [How to connect AI agents (MCP, CLI, GBNF & Sandboxes)](docs/how-to/connect-ai-agents.md) |
| Embed `forma-3d` in Node.js, Cloudflare Workers, Edge, or browsers | [How to embed forma-3d in JS, Edge, and Browsers](docs/how-to/embed-wasm-js.md) |
| Deploy `forma-server`, Docker, AWS Lambda, or offline sandboxes | [How to deploy Forma (HTTP, Docker, Cloud & Sandboxes)](docs/how-to/deploy-http-server.md) |
| Author in `mm`/`in` or heal & decimate existing meshes | [How to work with units and process existing meshes](docs/how-to/units-and-mesh-processing.md) |
| CLI flags, exit codes, and native vs WASM parity | [Reference: CLI (`forma` and `forma-3d`)](docs/reference/cli.md) |
| `Forma-Pipe`, `Forma-DSL`, units, and format matrix | [Reference: Language, units, and formats](docs/reference/language-and-formats.md) |
| MCP schemas, JS/TS/Edge API, and HTTP endpoints & limits | [Reference: MCP, JS/TS/Edge, and HTTP APIs](docs/reference/apis.md) |
| Design rationale, 10-crate workspace, and transactional kernel | [Why Forma exists](docs/explanation/why-forma.md) · [Architecture](docs/explanation/architecture.md) |

---

## Benchmarks

All models were evaluated head-to-head on stock headless **Blender 5.3.0 (`bpy`)** vs **Forma (`Forma-Pipe`)** across 6 cross-category exact-dimension tasks (`flange_plate`, `pipe_tee`, `beveled_enclosure`, `hex_nut`, `subdiv_mug`, `pedestal_bowl`), verified independently with `trimesh` + `scipy` (Chamfer distance, Hausdorff-99, Generalized Winding Number Volumetric IoU, watertight/0-non-manifold checks, and 16-layer planar sliceability).

<p align="center">
  <img src="assets/readme_benchmarks.png" alt="12-Model Benchmark Results: Forma vs Stock Blender 5.3" width="100%" />
</p>

### 1. Cross-Lab Results — 12 Models Across 9 Labs (`low` reasoning)

| Model | `bpy` Pass (P@1 / P@3) | **Forma Pass (P@1 / P@3)** | `bpy` Tokens (API / Comp) | **Forma Tokens (API / Comp)** | `bpy` Mean IoU | **Forma Mean IoU** | Comp Token Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `anthropic/claude-opus-5.5` | 4/6 · 6/6 | **6/6 · 6/6** | 15,139 / 9,333 | **6,140 / 731** | 0.973 | **0.980** | **12.77×** |
| `anthropic/claude-haiku-5.5` | 4/6 · 5/6 | **3/6 · 6/6**\* | 36,296 / 25,815 | **18,159 / 8,474** | 0.807 | **0.978** | **3.05×** |
| `google/gemini-4-neon` | 4/6 · 6/6 | **5/6 · 6/6** | 28,447 / 20,867 | **12,938 / 7,388** | 0.970 | **0.974** | **2.82×** |
| `google/gemini-4-hydrogen` | 3/6 · 5/6 | **5/6 · 6/6** | 27,794 / 18,297 | **10,157 / 5,020** | 0.818 | **0.989** | **3.64×** |
| `openai/gpt-6.2-astra` | 4/6 · 6/6 | **4/6 · 6/6** | 9,914 / 5,787 | **6,798 / 950** | 0.970 | **0.978** | **6.09×** |
| `openai/gpt-6.2-sol` | 4/6 · 6/6 | **4/6 · 6/6** | 10,333 / 6,239 | **7,126 / 1,243** | 0.968 | **0.972** | **5.02×** |
| `qwen/qwen4-max` | 2/6 · 4/6 | **4/6 · 6/6** | 43,265 / 36,827 | **19,161 / 12,133** | 0.651 | **0.965** | **3.04×** |
| `z-ai/glm-5.4` | 5/6 · 6/6 | **3/6 · 6/6** | 9,380 / 6,151 | **11,632 / 2,696** | 0.960 | **0.985** | **2.28×** |
| `x-ai/grok-4.7` | 5/6 · 6/6 | **4/6 · 6/6** | 88,001 / 76,397 | **30,024 / 14,558** | 0.966 | **0.972** | **5.25×** |
| `deepseek/deepseek-v4.1-flash` | 1/6 · 1/6 | **3/6 · 4/6** | 61,812 / 56,599 | **37,825 / 29,120** | 0.167 | **0.661** | **1.94×** |
| `tencent/hy4-flash` (`none`) | 1/6 · 1/6 | **3/6 · 5/6** | 52,799 / 22,079 | **10,497 / 1,574** | 0.159 | **0.924** | **14.03×** |
| `mistralai/mistral-large-4-0`† | 0/1 · 1/1 | **1/1 · 1/1** | 12,666 / 10,270 | **1,331 / 664** | 1.000 | **1.000** | **15.47×** |
| **Aggregate (67 paired trials)** | **55.2% · 79.1%** | **67.2% · 95.5%** | **395,846 / 294,661** | **171,788 / 84,551** | **0.768** | **0.944** | **3.49×** |

*\*On subsequent v0.2+ ring-preserving bevel fixes, `claude-haiku-5.5` improved to **6/6 (100%) Pass@1** (10,920 API tokens) and all 4 re-tested models hit **24/24 (100%) Pass@2** (`0.980` Mean IoU).*  
*†Completed 1 paired task (`flange_plate`: 1-shot Forma vs 3-turn `bpy`) before upstream provider returned HTTP 400.*

### 2. Reasoning-Effort Scaling (`claude-haiku-5.5`, `gpt-6.2-sol`, `gemini-4-hydrogen`, `qwen4-max`)

| Reasoning Level | Paired Tasks | `bpy` Pass@3 | **Forma Pass@3** | `bpy` API / Cost | **Forma API / Cost** | `bpy` IoU | **Forma IoU** | Cost Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`none`** | 12 | 83.3% | **91.7%** | 53,812 / \$0.100 | **22,453 / \$0.012** | 0.792 | **0.925** | **8.57×** |
| **`low`** | 24 | 83.3% | **100.0%** | 117,688 / \$0.402 | **54,603 / \$0.132** | 0.811 | **0.976** | **3.05×** |
| **`medium`** | 24 | 83.3% | **100.0%** | 178,275 / \$0.693 | **56,488 / \$0.202** | 0.834 | **0.975** | **3.44×** |
| **`high`** | 24 | 83.3% | **95.8%** | 269,423 / \$1.285 | **80,107 / \$0.326** | 0.864 | **0.941** | **3.95×** |

### 3. Full 12-Task Suite Summary (4 Model Families, 144 Trials)

| Metric | Stock Blender 5.3 (`bpy`) | **Forma (`Forma-Pipe`)** | Gain |
|---|---:|---:|---:|
| **Pass@1 / Pass@3** | 68.8% / 85.4% | **81.2% / 97.9%** | **+12.5 pp** |
| **Median Code Tokens (`o200k`)** | 644 | **115** | **5.60× shorter** |
| **Mean Volumetric IoU** | 0.8421 | **0.9814** | **+0.1393** |
| **All 12 Canonical Meshes (build + `.glb`)** | ~15,600 ms | **61.2 ms total (`5.1 ms/mesh`)** | **12/12 `WT=ok NM=0`** |
| **Fuzz & Determinism** | — | **11,000 ops in `2.46 s` (`0.22 ms/op`)** | **0 panics · 0 NaNs · byte-identical `.glb`** |

### 4. Agent Workflow & 100-Scene Diverse Stress Matrix (Native + WASM + `trimesh`)

Verified across **100 diverse 3D models & assemblies** spanning `um`/`mm`/`cm`/`in`/`m`/`ft` scales, 1–30 parts, 7 export formats, and 7 render views ([`bench/stress_matrix_100.py`](bench/stress_matrix_100.py)):

| Metric | Baseline (`main`) | **Optimized** | Gain |
|---|---:|---:|---:|
| **Pass & Cross-ISA Parity (Native = WASM = `trimesh`)** | — | **100 / 100 PASS** | `0` failures, `WT=ok NM=0` |
| **Median MCP Tool Turns (100 scenes)** | 6.0 | **1.0** | **5.0× fewer** (fused `eval(out=[])`) |
| **Total MCP Response Tokens (100 scenes)** | 172,711 | **82,510** | **-52.2%** |
| **Large Scenes (`>=10` parts, median tokens)** | 5,531 | **1,922** | **-64.9%** |
| **Incremental Edit (delta-first `observe()`, median)** | 609 tok | **166 tok** | **-77.8%** |
| **Single-Part `inspect(part=...)` (median)** | 637 tok | **110 tok** | **-82.4%** |
| **8-Model CSG Kernel Suite (`perf_bench`, 5-run median)** | 24.11 ms | **15.25 ms** | **1.58× faster** (`subdiv_mug` **2.45×**) |
| **512×512 4-View Studio Render (`render_512px`)** | 4.67 ms | **2.81 ms** | **1.66× faster** (`-39.8%`) |
| **Layer A `forma lint` (28-model Track D suite)** | — | **0% FPR · 100% Recall** | **0 extra tokens** on clean `--critique` |

Full logs and methodology: [`docs/EXTENDED_BENCHMARK_REPORT.md`](docs/EXTENDED_BENCHMARK_REPORT.md) · [`docs/VERIFICATION_REPORT.md`](docs/VERIFICATION_REPORT.md) · [`bench/results/stress_matrix_100.json`](bench/results/stress_matrix_100.json).

---

## Contributing & Roadmap

Contributions are welcome! Start here:

- **Contributor Guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md) — build/test commands, crate layout, non-negotiable binary/token (`<= 1,000 o200k` core MCP) and manifold budgets, [`ADR-0006`](docs/adr/0006-optional-addon-governance-and-scope-boundaries.md) `Optional Addon` core-touch allowlist (`forma-cli` subcommand dispatch hints plus ADR-approved domain-neutral primitives), and design-review process.
- **Public Roadmap:** [`ROADMAP.md`](ROADMAP.md) — `GoooIce/forma`'s `v0.4.6` engineering simulation roadmap (`forma-cae`, `forma-cfd`, `forma-fea`, `forma-print`), active closure phase, `Upstream-Tracked` tracks, and `Companion App` boundaries.
- **Blueprints & ADRs:** [`contribute/`](contribute/README.md) — delivered pure-Rust simulation/print crates and blueprints for [`forma-print`](contribute/forma-print.md), [`craftsmanship`](contribute/craftsmanship.md), `Deferred / Upstream-Tracked` [`forma-ue`](contribute/forma-ue.md), and [`retopo`](contribute/retopo.md), governed by [`GLOSSARY.md`](GLOSSARY.md) and [`ADR-0001`–`0006`](docs/adr/0006-optional-addon-governance-and-scope-boundaries.md).

---

## License

GNU General Public License v3.0 or later (`GPL-3.0-or-later`) — see [`LICENSE`](LICENSE).
