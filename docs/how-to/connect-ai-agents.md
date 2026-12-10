# How to connect AI agents (MCP, CLI, GBNF, and Sandboxes)

Use this guide to connect an AI coding agent, cloud VM, or local LLM to Forma over MCP, shell CLI, grammar-constrained decoding, or an air-gapped sandbox zip.

## Option A: Connect via MCP (recommended for interactive agents)

Forma exposes a stdio JSON-RPC 2.0 MCP server (`protocolVersion: "2024-11-05"`) with four tools (`eval`, `inspect`, `tx`, `export`) gated at `<= 1,000` `o200k` tokens ([`ADR-0006`](../adr/0006-optional-addon-governance-and-scope-boundaries.md)).

### Prebuilt native binary setup (`forma-mcp` / `forma-mcp.exe` — recommended)

Download a checksum-verified prebuilt release from [GitHub Releases](https://github.com/wrong-nebula/forma/releases/latest) (no Rust toolchain or Visual C++ Redistributable required; both native `forma-mcp` and `forma-3d-mcp` support `.blend` export whenever the Blender `Companion App` is installed locally):

- **macOS Apple Silicon (`Desktop Core Bundle`: `forma-macos-arm64.tar.gz`):**
  ```bash
  BASE="https://github.com/wrong-nebula/forma/releases/latest/download"
  curl -fLO "$BASE/forma-macos-arm64.tar.gz" && curl -fLO "$BASE/SHA256SUMS.txt"
  grep ' forma-macos-arm64\.tar\.gz$' SHA256SUMS.txt | shasum -a 256 -c -
  mkdir -p "$HOME/.local/bin" && tar -xzf forma-macos-arm64.tar.gz -C "$HOME/.local/bin"
  ```
- **Windows x64 PowerShell (`Desktop Core Bundle`: `forma-windows-x86_64.zip`):**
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
  Expand-Archive -Path $archive -DestinationPath (Join-Path $env:LOCALAPPDATA "forma") -Force
  ```
- **Linux static `musl` (`forma-mcp-linux-{x86_64,aarch64}-musl.tar.gz`):**
  ```bash
  ARCH=$(uname -m)
  BASE="https://github.com/wrong-nebula/forma/releases/latest/download"
  curl -fLO "$BASE/forma-mcp-linux-${ARCH}-musl.tar.gz" && curl -fLO "$BASE/SHA256SUMS.txt"
  grep " forma-mcp-linux-${ARCH}-musl\.tar\.gz$" SHA256SUMS.txt | sha256sum -c -
  mkdir -p "$HOME/.local/bin" && tar -xzf "forma-mcp-linux-${ARCH}-musl.tar.gz" -C "$HOME/.local/bin"
  ```

> **Intel macOS & Windows on ARM:** Use the `WASM Distribution` below (`forma-3d-mcp`) or build from source (`cargo build --release`).  
> **Gatekeeper & SmartScreen:** CLI downloads (`curl` / `Invoke-WebRequest`) avoid browser quarantine and Mark-of-the-Web flags. Because macOS binaries are ad-hoc signed and Windows binaries ship unsigned, browser-downloaded archives should be verified against `SHA256SUMS.txt` first, then cleared with `xattr -d com.apple.quarantine` (or **System Settings → Privacy & Security → Open Anyway**) on macOS, or `Unblock-File` (or **More info → Run anyway**) on Windows.

Point your MCP client at the extracted binary (or `target/release/forma-mcp` if built from source with `cargo build --release`):

**Windows (recommended — native `forma-mcp.exe`):**

```json
{
  "mcpServers": {
    "forma": {
      "command": "C:\\Users\\user\\AppData\\Local\\forma\\forma-mcp.exe"
    }
  }
}
```

**macOS / Linux (native `forma-mcp`):**

```json
{
  "mcpServers": {
    "forma": {
      "command": "/Users/user/.local/bin/forma-mcp"
    }
  }
}
```

### Zero-install `WASM Distribution` setup (`forma-3d-mcp`)

Add the following entry to your MCP client configuration (`.mcp.json` for Claude Code, `.cursor/mcp.json` for Cursor, Antigravity `mcp_config.json`, or Codex MCP config):

**macOS / Linux:**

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

**Windows fallback (`WASM Distribution`):** Native `forma-mcp.exe` above is preferred on Windows. If you use the `WASM Distribution` in a Windows MCP host that cannot spawn npm's `npx.cmd` shim directly, invoke `npx` through `cmd /c`:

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

### Verify the MCP server over stdio

Send an `initialize` and `tools/list` request to confirm the server responds with all four tools:

**macOS / Linux (`bash`):**

```bash
printf '%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' \
  | npx -y -p forma-3d forma-3d-mcp
```

**Windows (PowerShell):**

```powershell
@(
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}'
  '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
) | & "$env:LOCALAPPDATA\forma\forma-mcp.exe"
```

*(For the `WASM Distribution` on Windows PowerShell, pipe into `cmd /c npx -y -p forma-3d forma-3d-mcp`.)*

Expected result: two JSON-RPC response lines where `id: 2` lists `eval`, `inspect`, `tx`, and `export`.

## Token-efficient agent sessions (batching, checkpoints, and progressive topic specs)

1. **Batch complete parts or assemblies into 1–2 `eval` calls** with `{"code": "...", "strict": true}`. Scalar variables persist across MCP `eval` calls (and roll back with `tx`), `def name(p1, p2=default) = expr` and `[expr for i in range(n)]` avoid repetitive code, `_`-prefixed mesh variables (`_tmp = ...`) stay local without polluting `scene.parts`, and `del("name")` removes obsolete parts. If any statement fails or violates watertightness (`WT!=ok`, `NM>0`, `NaN`, or degenerate volume), Forma automatically rolls back both geometry and scalars.
2. **Use checkpoints selectively.** Because `eval` already auto-rolls back on error, only call `tx` with `{"action": "checkpoint", "tag": "base"}` before genuinely exploratory edits you may want to discard even if they succeed. Revert with `{"action": "rollback", "tag": "base"}` or step back one evaluation with `{"action": "undo"}`.
3. **Load specialized operators on demand** without bloating the base system prompt by calling `inspect` with a `topic` argument:
   - `{"topic": "deform"}`: `solidify`, `deform("bend"|"twist"|"taper"|"curve"|"lattice")`.
   - `{"topic": "curves"}`: `bezier`, `nurbs`, `extrude2d(..., holes=...)`, `sweep`.
   - `{"topic": "uv"}` (alias `"normals"`): `smooth`, `flat`, `unwrap`, `decimate`.
   - `{"topic": "remesh"}`: `remesh`, `bisect`, `load`.
   - `{"topic": "scene"}`: multi-part scene export & rendering (`export(..., scene: true)` for `.glb`, `.blend`, `.png`, and `.svg`), `_tmp` locals, and `del("name")`.
4. **Preview once and export:** Call `export` with `{"path": "preview.png", "scene": true, "size": 512}` (or `{"path": "blueprint.svg", "scene": true}`) to visually verify all named scene parts together with their materials — no dummy boolean-merged assembly needed — then export the final asset (`{"path": "model.glb"}`, `{"path": "model.blend"}`, or `{"path": "scene.glb", "scene": true}`).
5. **Use portable file paths in `Forma-Pipe`:** `Forma-Pipe` string literals are raw (backslashes are preserved verbatim with no escape decoding), so pasted Windows paths like `load("C:\temp\part.obj")` do not get `\t` corrupted. For scripts shared across Windows, macOS, and Linux, prefer forward slashes (`/`) such as `load("assets/part.glb")` or `load("C:/Users/user/models/part.obj")`.

## Option B: Drive Forma from a shell-capable agent or VM (`boat.dev`, E2B, Modal)

Agents with terminal access (Claude Code, Codex, `boat.dev`, E2B, Modal, Daytona) can use the drop-in [`SKILL.md`](../../SKILL.md) file directly with no MCP configuration:

1. Copy [`SKILL.md`](../../SKILL.md) into your agent's skill directory (or keep it at the repository root).
2. Instruct the agent to fetch the compiled language reference once with `npx forma-3d spec` (or `forma spec` natively) and run every script through `eval --strict`.
3. Inspect the exit code in automation: `0` means valid geometry, `3` means strict invariant failure (`WT!=ok` or `NM>0`).

## Option C: Air-gapped / no-network sandboxes (Linux-only: ChatGPT VM & Custom GPTs)

In offline Linux containers without outbound internet (such as ChatGPT Code Interpreter), upload the Linux-only `Offline Sandbox Kit` (`forma-sandbox-linux-x86_64.zip` or `forma-sandbox-linux-aarch64.zip`) from GitHub Releases (contains static `musl` `forma`, zero-dep [`sandbox/forma.py`](../../sandbox/forma.py), and `SKILL.md`):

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

`sandbox/forma.py` automatically copies the binary out of `noexec` mounts (such as `/mnt/data`) to `/tmp/forma` with `chmod 0755`.

## Option D: Constrain local LLMs with the GBNF grammar

For `llama.cpp`, `vLLM`, or `XGrammar`, export the embedded `Forma-Pipe` grammar directly from the CLI:

```bash
npx forma-3d spec --gbnf > forma_pipe.gbnf
```

Pass `forma_pipe.gbnf` to your local sampler (for example `--grammar-file forma_pipe.gbnf` in `llama-cli` / `llama-server`) so the model emits syntactically valid `Forma-Pipe` statements on every generation.

## Related references

- [Reference: MCP, JS/TS, and HTTP APIs](../reference/apis.md)
- [Reference: Language, units, and formats](../reference/language-and-formats.md)
