# Set up Forma for the person you work with

You are a coding agent with a shell, and the person is in this chat. Forma is a pure-Rust (~1.7 MB native / ~0.8 MB WASM) headless 3D polyhedral modeling engine with strict watertightness verification, a minimal 4-tool MCP server (`<= 1,000 o200k` tokens), and a zero-GPU studio preview renderer. Follow these steps in order, and run each **Check** before moving on.

**Check you have all of it.** This file has six numbered steps, and its last line is `End of setup file.` If you see fewer steps or no such line, you were given a summary or a truncated copy. Do not start. Fetch the exact file with `curl -fsSL https://raw.githubusercontent.com/wrong-nebula/forma/main/docs/agent-setup.md` (or PowerShell `(Invoke-WebRequest https://raw.githubusercontent.com/wrong-nebula/forma/main/docs/agent-setup.md).Content`) and read all of it.

## Rules for you

- Never modify shell profiles (`~/.zshrc`, `~/.bashrc`, `~/.profile`, PowerShell `$PROFILE`) or agent/IDE config files (`~/.claude.json`, `~/.cursor/mcp.json`, `~/.codex/config.toml`, `%USERPROFILE%\.cursor\mcp.json`, etc.) without asking the person first and showing the exact change.
- Never silently install system toolchains (Homebrew, Winget, Node.js, Rust/Cargo) and never execute hosted remote installer scripts. Check what is already installed first and ask before installing anything.
- Do not rely on `cd` persisting between shell calls; pass explicit paths or chain commands inside a single shell invocation.
- Never pass `--no-strict` or work around a failed invariant check to make a smoke test pass. On an error, stop that step and show the person the exact command output.
- Write smoke-test artifacts into `/tmp/forma-setup-check` (macOS/Linux) or `$env:TEMP\forma-setup-check` (Windows) rather than polluting the person's project directory, and clean them up when asked.
- If a step waits on the person (for example, restarting their MCP client), complete any independent steps first and list what is waiting in your final summary.

---

## 1. Ask the person, all at once

Ask these four questions together (some chat UIs cap multi-question prompts at four):

1. **Install mode:** Prebuilt native binaries (`Desktop Core Bundle` for macOS Apple Silicon or Windows x64, or Linux static `musl` archives — ~1.7–1.8 MB, fast native renders, local filesystem `load()`, and `forma inspect`), zero-install `WASM Distribution` (`npx -y forma-3d`, ~0.8 MB, works on any OS including Intel macOS and Windows ARM with Node 18+), or native Cargo source build (`cargo build --release`)?
2. **Integration:** MCP server (`forma-mcp` / `forma-3d-mcp`), shell CLI (`forma` / `forma-3d`), or both? (Mention if they also want an `Optional Addon`: `forma-print` for 3D printing DFM or `forma-server` for HTTP.)
3. **Client configuration** (if using MCP or Agent Skills): Which client should be configured — Claude Code, Cursor, Codex, Antigravity, or print the config snippet only without editing files?
4. **Default model unit:** `mm` (recommended for 3D printing and mechanical CAD) or `m` (default for glTF / web / game engines)?

---

## 2. Check what is already installed

Run a non-mutating check for OS/architecture, existing Forma binaries, and available runtimes:

**macOS / Linux (`sh`):**

```sh
uname -sm
command -v forma && forma --version || true
command -v forma-mcp || true
command -v node && node -v || true
command -v cargo && cargo --version || true
```

**Windows (PowerShell):**

```powershell
"$($env:OS) $($env:PROCESSOR_ARCHITECTURE)"
foreach ($cmd in @("forma", "forma-mcp", "node", "cargo", "git")) {
  $found = Get-Command $cmd -ErrorAction SilentlyContinue
  if ($found) { "$cmd -> $($found.Source)" }
}
if (Get-Command forma -ErrorAction SilentlyContinue) { forma --version }
if (Get-Command node -ErrorAction SilentlyContinue) { node -v }
if (Get-Command cargo -ErrorAction SilentlyContinue) { cargo --version }
```

**Check:**
- If `forma` is already installed, report its version and path and ask whether to keep, update, or rebuild it.
- For **prebuilt native binaries**, confirm the platform is **macOS Apple Silicon (`arm64`)**, **Windows x64 (`AMD64`)**, or **Linux (`x86_64` / `aarch64`)**. On **Intel macOS (`x86_64`)** or **Windows on ARM (`ARM64`)**, prebuilt native archives are not published — guide the person to **Path B (`WASM Distribution`)** or **Path C (Cargo source build)**.
- For **WASM Distribution (`forma-3d`)**, confirm Node.js is `v18.0.0` or newer. If Node is missing or too old, tell the person and ask before installing or switching to a native path.
- For **Cargo source build**, confirm `cargo` and `git` are installed. If Cargo is missing, offer Path A (prebuilt native) or Path B (`WASM Distribution`), or ask before installing Rust (`rustup`).

---

## 3. Install or build Forma

### Path A — Prebuilt native binaries (recommended on macOS Apple Silicon, Windows x64, and Linux)

Ask before writing binaries outside the current project directory (default targets below: `$HOME/.local/bin` on macOS/Linux, `$env:LOCALAPPDATA\forma` on Windows). Always verify the archive against `SHA256SUMS.txt` before extracting.

- **macOS Apple Silicon (`Desktop Core Bundle`: `forma-macos-arm64.tar.gz` containing `forma` + `forma-mcp`):**

  ```sh
  BASE="https://github.com/wrong-nebula/forma/releases/latest/download"
  curl -fLO "$BASE/forma-macos-arm64.tar.gz"
  curl -fLO "$BASE/SHA256SUMS.txt"
  grep ' forma-macos-arm64\.tar\.gz$' SHA256SUMS.txt | shasum -a 256 -c -

  mkdir -p "$HOME/.local/bin"
  tar -xzf forma-macos-arm64.tar.gz -C "$HOME/.local/bin"
  ```

- **Windows x64 PowerShell (`Desktop Core Bundle`: `forma-windows-x86_64.zip` containing static-CRT `forma.exe` + `forma-mcp.exe` — no Visual C++ Redistributable required):**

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
  ```

- **Linux static `musl` (`forma-linux-{arch}-musl.tar.gz` + `forma-mcp-linux-{arch}-musl.tar.gz`):**

  ```sh
  ARCH=$(uname -m) # x86_64 or aarch64
  BASE="https://github.com/wrong-nebula/forma/releases/latest/download"
  curl -fLO "$BASE/forma-linux-${ARCH}-musl.tar.gz"
  curl -fLO "$BASE/forma-mcp-linux-${ARCH}-musl.tar.gz"
  curl -fLO "$BASE/SHA256SUMS.txt"
  grep -E " (forma|forma-mcp)-linux-${ARCH}-musl\.tar\.gz$" SHA256SUMS.txt | sha256sum -c -

  mkdir -p "$HOME/.local/bin"
  tar -xzf "forma-linux-${ARCH}-musl.tar.gz" -C "$HOME/.local/bin"
  tar -xzf "forma-mcp-linux-${ARCH}-musl.tar.gz" -C "$HOME/.local/bin"
  ```

- **Opt-in `Optional Addon` archives** (same download, `SHA256SUMS.txt` verification, and extract flow):
  - `forma-print`: `forma-print-macos-arm64.tar.gz`, `forma-print-windows-x86_64.zip`, `forma-print-linux-{x86_64,aarch64}-musl.tar.gz`
  - `forma-server`: `forma-server-macos-arm64.tar.gz`, `forma-server-windows-x86_64.zip`, `forma-server-linux-{x86_64,aarch64}-musl.tar.gz`
  - Note: the `Offline Sandbox Kit` (`forma-sandbox-linux-{x86_64,aarch64}.zip`) is **Linux-only**.

- **OS trust notes (Gatekeeper & SmartScreen):** Prebuilt macOS binaries use the Apple linker's ad-hoc signature and Windows binaries ship unsigned. Downloading via `curl` or PowerShell `Invoke-WebRequest` avoids browser quarantine and Mark-of-the-Web prompts. If an archive was downloaded via browser, verify `SHA256SUMS.txt` first, then clear quarantine on macOS (`xattr -d com.apple.quarantine "$HOME/.local/bin/forma" "$HOME/.local/bin/forma-mcp"`, or **System Settings → Privacy & Security → Open Anyway**) or unblock on Windows (`Unblock-File -Path .\forma-windows-x86_64.zip`, or **More info → Run anyway**).

Record the absolute paths to `forma` / `forma.exe` and `forma-mcp` / `forma-mcp.exe` and use those full paths in all later steps unless the person asks to add the directory to `PATH`.

**Check:**

```sh
# macOS / Linux
"$HOME/.local/bin/forma" --version
"$HOME/.local/bin/forma" spec | head -n 3
```

```powershell
# Windows (PowerShell)
& "$env:LOCALAPPDATA\forma\forma.exe" --version
& "$env:LOCALAPPDATA\forma\forma.exe" spec | Select-Object -First 3
```

Prints `forma 0.4.5` (or the installed version) and the `Forma-Pipe` header.

### Path B — Zero-install `WASM Distribution` (`forma-3d`)

Works on every OS (including Intel macOS and Windows on ARM) with Node.js 18+. No global install is required. Verify that `npx` can resolve and run `forma-3d`:

```sh
npx -y forma-3d --version
```

**Check:** Prints `forma <version>` (for example `forma 0.4.5`).

If the person wants a persistent local CLI without `npx` startup overhead, ask before running `npm install -g forma-3d`.

### Path C — Native Cargo source build (`forma` + `forma-mcp`)

Ask the person where to clone the repo (suggest `~/src/forma` on macOS/Linux or `$env:USERPROFILE\src\forma` on Windows). If that directory already exists, ask before touching or updating it.

```sh
# macOS / Linux
git clone https://github.com/wrong-nebula/forma.git "$HOME/src/forma"
cd "$HOME/src/forma" && cargo build --release
```

```powershell
# Windows (PowerShell)
git clone https://github.com/wrong-nebula/forma.git "$env:USERPROFILE\src\forma"
cargo build --release --manifest-path "$env:USERPROFILE\src\forma\Cargo.toml"
```

(Build opt-in `Optional Addon` binaries with `cargo build --release -p forma-print` or `-p forma-server`.)

Record the absolute paths to both binaries (`target/release/forma` and `target/release/forma-mcp`, with `.exe` on Windows) and use those full paths in all later steps unless the person asks to add them to `PATH`.

**Check:**

```sh
# macOS / Linux
"$HOME/src/forma/target/release/forma" --version
"$HOME/src/forma/target/release/forma" spec | head -n 3
```

```powershell
# Windows (PowerShell)
& "$env:USERPROFILE\src\forma\target\release\forma.exe" --version
& "$env:USERPROFILE\src\forma\target\release\forma.exe" spec | Select-Object -First 3
```

Prints `forma <version>` and the `Forma-Pipe` header.

---

## 4. Wire up the MCP server (if requested)

Forma's MCP server exposes **4 tools** (`eval`, `inspect`, `tx`, `export`) within a strict `<= 1,000 o200k` token ceiling.

Choose the command matching Step 3:
- **Native binary (Path A / Path C — recommended on Windows, macOS, and Linux):**
  - macOS / Linux: command `"/Users/user/.local/bin/forma-mcp"` (or the absolute `target/release/forma-mcp` path), args `[]`
  - Windows: command `"C:\\Users\\user\\AppData\\Local\\forma\\forma-mcp.exe"` (replace `user` with the person's Windows username, or use the exact path recorded in Step 3), args `[]`
- **`WASM Distribution` (Path B):**
  - macOS / Linux: command `"npx"`, args `["-y", "-p", "forma-3d", "forma-3d-mcp"]`
  - Windows fallback (for MCP hosts that do not resolve npm's `npx.cmd` shim directly): command `"cmd"`, args `["/c", "npx", "-y", "-p", "forma-3d", "forma-3d-mcp"]`

Before editing any config file, show the exact snippet to the person and wait for approval:

- **Generic MCP JSON — native Windows `forma-mcp.exe` (recommended on Windows):**
  ```json
  {
    "mcpServers": {
      "forma": {
        "command": "C:\\Users\\user\\AppData\\Local\\forma\\forma-mcp.exe"
      }
    }
  }
  ```
- **Generic MCP JSON — `WASM Distribution` (macOS / Linux):**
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
- **Generic MCP JSON — `WASM Distribution` fallback on Windows (`cmd /c npx`):**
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
- **Claude Code CLI** (ask before running; replace the command after `--` with the native `forma-mcp` path for Path A/C):
  ```sh
  claude mcp add forma -- npx -y -p forma-3d forma-3d-mcp
  ```
- **Codex (`~/.codex/config.toml` or `%USERPROFILE%\.codex\config.toml`)** (ask before editing):
  ```toml
  [mcp_servers.forma]
  command = "npx"
  args = ["-y", "-p", "forma-3d", "forma-3d-mcp"]
  ```

**Check:** Probe the MCP stdio server directly without touching the person's IDE (substitute the native `forma-mcp` / `forma-mcp.exe` path or `WASM Distribution` command matching Step 3):

**macOS / Linux (`sh`):**

```sh
printf '%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' \
  | "$HOME/.local/bin/forma-mcp"
```

**Windows (PowerShell):**

```powershell
@(
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}'
  '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
) | & "$env:LOCALAPPDATA\forma\forma-mcp.exe"
```

*(For the `WASM Distribution` on Windows PowerShell, pipe into `cmd /c npx -y -p forma-3d forma-3d-mcp`.)*

Confirm the second JSON line lists all 4 tools: `eval`, `inspect`, `tx`, and `export`. Tell the person if their MCP client needs a reload/restart to pick up the new server.

---

## 5. Install the Agent Skill (`SKILL.md`, optional)

Forma ships a compact Agent Skill ([`SKILL.md`](https://raw.githubusercontent.com/wrong-nebula/forma/main/SKILL.md)) with verified recipes and token-efficient modeling rules. Ask the person whether they want it installed:

- **Project-local:** `.agents/skills/forma/SKILL.md`
- **User-global:** `~/.agents/skills/forma/SKILL.md` (macOS/Linux) or `%USERPROFILE%\.agents\skills\forma\SKILL.md` (Windows; requires explicit approval since it is outside the workspace)

**macOS / Linux (`sh`):**

```sh
mkdir -p .agents/skills/forma
curl -fsSL https://raw.githubusercontent.com/wrong-nebula/forma/main/SKILL.md -o .agents/skills/forma/SKILL.md
head -n 5 .agents/skills/forma/SKILL.md
```

**Windows (PowerShell):**

```powershell
New-Item -ItemType Directory -Force -Path ".agents\skills\forma" | Out-Null
Invoke-WebRequest "https://raw.githubusercontent.com/wrong-nebula/forma/main/SKILL.md" -OutFile ".agents\skills\forma\SKILL.md"
Get-Content ".agents\skills\forma\SKILL.md" -TotalCount 5
```

(On Path C, you may copy `SKILL.md` from the cloned repository instead of downloading.)

**Check:** The first 5 lines include `name: forma`.

---

## 6. Run a verified end-to-end smoke test

Run a strict flanged-plate build, cross-section query, geometric feature compilation, GLB export, 4-view studio PNG render, and SVG blueprint into a temporary directory (`/tmp/forma-setup-check` on macOS/Linux, or `$env:TEMP\forma-setup-check` on Windows).

Substitute `<FORMA_CMD>` with the executable chosen in Step 3 (`"$HOME/.local/bin/forma"`, `npx -y forma-3d`, or `"$HOME/src/forma/target/release/forma"` on POSIX; `& "$env:LOCALAPPDATA\forma\forma.exe"`, `npx -y forma-3d`, or `& "$env:USERPROFILE\src\forma\target\release\forma.exe"` on Windows PowerShell). Use `units("mm")` if the person picked millimeters in Step 1 (scaling dimensions by 10x or keeping meters as below).

*(Portable path note: `Forma-Pipe` string literals are raw — backslashes are preserved verbatim with no escape decoding — so pasted Windows paths like `load("C:\temp\part.obj")` stay intact, while forward slashes such as `load("assets/part.glb")` are recommended for scripts shared across operating systems.)*

**macOS / Linux (`sh`):**

```sh
mkdir -p /tmp/forma-setup-check
<FORMA_CMD> eval --strict \
  --out /tmp/forma-setup-check/flange.glb \
  --render /tmp/forma-setup-check/flange.png \
  --draw /tmp/forma-setup-check/flange.svg <<'EOF'
flange = box(4, 2, 0.4)
  | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1))
  | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
features(flange)
EOF
```

Verify the three output files exist (and if using a native binary from Path A or Path C, also verify direct mesh feature inspection with `forma inspect`):

```sh
ls -lh /tmp/forma-setup-check/flange.glb /tmp/forma-setup-check/flange.png /tmp/forma-setup-check/flange.svg
# Native CLI (Path A / Path C) only:
"$HOME/.local/bin/forma" inspect /tmp/forma-setup-check/flange.glb
```

**Windows (PowerShell):**

```powershell
$checkDir = Join-Path $env:TEMP "forma-setup-check"
New-Item -ItemType Directory -Force -Path $checkDir | Out-Null
@'
flange = box(4, 2, 0.4)
  | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1))
  | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
features(flange)
'@ | & "$env:LOCALAPPDATA\forma\forma.exe" eval --strict `
  --out (Join-Path $checkDir "flange.glb") `
  --render (Join-Path $checkDir "flange.png") `
  --draw (Join-Path $checkDir "flange.svg")
```
*(For Path B on Windows PowerShell, replace `& "$env:LOCALAPPDATA\forma\forma.exe"` with `npx -y forma-3d`.)*

Verify the three output files exist (and if using a native binary from Path A or Path C, also verify `forma.exe inspect`):

```powershell
Get-ChildItem (Join-Path $checkDir "flange.*")
# Native CLI (Path A / Path C) only:
& "$env:LOCALAPPDATA\forma\forma.exe" inspect (Join-Path $checkDir "flange.glb")
```

**Check:**
1. Exit code is `0` and stdout contains `WT=ok`, `NM=0`, `B=0`, `g=5`, `loops=6`, `planes(6):`, and `cylinders(5):`.
2. Three non-empty files (`flange.glb`, `flange.png`, `flange.svg`) exist in `/tmp/forma-setup-check` (or `$env:TEMP\forma-setup-check`).
3. Report to the person: installed mode/version, configured MCP/Skill paths, smoke-test verification results, and any remaining action waiting on them (such as reloading their IDE). Offer to delete the temporary smoke-test directory once they have inspected the preview.

End of setup file.
