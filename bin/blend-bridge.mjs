/**
 * Node.js Blender CLI bridge for exporting `.blend` files from glTF 2.0 (`.glb`) bytes.
 * Used only by CLI/MCP entrypoints in `bin/`; never imported by edge/browser bundles in `lib/`.
 */

import { execFile } from "node:child_process";
import { readdirSync, statSync } from "node:fs";
import { mkdir, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const WINDOWS_DEFAULT_PROGRAM_FILES = "C:\\Program Files";
const MACOS_BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender";
let seq = 0;

/** Resolve the Windows Program Files root directory from environment variables with default fallback. */
export function resolveWindowsProgramFiles(env = process.env) {
  for (const key of ["ProgramFiles", "PROGRAMFILES"]) {
    const val = env?.[key];
    if (typeof val === "string" && val.trim()) {
      return val.trim();
    }
  }
  return WINDOWS_DEFAULT_PROGRAM_FILES;
}

function parseWindowsBlenderDirVersion(dirName) {
  const prefix = "blender ";
  if (!/^blender /i.test(dirName)) {
    return null;
  }
  const rest = dirName.slice(prefix.length).trimStart();
  const match = /^\d+(?:\.\d+)*/.exec(rest);
  if (!match) {
    return [];
  }
  return match[0].split(".").map((seg) => BigInt(seg));
}

function compareBlenderVersionDesc(a, b) {
  if (a.version.length > 0 && b.version.length === 0) return -1;
  if (a.version.length === 0 && b.version.length > 0) return 1;
  const maxLen = Math.max(a.version.length, b.version.length);
  for (let i = 0; i < maxLen; i++) {
    const sa = i < a.version.length ? a.version[i] : 0n;
    const sb = i < b.version.length ? b.version[i] : 0n;
    if (sa !== sb) {
      return sb > sa ? 1 : -1;
    }
  }
  if (a.version.length !== b.version.length) {
    return b.version.length - a.version.length;
  }
  if (a.name < b.name) return -1;
  if (a.name > b.name) return 1;
  return 0;
}

/**
 * Scan `<programFilesDir>\Blender Foundation\Blender *\blender.exe` and return discovered
 * Blender executables sorted by parsed numeric version descending.
 */
export function discoverWindowsBlenderBins(programFilesDir) {
  const foundationDir = join(programFilesDir, "Blender Foundation");
  let entries;
  try {
    entries = readdirSync(foundationDir, { withFileTypes: true });
  } catch {
    return [];
  }
  const found = [];
  for (const entry of entries) {
    const version = parseWindowsBlenderDirVersion(entry.name);
    if (version === null) {
      continue;
    }
    const exePath = join(foundationDir, entry.name, "blender.exe");
    try {
      if (statSync(exePath).isFile()) {
        found.push({ version, name: entry.name, exePath });
      }
    } catch {
      // Missing or inaccessible blender.exe — skip.
    }
  }
  found.sort(compareBlenderVersionDesc);
  return found.map((item) => item.exePath);
}

/**
 * Resolve Blender executable candidates in strict precedence order:
 * 1. Explicit non-empty `BLENDER_BIN`
 * 2. `blender` on `PATH`
 * 3. OS standard install locations (macOS `.app` bundle, or Windows Program Files highest version first)
 */
export function resolveBlenderCandidates({
  envBin,
  platform = process.platform,
  programFiles,
  env = process.env,
} = {}) {
  const rawBin = envBin !== undefined ? envBin : env?.BLENDER_BIN;
  const explicit = typeof rawBin === "string" ? rawBin.trim() : "";
  if (explicit) {
    return [explicit];
  }
  if (platform === "darwin") {
    return ["blender", MACOS_BLENDER_BIN];
  }
  if (platform === "win32") {
    const root =
      typeof programFiles === "string" && programFiles.trim()
        ? programFiles.trim()
        : resolveWindowsProgramFiles(env);
    return ["blender", ...discoverWindowsBlenderBins(root)];
  }
  return ["blender"];
}

/** Build the Blender `--python-expr` command with JSON-encoded file paths. */
export function buildBlenderPythonExpr(tmpGlb, absOut) {
  return (
    `import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); ` +
    `bpy.ops.import_scene.gltf(filepath=${JSON.stringify(tmpGlb)}); ` +
    `bpy.ops.wm.save_as_mainfile(filepath=${JSON.stringify(absOut)})`
  );
}

/** Convert `.glb` bytes into a `.blend` file using a local Blender executable. */
export async function writeBlendFromGlbBytes(glbBytes, outPath) {
  const absOut = resolve(outPath);
  await mkdir(dirname(absOut), { recursive: true });

  const tmpGlb = join(tmpdir(), `forma_blend_bridge_${process.pid}_${++seq}.glb`);
  await writeFile(tmpGlb, glbBytes);

  const py = buildBlenderPythonExpr(tmpGlb, absOut);

  const candidates = resolveBlenderCandidates();

  const timeoutMs = Math.min(
    600_000,
    Math.max(5_000, Number(process.env.BLENDER_TIMEOUT_SECS || 60) * 1000 || 60_000)
  );
  try {
    let lastErr = null;
    for (const bin of candidates) {
      try {
        await execFileAsync(bin, ["--background", "--factory-startup", "--python-expr", py], {
          timeout: timeoutMs,
        });
        return;
      } catch (err) {
        if (err && err.code === "ENOENT") {
          lastErr = err;
          continue;
        }
        if (err && err.killed) {
          throw new Error(`Blender .blend export timed out after ${Math.round(timeoutMs / 1000)}s (${bin})`);
        }
        const detail = (err?.stderr || err?.stdout || err?.message || String(err)).trim();
        throw new Error(`Blender .blend export failed (${bin}): ${detail}`);
      }
    }
    throw new Error(
      `Blender executable not found for .blend export (tried: ${candidates.join(", ")}; ` +
        `install Blender or set BLENDER_BIN=/path/to/blender)`
    );
  } finally {
    await unlink(tmpGlb).catch(() => {});
  }
}
