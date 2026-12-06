#!/usr/bin/env node
/**
 * Cross-platform WASM builder for `forma-3d` (macOS, Linux, Windows).
 *
 * Replaces POSIX-only shell syntax in package.json (`RUSTFLAGS=...`, `mkdir -p`,
 * `cp`, `command -v`) with Node built-ins and `CARGO_ENCODED_RUSTFLAGS`.
 */

import { spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, realpathSync, rmSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..");

export function buildWasmEnv(baseEnv = process.env, homeDir = homedir()) {
  const env = { ...baseEnv };
  const trimmedHome = typeof homeDir === "string" ? homeDir.trim() : "";
  if (!trimmedHome) {
    return env;
  }

  const remapFlag = `--remap-path-prefix=${trimmedHome}=/home`;
  if (typeof env.CARGO_ENCODED_RUSTFLAGS === "string" && env.CARGO_ENCODED_RUSTFLAGS.length > 0) {
    env.CARGO_ENCODED_RUSTFLAGS = `${env.CARGO_ENCODED_RUSTFLAGS}\x1f${remapFlag}`;
    delete env.RUSTFLAGS;
  } else if (typeof env.RUSTFLAGS === "string" && env.RUSTFLAGS.trim().length > 0) {
    const existing = env.RUSTFLAGS.trim().split(/\s+/);
    env.CARGO_ENCODED_RUSTFLAGS = [...existing, remapFlag].join("\x1f");
    delete env.RUSTFLAGS;
  } else {
    env.CARGO_ENCODED_RUSTFLAGS = remapFlag;
  }
  return env;
}

export function isWasmOptRequired(env = process.env) {
  if (env?.FORMA_REQUIRE_WASM_OPT === "1") {
    return true;
  }
  const ci = typeof env?.CI === "string" ? env.CI.trim().toLowerCase() : "";
  return ci.length > 0 && ci !== "0" && ci !== "false";
}

export function runBuildWasm({
  root = ROOT,
  baseEnv = process.env,
  homeDir = homedir(),
  spawn = spawnSync,
  stderr = (msg) => console.error(msg),
} = {}) {
  const env = buildWasmEnv(baseEnv, homeDir);
  const cargo = spawn(
    "cargo",
    [
      "build",
      "--locked",
      "--profile",
      "wasm-release",
      "--target",
      "wasm32-unknown-unknown",
      "-p",
      "forma-wasm",
    ],
    { cwd: root, env, stdio: "inherit" }
  );
  if (cargo.error) {
    stderr(`ERR: failed to invoke cargo: ${cargo.error.message}`);
    return 1;
  }
  if (cargo.status !== 0) {
    return typeof cargo.status === "number" && cargo.status !== 0 ? cargo.status : 1;
  }

  const targetDir = env.CARGO_TARGET_DIR ? resolve(root, env.CARGO_TARGET_DIR) : join(root, "target");
  const wasmSrc = join(targetDir, "wasm32-unknown-unknown", "wasm-release", "forma_wasm.wasm");
  const wasmDir = join(root, "wasm");
  const wasmOut = join(wasmDir, "forma.wasm");
  mkdirSync(wasmDir, { recursive: true });

  const wasmOptTmp = join(wasmDir, "forma.wasm.opt.tmp");
  try {
    const opt = spawn(
      "wasm-opt",
      [
        "-Oz",
        "--enable-bulk-memory",
        "--enable-sign-ext",
        "--enable-mutable-globals",
        "--enable-nontrapping-float-to-int",
        wasmSrc,
        "-o",
        wasmOptTmp,
      ],
      { cwd: root, env, stdio: "inherit" }
    );
    if (opt.error) {
      if (opt.error.code === "ENOENT") {
        if (isWasmOptRequired(env)) {
          stderr(
            "ERR: wasm-opt not found in PATH (required when CI is set or FORMA_REQUIRE_WASM_OPT=1); install Binaryen."
          );
          return 1;
        }
        stderr("NOTE: wasm-opt not found in PATH; skipping optional optimization.");
        copyFileSync(wasmSrc, wasmOut);
        return 0;
      }
      stderr(`ERR: failed to execute wasm-opt (${opt.error.code ?? "error"}): ${opt.error.message}`);
      return 1;
    }
    if (opt.status === 0) {
      copyFileSync(wasmOptTmp, wasmOut);
      return 0;
    }
    if (opt.signal) {
      stderr(`ERR: wasm-opt terminated by signal ${opt.signal}.`);
      return 1;
    }
    stderr(`ERR: wasm-opt exited with status ${opt.status}.`);
    return typeof opt.status === "number" && opt.status !== 0 ? opt.status : 1;
  } finally {
    rmSync(wasmOptTmp, { force: true });
  }
}

function sameFile(a, b) {
  try {
    return realpathSync(a) === realpathSync(b);
  } catch {
    return resolve(a) === resolve(b);
  }
}

if (process.argv[1] && sameFile(process.argv[1], fileURLToPath(import.meta.url))) {
  const status = runBuildWasm();
  if (status !== 0) {
    process.exit(status);
  }
}
