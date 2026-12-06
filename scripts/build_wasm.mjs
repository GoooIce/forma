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

export function runBuildWasm({ root = ROOT, baseEnv = process.env, homeDir = homedir() } = {}) {
  const env = buildWasmEnv(baseEnv, homeDir);
  const cargo = spawnSync(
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
    console.error(`ERR: failed to invoke cargo: ${cargo.error.message}`);
    process.exit(1);
  }
  if (cargo.status !== 0) {
    process.exit(cargo.status ?? 1);
  }

  const targetDir = env.CARGO_TARGET_DIR ? resolve(root, env.CARGO_TARGET_DIR) : join(root, "target");
  const wasmSrc = join(targetDir, "wasm32-unknown-unknown", "wasm-release", "forma_wasm.wasm");
  const wasmDir = join(root, "wasm");
  const wasmOut = join(wasmDir, "forma.wasm");
  mkdirSync(wasmDir, { recursive: true });
  copyFileSync(wasmSrc, wasmOut);

  const wasmOptTmp = join(wasmDir, "forma.wasm.opt.tmp");
  try {
    const opt = spawnSync(
      "wasm-opt",
      [
        "-Oz",
        "--enable-bulk-memory",
        "--enable-sign-ext",
        "--enable-mutable-globals",
        "--enable-nontrapping-float-to-int",
        wasmOut,
        "-o",
        wasmOptTmp,
      ],
      { cwd: root, env, stdio: "inherit" }
    );
    if (opt.error) {
      if (opt.error.code === "ENOENT") {
        console.error("NOTE: wasm-opt not found in PATH; skipping optional optimization.");
      } else {
        console.error(`NOTE: wasm-opt could not run (${opt.error.message}); keeping unoptimized wasm/forma.wasm.`);
      }
    } else if (opt.status === 0) {
      copyFileSync(wasmOptTmp, wasmOut);
    } else {
      console.error(`NOTE: wasm-opt exited with status ${opt.status}; keeping unoptimized wasm/forma.wasm.`);
    }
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
  runBuildWasm();
}
