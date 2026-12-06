import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { buildWasmEnv, runBuildWasm } from "../scripts/build_wasm.mjs";

const RAW_WASM = Buffer.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0xde, 0xad]);
const OPT_WASM = Buffer.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

function makeTempRoot() {
  return mkdtempSync(join(tmpdir(), "forma-build-wasm-test-"));
}

function makeFakeSpawn(root, wasmOptHandler) {
  const calls = [];
  const spawn = (cmd, args, opts) => {
    calls.push({ cmd, args, opts });
    if (cmd === "cargo") {
      const wasmSrc = join(
        root,
        "target",
        "wasm32-unknown-unknown",
        "wasm-release",
        "forma_wasm.wasm"
      );
      mkdirSync(dirname(wasmSrc), { recursive: true });
      writeFileSync(wasmSrc, RAW_WASM);
      return { status: 0, error: null, signal: null };
    }
    if (cmd === "wasm-opt") {
      return wasmOptHandler(args, opts);
    }
    throw new Error(`Unexpected command: ${cmd}`);
  };
  return { spawn, calls };
}

test("buildWasmEnv encodes remap-path-prefix into CARGO_ENCODED_RUSTFLAGS", () => {
  const winEnv = buildWasmEnv({ RUSTFLAGS: "-C lto=yes" }, "C:\\Users\\user\\sub dir");
  assert.equal(winEnv.RUSTFLAGS, undefined);
  assert.equal(
    winEnv.CARGO_ENCODED_RUSTFLAGS,
    "-C\x1flto=yes\x1f--remap-path-prefix=C:\\Users\\user\\sub dir=/home"
  );
  const encodedEnv = buildWasmEnv({ CARGO_ENCODED_RUSTFLAGS: "--cfg\x1ffoo" }, "/Users/user");
  assert.equal(
    encodedEnv.CARGO_ENCODED_RUSTFLAGS,
    "--cfg\x1ffoo\x1f--remap-path-prefix=/Users/user=/home"
  );
  assert.equal(buildWasmEnv({}, "").CARGO_ENCODED_RUSTFLAGS, undefined);
});

test("runBuildWasm installs optimized wasm/forma.wasm and removes temp file when wasm-opt succeeds", () => {
  const root = makeTempRoot();
  const logs = [];
  try {
    const { spawn } = makeFakeSpawn(root, (args) => {
      const outIdx = args.indexOf("-o");
      assert.ok(outIdx !== -1 && args[outIdx + 1], "wasm-opt must receive -o <tmp>");
      writeFileSync(args[outIdx + 1], OPT_WASM);
      return { status: 0, error: null, signal: null };
    });

    const exitCode = runBuildWasm({
      root,
      baseEnv: {},
      homeDir: "/Users/user",
      spawn,
      stderr: (msg) => logs.push(msg),
    });

    assert.equal(exitCode, 0);
    assert.deepEqual(readFileSync(join(root, "wasm", "forma.wasm")), OPT_WASM);
    assert.equal(existsSync(join(root, "wasm", "forma.wasm.opt.tmp")), false);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("runBuildWasm fails non-zero when wasm-opt exits non-zero, even outside CI", () => {
  const root = makeTempRoot();
  const logs = [];
  try {
    const { spawn } = makeFakeSpawn(root, () => ({ status: 2, error: null, signal: null }));

    const exitCode = runBuildWasm({
      root,
      baseEnv: {},
      homeDir: "/Users/user",
      spawn,
      stderr: (msg) => logs.push(msg),
    });

    assert.equal(exitCode, 2);
    assert.equal(existsSync(join(root, "wasm", "forma.wasm")), false);
    assert.ok(
      logs.some((line) => /wasm-opt/i.test(line) && /2/.test(line)),
      `expected error mentioning wasm-opt exit status, got: ${logs.join("\n")}`
    );
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("runBuildWasm fails non-zero when wasm-opt terminates via signal or non-ENOENT error", () => {
  for (const failure of [
    { status: null, error: null, signal: "SIGKILL" },
    { status: null, error: Object.assign(new Error("permission denied"), { code: "EACCES" }), signal: null },
  ]) {
    const root = makeTempRoot();
    const logs = [];
    try {
      const { spawn } = makeFakeSpawn(root, () => failure);
      const exitCode = runBuildWasm({
        root,
        baseEnv: {},
        homeDir: "/Users/user",
        spawn,
        stderr: (msg) => logs.push(msg),
      });

      assert.notEqual(exitCode, 0, `expected non-zero exit for ${JSON.stringify(failure)}`);
      assert.equal(existsSync(join(root, "wasm", "forma.wasm")), false);
      assert.ok(logs.length > 0, "expected error message on stderr");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  }
});

test("runBuildWasm warns and keeps unoptimized wasm/forma.wasm on ENOENT in local non-CI runs", () => {
  for (const baseEnv of [{}, { CI: "" }, { CI: "0" }, { CI: "false" }, { FORMA_REQUIRE_WASM_OPT: "0" }]) {
    const root = makeTempRoot();
    const logs = [];
    try {
      const { spawn } = makeFakeSpawn(root, () => ({
        status: null,
        error: Object.assign(new Error("spawnSync wasm-opt ENOENT"), { code: "ENOENT" }),
        signal: null,
      }));

      const exitCode = runBuildWasm({
        root,
        baseEnv,
        homeDir: "/Users/user",
        spawn,
        stderr: (msg) => logs.push(msg),
      });

      assert.equal(exitCode, 0, `expected local fallback for env ${JSON.stringify(baseEnv)}`);
      assert.deepEqual(readFileSync(join(root, "wasm", "forma.wasm")), RAW_WASM);
      assert.ok(
        logs.some((line) => /wasm-opt not found/i.test(line)),
        `expected warning on stderr, got: ${logs.join("\n")}`
      );
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  }
});

test("runBuildWasm fails hard on missing wasm-opt when CI is truthy or FORMA_REQUIRE_WASM_OPT=1", () => {
  for (const baseEnv of [
    { CI: "true" },
    { CI: "1" },
    { CI: "TRUE" },
    { FORMA_REQUIRE_WASM_OPT: "1" },
  ]) {
    const root = makeTempRoot();
    const logs = [];
    try {
      const { spawn } = makeFakeSpawn(root, () => ({
        status: null,
        error: Object.assign(new Error("spawnSync wasm-opt ENOENT"), { code: "ENOENT" }),
        signal: null,
      }));

      const exitCode = runBuildWasm({
        root,
        baseEnv,
        homeDir: "/Users/user",
        spawn,
        stderr: (msg) => logs.push(msg),
      });

      assert.notEqual(exitCode, 0, `expected failure for env ${JSON.stringify(baseEnv)}`);
      assert.equal(existsSync(join(root, "wasm", "forma.wasm")), false);
      assert.ok(
        logs.some((line) => /wasm-opt/i.test(line)),
        `expected error on stderr for env ${JSON.stringify(baseEnv)}`
      );
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  }
});

test("runBuildWasm fails without running wasm-opt when cargo build fails", () => {
  const root = makeTempRoot();
  const calls = [];
  try {
    const spawn = (cmd, args) => {
      calls.push(cmd);
      return { status: 101, error: null, signal: null };
    };
    const exitCode = runBuildWasm({
      root,
      baseEnv: {},
      homeDir: "/Users/user",
      spawn,
      stderr: () => {},
    });
    assert.equal(exitCode, 101);
    assert.deepEqual(calls, ["cargo"]);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
