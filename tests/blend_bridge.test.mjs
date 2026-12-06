import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import {
  buildBlenderPythonExpr,
  discoverWindowsBlenderBins,
  resolveBlenderCandidates,
  resolveWindowsProgramFiles,
} from "../bin/blend-bridge.mjs";

function withTempDir(fn) {
  const dir = mkdtempSync(join(tmpdir(), "forma-blend-bridge-test-"));
  try {
    return fn(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function createWindowsBlenderFixture(root, dirsWithExe) {
  const foundation = join(root, "Blender Foundation");
  mkdirSync(foundation, { recursive: true });
  for (const name of dirsWithExe) {
    const installDir = join(foundation, name);
    mkdirSync(installDir, { recursive: true });
    writeFileSync(join(installDir, "blender.exe"), "");
  }
  return foundation;
}

function splitFilepathLiterals(py) {
  const prefix =
    "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=";
  const middle = "); bpy.ops.wm.save_as_mainfile(filepath=";
  assert.ok(py.startsWith(prefix), `unexpected prefix: ${py}`);
  const rest = py.slice(prefix.length);
  const splitIdx = rest.indexOf(middle);
  assert.notEqual(splitIdx, -1, `missing save_as_mainfile call: ${py}`);
  const glbLiteral = rest.slice(0, splitIdx);
  const tail = rest.slice(splitIdx + middle.length);
  assert.ok(tail.endsWith(")"), `missing closing parenthesis: ${py}`);
  return [glbLiteral, tail.slice(0, -1)];
}

test("buildBlenderPythonExpr encodes Windows, quoted, spaced, and Unicode paths as JSON strings", () => {
  const tmpGlb = 'C:\\Users\\user\\temp (1)\\part "A".glb';
  const absOut = 'C:\\Users\\user\\模型\u00a0café\\my "quoted" output.blend';

  const py = buildBlenderPythonExpr(tmpGlb, absOut);
  assert.ok(!py.includes("\\u{"), `must not contain Rust-style Unicode escapes: ${py}`);

  const [glbLiteral, outLiteral] = splitFilepathLiterals(py);
  assert.equal(JSON.parse(glbLiteral), tmpGlb);
  assert.equal(JSON.parse(outLiteral), absOut);
});

test("resolveWindowsProgramFiles falls back to C:\\Program Files when unset or blank", () => {
  assert.equal(resolveWindowsProgramFiles({}), "C:\\Program Files");
  assert.equal(resolveWindowsProgramFiles({ ProgramFiles: "" }), "C:\\Program Files");
  assert.equal(resolveWindowsProgramFiles({ ProgramFiles: "   " }), "C:\\Program Files");
  assert.equal(resolveWindowsProgramFiles({ ProgramFiles: "  D:\\Programs  " }), "D:\\Programs");
  assert.equal(resolveWindowsProgramFiles({ PROGRAMFILES: "E:\\Apps" }), "E:\\Apps");
});

test("discoverWindowsBlenderBins scans Blender Foundation and sorts numeric versions descending", () => {
  withTempDir((tmp) => {
    const foundation = createWindowsBlenderFixture(tmp, [
      "blender 3.6",
      "Blender 4.2",
      "Blender 4.2 LTS",
      "Blender 4.2.1",
      "Blender 4.3",
      "Blender 4.10",
      "Blender 10.0",
      "Blender Daily",
      "Blender4.9",
      "OtherApp",
      "模型 9.9",
    ]);
    mkdirSync(join(foundation, "Blender 9.9"), { recursive: true });
    mkdirSync(join(foundation, "Blender 8.8", "blender.exe"), { recursive: true });
    writeFileSync(join(foundation, "Blender 7.0"), "");

    const found = discoverWindowsBlenderBins(tmp);
    const expected = [
      "Blender 10.0",
      "Blender 4.10",
      "Blender 4.3",
      "Blender 4.2.1",
      "Blender 4.2",
      "Blender 4.2 LTS",
      "blender 3.6",
      "Blender Daily",
    ].map((name) => join(foundation, name, "blender.exe"));

    assert.deepEqual(found, expected);
  });
});

test("discoverWindowsBlenderBins returns empty list when Blender Foundation is missing", () => {
  withTempDir((tmp) => {
    assert.deepEqual(discoverWindowsBlenderBins(tmp), []);
  });
});

test("resolveBlenderCandidates honors explicit BLENDER_BIN over PATH and OS locations", () => {
  withTempDir((tmp) => {
    createWindowsBlenderFixture(tmp, ["Blender 4.3", "Blender 10.0"]);

    for (const platform of ["darwin", "win32", "linux"]) {
      assert.deepEqual(
        resolveBlenderCandidates({
          envBin: "  /custom/path/blender  ",
          platform,
          programFiles: tmp,
        }),
        ["/custom/path/blender"]
      );
    }

    assert.deepEqual(
      resolveBlenderCandidates({ envBin: "   ", platform: "darwin" }),
      ["blender", "/Applications/Blender.app/Contents/MacOS/Blender"]
    );
  });
});

test("resolveBlenderCandidates appends platform standard locations after PATH blender", () => {
  withTempDir((tmp) => {
    const foundation = createWindowsBlenderFixture(tmp, ["Blender 4.2", "Blender 4.3", "Blender 10.0"]);

    assert.deepEqual(
      resolveBlenderCandidates({ envBin: "", platform: "darwin" }),
      ["blender", "/Applications/Blender.app/Contents/MacOS/Blender"]
    );

    assert.deepEqual(
      resolveBlenderCandidates({ envBin: "", platform: "linux", programFiles: tmp }),
      ["blender"]
    );

    assert.deepEqual(
      resolveBlenderCandidates({ envBin: "", platform: "win32", programFiles: tmp }),
      [
        "blender",
        join(foundation, "Blender 10.0", "blender.exe"),
        join(foundation, "Blender 4.3", "blender.exe"),
        join(foundation, "Blender 4.2", "blender.exe"),
      ]
    );

    assert.deepEqual(
      resolveBlenderCandidates({ envBin: "", platform: "win32", env: { ProgramFiles: tmp } }),
      [
        "blender",
        join(foundation, "Blender 10.0", "blender.exe"),
        join(foundation, "Blender 4.3", "blender.exe"),
        join(foundation, "Blender 4.2", "blender.exe"),
      ]
    );
  });

  withTempDir((empty) => {
    assert.deepEqual(
      resolveBlenderCandidates({ envBin: "", platform: "win32", programFiles: empty }),
      ["blender"]
    );
  });
});


