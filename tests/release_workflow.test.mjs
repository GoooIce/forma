import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, "..");
const WORKFLOW_PATH = join(ROOT, ".github", "workflows", "server-release.yml");
const RAW_YAML = readFileSync(WORKFLOW_PATH, "utf8");

/**
 * Minimal, strict YAML parser covering the GitHub Actions workflow subset:
 * block mappings/sequences, flow sequences/mappings, quoted/unquoted scalars,
 * comments, and literal/folded block scalars (|, |-, |+, >, >-, >+).
 */
function parseWorkflowYaml(source) {
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  let idx = 0;

  function countIndent(line) {
    let n = 0;
    while (n < line.length && line[n] === " ") n += 1;
    if (line[n] === "\t") {
      throw new SyntaxError(`Tabs are not allowed for indentation in YAML (line ${idx + 1})`);
    }
    return n;
  }

  function skipEmptyAndComments() {
    while (idx < lines.length) {
      const trimmed = lines[idx].trim();
      if (trimmed === "" || trimmed.startsWith("#")) {
        idx += 1;
      } else {
        break;
      }
    }
  }

  function stripInlineComment(raw) {
    let quote = null;
    for (let i = 0; i < raw.length; i += 1) {
      const ch = raw[i];
      if (quote === '"') {
        if (ch === "\\") {
          i += 1;
        } else if (ch === '"') {
          quote = null;
        }
      } else if (quote === "'") {
        if (ch === "'" && raw[i + 1] === "'") {
          i += 1;
        } else if (ch === "'") {
          quote = null;
        }
      } else {
        if (ch === '"' || ch === "'") {
          quote = ch;
        } else if (ch === "#" && (i === 0 || raw[i - 1] === " " || raw[i - 1] === "\t")) {
          return raw.slice(0, i).trimEnd();
        }
      }
    }
    return raw.trimEnd();
  }

  function splitFlowItems(inner) {
    const items = [];
    let cur = "";
    let depth = 0;
    let quote = null;
    for (let i = 0; i < inner.length; i += 1) {
      const ch = inner[i];
      if (quote === '"') {
        cur += ch;
        if (ch === "\\" && i + 1 < inner.length) {
          i += 1;
          cur += inner[i];
        } else if (ch === '"') {
          quote = null;
        }
      } else if (quote === "'") {
        cur += ch;
        if (ch === "'" && inner[i + 1] === "'") {
          i += 1;
          cur += inner[i];
        } else if (ch === "'") {
          quote = null;
        }
      } else {
        if (ch === '"' || ch === "'") {
          quote = ch;
          cur += ch;
        } else if (ch === "[" || ch === "{") {
          depth += 1;
          cur += ch;
        } else if (ch === "]" || ch === "}") {
          depth -= 1;
          cur += ch;
        } else if (ch === "," && depth === 0) {
          items.push(cur.trim());
          cur = "";
        } else {
          cur += ch;
        }
      }
    }
    if (cur.trim() !== "") items.push(cur.trim());
    return items;
  }

  function findColonIndex(text) {
    let quote = null;
    let depth = 0;
    for (let i = 0; i < text.length; i += 1) {
      const ch = text[i];
      if (quote === '"') {
        if (ch === "\\") i += 1;
        else if (ch === '"') quote = null;
      } else if (quote === "'") {
        if (ch === "'" && text[i + 1] === "'") i += 1;
        else if (ch === "'") quote = null;
      } else {
        if (ch === '"' || ch === "'") quote = ch;
        else if (ch === "[" || ch === "{") depth += 1;
        else if (ch === "]" || ch === "}") depth -= 1;
        else if (ch === ":" && depth === 0) {
          const next = text[i + 1];
          if (next === undefined || next === " " || next === "\t") {
            return i;
          }
        }
      }
    }
    return -1;
  }

  function parseScalar(rawValue) {
    const val = stripInlineComment(rawValue).trim();
    if (val === "" || val === "null" || val === "~") return null;
    if (val === "true") return true;
    if (val === "false") return false;
    if (/^-?\d+(\.\d+)?$/.test(val)) return Number(val);
    if (val.startsWith('"') && val.endsWith('"') && val.length >= 2) {
      return JSON.parse(val);
    }
    if (val.startsWith("'") && val.endsWith("'") && val.length >= 2) {
      return val.slice(1, -1).replace(/''/g, "'");
    }
    if (val.startsWith("[") && val.endsWith("]")) {
      const inner = val.slice(1, -1).trim();
      if (!inner) return [];
      return splitFlowItems(inner).map((item) => parseScalar(item));
    }
    if (val.startsWith("{") && val.endsWith("}")) {
      const inner = val.slice(1, -1).trim();
      const obj = {};
      if (!inner) return obj;
      for (const entry of splitFlowItems(inner)) {
        const colon = findColonIndex(entry);
        if (colon === -1) throw new SyntaxError(`Invalid flow mapping entry: ${entry}`);
        const key = String(parseScalar(entry.slice(0, colon)));
        obj[key] = parseScalar(entry.slice(colon + 1));
      }
      return obj;
    }
    return val;
  }

  function parseBlockScalar(parentIndent, header) {
    const folded = header.startsWith(">");
    const chomp = header.includes("-") ? "strip" : header.includes("+") ? "keep" : "clip";
    const collected = [];
    let blockIndent = null;

    while (idx < lines.length) {
      const line = lines[idx];
      if (line.trim() === "") {
        collected.push("");
        idx += 1;
        continue;
      }
      const indent = countIndent(line);
      if (indent <= parentIndent) break;
      if (blockIndent === null) blockIndent = indent;
      if (indent < blockIndent) break;
      collected.push(line.slice(blockIndent));
      idx += 1;
    }

    let trailingBlanks = 0;
    while (collected.length > 0 && collected[collected.length - 1] === "") {
      collected.pop();
      trailingBlanks += 1;
    }

    let text = folded ? collected.join(" ") : collected.join("\n");
    if (chomp === "keep") {
      text += "\n".repeat(trailingBlanks + (collected.length > 0 ? 1 : 0));
    } else if (chomp === "clip" && collected.length > 0) {
      text += "\n";
    }
    return text;
  }

  function parseNode(minIndent) {
    skipEmptyAndComments();
    if (idx >= lines.length) return null;
    const indent = countIndent(lines[idx]);
    if (indent < minIndent) return null;
    const content = lines[idx].slice(indent);
    if (content === "-" || content.startsWith("- ")) {
      return parseSequence(indent);
    }
    return parseMapping(indent);
  }

  function parseSequence(seqIndent) {
    const arr = [];
    while (idx < lines.length) {
      skipEmptyAndComments();
      if (idx >= lines.length) break;
      const indent = countIndent(lines[idx]);
      if (indent !== seqIndent) break;
      const content = lines[idx].slice(indent);
      if (!(content === "-" || content.startsWith("- "))) break;

      const rest = content.slice(1).trimStart();
      const itemIndent = indent + (content.length - rest.length);
      idx += 1;

      if (rest === "" || rest.startsWith("#")) {
        arr.push(parseNode(seqIndent + 1));
        continue;
      }

      if (/^[|>][+-]?$/.test(stripInlineComment(rest).trim())) {
        arr.push(parseBlockScalar(seqIndent, stripInlineComment(rest).trim()));
        continue;
      }

      const colon = findColonIndex(rest);
      if (colon !== -1) {
        const obj = {};
        const key = String(parseScalar(rest.slice(0, colon)));
        const valPart = rest.slice(colon + 1).trim();
        obj[key] = parseKeyValue(valPart, itemIndent);
        parseMappingInto(obj, itemIndent);
        arr.push(obj);
      } else {
        arr.push(parseScalar(rest));
      }
    }
    return arr;
  }

  function parseKeyValue(valPart, keyIndent) {
    const cleaned = stripInlineComment(valPart).trim();
    if (cleaned === "") {
      skipEmptyAndComments();
      if (idx >= lines.length) return null;
      const nextIndent = countIndent(lines[idx]);
      if (nextIndent > keyIndent) {
        return parseNode(nextIndent);
      }
      if (nextIndent === keyIndent && lines[idx].slice(nextIndent).startsWith("- ")) {
        return parseSequence(nextIndent);
      }
      return null;
    }
    if (/^[|>][+-]?$/.test(cleaned)) {
      return parseBlockScalar(keyIndent, cleaned);
    }
    return parseScalar(cleaned);
  }

  function parseMappingInto(obj, mapIndent) {
    while (idx < lines.length) {
      skipEmptyAndComments();
      if (idx >= lines.length) break;
      const indent = countIndent(lines[idx]);
      if (indent !== mapIndent) break;
      const content = lines[idx].slice(indent);
      if (content === "-" || content.startsWith("- ")) break;
      const colon = findColonIndex(content);
      if (colon === -1) {
        throw new SyntaxError(`Expected mapping entry at line ${idx + 1}: ${lines[idx]}`);
      }
      const key = String(parseScalar(content.slice(0, colon)));
      const valPart = content.slice(colon + 1).trim();
      idx += 1;
      obj[key] = parseKeyValue(valPart, mapIndent);
    }
  }

  function parseMapping(mapIndent) {
    const obj = {};
    parseMappingInto(obj, mapIndent);
    return obj;
  }

  const root = parseNode(0);
  skipEmptyAndComments();
  assert.equal(idx, lines.length, `Unparsed trailing YAML at line ${idx + 1}: ${lines[idx]}`);
  return root;
}

const workflow = parseWorkflowYaml(RAW_YAML);

function stepRunsText(job) {
  return (job?.steps ?? [])
    .map((s) => (typeof s?.run === "string" ? s.run : ""))
    .join("\n");
}

function stepEnvsText(job) {
  return (job?.steps ?? [])
    .map((s) => JSON.stringify(s?.env ?? {}))
    .join("\n");
}

function allJobs() {
  return Object.entries(workflow.jobs ?? {});
}

test("server-release.yml parses cleanly as valid YAML (including Ruby Psych when installed)", () => {
  assert.equal(typeof workflow, "object");
  assert.ok(workflow.jobs && typeof workflow.jobs === "object");

  try {
    execFileSync("ruby", ["-ryaml", "-e", "YAML.safe_load(File.read(ARGV[0]))", WORKFLOW_PATH], {
      stdio: "pipe",
    });
  } catch (err) {
    if (err.code !== "ENOENT") {
      throw new Error(`Ruby YAML.safe_load failed: ${err.stderr?.toString() || err.message}`);
    }
  }
});

test("preserves release triggers: release published, server-v* tags, and workflow_dispatch", () => {
  assert.deepEqual(workflow.on?.release?.types, ["published"]);
  assert.deepEqual(workflow.on?.push?.tags, ["server-v*"]);
  assert.ok(
    Object.prototype.hasOwnProperty.call(workflow.on ?? {}, "workflow_dispatch"),
    "workflow_dispatch trigger must be preserved"
  );
});

test("implements exact ADR-0001 target matrix across Linux musl, macOS Apple Silicon only, and Windows x64 static CRT only", () => {
  const jobs = workflow.jobs;

  // Reject excluded platforms anywhere in the workflow
  assert.ok(
    !RAW_YAML.includes("x86_64-apple-darwin"),
    "ADR-0001 explicitly excludes Intel macOS (x86_64-apple-darwin)"
  );
  assert.ok(
    !RAW_YAML.includes("aarch64-pc-windows-msvc"),
    "ADR-0001 explicitly excludes Windows on ARM (aarch64-pc-windows-msvc)"
  );

  // Linux musl matrix (x86_64 + aarch64)
  const linuxJob = jobs["build-linux"];
  assert.ok(linuxJob, "expected build-linux job");
  assert.equal(linuxJob["runs-on"], "ubuntu-latest");
  const linuxTargets = (linuxJob.strategy?.matrix?.include ?? []).map((entry) => entry.target);
  assert.deepEqual(
    linuxTargets,
    ["x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"],
    "build-linux must build both x86_64 and aarch64 musl targets"
  );

  // macOS Apple Silicon only (aarch64-apple-darwin)
  const macosJob = jobs["build-macos"];
  assert.ok(macosJob, "expected build-macos job");
  assert.equal(macosJob["runs-on"], "macos-latest");
  const macosText = JSON.stringify(macosJob);
  assert.ok(macosText.includes("aarch64-apple-darwin"), "build-macos must target aarch64-apple-darwin");
  assert.ok(
    !stepEnvsText(macosJob).includes("+crt-static") && !stepRunsText(macosJob).includes("+crt-static"),
    "build-macos must not pass +crt-static"
  );

  // Windows x64 only (x86_64-pc-windows-msvc) with static MSVC CRT
  const windowsJob = jobs["build-windows"];
  assert.ok(windowsJob, "expected build-windows job");
  assert.equal(windowsJob["runs-on"], "windows-latest");
  const windowsText = JSON.stringify(windowsJob);
  assert.ok(
    windowsText.includes("x86_64-pc-windows-msvc"),
    "build-windows must target x86_64-pc-windows-msvc"
  );
  assert.ok(
    stepEnvsText(windowsJob).includes("-C target-feature=+crt-static") ||
      stepRunsText(windowsJob).includes("-C target-feature=+crt-static"),
    "build-windows must compile with -C target-feature=+crt-static"
  );

  // Every build job uses static-release profile, --locked, path-prefix remapping, and all 4 crates
  for (const [name, job] of [
    ["build-linux", linuxJob],
    ["build-macos", macosJob],
    ["build-windows", windowsJob],
  ]) {
    const runs = stepRunsText(job);
    const envsAndRuns = `${stepEnvsText(job)}\n${runs}`;
    assert.ok(runs.includes("--locked"), `${name} must pass --locked to cargo build`);
    assert.ok(
      runs.includes("--profile static-release"),
      `${name} must use --profile static-release`
    );
    assert.ok(
      envsAndRuns.includes("--remap-path-prefix="),
      `${name} must set --remap-path-prefix`
    );
    for (const pkg of ["forma-cli", "forma-mcp", "forma-print", "forma-server"]) {
      assert.ok(runs.includes(`-p ${pkg}`), `${name} must build -p ${pkg}`);
    }
  }
});

test("packages exact ADR-0001 archive layout across Linux, macOS Desktop Core Bundle, and Windows Desktop Core Bundle", () => {
  const jobs = workflow.jobs;

  // Offline Sandbox Kit must remain Linux-only
  assert.ok(!RAW_YAML.includes("forma-sandbox-macos"), "Offline Sandbox Kit must remain Linux-only");
  assert.ok(!RAW_YAML.includes("forma-sandbox-windows"), "Offline Sandbox Kit must remain Linux-only");

  // Linux: 5 archives per arch (2 backwards-compat tarballs + 2 new tarballs + Linux-only sandbox zip)
  const linuxRuns = stepRunsText(jobs["build-linux"]);
  const linuxUpload = (jobs["build-linux"].steps ?? []).find(
    (s) => s.uses === "actions/upload-artifact@v4"
  );
  assert.ok(linuxUpload, "build-linux must upload artifacts via actions/upload-artifact@v4");
  const linuxUploadPaths = String(linuxUpload.with?.path ?? "");
  for (const archive of [
    "forma-linux-${{ matrix.arch }}-musl.tar.gz",
    "forma-mcp-linux-${{ matrix.arch }}-musl.tar.gz",
    "forma-print-linux-${{ matrix.arch }}-musl.tar.gz",
    "forma-server-linux-${{ matrix.arch }}-musl.tar.gz",
    "forma-sandbox-linux-${{ matrix.arch }}.zip",
  ]) {
    assert.ok(linuxRuns.includes(archive), `build-linux must create ${archive}`);
    assert.ok(linuxUploadPaths.includes(archive), `build-linux must upload ${archive}`);
  }
  assert.match(
    linuxRuns,
    /tar\s+-czf\s+"forma-linux-\$\{\{\s*matrix\.arch\s*\}\}-musl\.tar\.gz"\s+-C\s+"\$out"\s+forma\b/
  );
  assert.match(
    linuxRuns,
    /tar\s+-czf\s+"forma-mcp-linux-\$\{\{\s*matrix\.arch\s*\}\}-musl\.tar\.gz"\s+-C\s+"\$out"\s+forma-mcp\b/
  );
  assert.match(
    linuxRuns,
    /tar\s+-czf\s+"forma-print-linux-\$\{\{\s*matrix\.arch\s*\}\}-musl\.tar\.gz"\s+-C\s+"\$out"\s+forma-print\b/
  );
  assert.match(
    linuxRuns,
    /tar\s+-czf\s+"forma-server-linux-\$\{\{\s*matrix\.arch\s*\}\}-musl\.tar\.gz"\s+-C\s+"\$out"\s+forma-server\b/
  );
  assert.ok(
    linuxRuns.includes("sandbox/forma.py") && linuxRuns.includes("SKILL.md"),
    "Linux Offline Sandbox Kit must include forma, sandbox/forma.py, and SKILL.md"
  );

  // macOS: Desktop Core Bundle (forma + forma-mcp) + independent Optional Addon archives
  const macosRuns = stepRunsText(jobs["build-macos"]);
  const macosUpload = (jobs["build-macos"].steps ?? []).find(
    (s) => s.uses === "actions/upload-artifact@v4"
  );
  assert.ok(macosUpload, "build-macos must upload artifacts via actions/upload-artifact@v4");
  const macosUploadPaths = String(macosUpload.with?.path ?? "");
  for (const archive of [
    "forma-macos-arm64.tar.gz",
    "forma-print-macos-arm64.tar.gz",
    "forma-server-macos-arm64.tar.gz",
  ]) {
    assert.ok(macosRuns.includes(archive), `build-macos must create ${archive}`);
    assert.ok(macosUploadPaths.includes(archive), `build-macos must upload ${archive}`);
  }
  assert.match(
    macosRuns,
    /tar\s+-czf\s+"forma-macos-arm64\.tar\.gz"\s+-C\s+"\$out"\s+forma\s+forma-mcp\b/,
    "macOS Desktop Core Bundle must package flat forma + forma-mcp at archive root"
  );
  assert.match(
    macosRuns,
    /tar\s+-czf\s+"forma-print-macos-arm64\.tar\.gz"\s+-C\s+"\$out"\s+forma-print\b/
  );
  assert.match(
    macosRuns,
    /tar\s+-czf\s+"forma-server-macos-arm64\.tar\.gz"\s+-C\s+"\$out"\s+forma-server\b/
  );

  // Windows: Desktop Core Bundle (forma.exe + forma-mcp.exe) + independent Optional Addon zips
  const windowsRuns = stepRunsText(jobs["build-windows"]);
  const windowsUpload = (jobs["build-windows"].steps ?? []).find(
    (s) => s.uses === "actions/upload-artifact@v4"
  );
  assert.ok(windowsUpload, "build-windows must upload artifacts via actions/upload-artifact@v4");
  const windowsUploadPaths = String(windowsUpload.with?.path ?? "");
  for (const archive of [
    "forma-windows-x86_64.zip",
    "forma-print-windows-x86_64.zip",
    "forma-server-windows-x86_64.zip",
  ]) {
    assert.ok(windowsRuns.includes(archive), `build-windows must create ${archive}`);
    assert.ok(windowsUploadPaths.includes(archive), `build-windows must upload ${archive}`);
  }
  assert.match(
    windowsRuns,
    /Compress-Archive[^\n]*forma\.exe[^\n]*forma-mcp\.exe[^\n]*forma-windows-x86_64\.zip/,
    "Windows Desktop Core Bundle must package flat forma.exe + forma-mcp.exe"
  );
  assert.match(
    windowsRuns,
    /Compress-Archive[^\n]*forma-print\.exe[^\n]*forma-print-windows-x86_64\.zip/
  );
  assert.match(
    windowsRuns,
    /Compress-Archive[^\n]*forma-server\.exe[^\n]*forma-server-windows-x86_64\.zip/
  );
});

test("runs pre-upload linkage/architecture checks and extracted-archive smoke tests on Linux, macOS, and Windows", () => {
  function findSmokeBeforeUpload(jobName, smokePredicate) {
    const steps = workflow.jobs[jobName]?.steps ?? [];
    const smokeIdx = steps.findIndex(smokePredicate);
    const uploadIdx = steps.findIndex((s) => s.uses === "actions/upload-artifact@v4");
    assert.ok(smokeIdx !== -1, `${jobName} must include a pre-upload smoke verification step`);
    assert.ok(uploadIdx !== -1, `${jobName} must include an upload-artifact step`);
    assert.ok(
      smokeIdx < uploadIdx,
      `${jobName} smoke verification step (index ${smokeIdx}) must run before upload-artifact (index ${uploadIdx})`
    );
    return steps[smokeIdx];
  }

  function assertCommonBinarySmokes(runText, jobName) {
    assert.ok(runText.includes("eval --strict"), `${jobName} smoke must run forma eval --strict`);
    assert.ok(
      runText.includes("--out") && runText.includes("--render"),
      `${jobName} smoke must exercise export (--out) and render (--render)`
    );
    assert.ok(
      runText.includes("initialize") && runText.includes("tools/list"),
      `${jobName} smoke must probe forma-mcp stdio initialize + tools/list`
    );
    assert.ok(
      runText.includes("forma-print") && runText.includes("profiles --json"),
      `${jobName} smoke must run forma-print --version and profiles --json`
    );
    assert.ok(
      runText.includes("forma-server") && runText.includes("--version"),
      `${jobName} smoke must run forma-server --version`
    );
  }

  // Linux x86_64: ldd static check + extracted archives + Offline Sandbox Kit Python smoke
  const linuxSmoke = findSmokeBeforeUpload(
    "build-linux",
    (s) => typeof s.run === "string" && s.run.includes("ldd")
  );
  assert.equal(linuxSmoke.if, "matrix.arch == 'x86_64'");
  assert.ok(linuxSmoke.run.includes("tar -xzf"), "Linux smoke must extract packaged tarballs");
  assert.ok(linuxSmoke.run.includes("ldd"), "Linux smoke must verify static linkage with ldd");
  for (const bin of ["forma", "forma-mcp", "forma-print", "forma-server"]) {
    assert.ok(linuxSmoke.run.includes(bin), `Linux smoke must verify ${bin}`);
  }
  assert.ok(
    linuxSmoke.run.includes("forma-sandbox-linux-x86_64.zip") &&
      linuxSmoke.run.includes("import forma"),
    "Linux smoke must verify the Offline Sandbox Kit zip via Python"
  );
  assertCommonBinarySmokes(linuxSmoke.run, "build-linux");

  // macOS arm64: file arm64 + otool -L + codesign + extracted archives
  const macosSmoke = findSmokeBeforeUpload(
    "build-macos",
    (s) => typeof s.run === "string" && s.run.includes("otool -L")
  );
  assert.ok(macosSmoke.run.includes("tar -xzf"), "macOS smoke must extract packaged tarballs");
  assert.ok(macosSmoke.run.includes("file ") && macosSmoke.run.includes("arm64"), "macOS smoke must check arm64 Mach-O via file");
  assert.ok(macosSmoke.run.includes("otool -L"), "macOS smoke must inspect linked dylibs via otool -L");
  assert.ok(macosSmoke.run.includes("codesign"), "macOS smoke must verify ad-hoc signature via codesign");
  assert.ok(
    macosSmoke.run.includes("forma-macos-arm64.tar.gz") &&
      macosSmoke.run.includes("forma-print-macos-arm64.tar.gz") &&
      macosSmoke.run.includes("forma-server-macos-arm64.tar.gz"),
    "macOS smoke must extract all three macOS archives"
  );
  assertCommonBinarySmokes(macosSmoke.run, "build-macos");

  // Windows x64: Expand-Archive + PE import/dumpbin check rejecting VCRUNTIME140.dll & MSVCP140.dll + all 4 exes
  const windowsSmoke = findSmokeBeforeUpload(
    "build-windows",
    (s) => typeof s.run === "string" && s.run.includes("VCRUNTIME140.dll")
  );
  assert.ok(windowsSmoke.run.includes("Expand-Archive"), "Windows smoke must extract packaged zip archives");
  assert.ok(
    windowsSmoke.run.includes("forma-windows-x86_64.zip") &&
      windowsSmoke.run.includes("forma-print-windows-x86_64.zip") &&
      windowsSmoke.run.includes("forma-server-windows-x86_64.zip"),
    "Windows smoke must extract all three Windows zip archives"
  );
  assert.ok(
    windowsSmoke.run.includes("VCRUNTIME140.dll") && windowsSmoke.run.includes("MSVCP140.dll"),
    "Windows smoke must explicitly assert absence of VCRUNTIME140.dll and MSVCP140.dll imports"
  );
  assert.ok(
    windowsSmoke.run.includes("0x8664") || /dumpbin/i.test(windowsSmoke.run),
    "Windows smoke must inspect PE imports/headers (PE parser or dumpbin)"
  );
  assertCommonBinarySmokes(windowsSmoke.run, "build-windows");
});

test("aggregates all 16 archives in a single publish-release job, generates & verifies sorted SHA256SUMS.txt, and publishes atomically", () => {
  const EXPECTED_ARCHIVES = [
    "forma-linux-aarch64-musl.tar.gz",
    "forma-linux-x86_64-musl.tar.gz",
    "forma-macos-arm64.tar.gz",
    "forma-mcp-linux-aarch64-musl.tar.gz",
    "forma-mcp-linux-x86_64-musl.tar.gz",
    "forma-print-linux-aarch64-musl.tar.gz",
    "forma-print-linux-x86_64-musl.tar.gz",
    "forma-print-macos-arm64.tar.gz",
    "forma-print-windows-x86_64.zip",
    "forma-sandbox-linux-aarch64.zip",
    "forma-sandbox-linux-x86_64.zip",
    "forma-server-linux-aarch64-musl.tar.gz",
    "forma-server-linux-x86_64-musl.tar.gz",
    "forma-server-macos-arm64.tar.gz",
    "forma-server-windows-x86_64.zip",
    "forma-windows-x86_64.zip",
  ];
  assert.deepEqual(
    [...EXPECTED_ARCHIVES],
    [...EXPECTED_ARCHIVES].sort(),
    "expected archive list must itself be strictly sorted"
  );

  // Only publish-release may call softprops/action-gh-release
  const releaseCallers = allJobs().filter(([, job]) =>
    (job.steps ?? []).some((s) => typeof s.uses === "string" && s.uses.startsWith("softprops/action-gh-release"))
  );
  assert.equal(releaseCallers.length, 1, "exactly one aggregation job may call softprops/action-gh-release");
  assert.equal(releaseCallers[0][0], "publish-release");

  const pub = workflow.jobs["publish-release"];
  assert.ok(pub, "expected publish-release aggregation job");
  assert.equal(pub["runs-on"], "ubuntu-latest");
  assert.deepEqual(
    [...(pub.needs ?? [])].sort(),
    ["build-linux", "build-macos", "build-windows"],
    "publish-release must depend on all three build jobs"
  );
  assert.equal(pub.permissions?.contents, "write", "publish-release must declare contents: write");

  // Build jobs should not require contents: write
  for (const buildJob of ["build-linux", "build-macos", "build-windows"]) {
    assert.notEqual(
      workflow.jobs[buildJob]?.permissions?.contents,
      "write",
      `${buildJob} does not publish releases directly and should not require contents: write`
    );
  }

  const steps = pub.steps ?? [];
  const dlIdx = steps.findIndex((s) => s.uses === "actions/download-artifact@v4");
  const sumIdx = steps.findIndex((s) => typeof s.run === "string" && s.run.includes("SHA256SUMS.txt"));
  const bundleUploadIdx = steps.findIndex((s) => s.uses === "actions/upload-artifact@v4");
  const ghReleaseIdx = steps.findIndex((s) => s.uses === "softprops/action-gh-release@v2");

  assert.ok(dlIdx !== -1, "publish-release must download platform artifacts via actions/download-artifact@v4");
  assert.ok(sumIdx !== -1, "publish-release must generate and verify SHA256SUMS.txt");
  assert.ok(bundleUploadIdx !== -1, "publish-release must upload combined workflow artifact bundle");
  assert.ok(ghReleaseIdx !== -1, "publish-release must publish via softprops/action-gh-release@v2");
  assert.ok(dlIdx < sumIdx && sumIdx < bundleUploadIdx && sumIdx < ghReleaseIdx);

  const dlStep = steps[dlIdx];
  assert.equal(dlStep.with?.path, "dist");
  assert.equal(dlStep.with?.["merge-multiple"], true);
  assert.equal(dlStep.with?.pattern, "release-*");

  const sumRun = steps[sumIdx].run;
  assert.ok(sumRun.includes("sha256sum") && sumRun.includes("> SHA256SUMS.txt"));
  assert.ok(sumRun.includes("sha256sum -c SHA256SUMS.txt"));

  // Verify every single expected archive is enumerated in sorted order in publish-release
  let lastPos = -1;
  for (const archive of EXPECTED_ARCHIVES) {
    const pos = sumRun.indexOf(archive);
    assert.ok(pos !== -1, `publish-release checksum verification must cover ${archive}`);
    assert.ok(
      pos > lastPos,
      `publish-release archive list must stay in sorted order (out of order: ${archive})`
    );
    lastPos = pos;
  }

  const relStep = steps[ghReleaseIdx];
  assert.equal(
    relStep.if,
    "github.event_name == 'release' || startsWith(github.ref, 'refs/tags/server-v')"
  );
  assert.equal(relStep.with?.files, "dist/*");
});
