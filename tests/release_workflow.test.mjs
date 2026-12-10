import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseWorkflowYaml } from "./lib/workflow_yaml.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, "..");
const WORKFLOW_PATH = join(ROOT, ".github", "workflows", "server-release.yml");
const RAW_YAML = readFileSync(WORKFLOW_PATH, "utf8");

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

  // Reject excluded platforms and internal library crate forma-cae anywhere in the workflow
  assert.ok(
    !RAW_YAML.includes("x86_64-apple-darwin"),
    "ADR-0001 explicitly excludes Intel macOS (x86_64-apple-darwin)"
  );
  assert.ok(
    !RAW_YAML.includes("aarch64-pc-windows-msvc"),
    "ADR-0001 explicitly excludes Windows on ARM (aarch64-pc-windows-msvc)"
  );
  assert.ok(
    !RAW_YAML.includes("forma-cae"),
    "ADR-0001 explicitly emits no standalone build target or binary archive for internal library crate forma-cae"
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

  // Windows x64 only (x86_64-pc-windows-msvc) with static MSVC CRT via CARGO_ENCODED_RUSTFLAGS
  const windowsJob = jobs["build-windows"];
  assert.ok(windowsJob, "expected build-windows job");
  assert.equal(windowsJob["runs-on"], "windows-latest");
  const windowsText = JSON.stringify(windowsJob);
  assert.ok(
    windowsText.includes("x86_64-pc-windows-msvc"),
    "build-windows must target x86_64-pc-windows-msvc"
  );
  const windowsBuildStep = (windowsJob.steps ?? []).find(
    (s) => typeof s.run === "string" && s.run.includes("cargo build")
  );
  assert.ok(windowsBuildStep, "build-windows must contain a cargo build step");
  assert.ok(
    windowsBuildStep.run.includes("$PSNativeCommandUseErrorActionPreference = $true"),
    "build-windows cargo build step must enable $PSNativeCommandUseErrorActionPreference = $true"
  );
  assert.ok(
    windowsBuildStep.run.includes("CARGO_ENCODED_RUSTFLAGS") &&
      windowsBuildStep.run.includes("target-feature=+crt-static") &&
      (/0x1f/i.test(windowsBuildStep.run) || windowsBuildStep.run.includes("`u{1f}")),
    "build-windows cargo build step must set CARGO_ENCODED_RUSTFLAGS joined with U+001F including +crt-static"
  );
  assert.ok(
    !Object.prototype.hasOwnProperty.call(windowsBuildStep.env ?? {}, "RUSTFLAGS") &&
      !/\$env:RUSTFLAGS\s*=/.test(windowsBuildStep.run),
    "build-windows cargo build step must not rely on space-delimited RUSTFLAGS"
  );

  // Every build job uses static-release profile, --locked, path-prefix remapping, and all 6 binary crates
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
    for (const pkg of [
      "forma-cli",
      "forma-mcp",
      "forma-print",
      "forma-server",
      "forma-cfd",
      "forma-fea",
    ]) {
      assert.ok(runs.includes(`-p ${pkg}`), `${name} must build -p ${pkg}`);
    }
  }
});

test("packages exact ADR-0001 archive layout across Linux, macOS Desktop Core Bundle, and Windows Desktop Core Bundle", () => {
  const jobs = workflow.jobs;

  // Offline Sandbox Kit must remain Linux-only
  assert.ok(!RAW_YAML.includes("forma-sandbox-macos"), "Offline Sandbox Kit must remain Linux-only");
  assert.ok(!RAW_YAML.includes("forma-sandbox-windows"), "Offline Sandbox Kit must remain Linux-only");

  // Linux: 7 archives per arch (2 core tarballs + 4 addon tarballs + Linux-only sandbox zip)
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
    "forma-cfd-linux-${{ matrix.arch }}-musl.tar.gz",
    "forma-fea-linux-${{ matrix.arch }}-musl.tar.gz",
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
  assert.match(
    linuxRuns,
    /tar\s+-czf\s+"forma-cfd-linux-\$\{\{\s*matrix\.arch\s*\}\}-musl\.tar\.gz"\s+-C\s+"\$out"\s+forma-cfd\b/
  );
  assert.match(
    linuxRuns,
    /tar\s+-czf\s+"forma-fea-linux-\$\{\{\s*matrix\.arch\s*\}\}-musl\.tar\.gz"\s+-C\s+"\$out"\s+forma-fea\b/
  );
  assert.match(
    linuxRuns,
    /tar\s+-tzf\s+"forma-cfd-linux-\$\{\{\s*matrix\.arch\s*\}\}-musl\.tar\.gz"[^\n]*printf 'forma-cfd\\n'/
  );
  assert.match(
    linuxRuns,
    /tar\s+-tzf\s+"forma-fea-linux-\$\{\{\s*matrix\.arch\s*\}\}-musl\.tar\.gz"[^\n]*printf 'forma-fea\\n'/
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
    "forma-cfd-macos-arm64.tar.gz",
    "forma-fea-macos-arm64.tar.gz",
  ]) {
    assert.ok(macosRuns.includes(archive), `build-macos must create ${archive}`);
    assert.ok(macosUploadPaths.includes(archive), `build-macos must upload ${archive}`);
  }
  assert.match(
    macosRuns,
    /tar\s+-czf\s+"forma-macos-arm64\.tar\.gz"\s+-C\s+"\$out"\s+forma\s+forma-mcp\s*$/m,
    "macOS Desktop Core Bundle must package flat forma + forma-mcp only at archive root"
  );
  assert.match(
    macosRuns,
    /tar\s+-czf\s+"forma-print-macos-arm64\.tar\.gz"\s+-C\s+"\$out"\s+forma-print\b/
  );
  assert.match(
    macosRuns,
    /tar\s+-czf\s+"forma-server-macos-arm64\.tar\.gz"\s+-C\s+"\$out"\s+forma-server\b/
  );
  assert.match(
    macosRuns,
    /tar\s+-czf\s+"forma-cfd-macos-arm64\.tar\.gz"\s+-C\s+"\$out"\s+forma-cfd\b/
  );
  assert.match(
    macosRuns,
    /tar\s+-czf\s+"forma-fea-macos-arm64\.tar\.gz"\s+-C\s+"\$out"\s+forma-fea\b/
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
    "forma-cfd-windows-x86_64.zip",
    "forma-fea-windows-x86_64.zip",
  ]) {
    assert.ok(windowsRuns.includes(archive), `build-windows must create ${archive}`);
    assert.ok(windowsUploadPaths.includes(archive), `build-windows must upload ${archive}`);
  }
  assert.match(
    windowsRuns,
    /Compress-Archive\s+-Path\s+"\$out\/forma\.exe",\s*"\$out\/forma-mcp\.exe"\s+-DestinationPath\s+"forma-windows-x86_64\.zip"/,
    "Windows Desktop Core Bundle must package flat forma.exe + forma-mcp.exe only"
  );
  assert.match(
    windowsRuns,
    /Compress-Archive[^\n]*forma-print\.exe[^\n]*forma-print-windows-x86_64\.zip/
  );
  assert.match(
    windowsRuns,
    /Compress-Archive[^\n]*forma-server\.exe[^\n]*forma-server-windows-x86_64\.zip/
  );
  assert.match(
    windowsRuns,
    /Compress-Archive[^\n]*forma-cfd\.exe[^\n]*forma-cfd-windows-x86_64\.zip/
  );
  assert.match(
    windowsRuns,
    /Compress-Archive[^\n]*forma-fea\.exe[^\n]*forma-fea-windows-x86_64\.zip/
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

  const verifyScript = join(ROOT, "scripts", "verify_release_archives.py");
  assert.ok(existsSync(verifyScript), "shared smoke verifier scripts/verify_release_archives.py must exist");

  function assertSharedVerifierInvoked(runText, jobName) {
    assert.ok(
      runText.includes("scripts/verify_release_archives.py"),
      `${jobName} smoke step must invoke shared scripts/verify_release_archives.py`
    );
    assert.ok(
      runText.includes("--bin-dir"),
      `${jobName} smoke step must pass --bin-dir to scripts/verify_release_archives.py`
    );
  }

  // Linux x86_64: ldd static check + extracted archives + shared smoke verifier with Offline Sandbox Kit
  const linuxSmoke = findSmokeBeforeUpload(
    "build-linux",
    (s) => typeof s.run === "string" && s.run.includes("ldd")
  );
  assert.equal(linuxSmoke.if, "matrix.arch == 'x86_64'");
  assert.ok(linuxSmoke.run.includes("tar -xzf"), "Linux smoke must extract packaged tarballs");
  assert.ok(linuxSmoke.run.includes("ldd"), "Linux smoke must verify static linkage with ldd");
  for (const archive of [
    "forma-linux-x86_64-musl.tar.gz",
    "forma-mcp-linux-x86_64-musl.tar.gz",
    "forma-print-linux-x86_64-musl.tar.gz",
    "forma-server-linux-x86_64-musl.tar.gz",
    "forma-cfd-linux-x86_64-musl.tar.gz",
    "forma-fea-linux-x86_64-musl.tar.gz",
  ]) {
    assert.ok(linuxSmoke.run.includes(archive), `Linux smoke must extract ${archive}`);
  }
  for (const bin of [
    "forma",
    "forma-mcp",
    "forma-print",
    "forma-server",
    "forma-cfd",
    "forma-fea",
  ]) {
    assert.ok(linuxSmoke.run.includes(bin), `Linux smoke must verify ${bin}`);
  }
  assert.ok(
    linuxSmoke.run.includes("--sandbox-zip") &&
      linuxSmoke.run.includes("forma-sandbox-linux-x86_64.zip"),
    "Linux smoke must verify the Offline Sandbox Kit zip via --sandbox-zip"
  );
  assertSharedVerifierInvoked(linuxSmoke.run, "build-linux");

  // macOS arm64: file arm64 + otool -L + codesign + extracted archives + shared smoke verifier
  const macosSmoke = findSmokeBeforeUpload(
    "build-macos",
    (s) => typeof s.run === "string" && s.run.includes("otool -L")
  );
  assert.ok(macosSmoke.run.includes("tar -xzf"), "macOS smoke must extract packaged tarballs");
  assert.ok(macosSmoke.run.includes("file ") && macosSmoke.run.includes("arm64"), "macOS smoke must check arm64 Mach-O via file");
  assert.ok(macosSmoke.run.includes("otool -L"), "macOS smoke must inspect linked dylibs via otool -L");
  assert.ok(macosSmoke.run.includes("codesign"), "macOS smoke must verify ad-hoc signature via codesign");
  for (const archive of [
    "forma-macos-arm64.tar.gz",
    "forma-print-macos-arm64.tar.gz",
    "forma-server-macos-arm64.tar.gz",
    "forma-cfd-macos-arm64.tar.gz",
    "forma-fea-macos-arm64.tar.gz",
  ]) {
    assert.ok(macosSmoke.run.includes(archive), `macOS smoke must check and extract ${archive}`);
  }
  assert.match(
    macosSmoke.run,
    /tar\s+-tzf\s+forma-cfd-macos-arm64\.tar\.gz[^\n]*printf 'forma-cfd\\n'/
  );
  assert.match(
    macosSmoke.run,
    /tar\s+-tzf\s+forma-fea-macos-arm64\.tar\.gz[^\n]*printf 'forma-fea\\n'/
  );
  for (const bin of [
    "forma",
    "forma-mcp",
    "forma-print",
    "forma-server",
    "forma-cfd",
    "forma-fea",
  ]) {
    assert.ok(macosSmoke.run.includes(bin), `macOS smoke must verify ${bin}`);
  }
  assertSharedVerifierInvoked(macosSmoke.run, "build-macos");

  // Windows x64: Expand-Archive + PE import check rejecting VCRUNTIME140.dll & MSVCP140.dll + shared smoke verifier
  const windowsSmoke = findSmokeBeforeUpload(
    "build-windows",
    (s) => typeof s.run === "string" && s.run.includes("VCRUNTIME140.dll")
  );
  assert.ok(windowsSmoke.run.includes("Expand-Archive"), "Windows smoke must extract packaged zip archives");
  for (const archive of [
    "forma-windows-x86_64.zip",
    "forma-print-windows-x86_64.zip",
    "forma-server-windows-x86_64.zip",
    "forma-cfd-windows-x86_64.zip",
    "forma-fea-windows-x86_64.zip",
  ]) {
    assert.ok(windowsSmoke.run.includes(archive), `Windows smoke must check and extract ${archive}`);
  }
  assert.match(
    windowsSmoke.run,
    /Assert-ZipEntries\s+"forma-cfd-windows-x86_64\.zip"\s+@\("forma-cfd\.exe"\)/
  );
  assert.match(
    windowsSmoke.run,
    /Assert-ZipEntries\s+"forma-fea-windows-x86_64\.zip"\s+@\("forma-fea\.exe"\)/
  );
  for (const exe of [
    "forma.exe",
    "forma-mcp.exe",
    "forma-print.exe",
    "forma-server.exe",
    "forma-cfd.exe",
    "forma-fea.exe",
  ]) {
    assert.ok(windowsSmoke.run.includes(exe), `Windows smoke must verify PE imports for ${exe}`);
  }
  assert.ok(
    windowsSmoke.run.includes("VCRUNTIME140.dll") && windowsSmoke.run.includes("MSVCP140.dll"),
    "Windows smoke must explicitly assert absence of VCRUNTIME140.dll and MSVCP140.dll imports"
  );
  assert.ok(
    windowsSmoke.run.includes("0x8664") || /dumpbin/i.test(windowsSmoke.run),
    "Windows smoke must inspect PE imports/headers (PE parser or dumpbin)"
  );
  assertSharedVerifierInvoked(windowsSmoke.run, "build-windows");
});

test("aggregates all 24 archives in a single publish-release job, generates & verifies sorted SHA256SUMS.txt, and publishes atomically", () => {
  const EXPECTED_ARCHIVES = [
    "forma-cfd-linux-aarch64-musl.tar.gz",
    "forma-cfd-linux-x86_64-musl.tar.gz",
    "forma-cfd-macos-arm64.tar.gz",
    "forma-cfd-windows-x86_64.zip",
    "forma-fea-linux-aarch64-musl.tar.gz",
    "forma-fea-linux-x86_64-musl.tar.gz",
    "forma-fea-macos-arm64.tar.gz",
    "forma-fea-windows-x86_64.zip",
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
  assert.equal(EXPECTED_ARCHIVES.length, 24);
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
