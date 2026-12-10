import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseWorkflowYaml } from "./lib/workflow_yaml.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, "..");
const CI_WORKFLOW_PATH = join(ROOT, ".github", "workflows", "ci.yml");

function loadCiWorkflow() {
  const raw = readFileSync(CI_WORKFLOW_PATH, "utf-8");
  return { raw, doc: parseWorkflowYaml(raw) };
}

function expandJobRunners(job) {
  const runsOn = job["runs-on"];
  if (typeof runsOn === "string" && !runsOn.includes("${{")) {
    return [runsOn];
  }
  const matrixOs = job.strategy?.matrix?.os;
  if (Array.isArray(matrixOs) && runsOn === "${{ matrix.os }}") {
    return [...matrixOs];
  }
  return [String(runsOn)];
}

function stepRunsOn(job, step) {
  const runners = expandJobRunners(job);
  const cond = typeof step.if === "string" ? step.if : "";
  if (!cond) return runners;
  const match = cond.match(/matrix\.os\s*==\s*['"]([^'"]+)['"]/);
  if (match) {
    return runners.filter((r) => r === match[1]);
  }
  return runners;
}

function allSteps(doc) {
  const out = [];
  for (const [jobId, job] of Object.entries(doc.jobs ?? {})) {
    for (const step of job.steps ?? []) {
      out.push({ jobId, job, step, runners: stepRunsOn(job, step) });
    }
  }
  return out;
}

test("CI workflow parses as valid YAML with expected triggers and concurrency", () => {
  const { doc } = loadCiWorkflow();
  assert.equal(doc.name, "CI");
  assert.ok(doc.on?.pull_request?.branches?.includes("main"), "must trigger on pull_request to main");
  assert.ok(doc.on?.push?.branches?.includes("main"), "must trigger on push to main");
  assert.equal(doc.concurrency?.group, "ci-${{ github.ref }}");
  assert.equal(doc.concurrency?.["cancel-in-progress"], true);
});

test("Rust workspace test job runs across ubuntu-latest, macos-latest, and windows-latest with all crates and long-fuzz skip", () => {
  const { doc } = loadCiWorkflow();
  const cargoTestSteps = allSteps(doc).filter(
    ({ step }) => typeof step.run === "string" && step.run.includes("cargo test")
  );
  assert.equal(cargoTestSteps.length, 1, "expected exactly one cargo test step in CI");

  const { jobId, job, step, runners } = cargoTestSteps[0];
  assert.deepEqual(
    [...runners].sort(),
    ["macos-latest", "ubuntu-latest", "windows-latest"],
    `job '${jobId}' must run cargo test across all three OSes`
  );
  assert.equal(
    job.strategy?.["fail-fast"],
    false,
    `job '${jobId}' must set strategy.fail-fast: false so one OS failure does not cancel others`
  );

  const cmd = step.run;
  assert.match(cmd, /cargo test\b.*--locked\b.*--release\b/, cmd);
  for (const crate of [
    "forma-core",
    "forma-lang",
    "forma-cli",
    "forma-mcp",
    "forma-server",
    "forma-print",
    "forma-wasm",
    "forma-cae",
    "forma-cfd",
    "forma-fea",
  ]) {
    assert.ok(
      cmd.includes(`-p ${crate}`),
      `cargo test step must include -p ${crate}, got: ${cmd}`
    );
  }
  assert.ok(
    cmd.includes("-- --skip test_10000_fuzzed_modeling_operations_zero_crashes_zero_nans"),
    `cargo test step must preserve long-fuzz skip, got: ${cmd}`
  );

  // PowerShell eats bare `--` when invoking native executables; bash passes `-- --skip` verbatim on Windows.
  const effectiveShell = step.shell ?? job.defaults?.run?.shell;
  assert.equal(
    effectiveShell,
    "bash",
    "cargo test step must use shell: bash so Windows runners do not strip `--` before `--skip`"
  );
});

test("Clippy, WASM compilation with Binaryen wasm-opt, and local-path guard run once on ubuntu-latest only", () => {
  const { doc } = loadCiWorkflow();
  const steps = allSteps(doc);

  const clippySteps = steps.filter(
    ({ step }) => typeof step.run === "string" && step.run.includes("cargo clippy")
  );
  assert.equal(clippySteps.length, 1, "expected exactly one cargo clippy step");
  assert.deepEqual(clippySteps[0].runners, ["ubuntu-latest"], "clippy must run once on ubuntu-latest");
  assert.ok(
    clippySteps[0].step.run.includes(
      "cargo clippy --locked --workspace --all-targets --all-features -- -D warnings"
    ),
    clippySteps[0].step.run
  );

  const wasmBuildSteps = steps.filter(
    ({ step }) => typeof step.run === "string" && step.run.includes("npm run build:wasm")
  );
  assert.equal(wasmBuildSteps.length, 1, "expected exactly one npm run build:wasm step");
  assert.deepEqual(
    wasmBuildSteps[0].runners,
    ["ubuntu-latest"],
    "WASM compilation must run once on ubuntu-latest"
  );
  const wasmJob = wasmBuildSteps[0].job;
  assert.ok(
    (wasmJob.steps ?? []).some(
      (s) =>
        typeof s.uses === "string" &&
        s.uses.startsWith("dtolnay/rust-toolchain") &&
        String(s.with?.targets ?? "").includes("wasm32-unknown-unknown")
    ),
    "Linux WASM build job must install wasm32-unknown-unknown target"
  );
  assert.ok(
    (wasmJob.steps ?? []).some(
      (s) => typeof s.run === "string" && /\bbinaryen\b/.test(s.run)
    ),
    "Linux WASM build job must install Binaryen (wasm-opt)"
  );

  const pathGuardSteps = steps.filter(
    ({ step }) =>
      typeof step.run === "string" && step.run.includes("scripts/check_local_paths.py")
  );
  assert.equal(pathGuardSteps.length, 1, "expected exactly one local-path-guard step");
  assert.deepEqual(
    pathGuardSteps[0].runners,
    ["ubuntu-latest"],
    "local-path-guard must run once on ubuntu-latest"
  );
});

test("Linux WASM artifact is uploaded and consumed by three-OS npm smoke tests without desktop Rust/Binaryen", () => {
  const { doc } = loadCiWorkflow();
  const steps = allSteps(doc);

  const uploadSteps = steps.filter(
    ({ step }) =>
      typeof step.uses === "string" && step.uses.startsWith("actions/upload-artifact@")
  );
  assert.equal(uploadSteps.length, 1, "expected exactly one WASM artifact upload step");
  assert.deepEqual(uploadSteps[0].runners, ["ubuntu-latest"]);
  const artifactName = uploadSteps[0].step.with?.name;
  assert.ok(typeof artifactName === "string" && artifactName.length > 0, "upload artifact must have a name");
  assert.equal(uploadSteps[0].step.with?.path, "wasm/forma.wasm");
  assert.equal(uploadSteps[0].step.with?.["if-no-files-found"], "error");
  const wasmJobId = uploadSteps[0].jobId;

  const npmTestSteps = steps.filter(
    ({ step }) => typeof step.run === "string" && /\bnpm test\b/.test(step.run)
  );
  const npmTestRunners = new Set();
  for (const entry of npmTestSteps) {
    for (const r of entry.runners) {
      npmTestRunners.add(r);
    }
  }
  assert.deepEqual(
    [...npmTestRunners].sort(),
    ["macos-latest", "ubuntu-latest", "windows-latest"],
    "npm test must run across ubuntu-latest, macos-latest, and windows-latest"
  );

  const downloadSteps = steps.filter(
    ({ step }) =>
      typeof step.uses === "string" && step.uses.startsWith("actions/download-artifact@")
  );
  assert.ok(downloadSteps.length >= 1, "downstream npm test jobs must download the Linux WASM artifact");

  const consumerRunners = new Set();
  for (const dl of downloadSteps) {
    assert.equal(dl.step.with?.name, artifactName, "download artifact name must match upload artifact name");
    assert.equal(dl.step.with?.path, "wasm", "download artifact must extract into wasm/");
    const needs = Array.isArray(dl.job.needs) ? dl.job.needs : dl.job.needs ? [dl.job.needs] : [];
    assert.ok(
      needs.includes(wasmJobId),
      `job '${dl.jobId}' downloading '${artifactName}' must depend on '${wasmJobId}' via needs`
    );
    assert.equal(
      dl.job.strategy?.["fail-fast"],
      false,
      `job '${dl.jobId}' must set strategy.fail-fast: false`
    );

    const jobSteps = dl.job.steps ?? [];
    assert.ok(
      jobSteps.some(
        (s) =>
          typeof s.uses === "string" &&
          s.uses.startsWith("actions/setup-node@") &&
          Number(s.with?.["node-version"]) === 22
      ),
      `job '${dl.jobId}' must configure Node 22`
    );
    assert.ok(
      jobSteps.some((s) => typeof s.run === "string" && /\bnpm test\b/.test(s.run)),
      `job '${dl.jobId}' must run npm test`
    );

    // Ensure checked-in wasm/forma.wasm is removed before download so a broken artifact path cannot silently pass.
    const dlIndex = jobSteps.indexOf(dl.step);
    assert.ok(
      jobSteps
        .slice(0, dlIndex)
        .some((s) => typeof s.run === "string" && s.run.includes("wasm/forma.wasm")),
      `job '${dl.jobId}' should remove checked-in wasm/forma.wasm prior to downloading the fresh CI artifact`
    );

    // Desktop npm smoke runners must NOT install Binaryen, wasm32 target, or Rust toolchain.
    for (const s of jobSteps) {
      assert.ok(
        !(typeof s.uses === "string" && s.uses.includes("rust-toolchain")),
        `job '${dl.jobId}' must not install Rust toolchain`
      );
      assert.ok(
        !(typeof s.run === "string" && /\b(binaryen|wasm-opt|wasm32-unknown-unknown|build:wasm)\b/.test(s.run)),
        `job '${dl.jobId}' must not install Binaryen or rebuild WASM: ${s.run}`
      );
    }

    for (const r of dl.runners) {
      consumerRunners.add(r);
    }
  }

  for (const requiredOs of ["macos-latest", "windows-latest"]) {
    assert.ok(
      consumerRunners.has(requiredOs),
      `artifact-consuming npm test jobs must include ${requiredOs}`
    );
  }
});

test("Per-PR CI does not gate on the 222-test Python opaque-box E2E suite", () => {
  const { raw } = loadCiWorkflow();
  assert.doesNotMatch(raw, /tests\/e2e|run_e2e\.py/, "CI workflow must not invoke tests/e2e");
});
