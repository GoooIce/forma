import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");

function read(relPath) {
  return readFileSync(join(ROOT, relPath), "utf-8");
}

function parseWorkspaceMeta() {
  const cargoToml = read("Cargo.toml");
  const versionMatch = cargoToml.match(/\[workspace\.package\][\s\S]*?^version\s*=\s*"([^"]+)"/m);
  assert.ok(versionMatch, "Cargo.toml must declare [workspace.package].version");
  const membersMatch = cargoToml.match(/^members\s*=\s*\[([\s\S]*?)\]/m);
  assert.ok(membersMatch, "Cargo.toml must declare workspace.members");
  const members = [...membersMatch[1].matchAll(/"crates\/([^"]+)"/g)].map((m) => m[1]);
  const defaultsMatch = cargoToml.match(/^default-members\s*=\s*\[([\s\S]*?)\]/m);
  assert.ok(defaultsMatch, "Cargo.toml must declare workspace.default-members");
  const defaults = [...defaultsMatch[1].matchAll(/"crates\/([^"]+)"/g)].map((m) => m[1]);
  return { version: versionMatch[1], members, defaults };
}

function extractLocalMarkdownLinks(mdText) {
  const links = [];
  for (const match of mdText.matchAll(/\[[^\]]*\]\(([^)\s]+)\)/g)) {
    const raw = match[1];
    if (
      raw.startsWith("http://") ||
      raw.startsWith("https://") ||
      raw.startsWith("mailto:") ||
      raw.startsWith("#")
    ) {
      continue;
    }
    const clean = raw.split("#")[0];
    if (clean) links.push(clean);
  }
  return links;
}

test("top-level docs and showcase match Cargo.toml workspace version and crate count", () => {
  const { version, members } = parseWorkspaceMeta();
  const crateCount = String(members.length);

  for (const rel of [
    "ROADMAP.md",
    "docs/README.md",
    "docs/showcase.html",
    "llms.txt",
    "docs/reference/cli.md",
    "docs/reference/apis.md",
    "docs/reference/language-and-formats.md",
  ]) {
    const text = read(rel);
    assert.ok(
      text.includes(`v${version}`),
      `${rel} must reference current workspace version v${version}`
    );
    assert.ok(!text.includes("v0.4.5"), `${rel} must not contain stale v0.4.5`);
  }
  assert.ok(!read("docs/reference/cli.md").includes("0.4.5"), "docs/reference/cli.md must not contain stale 0.4.5");
  assert.ok(!read("docs/reference/apis.md").includes("0.4.5"), "docs/reference/apis.md must not contain stale 0.4.5");
  assert.ok(
    read("docs/reference/cli.md").includes("forma doctor [--json]"),
    "docs/reference/cli.md must document `forma doctor [--json]`"
  );

  for (const rel of ["ROADMAP.md", "docs/README.md", "README.md"]) {
    const text = read(rel);
    assert.ok(!/6-crate/i.test(text), `${rel} must not contain stale 6-crate count`);
  }

  assert.ok(
    read("docs/README.md").includes(`${crateCount}-crate`),
    `docs/README.md must reference ${crateCount}-crate workspace`
  );
  assert.ok(
    read("README.md").includes(`${crateCount}-crate`),
    `README.md must reference ${crateCount}-crate workspace`
  );
  assert.ok(
    !/Six crates/i.test(read("docs/explanation/architecture.md")),
    "docs/explanation/architecture.md must not say 'Six crates'"
  );

  for (const rel of ["ROADMAP.md", "CONTRIBUTING.md", "docs/explanation/architecture.md", "llms.txt"]) {
    const text = read(rel);
    for (const crate of ["forma-print", "forma-cae", "forma-cfd", "forma-fea"]) {
      assert.ok(text.includes(crate), `${rel} must document opt-in crate ${crate}`);
    }
  }
  const llms = read("llms.txt");
  assert.ok(llms.includes("forma doctor"), "llms.txt must document `forma doctor`");
  assert.ok(
    llms.includes("Companion App") && llms.includes("Optional Addon"),
    "llms.txt must distinguish Companion Apps (examples/goal-planner) from Optional Addons"
  );
});

test("GoooIce/forma-exclusive simulation addons point prebuilt release URLs to GoooIce/forma", () => {
  for (const rel of ["crates/forma-cfd/README.md", "crates/forma-fea/README.md"]) {
    const text = read(rel);
    assert.ok(
      text.includes("https://github.com/GoooIce/forma/releases/latest/download"),
      `${rel} must download prebuilt binaries from GoooIce/forma/releases/latest/download`
    );
    assert.ok(
      !text.includes("https://github.com/wrong-nebula/forma/releases"),
      `${rel} must not link to wrong-nebula/forma/releases (404 for GoooIce/forma-exclusive addons)`
    );
  }
  const readme = read("README.md");
  assert.ok(
    readme.includes("https://github.com/GoooIce/forma/releases/latest/download"),
    "README.md Quickstart must direct forma-cfd and forma-fea downloads to GoooIce/forma/releases/latest/download"
  );
});

test("ROADMAP.md and contribute/README.md re-anchor on GoooIce/forma engineering simulation", () => {
  const roadmap = read("ROADMAP.md");
  assert.ok(roadmap.includes("GoooIce/forma"), "ROADMAP.md must identify GoooIce/forma");
  assert.ok(roadmap.includes("ADR-0003"), "ROADMAP.md must link ADR-0003");
  assert.ok(roadmap.includes("ADR-0004"), "ROADMAP.md must link ADR-0004");
  assert.ok(roadmap.includes("ADR-0005"), "ROADMAP.md must link ADR-0005");
  assert.ok(roadmap.includes("ADR-0006"), "ROADMAP.md must link ADR-0006");
  assert.ok(roadmap.includes("Upstream-Tracked"), "ROADMAP.md must label upstream-owned tracks");
  assert.ok(
    roadmap.includes("examples/goal-planner") && roadmap.includes("Companion App"),
    "ROADMAP.md must distinguish Companion Apps / examples/goal-planner from Optional Addons"
  );
  for (const shippedTag of ["`#39`, shipped", "`#42`, shipped", "`#43`, shipped"]) {
    assert.ok(
      roadmap.includes(shippedTag),
      `ROADMAP.md must mark ${shippedTag} under engineering simulation closure`
    );
  }
  assert.ok(
    roadmap.includes("GoooIce/forma#42") && roadmap.includes("print_handoff"),
    "ROADMAP.md must document #42 print_handoff consumption under forma-fea"
  );

  const contributeIndex = read("contribute/README.md");
  for (const token of ["forma-cae", "forma-cfd", "forma-fea", "forma-print", "Upstream-Tracked"]) {
    assert.ok(
      contributeIndex.includes(token),
      `contribute/README.md must include '${token}'`
    );
  }
});

test("contribute/forma-print.md separates shipped Tier 1 from planned items and omits ADR-0006 rejected surfaces", () => {
  const text = read("contribute/forma-print.md");
  assert.ok(!text.includes("--features print"), "contribute/forma-print.md must not advertise rejected --features print");
  assert.ok(
    !text.includes("bin/forma.mjs` forwards"),
    "contribute/forma-print.md must not advertise rejected bin/forma.mjs native forwarding"
  );
  assert.ok(
    !text.includes("zero-tool-token MCP prompts & resources"),
    "contribute/forma-print.md must not advertise rejected MCP prompts/resources"
  );
  assert.ok(
    text.includes("forma.print-handoff.v1"),
    "contribute/forma-print.md must document shipped forma.print-handoff.v1 manifest"
  );

  // Extract the Shipped Tier 1 section (between "### Tier 1 —" and the next "### ")
  const tier1ShippedMatch = text.match(/### Tier 1[^\n]*Shipped[\s\S]*?(?=\n### |\n---|$)/i);
  assert.ok(tier1ShippedMatch, "contribute/forma-print.md must have a shipped Tier 1 section");
  const tier1Shipped = tier1ShippedMatch[0];
  for (const unshipped of ["fasteners.rs", "gate.rs", "--verify-roundtrip"]) {
    assert.ok(
      !tier1Shipped.includes(unshipped),
      `Unshipped item '${unshipped}' must not appear under Tier 1 Shipped in contribute/forma-print.md`
    );
  }
  for (const planned of ["fasteners.rs", "gate.rs", "--verify-roundtrip"]) {
    assert.ok(
      text.includes(planned),
      `Planned/upstream item '${planned}' should still be tracked under Planned / Upstream-Tracked`
    );
  }
});

test("contribute/craftsmanship.md reflects implemented def macros, forma doctor, and Deferred/Upstream-Tracked status", () => {
  const text = read("contribute/craftsmanship.md");
  assert.ok(
    /def.*Implemented/i.test(text),
    "contribute/craftsmanship.md must mark def macros as Implemented"
  );
  assert.ok(
    text.includes("Deferred / Upstream-Tracked"),
    "contribute/craftsmanship.md must mark unimplemented core items as Deferred / Upstream-Tracked"
  );
  assert.ok(
    text.includes("forma doctor"),
    "contribute/craftsmanship.md must reflect forma doctor as active local-discovery command"
  );
  assert.ok(
    !text.includes("Zero-token MCP Prompts/Resources & `forma doctor`"),
    "contribute/craftsmanship.md must not present rejected MCP Prompts/Resources as active"
  );
});

test("contribute/forma-ue.md status is Deferred / Upstream-Tracked per ADR-0006", () => {
  const text = read("contribute/forma-ue.md");
  assert.ok(
    !text.includes("Approved Technical Spec"),
    "contribute/forma-ue.md must not claim 'Approved Technical Spec'"
  );
  assert.ok(
    /^\-\s*\*\*Status:\*\*.*Deferred \/ Upstream-Tracked/m.test(text),
    "contribute/forma-ue.md Status must be Deferred / Upstream-Tracked"
  );
  assert.ok(
    text.includes("wrong-nebula/forma/issues/87"),
    "contribute/forma-ue.md must preserve upstream #87 reference"
  );
});

test("docs/research/next-direction-2026-12.md carries top-of-file historical note and accurate packaging note", () => {
  const text = read("docs/research/next-direction-2026-12.md");
  const headerSlice = text.slice(0, 1500);
  assert.ok(
    headerSlice.includes("ADR-0005") && headerSlice.includes("PR #33"),
    "docs/research/next-direction-2026-12.md must have top-of-file snapshot note citing PR #33 and ADR-0005"
  );
  assert.ok(
    headerSlice.includes("#38"),
    "docs/research/next-direction-2026-12.md top note must cite Spec #38"
  );
  assert.ok(
    headerSlice.includes("!docs/research/**"),
    "docs/research/next-direction-2026-12.md must reflect that package.json already excludes !docs/research/**"
  );
  assert.ok(
    !headerSlice.includes("可在发布前通过 `.npmignore`"),
    "docs/research/next-direction-2026-12.md must not retain the stale .npmignore suggestion"
  );
});

test("domain glossary compliance, #35 MCP ceiling preservation, and local markdown links", () => {
  for (const rel of [
    "CONTRIBUTING.md",
    "ROADMAP.md",
    "README.md",
    "llms.txt",
    "docs/README.md",
    "contribute/README.md",
    "contribute/forma-print.md",
    "contribute/craftsmanship.md",
    "contribute/forma-ue.md",
  ]) {
    const text = read(rel);
    assert.ok(
      !/`?Forma-Pipe`?\s+DSL/i.test(text),
      `${rel} must not use prohibited 'Forma-Pipe DSL' wording per GLOSSARY.md`
    );
  }

  for (const rel of [
    "CONTRIBUTING.md",
    "README.md",
    "llms.txt",
    "contribute/README.md",
    "contribute/forma-print.md",
    "contribute/forma-ue.md",
  ]) {
    assert.ok(
      read(rel).includes("1,000"),
      `${rel} must preserve #35's <= 1,000 o200k core MCP token ceiling`
    );
  }
  assert.ok(
    read("docs/showcase.html").includes("1,000"),
    "docs/showcase.html must preserve #35's <= 1,000 MCP token wording"
  );

  // Verify every local relative markdown link in reconciled docs resolves on disk
  for (const rel of [
    "ROADMAP.md",
    "CONTRIBUTING.md",
    "docs/README.md",
    "docs/explanation/architecture.md",
    "contribute/README.md",
    "contribute/forma-print.md",
    "contribute/craftsmanship.md",
    "contribute/forma-ue.md",
  ]) {
    const dir = dirname(join(ROOT, rel));
    for (const target of extractLocalMarkdownLinks(read(rel))) {
      assert.ok(
        existsSync(resolve(dir, target)),
        `Broken relative link in ${rel}: ${target}`
      );
    }
  }
});
