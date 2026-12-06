import test from "node:test";
import assert from "node:assert/strict";
import { parseWorkflowYaml } from "./lib/workflow_yaml.mjs";

test("parses block mappings, sequences, flow collections, comments, and quoted scalars", () => {
  const doc = parseWorkflowYaml(`
# leading comment
name: "CI # not a comment" # trailing comment
single: 'it''s ok'
count: 22
ratio: 1.5
enabled: true
disabled: false
empty: null
tilde: ~
flow_list: [ubuntu-latest, "macos-latest", [1, 2]]
flow_map: { a: 1, b: [true, false], c: "x: y" }
same_indent_seq:
- one
- two
nested:
  - name: first
    env:
      FOO: bar
  - name: second
`);

  assert.deepEqual(doc, {
    name: "CI # not a comment",
    single: "it's ok",
    count: 22,
    ratio: 1.5,
    enabled: true,
    disabled: false,
    empty: null,
    tilde: null,
    flow_list: ["ubuntu-latest", "macos-latest", [1, 2]],
    flow_map: { a: 1, b: [true, false], c: "x: y" },
    same_indent_seq: ["one", "two"],
    nested: [
      { name: "first", env: { FOO: "bar" } },
      { name: "second" },
    ],
  });
});

test("parses literal and folded block scalars with clip, strip, and keep chomping", () => {
  const doc = parseWorkflowYaml(`
lit_clip: |
  line 1
  line 2

lit_strip: |-
  line 1
  line 2

lit_keep: |+
  line 1
  line 2

fold_clip: >
  hello
  world

  para 2

fold_strip: >-
  cargo test
  --locked

fold_keep: >+
  alpha
  beta

seq_blocks:
  - |-
    item block
`);

  assert.equal(doc.lit_clip, "line 1\nline 2\n");
  assert.equal(doc.lit_strip, "line 1\nline 2");
  assert.equal(doc.lit_keep, "line 1\nline 2\n\n");
  assert.equal(doc.fold_clip, "hello world\npara 2\n");
  assert.equal(doc.fold_strip, "cargo test --locked");
  assert.equal(doc.fold_keep, "alpha beta\n\n");
  assert.deepEqual(doc.seq_blocks, ["item block"]);
});

test("rejects duplicate keys, tab indentation, unterminated quotes, and malformed flow syntax", () => {
  assert.throws(
    () => parseWorkflowYaml("a: 1\na: 2\n"),
    /duplicate/i,
    "block mapping duplicate key must throw"
  );
  assert.throws(
    () => parseWorkflowYaml("items:\n  - a: 1\n    a: 2\n"),
    /duplicate/i,
    "sequence mapping duplicate key must throw"
  );
  assert.throws(
    () => parseWorkflowYaml("m: { a: 1, a: 2 }\n"),
    /duplicate/i,
    "flow mapping duplicate key must throw"
  );
  assert.throws(
    () => parseWorkflowYaml("a:\n\tb: 1\n"),
    /tab/i,
    "tab indentation must throw"
  );
  assert.throws(
    () => parseWorkflowYaml('a: "unterminated\n'),
    /unterminated/i,
    "unterminated double quote must throw"
  );
  assert.throws(
    () => parseWorkflowYaml("a: [1, 2\n"),
    /unterminated/i,
    "unterminated flow sequence must throw"
  );
  assert.throws(
    () => parseWorkflowYaml("a: { x: 1\n"),
    /unterminated/i,
    "unterminated flow mapping must throw"
  );
  assert.throws(
    () => parseWorkflowYaml("a: 1\n  b: 2\n"),
    /indent/i,
    "unexpected indentation must throw"
  );
});
