/**
 * CRLF-tolerant line splitting and JSONL parsing helpers shared by the
 * WASM Distribution MCP server and smoke test suite.
 */

export function splitLines(text) {
  return String(text ?? "").split(/\r?\n/);
}

export function firstLine(text) {
  return splitLines(text)[0] ?? "";
}

export function parseJsonLines(text) {
  return splitLines(text)
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line));
}
