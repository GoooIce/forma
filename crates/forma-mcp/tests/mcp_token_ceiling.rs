//! Automated regression tests enforcing ADR-0006's core `forma-mcp` `tools/list` ceiling
//! (`<= 1,000 o200k` tokens across the 4 core tools, zero added external dependencies).

use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

const CORE_MCP_MAX_O200K_TOKENS: usize = 1_000;
const CORE_MCP_MAX_COMPACT_BYTES: usize = 3_000;

/// Conservative deterministic `o200k_base` upper-bound estimator for compact JSON-RPC
/// `tools/list` payloads (zero external dependencies).
///
/// Calibrated against OpenAI `tiktoken` `o200k_base` on core `forma-mcp`:
/// - Embedded JSON-escaped `SPEC_PIPE` CAD syntax tokenizes densely (`~2.536 B/token`);
///   charged conservatively at `2.52 B/token`.
/// - Surrounding JSON tool-schema structure and prose tokenize at `~3.89 B/token`;
///   charged conservatively at `3.80 B/token`.
/// - Combined compact payload is also bounded at the worst-case `3.0 B/token` rate
///   (`compact_bytes.div_ceil(3)`), matching `forma-fea`'s offline MCP ceiling guard.
fn estimate_core_mcp_o200k_upper_bound(tools: &Value, spec_pipe: &str) -> (usize, usize, usize) {
    let compact = serde_json::to_string(tools).expect("serialize tools/list JSON");
    let total_bytes = compact.len();
    let worst_case_div3 = total_bytes.div_ceil(3);

    let eval_desc = tools
        .as_array()
        .and_then(|arr| arr.iter().find(|t| t["name"] == "eval"))
        .and_then(|t| t["description"].as_str())
        .unwrap_or("");

    let split_upper_bound = if !spec_pipe.is_empty() && eval_desc.contains(spec_pipe) {
        let escaped_spec = serde_json::to_string(spec_pipe).expect("serialize SPEC_PIPE");
        // Strip surrounding quotes to obtain the exact byte footprint inside `compact`.
        let spec_json_bytes = escaped_spec.len().saturating_sub(2);
        let wrapper_bytes = total_bytes.saturating_sub(spec_json_bytes);
        (spec_json_bytes * 100).div_ceil(252) + (wrapper_bytes * 100).div_ceil(380)
    } else {
        // Without recognizable SPEC_PIPE split, charge the entire payload at the dense rate.
        (total_bytes * 100).div_ceil(252)
    };

    (total_bytes, worst_case_div3, split_upper_bound)
}

fn fetch_live_tools_list() -> Value {
    let mut child = Command::new(env!("CARGO_BIN_EXE_forma-mcp"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma-mcp binary");

    {
        let stdin = child.stdin.as_mut().expect("forma-mcp stdin pipe");
        let reqs = [
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
        ];
        for req in reqs {
            writeln!(
                stdin,
                "{}",
                serde_json::to_string(&req).expect("serialize JSON-RPC request")
            )
            .expect("write JSON-RPC request to forma-mcp stdin");
        }
    }

    let output = child
        .wait_with_output()
        .expect("wait for forma-mcp process");
    assert!(
        output.status.success(),
        "forma-mcp exited with {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("forma-mcp stdout must be UTF-8");
    let responses: Vec<Value> = stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("parse JSON-RPC response line"))
        .collect();
    assert_eq!(responses.len(), 2, "expected initialize + tools/list responses");
    assert_eq!(
        responses[0]["result"]["serverInfo"]["name"], "forma-mcp",
        "unexpected MCP serverInfo: {}",
        responses[0]
    );
    responses[1]["result"]["tools"].clone()
}

#[test]
fn core_forma_mcp_tools_list_stays_at_or_below_1000_o200k_tokens() {
    let tools = fetch_live_tools_list();
    let arr = tools.as_array().expect("tools/list result.tools array");
    let names: Vec<&str> = arr
        .iter()
        .filter_map(|tool| tool.get("name").and_then(Value::as_str))
        .collect();
    assert_eq!(
        names,
        vec!["eval", "inspect", "tx", "export"],
        "core forma-mcp must expose exactly the 4 core tools"
    );

    let (compact_bytes, div3_tokens, split_tokens) =
        estimate_core_mcp_o200k_upper_bound(&tools, forma_lang::SPEC_PIPE);

    assert!(
        compact_bytes <= CORE_MCP_MAX_COMPACT_BYTES
            && div3_tokens <= CORE_MCP_MAX_O200K_TOKENS
            && split_tokens <= CORE_MCP_MAX_O200K_TOKENS,
        "ADR-0006 ceiling violated: core forma-mcp tools/list must stay <= {CORE_MCP_MAX_O200K_TOKENS} \
         o200k tokens (<= {CORE_MCP_MAX_COMPACT_BYTES} compact bytes), got {compact_bytes} bytes \
         (div3={div3_tokens}, split_est={split_tokens})"
    );
}

#[test]
fn ceiling_guard_rejects_schema_growth_past_1000_o200k_tokens() {
    let base_tools = fetch_live_tools_list();

    // 1. Appending a 5th tool must fail the ceiling guard.
    let mut with_extra_tool = base_tools.clone();
    with_extra_tool
        .as_array_mut()
        .expect("tools array")
        .push(json!({
            "name": "extra_domain_tool",
            "description": "Domain addon tool that does not belong in core forma-mcp.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" }
                }
            }
        }));
    let (extra_bytes, extra_div3, extra_split) =
        estimate_core_mcp_o200k_upper_bound(&with_extra_tool, forma_lang::SPEC_PIPE);
    assert!(
        extra_bytes > CORE_MCP_MAX_COMPACT_BYTES
            || extra_div3 > CORE_MCP_MAX_O200K_TOKENS
            || extra_split > CORE_MCP_MAX_O200K_TOKENS,
        "adding a 5th tool must exceed the 1,000-token ceiling (bytes={extra_bytes}, div3={extra_div3}, split={extra_split})"
    );

    // 2. Appending dense Forma-Pipe syntax to SPEC_PIPE must fail the ceiling guard.
    let mut with_dense_dsl = base_tools;
    let extra_spec = format!(
        "{}\nextra_op(a,b,c=1) foo([(x,y,z),...],r=0.5,axis=x|y|z)",
        forma_lang::SPEC_PIPE
    );
    let eval_desc = with_dense_dsl[0]["description"]
        .as_str()
        .expect("eval description")
        .replace(forma_lang::SPEC_PIPE, &extra_spec);
    with_dense_dsl[0]["description"] = Value::String(eval_desc);
    let (dsl_bytes, dsl_div3, dsl_split) =
        estimate_core_mcp_o200k_upper_bound(&with_dense_dsl, &extra_spec);
    assert!(
        dsl_bytes > CORE_MCP_MAX_COMPACT_BYTES
            || dsl_div3 > CORE_MCP_MAX_O200K_TOKENS
            || dsl_split > CORE_MCP_MAX_O200K_TOKENS,
        "expanding SPEC_PIPE with dense syntax must exceed the 1,000-token ceiling (bytes={dsl_bytes}, div3={dsl_div3}, split={dsl_split})"
    );
}
