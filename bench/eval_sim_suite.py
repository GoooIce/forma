#!/usr/bin/env python3
"""Offline Engineering-Simulation Agent E2E Benchmark Suite for Forma.

Runs curated black-box tasks spanning CFD, FEA, and print-to-FEA handoff
across real compiled CLI and MCP stdio binaries (`forma`, `forma-mcp`,
`forma-print`, `forma-cfd`, `forma-fea`), gated by `forma doctor --json`
preflight, with zero network calls, zero API keys, and zero external
Python dependencies required.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_SCHEMA = "forma.sim-suite-benchmark.v1"
OFFLINE_TOKENIZER_BACKEND = "offline_o200k_div3_upper_bound"
TIKTOKEN_BACKEND = "tiktoken:o200k_base"
CORE_MCP_O200K_CEILING = 1000
FEA_MCP_O200K_CEILING = 380
ALL_TRACKS: tuple[str, ...] = ("cfd", "fea", "print_to_fea")
REQUIRED_BINARIES: tuple[str, ...] = (
    "forma",
    "forma-mcp",
    "forma-print",
    "forma-cfd",
    "forma-fea",
)
BUILD_ALL_CMD = (
    "cargo build --locked --release "
    "-p forma-cli -p forma-mcp -p forma-print -p forma-cfd -p forma-fea"
)
EXE_SUFFIX = ".exe" if os.name == "nt" else ""


def _count_utf8_div3(text: str) -> int:
    if not text:
        return 0
    return math.ceil(len(text.encode("utf-8")) / 3)


@dataclass(frozen=True)
class TokenCounter:
    """Offline-safe token counter with explicit backend provenance."""

    backend: str
    exact: bool
    note: str
    _encode_len: Callable[[str], int]

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        return self._encode_len(text)

    def count_json(self, value: Any) -> int:
        compact = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
        return self.count_text(compact)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "exact": self.exact,
            "note": self.note,
        }


def _try_load_offline_tiktoken() -> tuple[Optional[Callable[[str], int]], Optional[str]]:
    """Attempt to load tiktoken's o200k_base strictly offline without network fetches."""
    try:
        import tiktoken  # type: ignore[import-not-found]
    except Exception as exc:
        return None, f"tiktoken unavailable ({exc})"

    load_mod = getattr(tiktoken, "load", None)
    orig_read_file = getattr(load_mod, "read_file", None) if load_mod is not None else None

    def _offline_read_file(blobpath: str) -> bytes:
        if isinstance(blobpath, str) and blobpath.startswith(("http://", "https://")):
            raise RuntimeError(
                f"offline mode blocked tiktoken network download for {blobpath}"
            )
        if orig_read_file is None:
            raise RuntimeError("tiktoken.load.read_file missing")
        return orig_read_file(blobpath)

    if load_mod is not None and orig_read_file is not None:
        setattr(load_mod, "read_file", _offline_read_file)
    try:
        enc = tiktoken.get_encoding("o200k_base")
        return lambda s: len(enc.encode(s)), None
    except Exception as exc:
        return None, f"tiktoken o200k_base not locally cached ({exc})"
    finally:
        if load_mod is not None and orig_read_file is not None:
            setattr(load_mod, "read_file", orig_read_file)


def create_token_counter(mode: str = "auto") -> TokenCounter:
    """Create a deterministic offline token counter.

    Modes:
      - ``auto``: use locally cached ``tiktoken`` ``o200k_base`` (strictly offline,
        never fetching over the network), falling back to ``ceil(utf8_bytes / 3)``.
      - ``tiktoken``: require locally cached ``tiktoken`` ``o200k_base`` or raise.
      - ``offline``: always use the stdlib ``ceil(utf8_bytes / 3)`` upper bound.
    """
    if mode not in ("auto", "tiktoken", "offline"):
        raise ValueError(f"unsupported tokenizer mode {mode!r}; expected auto|tiktoken|offline")

    if mode != "offline":
        encoder, err = _try_load_offline_tiktoken()
        if encoder is not None:
            return TokenCounter(
                backend=TIKTOKEN_BACKEND,
                exact=True,
                note="Exact locally cached OpenAI tiktoken o200k_base (zero network).",
                _encode_len=encoder,
            )
        if mode == "tiktoken":
            raise RuntimeError(
                f"Requested --tokenizer tiktoken, but offline o200k_base load failed: {err}"
            )

    return TokenCounter(
        backend=OFFLINE_TOKENIZER_BACKEND,
        exact=False,
        note=(
            "Deterministic stdlib conservative upper bound ceil(utf8_bytes / 3) "
            "(matching Forma Rust MCP token-ceiling tests; install locally cached "
            "tiktoken for exact o200k_base counts)."
        ),
        _encode_len=_count_utf8_div3,
    )


@dataclass
class PreflightResult:
    """Result of gating the benchmark suite on `forma doctor --json`."""

    ok: bool
    bin_dir: str
    forma_version: Optional[str]
    offline: bool
    wall_ms: float
    binaries: dict[str, str] = field(default_factory=dict)
    missing_binaries: list[str] = field(default_factory=list)
    unhealthy_binaries: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    build_hint: str = ""
    doctor_report: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "bin_dir": self.bin_dir,
            "forma_version": self.forma_version,
            "offline": self.offline,
            "wall_ms": round(self.wall_ms, 2),
            "required_binaries": list(REQUIRED_BINARIES),
            "missing_binaries": list(self.missing_binaries),
            "unhealthy_binaries": list(self.unhealthy_binaries),
            "errors": list(self.errors),
            "build_hint": self.build_hint,
            "doctor_summary": (
                self.doctor_report.get("summary")
                if isinstance(self.doctor_report, dict)
                else None
            ),
            "external_tools": (
                [
                    {
                        "name": t.get("name"),
                        "status": t.get("status"),
                        "category": t.get("category"),
                    }
                    for t in self.doctor_report.get("external_tools", [])
                    if isinstance(t, dict)
                ]
                if isinstance(self.doctor_report, dict)
                else []
            ),
        }


def _build_guidance_message() -> str:
    return (
        "Build all required Forma core and simulation addon binaries offline:\n"
        f"  {BUILD_ALL_CMD}"
    )


def run_doctor_preflight(
    bin_dir: Path,
    *,
    env: Optional[Mapping[str, str]] = None,
    timeout: float = 15.0,
) -> PreflightResult:
    """Invoke `<bin_dir>/forma doctor --json` and verify all 5 suite binaries are healthy."""
    t0 = time.perf_counter()
    bin_dir_path = Path(bin_dir)
    forma_bin = bin_dir_path / f"forma{EXE_SUFFIX}"
    build_hint = _build_guidance_message()

    if not forma_bin.is_file():
        missing = [
            name
            for name in REQUIRED_BINARIES
            if not (bin_dir_path / f"{name}{EXE_SUFFIX}").is_file()
        ]
        if "forma" not in missing:
            missing.insert(0, "forma")
        return PreflightResult(
            ok=False,
            bin_dir=str(bin_dir_path),
            forma_version=None,
            offline=True,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            missing_binaries=missing,
            errors=[
                f"Required binary 'forma' not found in '{bin_dir_path}' "
                f"(missing: {', '.join(missing)})."
            ],
            build_hint=build_hint,
        )

    proc_env = dict(os.environ) if env is None else dict(env)
    try:
        proc = subprocess.run(
            [str(forma_bin), "doctor", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=proc_env,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return PreflightResult(
            ok=False,
            bin_dir=str(bin_dir_path),
            forma_version=None,
            offline=True,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            unhealthy_binaries=["forma"],
            errors=[f"Failed to execute '{forma_bin} doctor --json': {exc}"],
            build_hint=build_hint,
        )

    wall_ms = (time.perf_counter() - t0) * 1000.0
    raw_stdout = proc.stdout.strip()
    if not raw_stdout:
        return PreflightResult(
            ok=False,
            bin_dir=str(bin_dir_path),
            forma_version=None,
            offline=True,
            wall_ms=wall_ms,
            unhealthy_binaries=["forma"],
            errors=[
                f"`forma doctor --json` exited {proc.returncode} with empty stdout: "
                f"{proc.stderr.strip() or 'no stderr'}"
            ],
            build_hint=build_hint,
        )

    try:
        report = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        return PreflightResult(
            ok=False,
            bin_dir=str(bin_dir_path),
            forma_version=None,
            offline=True,
            wall_ms=wall_ms,
            unhealthy_binaries=["forma"],
            errors=[f"Failed to parse `forma doctor --json` output: {exc}"],
            build_hint=build_hint,
        )

    if not isinstance(report, dict):
        return PreflightResult(
            ok=False,
            bin_dir=str(bin_dir_path),
            forma_version=None,
            offline=True,
            wall_ms=wall_ms,
            unhealthy_binaries=["forma"],
            errors=["`forma doctor --json` output was not a JSON object."],
            build_hint=build_hint,
        )

    entries_by_name: dict[str, dict[str, Any]] = {}
    for section in ("core", "addons"):
        for item in report.get(section, []):
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                entries_by_name[item["name"]] = item

    binaries: dict[str, str] = {}
    missing_binaries: list[str] = []
    unhealthy_binaries: list[str] = []
    errors: list[str] = [
        str(e) for e in report.get("errors", []) if isinstance(e, str) and e.strip()
    ]

    for name in REQUIRED_BINARIES:
        entry = entries_by_name.get(name)
        if entry is None:
            missing_binaries.append(name)
            errors.append(f"Required binary '{name}' absent from `forma doctor --json` report.")
            continue
        status = entry.get("status")
        path_val = entry.get("path")
        if status == "ok" and isinstance(path_val, str) and Path(path_val).is_file():
            binaries[name] = path_val
        elif status == "missing":
            missing_binaries.append(name)
            errors.append(f"Required binary '{name}' is missing (status=missing).")
        else:
            unhealthy_binaries.append(name)
            detail = entry.get("detail") or f"status={status}"
            msg = f"Required binary '{name}' failed health check: {detail}"
            if not any(name in existing for existing in errors):
                errors.append(msg)

    doctor_ok = bool(report.get("ok"))
    doctor_offline = bool(report.get("offline"))
    if not doctor_offline:
        errors.append("`forma doctor --json` did not confirm offline=true.")
    if not doctor_ok and not errors:
        errors.append(f"`forma doctor --json` returned ok=false (exit code {proc.returncode}).")

    ok = (
        doctor_ok
        and doctor_offline
        and not missing_binaries
        and not unhealthy_binaries
        and proc.returncode == 0
    )

    return PreflightResult(
        ok=ok,
        bin_dir=str(bin_dir_path),
        forma_version=report.get("forma_version")
        if isinstance(report.get("forma_version"), str)
        else None,
        offline=doctor_offline,
        wall_ms=wall_ms,
        binaries=binaries,
        missing_binaries=missing_binaries,
        unhealthy_binaries=unhealthy_binaries,
        errors=errors,
        build_hint="" if ok else build_hint,
        doctor_report=report,
    )


@dataclass
class StageResult:
    """Single CLI invocation or MCP JSON-RPC call executed inside a benchmark task."""

    stage: str
    surface: str
    binary: str
    ok: bool
    wall_ms: float
    response_bytes: int
    response_tokens: int
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "surface": self.surface,
            "binary": self.binary,
            "ok": self.ok,
            "wall_ms": round(self.wall_ms, 2),
            "response_bytes": self.response_bytes,
            "response_tokens": self.response_tokens,
            "detail": self.detail,
        }


@dataclass
class TaskResult:
    """End-to-end outcome for one curated benchmark task."""

    task_id: str
    track: str
    surface: str
    title: str
    passed: bool
    wall_ms: float
    response_bytes: int
    response_tokens: int
    stages: list[StageResult] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "track": self.track,
            "surface": self.surface,
            "title": self.title,
            "passed": self.passed,
            "wall_ms": round(self.wall_ms, 2),
            "stage_count": len(self.stages),
            "response_bytes": self.response_bytes,
            "response_tokens": self.response_tokens,
            "stages": [s.to_dict() for s in self.stages],
            "checks": list(self.checks),
            "errors": list(self.errors),
        }


@dataclass
class ServerSchemaBudget:
    """Measured MCP `tools/list` schema token footprint for a Forma server."""

    server: str
    tool_count: int
    tools: list[str]
    compact_bytes: int
    tokens: int
    ceiling_tokens: Optional[int]
    within_ceiling: bool
    probe_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "server": self.server,
            "tool_count": self.tool_count,
            "tools": list(self.tools),
            "compact_bytes": self.compact_bytes,
            "tokens": self.tokens,
            "ceiling_tokens": self.ceiling_tokens,
            "within_ceiling": self.within_ceiling,
            "probe_ms": round(self.probe_ms, 2),
        }


@dataclass
class SpecBudget:
    """Measured zero-shot `spec` payload size via CLI or MCP `*_inspect(spec=true)`."""

    name: str
    surface: str
    bytes: int
    tokens: int
    wall_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "surface": self.surface,
            "bytes": self.bytes,
            "tokens": self.tokens,
            "wall_ms": round(self.wall_ms, 2),
        }


def build_benchmark_report(
    preflight: PreflightResult,
    tokenizer: TokenCounter,
    server_schemas: Sequence[ServerSchemaBudget],
    spec_budgets: Sequence[SpecBudget],
    tasks: Sequence[TaskResult],
) -> dict[str, Any]:
    """Assemble the deterministic `forma.sim-suite-benchmark.v1` JSON report."""
    tasks_total = len(tasks)
    tasks_passed = sum(1 for t in tasks if t.passed)
    first_pass_rate = (tasks_passed / tasks_total) if tasks_total else 0.0
    first_pass_rate_pct = round(first_pass_rate * 100.0, 2)

    task_latencies = [t.wall_ms for t in tasks]
    total_task_wall_ms = round(sum(task_latencies), 2)
    median_task_wall_ms = round(statistics.median(task_latencies), 2) if task_latencies else 0.0
    total_stage_count = sum(len(t.stages) for t in tasks)

    task_resp_tokens = [t.response_tokens for t in tasks]
    total_response_tokens = sum(task_resp_tokens)
    total_response_bytes = sum(t.response_bytes for t in tasks)
    median_response_tokens = (
        round(statistics.median(task_resp_tokens), 2) if task_resp_tokens else 0.0
    )
    mcp_stage_tokens = sum(
        s.response_tokens for t in tasks for s in t.stages if s.surface == "mcp"
    )
    mcp_stage_bytes = sum(
        s.response_bytes for t in tasks for s in t.stages if s.surface == "mcp"
    )
    cli_stage_tokens = sum(
        s.response_tokens for t in tasks for s in t.stages if s.surface == "cli"
    )
    cli_stage_bytes = sum(
        s.response_bytes for t in tasks for s in t.stages if s.surface == "cli"
    )

    core_schema = next((s for s in server_schemas if s.server == "forma-mcp"), None)
    core_mcp_schema_tokens = core_schema.tokens if core_schema is not None else None
    core_mcp_within_ceiling = (
        bool(
            core_schema is not None
            and core_schema.within_ceiling
            and core_schema.tokens <= CORE_MCP_O200K_CEILING
        )
        if core_schema is not None
        else False
    )
    all_mcp_schemas_within_ceiling = all(
        s.within_ceiling and (s.ceiling_tokens is None or s.tokens <= s.ceiling_tokens)
        for s in server_schemas
    ) and (core_schema is None or core_mcp_within_ceiling)

    track_order: list[str] = []
    for t in tasks:
        if t.track not in track_order:
            track_order.append(t.track)

    tracks_summary: dict[str, dict[str, Any]] = {}
    for track_name in track_order:
        group = [t for t in tasks if t.track == track_name]
        g_passed = sum(1 for t in group if t.passed)
        g_total = len(group)
        g_lat = [t.wall_ms for t in group]
        tracks_summary[track_name] = {
            "passed": g_passed,
            "total": g_total,
            "first_pass_rate_pct": round((g_passed / g_total) * 100.0, 2) if g_total else 0.0,
            "total_wall_ms": round(sum(g_lat), 2),
            "median_wall_ms": round(statistics.median(g_lat), 2) if g_lat else 0.0,
            "response_tokens": sum(t.response_tokens for t in group),
            "response_bytes": sum(t.response_bytes for t in group),
        }

    passed_gate = bool(
        preflight.ok
        and tasks_total > 0
        and tasks_passed == tasks_total
        and all_mcp_schemas_within_ceiling
        and (core_schema is None or core_mcp_within_ceiling)
    )

    return {
        "schema": REPORT_SCHEMA,
        "offline": True,
        "forma_version": preflight.forma_version,
        "tokenizer": tokenizer.to_metadata(),
        "preflight": preflight.to_dict(),
        "summary": {
            "passed_gate": passed_gate,
            "tasks_passed": tasks_passed,
            "tasks_total": tasks_total,
            "first_pass_rate": round(first_pass_rate, 6),
            "first_pass_rate_pct": first_pass_rate_pct,
            "total_task_wall_ms": total_task_wall_ms,
            "median_task_wall_ms": median_task_wall_ms,
            "total_stage_count": total_stage_count,
            "total_response_tokens": total_response_tokens,
            "total_response_bytes": total_response_bytes,
            "mcp_response_tokens": mcp_stage_tokens,
            "mcp_response_bytes": mcp_stage_bytes,
            "cli_response_tokens": cli_stage_tokens,
            "cli_response_bytes": cli_stage_bytes,
            "median_task_response_tokens": median_response_tokens,
            "core_mcp_schema_tokens": core_mcp_schema_tokens,
            "core_mcp_ceiling_tokens": CORE_MCP_O200K_CEILING,
            "core_mcp_within_ceiling": core_mcp_within_ceiling,
            "all_mcp_schemas_within_ceiling": all_mcp_schemas_within_ceiling,
        },
        "tracks": tracks_summary,
        "token_budgets": {
            "tokenizer": tokenizer.to_metadata(),
            "mcp_servers": [s.to_dict() for s in server_schemas],
            "zero_shot_specs": [b.to_dict() for b in spec_budgets],
            "mcp_responses_total_tokens": mcp_stage_tokens,
            "mcp_responses_total_bytes": mcp_stage_bytes,
            "cli_responses_total_tokens": cli_stage_tokens,
            "cli_responses_total_bytes": cli_stage_bytes,
            "task_responses_total_tokens": total_response_tokens,
            "task_responses_total_bytes": total_response_bytes,
        },
        "tasks": [t.to_dict() for t in tasks],
    }


def render_markdown_summary(report: Mapping[str, Any]) -> str:
    """Render a compact release-gate Markdown summary for stdout or `--md-out`."""
    summary = report["summary"]
    tokenizer = report["tokenizer"]
    preflight = report["preflight"]
    token_budgets = report["token_budgets"]

    gate_label = "PASS" if summary["passed_gate"] else "FAIL"
    ver = report.get("forma_version") or "unknown"
    tok_mode = "exact" if tokenizer.get("exact") else "offline-fallback"
    rate_str = f"{summary['tasks_passed']}/{summary['tasks_total']} ({summary['first_pass_rate_pct']:.1f}%)"

    lines: list[str] = [
        f"# Forma Offline Engineering-Simulation E2E Benchmark ({gate_label})",
        "",
        f"- **Forma version:** `{ver}` | **Offline:** `{report.get('offline')}` | "
        f"**Preflight (`forma doctor --json`):** `{'ok' if preflight.get('ok') else 'fail'}` ({preflight.get('wall_ms', 0.0):.1f} ms)",
        f"- **Tokenizer:** `{tokenizer.get('backend')}` (`{tok_mode}`)",
        f"- **First-pass success rate:** **{rate_str}**",
        f"- **Task latency:** total `{summary['total_task_wall_ms']:.1f} ms`, median `{summary['median_task_wall_ms']:.1f} ms` ({summary['total_stage_count']} stages)",
        f"- **Response tokens:** MCP compact `{summary['mcp_response_tokens']}` ({summary['mcp_response_bytes']} B), "
        f"CLI `--json`/text `{summary['cli_response_tokens']}` ({summary['cli_response_bytes']} B), "
        f"all stages `{summary['total_response_tokens']}`",
    ]

    core_tok = summary.get("core_mcp_schema_tokens")
    if core_tok is not None:
        core_status = "PASS" if summary.get("core_mcp_within_ceiling") else "FAIL"
        lines.append(
            f"- **Core `forma-mcp` ADR-0006 ceiling:** `{core_tok} / <= {summary['core_mcp_ceiling_tokens']}` tokens ({core_status})"
        )

    tracks = report.get("tracks", {})
    if tracks:
        lines.extend(
            [
                "",
                "## Track Summary",
                "",
                "| Track | Pass | Rate | Total ms | Median ms | Response Tokens |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for track_name, info in tracks.items():
            lines.append(
                f"| `{track_name}` | {info['passed']}/{info['total']} | {info['first_pass_rate_pct']:.1f}% | "
                f"{info['total_wall_ms']:.1f} | {info['median_wall_ms']:.1f} | {info['response_tokens']} |"
            )

    tasks = report.get("tasks", [])
    if tasks:
        lines.extend(
            [
                "",
                "## Task Breakdown",
                "",
                "| Task | Track | Surface | Status | Wall ms | Stages | Response Tokens |",
                "|---|---|---|---|---:|---:|---:|",
            ]
        )
        for t in tasks:
            status = "PASS" if t["passed"] else "FAIL"
            lines.append(
                f"| `{t['task_id']}` | `{t['track']}` | `{t['surface']}` | {status} | "
                f"{t['wall_ms']:.1f} | {t['stage_count']} | {t['response_tokens']} |"
            )

        stage_rows = [
            (t["task_id"], s)
            for t in tasks
            for s in t.get("stages", [])
            if isinstance(s, dict)
        ]
        if stage_rows:
            lines.extend(
                [
                    "",
                    "## Stage Latency & Response Tokens",
                    "",
                    "| Task | Stage | Surface | Binary | Status | Wall ms | Response Tokens |",
                    "|---|---|---|---|---|---:|---:|",
                ]
            )
            for task_id, st in stage_rows:
                st_ok = "PASS" if st.get("ok") else "FAIL"
                lines.append(
                    f"| `{task_id}` | `{st['stage']}` | `{st['surface']}` | `{st['binary']}` | "
                    f"{st_ok} | {st['wall_ms']:.1f} | {st['response_tokens']} |"
                )

    mcp_servers = token_budgets.get("mcp_servers", [])
    if mcp_servers:
        lines.extend(
            [
                "",
                "## MCP Tool-Schema Token Budgets (`tools/list`)",
                "",
                "| Server | Tools | Compact Bytes | Tokens | Ceiling | Status | Probe ms |",
                "|---|---:|---:|---:|---:|---|---:|",
            ]
        )
        for srv in mcp_servers:
            ceil_str = f"<= {srv['ceiling_tokens']}" if srv["ceiling_tokens"] is not None else "-"
            st = "PASS" if srv["within_ceiling"] else "FAIL"
            lines.append(
                f"| `{srv['server']}` | {srv['tool_count']} | {srv['compact_bytes']} | "
                f"{srv['tokens']} | {ceil_str} | {st} | {srv['probe_ms']:.1f} |"
            )

    zero_specs = token_budgets.get("zero_shot_specs", [])
    if zero_specs:
        lines.extend(
            [
                "",
                "## Zero-Shot Spec Token Budgets",
                "",
                "| Spec | Surface | Bytes | Tokens | Wall ms |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for sp in zero_specs:
            lines.append(
                f"| `{sp['name']}` | `{sp['surface']}` | {sp['bytes']} | {sp['tokens']} | {sp['wall_ms']:.1f} |"
            )

    failed_tasks = [t for t in tasks if not t["passed"]]
    if failed_tasks:
        lines.extend(["", "## Failures", ""])
        for t in failed_tasks:
            errs = "; ".join(t.get("errors", [])) or "unspecified failure"
            lines.append(f"- `{t['task_id']}`: {errs}")

    lines.append("")
    return "\n".join(lines)


class StdioMcpClient:
    """Pure-stdlib line-delimited JSON-RPC 2.0 client for Forma MCP stdio servers."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Optional[Path] = None,
        timeout: float = 30.0,
    ) -> None:
        self.cmd = [str(c) for c in cmd]
        self.cwd = Path(cwd) if cwd is not None else REPO_ROOT
        self.timeout = timeout
        self.proc: Optional[subprocess.Popen[str]] = None
        self._stdout_queue: queue.Queue[Optional[str]] = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None
        self._eof = False
        self._next_id = 1

    @staticmethod
    def _pump_stdout(stream: Any, out_queue: queue.Queue[Optional[str]]) -> None:
        try:
            while True:
                line = stream.readline()
                if line == "":
                    break
                out_queue.put(line.rstrip("\r\n"))
        except (OSError, ValueError):
            pass
        finally:
            out_queue.put(None)

    def __enter__(self) -> "StdioMcpClient":
        self._stdout_queue = queue.Queue()
        self._eof = False
        self.proc = subprocess.Popen(
            self.cmd,
            cwd=str(self.cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert self.proc.stdout is not None
        self._reader_thread = threading.Thread(
            target=self._pump_stdout,
            args=(self.proc.stdout, self._stdout_queue),
            daemon=True,
        )
        self._reader_thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
            if self._reader_thread is not None:
                self._reader_thread.join(timeout=2.0)
                self._reader_thread = None
            for stream in (self.proc.stdout, self.proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass

    def _read_line(self, timeout: Optional[float] = None) -> Optional[str]:
        if self._eof:
            return None
        wait = self.timeout if timeout is None else timeout
        try:
            item = self._stdout_queue.get(timeout=wait)
        except queue.Empty:
            return None
        if item is None:
            self._eof = True
            return None
        return item

    def request(self, method: str, params: Optional[dict[str, Any]] = None) -> tuple[dict[str, Any], float]:
        assert self.proc is not None and self.proc.stdin is not None
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        line = self._read_line()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if line is None:
            stderr_txt = ""
            if self.proc.stderr is not None:
                try:
                    stderr_txt = self.proc.stderr.read()
                except OSError:
                    pass
            raise RuntimeError(
                f"EOF or timeout waiting for MCP response to {method!r} from {self.cmd}: {stderr_txt}"
            )
        parsed = json.loads(line)
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Non-object JSON-RPC response from {self.cmd}: {line!r}")
        return parsed, wall_ms

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()

    def initialize(self) -> tuple[dict[str, Any], float]:
        resp, wall_ms = self.request(
            "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}}
        )
        self.notify("notifications/initialized")
        return resp, wall_ms

    def list_tools(self) -> tuple[list[dict[str, Any]], float]:
        resp, wall_ms = self.request("tools/list", {})
        tools = resp.get("result", {}).get("tools")
        if not isinstance(tools, list):
            raise RuntimeError(f"Invalid tools/list response from {self.cmd}: {resp}")
        return tools, wall_ms

    def call_tool(
        self, name: str, arguments: Optional[dict[str, Any]] = None
    ) -> tuple[bool, str, float]:
        resp, wall_ms = self.request(
            "tools/call", {"name": name, "arguments": arguments or {}}
        )
        if "error" in resp:
            return True, json.dumps(resp["error"], separators=(",", ":")), wall_ms
        result = resp.get("result", {})
        is_error = bool(result.get("isError", False))
        content = result.get("content", [])
        text_parts: list[str] = []
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    text_parts.append(item["text"])
        return is_error, "\n".join(text_parts), wall_ms


def _run_cli(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    stdin_text: Optional[str] = None,
    timeout: float = 60.0,
) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd is not None else None,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, proc.stdout, proc.stderr, wall_ms


def _stage_from_text(
    stage: str,
    surface: str,
    binary: str,
    ok: bool,
    wall_ms: float,
    text: str,
    tokenizer: TokenCounter,
    detail: str = "",
) -> StageResult:
    raw_bytes = len(text.encode("utf-8"))
    toks = tokenizer.count_text(text)
    return StageResult(
        stage=stage,
        surface=surface,
        binary=binary,
        ok=ok,
        wall_ms=wall_ms,
        response_bytes=raw_bytes,
        response_tokens=toks,
        detail=detail,
    )


def _finalize_task(
    task_id: str,
    track: str,
    surface: str,
    title: str,
    stages: list[StageResult],
    checks: list[str],
    errors: list[str],
    wall_ms: float,
) -> TaskResult:
    passed = (len(errors) == 0) and bool(stages) and all(s.ok for s in stages)
    return TaskResult(
        task_id=task_id,
        track=track,
        surface=surface,
        title=title,
        passed=passed,
        wall_ms=wall_ms,
        response_bytes=sum(s.response_bytes for s in stages),
        response_tokens=sum(s.response_tokens for s in stages),
        stages=stages,
        checks=checks,
        errors=errors,
    )


# ---------------------------------------------------------------------------
# Reference Case Specs & Modeling Scripts (deterministic, strictly offline)
# ---------------------------------------------------------------------------

CFD_HEATED_DUCT_TOML = """\
name = "bench_heated_duct"
geometry = '''
duct = box(0.24, 0.04, 0.04)
  | tag("inlet", faces="min_x")
  | tag("outlet", faces="max_x")
'''
fluid = "water"

[thermal]
enabled = true
initial_temperature = 300.0

[[patches]]
name = "inlet"
kind = "inlet"
hook = "inlet_profile"
temperature = 300.0

[[patches]]
name = "outlet"
kind = "outlet"
pressure = 0.0

[[hooks]]
name = "inlet_profile"
target = "boundary_profile"
field = "velocity"
patch = "inlet"
baseline = "2.25 * u_avg * max(0.0, (1.0 - (y / half_w) * (y / half_w)) * (1.0 - (z / half_w) * (z / half_w)))"
[hooks.params]
u_avg = 0.015
half_w = 0.02

[[hooks]]
name = "core_heater"
target = "volumetric_source"
field = "heat_source"
baseline = "q_base"
[hooks.params]
q_base = 500000.0

[mesh]
strategy = "structured"
divisions = [10, 6, 6]

[solver]
max_iterations = 400
residual_tolerance = 1e-5
relaxation_u = 0.7
relaxation_p = 0.3
relaxation_t = 0.85

[export]
stl = true
fluent = true
openfoam = true
mpi_ranks = 2
"""

FEA_CANTILEVER_TOML = """\
name = "bench_cantilever_c3d10"
geometry = '''
units("mm")
beam = box(100, 10, 10)
  | tag("root", faces="min_x")
  | tag("tip", faces="max_x")
'''
material = "al_6061_t6"

[mesh]
strategy = "tet"
order = "quadratic"
target_edge_length = 0.008

[bc.root]
fixed = true

[bc.tip]
force = [0.0, 0.0, -250.0]

[export]
calculix = true
stl = true
"""

BRACKET_FORMA_SCRIPT = """\
units("mm")
bracket = box(40, 16, 12) | rot(0, 90, 0)
"""


def probe_mcp_server_schemas(
    binaries: Mapping[str, str], tokenizer: TokenCounter
) -> list[ServerSchemaBudget]:
    """Measure live `tools/list` schema token budgets across all 4 MCP servers."""
    specs: list[tuple[str, list[str], Optional[int]]] = [
        ("forma-mcp", [binaries["forma-mcp"]], CORE_MCP_O200K_CEILING),
        ("forma-print", [binaries["forma-print"], "--mcp"], None),
        ("forma-cfd", [binaries["forma-cfd"], "--mcp"], None),
        ("forma-fea", [binaries["forma-fea"], "--mcp"], FEA_MCP_O200K_CEILING),
    ]
    results: list[ServerSchemaBudget] = []
    for name, cmd, ceiling in specs:
        t0 = time.perf_counter()
        with StdioMcpClient(cmd, timeout=20.0) as client:
            client.initialize()
            tools, _ = client.list_tools()
        probe_ms = (time.perf_counter() - t0) * 1000.0
        compact = json.dumps(tools, separators=(",", ":"), ensure_ascii=False)
        compact_bytes = len(compact.encode("utf-8"))
        tokens = tokenizer.count_text(compact)
        tool_names = [
            str(t.get("name")) for t in tools if isinstance(t, dict) and t.get("name")
        ]
        within = True if ceiling is None else (tokens <= ceiling)
        results.append(
            ServerSchemaBudget(
                server=name,
                tool_count=len(tool_names),
                tools=tool_names,
                compact_bytes=compact_bytes,
                tokens=tokens,
                ceiling_tokens=ceiling,
                within_ceiling=within,
                probe_ms=probe_ms,
            )
        )
    return results


def probe_zero_shot_specs(
    binaries: Mapping[str, str], tokenizer: TokenCounter
) -> list[SpecBudget]:
    """Measure zero-shot `spec` token budgets via CLI and MCP `*_inspect(spec=true)`."""
    budgets: list[SpecBudget] = []

    cli_probes: list[tuple[str, list[str]]] = [
        ("forma spec", [binaries["forma"], "spec"]),
        ("forma-cfd spec", [binaries["forma-cfd"], "spec"]),
        ("forma-fea spec", [binaries["forma-fea"], "spec"]),
        ("forma-fea spec --presets", [binaries["forma-fea"], "spec", "--presets"]),
    ]
    for label, cmd in cli_probes:
        rc, stdout, stderr, wall_ms = _run_cli(cmd, timeout=20.0)
        if rc != 0 or not stdout.strip():
            raise RuntimeError(f"Spec probe {label!r} failed (rc={rc}): {stderr}")
        budgets.append(
            SpecBudget(
                name=label,
                surface="cli",
                bytes=len(stdout.encode("utf-8")),
                tokens=tokenizer.count_text(stdout),
                wall_ms=wall_ms,
            )
        )

    mcp_probes: list[tuple[str, list[str], str]] = [
        ("cfd_inspect(spec=true)", [binaries["forma-cfd"], "--mcp"], "cfd_inspect"),
        ("fea_inspect(spec=true)", [binaries["forma-fea"], "--mcp"], "fea_inspect"),
    ]
    for label, cmd, tool_name in mcp_probes:
        with StdioMcpClient(cmd, timeout=20.0) as client:
            client.initialize()
            is_err, text, wall_ms = client.call_tool(tool_name, {"spec": True})
        if is_err or not text.strip():
            raise RuntimeError(f"MCP spec probe {label!r} failed: {text}")
        budgets.append(
            SpecBudget(
                name=label,
                surface="mcp",
                bytes=len(text.encode("utf-8")),
                tokens=tokenizer.count_text(text),
                wall_ms=wall_ms,
            )
        )

    return budgets


# ---------------------------------------------------------------------------
# Track 1: CFD Tasks (CLI + MCP)
# ---------------------------------------------------------------------------


def _verify_cfd_run_summary(summary: dict[str, Any], checks: list[str], errors: list[str]) -> None:
    if not summary.get("converged"):
        errors.append("CFD Screening Solver did not converge")
    else:
        checks.append(f"converged in {summary.get('iterations')} iters")

    mass_imb = summary.get("mass_imbalance_pct")
    if not isinstance(mass_imb, (int, float)) or not math.isfinite(mass_imb) or abs(mass_imb) >= 1.0:
        errors.append(f"CFD mass imbalance out of bounds: {mass_imb}")
    else:
        checks.append(f"mass_imbalance_pct={mass_imb:.4f}%")

    dp = summary.get("pressure_drop_pa")
    if not isinstance(dp, (int, float)) or not math.isfinite(dp) or dp <= 0.0:
        errors.append(f"CFD pressure_drop_pa expected > 0, got {dp}")
    else:
        checks.append(f"pressure_drop_pa={dp:.3f}")

    t_out = summary.get("bulk_outlet_temp_k")
    if not isinstance(t_out, (int, float)) or not math.isfinite(t_out) or t_out <= 300.2:
        errors.append(f"CFD bulk_outlet_temp_k expected > 300.2 K, got {t_out}")
    else:
        checks.append(f"bulk_outlet_temp_k={t_out:.2f} K")

    e_imb = summary.get("energy_imbalance_pct")
    if e_imb is not None:
        if not isinstance(e_imb, (int, float)) or not math.isfinite(e_imb) or abs(e_imb) >= 5.0:
            errors.append(f"CFD energy_imbalance_pct out of bounds: {e_imb}")
        else:
            checks.append(f"energy_imbalance_pct={e_imb:.3f}%")


def _task_cfd_cli(
    binaries: Mapping[str, str], work_dir: Path, tokenizer: TokenCounter
) -> TaskResult:
    t0 = time.perf_counter()
    stages: list[StageResult] = []
    checks: list[str] = []
    errors: list[str] = []

    case_path = work_dir / "heated_duct.toml"
    out_dir = work_dir / "out"
    case_path.write_text(CFD_HEATED_DUCT_TOML, encoding="utf-8")

    # Stage 1: zero-shot spec
    rc, stdout, stderr, ms = _run_cli([binaries["forma-cfd"], "spec"])
    ok1 = rc == 0 and "# forma-cfd" in stdout
    stages.append(_stage_from_text("spec", "cli", "forma-cfd", ok1, ms, stdout, tokenizer))
    if not ok1:
        errors.append(f"forma-cfd spec failed (rc={rc}): {stderr.strip()}")

    # Stage 2: inspect --mesh --json
    rc, stdout, stderr, ms = _run_cli(
        [binaries["forma-cfd"], "inspect", str(case_path), "--mesh", "--json"]
    )
    ok2 = False
    if rc == 0:
        try:
            insp = json.loads(stdout)
            ok2 = (
                bool(insp.get("ok"))
                and insp.get("mesh", {}).get("status") == "ready"
            )
            if ok2:
                checks.append("inspect mesh=ready")
            else:
                errors.append(f"forma-cfd inspect unexpected payload: {stdout[:200]}")
        except json.JSONDecodeError as exc:
            errors.append(f"forma-cfd inspect invalid JSON: {exc}")
    else:
        errors.append(f"forma-cfd inspect failed (rc={rc}): {stderr.strip()}")
    stages.append(_stage_from_text("inspect", "cli", "forma-cfd", ok2, ms, stdout, tokenizer))

    # Stage 3: run --no-charts --json
    rc, stdout, stderr, ms = _run_cli(
        [
            binaries["forma-cfd"],
            "run",
            str(case_path),
            "--out-dir",
            str(out_dir),
            "--no-charts",
            "--json",
        ]
    )
    ok3 = False
    if rc == 0:
        try:
            rep = json.loads(stdout)
            status = rep.get("status")
            mesh_q = rep.get("mesh", {}).get("quality", {})
            base = rep.get("baseline")
            if status not in ("ok", "warn"):
                errors.append(f"CFD CLI status={status}")
            if not mesh_q.get("passed_gate"):
                errors.append("CFD Volume Mesh quality gate failed")
            if isinstance(base, dict):
                _verify_cfd_run_summary(base, checks, errors)
            else:
                errors.append("CFD CLI report missing baseline summary")
            if not (out_dir / "baseline_summary.json").is_file():
                errors.append("CFD CLI missing baseline_summary.json artifact")
            else:
                checks.append("baseline_summary.json emitted")
            ok3 = len(errors) == 0
        except json.JSONDecodeError as exc:
            errors.append(f"forma-cfd run invalid JSON: {exc}")
    else:
        errors.append(f"forma-cfd run failed (rc={rc}): {stderr.strip()}")
    stages.append(_stage_from_text("run", "cli", "forma-cfd", ok3, ms, stdout, tokenizer))

    return _finalize_task(
        "cfd_cli_heated_duct",
        "cfd",
        "cli",
        "CFD CLI heated duct (spec -> inspect -> run)",
        stages,
        checks,
        errors,
        (time.perf_counter() - t0) * 1000.0,
    )


def _task_cfd_mcp(
    binaries: Mapping[str, str], work_dir: Path, tokenizer: TokenCounter
) -> TaskResult:
    t0 = time.perf_counter()
    stages: list[StageResult] = []
    checks: list[str] = []
    errors: list[str] = []
    out_dir = work_dir / "out"

    with StdioMcpClient([binaries["forma-cfd"], "--mcp"], cwd=work_dir, timeout=60.0) as client:
        client.initialize()

        # Stage 1: cfd_inspect(spec=true)
        is_err, text, ms = client.call_tool("cfd_inspect", {"spec": True})
        ok1 = (not is_err) and ("# forma-cfd" in text)
        stages.append(
            _stage_from_text("cfd_inspect(spec)", "mcp", "forma-cfd", ok1, ms, text, tokenizer)
        )
        if not ok1:
            errors.append(f"cfd_inspect(spec=true) failed: {text[:200]}")

        # Stage 2: cfd_inspect(case, mesh=true)
        is_err, text, ms = client.call_tool(
            "cfd_inspect", {"case": CFD_HEATED_DUCT_TOML, "mesh": True}
        )
        ok2 = (
            (not is_err)
            and (not text.lstrip().startswith("{"))
            and ("OK case=bench_heated_duct" in text)
            and ("mesh=ready" in text)
        )
        stages.append(
            _stage_from_text("cfd_inspect(mesh)", "mcp", "forma-cfd", ok2, ms, text, tokenizer)
        )
        if not ok2:
            errors.append(f"cfd_inspect(mesh=true) unexpected response: {text[:200]}")
        else:
            checks.append("compact cfd_inspect mesh=ready")

        # Stage 3: cfd_run(case, out_dir, charts=false, export=true)
        is_err, text, ms = client.call_tool(
            "cfd_run",
            {
                "case": CFD_HEATED_DUCT_TOML,
                "out_dir": str(out_dir),
                "charts": False,
                "export": True,
            },
        )
        ok3 = (
            (not is_err)
            and (not text.lstrip().startswith("{"))
            and ("CFD OK" in text or "CFD WARN" in text)
        )
        if not ok3:
            errors.append(f"cfd_run compact response failed: {text[:240]}")
        summary_file = out_dir / "baseline_summary.json"
        if not summary_file.is_file():
            errors.append("cfd_run did not write baseline_summary.json")
            ok3 = False
        else:
            summary_data = json.loads(summary_file.read_text(encoding="utf-8"))
            _verify_cfd_run_summary(summary_data, checks, errors)
            ok3 = ok3 and len(errors) == 0
        stages.append(_stage_from_text("cfd_run", "mcp", "forma-cfd", ok3, ms, text, tokenizer))

    return _finalize_task(
        "cfd_mcp_heated_duct",
        "cfd",
        "mcp",
        "CFD MCP heated duct (cfd_inspect -> cfd_run)",
        stages,
        checks,
        errors,
        (time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# Track 2: FEA Tasks (CLI + MCP)
# ---------------------------------------------------------------------------


def _verify_fea_cantilever_report(
    rep: dict[str, Any], checks: list[str], errors: list[str]
) -> None:
    if rep.get("status") not in ("ok", "warn"):
        errors.append(f"FEA status={rep.get('status')}")
    mesh = rep.get("mesh", {})
    if mesh.get("status") != "ready":
        errors.append(f"FEA mesh status={mesh.get('status')}")
    elem_kind = str(mesh.get("element_kind", "")).lower()
    if "c3d10" not in elem_kind:
        errors.append(f"expected C3D10 element mesh, got {mesh.get('element_kind')}")
    else:
        checks.append("C3D10 element mesh ready")

    solve = rep.get("solve")
    if not isinstance(solve, dict):
        errors.append("FEA report missing solve summary")
        return

    disp = solve.get("max_disp_mm")
    if not isinstance(disp, (int, float)) or not (0.05 < disp < 5.0):
        errors.append(f"FEA cantilever max_disp_mm out of expected range (0.05..5.0): {disp}")
    else:
        checks.append(f"max_disp_mm={disp:.4f}")

    vm = solve.get("max_vm_mpa")
    if not isinstance(vm, (int, float)) or vm <= 1.0:
        errors.append(f"FEA max_vm_mpa expected > 1 MPa, got {vm}")
    else:
        checks.append(f"max_vm_mpa={vm:.2f}")

    sf = solve.get("envelope", {}).get("min_safety_factor_xy")
    if not isinstance(sf, (int, float)) or sf <= 1.0:
        errors.append(f"FEA min_safety_factor_xy expected > 1.0, got {sf}")
    else:
        checks.append(f"min_sf={sf:.2f}")

    inp_lint = rep.get("inp_lint")
    if not isinstance(inp_lint, dict) or not inp_lint.get("passed"):
        errors.append(f"FEA exported CalculiX .inp failed automatic lint: {inp_lint}")
    else:
        checks.append("CalculiX .inp lint passed")


def _task_fea_cli(
    binaries: Mapping[str, str], work_dir: Path, tokenizer: TokenCounter
) -> TaskResult:
    t0 = time.perf_counter()
    stages: list[StageResult] = []
    checks: list[str] = []
    errors: list[str] = []

    case_path = work_dir / "cantilever.toml"
    out_dir = work_dir / "out"
    case_path.write_text(FEA_CANTILEVER_TOML, encoding="utf-8")

    # Stage 1: spec
    rc, stdout, stderr, ms = _run_cli([binaries["forma-fea"], "spec"])
    ok1 = rc == 0 and "# forma-fea" in stdout and "print_handoff" in stdout
    stages.append(_stage_from_text("spec", "cli", "forma-fea", ok1, ms, stdout, tokenizer))
    if not ok1:
        errors.append(f"forma-fea spec failed (rc={rc}): {stderr.strip()}")

    # Stage 2: inspect --mesh --json
    rc, stdout, stderr, ms = _run_cli(
        [binaries["forma-fea"], "inspect", str(case_path), "--mesh", "--json"]
    )
    ok2 = False
    if rc == 0:
        try:
            insp = json.loads(stdout)
            ok2 = bool(insp.get("ok")) and insp.get("mesh", {}).get("status") == "ready"
            if ok2:
                checks.append("inspect C3D10 mesh ready")
            else:
                errors.append(f"forma-fea inspect unexpected payload: {stdout[:200]}")
        except json.JSONDecodeError as exc:
            errors.append(f"forma-fea inspect invalid JSON: {exc}")
    else:
        errors.append(f"forma-fea inspect failed (rc={rc}): {stderr.strip()}")
    stages.append(_stage_from_text("inspect", "cli", "forma-fea", ok2, ms, stdout, tokenizer))

    # Stage 3: run --export-calculix --no-charts --json
    rc, stdout, stderr, ms = _run_cli(
        [
            binaries["forma-fea"],
            "run",
            str(case_path),
            "--out-dir",
            str(out_dir),
            "--export-calculix",
            "--no-charts",
            "--json",
        ]
    )
    inp_path = out_dir / "calculix" / "bench_cantilever_c3d10.inp"
    ok3 = False
    if rc == 0:
        try:
            rep = json.loads(stdout)
            _verify_fea_cantilever_report(rep, checks, errors)
            if not (out_dir / "fea_report.json").is_file():
                errors.append("forma-fea run missing fea_report.json")
            if not inp_path.is_file():
                errors.append(f"forma-fea run missing CalculiX .inp at {inp_path.name}")
            ok3 = len(errors) == 0
        except json.JSONDecodeError as exc:
            errors.append(f"forma-fea run invalid JSON: {exc}")
    else:
        errors.append(f"forma-fea run failed (rc={rc}): {stderr.strip()}")
    stages.append(_stage_from_text("run", "cli", "forma-fea", ok3, ms, stdout, tokenizer))

    # Stage 4: standalone lint-inp --json
    if inp_path.is_file():
        rc, stdout, stderr, ms = _run_cli(
            [binaries["forma-fea"], "lint-inp", str(inp_path), "--json"]
        )
        ok4 = False
        if rc == 0:
            try:
                lint_rep = json.loads(stdout)
                ok4 = bool(lint_rep.get("passed")) and lint_rep.get("error_count") == 0
                if ok4:
                    checks.append("standalone lint-inp 0 errors")
                else:
                    errors.append(f"lint-inp failed: {stdout[:200]}")
            except json.JSONDecodeError as exc:
                errors.append(f"lint-inp invalid JSON: {exc}")
        else:
            errors.append(f"forma-fea lint-inp failed (rc={rc}): {stderr.strip()}")
        stages.append(_stage_from_text("lint-inp", "cli", "forma-fea", ok4, ms, stdout, tokenizer))

    return _finalize_task(
        "fea_cli_cantilever_c3d10",
        "fea",
        "cli",
        "FEA CLI C3D10 cantilever (spec -> inspect -> run -> lint-inp)",
        stages,
        checks,
        errors,
        (time.perf_counter() - t0) * 1000.0,
    )


def _task_fea_mcp(
    binaries: Mapping[str, str], work_dir: Path, tokenizer: TokenCounter
) -> TaskResult:
    t0 = time.perf_counter()
    stages: list[StageResult] = []
    checks: list[str] = []
    errors: list[str] = []
    out_dir = work_dir / "out"
    inp_path = out_dir / "calculix" / "bench_cantilever_c3d10.inp"

    with StdioMcpClient([binaries["forma-fea"], "--mcp"], cwd=work_dir, timeout=60.0) as client:
        client.initialize()

        # Stage 1: fea_inspect(spec=true)
        is_err, text, ms = client.call_tool("fea_inspect", {"spec": True})
        ok1 = (not is_err) and ("# forma-fea" in text) and ("Solid Presets" in text)
        stages.append(
            _stage_from_text("fea_inspect(spec)", "mcp", "forma-fea", ok1, ms, text, tokenizer)
        )
        if not ok1:
            errors.append(f"fea_inspect(spec=true) failed: {text[:200]}")

        # Stage 2: fea_inspect(case, mesh=true)
        is_err, text, ms = client.call_tool(
            "fea_inspect", {"case": FEA_CANTILEVER_TOML, "mesh": True}
        )
        ok2 = (
            (not is_err)
            and (not text.lstrip().startswith("{"))
            and ("bench_cantilever_c3d10" in text)
            and ("C3D10" in text)
        )
        stages.append(
            _stage_from_text("fea_inspect(mesh)", "mcp", "forma-fea", ok2, ms, text, tokenizer)
        )
        if not ok2:
            errors.append(f"fea_inspect(mesh=true) unexpected response: {text[:200]}")
        else:
            checks.append("compact fea_inspect C3D10")

        # Stage 3: fea_run(case, out_dir, export=true)
        is_err, text, ms = client.call_tool(
            "fea_run",
            {"case": FEA_CANTILEVER_TOML, "out_dir": str(out_dir), "export": True},
        )
        ok3 = (
            (not is_err)
            and (not text.lstrip().startswith("{"))
            and ("FEA OK" in text or "FEA WARN" in text)
            and ("SF" in text)
        )
        if not ok3:
            errors.append(f"fea_run compact response failed: {text[:240]}")
        rep_path = out_dir / "fea_report.json"
        if not rep_path.is_file():
            errors.append("fea_run did not write fea_report.json")
            ok3 = False
        else:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            _verify_fea_cantilever_report(rep, checks, errors)
            ok3 = ok3 and len(errors) == 0
        stages.append(_stage_from_text("fea_run", "mcp", "forma-fea", ok3, ms, text, tokenizer))

        # Stage 4: fea_lint_inp(source=<inp>)
        if inp_path.is_file():
            is_err, text, ms = client.call_tool("fea_lint_inp", {"source": str(inp_path)})
            ok4 = (not is_err) and ("0 error(s)" in text)
            stages.append(
                _stage_from_text("fea_lint_inp", "mcp", "forma-fea", ok4, ms, text, tokenizer)
            )
            if not ok4:
                errors.append(f"fea_lint_inp failed: {text[:200]}")
            else:
                checks.append("fea_lint_inp 0 errors")
        else:
            errors.append("fea_run did not emit CalculiX .inp file")

    return _finalize_task(
        "fea_mcp_cantilever_c3d10",
        "fea",
        "mcp",
        "FEA MCP C3D10 cantilever (fea_inspect -> fea_run -> fea_lint_inp)",
        stages,
        checks,
        errors,
        (time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# Track 3: Print-to-FEA Handoff Tasks (CLI chain, MCP chain, Negative Guardrail)
# ---------------------------------------------------------------------------


def _verify_fdm_handoff_report(
    rep: dict[str, Any],
    expected_material_id: str,
    expected_preset: str,
    checks: list[str],
    errors: list[str],
) -> None:
    solve = rep.get("solve", {})
    if solve.get("material_name") != expected_preset:
        errors.append(
            f"expected material_name={expected_preset!r}, got {solve.get('material_name')!r}"
        )
    if not solve.get("is_fdm"):
        errors.append("expected is_fdm=true on shared FDM handoff solve")
    if solve.get("print_axis") != "z":
        errors.append(f"expected print_axis='z', got {solve.get('print_axis')!r}")
    if rep.get("binding", {}).get("source_unit") != "mm":
        errors.append(f"expected source_unit='mm', got {rep.get('binding', {}).get('source_unit')!r}")

    trace = rep.get("print_handoff", {})
    if trace.get("schema") != "forma.print-handoff.v1":
        errors.append(f"missing print_handoff v1 trace: {trace}")
    if trace.get("material_id") != expected_material_id:
        errors.append(
            f"expected handoff material_id={expected_material_id!r}, got {trace.get('material_id')!r}"
        )

    env = solve.get("envelope", {})
    sf_xy = env.get("min_safety_factor_xy")
    sf_z = env.get("min_safety_factor_z")
    if not isinstance(sf_xy, (int, float)) or not isinstance(sf_z, (int, float)):
        errors.append(f"missing dual SF_xy/SF_z in envelope: {env}")
    elif sf_xy <= 0.0 or sf_z <= 0.0:
        errors.append(f"non-positive SF_xy={sf_xy} / SF_z={sf_z}")
    elif not (sf_z < sf_xy):
        errors.append(f"Z-tension expected interlayer SF_z ({sf_z}) < SF_xy ({sf_xy})")
    else:
        checks.append(f"dual SF_xy={sf_xy:.2f} > SF_z={sf_z:.2f}")

    warnings = solve.get("warnings", [])
    if not any(isinstance(w, dict) and w.get("kind") == "fdm_anisotropy" for w in warnings):
        errors.append(f"missing mandatory fdm_anisotropy warning: {warnings}")
    else:
        checks.append("fdm_anisotropy warning present")


def _task_print_to_fea_cli(
    binaries: Mapping[str, str], work_dir: Path, tokenizer: TokenCounter
) -> TaskResult:
    t0 = time.perf_counter()
    stages: list[StageResult] = []
    checks: list[str] = []
    errors: list[str] = []

    bracket_stl = work_dir / "bracket.stl"
    oriented_stl = work_dir / "print" / "oriented_pla.stl"
    handoff_json = work_dir / "print" / "handoff_pla.json"
    oriented_stl.parent.mkdir(parents=True, exist_ok=True)
    case_toml = work_dir / "cases" / "printed_pla.toml"
    case_toml.parent.mkdir(parents=True, exist_ok=True)
    out_dir = work_dir / "fea_out"

    # Stage 1: Core `forma eval --strict --out bracket.stl --json`
    rc, stdout, stderr, ms = _run_cli(
        [binaries["forma"], "eval", "--strict", "--out", str(bracket_stl), "--json", "-"],
        stdin_text=BRACKET_FORMA_SCRIPT,
    )
    ok1 = False
    if rc == 0 and bracket_stl.is_file():
        try:
            ev = json.loads(stdout)
            part = ev.get("parts", {}).get("bracket", {})
            ok1 = (
                bool(ev.get("ok"))
                and bool(part.get("watertight"))
                and part.get("non_manifold_edges") == 0
            )
            if ok1:
                checks.append("core forma eval watertight bracket.stl")
            else:
                errors.append(f"core forma eval unexpected invariants: {stdout[:200]}")
        except json.JSONDecodeError as exc:
            errors.append(f"forma eval invalid JSON: {exc}")
    else:
        errors.append(f"forma eval failed (rc={rc}): {stderr.strip()}")
    stages.append(_stage_from_text("forma eval", "cli", "forma", ok1, ms, stdout, tokenizer))

    # Stage 2: `forma-print orient` emitting oriented STL + `forma.print-handoff.v1`
    rc, stdout, stderr, ms = _run_cli(
        [
            binaries["forma-print"],
            "orient",
            str(bracket_stl),
            "--printer",
            "bambu_p1s",
            "--material",
            "PLA",
            "--unit",
            "mm",
            "--out",
            str(oriented_stl),
            "--handoff",
            str(handoff_json),
            "--json",
        ]
    )
    ok2 = False
    if rc == 0 and oriented_stl.is_file() and handoff_json.is_file():
        manifest = json.loads(handoff_json.read_text(encoding="utf-8"))
        ok2 = (
            manifest.get("schema") == "forma.print-handoff.v1"
            and manifest.get("units") == "mm"
            and manifest.get("print_axis") == "z"
            and manifest.get("material_id") == "PLA"
            and manifest.get("rotation", {}).get("rotated_from_input") is True
            and manifest.get("printability", {}).get("printable") is True
        )
        if ok2:
            checks.append("forma-print orient emitted forma.print-handoff.v1 (PLA, rotated)")
        else:
            errors.append(f"unexpected handoff manifest: {manifest}")
    else:
        errors.append(f"forma-print orient failed (rc={rc}): {stderr.strip()}")
    stages.append(
        _stage_from_text("forma-print orient", "cli", "forma-print", ok2, ms, stdout, tokenizer)
    )

    # Stage 3: `forma-fea run` consuming `print_handoff`
    case_toml.write_text(
        (
            'name = "bench_printed_pla"\n'
            'print_handoff = "../print/handoff_pla.json"\n\n'
            "[bc.bed]\n"
            'selector = "min_z"\n'
            "fixed = true\n\n"
            "[bc.top]\n"
            'selector = "max_z"\n'
            "force = [0.0, 0.0, 4000.0]\n"
        ),
        encoding="utf-8",
    )
    rc, stdout, stderr, ms = _run_cli(
        [
            binaries["forma-fea"],
            "run",
            str(case_toml),
            "--out-dir",
            str(out_dir),
            "--no-charts",
            "--json",
        ]
    )
    ok3 = False
    if rc == 0:
        try:
            rep = json.loads(stdout)
            _verify_fdm_handoff_report(rep, "PLA", "pla_fdm", checks, errors)
            ok3 = len(errors) == 0
        except json.JSONDecodeError as exc:
            errors.append(f"forma-fea handoff run invalid JSON: {exc}")
    else:
        errors.append(f"forma-fea handoff run failed (rc={rc}): {stderr.strip()}")
    stages.append(
        _stage_from_text("forma-fea run(handoff)", "cli", "forma-fea", ok3, ms, stdout, tokenizer)
    )

    return _finalize_task(
        "print_to_fea_cli_handoff_chain",
        "print_to_fea",
        "cli",
        "Print-to-FEA CLI chain (forma eval -> forma-print orient -> forma-fea run)",
        stages,
        checks,
        errors,
        (time.perf_counter() - t0) * 1000.0,
    )


def _task_print_to_fea_mcp(
    binaries: Mapping[str, str], work_dir: Path, tokenizer: TokenCounter
) -> TaskResult:
    t0 = time.perf_counter()
    stages: list[StageResult] = []
    checks: list[str] = []
    errors: list[str] = []

    bracket_stl = work_dir / "bracket_mcp.stl"
    print_dir = work_dir / "print"
    print_dir.mkdir(parents=True, exist_ok=True)
    oriented_stl = print_dir / "oriented_petg.stl"
    handoff_json = print_dir / "handoff_petg.json"
    fea_out_dir = work_dir / "fea_out"

    # Stage 1: Core `forma-mcp` eval with fused out=[bracket_mcp.stl]
    with StdioMcpClient([binaries["forma-mcp"]], cwd=work_dir, timeout=30.0) as mcp_core:
        mcp_core.initialize()
        is_err, text, ms = mcp_core.call_tool(
            "eval",
            {
                "code": BRACKET_FORMA_SCRIPT,
                "strict": True,
                "out": [str(bracket_stl)],
            },
        )
        ok1 = (not is_err) and ("WT=ok" in text) and bracket_stl.is_file()
        stages.append(_stage_from_text("forma-mcp eval", "mcp", "forma-mcp", ok1, ms, text, tokenizer))
        if not ok1:
            errors.append(f"forma-mcp eval failed: {text[:200]}")
        else:
            checks.append("forma-mcp eval watertight STL")

    # Stage 2: `forma-print --mcp` print_prep emitting oriented STL + handoff manifest
    with StdioMcpClient([binaries["forma-print"], "--mcp"], cwd=work_dir, timeout=45.0) as mcp_print:
        mcp_print.initialize()
        is_err, text, ms = mcp_print.call_tool(
            "print_prep",
            {
                "input": str(bracket_stl),
                "printer": "bambu_p1s",
                "material": "PETG",
                "unit": "mm",
                "out": str(oriented_stl),
                "handoff_out": str(handoff_json),
            },
        )
        ok2 = (not is_err) and oriented_stl.is_file() and handoff_json.is_file()
        if ok2:
            manifest = json.loads(handoff_json.read_text(encoding="utf-8"))
            ok2 = (
                manifest.get("schema") == "forma.print-handoff.v1"
                and manifest.get("material_id") == "PETG"
                and manifest.get("print_axis") == "z"
                and manifest.get("rotation", {}).get("rotated_from_input") is True
            )
        if not ok2:
            errors.append(f"forma-print MCP print_prep failed: {text[:200]}")
        else:
            checks.append("forma-print MCP print_prep emitted PETG handoff")
        stages.append(
            _stage_from_text("print_prep", "mcp", "forma-print", ok2, ms, text, tokenizer)
        )

    # Stage 3 & 4: `forma-fea --mcp` fea_inspect + fea_run consuming print_handoff
    inline_petg_case = (
        'name = "bench_mcp_petg"\n'
        'print_handoff = "handoff_petg.json"\n'
        "[bc.bed]\n"
        'selector = "min_z"\n'
        "fixed = true\n"
        "[bc.top]\n"
        'selector = "max_z"\n'
        "force = [0.0, 0.0, 2500.0]\n"
    )
    with StdioMcpClient([binaries["forma-fea"], "--mcp"], cwd=print_dir, timeout=60.0) as mcp_fea:
        mcp_fea.initialize()

        is_err, text, ms = mcp_fea.call_tool(
            "fea_inspect", {"case": inline_petg_case, "mesh": True}
        )
        ok3 = (
            (not is_err)
            and ("petg_fdm" in text)
            and ("FDM print_axis=z" in text)
            and ("handoff: printer=bambu_p1s mat=PETG" in text)
        )
        stages.append(
            _stage_from_text("fea_inspect(handoff)", "mcp", "forma-fea", ok3, ms, text, tokenizer)
        )
        if not ok3:
            errors.append(f"fea_inspect(handoff) unexpected summary: {text[:220]}")

        is_err, text, ms = mcp_fea.call_tool(
            "fea_run", {"case": inline_petg_case, "out_dir": str(fea_out_dir)}
        )
        ok4 = (
            (not is_err)
            and ("petg_fdm" in text)
            and ("SF_xy=" in text)
            and ("SF_z=" in text)
            and ("handoff: printer=bambu_p1s mat=PETG" in text)
        )
        if not ok4:
            errors.append(f"fea_run(handoff) compact summary failed: {text[:240]}")
        rep_path = fea_out_dir / "fea_report.json"
        if not rep_path.is_file():
            errors.append("fea_run(handoff) did not write fea_report.json")
            ok4 = False
        else:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            _verify_fdm_handoff_report(rep, "PETG", "petg_fdm", checks, errors)
            ok4 = ok4 and len(errors) == 0
        stages.append(
            _stage_from_text("fea_run(handoff)", "mcp", "forma-fea", ok4, ms, text, tokenizer)
        )

    return _finalize_task(
        "print_to_fea_mcp_handoff_chain",
        "print_to_fea",
        "mcp",
        "Print-to-FEA MCP chain (forma-mcp -> forma-print -> forma-fea)",
        stages,
        checks,
        errors,
        (time.perf_counter() - t0) * 1000.0,
    )


def _task_print_to_fea_unsupported_material_guardrail(
    binaries: Mapping[str, str], work_dir: Path, tokenizer: TokenCounter
) -> TaskResult:
    """Verify TPU handoff rejects explicitly without override (CLI+MCP) and succeeds with custom override."""
    t0 = time.perf_counter()
    stages: list[StageResult] = []
    checks: list[str] = []
    errors: list[str] = []

    part_forma = work_dir / "part.forma"
    part_forma.write_text(BRACKET_FORMA_SCRIPT, encoding="utf-8")
    print_dir = work_dir / "print"
    print_dir.mkdir(parents=True, exist_ok=True)
    oriented_tpu = print_dir / "oriented_tpu.stl"
    handoff_tpu = print_dir / "handoff_tpu.json"

    # Stage 1: emit real TPU handoff manifest
    rc, stdout, stderr, ms = _run_cli(
        [
            binaries["forma-print"],
            "orient",
            str(part_forma),
            "--printer",
            "bambu_p1s",
            "--material",
            "TPU",
            "--out",
            str(oriented_tpu),
            "--handoff",
            str(handoff_tpu),
            "--json",
        ]
    )
    ok1 = rc == 0 and oriented_tpu.is_file() and handoff_tpu.is_file()
    if ok1:
        manifest = json.loads(handoff_tpu.read_text(encoding="utf-8"))
        ok1 = manifest.get("material_id") == "TPU" and manifest.get("schema") == "forma.print-handoff.v1"
    if not ok1:
        errors.append(f"TPU orient failed (rc={rc}): {stderr.strip()}")
    else:
        checks.append("TPU handoff manifest generated")
    stages.append(
        _stage_from_text("orient(TPU)", "cli", "forma-print", ok1, ms, stdout, tokenizer)
    )

    required_fields = ("TPU", "E", "nu", "rho", "yield_xy", "yield_z")

    # Stage 2: CLI negative guardrail (must fail explicitly with custom-material guidance)
    reject_case = print_dir / "reject_tpu.toml"
    reject_toml = (
        'name = "reject_tpu"\n'
        'print_handoff = "handoff_tpu.json"\n'
        "[bc.bed]\n"
        'selector = "min_z"\n'
        "fixed = true\n"
        "[bc.top]\n"
        'selector = "max_z"\n'
        "force = [0.0, 0.0, 100.0]\n"
    )
    reject_case.write_text(reject_toml, encoding="utf-8")
    rc, stdout, stderr, ms = _run_cli(
        [binaries["forma-fea"], "run", str(reject_case), "--no-charts"]
    )
    combined_err = f"{stderr}\n{stdout}"
    ok2 = (rc != 0) and all(tok in combined_err for tok in required_fields)
    if ok2:
        checks.append("CLI rejected TPU with E/nu/rho/yield_xy/yield_z guidance")
    else:
        errors.append(f"CLI TPU guardrail failed (rc={rc}): {combined_err[:240]}")
    stages.append(
        _stage_from_text(
            "cli reject(TPU)", "cli", "forma-fea", ok2, ms, stderr or stdout, tokenizer
        )
    )

    # Stage 3 & 4: MCP negative guardrail + custom override recovery
    override_toml = (
        'name = "tpu_custom_override"\n'
        'print_handoff = "handoff_tpu.json"\n'
        "[material]\n"
        'name = "tpu_small_strain_screen"\n'
        "E = 26.0e6\n"
        "nu = 0.45\n"
        "rho = 1210.0\n"
        "yield_xy = 8.0e6\n"
        "yield_z = 6.0e6\n"
        "[bc.bed]\n"
        'selector = "min_z"\n'
        "fixed = true\n"
        "[bc.top]\n"
        'selector = "max_z"\n'
        "force = [0.0, 0.0, 20.0]\n"
    )
    with StdioMcpClient([binaries["forma-fea"], "--mcp"], cwd=print_dir, timeout=60.0) as mcp_fea:
        mcp_fea.initialize()

        is_err, text, ms = mcp_fea.call_tool("fea_run", {"case": reject_toml})
        ok3 = is_err and all(tok in text for tok in required_fields)
        if ok3:
            checks.append("MCP rejected TPU with E/nu/rho/yield_xy/yield_z guidance")
        else:
            errors.append(f"MCP TPU guardrail failed (isError={is_err}): {text[:240]}")
        stages.append(
            _stage_from_text("mcp reject(TPU)", "mcp", "forma-fea", ok3, ms, text, tokenizer)
        )

        is_err, text, ms = mcp_fea.call_tool("fea_run", {"case": override_toml})
        ok4 = (
            (not is_err)
            and ("tpu_small_strain_screen" in text)
            and ("SF_xy=" in text)
            and ("SF_z=" in text)
        )
        if ok4:
            checks.append("MCP custom [material] override recovered TPU solve")
        else:
            errors.append(f"MCP TPU custom override failed (isError={is_err}): {text[:240]}")
        stages.append(
            _stage_from_text("mcp override(TPU)", "mcp", "forma-fea", ok4, ms, text, tokenizer)
        )

    return _finalize_task(
        "print_to_fea_unsupported_material_guardrail",
        "print_to_fea",
        "cli+mcp",
        "Unsupported print material guardrail (TPU reject + explicit override recovery)",
        stages,
        checks,
        errors,
        (time.perf_counter() - t0) * 1000.0,
    )


TASK_REGISTRY: tuple[
    tuple[str, Callable[[Mapping[str, str], Path, TokenCounter], TaskResult]], ...
] = (
    ("cfd", _task_cfd_cli),
    ("cfd", _task_cfd_mcp),
    ("fea", _task_fea_cli),
    ("fea", _task_fea_mcp),
    ("print_to_fea", _task_print_to_fea_cli),
    ("print_to_fea", _task_print_to_fea_mcp),
    ("print_to_fea", _task_print_to_fea_unsupported_material_guardrail),
)


def default_bin_dir() -> Path:
    target_root = Path(os.environ.get("CARGO_TARGET_DIR") or (REPO_ROOT / "target"))
    return target_root / "release"


def run_benchmark_suite(
    *,
    bin_dir: Path,
    tracks: Sequence[str] = ALL_TRACKS,
    tokenizer_mode: str = "auto",
    work_root: Optional[Path] = None,
) -> tuple[int, dict[str, Any], str]:
    """Run preflight + schema/spec probes + selected offline simulation tasks.

    Returns ``(exit_code, report_dict, markdown_text)``.
    Exit codes: ``0`` = gate pass, ``1`` = task/ceiling failure, ``2`` = preflight failure.
    """
    tokenizer = create_token_counter(mode=tokenizer_mode)
    preflight = run_doctor_preflight(bin_dir)
    if not preflight.ok:
        report = build_benchmark_report(preflight, tokenizer, [], [], [])
        md = render_markdown_summary(report)
        return 2, report, md

    server_schemas = probe_mcp_server_schemas(preflight.binaries, tokenizer)
    spec_budgets = probe_zero_shot_specs(preflight.binaries, tokenizer)

    selected = set(tracks)
    task_results: list[TaskResult] = []

    if work_root is not None:
        work_root.mkdir(parents=True, exist_ok=True)
        for idx, (track, fn) in enumerate(TASK_REGISTRY, start=1):
            if track not in selected:
                continue
            tdir = work_root / f"{idx:02d}_{fn.__name__}"
            tdir.mkdir(parents=True, exist_ok=True)
            task_results.append(fn(preflight.binaries, tdir, tokenizer))
    else:
        with tempfile.TemporaryDirectory(prefix="forma_sim_bench_") as tmp:
            base = Path(tmp)
            for idx, (track, fn) in enumerate(TASK_REGISTRY, start=1):
                if track not in selected:
                    continue
                tdir = base / f"{idx:02d}_{fn.__name__}"
                tdir.mkdir(parents=True, exist_ok=True)
                task_results.append(fn(preflight.binaries, tdir, tokenizer))

    report = build_benchmark_report(
        preflight, tokenizer, server_schemas, spec_budgets, task_results
    )
    md = render_markdown_summary(report)
    exit_code = 0 if report["summary"]["passed_gate"] else 1
    return exit_code, report, md


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline engineering-simulation Agent E2E benchmark suite for Forma "
            "(CFD, FEA, and print-to-FEA handoff across CLI and MCP stdio)."
        )
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=default_bin_dir(),
        help="Directory containing compiled Forma binaries (default: <target>/release).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write sim_suite_report.json and sim_suite_report.md.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional explicit path to write machine-readable JSON report.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional explicit path to write compact Markdown summary.",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        choices=list(ALL_TRACKS),
        default=list(ALL_TRACKS),
        help="Tracks to execute (default: all three: cfd fea print_to_fea).",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["auto", "tiktoken", "offline"],
        default="auto",
        help="Token counting backend (default: auto = offline-cached tiktoken or stdlib fallback).",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep per-task scratch artifacts under <out-dir>/work (requires --out-dir).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print the Markdown summary to stdout.",
    )
    return parser.parse_args(argv)


def _write_optional_outputs(
    report: Mapping[str, Any],
    md: str,
    *,
    out_dir: Optional[Path],
    json_out: Optional[Path],
    md_out: Optional[Path],
) -> None:
    resolved_json = json_out
    resolved_md = md_out
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        if resolved_json is None:
            resolved_json = out_dir / "sim_suite_report.json"
        if resolved_md is None:
            resolved_md = out_dir / "sim_suite_report.md"

    if resolved_json is not None:
        resolved_json.parent.mkdir(parents=True, exist_ok=True)
        resolved_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if resolved_md is not None:
        resolved_md.parent.mkdir(parents=True, exist_ok=True)
        resolved_md.write_text(md, encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.keep_work and args.out_dir is None:
        print("ERR: --keep-work requires --out-dir.", file=sys.stderr)
        return 2

    work_root = (args.out_dir / "work") if (args.keep_work and args.out_dir is not None) else None
    try:
        exit_code, report, md = run_benchmark_suite(
            bin_dir=args.bin_dir,
            tracks=args.tracks,
            tokenizer_mode=args.tokenizer,
            work_root=work_root,
        )
    except RuntimeError as exc:
        print(f"ERR: {exc}", file=sys.stderr)
        return 2

    _write_optional_outputs(
        report,
        md,
        out_dir=args.out_dir,
        json_out=args.json_out,
        md_out=args.md_out,
    )

    if exit_code == 2:
        pf = report["preflight"]
        print("Preflight failed (`forma doctor --json`):", file=sys.stderr)
        for err in pf.get("errors", []):
            print(f"  - {err}", file=sys.stderr)
        if pf.get("build_hint"):
            print(pf["build_hint"], file=sys.stderr)
        return 2

    if not args.quiet:
        sys.stdout.write(md)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
