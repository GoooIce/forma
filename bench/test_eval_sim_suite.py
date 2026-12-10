#!/usr/bin/env python3
"""Unit and black-box integration tests for bench/eval_sim_suite.py."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
SCRIPT_PATH = BENCH_DIR / "eval_sim_suite.py"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import eval_sim_suite as sim_bench  # noqa: E402

EXE_SUFFIX = ".exe" if os.name == "nt" else ""
RELEASE_BIN_DIR = Path(os.environ.get("CARGO_TARGET_DIR") or (REPO_ROOT / "target")) / "release"


class TestOfflineTokenizer(unittest.TestCase):
    def test_offline_mode_is_deterministic_and_reports_backend_metadata(self) -> None:
        counter = sim_bench.create_token_counter(mode="offline")
        self.assertEqual(counter.backend, sim_bench.OFFLINE_TOKENIZER_BACKEND)
        self.assertFalse(counter.exact)
        self.assertTrue(counter.note)

        self.assertEqual(counter.count_text(""), 0)
        sample = '[{"name":"eval","description":"Execute Forma-Pipe script"}]'
        first = counter.count_text(sample)
        second = counter.count_text(sample)
        self.assertEqual(first, second)
        self.assertGreater(first, 5)
        self.assertLess(first, len(sample))

        # count_json must serialize compactly (no spaces after separators) and match count_text
        obj = [{"name": "eval", "description": "Execute Forma-Pipe script"}]
        self.assertEqual(counter.count_json(obj), first)

    def test_auto_mode_falls_back_to_offline_when_tiktoken_unavailable(self) -> None:
        with mock.patch.dict(sys.modules, {"tiktoken": None}):
            counter = sim_bench.create_token_counter(mode="auto")
        self.assertEqual(counter.backend, sim_bench.OFFLINE_TOKENIZER_BACKEND)
        self.assertFalse(counter.exact)
        self.assertGreater(counter.count_text("forma-fea C3D10 cantilever"), 0)

    def test_explicit_tiktoken_mode_raises_clean_error_when_unavailable(self) -> None:
        with mock.patch.dict(sys.modules, {"tiktoken": None}):
            with self.assertRaises(RuntimeError) as ctx:
                sim_bench.create_token_counter(mode="tiktoken")
        self.assertIn("tiktoken", str(ctx.exception).lower())

    def test_auto_mode_never_performs_network_download_when_tiktoken_uncached(self) -> None:
        class FakeLoad:
            @staticmethod
            def read_file(blobpath: str) -> bytes:  # pragma: no cover - must be intercepted
                raise AssertionError(f"network call attempted for {blobpath}")

        class FakeTiktoken:
            load = FakeLoad

            @staticmethod
            def get_encoding(name: str) -> object:
                # Simulates tiktoken trying to fetch an uncached BPE file over HTTPS.
                FakeLoad.read_file(
                    f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
                )
                return object()

        with mock.patch.dict(sys.modules, {"tiktoken": FakeTiktoken, "tiktoken.load": FakeLoad}):
            counter = sim_bench.create_token_counter(mode="auto")
        self.assertEqual(counter.backend, sim_bench.OFFLINE_TOKENIZER_BACKEND)
        self.assertFalse(counter.exact)


class TestDoctorPreflight(unittest.TestCase):
    def test_missing_forma_binary_returns_actionable_build_guidance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = sim_bench.run_doctor_preflight(Path(tmp), env={"PATH": ""})
        self.assertFalse(res.ok)
        self.assertIn("forma", res.missing_binaries)
        self.assertIn(sim_bench.BUILD_ALL_CMD, res.build_hint)
        self.assertTrue(res.errors)

    def test_missing_addons_detected_even_when_forma_doctor_exits_zero(self) -> None:
        forma_src = RELEASE_BIN_DIR / f"forma{EXE_SUFFIX}"
        if not forma_src.is_file():
            self.skipTest("compiled release forma binary not present")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            shutil.copy2(forma_src, tmp_dir / f"forma{EXE_SUFFIX}")
            res = sim_bench.run_doctor_preflight(tmp_dir, env={"PATH": ""})
        self.assertFalse(res.ok)
        self.assertTrue(res.offline)
        self.assertIsNotNone(res.doctor_report)
        self.assertEqual(
            set(res.missing_binaries),
            {"forma-mcp", "forma-print", "forma-cfd", "forma-fea"},
        )
        self.assertIn(sim_bench.BUILD_ALL_CMD, res.build_hint)

    @unittest.skipIf(os.name == "nt", "POSIX shell stub test")
    def test_unhealthy_version_mismatch_addon_fails_preflight(self) -> None:
        forma_src = RELEASE_BIN_DIR / "forma"
        if not forma_src.is_file():
            self.skipTest("compiled release forma binary not present")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name in ("forma", "forma-mcp", "forma-print", "forma-cfd"):
                src = RELEASE_BIN_DIR / name
                if not src.is_file():
                    self.skipTest(f"missing {name}")
                shutil.copy2(src, tmp_dir / name)
            bad_fea = tmp_dir / "forma-fea"
            bad_fea.write_text("#!/bin/sh\necho 'forma-fea 0.0.1'\n", encoding="utf-8")
            bad_fea.chmod(bad_fea.stat().st_mode | stat.S_IXUSR)
            res = sim_bench.run_doctor_preflight(tmp_dir, env={"PATH": ""})
        self.assertFalse(res.ok)
        self.assertIn("forma-fea", res.unhealthy_binaries)
        self.assertTrue(any("forma-fea" in err for err in res.errors))

    def test_healthy_release_bin_dir_passes_preflight_and_resolves_all_five(self) -> None:
        for name in sim_bench.REQUIRED_BINARIES:
            if not (RELEASE_BIN_DIR / f"{name}{EXE_SUFFIX}").is_file():
                self.skipTest(f"missing compiled binary {name}")
        res = sim_bench.run_doctor_preflight(RELEASE_BIN_DIR)
        self.assertTrue(res.ok, f"preflight failed unexpectedly: {res.errors}")
        self.assertTrue(res.offline)
        self.assertEqual(res.missing_binaries, [])
        self.assertEqual(res.unhealthy_binaries, [])
        self.assertEqual(set(res.binaries.keys()), set(sim_bench.REQUIRED_BINARIES))
        for name, path in res.binaries.items():
            self.assertTrue(Path(path).is_file(), f"resolved {name} path does not exist: {path}")


class TestReportAggregationAndMarkdown(unittest.TestCase):
    def _sample_preflight(self) -> sim_bench.PreflightResult:
        return sim_bench.PreflightResult(
            ok=True,
            bin_dir="target/release",
            forma_version="0.4.6",
            offline=True,
            wall_ms=12.5,
            binaries={name: f"target/release/{name}" for name in sim_bench.REQUIRED_BINARIES},
        )

    def test_report_computes_exact_pass_rate_median_latency_and_markdown(self) -> None:
        tok = sim_bench.create_token_counter(mode="offline")
        schemas = [
            sim_bench.ServerSchemaBudget(
                server="forma-mcp",
                tool_count=4,
                tools=["eval", "inspect", "tx", "export"],
                compact_bytes=2985,
                tokens=995,
                ceiling_tokens=1000,
                within_ceiling=True,
                probe_ms=4.2,
            ),
            sim_bench.ServerSchemaBudget(
                server="forma-fea",
                tool_count=4,
                tools=["fea_run", "fea_inspect", "fea_compare", "fea_lint_inp"],
                compact_bytes=1117,
                tokens=373,
                ceiling_tokens=380,
                within_ceiling=True,
                probe_ms=3.1,
            ),
        ]
        specs = [
            sim_bench.SpecBudget(
                name="forma-cfd spec",
                surface="cli",
                bytes=1952,
                tokens=651,
                wall_ms=2.4,
            ),
        ]
        tasks = [
            sim_bench.TaskResult(
                task_id="cfd_cli",
                track="cfd",
                surface="cli",
                title="CFD CLI heated duct",
                passed=True,
                wall_ms=100.0,
                response_bytes=300,
                response_tokens=100,
                stages=[
                    sim_bench.StageResult("run", "cli", "forma-cfd", True, 100.0, 300, 100, "ok")
                ],
            ),
            sim_bench.TaskResult(
                task_id="fea_mcp",
                track="fea",
                surface="mcp",
                title="FEA MCP cantilever",
                passed=True,
                wall_ms=300.0,
                response_bytes=450,
                response_tokens=150,
                stages=[
                    sim_bench.StageResult("fea_run", "mcp", "forma-fea", True, 300.0, 450, 150, "ok")
                ],
            ),
            sim_bench.TaskResult(
                task_id="handoff_cli",
                track="print_to_fea",
                surface="cli",
                title="Print-to-FEA CLI",
                passed=False,
                wall_ms=200.0,
                response_bytes=210,
                response_tokens=70,
                stages=[
                    sim_bench.StageResult("run", "cli", "forma-fea", False, 200.0, 210, 70, "boom")
                ],
                errors=["missing anisotropy warning"],
            ),
        ]

        report = sim_bench.build_benchmark_report(
            self._sample_preflight(), tok, schemas, specs, tasks
        )
        self.assertEqual(report["schema"], sim_bench.REPORT_SCHEMA)
        self.assertTrue(report["offline"])
        self.assertEqual(report["tokenizer"]["backend"], sim_bench.OFFLINE_TOKENIZER_BACKEND)
        self.assertFalse(report["summary"]["passed_gate"])
        self.assertEqual(report["summary"]["tasks_passed"], 2)
        self.assertEqual(report["summary"]["tasks_total"], 3)
        self.assertAlmostEqual(report["summary"]["first_pass_rate_pct"], 66.67, places=2)
        self.assertAlmostEqual(report["summary"]["total_task_wall_ms"], 600.0, places=2)
        self.assertAlmostEqual(report["summary"]["median_task_wall_ms"], 200.0, places=2)
        self.assertEqual(report["summary"]["total_response_tokens"], 320)
        self.assertTrue(report["summary"]["core_mcp_within_ceiling"])

        md = sim_bench.render_markdown_summary(report)
        self.assertIn("forma-mcp", md)
        self.assertIn("2/3 (66.7%)", md)
        self.assertIn(sim_bench.OFFLINE_TOKENIZER_BACKEND, md)
        self.assertIn("missing anisotropy warning", md)

    def test_report_fails_gate_when_core_forma_mcp_exceeds_1000_token_ceiling(self) -> None:
        tok = sim_bench.create_token_counter(mode="offline")
        over_ceiling = [
            sim_bench.ServerSchemaBudget(
                server="forma-mcp",
                tool_count=5,
                tools=["eval", "inspect", "tx", "export", "bloat"],
                compact_bytes=3300,
                tokens=1100,
                ceiling_tokens=1000,
                within_ceiling=False,
                probe_ms=5.0,
            ),
        ]
        tasks = [
            sim_bench.TaskResult(
                task_id="cfd_cli",
                track="cfd",
                surface="cli",
                title="CFD CLI",
                passed=True,
                wall_ms=50.0,
                response_bytes=120,
                response_tokens=40,
            )
        ]
        report = sim_bench.build_benchmark_report(
            self._sample_preflight(), tok, over_ceiling, [], tasks
        )
        self.assertFalse(report["summary"]["core_mcp_within_ceiling"])
        self.assertFalse(report["summary"]["passed_gate"])


class TestBlackBoxSuiteRunner(unittest.TestCase):
    def _require_release_binaries(self) -> None:
        for name in sim_bench.REQUIRED_BINARIES:
            if not (RELEASE_BIN_DIR / f"{name}{EXE_SUFFIX}").is_file():
                self.skipTest(f"compiled release binary missing: {name}")

    def test_cli_exits_2_with_build_guidance_on_missing_binaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_bin = tmp_path / "empty_bin"
            empty_bin.mkdir()
            json_out = tmp_path / "preflight_fail.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--bin-dir",
                    str(empty_bin),
                    "--json-out",
                    str(json_out),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "PATH": ""},
                timeout=20,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, f"stderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertNotIn("Traceback", proc.stderr)
            self.assertNotIn("FileNotFoundError", proc.stderr)
            self.assertIn(sim_bench.BUILD_ALL_CMD, proc.stderr)
            self.assertTrue(json_out.is_file(), "expected structured preflight failure JSON")
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], sim_bench.REPORT_SCHEMA)
            self.assertFalse(payload["preflight"]["ok"])
            self.assertFalse(payload["summary"]["passed_gate"])

    def test_end_to_end_cli_and_mcp_suite_passes_against_release_binaries(self) -> None:
        self._require_release_binaries()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            json_out = tmp_path / "sim_suite_report.json"
            md_out = tmp_path / "sim_suite_report.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--bin-dir",
                    str(RELEASE_BIN_DIR),
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"benchmark failed (rc={proc.returncode})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(report["schema"], sim_bench.REPORT_SCHEMA)
            self.assertTrue(report["offline"])
            self.assertTrue(report["preflight"]["ok"])
            self.assertTrue(report["preflight"]["offline"])
            self.assertIn(
                report["tokenizer"]["backend"],
                (sim_bench.OFFLINE_TOKENIZER_BACKEND, sim_bench.TIKTOKEN_BACKEND),
            )

            summary = report["summary"]
            self.assertTrue(summary["passed_gate"])
            self.assertEqual(summary["tasks_total"], 7)
            self.assertEqual(summary["tasks_passed"], 7)
            self.assertAlmostEqual(summary["first_pass_rate_pct"], 100.0, places=2)
            self.assertGreater(summary["total_task_wall_ms"], 0.0)
            self.assertGreater(summary["median_task_wall_ms"], 0.0)
            self.assertTrue(summary["core_mcp_within_ceiling"])
            self.assertLessEqual(summary["core_mcp_schema_tokens"], 1000)

            self.assertEqual(set(report["tracks"].keys()), {"cfd", "fea", "print_to_fea"})
            for track, info in report["tracks"].items():
                self.assertEqual(info["passed"], info["total"], f"track {track} had failures")
                self.assertGreaterEqual(info["total"], 2)

            servers = {s["server"]: s for s in report["token_budgets"]["mcp_servers"]}
            self.assertEqual(
                set(servers.keys()),
                {"forma-mcp", "forma-print", "forma-cfd", "forma-fea"},
            )
            for name, info in servers.items():
                self.assertGreater(info["compact_bytes"], 200, name)
                self.assertGreater(info["tokens"], 50, name)
                self.assertTrue(info["within_ceiling"], name)

            specs = report["token_budgets"]["zero_shot_specs"]
            self.assertGreaterEqual(len(specs), 5)
            for sp in specs:
                self.assertGreater(sp["bytes"], 200)
                self.assertGreater(sp["tokens"], 50)

            tasks_by_id = {t["task_id"]: t for t in report["tasks"]}
            self.assertIn("print_to_fea_unsupported_material_guardrail", tasks_by_id)
            guard = tasks_by_id["print_to_fea_unsupported_material_guardrail"]
            self.assertTrue(guard["passed"])
            self.assertGreaterEqual(guard["stage_count"], 4)

            md = md_out.read_text(encoding="utf-8")
            self.assertIn("(PASS)", md)
            self.assertIn("7/7 (100.0%)", md)
            self.assertIn("## Stage Latency & Response Tokens", md)
            self.assertIn("`forma-print orient`", md)
            self.assertIn("`forma-mcp`", md)
            self.assertIn("`cfd`", md)
            self.assertIn("`fea`", md)
            self.assertIn("`print_to_fea`", md)
            self.assertIn(report["tokenizer"]["backend"], md)

    def test_out_dir_writes_default_json_and_markdown_files(self) -> None:
        self._require_release_binaries()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "artifacts"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--bin-dir",
                    str(RELEASE_BIN_DIR),
                    "--tracks",
                    "cfd",
                    "--out-dir",
                    str(out_dir),
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            self.assertTrue((out_dir / "sim_suite_report.json").is_file())
            self.assertTrue((out_dir / "sim_suite_report.md").is_file())
            report = json.loads((out_dir / "sim_suite_report.json").read_text(encoding="utf-8"))
            self.assertEqual(set(report["tracks"].keys()), {"cfd"})
            self.assertEqual(report["summary"]["tasks_total"], 2)
            self.assertTrue(report["summary"]["passed_gate"])

    def test_track_filter_runs_only_requested_track(self) -> None:
        self._require_release_binaries()
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "fea_only.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--bin-dir",
                    str(RELEASE_BIN_DIR),
                    "--tracks",
                    "fea",
                    "--json-out",
                    str(json_out),
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(set(report["tracks"].keys()), {"fea"})
            self.assertEqual(report["summary"]["tasks_total"], 2)
            self.assertTrue(report["summary"]["passed_gate"])


if __name__ == "__main__":
    unittest.main()
