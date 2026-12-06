"""Cross-platform portability tests for the Python opaque-box E2E harness."""

from __future__ import annotations

import ast
import json
import os
import pathlib
import select
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

E2E_DIR = pathlib.Path(__file__).resolve().parent
if str(E2E_DIR) not in sys.path:
    sys.path.insert(0, str(E2E_DIR))

import helpers as h  # noqa: E402


class CargoEnvPortabilityTests(unittest.TestCase):
    def test_cargo_env_works_on_windows_without_os_uname(self) -> None:
        def _no_uname() -> object:
            raise AttributeError("module 'os' has no attribute 'uname'")

        with mock.patch.object(sys, "platform", "win32"), \
                mock.patch.object(os, "uname", side_effect=_no_uname, create=True), \
                mock.patch.dict(os.environ, {"PATH": r"C:\Windows\System32"}, clear=True):
            env = h.cargo_env({"FORMA_TEST": "1"})

        self.assertEqual(env["FORMA_TEST"], "1")
        self.assertNotIn("DEVELOPER_DIR", env)

    def test_cargo_env_does_not_set_developer_dir_on_linux(self) -> None:
        with mock.patch.object(sys, "platform", "linux"), \
                mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True):
            env = h.cargo_env()

        self.assertNotIn("DEVELOPER_DIR", env)

    def test_cargo_env_preserves_existing_developer_dir_on_macos(self) -> None:
        with mock.patch.object(sys, "platform", "darwin"), \
                mock.patch.dict(os.environ, {"DEVELOPER_DIR": "/Custom/Xcode"}, clear=True):
            env = h.cargo_env()

        self.assertEqual(env["DEVELOPER_DIR"], "/Custom/Xcode")


class BinaryDiscoveryPortabilityTests(unittest.TestCase):
    def _clean_bin_env(self) -> dict[str, str]:
        return {
            k: v
            for k, v in os.environ.items()
            if k not in ("FORMA_BIN", "FORMA_MCP_BIN", "FORMA_PRINT_BIN")
        }

    def test_windows_resolves_release_exe_binaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            rel = root / "target" / "release"
            rel.mkdir(parents=True)
            for name in ("forma.exe", "forma-mcp.exe", "forma-print.exe"):
                (rel / name).write_bytes(b"MZ")

            with mock.patch.object(sys, "platform", "win32"), \
                    mock.patch.object(h, "REPO_ROOT", root), \
                    mock.patch.object(h, "CRATES_DIR", root / "crates"), \
                    mock.patch.object(h, "_FORMA_PRINT_BUILT", None), \
                    mock.patch.dict(os.environ, self._clean_bin_env(), clear=True):
                self.assertEqual(h.find_forma_bin(), rel / "forma.exe")
                self.assertEqual(h.find_forma_mcp_bin(), rel / "forma-mcp.exe")
                self.assertEqual(h.find_forma_print_bin(), rel / "forma-print.exe")

    def test_windows_falls_back_to_debug_exe_binaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            dbg = root / "target" / "debug"
            dbg.mkdir(parents=True)
            for name in ("forma.exe", "forma-mcp.exe", "forma-print.exe"):
                (dbg / name).write_bytes(b"MZ")

            with mock.patch.object(sys, "platform", "win32"), \
                    mock.patch.object(h, "REPO_ROOT", root), \
                    mock.patch.object(h, "CRATES_DIR", root / "crates"), \
                    mock.patch.object(h, "_FORMA_PRINT_BUILT", None), \
                    mock.patch.dict(os.environ, self._clean_bin_env(), clear=True):
                self.assertEqual(h.find_forma_bin(), dbg / "forma.exe")
                self.assertEqual(h.find_forma_mcp_bin(), dbg / "forma-mcp.exe")
                self.assertEqual(h.find_forma_print_bin(), dbg / "forma-print.exe")

    def test_posix_resolves_extensionless_binaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            rel = root / "target" / "release"
            rel.mkdir(parents=True)
            for name in ("forma", "forma-mcp", "forma-print"):
                (rel / name).write_bytes(b"\x7fELF")

            with mock.patch.object(sys, "platform", "linux"), \
                    mock.patch.object(h, "REPO_ROOT", root), \
                    mock.patch.object(h, "CRATES_DIR", root / "crates"), \
                    mock.patch.object(h, "_FORMA_PRINT_BUILT", None), \
                    mock.patch.dict(os.environ, self._clean_bin_env(), clear=True):
                self.assertEqual(h.find_forma_bin(), rel / "forma")
                self.assertEqual(h.find_forma_mcp_bin(), rel / "forma-mcp")
                self.assertEqual(h.find_forma_print_bin(), rel / "forma-print")

    def test_env_overrides_take_precedence_on_windows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            custom = root / "custom"
            custom.mkdir()
            f_bin = custom / "my-forma.exe"
            m_bin = custom / "my-mcp.exe"
            p_bin = custom / "my-print.exe"
            for p in (f_bin, m_bin, p_bin):
                p.write_bytes(b"MZ")

            env = self._clean_bin_env()
            env.update({
                "FORMA_BIN": str(f_bin),
                "FORMA_MCP_BIN": str(m_bin),
                "FORMA_PRINT_BIN": str(p_bin),
            })
            with mock.patch.object(sys, "platform", "win32"), \
                    mock.patch.object(h, "REPO_ROOT", root), \
                    mock.patch.object(h, "_FORMA_PRINT_BUILT", None), \
                    mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(h.find_forma_bin(), f_bin)
                self.assertEqual(h.find_forma_mcp_bin(), m_bin)
                self.assertEqual(h.find_forma_print_bin(), p_bin)

            # Extensionless env overrides also resolve `.exe` on Windows.
            extless_env = self._clean_bin_env()
            extless_env.update({
                "FORMA_BIN": str(custom / "my-forma"),
                "FORMA_MCP_BIN": str(custom / "my-mcp"),
                "FORMA_PRINT_BIN": str(custom / "my-print"),
            })
            with mock.patch.object(sys, "platform", "win32"), \
                    mock.patch.object(h, "REPO_ROOT", root), \
                    mock.patch.object(h, "_FORMA_PRINT_BUILT", None), \
                    mock.patch.dict(os.environ, extless_env, clear=True):
                self.assertEqual(h.find_forma_bin(), f_bin)
                self.assertEqual(h.find_forma_mcp_bin(), m_bin)
                self.assertEqual(h.find_forma_print_bin(), p_bin)


_FAKE_MCP_SERVER = r"""
import ast
import json, sys
for raw in sys.stdin.buffer:
    line = raw.decode("utf-8").strip()
    if not line:
        continue
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method = msg.get("method")
    if method == "silent":
        continue
    if method == "crash":
        sys.stderr.buffer.write(b"boom-eof\n")
        sys.stderr.buffer.flush()
        sys.exit(2)
    resp = {"jsonrpc": "2.0", "id": msg["id"], "result": msg.get("params", {})}
    sys.stdout.buffer.write((json.dumps(resp, ensure_ascii=False) + "\r\n").encode("utf-8"))
    sys.stdout.buffer.flush()
"""


class McpClientAndSubprocessPortabilityTests(unittest.TestCase):
    def test_mcp_client_reads_without_select_and_handles_utf8_crlf_and_timeouts(self) -> None:
        def _win_select_error(*_args: object, **_kwargs: object) -> object:
            raise OSError("[WinError 10038] An operation was attempted on something that is not a socket")

        cmd = [sys.executable, "-u", "-c", _FAKE_MCP_SERVER]
        with mock.patch.object(select, "select", side_effect=_win_select_error):
            with h.McpClient(cmd, timeout=2.0) as mcp:
                reply = mcp.request("echo", {"label": "模型 — 45°"})
                self.assertEqual(reply["result"]["label"], "模型 — 45°")

                self.assertIsNone(mcp.notify("notifications/noop"))

                with self.assertRaises(TimeoutError):
                    mcp.send_raw(
                        json.dumps({"jsonrpc": "2.0", "id": 99, "method": "silent"}),
                        expect_response=True,
                        wait=0.15,
                    )

                t0 = time.monotonic()
                with self.assertRaises(TimeoutError) as ctx:
                    mcp.send_raw(
                        json.dumps({"jsonrpc": "2.0", "id": 100, "method": "crash"}),
                        expect_response=True,
                        wait=5.0,
                    )
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 2.0, "EOF on stdout should fail promptly without waiting full timeout")
                self.assertIn("boom-eof", str(ctx.exception))

    def test_run_cmd_and_mcp_client_specify_utf8_encoding(self) -> None:
        orig_run = subprocess.run
        seen_run_kwargs: list[dict[str, object]] = []

        def _spy_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            seen_run_kwargs.append(dict(kwargs))
            return orig_run(*args, **kwargs)

        with mock.patch.object(subprocess, "run", side_effect=_spy_run):
            proc = h.run_cmd([
                sys.executable,
                "-c",
                "import sys; sys.stdout.buffer.write('模型 — 45°\\n'.encode('utf-8'))",
            ])
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout.strip(), "模型 — 45°")
        self.assertEqual(seen_run_kwargs[-1].get("encoding"), "utf-8")

        orig_popen = subprocess.Popen
        seen_popen_kwargs: list[dict[str, object]] = []

        def _spy_popen(*args: object, **kwargs: object) -> subprocess.Popen[str]:
            seen_popen_kwargs.append(dict(kwargs))
            return orig_popen(*args, **kwargs)

        with mock.patch.object(subprocess, "Popen", side_effect=_spy_popen):
            with h.McpClient([sys.executable, "-u", "-c", _FAKE_MCP_SERVER], timeout=2.0) as mcp:
                self.assertEqual(mcp.request("echo", {"ok": True})["result"], {"ok": True})
        self.assertEqual(seen_popen_kwargs[-1].get("encoding"), "utf-8")


class FormaLoadPathPortabilityTests(unittest.TestCase):
    def test_windows_drive_path_formats_with_forward_slashes(self) -> None:
        win_str = r"C:\Users\user\forma\tests\e2e\fixtures\cube_40mm.stl"
        self.assertEqual(
            h.forma_load_path(win_str),
            "C:/Users/user/forma/tests/e2e/fixtures/cube_40mm.stl",
        )
        self.assertEqual(
            h.forma_load_path(pathlib.PureWindowsPath(r"C:\Tools\forma\part.stl")),
            "C:/Tools/forma/part.stl",
        )

    def test_posix_path_preserved_verbatim(self) -> None:
        self.assertEqual(
            h.forma_load_path(pathlib.PurePosixPath("/tmp/forma/cube_40mm.stl")),
            "/tmp/forma/cube_40mm.stl",
        )

    def test_double_quote_in_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            h.forma_load_path(r'C:\Tools\bad"part.stl')


class SizeBudgetAndIsolationTests(unittest.TestCase):
    def test_binary_budget_accepts_within_bounds_and_rejects_empty_missing_or_oversized(self) -> None:
        budgets = {"forma": 1024, "forma-mcp": 1024, "wasm": 512}
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ok_bin = root / "forma"
            ok_bin.write_bytes(b"x" * 1024)
            self.assertEqual(h.assert_binary_within_budget("forma", ok_bin, budgets=budgets), 1024)

            empty_bin = root / "empty"
            empty_bin.write_bytes(b"")
            with self.assertRaises(AssertionError):
                h.assert_binary_within_budget("forma", empty_bin, budgets=budgets)

            big_bin = root / "big.wasm"
            big_bin.write_bytes(b"x" * 513)
            with self.assertRaises(AssertionError):
                h.assert_binary_within_budget("wasm", big_bin, budgets=budgets)

            with self.assertRaises(AssertionError):
                h.assert_binary_within_budget("forma-mcp", root / "missing", budgets=budgets)

            with self.assertRaises(KeyError):
                h.assert_binary_within_budget("unknown-bin", ok_bin, budgets=budgets)

    def test_default_size_budgets_cover_repo_wasm_and_drop_exact_baseline_lock(self) -> None:
        self.assertFalse(hasattr(h, "BASELINE_SIZES"))
        self.assertEqual(h.MAX_BINARY_SIZES["forma"], 4 * 1024 * 1024)
        self.assertEqual(h.MAX_BINARY_SIZES["forma-mcp"], 4 * 1024 * 1024)
        self.assertEqual(h.MAX_BINARY_SIZES["wasm"], 1536 * 1024)
        wasm_path = h.REPO_ROOT / "wasm" / "forma.wasm"
        self.assertTrue(wasm_path.is_file())
        size = h.assert_binary_within_budget("wasm", wasm_path)
        self.assertGreater(size, 0)

    def _make_fake_workspace(self, root: pathlib.Path, *, default_members: str, core_dep: str = "", lock_dep: str = "") -> None:
        (root / "Cargo.toml").write_text(
            f'[workspace]\nmembers = ["crates/forma-core", "crates/forma-print"]\n'
            f'default-members = [{default_members}]\n',
            encoding="utf-8",
        )
        for crate in h.CORE_CRATES:
            cdir = root / "crates" / crate
            cdir.mkdir(parents=True, exist_ok=True)
            extra = core_dep if crate == "forma-cli" else ""
            (cdir / "Cargo.toml").write_text(
                f'[package]\nname = "{crate}"\nversion = "0.4.5"\n\n[dependencies]\n{extra}\n',
                encoding="utf-8",
            )
        lock_deps_block = f'dependencies = [\n "{lock_dep}",\n]\n' if lock_dep else ""
        (root / "Cargo.lock").write_text(
            '[[package]]\nname = "forma-cli"\nversion = "0.4.5"\n'
            f'{lock_deps_block}\n'
            '[[package]]\nname = "forma-print"\nversion = "0.4.5"\n',
            encoding="utf-8",
        )

    def test_core_crates_isolation_passes_clean_repo_and_catches_leaks(self) -> None:
        h.assert_core_crates_isolated()

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self._make_fake_workspace(root, default_members='"crates/forma-core", "crates/forma-cli"')
            h.assert_core_crates_isolated(root)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self._make_fake_workspace(root, default_members='"crates/forma-core", "crates/forma-print"')
            with self.assertRaises(AssertionError):
                h.assert_core_crates_isolated(root)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self._make_fake_workspace(
                root,
                default_members='"crates/forma-core", "crates/forma-cli"',
                core_dep='forma-print = { path = "../forma-print" }',
            )
            with self.assertRaises(AssertionError):
                h.assert_core_crates_isolated(root)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self._make_fake_workspace(
                root,
                default_members='"crates/forma-core", "crates/forma-cli"',
                lock_dep="forma-print",
            )
            with self.assertRaises(AssertionError):
                h.assert_core_crates_isolated(root)


class HarnessSourcePortabilityTests(unittest.TestCase):
    HARNESS_FILES = (
        "helpers.py",
        "run_e2e.py",
        "test_tier1_features.py",
        "test_tier2_boundaries.py",
        "test_tier3_cross_feature.py",
        "test_tier4_scenarios.py",
    )

    def _parse(self, filename: str) -> tuple[str, ast.AST]:
        src = (E2E_DIR / filename).read_text(encoding="utf-8")
        return src, ast.parse(src, filename=filename)

    def test_python_exe_matches_sys_executable(self) -> None:
        self.assertEqual(h.PYTHON_EXE, sys.executable)

    def test_no_unix_only_select_or_os_uname_in_e2e_harness(self) -> None:
        for fname in self.HARNESS_FILES:
            _, tree = self._parse(fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "select", f"{fname}: must not import select")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "select", f"{fname}: must not import from select")
                elif isinstance(node, ast.Attribute):
                    self.assertNotEqual(node.attr, "uname", f"{fname}: must not call os.uname()")

    def test_no_hardcoded_python3_commands_in_e2e_harness(self) -> None:
        for fname in self.HARNESS_FILES:
            _, tree = self._parse(fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.List) and node.elts:
                    first = node.elts[0]
                    if isinstance(first, ast.Constant) and first.value == "python3":
                        self.fail(f"{fname}:{node.lineno}: hardcoded 'python3' command; use h.PYTHON_EXE / sys.executable")

    def test_all_read_text_and_write_text_calls_specify_encoding(self) -> None:
        for fname in self.HARNESS_FILES:
            _, tree = self._parse(fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in ("read_text", "write_text"):
                        kw_names = {kw.arg for kw in node.keywords}
                        self.assertIn(
                            "encoding",
                            kw_names,
                            f"{fname}:{node.lineno}: {node.func.attr}() missing explicit encoding='utf-8'",
                        )

    def test_no_baseline_sizes_or_nonportable_sqlite_file_uri(self) -> None:
        for fname in self.HARNESS_FILES:
            src, _ = self._parse(fname)
            self.assertNotIn("BASELINE_SIZES", src, f"{fname}: still references BASELINE_SIZES")
            self.assertNotIn('f"file:{', src, f"{fname}: use Path.as_uri() instead of raw f'file:{{path}}'")


if __name__ == "__main__":
    unittest.main()
