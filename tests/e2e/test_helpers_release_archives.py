"""Tests for scripts/verify_release_archives.py cross-platform release smoke verifier."""

from __future__ import annotations

import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "verify_release_archives.py"
SANDBOX_PY = REPO_ROOT / "sandbox" / "forma.py"

_MOCK_FORMA_PY = r"""
import json, os, pathlib, sys

mode = os.environ.get("MOCK_FORMA_FAIL", "")
args = sys.argv[1:]

if args == ["--version"]:
    print("bad-cli 0.0.0" if mode == "forma_version" else "forma 0.4.5")
    sys.exit(0)

if args and args[0] == "eval":
    stdin_text = sys.stdin.read()
    if mode == "eval_fail":
        print("ERR: simulated failure", file=sys.stderr)
        sys.exit(1)
    out_path = None
    render_path = None
    draw_path = None
    i = 1
    while i < len(args):
        if args[i] == "--out" and i + 1 < len(args):
            out_path = pathlib.Path(args[i + 1])
            i += 2
        elif args[i] == "--render" and i + 1 < len(args):
            render_path = pathlib.Path(args[i + 1])
            i += 2
        elif args[i] == "--draw" and i + 1 < len(args):
            draw_path = pathlib.Path(args[i + 1])
            i += 2
        else:
            i += 1
    if out_path is not None:
        data = b"tiny" if mode == "small_glb" else (b"glTF" + b"\x00" * 256)
        out_path.write_bytes(data)
    if render_path is not None:
        data = b"NOTAPNG!" if mode == "bad_png" else (b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
        render_path.write_bytes(data)
    if draw_path is not None:
        draw_path.write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")
    if mode == "bad_obs":
        print("OK parts=1 WT=BAD NM=2")
    else:
        print(f"OK [1.0ms] parts=1 WT=ok NM=0 len={len(stdin_text)}")
    sys.exit(0)

print(f"unexpected forma args: {args}", file=sys.stderr)
sys.exit(2)
"""

_MOCK_MCP_PY = r"""
import json, os, sys

mode = os.environ.get("MOCK_FORMA_FAIL", "")
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method")
    if method == "initialize":
        name = "wrong-mcp" if mode == "mcp_name" else "forma-mcp"
        resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"serverInfo": {"name": name}}}
    elif method == "tools/list":
        tools = ["eval", "export"] if mode == "mcp_tools" else ["eval", "export", "inspect", "tx"]
        resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"tools": [{"name": t} for t in tools]}}
    else:
        resp = {"jsonrpc": "2.0", "id": req["id"], "result": {}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""

_MOCK_PRINT_PY = r"""
import json, os, sys

mode = os.environ.get("MOCK_FORMA_FAIL", "")
args = sys.argv[1:]
if args == ["--version"]:
    print("forma-print 0.4.5")
    sys.exit(0)
if args == ["profiles", "--json"]:
    payload = (
        {"printers": [], "materials": []}
        if mode == "empty_profiles"
        else {"printers": [{"id": "bambu_p1s"}], "materials": [{"id": "PLA"}]}
    )
    print(json.dumps(payload))
    sys.exit(0)
sys.exit(2)
"""

_MOCK_SERVER_PY = r"""
import os, sys

mode = os.environ.get("MOCK_FORMA_FAIL", "")
if sys.argv[1:] == ["--version"]:
    print("bad-server 0.4.6" if mode == "server_version" else "forma-server 0.4.6")
    sys.exit(0)
sys.exit(2)
"""

_MOCK_CFD_PY = r"""
import json, os, sys

mode = os.environ.get("MOCK_FORMA_FAIL", "")
args = sys.argv[1:]
if args == ["--version"]:
    print("bad-cfd 0.4.6" if mode == "cfd_version" else "forma-cfd 0.4.6")
    sys.exit(0)
if args == ["spec"]:
    if mode == "cfd_spec":
        print("invalid spec")
    else:
        print("# forma-cfd v2 Spec (SI, laminar Re<=2300)\n[bc.inlet]\nu = \"parabolic(0.015)\"")
    sys.exit(0)
if args == ["--mcp"]:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        method = req.get("method")
        if method == "initialize":
            name = "wrong-cfd-mcp" if mode == "cfd_mcp_name" else "forma-cfd-mcp"
            resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"serverInfo": {"name": name}}}
        elif method == "tools/list":
            tools = (
                ["cfd_run"]
                if mode == "cfd_mcp_tools"
                else ["cfd_run", "cfd_inspect", "cfd_lint_udf", "cfd_compare"]
            )
            resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"tools": [{"name": t} for t in tools]}}
        else:
            resp = {"jsonrpc": "2.0", "id": req["id"], "result": {}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    sys.exit(0)
sys.exit(2)
"""

_MOCK_FEA_PY = r"""
import json, os, sys

mode = os.environ.get("MOCK_FORMA_FAIL", "")
args = sys.argv[1:]
if args == ["--version"]:
    print("bad-fea 0.4.6" if mode == "fea_version" else "forma-fea 0.4.6")
    sys.exit(0)
if args == ["spec", "--presets"]:
    if mode == "fea_spec":
        print("invalid spec")
    else:
        print("# forma-fea v1 Spec\n## Solid Presets\n- al_6061_t6: ...\n- pla_fdm: ...")
    sys.exit(0)
if args == ["--mcp"]:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        method = req.get("method")
        if method == "initialize":
            name = "wrong-fea-mcp" if mode == "fea_mcp_name" else "forma-fea-mcp"
            resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"serverInfo": {"name": name}}}
        elif method == "tools/list":
            tools = (
                ["fea_run"]
                if mode == "fea_mcp_tools"
                else ["fea_run", "fea_inspect", "fea_compare", "fea_lint_inp"]
            )
            resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"tools": [{"name": t} for t in tools]}}
        else:
            resp = {"jsonrpc": "2.0", "id": req["id"], "result": {}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    sys.exit(0)
sys.exit(2)
"""


def _write_mock_executable(
    bin_dir: pathlib.Path,
    helper_dir: pathlib.Path,
    name: str,
    py_source: str,
) -> tuple[pathlib.Path, str]:
    if os.name == "nt":
        script = helper_dir / f"{name}_mock.py"
        script.write_text(py_source.lstrip("\n"), encoding="utf-8")
        wrapper = bin_dir / f"{name}.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        return wrapper, ".cmd"
    exe = bin_dir / name
    exe.write_text(f"#!{sys.executable}\n{py_source.lstrip()}", encoding="utf-8")
    exe.chmod(0o755)
    return exe, ""


class VerifyReleaseArchivesTests(unittest.TestCase):
    def _create_mock_bins(self, root: pathlib.Path) -> tuple[pathlib.Path, str]:
        bin_dir = root / "bins"
        helper_dir = root / "helpers"
        bin_dir.mkdir(parents=True)
        helper_dir.mkdir(parents=True)
        ext = ""
        for name, src in (
            ("forma", _MOCK_FORMA_PY),
            ("forma-mcp", _MOCK_MCP_PY),
            ("forma-print", _MOCK_PRINT_PY),
            ("forma-server", _MOCK_SERVER_PY),
            ("forma-cfd", _MOCK_CFD_PY),
            ("forma-fea", _MOCK_FEA_PY),
        ):
            _, ext = _write_mock_executable(bin_dir, helper_dir, name, src)
        return bin_dir, ext

    def _run_verifier(
        self,
        args: list[str],
        *,
        fail_mode: str = "",
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        if fail_mode:
            env["MOCK_FORMA_FAIL"] = fail_mode
        else:
            env.pop("MOCK_FORMA_FAIL", None)
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=30,
        )

    def test_passes_with_valid_extracted_binaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bin_dir, ext = self._create_mock_bins(pathlib.Path(td))
            args = ["--bin-dir", str(bin_dir), "--label", "mock-os"]
            if ext:
                args.extend(["--exe-ext", ext])
            proc = self._run_verifier(args)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("OK", proc.stdout)
            self.assertIn("mock-os", proc.stdout)

    def test_rejects_each_binary_contract_failure(self) -> None:
        for mode in (
            "forma_version",
            "eval_fail",
            "bad_obs",
            "small_glb",
            "bad_png",
            "mcp_name",
            "mcp_tools",
            "empty_profiles",
            "server_version",
            "cfd_version",
            "cfd_spec",
            "cfd_mcp_name",
            "cfd_mcp_tools",
            "fea_version",
            "fea_spec",
            "fea_mcp_name",
            "fea_mcp_tools",
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                bin_dir, ext = self._create_mock_bins(pathlib.Path(td))
                args = ["--bin-dir", str(bin_dir)]
                if ext:
                    args.extend(["--exe-ext", ext])
                proc = self._run_verifier(args, fail_mode=mode)
                self.assertNotEqual(
                    proc.returncode,
                    0,
                    f"expected failure for mode={mode}, got rc=0 stdout={proc.stdout}",
                )

    def test_fails_when_expected_binary_is_missing(self) -> None:
        for missing in ("forma-server", "forma-cfd", "forma-fea"):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as td:
                bin_dir, ext = self._create_mock_bins(pathlib.Path(td))
                (bin_dir / f"{missing}{ext}").unlink()
                args = ["--bin-dir", str(bin_dir)]
                if ext:
                    args.extend(["--exe-ext", ext])
                proc = self._run_verifier(args)
                self.assertNotEqual(proc.returncode, 0, f"expected failure when {missing} is missing")

    def test_verifies_linux_offline_sandbox_zip_entries_and_python_helper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            bin_dir, ext = self._create_mock_bins(root)

            bad_zip = root / "bad-sandbox.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("forma", b"")
                zf.writestr("extra.txt", b"unexpected")
            args = ["--bin-dir", str(bin_dir), "--sandbox-zip", str(bad_zip)]
            if ext:
                args.extend(["--exe-ext", ext])
            bad_proc = self._run_verifier(args)
            self.assertNotEqual(bad_proc.returncode, 0, "sandbox zip with unexpected entries must fail")

            if os.name == "nt":
                # Offline Sandbox Kit is Linux-only (POSIX executable `forma` inside zip).
                return

            good_zip = root / "forma-sandbox-linux-x86_64.zip"
            forma_bin = bin_dir / "forma"
            with zipfile.ZipFile(good_zip, "w") as zf:
                info = zipfile.ZipInfo("forma")
                info.external_attr = (stat.S_IFREG | 0o755) << 16
                zf.writestr(info, forma_bin.read_bytes())
                zf.write(SANDBOX_PY, arcname="forma.py")
                zf.writestr("SKILL.md", "# Forma Skill\n")

            good_proc = self._run_verifier(
                ["--bin-dir", str(bin_dir), "--sandbox-zip", str(good_zip)]
            )
            self.assertEqual(
                good_proc.returncode,
                0,
                f"stdout={good_proc.stdout}\nstderr={good_proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
