#!/usr/bin/env python3
"""Cross-platform smoke verifier for extracted Forma release binaries and Linux Offline Sandbox Kit.

Invoked by Linux, macOS, and Windows jobs in `.github/workflows/server-release.yml`
after each OS job runs its platform-specific archive-entry and linkage/signature/PE checks.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import zipfile

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
EXPECTED_MCP_TOOLS = ["eval", "export", "inspect", "tx"]
EXPECTED_CFD_MCP_TOOLS = ["cfd_compare", "cfd_inspect", "cfd_lint_udf", "cfd_run"]
EXPECTED_FEA_MCP_TOOLS = ["fea_compare", "fea_inspect", "fea_lint_inp", "fea_run"]
EXPECTED_SANDBOX_ENTRIES = ["SKILL.md", "forma", "forma.py"]

_SANDBOX_CHECK_CODE = r"""
import sys
sandbox_dir = sys.argv[1]
sys.path.insert(0, sandbox_dir)
import forma

obs = forma.eval_pipe("flange = box(4,2,0.4) | cut(cyl(0.5,1))", strict=True)
assert "WT=ok" in obs and "NM=0" in obs, f"unexpected sandbox eval_pipe output: {obs}"
glb = forma.export_mesh("a = box(1,1,1)", "glb")
assert len(glb) > 200, f"expected >200 byte GLB from sandbox, got {len(glb)}"
png = forma.render_png("a = box(1,1,1)", 128)
assert png.startswith(b"\x89PNG\r\n\x1a\n"), f"invalid PNG header from sandbox: {png[:8]!r}"
svg = forma.draw_svg("a = box(1,1,1)")
assert "<svg" in svg, "expected <svg in sandbox draw_svg output"
"""


def _bin_path(bin_dir: pathlib.Path, name: str, exe_ext: str) -> pathlib.Path:
    filename = name if (not exe_ext or name.lower().endswith(exe_ext.lower())) else f"{name}{exe_ext}"
    path = bin_dir / filename
    if not path.is_file():
        raise AssertionError(f"Missing expected binary: {path}")
    return path


def _run_bytes(
    cmd: list[str],
    *,
    stdin_bytes: bytes | None = None,
    timeout: float = 15.0,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        input=stdin_bytes,
        capture_output=True,
        timeout=timeout,
        env=env,
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    return proc.returncode, stdout, stderr


def _verify_mcp_server(
    cmd: list[str],
    *,
    expected_server_name: str,
    expected_tools: list[str],
    label: str,
) -> None:
    mcp_req = (
        b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n'
        b'{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}\n'
    )
    rc, mcp_out, mcp_err = _run_bytes(cmd, stdin_bytes=mcp_req, timeout=15.0)
    if rc != 0:
        raise AssertionError(f"{label} exited {rc}: stdout={mcp_out!r} stderr={mcp_err!r}")
    lines = [ln for ln in mcp_out.splitlines() if ln.strip()]
    if len(lines) != 2:
        raise AssertionError(f"Expected 2 JSON-RPC lines from {label}, got {len(lines)}: {mcp_out!r}")
    init_resp = json.loads(lines[0])
    list_resp = json.loads(lines[1])
    server_name = init_resp.get("result", {}).get("serverInfo", {}).get("name")
    if server_name != expected_server_name:
        raise AssertionError(
            f"Unexpected {label} initialize serverInfo.name: expected {expected_server_name!r}, got {init_resp!r}"
        )
    tools = sorted(t["name"] for t in list_resp.get("result", {}).get("tools", []))
    if tools != expected_tools:
        raise AssertionError(
            f"Unexpected {label} tools: expected {expected_tools}, got {tools}"
        )


def verify_binaries(
    bin_dir: pathlib.Path,
    *,
    exe_ext: str,
    work_dir: pathlib.Path,
) -> None:
    forma_bin = _bin_path(bin_dir, "forma", exe_ext)
    mcp_bin = _bin_path(bin_dir, "forma-mcp", exe_ext)
    print_bin = _bin_path(bin_dir, "forma-print", exe_ext)
    server_bin = _bin_path(bin_dir, "forma-server", exe_ext)
    cfd_bin = _bin_path(bin_dir, "forma-cfd", exe_ext)
    fea_bin = _bin_path(bin_dir, "forma-fea", exe_ext)

    # 1. forma --version and eval --strict with CRLF line continuation + GLB/PNG output
    rc, out, err = _run_bytes([str(forma_bin), "--version"])
    if rc != 0 or not out.strip().startswith("forma "):
        raise AssertionError(f"Unexpected forma --version (rc={rc}): stdout={out!r} stderr={err!r}")

    glb_path = work_dir / "flange.glb"
    png_path = work_dir / "flange.png"
    pipe_script = b"flange = box(4,2,0.4) \\\r\n  | cut(cyl(0.5,1))\r\n"
    rc, obs, err = _run_bytes(
        [str(forma_bin), "eval", "--strict", "--out", str(glb_path), "--render", str(png_path)],
        stdin_bytes=pipe_script,
        timeout=30.0,
    )
    if rc != 0 or "WT=ok" not in obs or "NM=0" not in obs:
        raise AssertionError(f"forma eval --strict failed (rc={rc}): stdout={obs!r} stderr={err!r}")
    if not glb_path.is_file() or glb_path.stat().st_size <= 200:
        size = glb_path.stat().st_size if glb_path.is_file() else 0
        raise AssertionError(f"Expected >200 byte GLB output at {glb_path}, got {size} bytes")
    if not png_path.is_file():
        raise AssertionError(f"Missing rendered PNG output: {png_path}")
    png_bytes = png_path.read_bytes()
    if not png_bytes.startswith(PNG_MAGIC):
        raise AssertionError(f"Invalid PNG signature at {png_path}: {png_bytes[:8]!r}")

    # 2. forma-mcp stdio JSON-RPC 2.0 initialize + tools/list
    _verify_mcp_server(
        [str(mcp_bin)],
        expected_server_name="forma-mcp",
        expected_tools=EXPECTED_MCP_TOOLS,
        label="forma-mcp",
    )

    # 3. forma-print --version and profiles --json
    rc, out, err = _run_bytes([str(print_bin), "--version"])
    if rc != 0 or not out.strip().startswith("forma-print "):
        raise AssertionError(
            f"Unexpected forma-print --version (rc={rc}): stdout={out!r} stderr={err!r}"
        )
    rc, out, err = _run_bytes([str(print_bin), "profiles", "--json"])
    if rc != 0:
        raise AssertionError(f"forma-print profiles --json failed (rc={rc}): stderr={err!r}")
    pdata = json.loads(out)
    if not pdata.get("printers") or not pdata.get("materials"):
        raise AssertionError(f"Expected non-empty printers and materials from forma-print: {pdata!r}")

    # 4. forma-server --version
    rc, out, err = _run_bytes([str(server_bin), "--version"])
    if rc != 0 or not out.strip().startswith("forma-server "):
        raise AssertionError(
            f"Unexpected forma-server --version (rc={rc}): stdout={out!r} stderr={err!r}"
        )

    # 5. forma-cfd --version, spec, and opt-in --mcp stdio JSON-RPC 2.0
    rc, out, err = _run_bytes([str(cfd_bin), "--version"])
    if rc != 0 or not out.strip().startswith("forma-cfd "):
        raise AssertionError(
            f"Unexpected forma-cfd --version (rc={rc}): stdout={out!r} stderr={err!r}"
        )
    rc, out, err = _run_bytes([str(cfd_bin), "spec"])
    if rc != 0 or "forma-cfd" not in out or "[bc." not in out:
        raise AssertionError(
            f"Unexpected forma-cfd spec output (rc={rc}): stdout={out!r} stderr={err!r}"
        )
    _verify_mcp_server(
        [str(cfd_bin), "--mcp"],
        expected_server_name="forma-cfd-mcp",
        expected_tools=EXPECTED_CFD_MCP_TOOLS,
        label="forma-cfd --mcp",
    )

    # 6. forma-fea --version, spec --presets, and opt-in --mcp stdio JSON-RPC 2.0
    rc, out, err = _run_bytes([str(fea_bin), "--version"])
    if rc != 0 or not out.strip().startswith("forma-fea "):
        raise AssertionError(
            f"Unexpected forma-fea --version (rc={rc}): stdout={out!r} stderr={err!r}"
        )
    rc, out, err = _run_bytes([str(fea_bin), "spec", "--presets"])
    if rc != 0 or "forma-fea" not in out or "al_6061_t6" not in out or "pla_fdm" not in out:
        raise AssertionError(
            f"Unexpected forma-fea spec --presets output (rc={rc}): stdout={out!r} stderr={err!r}"
        )
    _verify_mcp_server(
        [str(fea_bin), "--mcp"],
        expected_server_name="forma-fea-mcp",
        expected_tools=EXPECTED_FEA_MCP_TOOLS,
        label="forma-fea --mcp",
    )


def verify_sandbox_zip(sandbox_zip: pathlib.Path, *, work_dir: pathlib.Path) -> None:
    if not sandbox_zip.is_file():
        raise AssertionError(f"Missing Offline Sandbox Kit zip: {sandbox_zip}")
    sandbox_dir = work_dir / "sandbox"
    with zipfile.ZipFile(sandbox_zip) as zf:
        entries = sorted(zf.namelist())
        if entries != EXPECTED_SANDBOX_ENTRIES:
            raise AssertionError(
                f"Offline Sandbox Kit entries mismatch: expected {EXPECTED_SANDBOX_ENTRIES}, got {entries}"
            )
        zf.extractall(sandbox_dir)

    extracted_bin = sandbox_dir / "forma"
    if os.name != "nt" and extracted_bin.is_file():
        mode = extracted_bin.stat().st_mode
        os.chmod(extracted_bin, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    env = os.environ.copy()
    env.pop("FORMA_BIN", None)
    rc, out, err = _run_bytes(
        [sys.executable, "-c", _SANDBOX_CHECK_CODE, str(sandbox_dir)],
        timeout=30.0,
        env=env,
    )
    if rc != 0:
        raise AssertionError(
            f"Offline Sandbox Kit Python smoke failed (rc={rc}): stdout={out!r} stderr={err!r}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke test extracted Forma release binaries across Linux, macOS, and Windows."
    )
    parser.add_argument(
        "--bin-dir",
        required=True,
        type=pathlib.Path,
        help="Directory containing extracted forma, forma-mcp, forma-print, forma-server, forma-cfd, and forma-fea binaries.",
    )
    parser.add_argument(
        "--exe-ext",
        default=".exe" if sys.platform == "win32" else "",
        help="Executable suffix (defaults to '.exe' on Windows, '' on POSIX).",
    )
    parser.add_argument(
        "--sandbox-zip",
        type=pathlib.Path,
        default=None,
        help="Optional Linux Offline Sandbox Kit zip path to extract and smoke-test.",
    )
    parser.add_argument(
        "--label",
        default=sys.platform,
        help="Platform label printed in the final OK summary line.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        with tempfile.TemporaryDirectory(prefix="forma-release-smoke-") as td:
            work_dir = pathlib.Path(td)
            verify_binaries(args.bin_dir, exe_ext=args.exe_ext, work_dir=work_dir)
            if args.sandbox_zip is not None:
                verify_sandbox_zip(args.sandbox_zip, work_dir=work_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"ERR: {exc}", file=sys.stderr)
        return 1

    suffix = " & Offline Sandbox Kit" if args.sandbox_zip is not None else ""
    print(f"OK {args.label} packaged archives{suffix} verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
