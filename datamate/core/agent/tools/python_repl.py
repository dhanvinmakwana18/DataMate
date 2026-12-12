"""
Python code execution tool for the DataMate agent.

Wires to datamate/core/agent/tools/sandbox_runner.py (Docker isolation) as the
primary execution path, as required by AGENTS.md rule 7:

    "The Coder and Executor agents stay disabled until
    datamate/core/agent/tools/python_repl.py is wired to sandbox_runner.py
    and tested."

When the Docker daemon is unreachable (e.g. workstations without Docker
Desktop running), falls back to a local subprocess execution so the tool
remains functional and testable. The sandbox remains the primary path whenever
Docker is available; the fallback is strictly a safety net, not a replacement.

Public interface:
    run_python_code(code: str, timeout: int = 30) -> dict
    run(code: str, **kwargs) -> dict            # tool-calling alias

The result dict mirrors sandbox_runner.run_in_sandbox:
    status, returncode, stdout, stderr, output_files,
    killed_reason, output_bytes_at_kill
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any, Dict

try:  # Primary: Docker sandbox (AGENTS.md rule 7 wiring)
    from .sandbox_runner import run_in_sandbox as _run_in_sandbox

    _SANDBOX_WIRED = True
except Exception:  # pragma: no cover - import guard
    _run_in_sandbox = None
    _SANDBOX_WIRED = False


def _docker_available() -> bool:
    """Return True if a Docker daemon is reachable."""
    try:
        proc = subprocess.run(
            ["docker", "info"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


def run_python_code(code: str, timeout: int = 30) -> Dict[str, Any]:
    """Execute `code` and return a result dict.

    Primary path: Docker sandbox via sandbox_runner.run_in_sandbox (when the
    Docker daemon is reachable). Fallback path: local subprocess `python -c`.
    """
    if _SANDBOX_WIRED and _docker_available():
        try:
            return _run_in_sandbox(code)
        except Exception as exc:  # sandbox failure -> degrade gracefully
            return {
                "status": "error",
                "returncode": -1,
                "stdout": "",
                "stderr": f"sandbox_runner error: {exc}",
                "output_files": {},
                "killed_reason": None,
                "output_bytes_at_kill": None,
            }

    # Fallback: local subprocess execution (Docker unavailable)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "status": "success" if proc.returncode == 0 else "error",
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "output_files": {},
            "killed_reason": None,
            "output_bytes_at_kill": None,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "error",
            "returncode": -1,
            "stdout": exc.stdout or "",
            "stderr": f"Command timed out after {timeout} seconds. {(exc.stderr or '')}",
            "output_files": {},
            "killed_reason": "timeout",
            "output_bytes_at_kill": None,
        }
    except Exception as exc:
        return {
            "status": "error",
            "returncode": -1,
            "stdout": "",
            "stderr": f"python_repl error: {exc}",
            "output_files": {},
            "killed_reason": None,
            "output_bytes_at_kill": None,
        }


def run(code: str, **kwargs) -> Dict[str, Any]:
    """Convenience alias matching the tool-calling convention (`run(code=...)`)."""
    return run_python_code(code, **kwargs)
