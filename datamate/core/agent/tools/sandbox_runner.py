"""
Sandboxed Python code execution via Docker (no host filesystem access).

Runs user-provided Python code in an ephemeral Docker container:

- Read-only root filesystem (--read-only)
- No network (--network none)
- 512 MB memory limit, no swap (--memory=512m --memory-swap=512m)
- 1 CPU, 50 PID limit (--cpus=1 --pids-limit=50)
- All capabilities dropped (--cap-drop ALL) + no-new-privileges
- /tmp is a 16 MB noexec tmpfs
- Runs as uid 1000 (image's sandbox_user)
- Input folder (including the script) mounted read-only at /input
- Output folder mounted read-write at /output; nothing else is writable
- 5 MB total output cap enforced WHILE the container runs (container is
  killed when output exceeds the cap)
- Per-file 1 MB read-back cap and symlink filtering on results
- 30s wall-clock timeout; on expiry the container is killed and removed
- Temp parent folder is created 0700 and deleted afterwards

Requirements: Docker daemon running and the `datamate-sandbox:latest`
image present (see tools/Dockerfile). On Windows the host shares files
with the Docker VM; the container boundary is what enforces isolation.

OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 are set inside the container
because the 50-PID limit counts threads.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

TIMEOUT_SECONDS = 30
STDOUT_LIMIT = 1 * 1024 * 1024           # 1 MB
STDERR_LIMIT = 1 * 1024 * 1024           # 1 MB
OUTPUT_SIZE_LIMIT_PER_FILE = 1 * 1024 * 1024   # 1 MB
OUTPUT_SIZE_LIMIT_TOTAL = 5 * 1024 * 1024      # 5 MB, enforced during the run
OUTPUT_POLL_SECONDS = 0.01

DOCKER_IMAGE = "datamate-sandbox:latest"
STDOUT_MARKER = b"\n[STDOUT TRUNCATED]\n"
STDERR_MARKER = b"\n[STDERR TRUNCATED]\n"


def _is_within(path: Path, base: Path) -> bool:
    """Return True if `path` resolves to a location inside `base`."""
    try:
        resolved = path.resolve()
        base_resolved = base.resolve()
        return str(resolved).startswith(str(base_resolved) + os.sep) or resolved == base_resolved
    except Exception:
        return False


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for entry in os.scandir(path):
            try:
                if entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
                elif entry.is_dir(follow_symlinks=False):
                    total += _dir_size_bytes(Path(entry.path))
            except OSError:
                continue
    except OSError:
        pass
    return total


def _read_output_files_safely(host_output_dir: Path) -> dict[str, str]:
    """Read only regular files directly inside the output folder.

    Symlinks are skipped. Any path that resolves outside the output
    directory is skipped. Per-file and total size caps are enforced.
    """
    results: dict[str, str] = {}
    if not host_output_dir.exists():
        return results

    output_dir_resolved = host_output_dir.resolve()
    total_bytes = 0

    for entry in sorted(host_output_dir.iterdir()):
        # Skip symlinks and directories
        if entry.is_symlink() or not entry.is_file():
            continue

        # Reject anything that resolves outside the output directory
        if not _is_within(entry, output_dir_resolved):
            continue

        try:
            content = entry.read_bytes()
        except Exception:
            continue

        if len(content) > OUTPUT_SIZE_LIMIT_PER_FILE:
            content = content[:OUTPUT_SIZE_LIMIT_PER_FILE] + b"\n[FILE TRUNCATED]\n"

        if total_bytes + len(content) > OUTPUT_SIZE_LIMIT_TOTAL:
            content = content[: max(0, OUTPUT_SIZE_LIMIT_TOTAL - total_bytes)] + b"\n[TOTAL OUTPUT CAP]\n"
        total_bytes += len(content)

        try:
            results[entry.name] = content.decode("utf-8", errors="replace")
        except Exception:
            continue

    return results


class _Drainer:
    """Drains a pipe into a byte buffer capped at `limit` bytes."""

    def __init__(self, stream, limit: int):
        self._stream = stream
        self._limit = limit
        self._buf = bytearray()
        self.truncated = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            try:
                chunk = self._stream.read(65536)
            except Exception:
                break
            if not chunk:
                break
            if len(self._buf) < self._limit:
                self._buf += chunk[: self._limit - len(self._buf)]
            else:
                self.truncated = True

    def result(self) -> bytes:
        self._thread.join(timeout=5)
        if self.truncated or len(self._buf) >= self._limit:
            return bytes(self._buf)
        return bytes(self._buf)


def _docker(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        timeout=30,
    )


def run_in_sandbox(code: str, input_files: dict[str, str] | None = None) -> dict[str, Any]:
    """Execute `code` in a locked-down Docker container.

    Args:
        code: Python source code to execute.
        input_files: Optional mapping of filename -> text content to place
                     in the read-only input folder before execution.

    Returns a dict with keys:
        status, returncode, stdout, stderr, output_files,
        killed_reason (None | "timeout" | "output_cap"),
        output_bytes_at_kill (int | None).
    """
    # Unique parent (0700) holding input/ (0755) and output/ (0777).
    parent_dir = Path(tempfile.mkdtemp(prefix="datamate_run_"))
    os.chmod(parent_dir, 0o700)
    host_input_dir = parent_dir / "input"
    host_output_dir = parent_dir / "output"
    host_input_dir.mkdir(mode=0o755)
    host_output_dir.mkdir(mode=0o777)

    container_name = f"datamate-sbx-{uuid.uuid4().hex[:12]}"
    killed_reason = None
    output_bytes_at_kill = None

    try:
        # Script lives in the input folder, mounted read-only at /input.
        (host_input_dir / "user_code.py").write_text(code, encoding="utf-8")

        if input_files:
            for name, content in input_files.items():
                # Prevent path traversal in caller-supplied file names
                safe_name = Path(name).name
                if not safe_name or safe_name in (".", ".."):
                    continue
                (host_input_dir / safe_name).write_text(content, encoding="utf-8")

        # Output dir must be writable by uid 1000 inside the container
        os.chmod(host_output_dir, 0o777)

        cmd = [
            "docker", "run", "--rm",
            "--name", container_name,
            "--network", "none",
            "--memory=512m",
            "--memory-swap=512m",
            "--cpus=1",
            "--pids-limit=50",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--read-only",
            "--tmpfs", "/tmp:size=16m,noexec",
            "--user", "1000",
            "-e", "OMP_NUM_THREADS=1",
            "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "PYTHONUNBUFFERED=1",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "DATAMATE_INPUT_DIR=/input",
            "-e", "DATAMATE_OUTPUT_DIR=/output",
            "-v", f"{host_input_dir}:/input:ro",
            "-v", f"{host_output_dir}:/output",
            "-w", "/output",
            DOCKER_IMAGE,
            "python", "/input/user_code.py",
        ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        out_drain = _Drainer(proc.stdout, STDOUT_LIMIT)
        err_drain = _Drainer(proc.stderr, STDERR_LIMIT)

        start = time.monotonic()
        while True:
            ret = proc.poll()
            if ret is not None:
                break
            current_size = _dir_size_bytes(host_output_dir)
            if current_size > OUTPUT_SIZE_LIMIT_TOTAL:
                output_bytes_at_kill = current_size
                killed_reason = "output_cap"
                _docker("kill", container_name)
                _docker("rm", "-f", container_name)
                break
            if time.monotonic() - start > TIMEOUT_SECONDS:
                killed_reason = "timeout"
                _docker("kill", container_name)
                _docker("rm", "-f", container_name)
                break
            time.sleep(OUTPUT_POLL_SECONDS)

        try:
            returncode = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            _docker("kill", container_name)
            _docker("rm", "-f", container_name)
            try:
                returncode = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                returncode = proc.wait(timeout=5)

        stdout_bytes = out_drain.result()
        stderr_bytes = err_drain.result()

        if killed_reason == "timeout":
            returncode = -1
            stderr_bytes = stderr_bytes + f"\nTimeout: code exceeded {TIMEOUT_SECONDS} seconds\n".encode("utf-8")
        elif killed_reason == "output_cap":
            returncode = -1
            stderr_bytes = stderr_bytes + b"\nOutput size limit exceeded (5 MB)\n"

        out_truncated = len(stdout_bytes) >= STDOUT_LIMIT
        if out_truncated:
            stdout_bytes = stdout_bytes[:STDOUT_LIMIT] + STDOUT_MARKER
        err_truncated = len(stderr_bytes) >= STDERR_LIMIT
        if err_truncated:
            stderr_bytes = stderr_bytes[:STDERR_LIMIT] + STDERR_MARKER

        output_files = _read_output_files_safely(host_output_dir)

        return {
            "status": "success" if returncode == 0 else ("killed" if killed_reason else "error"),
            "returncode": returncode,
            "stdout": stdout_bytes.decode("utf-8", errors="replace"),
            "stderr": stderr_bytes.decode("utf-8", errors="replace"),
            "output_files": output_files,
            "killed_reason": killed_reason,
            "output_bytes_at_kill": output_bytes_at_kill,
        }

    except Exception as exc:
        return {
            "status": "error",
            "returncode": -1,
            "stdout": "",
            "stderr": f"sandbox runner error: {exc}",
            "output_files": {},
            "killed_reason": None,
            "output_bytes_at_kill": None,
        }
    finally:
        # Best-effort container cleanup (normally removed by --rm or the kills above)
        try:
            _docker("rm", "-f", container_name)
        except Exception:
            pass
        shutil.rmtree(parent_dir, ignore_errors=True)
