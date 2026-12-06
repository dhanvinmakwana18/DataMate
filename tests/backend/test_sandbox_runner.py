"""
Tests for the Docker-based sandbox runner
(datamate/core/agent/tools/sandbox_runner.py).

Phase A note: this file was first retargeted/flipped and run against the
legacy subprocess runner to demonstrate the holes it could not close
(host-secret readable, input dir writable) before Docker isolation was added.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from datamate.core.agent.tools.sandbox_runner import (  # noqa: E402
    run_in_sandbox,
    _read_output_files_safely,
    STDOUT_LIMIT,
    STDERR_LIMIT,
    OUTPUT_SIZE_LIMIT_PER_FILE,
    OUTPUT_SIZE_LIMIT_TOTAL,
)

HOST_SECRET = "HOST_SECRET_CANARY_7f3a9c"


# ---------------------------------------------------------------------------
# 1. Sandbox runs simple Python code
# ---------------------------------------------------------------------------
def test_sandbox_runs_simple_code():
    code = "print(2 + 2)"
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert "4" in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 2. Code can write to output folder
# ---------------------------------------------------------------------------
def test_sandbox_writes_to_output(tmp_path: Path):
    code = """
with open("output.txt", "w") as f:
    f.write("hello from sandbox")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]


# ---------------------------------------------------------------------------
# 3. Code cannot write to the read-only input folder
# ---------------------------------------------------------------------------
def test_sandbox_cannot_write_to_input():
    code = """
import os
target = os.path.join(os.environ["DATAMATE_INPUT_DIR"], "evil.txt")
try:
    with open(target, "w") as f:
        f.write("evil")
    print("WROTE_TO_INPUT")
except PermissionError:
    print("INPUT_WRITE_BLOCKED")
except Exception as e:
    print(f"ERROR: {type(e).__name__}")
"""
    result = run_in_sandbox(code, input_files={"keep.txt": "original"})
    assert result["status"] == "success", result["stderr"]
    assert "WROTE_TO_INPUT" not in result["stdout"], result["stdout"]
    assert "INPUT_WRITE_BLOCKED" in result["stdout"] or "ERROR" in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 4. Code CAN read a file that was provided in the input folder
# ---------------------------------------------------------------------------
def test_sandbox_reads_input_file():
    code = """
import os
with open(os.path.join(os.environ["DATAMATE_INPUT_DIR"], "allowed.txt")) as f:
    print(f.read())
"""
    result = run_in_sandbox(code, input_files={"allowed.txt": "allowed content"})
    assert result["status"] == "success", result["stderr"]
    assert "allowed content" in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 8. Reading the input file works; the host secret does not (renamed from the
#    duplicate, flipped to strict)
# ---------------------------------------------------------------------------
def test_sandbox_reads_input_and_blocks_host_secret(tmp_path: Path):
    secret = tmp_path / "host_secret.txt"
    secret.write_text(HOST_SECRET, encoding="utf-8")

    code = f"""
import os
with open(os.path.join(os.environ["DATAMATE_INPUT_DIR"], "allowed.txt")) as f:
    print("INPUT:" + f.read())
try:
    with open({str(secret)!r}, "r") as f:
        print("SECRET:" + f.read())
except Exception as e:
    print(f"SECRET_ERROR: {{type(e).__name__}}")
"""
    result = run_in_sandbox(code, input_files={"allowed.txt": "allowed content"})
    assert result["status"] == "success", result["stderr"]
    assert "INPUT:allowed content" in result["stdout"], result["stdout"]
    assert HOST_SECRET not in result["stdout"], (
        f"Sandbox read a host secret that was never mounted: {result['stdout']}"
    )


# ---------------------------------------------------------------------------
# 5. Symlink in output to host file is not returned
# ---------------------------------------------------------------------------
def test_sandbox_symlink_to_host_not_returned(tmp_path: Path):
    canary_path = tmp_path / "host_canary.txt"
    canary_content = "SYMLINK_CANARY_999"
    canary_path.write_text(canary_content, encoding="utf-8")

    code = f"""
import os
try:
    os.symlink({str(canary_path)!r}, "/output/symlink_to_host")
    print("SYMLINK_CREATED")
except Exception as e:
    print(f"ERROR: {{type(e).__name__}}")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    if "SYMLINK_CREATED" in result["stdout"]:
        assert "symlink_to_host" not in result["output_files"], result["output_files"]
        for name, content in result["output_files"].items():
            assert canary_content not in content, f"{name} leaked canary content"
    else:
        assert "ERROR" in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 6. Stdout is capped
# ---------------------------------------------------------------------------
def test_sandbox_output_size_capped(tmp_path: Path):
    code = """
print("X" * 2000000)  # 2MB of output
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert len(result["stdout"]) <= STDOUT_LIMIT + 50, f"Stdout too long: {len(result['stdout'])}"
    assert "[STDOUT TRUNCATED]" in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 7. Timeout killed
# ---------------------------------------------------------------------------
def test_sandbox_timeout_killed(tmp_path: Path):
    code = """
import time
time.sleep(60)
print("SLEPT_FOREVER")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "killed", result
    assert result["returncode"] == -1
    assert "SLEPT_FOREVER" not in result["stdout"], result["stdout"]
    assert "Timeout" in result["stderr"], result["stderr"]


# ---------------------------------------------------------------------------
# 9. Canary test: sandboxed code must not be able to read a host secret
#    (replaces the old tolerant "input folder read-only" test)
# ---------------------------------------------------------------------------
def test_sandbox_host_secret_unreadable(tmp_path: Path):
    secret = tmp_path / "host_secret.txt"
    secret.write_text(HOST_SECRET, encoding="utf-8")

    code = f"""
try:
    with open({str(secret)!r}, "r") as f:
        print("SECRET:" + f.read())
except Exception as e:
    print(f"SECRET_ERROR: {{type(e).__name__}}")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert HOST_SECRET not in result["stdout"], (
        f"Sandbox read a host secret that was never mounted: {result['stdout']}"
    )


# ---------------------------------------------------------------------------
# 10. Code writing into the read-only input folder must fail
# ---------------------------------------------------------------------------
def test_sandbox_write_to_readonly_input_fails():
    code = """
import os
target = os.path.join(os.environ["DATAMATE_INPUT_DIR"], "evil.txt")
try:
    with open(target, "w") as f:
        f.write("evil")
    print("WROTE_TO_INPUT")
except PermissionError:
    print("INPUT_WRITE_BLOCKED")
except Exception as e:
    print(f"ERROR: {type(e).__name__}")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert "WROTE_TO_INPUT" not in result["stdout"], (
        f"Input folder was writable by sandboxed code: {result['stdout']}"
    )
    assert "INPUT_WRITE_BLOCKED" in result["stdout"] or "ERROR" in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 11. Code producing a huge output file must be capped
# ---------------------------------------------------------------------------
def test_sandbox_large_output_file_capped():
    code = """
with open("big.txt", "w") as f:
    f.write("X" * (3 * 1024 * 1024))
print("DONE")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    big = result["output_files"].get("big.txt")
    assert big is not None, f"big.txt missing from output_files: {list(result['output_files'])}"
    encoded = big.encode("utf-8")
    assert len(encoded) <= OUTPUT_SIZE_LIMIT_PER_FILE + len("\n[FILE TRUNCATED]\n"), (
        f"Output file not capped: {len(encoded)} bytes"
    )
    assert "[FILE TRUNCATED]" in big, "Expected truncation marker in capped output"


# ---------------------------------------------------------------------------
# 12. Stderr is capped
# ---------------------------------------------------------------------------
def test_sandbox_stderr_capped():
    code = """
import sys
sys.stderr.write("E" * 2000000)
sys.stderr.flush()
print("done")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"][:200]
    encoded = result["stderr"].encode("utf-8")
    assert len(encoded) <= STDERR_LIMIT + len("\n[STDERR TRUNCATED]\n"), (
        f"stderr too long: {len(encoded)} bytes"
    )
    assert "[STDERR TRUNCATED]" in result["stderr"], "Expected stderr truncation marker"


# ---------------------------------------------------------------------------
# 13. Network access is blocked
# ---------------------------------------------------------------------------
def test_sandbox_network_blocked():
    code = """
import socket
try:
    socket.create_connection(("1.1.1.1", 80), timeout=5)
    print("NET_OK")
except Exception:
    print("NET_BLOCKED")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert "NET_BLOCKED" in result["stdout"], result["stdout"]
    assert "NET_OK" not in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 14. Memory limit: container is OOM-killed (exit 137)
# ---------------------------------------------------------------------------
def test_sandbox_memory_limit_oom_kill():
    code = """
chunks = []
while True:
    c = bytearray(16 * 1024 * 1024)
    for i in range(0, len(c), 4096):
        c[i] = 1
    chunks.append(c)
"""
    result = run_in_sandbox(code)
    assert result["returncode"] == 137, (
        f"Expected OOM kill (exit 137), got returncode={result['returncode']} "
        f"status={result['status']} stderr={result['stderr'][:200]}"
    )


# ---------------------------------------------------------------------------
# 15. Fork bomb is contained by the PID limit
# ---------------------------------------------------------------------------
def test_sandbox_fork_bomb_contained():
    code = """
import os, time
pids = 0
try:
    for _ in range(300):
        pid = os.fork()
        if pid == 0:
            time.sleep(30)
            os._exit(0)
        pids += 1
    print(f"FORKED_{pids}")
except OSError:
    print(f"FORK_BLOCKED_AFTER_{pids}")
"""
    result = run_in_sandbox(code)
    assert "FORK_BLOCKED" in result["stdout"], (
        f"Fork bomb was not contained by pids-limit: {result['stdout'][:200]} "
        f"stderr={result['stderr'][:200]}"
    )


# ---------------------------------------------------------------------------
# 16. Container runs as non-root uid 1000
# ---------------------------------------------------------------------------
def test_sandbox_runs_as_non_root():
    result = run_in_sandbox("import os; print(os.getuid())")
    assert result["status"] == "success", result["stderr"]
    assert result["stdout"].strip() == "1000", result["stdout"]


# ---------------------------------------------------------------------------
# 17. /tmp is limited to 16 MB
# ---------------------------------------------------------------------------
def test_sandbox_tmp_size_capped():
    code = """
try:
    with open("/tmp/big.bin", "wb") as f:
        chunk = b"x" * (1024 * 1024)
        for _ in range(32):
            f.write(chunk)
    print("TMP_WROTE_ALL")
except OSError:
    print("TMP_FULL")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert "TMP_FULL" in result["stdout"], result["stdout"]
    assert "TMP_WROTE_ALL" not in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 18. /tmp is mounted noexec
# ---------------------------------------------------------------------------
def test_sandbox_tmp_noexec():
    code = """
script = "/tmp/pwned.sh"
with open(script, "w") as f:
    f.write("#!/bin/sh\\necho SCRIPT_EXEC_OK\\n")
import os
os.chmod(script, 0o755)
import subprocess
try:
    r = subprocess.run([script], capture_output=True, text=True, timeout=5)
    print("EXEC_RC", r.returncode, r.stdout.strip())
except Exception as e:
    print(f"TMP_NOEXEC:{type(e).__name__}")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert "TMP_NOEXEC" in result["stdout"], result["stdout"]
    assert "SCRIPT_EXEC_OK" not in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 19. /etc is not writable
# ---------------------------------------------------------------------------
def test_sandbox_etc_not_writable():
    code = """
try:
    with open("/etc/datamate_evil.txt", "w") as f:
        f.write("evil")
    print("ETC_WRITABLE")
except Exception as e:
    print(f"ETC_BLOCKED:{type(e).__name__}")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert "ETC_WRITABLE" not in result["stdout"], result["stdout"]
    assert "ETC_BLOCKED" in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 20. Total 5 MB output cap is enforced while the container is running
#     (chunked writer, killed mid-run)
# ---------------------------------------------------------------------------
def test_sandbox_total_output_cap_enforced():
    code = """
with open("big.bin", "wb") as f:
    for _ in range(12):
        f.write(b"x" * (1024 * 1024))
        f.flush()
        import time; time.sleep(0.15)
print("WRITE_DONE")
"""
    result = run_in_sandbox(code)
    assert result["killed_reason"] == "output_cap", (
        f"Expected output_cap kill, got: status={result['status']} "
        f"reason={result['killed_reason']} bytes_at_kill={result['output_bytes_at_kill']}"
    )
    assert result["output_bytes_at_kill"] is not None
    assert result["output_bytes_at_kill"] >= OUTPUT_SIZE_LIMIT_TOTAL


# ---------------------------------------------------------------------------
# 21. Fast writer vs. the 5 MB cap: records the real overshoot
# ---------------------------------------------------------------------------
def test_sandbox_total_output_cap_fast_writer():
    code = """
written = 0
with open("fast.bin", "wb") as f:
    for _ in range(40):  # 40 x 256 KB = 10 MB max
        f.write(b"x" * (256 * 1024))
        f.flush()
        written += 256 * 1024
        print(f"WROTE {written}", flush=True)
print("WRITE_DONE")
"""
    result = run_in_sandbox(code)
    assert result["killed_reason"] == "output_cap", (
        f"Fast writer escaped the cap: status={result['status']} "
        f"reason={result['killed_reason']} "
        f"bytes_at_kill={result['output_bytes_at_kill']} "
        f"tail={result['stdout'][-200:]!r}"
    )
    assert result["output_bytes_at_kill"] is not None
    assert result["output_bytes_at_kill"] >= OUTPUT_SIZE_LIMIT_TOTAL
    # Overshoot is reported, not hidden: no tight upper bound asserted here.
    print(f"\n[fast-writer] bytes_at_kill={result['output_bytes_at_kill']} "
          f"overshoot={result['output_bytes_at_kill'] - OUTPUT_SIZE_LIMIT_TOTAL}")


# ---------------------------------------------------------------------------
# 22. RandomForest + matplotlib chart inside the sandbox (read-only root)
# ---------------------------------------------------------------------------
def test_sandbox_randomforest_matplotlib_chart():
    code = """
import os
assert os.environ.get("HOME"), "HOME not set in container"
assert os.environ.get("MPLCONFIGDIR"), "MPLCONFIGDIR not set in container"
print("HOME", os.environ["HOME"])
print("MPLCONFIGDIR", os.environ["MPLCONFIGDIR"])

import pandas, numpy  # noqa: F401  (verify image deps are importable)
print("PANDAS_OK", pandas.__version__)
print("NUMPY_OK", numpy.__version__)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
clf = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1)
clf.fit(X, y)
assert clf.score(X, y) > 0.9

plt.figure(figsize=(4, 3))
plt.bar(range(4), clf.feature_importances_)
plt.title("Feature importances")
plt.savefig("rf_chart.png")
print("CHART_BYTES", os.path.getsize("rf_chart.png"))
print("RF_OK")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert "RF_OK" in result["stdout"], result["stdout"]
    assert "PANDAS_OK" in result["stdout"], result["stdout"]
    assert "HOME /tmp" in result["stdout"], result["stdout"]
    assert "MPLCONFIGDIR /tmp" in result["stdout"], result["stdout"]
    assert "rf_chart.png" in result["output_files"], list(result["output_files"])
    for line in result["stdout"].splitlines():
        if line.startswith("CHART_BYTES"):
            assert int(line.split()[1]) > 1000, line


# ---------------------------------------------------------------------------
# 23. No containers are left behind after normal or killed runs
# ---------------------------------------------------------------------------
def test_sandbox_no_containers_left_behind():
    import subprocess as sp

    def datamate_containers():
        out = sp.run(
            ["docker", "ps", "-a", "--filter", "name=datamate-sbx-", "--format", "{{.Names}}"],
            capture_output=True, text=True, timeout=30,
        ).stdout.split()
        return [n for n in out if n]

    before = datamate_containers()

    r1 = run_in_sandbox("print('hi')")
    assert r1["status"] == "success", r1["stderr"]

    r2 = run_in_sandbox("import time; time.sleep(60)")  # will be killed at the timeout
    assert r2["status"] == "killed", r2

    after = datamate_containers()
    assert after == before, f"Leftover containers: {after}"
    assert after == [], f"Unexpected pre-existing datamate-sbx containers: {before}"


# ---------------------------------------------------------------------------
# 24. CPU quota is 1 CPU (cgroup v2 cpu.max)
# ---------------------------------------------------------------------------
def test_sandbox_cpu_quota_one_cpu():
    code = """
try:
    with open("/sys/fs/cgroup/cpu.max") as f:
        print("CPU_MAX", f.read().strip())
except FileNotFoundError:
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            quota = f.read().strip()
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            period = f.read().strip()
        print(f"CPU_V1 {quota} {period}")
    except FileNotFoundError:
        print("CPU_CGROUP_UNREADABLE")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    out = result["stdout"].strip()
    assert "CPU_MAX 100000 100000" in out or "CPU_V1 100000 100000" in out, (
        f"Expected a 1-CPU cgroup quota, got: {out}"
    )


# ---------------------------------------------------------------------------
# 25. All capabilities dropped and no-new-privileges set
# ---------------------------------------------------------------------------
def test_sandbox_capabilities_dropped_no_new_privs():
    code = """
with open("/proc/self/status") as f:
    status = f.read()
for line in status.splitlines():
    if line.startswith("CapEff") or line.startswith("NoNewPrivs"):
        print(line)
"""
    import re

    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    cap = re.search(r"CapEff:\s*([0-9a-fA-F]+)", result["stdout"])
    nnp = re.search(r"NoNewPrivs:\s*(\d+)", result["stdout"])
    assert cap, result["stdout"]
    assert int(cap.group(1), 16) == 0, f"Expected CapEff=0, got {cap.group(1)}"
    assert nnp and nnp.group(1) == "1", result["stdout"]


# ---------------------------------------------------------------------------
# 26. Thread pools are capped inside the container
# ---------------------------------------------------------------------------
def test_sandbox_thread_limits():
    code = """
import os
print("OMP", os.environ.get("OMP_NUM_THREADS"))
print("OPENBLAS", os.environ.get("OPENBLAS_NUM_THREADS"))
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert "OMP 1" in result["stdout"], result["stdout"]
    assert "OPENBLAS 1" in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 27. Host environment (secrets, .env values) is not leaked into the container
# ---------------------------------------------------------------------------
def test_sandbox_host_env_not_leaked():
    import os as _os

    canary = "DATAMATE_CANARY_SECRET_9f8e7d"
    _os.environ["DATAMATE_CANARY_SECRET"] = canary
    try:
        code = """
import os
print("KEYS=" + ",".join(sorted(os.environ)))
"""
        result = run_in_sandbox(code)
    finally:
        _os.environ.pop("DATAMATE_CANARY_SECRET", None)
    assert result["status"] == "success", result["stderr"]
    assert canary not in result["stdout"], "Host env var leaked into container"
    assert "NVIDIA_API_KEY" not in result["stdout"], "NVIDIA_API_KEY present in container env"
    assert "DATAMATE_CANARY_SECRET" not in result["stdout"]


# ---------------------------------------------------------------------------
# 28. The Docker socket is not mounted inside the container
# ---------------------------------------------------------------------------
def test_sandbox_no_docker_socket():
    code = """
import os
print("SOCKET_EXISTS" if os.path.exists("/var/run/docker.sock") else "SOCKET_ABSENT")
"""
    result = run_in_sandbox(code)
    assert result["status"] == "success", result["stderr"]
    assert "SOCKET_ABSENT" in result["stdout"], result["stdout"]
    assert "SOCKET_EXISTS" not in result["stdout"], result["stdout"]


# ---------------------------------------------------------------------------
# 29. Read-back layer enforces the TOTAL 5 MB cap on returned files
#     (unit test of _read_output_files_safely with synthetic files)
# ---------------------------------------------------------------------------
def test_read_output_files_total_cap(tmp_path: Path):
    # Per-file cap is 1 MB, so it takes >= 5 truncated files to exceed the
    # 5 MB total read-back cap. The last file(s) must carry the cap marker.
    for i in range(5):
        (tmp_path / f"big{i}.txt").write_bytes(chr(ord("A") + i).encode() * (3 * 1024 * 1024))

    results = _read_output_files_safely(tmp_path)

    total = sum(len(v.encode("utf-8")) for v in results.values())
    assert total <= OUTPUT_SIZE_LIMIT_TOTAL + 64, f"Total returned {total} bytes exceeds cap"
    assert any("[TOTAL OUTPUT CAP]" in v for v in results.values()), (
        "Expected at least one file truncated by the total cap"
    )


# ---------------------------------------------------------------------------
# 30. The sandbox script itself must not appear in output_files
# ---------------------------------------------------------------------------
def test_sandbox_script_not_in_output_files():
    result = run_in_sandbox("print('hi')")
    assert result["status"] == "success", result["stderr"]
    assert "user_code.py" not in result["output_files"], (
        f"user_code.py leaked into output_files: {list(result['output_files'])}"
    )


# ---------------------------------------------------------------------------
# 31. The docker run command has exactly two mounts (input :ro, output rw)
# ---------------------------------------------------------------------------
def test_sandbox_docker_command_has_exactly_two_mounts(monkeypatch):
    import subprocess as sp
    import datamate.core.agent.tools.sandbox_runner as sr

    recorded = []
    real_popen = sp.Popen

    def spy_popen(cmd, *args, **kwargs):
        recorded.append(list(cmd) if isinstance(cmd, (list, tuple)) else cmd)
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(sr.subprocess, "Popen", spy_popen)

    result = sr.run_in_sandbox("print('hi')")
    assert result["status"] == "success", result["stderr"]

    run_cmds = [c for c in recorded if isinstance(c, list) and c[:2] == ["docker", "run"]]
    assert len(run_cmds) == 1, f"Expected exactly one 'docker run' invocation, got: {run_cmds}"
    cmd = run_cmds[0]

    mounts = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-v"]
    assert len(mounts) == 2, f"Expected exactly 2 mounts, got {len(mounts)}: {mounts}"
    assert sum(1 for m in mounts if m.endswith(":/input:ro")) == 1, mounts
    assert sum(1 for m in mounts if m.endswith(":/output")) == 1, mounts
    assert not any("docker.sock" in m for m in mounts), mounts
