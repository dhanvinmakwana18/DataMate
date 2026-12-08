"""Runtime configuration for parallelism.

Precedence:
  1. DATAMATE_N_JOBS env var (integer; -1 = all cores, must be >= -1, 0 not allowed)
  2. Sandbox detection -> 1   (DATAMATE_SANDBOX=1, or /.dockerenv present)
  3. Local machine            -> -1 (use all cores)
"""

from __future__ import annotations

import os
from pathlib import Path


def _in_sandbox() -> bool:
    if os.environ.get("DATAMATE_SANDBOX") == "1":
        return True
    try:
        if Path("/.dockerenv").exists():
            return True
    except OSError:
        pass
    return False


def get_n_jobs() -> int:
    raw = os.environ.get("DATAMATE_N_JOBS", "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = None
        if value is not None and value >= -1 and value != 0:
            return value
        # Invalid value: fall back to the safe default rather than crash a run.
    return 1 if _in_sandbox() else -1
