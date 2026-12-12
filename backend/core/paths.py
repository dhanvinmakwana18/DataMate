"""User-facing output locations for DataMate artifacts.

Precedence (first writable wins):
  1. DATAMATE_HOME / DATAMATE_REPORTS_DIR environment variables
  2. ~/DataMate  (reports in ~/DataMate/reports, outputs in ~/DataMate/outputs)
  3. Current working directory ./datamate_reports_outputs (last resort)

Nothing is written into the installed package directory anymore, so reports
(PDFs, charts, models, swarm outputs) always land somewhere the user can see
and open.
"""

from __future__ import annotations

import os
from pathlib import Path


def _first_writable(candidates: list[Path]) -> Path:
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return cand
        except OSError:
            continue
    # Absolute last resort: a fresh temp dir (always writable)
    import tempfile

    fallback = Path(tempfile.mkdtemp(prefix="datamate_output_"))
    return fallback


def get_datamate_home() -> Path:
    """Base directory for all user-facing DataMate outputs."""
    env = (os.environ.get("DATAMATE_HOME") or "").strip()
    candidates = []
    if env:
        candidates.append(Path(env).expanduser())
    try:
        candidates.append(Path.home() / "DataMate")
    except Exception:
        pass
    candidates.append(Path.cwd() / "datamate_outputs")
    return _first_writable(candidates)


def get_reports_dir() -> Path:
    """Directory for generated reports (PDFs, joblib models, charts)."""
    env = (os.environ.get("DATAMATE_REPORTS_DIR") or "").strip()
    if env:
        try:
            p = Path(env).expanduser()
            p.mkdir(parents=True, exist_ok=True)
            return p
        except OSError:
            pass  # fall through to the default chain
    return _first_writable([get_datamate_home() / "reports"])


def get_outputs_dir() -> Path:
    """Directory for chart/export pipelines (Room 4, exports)."""
    return _first_writable([get_datamate_home() / "outputs"])
