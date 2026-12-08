"""Step-level local cache for the DataMate analysis pipeline.

Design (approved spec):
- Cache key = sha256 over: step name, the step function's source code,
  the versions of scikit-learn / XGBoost / pandas, the sha256 of the
  input file bytes (or a DataFrame fingerprint for intermediate steps),
  and any step parameters. Python's builtin hash() is never used.
- Payloads are stored under ``<cwd>/.datamate/cache/steps/<key>/``:
  DataFrames as Parquet, Python objects/metrics as JSON, models with
  joblib, binary artifacts (figures) as raw files. No pickle anywhere.
- A cache miss (or any read/write error) falls back to recomputation.
  The cache is a pure accelerator and never changes results.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    """Streams a file through sha256 (chunked, memory-safe for large CSVs)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def dataframe_fingerprint(df: pd.DataFrame) -> Optional[str]:
    """Deterministic fingerprint of a DataFrame.

    Hashes the parquet bytes of the frame, which is stable for a given
    pandas/pyarrow version and survives a parquet round-trip (cache miss on
    any mismatch, so never a wrong hit).
    """
    try:
        import io
        buf = io.BytesIO()
        df.to_parquet(buf, index=True)
        return _sha256_bytes(buf.getvalue())
    except Exception:
        return None


def source_hash(fn: Callable) -> str:
    """sha256 of the function's source code."""
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        src = repr(fn)
    return _sha256_bytes(src.encode("utf-8"))


def env_fingerprint() -> Dict[str, str]:
    versions: Dict[str, str] = {"pandas": pd.__version__}
    try:
        import sklearn
        versions["scikit-learn"] = sklearn.__version__
    except Exception:
        versions["scikit-learn"] = "not-installed"
    try:
        import xgboost
        versions["xgboost"] = xgboost.__version__
    except Exception:
        versions["xgboost"] = "not-installed"
    return versions


class StepCache:
    """Small file-based store for pipeline step outputs."""

    def __init__(self, root: Optional[Path] = None):
        env_root = os.environ.get("DATAMATE_CACHE_DIR")
        base = Path(env_root) if env_root else Path.cwd() / ".datamate" / "cache"
        self.root = Path(root) if root is not None else base / "steps"
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # read-only cwd etc.: every operation below will be a silent miss

    # ---------- key & layout ----------

    def key(
        self,
        step: str,
        source_fns: List[Callable],
        input_hashes: List[str],
        params: Optional[Dict[str, Any]] = None,
    ) -> str:
        payload = {
            "step": step,
            "source": {getattr(f, "__qualname__", repr(f)): source_hash(f) for f in source_fns},
            "versions": env_fingerprint(),
            "inputs": list(input_hashes),
            "params": params or {},
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return _sha256_bytes(blob.encode("utf-8"))

    def _dir(self, key: str) -> Path:
        return self.root / key

    def _meta_path(self, key: str) -> Path:
        return self._dir(key) / "meta.json"

    def exists(self, key: str) -> bool:
        return self._meta_path(key).is_file()

    def _meta(self, key: str) -> Dict[str, Any]:
        return json.loads(self._meta_path(key).read_text(encoding="utf-8"))

    def _commit(self, key: str, meta: Dict[str, Any], writes: Dict[str, Callable[[Path], None]]) -> bool:
        """Atomically enough: write payload files, then meta.json last."""
        try:
            d = self._dir(key)
            d.mkdir(parents=True, exist_ok=True)
            for name, writer in writes.items():
                writer(d / name)
            (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return True
        except Exception:
            return False

    # ---------- typed helpers ----------

    def load_json(self, key: str, name: str) -> Any:
        return json.loads((self._dir(key) / name).read_text(encoding="utf-8"))

    def load_bytes(self, key: str, name: str) -> bytes:
        return (self._dir(key) / name).read_bytes()

    def load_dataframe(self, key: str, name: str) -> pd.DataFrame:
        return pd.read_parquet(self._dir(key) / name)

    def load_model(self, key: str, name: str):
        import joblib
        return joblib.load(self._dir(key) / name)

    def store(self, key: str, *, meta: Dict[str, Any], json_items: Optional[Dict[str, Any]] = None,
              dataframes: Optional[Dict[str, pd.DataFrame]] = None,
              bytes_items: Optional[Dict[str, bytes]] = None,
              models: Optional[Dict[str, Any]] = None) -> bool:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False
        writes: Dict[str, Callable[[Path], None]] = {}
        for name, payload in (json_items or {}).items():
            blob = json.dumps(payload, indent=2, default=str).encode("utf-8")
            writes[name] = lambda p, b=blob: p.write_bytes(b)
        for name, df in (dataframes or {}).items():
            writes[name] = lambda p, d=df: d.to_parquet(p, index=True)
        for name, payload in (bytes_items or {}).items():
            writes[name] = lambda p, b=payload: p.write_bytes(b)
        for name, model in (models or {}).items():
            def _dump(p, m=model):
                import joblib
                joblib.dump(m, p)
            writes[name] = _dump
        return self._commit(key, {"step": meta.get("step"), **meta}, writes)
