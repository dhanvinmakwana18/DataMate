"""Verified Hugging Face inputs for Part 2 experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import requests
from datasets import Dataset

from backend.core.data_gates import GateReport, validate_anomaly_evaluation, validate_deepar_panel
from experiments.part2.common import file_sha256

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "huggingface"

SPECS = {
    "deepar": {
        "dataset_id": "Salesforce/lotsa_data",
        "dataset_version": "8191fd29eb5cf906ec55effca44d8059888b615d",
        "config": "m4_weekly",
        "url": "https://huggingface.co/datasets/Salesforce/lotsa_data/resolve/main/m4_weekly/data-00000-of-00001.arrow",
        "path": DATA_ROOT / "lotsa_m4_weekly.arrow",
        "license": "apache-2.0",
    },
    "anomaly": {
        "dataset_id": "MLLab-TS/mammography",
        "dataset_version": "c84b61c548d8f04f7857a1bf647682d9191de2ee",
        "url": "https://huggingface.co/datasets/MLLab-TS/mammography/resolve/main/dataset.csv",
        "path": DATA_ROOT / "mammography.csv",
        "license": "unspecified",
    },
    "tabular": {
        "dataset_id": "khoaguin/pima-indians-diabetes-database",
        "dataset_version": "3515e6998654696a82b011e9fd2d58f8cda0cbc3",
        "url": "https://huggingface.co/datasets/khoaguin/pima-indians-diabetes-database/resolve/main/diabetes.csv",
        "path": DATA_ROOT / "pima_diabetes.csv",
        "license": "unspecified",
    },
}


def _download(spec: Dict[str, Any]) -> Path:
    path = Path(spec["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".part")
        with requests.get(spec["url"], stream=True, timeout=90) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(1 << 18):
                    if chunk:
                        handle.write(chunk)
        temporary.replace(path)
    return path


def _provenance(name: str, path: Path) -> Dict[str, Any]:
    spec = SPECS[name]
    return {
        "dataset_id": spec["dataset_id"],
        "dataset_version": spec["dataset_version"],
        "dataset_hash": file_sha256(path),
        "config": spec.get("config"),
        "license": spec["license"],
        "source_url": spec["url"],
    }


def load_deepar_panel(
    max_series: int = 8,
    max_points_per_series: int = 256,
    context_length: int = 24,
    horizon: int = 4,
    n_splits: int = 3,
) -> Tuple[pd.DataFrame, GateReport, Dict[str, Any]]:
    """Load a bounded, real M4 Weekly panel and enforce the DeepAR gate."""
    spec = SPECS["deepar"]
    path = _download(spec)
    dataset = Dataset.from_file(str(path))
    required = context_length + horizon * (n_splits + 2)
    frames = []
    for row in dataset:
        values = np.asarray(row["target"], dtype=float)
        if values.ndim != 1 or len(values) < required or not np.all(np.isfinite(values)):
            continue
        values = values[-max_points_per_series:]
        timestamps = pd.date_range(row["start"], periods=len(values), freq=row["freq"])
        frames.append(pd.DataFrame({
            "series_id": str(row["item_id"]),
            "timestamp": timestamps,
            "target": values,
        }))
        if len(frames) >= max_series:
            break
    if not frames:
        raise ValueError("No real M4 Weekly series met the configured history requirement.")
    panel = pd.concat(frames, ignore_index=True)
    gate = validate_deepar_panel(
        panel,
        context_length=context_length,
        horizon=horizon,
        n_splits=n_splits,
        target_kind="real",
    )
    provenance = _provenance("deepar", path)
    provenance.update({"downloaded_series": len(frames), "max_points_per_series": max_points_per_series})
    return panel, gate, provenance


def load_anomaly_dataset() -> Tuple[pd.DataFrame, GateReport, Dict[str, Any]]:
    path = _download(SPECS["anomaly"])
    df = pd.read_csv(path)
    features = [column for column in df.columns if column != "target"]
    result = df[features].apply(pd.to_numeric, errors="raise").copy()
    result["is_anomaly"] = (df["target"] == 1).astype(int)
    gate = validate_anomaly_evaluation(
        result,
        label_col="is_anomaly",
        label_provenance="MLLab-TS/mammography target: -1 normal, +1 anomaly (dataset convention)",
    )
    provenance = _provenance("anomaly", path)
    provenance["label_provenance"] = "dataset target convention; -1 normal, +1 anomaly"
    return result, gate, provenance


def load_tabular_dataset() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    path = _download(SPECS["tabular"])
    df = pd.read_csv(path)
    if "y" not in df or not df["y"].isin([0, 1]).all():
        raise ValueError("Pima dataset target 'y' is missing or not binary.")
    return df, _provenance("tabular", path)
