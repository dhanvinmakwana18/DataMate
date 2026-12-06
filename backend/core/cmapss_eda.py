"""Exploratory Data Analysis runner for NASA C-MAPSS (and tabular subsets).

Pure cross-platform Python (pandas + numpy + matplotlib Agg) writing artifacts strictly
to the isolated Task Workspace without mutating cached dataset files or training RUL models.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CMAPSS_COLUMNS: List[str] = (
    ["unit_number", "time_in_cycles"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def detect_subset_from_query(query: str, default: str = "FD001") -> str:
    """Extracts CMAPSS subset identifier (FD001..FD004) from user query."""
    upper = (query or "").upper()
    for candidate in ("FD001", "FD002", "FD003", "FD004"):
        if candidate in upper:
            return candidate
    return default


def inspect_dataset_directory(dataset_dir: Path) -> Dict[str, Any]:
    """Lists all files in cached dataset directory with sizes and identifies CMAPSS subsets."""
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    files_info: List[Dict[str, Any]] = []
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.name != "dataset_manifest.json":
            files_info.append(
                {
                    "name": f.name,
                    "path": str(f.resolve()),
                    "size_bytes": f.stat().st_size,
                }
            )

    readme_path = next((Path(x["path"]) for x in files_info if x["name"].lower() == "readme.txt"), None)
    readme_excerpt = ""
    if readme_path and readme_path.is_file():
        readme_excerpt = readme_path.read_text(encoding="utf-8", errors="replace")[:2000]

    return {
        "dataset_dir": str(root),
        "file_count": len(files_info),
        "files": files_info,
        "readme_path": str(readme_path) if readme_path else None,
        "readme_excerpt": readme_excerpt,
    }


def _load_cmapss_table(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep=r"\s+", header=None, engine="python")
    # Drop trailing empty whitespace column if present
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(CMAPSS_COLUMNS):
        raise ValueError(
            f"Expected {len(CMAPSS_COLUMNS)} columns in {file_path.name}, found {df.shape[1]}"
        )
    df.columns = CMAPSS_COLUMNS
    return df


def run_cmapss_eda(
    dataset_dir: Path,
    workspace_dir: Path,
    subset: str = "FD001",
    sample_rows: int = 5,
    allow_modeling: bool = False,
    analysis_mode: str = "full",
) -> Dict[str, Any]:
    """Executes verifiable exploratory data analysis on a NASA C-MAPSS subset into `workspace_dir`."""
    subset = subset.upper().strip()
    analysis_mode = (analysis_mode or "full").lower().strip()
    if analysis_mode not in ("full", "descriptive_stats", "correlations"):
        analysis_mode = "full"
    root = Path(dataset_dir).resolve()
    ws = Path(workspace_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    charts_dir = ws / "charts"
    if analysis_mode != "descriptive_stats":
        charts_dir.mkdir(parents=True, exist_ok=True)

    inspection = inspect_dataset_directory(root)

    def _locate(filename: str) -> Path:
        direct = root / filename
        if direct.is_file():
            return direct
        matches = sorted(p for p in root.rglob(filename) if p.is_file())
        if matches:
            return matches[0]
        raise FileNotFoundError(f"Required CMAPSS file missing for {subset}: {direct}")

    train_path = _locate(f"train_{subset}.txt")
    test_path = _locate(f"test_{subset}.txt")
    rul_path = _locate(f"RUL_{subset}.txt")

    df_train = _load_cmapss_table(train_path)
    df_test = _load_cmapss_table(test_path)
    df_rul = pd.read_csv(rul_path, header=None, names=["RUL"])

    # Sample inspection
    sample_records = df_train.head(sample_rows).to_dict(orient="records")

    # Descriptive statistics
    desc_df = df_train.describe().T[["count", "mean", "std", "min", "50%", "max"]]
    descriptive_stats = {
        col: {k: float(v) for k, v in row.items()}
        for col, row in desc_df.iterrows()
    }

    # Missing & duplicates
    train_missing = int(df_train.isna().sum().sum())
    test_missing = int(df_test.isna().sum().sum())
    train_dupes = int(df_train.duplicated().sum())
    test_dupes = int(df_test.duplicated().sum())

    # Operating settings & sensor variability analysis
    op_cols = [f"op_setting_{i}" for i in range(1, 4)]
    sensor_cols = [f"sensor_{i}" for i in range(1, 22)]

    op_stats = {
        col: {
            "mean": float(df_train[col].mean()),
            "std": float(df_train[col].std()),
            "min": float(df_train[col].min()),
            "max": float(df_train[col].max()),
            "nunique": int(df_train[col].nunique()),
        }
        for col in op_cols
    }

    sensor_std = df_train[sensor_cols].std()
    constant_sensors = [col for col in sensor_cols if float(sensor_std[col]) < 1e-6]
    informative_sensors = [col for col in sensor_cols if col not in constant_sensors]
    top_variable_sensors = (
        sensor_std[informative_sensors].sort_values(ascending=False).head(4).index.tolist()
        if informative_sensors
        else sensor_cols[:4]
    )

    # Engine trajectories & cycle counts
    train_cycles_per_engine = df_train.groupby("unit_number")["time_in_cycles"].max()
    test_cycles_per_engine = df_test.groupby("unit_number")["time_in_cycles"].max()
    trajectory_stats = {
        "train_engine_count": int(train_cycles_per_engine.shape[0]),
        "test_engine_count": int(test_cycles_per_engine.shape[0]),
        "train_cycle_min": int(train_cycles_per_engine.min()),
        "train_cycle_max": int(train_cycles_per_engine.max()),
        "train_cycle_mean": round(float(train_cycles_per_engine.mean()), 2),
        "train_cycle_median": float(train_cycles_per_engine.median()),
        "test_cycle_min": int(test_cycles_per_engine.min()),
        "test_cycle_max": int(test_cycles_per_engine.max()),
        "test_cycle_mean": round(float(test_cycles_per_engine.mean()), 2),
        "rul_min": int(df_rul["RUL"].min()),
        "rul_max": int(df_rul["RUL"].max()),
        "rul_mean": round(float(df_rul["RUL"].mean()), 2),
    }

    # Visualizations (tailored to analysis_mode so focused requests avoid unrelated plots)
    chart_paths: List[str] = []

    if analysis_mode == "full":
        # Chart 1: Engine Cycle Lifetime Distribution
        p1 = charts_dir / f"{subset}_cycle_distribution.png"
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(train_cycles_per_engine.values, bins=20, color="#2563eb", edgecolor="white", alpha=0.85)
        ax.set_title(f"NASA CMAPSS {subset}: Train Engine Maximum Cycle Distribution")
        ax.set_xlabel("Max Operational Cycles to Failure")
        ax.set_ylabel("Engine Count")
        fig.tight_layout()
        fig.savefig(p1, dpi=120)
        plt.close(fig)
        chart_paths.append(str(p1.resolve()))

        # Chart 2: Sensor Degradation Trajectories (Top 4 Variable Sensors, Units 1-5)
        p2 = charts_dir / f"{subset}_sensor_trajectories.png"
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
        sample_units = sorted(df_train["unit_number"].unique())[:5]
        for idx, sensor_col in enumerate(top_variable_sensors[:4]):
            ax = axes[idx // 2][idx % 2]
            for unit_id in sample_units:
                sub = df_train[df_train["unit_number"] == unit_id]
                ax.plot(sub["time_in_cycles"], sub[sensor_col], linewidth=1.2, alpha=0.85, label=f"Unit {unit_id}")
            ax.set_title(sensor_col)
            ax.set_xlabel("Cycle")
            ax.set_ylabel("Value")
            if idx == 0:
                ax.legend(fontsize=7, loc="best")
        fig.suptitle(f"NASA CMAPSS {subset}: Top Variable Sensor Trajectories (Units 1-5)")
        fig.tight_layout()
        fig.savefig(p2, dpi=120)
        plt.close(fig)
        chart_paths.append(str(p2.resolve()))

        # Chart 3: Operating Settings & Ground-Truth RUL Distribution
        p3 = charts_dir / f"{subset}_op_settings_and_rul.png"
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].scatter(df_train["op_setting_1"], df_train["op_setting_2"], s=6, alpha=0.35, color="#0d9488")
        axes[0].set_title(f"{subset}: Operational Settings (1 vs 2)")
        axes[0].set_xlabel("op_setting_1")
        axes[0].set_ylabel("op_setting_2")
        axes[1].hist(df_rul["RUL"].values, bins=20, color="#ea580c", edgecolor="white", alpha=0.85)
        axes[1].set_title(f"{subset}: Test Ground-Truth RUL Distribution")
        axes[1].set_xlabel("Remaining Useful Life (cycles)")
        axes[1].set_ylabel("Engine Count")
        fig.tight_layout()
        fig.savefig(p3, dpi=120)
        plt.close(fig)
        chart_paths.append(str(p3.resolve()))

    corr_cols = ["time_in_cycles"] + informative_sensors[:12]
    corr_df = df_train[corr_cols].corr().fillna(0.0)
    top_cycle_corrs = {
        col: round(float(val), 4)
        for col, val in corr_df["time_in_cycles"].drop(labels=["time_in_cycles"], errors="ignore").items()
    }

    if analysis_mode in ("full", "correlations"):
        # Chart 4: Sensor Correlation Matrix with Cycle Progress
        p4 = charts_dir / f"{subset}_sensor_correlations.png"
        corr_mat = corr_df.values
        fig, ax = plt.subplots(figsize=(8, 6.5))
        im = ax.imshow(corr_mat, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_cols)))
        ax.set_xticklabels(corr_cols, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(corr_cols)))
        ax.set_yticklabels(corr_cols, fontsize=8)
        ax.set_title(f"NASA CMAPSS {subset}: Cycle & Sensor Correlation Heatmap")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(p4, dpi=120)
        plt.close(fig)
        chart_paths.append(str(p4.resolve()))

    summary_payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "subset": subset,
        "analysis_mode": analysis_mode,
        "scope": "exploratory_data_analysis_only",
        "modeling_executed": bool(allow_modeling),
        "dataset_dir": str(root),
        "workspace_dir": str(ws),
        "dataset_files": inspection["files"],
        "identified_files": {
            "train": str(train_path.resolve()),
            "test": str(test_path.resolve()),
            "rul": str(rul_path.resolve()),
            "readme": inspection["readme_path"],
        },
        "structure": {
            "train_shape": [int(df_train.shape[0]), int(df_train.shape[1])],
            "test_shape": [int(df_test.shape[0]), int(df_test.shape[1])],
            "rul_count": int(df_rul.shape[0]),
            "columns": CMAPSS_COLUMNS,
        },
        "sample_rows_head": sample_records,
        "quality": {
            "train_missing_values": train_missing,
            "test_missing_values": test_missing,
            "train_duplicate_rows": train_dupes,
            "test_duplicate_rows": test_dupes,
        },
        "operating_settings": op_stats,
        "sensors": {
            "constant_or_near_zero_variance": constant_sensors,
            "informative_sensor_count": len(informative_sensors),
            "informative_sensors": informative_sensors,
            "top_variable_sensors": top_variable_sensors,
        },
        "trajectories": trajectory_stats,
        "descriptive_stats": descriptive_stats,
        "charts": chart_paths,
    }

    summary_json_path = ws / f"{subset}_eda_summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    report_md_path = ws / f"{subset}_eda_report.md"
    report_lines = [
        f"# NASA C-MAPSS {subset} — Exploratory Data Analysis Report",
        "",
        f"- **Generated:** {summary_payload['generated_at']}",
        f"- **Dataset Directory:** `{root}`",
        f"- **Task Workspace:** `{ws}`",
        "- **Scope Control:** Exploratory Data Analysis only (RUL model training skipped unless requested).",
        "",
        "## 1. Dataset Contents & Structure",
        f"- **Files in Dataset:** {inspection['file_count']}",
        f"- **Train File:** `{train_path.name}` — shape `{df_train.shape[0]} x {df_train.shape[1]}`",
        f"- **Test File:** `{test_path.name}` — shape `{df_test.shape[0]} x {df_test.shape[1]}`",
        f"- **RUL File:** `{rul_path.name}` — `{df_rul.shape[0]}` test engine RUL labels",
        "",
        "## 2. Data Quality",
        f"- **Train Missing Values:** {train_missing}",
        f"- **Test Missing Values:** {test_missing}",
        f"- **Train Duplicate Rows:** {train_dupes}",
        f"- **Test Duplicate Rows:** {test_dupes}",
        "",
        "## 3. Engine Trajectories & Cycle Counts",
        f"- **Train Engines:** {trajectory_stats['train_engine_count']} "
        f"(cycles min={trajectory_stats['train_cycle_min']}, max={trajectory_stats['train_cycle_max']}, "
        f"mean={trajectory_stats['train_cycle_mean']}, median={trajectory_stats['train_cycle_median']})",
        f"- **Test Engines:** {trajectory_stats['test_engine_count']} "
        f"(cycles min={trajectory_stats['test_cycle_min']}, max={trajectory_stats['test_cycle_max']}, "
        f"mean={trajectory_stats['test_cycle_mean']})",
        f"- **Test True RUL:** min={trajectory_stats['rul_min']}, max={trajectory_stats['rul_max']}, mean={trajectory_stats['rul_mean']}",
        "",
        "## 4. Operating Settings & Sensor Variability",
        f"- **Constant / Zero-Variance Sensors ({len(constant_sensors)}):** {', '.join(constant_sensors) if constant_sensors else 'None'}",
        f"- **Informative Sensors ({len(informative_sensors)}):** {', '.join(informative_sensors)}",
        f"- **Top Variable Sensors:** {', '.join(top_variable_sensors)}",
        "",
        "## 5. Generated Visualizations",
        *[f"- `{Path(cp).name}` ({Path(cp).stat().st_size} bytes)" for cp in chart_paths],
        "",
    ]
    report_md_path.write_text("\n".join(report_lines), encoding="utf-8")

    summary_payload["report_path"] = str(report_md_path.resolve())
    summary_payload["summary_json_path"] = str(summary_json_path.resolve())
    return summary_payload
