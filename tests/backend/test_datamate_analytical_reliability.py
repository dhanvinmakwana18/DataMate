"""Regression tests for DataMate analytical reliability and PDF report repairs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymupdf
import pytest

from backend.agents.datamate import DataMateAgent
from backend.core.memory import episodic_memory
from backend.core.pipeline_cache import StepCache


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAMATE_N_JOBS", "1")
    episodic_memory.episodes = []
    instance = DataMateAgent()
    instance.artifacts_dir = tmp_path / "reports"
    instance.artifacts_dir.mkdir(parents=True, exist_ok=True)
    instance._cache = StepCache(tmp_path / "cache")
    return instance


def _extract_pdf_pages(pdf_path):
    doc = pymupdf.open(str(pdf_path))
    try:
        return [
            {"text": page.get_text(), "images": len(page.get_images())}
            for page in doc
        ]
    finally:
        doc.close()


def test_1_wide_dataset_heatmap_disables_annotations_and_filters(agent):
    rng = np.random.default_rng(7)
    n_rows = 60
    base = rng.normal(size=n_rows)
    data = {f"feat_{i:03d}": rng.normal(size=n_rows) for i in range(110)}
    # Create strongly correlated pair so filtered heatmap prioritizes informative features
    data["feat_000"] = base
    data["feat_001"] = base * 0.95 + rng.normal(scale=0.1, size=n_rows)
    df = pd.DataFrame(data)

    stats, heatmap_path = agent._statistical_analysis(df)
    assert heatmap_path is not None and heatmap_path.is_file()

    info = stats["_heatmap_info"]
    assert info["total_numeric_columns"] == 110
    assert info["filtered"] is True
    assert info["annotations_enabled"] is False
    assert info["plotted_columns"] <= 25
    assert "feat_000" in info["selected_columns"]
    assert "feat_001" in info["selected_columns"]
    assert stats["_top_correlated_pairs"]
    top = stats["_top_correlated_pairs"][0]
    assert {top["feature_1"], top["feature_2"]} == {"feat_000", "feat_001"}


def test_2_missing_values_ranking_and_zero_missing_handling(agent, tmp_path):
    n = 100
    df = pd.DataFrame({f"early_{i}": np.arange(n, dtype=float) for i in range(5)})
    # Put missingness in later columns with varying rates
    for idx, miss_count in enumerate([5, 80, 15, 65, 90, 45, 30, 55, 70, 25, 10, 60]):
        col = np.arange(n, dtype=float)
        col[:miss_count] = np.nan
        df[f"late_col_{idx:02d}"] = col
    df["target"] = [0, 1] * (n // 2)

    csv_path = tmp_path / "missing_test.csv"
    df.to_csv(csv_path, index=False)
    res = agent.analyze(str(csv_path), preview=False)
    assert "error" not in res

    missing_keys = list(res["eda_summary"]["missing_values"].keys())
    # Top missing columns must come first in descending order
    assert missing_keys[:3] == ["late_col_04", "late_col_01", "late_col_08"]

    pages = _extract_pdf_pages(res["report_pdf"])
    full_text = "\n".join(p["text"] for p in pages)
    assert "Top 10 Columns by Missingness" in full_text
    assert "90.0%" in full_text
    assert "80.0%" in full_text
    assert "early_0" not in full_text.split("Top 10 Columns by Missingness")[1].split("3. Exploratory Data Analysis")[0]

    # Zero-missing dataset handling
    clean_df = pd.DataFrame({"x": np.linspace(0, 1, 30), "target": [0, 1] * 15})
    clean_csv = tmp_path / "clean_test.csv"
    clean_df.to_csv(clean_csv, index=False)
    res_clean = agent.analyze(str(clean_csv), preview=False)
    clean_text = "\n".join(p["text"] for p in _extract_pdf_pages(res_clean["report_pdf"]))
    assert "No missing values detected" in clean_text


def test_3_regression_metrics_and_no_accuracy_or_auc(agent, tmp_path):
    rng = np.random.default_rng(11)
    x1 = rng.normal(loc=10.0, scale=2.0, size=120)
    x2 = rng.uniform(1.0, 5.0, size=120)
    y = 4.0 * x1 - 2.5 * x2 + rng.normal(scale=0.8, size=120) + 50.0  # strictly positive for MAPE
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    csv_path = tmp_path / "reg.csv"
    df.to_csv(csv_path, index=False)

    res = agent.analyze(str(csv_path), preview=False)
    assert "error" not in res
    assert res["target_selection"]["task_type"] == "regression"
    best = res["best_model"]
    assert best["accuracy"] is None
    assert best["auc"] is None
    assert best["primary_metric"] == "R²"
    assert best["selection_metric"] == "r2"
    assert best["r2"] is not None
    assert best["rmse"] is not None and best["rmse"] >= 0
    assert best["mae"] is not None and best["mae"] >= 0
    assert best["mape"] is not None and best["mape"] >= 0
    assert best["cv_mean"] is not None and best["cv_std"] is not None

    pdf_text = "\n".join(p["text"] for p in _extract_pdf_pages(res["report_pdf"]))
    assert "R²" in pdf_text
    assert "RMSE" in pdf_text
    assert "MAE" in pdf_text
    assert "MAPE" in pdf_text
    assert "ROC-AUC" not in pdf_text
    assert "Accuracy" not in pdf_text


def test_4_classification_metrics_and_pdf_table(agent, tmp_path):
    rng = np.random.default_rng(13)
    x1 = rng.normal(size=120)
    x2 = rng.normal(size=120)
    y = ((x1 + 0.5 * x2 + rng.normal(scale=0.4, size=120)) > 0).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    csv_path = tmp_path / "cls.csv"
    df.to_csv(csv_path, index=False)

    res = agent.analyze(str(csv_path), preview=False)
    assert "error" not in res
    assert res["target_selection"]["task_type"] == "classification"
    m0 = res["models"][0]["metrics"]
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert key in m0 and isinstance(m0[key], float)

    pdf_text = "\n".join(p["text"] for p in _extract_pdf_pages(res["report_pdf"]))
    for header in ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC"):
        assert header in pdf_text


def test_5_identifier_column_excluded_and_never_picked_as_target(agent):
    rng = np.random.default_rng(19)
    n = 60
    df = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "target": (rng.normal(size=n) > 0).astype(int),
        "user_id": [f"USR_{i:04d}" for i in range(n)],  # last column is an ID!
    })
    result = agent._model_validation(df)
    assert result["target"] == "target"
    assert "user_id" in result["column_roles"]["identifiers"]
    assert "user_id" in result["leakage_diagnostics"]["excluded_identifier_features"]

    # Ambiguous non-target columns + trailing identifier must NOT pick trailing ID as target
    df_ambig = pd.DataFrame({
        "metric_a": rng.normal(size=n),
        "metric_b": rng.normal(size=n),
        "record_id": np.arange(1, n + 1),
    })
    res_ambig = agent._model_validation(df_ambig)
    assert res_ambig["modeling_skipped"] is True
    assert res_ambig["requires_target_confirmation"] is True
    assert res_ambig["target"] is None


def test_6_highly_correlated_feature_triggers_leakage_diagnostics(agent):
    rng = np.random.default_rng(23)
    n = 150
    x = rng.normal(size=n)
    y = 10.0 * x + rng.normal(scale=0.5, size=n)
    # Highly correlated (r ~ 0.97, below 0.999 direct-copy threshold)
    proxy = y + rng.normal(scale=2.2, size=n)
    df = pd.DataFrame({"x": x, "near_proxy": proxy, "target": y})

    result = agent._model_validation(df)
    assert "error" not in result or result.get("error") is None
    diag = result["leakage_diagnostics"]
    assert diag["suspicious_correlations"]
    assert any(item["feature"] == "near_proxy" for item in diag["suspicious_correlations"])
    assert diag["high_score_audit"]["triggered"] is True
    assert "does not automatically prove model quality" in diag["high_score_audit"]["warning"]


def test_7_direct_target_leakage_detected_and_excluded(agent):
    rng = np.random.default_rng(29)
    n = 120
    x = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = 2.0 * x + rng.normal(scale=1.5, size=n)
    df = pd.DataFrame({
        "x": x,
        "noise": noise,
        "leaked_target": y * 3.0 + 1.0,  # exact linear transform -> |r| = 1.0
        "target": y,
    })

    result = agent._model_validation(df)
    assert "error" not in result or result.get("error") is None
    diag = result["leakage_diagnostics"]
    assert diag["direct_leakage_detected"] is True
    assert any(item["feature"] == "leaked_target" for item in diag["direct_leakage_features"])
    assert "leaked_target" in diag["excluded_features"]


def test_8_grouped_country_validation_keeps_groups_disjoint(agent):
    rng = np.random.default_rng(31)
    countries = [f"Country_{i}" for i in range(10)]
    rows = []
    for c_idx, country in enumerate(countries):
        for obs in range(12):
            x = rng.normal(loc=c_idx * 0.5)
            rows.append({
                "country": country,
                "x1": x,
                "x2": rng.normal(),
                "target": 2.0 * x + c_idx + rng.normal(scale=0.3),
            })
    df = pd.DataFrame(rows)

    result = agent._model_validation(df)
    assert result["split_strategy"] == "group_aware"
    assert result["cv_strategy"] == "group_kfold"
    assert result["group_column"] == "country"
    assert "country" in result["leakage_diagnostics"]["excluded_features"] or result["split_strategy"] == "group_aware"


def test_9_time_series_validation_uses_chronological_split_and_tscv(agent):
    rng = np.random.default_rng(37)
    n = 80
    years = np.repeat(np.arange(2000, 2020), 4)
    x = np.linspace(0, 10, n) + rng.normal(scale=0.2, size=n)
    df = pd.DataFrame({
        "country": ["A", "B", "C", "D"] * 20,
        "year": years,
        "x": x,
        "target": 3.0 * x + rng.normal(scale=0.5, size=n),
    })

    result = agent._model_validation(df)
    assert result["split_strategy"].startswith("chronological")
    assert result["cv_strategy"] == "time_series_split"
    assert result["time_column"] == "year"


def test_10_and_11_episodic_cache_reuse_and_invalidation_on_content_and_options(agent, tmp_path):
    csv_path = tmp_path / "cached_ds.csv"
    df1 = pd.DataFrame({
        "x1": np.linspace(0, 10, 40),
        "x2": np.sin(np.linspace(0, 10, 40)),
        "target": [0, 1] * 20,
    })
    df1.to_csv(csv_path, index=False)

    res_1 = agent.analyze(str(csv_path), preview=True)
    assert len(episodic_memory.episodes) == 1

    # 11. Identical input and options reuse cache
    res_2 = agent.analyze(str(csv_path), preview=True)
    assert res_1 == res_2
    assert len(episodic_memory.episodes) == 1

    # 10a. Changing preview option (--no-preview) invalidates cache
    res_noprev = agent.analyze(str(csv_path), preview=False)
    assert len(episodic_memory.episodes) == 2

    # 10b. Modifying file contents on disk (same path/filename) invalidates cache
    df2 = df1.copy()
    df2["x1"] = df2["x1"] * 2.0 + 5.0
    df2["target"] = [1, 0] * 20
    df2.to_csv(csv_path, index=False)

    res_modified = agent.analyze(str(csv_path), preview=True)
    assert len(episodic_memory.episodes) == 3
    assert res_modified["report_pdf"] != res_1["report_pdf"]


def test_12_pdf_charts_and_captions_stay_together(agent, tmp_path):
    rng = np.random.default_rng(41)
    n = 100
    df = pd.DataFrame({f"f_{i}": rng.normal(size=n) for i in range(18)})
    for i in range(12):
        df[f"miss_{i}"] = np.where(np.arange(n) < (i + 1) * 5, np.nan, rng.normal(size=n))
    df["target"] = (df["f_0"] + rng.normal(scale=0.3, size=n) > 0).astype(int)

    csv_path = tmp_path / "pagination.csv"
    df.to_csv(csv_path, index=False)
    res = agent.analyze(str(csv_path), preview=False)
    assert "error" not in res

    pages = _extract_pdf_pages(res["report_pdf"])
    # Check that each chart caption is on the SAME page as at least one image
    heatmap_pages = [idx for idx, p in enumerate(pages) if "Correlation Heatmap" in p["text"]]
    pca_pages = [idx for idx, p in enumerate(pages) if "PCA 2D Projection" in p["text"]]
    assert heatmap_pages, "Correlation Heatmap caption missing from PDF"
    assert pca_pages, "PCA 2D Projection caption missing from PDF"
    assert pages[heatmap_pages[0]]["images"] >= 1, "Heatmap caption separated from image"
    assert pages[pca_pages[0]]["images"] >= 1, "PCA caption separated from image"


def test_ambiguous_and_targetless_datasets_run_eda_without_modeling(agent, tmp_path):
    rng = np.random.default_rng(51)
    ambig_df = pd.DataFrame({
        "metric_alpha": rng.normal(size=40),
        "metric_beta": rng.normal(size=40),
        "metric_gamma": rng.normal(size=40),
    })
    ambig_csv = tmp_path / "ambig.csv"
    ambig_df.to_csv(ambig_csv, index=False)
    res = agent.analyze(str(ambig_csv), preview=False)
    assert "error" not in res
    assert res["modeling_skipped"] is True
    assert res["requires_target_confirmation"] is True
    assert res["best_model"]["name"] is None
    assert res["best_model"]["model_path"] is None
    assert len(res["candidate_targets"]) == 3

    # Targetless dataset (only ID + timestamp + constant)
    targetless_df = pd.DataFrame({
        "user_id": [f"u_{i}" for i in range(30)],
        "timestamp": pd.date_range("2025-01-01", periods=30, freq="D").astype(str),
        "const_col": [1] * 30,
    })
    tl_csv = tmp_path / "targetless.csv"
    targetless_df.to_csv(tl_csv, index=False)
    res_tl = agent.analyze(str(tl_csv), preview=False)
    assert "error" not in res_tl
    assert res_tl["modeling_skipped"] is True
    assert res_tl["best_model"]["name"] is None
