"""Deterministic tests for Part 2 data gates and experiment routing."""

import json

import numpy as np
import pandas as pd
import pytest

from backend.core.data_gates import GateStatus, validate_anomaly_evaluation, validate_deepar_panel
from backend.core.experiment_router import ExperimentRouter


def panel(series_lengths=(50, 50, 50), freq="D", target_kind="real"):
    frames = []
    for series_number, length in enumerate(series_lengths):
        values = np.arange(length, dtype=float)
        if target_kind == "count":
            values = values.astype(int)
        frames.append(pd.DataFrame({
            "series_id": f"series_{series_number}",
            "timestamp": pd.date_range("2022-01-01", periods=length, freq=freq),
            "target": values,
        }))
    return pd.concat(frames, ignore_index=True)


def test_valid_multi_series_panel_allows_deepar_and_gaussian_likelihood():
    result = validate_deepar_panel(panel())
    assert result.status == GateStatus.ALLOWED
    assert result.evaluation_allowed
    assert result.candidate_routes == ("deepar_smoke",)
    assert result.likelihood == "gaussian"
    assert result.dataset_profile["eligible_series_count"] == 3
    assert "unseen_series_cold_start" in result.dataset_profile["evaluation_modes"]
    json.dumps(result.to_dict())


def test_two_series_panel_warns_that_cold_start_is_not_evaluable():
    result = validate_deepar_panel(panel((50, 50)))
    assert result.status == GateStatus.WARNING
    assert "COLD_START_NOT_EVALUABLE" in result.reason_codes
    assert result.evaluation_allowed


def test_single_short_csv_cannot_fake_global_deepar_learning():
    result = validate_deepar_panel(panel((12,)))
    assert result.status == GateStatus.BLOCKED
    assert not result.evaluation_allowed
    assert "GLOBAL_LEARNING_NOT_TESTABLE" in result.reason_codes
    assert "INSUFFICIENT_PANEL" in result.reason_codes
    assert result.baseline_route == "forecaster"


def test_single_long_series_still_does_not_test_global_learning():
    result = validate_deepar_panel(panel((80,)))
    assert result.status == GateStatus.BLOCKED
    assert "GLOBAL_LEARNING_NOT_TESTABLE" in result.reason_codes


def test_short_series_are_excluded_only_if_two_valid_series_remain():
    result = validate_deepar_panel(panel((50, 50, 8)))
    assert result.status == GateStatus.WARNING
    assert "SERIES_EXCLUDED_SHORT_HISTORY" in result.reason_codes
    assert result.dataset_profile["eligible_series_count"] == 2
    assert result.dataset_profile["excluded_series"] == {"series_2": 8}


def test_duplicate_panel_timestamps_fail_closed():
    df = panel()
    df.loc[1, "timestamp"] = df.loc[0, "timestamp"]
    result = validate_deepar_panel(df)
    assert result.status == GateStatus.BLOCKED
    assert "DUPLICATE_TIMESTAMPS" in result.reason_codes


def test_future_covariates_must_be_explicitly_known():
    df = panel()
    df["promotion"] = 0
    blocked = validate_deepar_panel(df)
    assert blocked.status == GateStatus.BLOCKED
    assert "FUTURE_COVARIATES_UNAVAILABLE" in blocked.reason_codes
    allowed = validate_deepar_panel(df, future_covariates_known=True)
    assert allowed.status == GateStatus.ALLOWED


def test_count_target_selects_negative_binomial_and_rejects_invalid_counts():
    assert validate_deepar_panel(panel(target_kind="count"), target_kind="count").likelihood == "negative_binomial"
    df = panel()
    df.loc[0, "target"] = -1
    result = validate_deepar_panel(df, target_kind="count")
    assert result.status == GateStatus.BLOCKED
    assert "INVALID_COUNT_TARGET" in result.reason_codes


def test_irregular_series_frequency_is_blocked_for_initial_experiment():
    df = panel()
    df.loc[10, "timestamp"] += pd.Timedelta(days=40)
    result = validate_deepar_panel(df)
    assert result.status == GateStatus.BLOCKED
    assert "IRREGULAR_TIME_SERIES" in result.reason_codes


def anomaly_frame():
    return pd.DataFrame({"x": [0.0, 0.1, 0.2, 5.0], "is_anomaly": [0, 0, 0, 1]})


def test_anomaly_evaluation_requires_labels_or_explicit_benchmark_approval():
    result = validate_anomaly_evaluation(anomaly_frame())
    assert result.status == GateStatus.BLOCKED
    assert result.reason_codes == ("LABELS_REQUIRED",)
    assert result.baseline_route == "isolation_forest_scores_only"
    assert not result.evaluation_allowed


def test_verified_anomaly_labels_allow_baseline_and_experimental_candidates():
    result = validate_anomaly_evaluation(
        anomaly_frame(), label_col="is_anomaly", label_provenance="manual_audit_v1"
    )
    assert result.status == GateStatus.WARNING  # one minority label triggers limited-support warning
    assert "LIMITED_LABEL_SUPPORT" in result.reason_codes
    assert result.candidate_routes == ("isolation_forest", "autoencoder_experiment")


def test_model_generated_labels_are_not_accepted_as_ground_truth():
    result = validate_anomaly_evaluation(
        anomaly_frame(), label_col="is_anomaly", label_provenance="classifier_output",
        labels_are_model_generated=True,
    )
    assert result.status == GateStatus.BLOCKED
    assert "MODEL_GENERATED_LABELS" in result.reason_codes


def test_approved_benchmark_requires_reproducible_identity_version_seed_and_label_source():
    kwargs = dict(
        allow_approved_benchmark=True,
        benchmark_id="org/dataset",
        benchmark_version="1.0.0",
        benchmark_seed=42,
        benchmark_label_provenance="dataset_curators",
    )
    result = validate_anomaly_evaluation(anomaly_frame(), **kwargs)
    assert result.status == GateStatus.WARNING
    assert result.evaluation_allowed
    missing_seed = dict(kwargs, benchmark_seed=None)
    blocked = validate_anomaly_evaluation(anomaly_frame(), **missing_seed)
    assert blocked.status == GateStatus.BLOCKED
    assert "BENCHMARK_SEED_REQUIRED" in blocked.reason_codes


def test_tabular_router_requires_baseline_before_deep_candidates():
    router = ExperimentRouter()
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": [0, 0, 1, 1]})
    baseline = router.route_tabular(df, "target", "classification")
    assert baseline.status == GateStatus.ALLOWED
    assert baseline.candidate_routes == ()

    blocked = router.route_tabular(df, "target", "classification", enable_deep=True)
    assert blocked.status == GateStatus.BLOCKED
    assert "BASELINE_RESULTS_REQUIRED" in blocked.reason_codes

    allowed = router.route_tabular(
        df, "target", "classification", enable_deep=True,
        baseline_results={"score": 0.8},
    )
    assert allowed.status == GateStatus.WARNING
    assert allowed.candidate_routes == ("resnet", "ft_transformer")


def test_invalid_tabular_target_fails_closed():
    router = ExperimentRouter()
    result = router.route_tabular(pd.DataFrame({"x": [1, 2]}), "missing", "regression")
    assert result.status == GateStatus.BLOCKED
    assert result.candidate_routes == ()
