"""Tests for deterministic experiment contracts; no model training is performed."""

import json
from dataclasses import replace

import pytest

from backend.core.evaluation_protocol import (
    EvaluationProtocol,
    ExperimentResult,
    ResourceBudget,
    ResultStatus,
    Task,
    anomaly_experiment,
    deepar_smoke_experiment,
)


def supported_metrics():
    return {
        "baseline": {"rolling_origin_baselines": {"rmse": 1.5}},
        "candidate": {"deepar_smoke": {"rmse": 1.25}},
    }


def test_resource_budget_defaults_and_json_round_trip():
    budget = ResourceBudget()
    assert budget.to_dict() == {
        "device": "auto",
        "max_series": 32,
        "max_points_per_series": 256,
        "context_length": 24,
        "horizon": 4,
        "hidden_size": 16,
        "lstm_layers": 1,
        "batch_size": 16,
        "max_epochs": 3,
        "monte_carlo_samples": 32,
        "worker_threads": 2,
    }
    encoded = json.dumps(budget.to_dict(), sort_keys=True, allow_nan=False)
    assert ResourceBudget.from_dict(json.loads(encoded)) == budget


def test_protocol_serialization_is_deterministic_and_round_trips():
    protocol = deepar_smoke_experiment()
    payload = protocol.to_dict()
    first = json.dumps(payload, sort_keys=True, allow_nan=False)
    second = json.dumps(protocol.to_dict(), sort_keys=True, allow_nan=False)
    assert first == second
    assert payload["task"] == "deepar"
    assert payload["primary_metric"] == "rmse"
    assert payload["seed"] == 42
    assert payload["n_splits"] == 3
    assert EvaluationProtocol.from_dict(json.loads(first)) == protocol


def test_factory_defaults_cover_deepar_smoke_and_anomaly():
    deepar = deepar_smoke_experiment()
    anomaly = anomaly_experiment()
    assert deepar.task is Task.DEEPAR
    assert deepar.baseline_models == ("rolling_origin_baselines",)
    assert deepar.candidate_models == ("deepar_smoke",)
    assert deepar.falsification_criteria
    assert anomaly.task is Task.ANOMALY
    assert anomaly.primary_metric == "aucpr"
    assert anomaly.baseline_models == ("isolation_forest",)
    assert anomaly.candidate_models == ("autoencoder_experiment",)
    assert anomaly.falsification_criteria


@pytest.mark.parametrize(
    "field_name",
    [
        "max_series",
        "max_points_per_series",
        "context_length",
        "horizon",
        "hidden_size",
        "lstm_layers",
        "batch_size",
        "max_epochs",
        "monte_carlo_samples",
        "worker_threads",
    ],
)
@pytest.mark.parametrize("value", [0, -1])
def test_every_numeric_resource_must_be_positive(field_name, value):
    with pytest.raises(ValueError, match=f"{field_name} must be positive"):
        ResourceBudget(**{field_name: value})


def test_resource_budget_rejects_non_integer_and_blank_device():
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        ResourceBudget(batch_size=True)
    with pytest.raises(ValueError, match="device must be a non-empty string"):
        ResourceBudget(device="  ")


def test_unsupported_task_is_rejected():
    with pytest.raises(ValueError, match="task must be one of"):
        replace(deepar_smoke_experiment(), task="classification")


@pytest.mark.parametrize("field_name", ["baseline_models", "falsification_criteria"])
def test_required_protocol_collections_cannot_be_empty(field_name):
    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        replace(deepar_smoke_experiment(), **{field_name: ()})


def test_primary_metric_is_required_for_tabular():
    with pytest.raises(ValueError, match="primary_metric must be a non-empty string"):
        replace(deepar_smoke_experiment(), task="tabular", primary_metric=" ")


@pytest.mark.parametrize(
    ("task", "primary_metric", "expected"),
    [("deepar", "mae", "rmse"), ("anomaly", "auroc", "aucpr")],
)
def test_task_specific_primary_metric_is_enforced(task, primary_metric, expected):
    with pytest.raises(ValueError, match=f"primary_metric='{expected}'"):
        replace(deepar_smoke_experiment(), task=task, primary_metric=primary_metric)


def test_seed_and_split_validation():
    with pytest.raises(ValueError, match="seed must be non-negative"):
        replace(deepar_smoke_experiment(), seed=-1)
    with pytest.raises(ValueError, match="n_splits must be positive"):
        replace(deepar_smoke_experiment(), n_splits=0)


def test_benchmark_approval_is_explicit_and_fail_closed():
    protocol = deepar_smoke_experiment()
    assert protocol.benchmark_approval is False
    assert anomaly_experiment().benchmark_approval is False
    with pytest.raises(PermissionError, match="explicit benchmark_approval=True"):
        protocol.require_benchmark_approval()

    approved = deepar_smoke_experiment(benchmark_approval=True)
    approved.require_benchmark_approval()
    assert approved.to_dict()["benchmark_approval"] is True

    with pytest.raises(TypeError, match="benchmark_approval must be a boolean"):
        replace(protocol, benchmark_approval=1)


def test_dataset_identity_is_serialized_and_required_before_execution():
    protocol = deepar_smoke_experiment()
    with pytest.raises(ValueError, match="dataset_id, dataset_version, and dataset_hash"):
        protocol.require_dataset_identity()

    identified = replace(
        protocol,
        dataset_id="org/panel-data",
        dataset_version="1.0.0",
        dataset_hash="a" * 64,
    )
    identified.require_dataset_identity()
    payload = identified.to_dict()
    assert payload["dataset_id"] == "org/panel-data"
    assert payload["dataset_version"] == "1.0.0"
    assert payload["dataset_hash"] == "a" * 64
    assert EvaluationProtocol.from_dict(payload) == identified


def test_result_serialization_round_trip():
    result = ExperimentResult(
        status="SUPPORTED",
        metrics=supported_metrics(),
        evidence=("python -m pytest tests/backend/test_evaluation_protocol.py -q: passed",),
        conclusion="The candidate has lower held-out RMSE in the recorded evidence.",
    )
    payload = result.to_dict()
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
    assert payload["status"] == "SUPPORTED"
    assert ExperimentResult.from_dict(json.loads(encoded)) == result


@pytest.mark.parametrize("missing_group", ["baseline", "candidate"])
def test_supported_result_requires_both_metric_groups(missing_group):
    metrics = supported_metrics()
    del metrics[missing_group]
    with pytest.raises(ValueError, match=f"'{missing_group}' metric group"):
        ExperimentResult(
            status="SUPPORTED",
            metrics=metrics,
            evidence=("fold-1",),
            conclusion="Unsupported without complete metrics.",
        )


def test_supported_result_requires_model_metrics_and_evidence():
    with pytest.raises(ValueError, match="require metrics for candidate model"):
        ExperimentResult(
            status="SUPPORTED",
            metrics={"baseline": {"naive": {"rmse": 2.0}}, "candidate": {"deepar": {}}},
            evidence=("fold-1",),
            conclusion="Missing candidate metrics.",
        )
    with pytest.raises(ValueError, match="evidence must not be empty"):
        ExperimentResult(
            status="SUPPORTED",
            metrics=supported_metrics(),
            evidence=(),
            conclusion="A claim without evidence is invalid.",
        )


def test_blocked_result_cannot_contain_performance_claims():
    with pytest.raises(ValueError, match="BLOCKED results cannot contain performance"):
        ExperimentResult(
            status="BLOCKED",
            metrics=supported_metrics(),
            evidence=("dependency unavailable",),
            conclusion="Blocked but attempting to report performance.",
        )

    blocked = ExperimentResult(
        status=ResultStatus.BLOCKED,
        evidence=("dependency unavailable",),
        conclusion="Experiment blocked before evaluation; no performance was measured.",
    )
    assert blocked.metrics == {}
    assert json.loads(json.dumps(blocked.to_dict()))["status"] == "BLOCKED"


def test_result_rejects_invalid_status_empty_conclusion_and_non_json_metrics():
    with pytest.raises(ValueError, match="status must be one of"):
        ExperimentResult(status="SUCCESS", evidence=("log",), conclusion="Invalid status.")
    with pytest.raises(ValueError, match="conclusion must be a non-empty string"):
        ExperimentResult(status="INCONCLUSIVE", evidence=("log",), conclusion="")
    with pytest.raises(ValueError, match="finite, JSON-serializable"):
        ExperimentResult(
            status="INCONCLUSIVE",
            metrics={"value": float("nan")},
            evidence=("non-finite metric",),
            conclusion="Invalid metric payload.",
        )
