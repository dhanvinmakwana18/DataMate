"""Deterministic, JSON-serializable contracts for evaluation experiments.

This module defines experiment metadata only. It does not train models or run
benchmarks. Performance claims are stored in ``ExperimentResult.metrics``;
consequently, blocked results must leave that mapping empty.
"""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, Tuple


class Task(str, Enum):
    """Supported experiment task types."""

    DEEPAR = "deepar"
    ANOMALY = "anomaly"
    TABULAR = "tabular"


class ResultStatus(str, Enum):
    """Allowed experimental conclusions."""

    SUPPORTED = "SUPPORTED"
    REJECTED = "REJECTED"
    INCONCLUSIVE = "INCONCLUSIVE"
    BLOCKED = "BLOCKED"


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def _non_empty_text(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _string_tuple(name: str, values: Iterable[str]) -> Tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of strings, not a string.")
    try:
        items = tuple(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of strings.") from exc
    return tuple(_non_empty_text(f"{name} item", item) for item in items)


def _json_serializable(name: str, value: Any) -> None:
    try:
        json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only finite, JSON-serializable values.") from exc


@dataclass(frozen=True)
class ResourceBudget:
    """Upper bounds for a reproducible local experiment."""

    device: str = "auto"
    max_series: int = 32
    max_points_per_series: int = 256
    context_length: int = 24
    horizon: int = 4
    hidden_size: int = 16
    lstm_layers: int = 1
    batch_size: int = 16
    max_epochs: int = 3
    monte_carlo_samples: int = 32
    worker_threads: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", _non_empty_text("device", self.device))
        for name in (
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
        ):
            _positive_int(name, getattr(self, name))

    def to_dict(self) -> Dict[str, Any]:
        """Return a dictionary containing JSON primitive values only."""

        return {
            "device": self.device,
            "max_series": self.max_series,
            "max_points_per_series": self.max_points_per_series,
            "context_length": self.context_length,
            "horizon": self.horizon,
            "hidden_size": self.hidden_size,
            "lstm_layers": self.lstm_layers,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "monte_carlo_samples": self.monte_carlo_samples,
            "worker_threads": self.worker_threads,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResourceBudget":
        return cls(**data)


@dataclass(frozen=True)
class EvaluationProtocol:
    """Pre-registered evaluation settings and falsification conditions."""

    experiment_id: str
    task: Task
    baseline_models: Tuple[str, ...]
    candidate_models: Tuple[str, ...]
    primary_metric: str
    secondary_metrics: Tuple[str, ...]
    dataset_id: str = "unspecified"
    dataset_version: str = "unspecified"
    dataset_hash: str = ""
    seed: int = 42
    n_splits: int = 3
    resource_budget: ResourceBudget = field(default_factory=ResourceBudget)
    falsification_criteria: Tuple[str, ...] = ()
    benchmark_approval: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "experiment_id", _non_empty_text("experiment_id", self.experiment_id))
        try:
            task = self.task if isinstance(self.task, Task) else Task(self.task)
        except (TypeError, ValueError) as exc:
            supported = ", ".join(item.value for item in Task)
            raise ValueError(f"task must be one of: {supported}.") from exc
        object.__setattr__(self, "task", task)

        baselines = _string_tuple("baseline_models", self.baseline_models)
        if not baselines:
            raise ValueError("baseline_models must not be empty.")
        object.__setattr__(self, "baseline_models", baselines)
        object.__setattr__(self, "candidate_models", _string_tuple("candidate_models", self.candidate_models))
        object.__setattr__(self, "primary_metric", _non_empty_text("primary_metric", self.primary_metric))
        object.__setattr__(
            self,
            "secondary_metrics",
            _string_tuple("secondary_metrics", self.secondary_metrics),
        )
        object.__setattr__(self, "dataset_id", _non_empty_text("dataset_id", self.dataset_id))
        object.__setattr__(self, "dataset_version", _non_empty_text("dataset_version", self.dataset_version))
        if not isinstance(self.dataset_hash, str):
            raise TypeError("dataset_hash must be a string; use an empty string until computed.")
        object.__setattr__(self, "dataset_hash", self.dataset_hash.strip())
        criteria = _string_tuple("falsification_criteria", self.falsification_criteria)
        if not criteria:
            raise ValueError("falsification_criteria must not be empty.")
        object.__setattr__(self, "falsification_criteria", criteria)

        required_primary = {Task.DEEPAR: "rmse", Task.ANOMALY: "aucpr"}
        expected = required_primary.get(task)
        if expected is not None and self.primary_metric != expected:
            raise ValueError(f"{task.value} experiments must use primary_metric='{expected}'.")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        _positive_int("n_splits", self.n_splits)
        if not isinstance(self.resource_budget, ResourceBudget):
            raise TypeError("resource_budget must be a ResourceBudget instance.")
        if not isinstance(self.benchmark_approval, bool):
            raise TypeError("benchmark_approval must be a boolean.")

    def require_benchmark_approval(self) -> None:
        """Fail closed before benchmark execution unless approval was explicit."""

        if not self.benchmark_approval:
            raise PermissionError(
                f"Benchmark '{self.experiment_id}' requires explicit benchmark_approval=True."
            )

    def require_dataset_identity(self) -> None:
        """Fail closed before execution without immutable dataset provenance."""
        if self.dataset_id == "unspecified" or self.dataset_version == "unspecified" or not self.dataset_hash:
            raise ValueError(
                "Execution requires dataset_id, dataset_version, and dataset_hash for reproducibility."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Return a deterministic, JSON-serializable representation."""

        return {
            "experiment_id": self.experiment_id,
            "task": self.task.value,
            "baseline_models": list(self.baseline_models),
            "candidate_models": list(self.candidate_models),
            "primary_metric": self.primary_metric,
            "secondary_metrics": list(self.secondary_metrics),
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "dataset_hash": self.dataset_hash,
            "seed": self.seed,
            "n_splits": self.n_splits,
            "resource_budget": self.resource_budget.to_dict(),
            "falsification_criteria": list(self.falsification_criteria),
            "benchmark_approval": self.benchmark_approval,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationProtocol":
        values = dict(data)
        budget = values.get("resource_budget")
        if isinstance(budget, dict):
            values["resource_budget"] = ResourceBudget.from_dict(budget)
        return cls(**values)


@dataclass(frozen=True)
class ExperimentResult:
    """Recorded outcome with evidence separate from performance metrics.

    ``SUPPORTED`` results require non-empty ``baseline`` and ``candidate``
    metric groups. Each group maps model names to non-empty metric mappings.
    ``BLOCKED`` results must have no metrics, preventing a blocked run from
    making a structured performance claim.
    """

    status: ResultStatus
    metrics: Dict[str, Any] = field(default_factory=dict)
    evidence: Tuple[str, ...] = ()
    conclusion: str = ""

    def __post_init__(self) -> None:
        try:
            status = self.status if isinstance(self.status, ResultStatus) else ResultStatus(self.status)
        except (TypeError, ValueError) as exc:
            supported = ", ".join(item.value for item in ResultStatus)
            raise ValueError(f"status must be one of: {supported}.") from exc
        object.__setattr__(self, "status", status)

        if not isinstance(self.metrics, dict):
            raise TypeError("metrics must be a dictionary.")
        object.__setattr__(self, "metrics", deepcopy(self.metrics))
        object.__setattr__(self, "evidence", _string_tuple("evidence", self.evidence))
        object.__setattr__(self, "conclusion", _non_empty_text("conclusion", self.conclusion))
        if not self.evidence:
            raise ValueError("evidence must not be empty.")

        _json_serializable("metrics", self.metrics)
        if status == ResultStatus.BLOCKED and self.metrics:
            raise ValueError("BLOCKED results cannot contain performance metrics or claims.")
        if status == ResultStatus.SUPPORTED:
            for group_name in ("baseline", "candidate"):
                group = self.metrics.get(group_name)
                if not isinstance(group, dict) or not group:
                    raise ValueError(
                        f"SUPPORTED results require a non-empty '{group_name}' metric group."
                    )
                for model_name, model_metrics in group.items():
                    _non_empty_text(f"{group_name} model name", model_name)
                    if not isinstance(model_metrics, dict) or not model_metrics:
                        raise ValueError(
                            f"SUPPORTED results require metrics for {group_name} model '{model_name}'."
                        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a deterministic, JSON-serializable representation."""

        return {
            "status": self.status.value,
            "metrics": deepcopy(self.metrics),
            "evidence": list(self.evidence),
            "conclusion": self.conclusion,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentResult":
        return cls(**dict(data))


def deepar_smoke_experiment(
    experiment_id: str = "deepar-smoke",
    *,
    benchmark_approval: bool = False,
) -> EvaluationProtocol:
    """Return conservative DeepAR smoke-test defaults without running them."""

    return EvaluationProtocol(
        experiment_id=experiment_id,
        task=Task.DEEPAR,
        baseline_models=("rolling_origin_baselines",),
        candidate_models=("deepar_smoke",),
        primary_metric="rmse",
        secondary_metrics=("mae", "mase"),
        resource_budget=ResourceBudget(),
        falsification_criteria=(
            "Reject DeepAR if held-out RMSE does not improve over the rolling-origin baselines.",
        ),
        benchmark_approval=benchmark_approval,
    )


def anomaly_experiment(
    experiment_id: str = "anomaly-experiment",
    *,
    benchmark_approval: bool = False,
) -> EvaluationProtocol:
    """Return anomaly-evaluation defaults without running a benchmark."""

    return EvaluationProtocol(
        experiment_id=experiment_id,
        task=Task.ANOMALY,
        baseline_models=("isolation_forest",),
        candidate_models=("autoencoder_experiment",),
        primary_metric="aucpr",
        secondary_metrics=("auroc",),
        resource_budget=ResourceBudget(),
        falsification_criteria=(
            "Reject the candidate if held-out AUCPR does not improve over isolation_forest.",
        ),
        benchmark_approval=benchmark_approval,
    )


__all__ = [
    "EvaluationProtocol",
    "ExperimentResult",
    "ResourceBudget",
    "ResultStatus",
    "Task",
    "anomaly_experiment",
    "deepar_smoke_experiment",
]
