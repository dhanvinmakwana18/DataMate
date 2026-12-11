"""Held-out classification calibration and calibration-error measurements."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss


def _validate_probabilities(y_true: np.ndarray, probabilities: np.ndarray) -> tuple:
    labels = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or len(labels) != len(probabilities) or len(labels) == 0:
        raise ValueError("Expected y_true and a non-empty (n_samples, n_classes) probability matrix.")
    if labels.ndim != 1 or np.any(labels < 0) or np.any(labels >= probabilities.shape[1]):
        raise ValueError("Target labels must be zero-based class indices matching probability columns.")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("Probabilities must be finite and non-negative.")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("Every probability row must sum to one.")
    return labels, probabilities


def classification_calibration_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Return NLL, Brier score, ECE/MCE, and reliability-bin data."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")
    labels, probabilities = _validate_probabilities(y_true, probabilities)
    class_count = probabilities.shape[1]
    one_hot = np.eye(class_count)[labels]
    confidences = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == labels).astype(float)
    ece = 0.0
    mce = 0.0
    reliability = []
    for bin_index in range(n_bins):
        lower = bin_index / n_bins
        upper = (bin_index + 1) / n_bins
        in_bin = (confidences > lower) & (confidences <= upper) if bin_index else (confidences >= lower) & (confidences <= upper)
        count = int(in_bin.sum())
        if not count:
            continue
        accuracy = float(correct[in_bin].mean())
        confidence = float(confidences[in_bin].mean())
        gap = abs(accuracy - confidence)
        weight = count / len(labels)
        ece += weight * gap
        mce = max(mce, gap)
        reliability.append({
            "lower": lower,
            "upper": upper,
            "count": count,
            "accuracy": accuracy,
            "confidence": confidence,
            "gap": gap,
        })
    if class_count == 2:
        brier = float(np.mean((probabilities[:, 1] - labels) ** 2))
    else:
        brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    return {
        "rows": int(len(labels)),
        "log_loss": float(log_loss(labels, probabilities, labels=np.arange(class_count))),
        "brier_score": brier,
        "ece": float(ece),
        "mce": float(mce),
        "accuracy": float(correct.mean()),
        "reliability_bins": reliability,
    }


class TemperatureScaler:
    """Binary/multiclass temperature scaling over raw decision scores."""

    def __init__(self):
        self.temperature: Optional[float] = None
        self.n_classes_: Optional[int] = None

    @staticmethod
    def _probabilities(scores: np.ndarray, temperature: float, n_classes: int) -> np.ndarray:
        scaled = np.asarray(scores, dtype=float) / temperature
        if n_classes == 2:
            binary = expit(scaled.reshape(-1))
            return np.column_stack([1.0 - binary, binary])
        return softmax(scaled, axis=1)

    def fit(self, scores: np.ndarray, y_true: np.ndarray):
        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(y_true, dtype=int)
        if not np.all(np.isfinite(scores)) or len(labels) != len(scores):
            raise ValueError("Decision scores and labels are invalid.")
        self.n_classes_ = int(labels.max()) + 1 if len(labels) else 0
        if self.n_classes_ < 2:
            raise ValueError("Temperature scaling requires at least two classes.")
        if self.n_classes_ > 2 and scores.ndim != 2:
            raise ValueError("Multiclass temperature scaling requires a score matrix.")

        def objective(log_temperature):
            temperature = float(np.exp(log_temperature))
            probabilities = self._probabilities(scores, temperature, self.n_classes_)
            return log_loss(labels, probabilities, labels=np.arange(self.n_classes_))

        result = minimize_scalar(objective, bounds=(np.log(1e-3), np.log(1e3)), method="bounded")
        if not result.success:
            raise RuntimeError(f"Temperature optimization failed: {result.message}")
        self.temperature = float(np.exp(result.x))
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        if self.temperature is None or self.n_classes_ is None:
            raise RuntimeError("TemperatureScaler is not fitted.")
        return self._probabilities(np.asarray(scores, dtype=float), self.temperature, self.n_classes_)


class CalibratedClassificationModel:
    """Picklable raw-input classifier with calibrated probabilities."""

    def __init__(self, base_model, method: str, calibrator, label_encoder=None):
        self.base_model = base_model
        self.method = method
        self.calibrator = calibrator
        self.label_encoder = label_encoder

    def predict_proba(self, X) -> np.ndarray:
        if self.method == "temperature":
            return self.calibrator.predict_proba(self.base_model.decision_function(X))
        return self.calibrator.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        predictions = self.predict_proba(X).argmax(axis=1)
        if self.label_encoder is not None:
            return self.label_encoder.inverse_transform(predictions)
        return predictions


def fit_calibrated_classifier(
    model,
    X_calibration,
    y_calibration,
    method: str = "sigmoid",
    label_encoder=None,
) -> CalibratedClassificationModel:
    """Fit one calibrator around a frozen, already-trained classifier."""
    if method not in {"sigmoid", "isotonic", "temperature"}:
        raise ValueError("method must be 'sigmoid', 'isotonic', or 'temperature'.")
    y = np.asarray(y_calibration, dtype=int)
    if len(np.unique(y)) < 2:
        raise ValueError("Calibration requires at least two classes.")
    if method == "temperature":
        if not hasattr(model, "decision_function"):
            raise ValueError("Temperature scaling requires raw decision_function scores.")
        scaler = TemperatureScaler().fit(model.decision_function(X_calibration), y)
        return CalibratedClassificationModel(model, method, scaler, label_encoder)
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
    calibrated.fit(X_calibration, y)
    return CalibratedClassificationModel(model, method, calibrated, label_encoder)


def select_calibrator_on_validation(
    model,
    X_calibration_fit,
    y_calibration_fit,
    X_calibration_validation,
    y_calibration_validation,
    methods: Iterable[str] = ("sigmoid", "isotonic", "temperature"),
    label_encoder=None,
) -> Dict[str, Any]:
    """Select on calibration-validation NLL, then refit only the winner.

    The uncalibrated classifier participates as the baseline. No final-test
    predictions are accepted by this function.
    """
    y_fit = np.asarray(y_calibration_fit, dtype=int)
    y_validation = np.asarray(y_calibration_validation, dtype=int)
    uncalibrated_probabilities = model.predict_proba(X_calibration_validation)
    results = {
        "uncalibrated": {
            "status": "evaluated",
            **classification_calibration_metrics(y_validation, uncalibrated_probabilities),
        }
    }
    candidates = {"uncalibrated": None}
    for method in methods:
        try:
            candidate = fit_calibrated_classifier(
                model, X_calibration_fit, y_fit, method=method, label_encoder=label_encoder
            )
            probabilities = candidate.predict_proba(X_calibration_validation)
            results[method] = {
                "status": "evaluated",
                **classification_calibration_metrics(y_validation, probabilities),
            }
            candidates[method] = candidate
        except Exception as exc:
            results[method] = {"status": "unavailable", "error": str(exc)}

    eligible = [name for name, result in results.items() if result.get("status") == "evaluated"]
    selected = min(eligible, key=lambda name: (results[name]["log_loss"], results[name]["brier_score"], name))
    return {
        "selected_method": selected,
        "selection_metric": "log_loss",
        "validation_metrics": results,
        "candidate": candidates[selected],
    }
