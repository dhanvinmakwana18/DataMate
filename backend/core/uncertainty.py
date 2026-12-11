"""Opt-in, leakage-safe uncertainty evaluation around ModelEvaluationAgent."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.core.calibration import (
    classification_calibration_metrics,
    fit_calibrated_classifier,
    select_calibrator_on_validation,
)
from backend.core.prediction_intervals import (
    ConformalizedQuantileRegressor,
    SplitConformalRegressor,
    prediction_interval_metrics,
)


def split_train_calibration(
    X,
    y,
    calibration_size: float,
    time_ordered: bool,
    is_classification: bool,
    random_state: int = 42,
):
    """Create chronological or optionally stratified train/calibration partitions."""
    if not 0 < calibration_size < 1:
        raise ValueError("calibration_size must be between 0 and 1.")
    if len(X) != len(y) or len(X) < 2:
        raise ValueError("At least two aligned rows are required for calibration splitting.")
    if time_ordered:
        boundary = int(np.floor(len(X) * (1 - calibration_size)))
        boundary = min(max(boundary, 1), len(X) - 1)
        if hasattr(X, "iloc"):
            return X.iloc[:boundary], X.iloc[boundary:], y.iloc[:boundary], y.iloc[boundary:]
        return X[:boundary], X[boundary:], y[:boundary], y[boundary:]

    series = pd.Series(np.asarray(y))
    counts = series.value_counts()
    n_test = int(np.ceil(len(series) * calibration_size))
    n_train = len(series) - n_test
    can_stratify = (
        is_classification and len(counts) > 1 and counts.min() >= 2
        and n_train >= len(counts) and n_test >= len(counts)
    )
    return train_test_split(
        X, y, test_size=calibration_size, random_state=random_state,
        stratify=y if can_stratify else None,
    )


def evaluate_with_uncertainty(
    agent,
    X_train,
    X_test,
    y_train,
    y_test,
    is_classification: bool,
    calibration_method: str = "auto",
    interval_method: str = "split_conformal",
    alpha: float = 0.1,
    calibration_size: float = 0.2,
    time_ordered: bool = False,
    fast_mode: Optional[bool] = None,
) -> Dict[str, Any]:
    """Evaluate baseline models, then fit uncertainty only on calibration rows."""
    X_fit, X_calibration, y_fit, y_calibration = split_train_calibration(
        X_train, y_train, calibration_size, time_ordered, is_classification
    )
    result = agent.execute(
        X_fit, X_test, y_fit, y_test,
        is_classification=is_classification,
        fast_mode=fast_mode,
        time_ordered=time_ordered,
    )
    result["uncertainty_partitions"] = {
        "proper_training_rows": int(len(X_fit)),
        "calibration_rows": int(len(X_calibration)),
        "final_test_rows": int(len(X_test)),
        "time_ordered": bool(time_ordered),
    }
    if result.get("best_model") is None:
        result["uncertainty"] = {"status": "unavailable", "error": "No baseline model was selected."}
        return result

    model = result["best_model"]
    if is_classification:
        encoder = result.get("label_encoder")
        if encoder is None:
            result["calibration"] = {"status": "unavailable", "error": "Target encoder is missing."}
            return result
        try:
            y_calibration_encoded = pd.Series(
                encoder.transform(y_calibration), index=y_calibration.index
            )
        except Exception as exc:
            result["calibration"] = {
                "status": "unavailable",
                "error": f"Calibration contains classes unseen during proper training: {exc}",
            }
            return result

        if calibration_method == "auto":
            X_cal_fit, X_cal_validation, y_cal_fit, y_cal_validation = split_train_calibration(
                X_calibration, y_calibration_encoded, 0.5, time_ordered, True
            )
            selection = select_calibrator_on_validation(
                model,
                X_cal_fit,
                y_cal_fit.to_numpy(),
                X_cal_validation,
                y_cal_validation.to_numpy(),
                label_encoder=encoder,
            )
            selected = selection["selected_method"]
            calibrated_model = (
                None if selected == "uncalibrated"
                else fit_calibrated_classifier(
                    model, X_calibration, y_calibration_encoded,
                    method=selected, label_encoder=encoder,
                )
            )
            calibration = {key: value for key, value in selection.items() if key != "candidate"}
        else:
            selected = calibration_method
            calibrated_model = fit_calibrated_classifier(
                model, X_calibration, y_calibration_encoded,
                method=selected, label_encoder=encoder,
            )
            calibration = {"selected_method": selected, "selection_metric": "user_configured"}

        calibration["status"] = "evaluated"
        try:
            y_test_encoded = encoder.transform(y_test)
            calibration["test_metrics"] = {
                "uncalibrated": classification_calibration_metrics(
                    y_test_encoded, model.predict_proba(X_test)
                ),
            }
            if calibrated_model is not None:
                calibration["test_metrics"]["calibrated"] = classification_calibration_metrics(
                    y_test_encoded, calibrated_model.predict_proba(X_test)
                )
        except Exception as exc:
            calibration["test_metrics"] = {
                "status": "unavailable",
                "error": f"Final-test calibration metrics unavailable: {exc}",
            }
        result["calibration"] = calibration
        result["calibrated_model"] = calibrated_model
        result["uncertainty_artifact"] = calibrated_model if calibrated_model is not None else model
        return result

    methods = ["split_conformal", "cqr"] if interval_method == "compare" else [interval_method]
    interval_results = {}
    interval_models = {}
    for method in methods:
        try:
            if method == "split_conformal":
                interval_model = SplitConformalRegressor(model, alpha=alpha).fit(X_calibration, y_calibration)
            elif method == "cqr":
                interval_model = ConformalizedQuantileRegressor(alpha=alpha).fit(
                    X_fit, y_fit, X_calibration, y_calibration
                )
            else:
                raise ValueError("interval_method must be 'split_conformal', 'cqr', or 'compare'.")
            intervals = interval_model.predict_intervals(X_test)
            interval_results[method] = {
                "status": "evaluated",
                "test_metrics": prediction_interval_metrics(y_test, intervals, alpha),
                "coverage_assumption": (
                    "experimental_temporal_no_exchangeability_guarantee"
                    if time_ordered else "exchangeable_calibration_and_test_required"
                ),
            }
            interval_models[method] = interval_model
        except Exception as exc:
            interval_results[method] = {"status": "unavailable", "error": str(exc)}

    result["prediction_intervals"] = {
        "requested_method": interval_method,
        "alpha": alpha,
        "methods": interval_results,
        "selection": "not_selected_comparison_only" if interval_method == "compare" else interval_method,
    }
    result["prediction_interval_models"] = interval_models
    result["uncertainty_artifact"] = (
        interval_models if interval_method == "compare" else interval_models.get(interval_method)
    )
    return result
