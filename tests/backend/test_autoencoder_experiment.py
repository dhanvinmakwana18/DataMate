"""Deterministic tests for autoencoder anomaly experiment."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.part2.autoencoder import (
    Autoencoder,
    AutoencoderAnomalyDetector,
    evaluate_anomaly_detector,
    isolation_forest_baseline,
    reliability_probe,
    run_autoencoder_experiment,
)


def _make_anomaly_data(n_normal=80, n_anomaly=20, n_features=5, seed=42):
    rng = np.random.default_rng(seed)
    X_train = rng.normal(0, 1, size=(n_normal, n_features))
    X_val = rng.normal(0, 1, size=(n_normal // 2, n_features))
    X_test_normal = rng.normal(0, 1, size=(n_normal // 2, n_features))
    X_test_anomaly = rng.normal(5, 1, size=(n_anomaly, n_features))  # far from normal
    X_test = np.vstack([X_test_normal, X_test_anomaly])
    y_test = np.array([0] * len(X_test_normal) + [1] * len(X_test_anomaly))
    return X_train, X_val, X_test, y_test


def test_model_output_shape():
    model = Autoencoder(input_dim=5, hidden=16, latent=4)
    x = torch.randn(3, 5)
    out = model(x)
    assert out.shape == (3, 5)


def test_detector_fit_and_score_shapes():
    X_train, X_val, X_test, y_test = _make_anomaly_data()
    detector = AutoencoderAnomalyDetector(input_dim=5, hidden=16, latent=4, device="cpu")
    fit = detector.fit(X_train, X_val, epochs=5, batch_size=16)
    assert "train_rmse" in fit
    assert "val_rmse" in fit
    assert "threshold" in fit
    assert detector.threshold is not None
    assert detector.fitted

    scores = detector.predict_score(X_test)
    assert scores.shape == (len(X_test),)
    assert np.all(np.isfinite(scores))


def test_predict_labels():
    X_train, X_val, X_test, y_test = _make_anomaly_data()
    detector = AutoencoderAnomalyDetector(input_dim=5, hidden=16, latent=4, device="cpu")
    detector.fit(X_train, X_val, epochs=5, batch_size=16)
    labels = detector.predict_labels(X_test)
    assert labels.shape == (len(X_test),)
    assert set(np.unique(labels)).issubset({0, 1})


def test_evaluate_anomaly_detector_metrics():
    X_train, X_val, X_test, y_test = _make_anomaly_data()
    detector = AutoencoderAnomalyDetector(input_dim=5, hidden=16, latent=4, device="cpu")
    detector.fit(X_train, X_val, epochs=5, batch_size=16)
    metrics = evaluate_anomaly_detector(detector, X_test, y_test)
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert metrics["score_calibrated"] is False
    assert metrics["score_type"] == "reconstruction_mse"
    assert metrics["tp"] + metrics["fp"] + metrics["tn"] + metrics["fn"] == len(y_test)


def test_isolation_forest_baseline():
    X_train, X_val, X_test, y_test = _make_anomaly_data()
    results = isolation_forest_baseline(X_train, X_test, y_test)
    assert results["model"] == "isolation_forest"
    assert results["score_calibrated"] is False
    assert results["tp"] + results["fp"] + results["tn"] + results["fn"] == len(y_test)


def test_reliability_probe():
    X_train, X_val, X_test, y_test = _make_anomaly_data()
    detector = AutoencoderAnomalyDetector(input_dim=5, hidden=16, latent=4, device="cpu")
    detector.fit(X_train, X_val, epochs=5, batch_size=16)
    probes = reliability_probe(detector, X_test, y_test)
    assert "note" in probes
    assert "uncalibrated" in probes["note"].lower()
    assert "probes" in probes
    for key, val in probes["probes"].items():
        assert "mean_score_normal" in val
        assert "mean_score_shifted" in val
        assert "score_increase" in val


def test_save_load_equivalence(tmp_path):
    X_train, X_val, X_test, y_test = _make_anomaly_data()
    detector = AutoencoderAnomalyDetector(input_dim=5, hidden=16, latent=4, device="cpu")
    detector.fit(X_train, X_val, epochs=5, batch_size=16)
    scores_before = detector.predict_score(X_test)

    model_path = tmp_path / "ae_model.pt"
    scaler_path = tmp_path / "ae_scaler.joblib"
    detector.save(model_path, scaler_path)

    detector2 = AutoencoderAnomalyDetector(input_dim=5, hidden=16, latent=4, device="cpu")
    detector2.load(model_path, scaler_path, device="cpu")
    scores_after = detector2.predict_score(X_test)
    assert np.allclose(scores_before, scores_after)


def test_run_autoencoder_experiment(tmp_path):
    X_train, X_val, X_test, y_test = _make_anomaly_data()
    result = run_autoencoder_experiment(
        X_train, y_train := np.zeros(len(X_train)),
        X_val, y_val := np.zeros(len(X_val)),
        X_test, y_test,
        output_dir=tmp_path,
        hidden=16,
        latent=4,
        epochs=5,
        batch_size=16,
        device="cpu",
    )
    assert result["status"] == "SUPPORTED"
    assert result["device"] == "cpu"
    assert result["score_calibrated"] is False
    assert "autoencoder" in result
    assert "isolation_forest_baseline" in result
    assert "reliability_probes" in result
    assert result["autoencoder"]["tp"] + result["autoencoder"]["fp"] + result["autoencoder"]["tn"] + result["autoencoder"]["fn"] == len(y_test)
    assert (tmp_path / "autoencoder_model.pt").exists()
    assert (tmp_path / "autoencoder_scaler.joblib").exists()
    assert (tmp_path / "autoencoder_result.json").exists()
