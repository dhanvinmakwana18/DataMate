"""Deterministic tests for ResNet/FT-Transformer tabular experiment."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.part2.tabular_deep import (
    FTTransformerTabular,
    ResNetTabular,
    TabularDeepClassifier,
    evaluate_tabular_model,
    run_tabular_deep_experiment,
)


def _make_tabular_data(n=200, n_features=8, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n, n_features))
    # Linear decision boundary + noise
    logits = X @ np.array([1.0, -1.0, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0]) + rng.normal(0, 0.5, size=n)
    y = (logits > 0).astype(int)
    return X, y


def test_resnet_output_shape():
    model = ResNetTabular(input_dim=8, hidden=32, n_blocks=2, dropout=0.1)
    x = torch.randn(4, 8)
    out = model(x)
    assert out.shape == (4,)


def test_ft_transformer_output_shape():
    model = FTTransformerTabular(input_dim=8, token_dim=16, n_heads=4, n_layers=2, dropout=0.1)
    x = torch.randn(4, 8)
    out = model(x)
    assert out.shape == (4,)


def test_classifier_fit_predict_proba():
    X, y = _make_tabular_data(n=100, n_features=8)
    split = int(0.7 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = TabularDeepClassifier(model_type="resnet", hidden=32, n_blocks=2, epochs=5, batch_size=16, device="cpu")
    model.fit(X_train, y_train)
    assert model.fitted
    assert model.input_dim_ == 8

    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all((probs >= 0) & (probs <= 1))

    preds = model.predict(X_test)
    assert preds.shape == (len(X_test),)
    assert set(np.unique(preds)).issubset({0, 1})


def test_ft_transformer_fit_predict():
    X, y = _make_tabular_data(n=100, n_features=8)
    split = int(0.7 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = TabularDeepClassifier(model_type="ft_transformer", hidden=32, token_dim=16, n_heads=4, n_layers=2, epochs=5, batch_size=16, device="cpu")
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 2)


def test_evaluate_tabular_model():
    X, y = _make_tabular_data(n=100, n_features=8)
    split = int(0.7 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = TabularDeepClassifier(model_type="resnet", hidden=32, n_blocks=2, epochs=5, batch_size=16, device="cpu")
    model.fit(X_train, y_train)
    metrics = evaluate_tabular_model(model, X_test, y_test)
    assert "roc_auc" in metrics
    assert "log_loss" in metrics
    assert "accuracy" in metrics
    assert 0 <= metrics["accuracy"] <= 1


def test_validation_only_early_stopping():
    X, y = _make_tabular_data(n=200, n_features=8)
    split = int(0.6 * len(X))
    X_train, X_rest = X[:split], X[split:]
    y_train, y_rest = y[:split], y[split:]
    val_split = int(0.5 * len(X_rest))
    X_val, X_test = X_rest[:val_split], X_rest[val_split:]
    y_val, y_test = y_rest[:val_split], y_rest[val_split:]

    model = TabularDeepClassifier(model_type="resnet", hidden=32, n_blocks=2, epochs=20, batch_size=16, patience=2, device="cpu")
    model.fit(X_train, y_train)
    assert model.best_val_loss_ is not None
    assert model.best_val_loss_ > 0

    test_metrics = evaluate_tabular_model(model, X_test, y_test)
    assert test_metrics["accuracy"] >= 0


def test_save_load_equivalence(tmp_path):
    X, y = _make_tabular_data(n=100, n_features=8)
    split = int(0.7 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model_a = TabularDeepClassifier(model_type="resnet", hidden=32, n_blocks=2, epochs=5, batch_size=16, device="cpu")
    model_a.fit(X_train, y_train)
    probs_a = model_a.predict_proba(X_test)

    model_path = tmp_path / "tabular_model.pt"
    scaler_path = tmp_path / "tabular_scaler.joblib"
    model_a.save(model_path, scaler_path)

    model_b = TabularDeepClassifier(model_type="resnet", hidden=32, n_blocks=2, epochs=5, batch_size=16, device="cpu")
    model_b.load(model_path, scaler_path, device="cpu")
    probs_b = model_b.predict_proba(X_test)
    assert np.allclose(probs_a, probs_b)


def test_run_tabular_deep_experiment_resnet(tmp_path):
    X, y = _make_tabular_data(n=200, n_features=8)
    split = int(0.6 * len(X))
    X_train, X_rest = X[:split], X[split:]
    y_train, y_rest = y[:split], y[split:]
    val_split = int(0.5 * len(X_rest))
    X_val, X_test = X_rest[:val_split], X_rest[val_split:]
    y_val, y_test = y_rest[:val_split], y_rest[val_split:]

    result = run_tabular_deep_experiment(
        X_train, y_train, X_val, y_val, X_test, y_test,
        model_type="resnet",
        output_dir=tmp_path,
        hidden=32,
        n_blocks=2,
        epochs=5,
        batch_size=16,
        device="cpu",
    )
    assert result["status"] == "SUPPORTED"
    assert result["model_type"] == "resnet"
    assert result["device"] == "cpu"
    assert result["test"]["accuracy"] >= 0
    assert result["test"]["roc_auc"] is not None
    assert result["validation"]["accuracy"] >= 0
    assert (tmp_path / "resnet_model.pt").exists()
    assert (tmp_path / "resnet_result.json").exists()


def test_run_tabular_deep_experiment_ft_transformer(tmp_path):
    X, y = _make_tabular_data(n=200, n_features=8)
    split = int(0.6 * len(X))
    X_train, X_rest = X[:split], X[split:]
    y_train, y_rest = y[:split], y[split:]
    val_split = int(0.5 * len(X_rest))
    X_val, X_test = X_rest[:val_split], X_rest[val_split:]
    y_val, y_test = y_rest[:val_split], y_rest[val_split:]

    result = run_tabular_deep_experiment(
        X_train, y_train, X_val, y_val, X_test, y_test,
        model_type="ft_transformer",
        output_dir=tmp_path,
        hidden=32,
        token_dim=16,
        n_heads=4,
        n_layers=2,
        epochs=5,
        batch_size=16,
        device="cpu",
    )
    assert result["status"] == "SUPPORTED"
    assert result["model_type"] == "ft_transformer"
    assert result["test"]["accuracy"] >= 0


def test_invalid_model_type_raises():
    X, y = _make_tabular_data(n=50, n_features=8)
    model = TabularDeepClassifier(model_type="invalid", device="cpu")
    with pytest.raises(ValueError, match="Unknown model_type"):
        model.fit(X, y)
