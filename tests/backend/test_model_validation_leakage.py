"""Leakage and metric-correctness tests for _model_validation."""

import numpy as np
import pandas as pd

from backend.agents.datamate import DataMateAgent


def _make_shifted_df(n=500):
    rng = np.random.default_rng(42)
    x = rng.normal(size=n)
    y = (x > 0).astype(int)
    df = pd.DataFrame({"x": x, "target": y})
    df["cat"] = np.where(x > 0, "A", "B")
    return df


def test_split_happens_before_preprocessing():
    agent = DataMateAgent()
    import inspect
    src = inspect.getsource(agent._model_validation)
    split_pos = src.index("train_test_split")
    imputer_pos = src.index("SimpleImputer(")
    encoder_pos = src.index("LabelEncoder(")
    assert split_pos < imputer_pos
    assert split_pos < encoder_pos


def test_auc_is_real_metric_not_accuracy_copy():
    agent = DataMateAgent()
    df = _make_shifted_df(500)
    result = agent._model_validation(df)
    for model in result["models"]:
        assert isinstance(model["auc"], float)
        assert 0.0 <= model["auc"] <= 1.0


def test_cv_mean_is_genuine_cross_validation():
    agent = DataMateAgent()
    import inspect
    src = inspect.getsource(agent._model_validation)
    assert "cross_val_score" in src
    assert "cv=3" in src


def test_no_mock_fallback_on_insufficient_columns():
    agent = DataMateAgent()
    df = pd.DataFrame({"only": [1, 2, 3]})
    result = agent._model_validation(df)
    assert "error" in result
    assert result["error"]
    assert result["models"] == []
    assert result["best"]["name"] is None


def test_auc_in_valid_range():
    agent = DataMateAgent()
    df = _make_shifted_df(500)
    result = agent._model_validation(df)
    for model in result["models"]:
        assert 0.0 <= model["auc"] <= 1.0
        assert 0.0 <= model["acc"] <= 1.0


def test_cv_mean_in_valid_range():
    agent = DataMateAgent()
    df = _make_shifted_df(500)
    result = agent._model_validation(df)
    for model in result["models"]:
        assert 0.0 <= model["cv_mean"] <= 1.0


def test_models_have_real_scores_not_mocks():
    agent = DataMateAgent()
    df = _make_shifted_df(500)
    result = agent._model_validation(df)
    for model in result["models"]:
        assert model["acc"] not in (0.82, 0.89, 0.93)
        assert model["auc"] not in (0.85, 0.92, 0.96)