"""Focused tests for mixed-type, leakage-safe paired ML baselines."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from backend.agents.room3_analysis.ml_trainer_agent import MLTrainerAgent


def _mixed_classification_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = 120
    age = rng.normal(40, 12, rows)
    region = np.array(["north", "south", "west"])[np.arange(rows) % 3]
    channel = np.array(["organic", "paid"])[np.arange(rows) % 2]
    signal = age + (region == "north") * 15 + (channel == "paid") * 5
    target = np.where(signal > np.median(signal), "yes", "no")
    df = pd.DataFrame({
        "age": age,
        "region": region,
        "channel": channel,
        "converted": target,
    })
    df.loc[[2, 17, 41], "age"] = np.nan
    df.loc[[5, 29, 67], "region"] = None
    return df


def _mixed_regression_df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = 100
    usage = rng.normal(50, 10, rows)
    segment = np.array(["enterprise", "midmarket", "smb"])[np.arange(rows) % 3]
    segment_effect = pd.Series(segment).map({
        "enterprise": 40.0,
        "midmarket": 20.0,
        "smb": 0.0,
    }).to_numpy()
    revenue = 3.0 * usage + segment_effect + rng.normal(0, 3, rows)
    df = pd.DataFrame({
        "usage": usage,
        "segment": segment,
        "revenue": revenue,
    })
    df.loc[[3, 23, 71], "usage"] = np.nan
    df.loc[[8, 37, 79], "segment"] = None
    return df


def test_mixed_classification_compares_paired_baselines_and_predicts_unseen_categories():
    trainer = MLTrainerAgent(random_state=42)
    result = trainer.train_baseline(
        df=_mixed_classification_df(),
        target_col="converted",
        task_type="classification",
    )

    assert isinstance(result["model"], Pipeline)
    assert set(result["candidate_metrics"]) == {"RandomForest", "LogisticRegression"}
    assert result["selection_metric"] == "f1_score"
    assert result["metrics"]["model_name"] == result["model_name"]
    assert result["model_name"] in result["candidate_metrics"]
    assert result["metrics"] == {
        **result["candidate_metrics"][result["model_name"]],
        "model_name": result["model_name"],
        "selection_metric": "f1_score",
    }
    assert set(result["feature_importances"]) == {"age", "region", "channel"}
    assert sum(result["feature_importances"].values()) == pytest.approx(1.0)

    predictions = result["model"].predict(pd.DataFrame({
        "age": [np.nan, 52.0],
        "region": ["east", None],
        "channel": ["partner", "organic"],
    }))
    assert len(predictions) == 2


def test_mixed_regression_uses_same_split_and_selects_lowest_rmse():
    trainer = MLTrainerAgent(random_state=7)
    result = trainer.train_baseline(
        df=_mixed_regression_df(),
        target_col="revenue",
        task_type="regression",
    )

    assert set(result["candidate_metrics"]) == {"RandomForest", "Ridge"}
    assert result["selection_metric"] == "rmse"
    expected_name = min(
        result["candidate_metrics"],
        key=lambda name: result["candidate_metrics"][name]["rmse"],
    )
    assert result["model_name"] == expected_name
    assert result["metrics"]["rmse"] == result["candidate_metrics"][expected_name]["rmse"]
    assert {
        metrics["train_samples"] for metrics in result["candidate_metrics"].values()
    } == {80}
    assert {
        metrics["test_samples"] for metrics in result["candidate_metrics"].values()
    } == {20}
    assert set(result["feature_importances"]) == {"usage", "segment"}

    predictions = result["model"].predict(pd.DataFrame({
        "usage": [np.nan, 61.0],
        "segment": ["new_segment", "enterprise"],
    }))
    assert len(predictions) == 2
    assert np.isfinite(predictions).all()


def test_categorical_only_classification_does_not_require_numeric_features():
    rows = 60
    color = np.array(["red", "blue", "green"])[np.arange(rows) % 3]
    package = np.array(["basic", "plus"])[np.arange(rows) % 2]
    df = pd.DataFrame({
        "color": color,
        "package": package,
        "accepted": np.where(color == "red", "yes", "no"),
    })

    result = MLTrainerAgent().train_baseline(
        df=df,
        target_col="accepted",
        task_type="classification",
    )

    assert result["features_used"] == ["color", "package"]
    assert set(result["feature_importances"]) == {"color", "package"}
    assert "num" not in result["model"].named_steps["preprocessor"].named_transformers_
    predictions = result["model"].predict(pd.DataFrame({
        "color": ["purple"],
        "package": ["basic"],
    }))
    assert len(predictions) == 1


def test_numeric_imputer_is_fitted_on_training_rows_only():
    df = pd.DataFrame({
        "value": [1000.0, 1001.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
                  10.0, 11.0, 12.0, 13.0, 14.0, 1002.0, 16.0, 1003.0, 18.0, 19.0],
        "target": [float(value) for value in range(20)],
    })
    X_train, _, y_train, _ = train_test_split(
        df[["value"]],
        df["target"],
        test_size=0.2,
        random_state=42,
    )

    result = MLTrainerAgent(random_state=42).train_baseline(
        df=df,
        target_col="target",
        task_type="regression",
    )
    imputer = (
        result["model"]
        .named_steps["preprocessor"]
        .named_transformers_["num"]
        .named_steps["imputer"]
    )

    assert len(y_train) == 16
    assert imputer.statistics_[0] == pytest.approx(X_train["value"].median())
    assert imputer.statistics_[0] != pytest.approx(df["value"].median())


def test_invalid_training_inputs_fail_clearly():
    trainer = MLTrainerAgent()
    df = pd.DataFrame({
        "feature": np.arange(20, dtype=float),
        "target": np.arange(20, dtype=float),
    })

    with pytest.raises(ValueError, match="not found"):
        trainer.train_baseline(df=df, target_col="missing")

    with pytest.raises(ValueError, match="No feature columns"):
        trainer.train_baseline(df=df[["target"]], target_col="target")

    with pytest.raises(ValueError, match="task_type"):
        trainer.train_baseline(df=df, target_col="target", task_type="clustering")

    with pytest.raises(ValueError, match="at least two target classes"):
        trainer.train_baseline(
            df=df.assign(target=1),
            target_col="target",
            task_type="classification",
        )

    with pytest.raises(ValueError, match="Regression targets must be numeric"):
        trainer.train_baseline(
            df=df.assign(target="not_numeric"),
            target_col="target",
            task_type="regression",
        )


def test_repeated_training_is_reproducible():
    df = _mixed_classification_df()
    first = MLTrainerAgent(random_state=42).train_baseline(
        df=df,
        target_col="converted",
        task_type="classification",
    )
    second = MLTrainerAgent(random_state=42).train_baseline(
        df=df,
        target_col="converted",
        task_type="classification",
    )

    assert first["model_name"] == second["model_name"]
    assert first["metrics"] == second["metrics"]
    assert first["candidate_metrics"] == second["candidate_metrics"]
    assert first["feature_importances"] == second["feature_importances"]
