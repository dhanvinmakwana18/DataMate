"""Parametric/tree model comparisons and leakage-safe residual diagnostics."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from backend.agents.leakage_guard import split_chronological


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, Any]:
    return {
        "test_r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else None,
        "test_mae": float(mean_absolute_error(y_true, y_pred)),
        "test_mse": float(mean_squared_error(y_true, y_pred)),
        **residual_diagnostics(np.asarray(y_true), np.asarray(y_pred)),
    }


class ModelParadigmSelector:
    """Compare polynomial and tree ensembles; optionally fit local regimes."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def compare_parametric_vs_tree(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        polynomial_degree: int = 2,
    ) -> Dict[str, Any]:
        """Fit every transformer on training data and compare held-out residuals."""
        numeric_train = X_train.select_dtypes(include=[np.number])
        numeric_test = X_test[numeric_train.columns]
        if numeric_train.shape[1] == 0:
            return {"error": "No numeric columns are available for regression comparison."}

        scale = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        candidates = {
            "polynomial": Pipeline([
                ("preprocess", clone(scale)),
                ("polynomial", PolynomialFeatures(degree=polynomial_degree, include_bias=False)),
                ("model", LinearRegression()),
            ]),
            "random_forest": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestRegressor(n_estimators=100, random_state=self.random_state, n_jobs=1)),
            ]),
        }
        try:
            from xgboost import XGBRegressor
            candidates["xgboost"] = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", XGBRegressor(random_state=self.random_state, n_jobs=1)),
            ])
        except Exception:
            pass

        results = {}
        for name, pipeline in candidates.items():
            try:
                pipeline.fit(numeric_train, y_train)
                predictions = pipeline.predict(numeric_test)
                results[name] = _regression_metrics(y_test, predictions)
            except Exception as exc:
                results[name] = {"error": str(exc)}
        return results

    def cluster_then_predict(
        self,
        df_train: pd.DataFrame,
        target_col: str,
        n_clusters: int = 3,
        test_size: float = 0.2,
        time_col: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compare a global linear model with cluster-specific linear models.

        Splitting occurs before imputation, scaling, or clustering. The target is
        never included as a clustering feature.
        """
        if target_col not in df_train:
            return {"error": f"Target column '{target_col}' is missing."}
        clean = df_train.dropna(subset=[target_col]).copy()
        if len(clean) < 10:
            return {"error": "At least ten rows are required for cluster-then-predict evaluation."}

        if time_col:
            X_train, X_test, y_train, y_test = split_chronological(clean, target_col, test_size, time_col)
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                clean.drop(columns=[target_col]),
                clean[target_col],
                test_size=test_size,
                random_state=self.random_state,
            )

        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            return {"error": "No numeric columns are available for clustering."}
        X_train = X_train[numeric_cols].replace([np.inf, -np.inf], np.nan)
        X_test = X_test[numeric_cols].replace([np.inf, -np.inf], np.nan)

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        train_values = scaler.fit_transform(imputer.fit_transform(X_train))
        test_values = scaler.transform(imputer.transform(X_test))

        global_model = LinearRegression().fit(train_values, y_train)
        global_pred = global_model.predict(test_values)
        local_pred = global_pred.copy()

        effective_clusters = min(n_clusters, len(X_train))
        if effective_clusters < 2:
            return {"error": "At least two training rows are required for clustering."}
        clusterer = KMeans(n_clusters=effective_clusters, random_state=self.random_state, n_init=10)
        train_labels = clusterer.fit_predict(train_values)
        test_labels = clusterer.predict(test_values)
        cluster_results = []

        for cluster_id in range(effective_clusters):
            train_mask = train_labels == cluster_id
            test_mask = test_labels == cluster_id
            train_rows = int(train_mask.sum())
            test_rows = int(test_mask.sum())
            if train_rows < 2:
                cluster_results.append({
                    "cluster": cluster_id,
                    "train_rows": train_rows,
                    "test_rows": test_rows,
                    "fallback": "global_model",
                })
                continue
            local_model = LinearRegression().fit(train_values[train_mask], y_train.iloc[train_mask])
            if test_rows:
                local_pred[test_mask] = local_model.predict(test_values[test_mask])
            cluster_results.append({
                "cluster": cluster_id,
                "train_rows": train_rows,
                "test_rows": test_rows,
                "fallback": None,
            })

        return {
            "n_clusters": effective_clusters,
            "cluster_sizes": [int((train_labels == index).sum()) for index in range(effective_clusters)],
            "models": cluster_results,
            "global_model": _regression_metrics(y_test, global_pred),
            "cluster_then_predict": _regression_metrics(y_test, local_pred),
        }


def residual_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Return residual location, scale, error, and unexplained-variance ratio."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    residuals = actual - predicted
    total_variance = float(np.var(actual))
    return {
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals)),
        "residual_max": float(np.max(np.abs(residuals))),
        "residual_mse": float(mean_squared_error(actual, predicted)),
        "residual_mae": float(mean_absolute_error(actual, predicted)),
        "residual_variance_ratio": float(np.var(residuals) / total_variance) if total_variance > 0 else None,
        "worse_than_mean_baseline": bool(np.mean(residuals ** 2) > total_variance) if total_variance > 0 else None,
    }
