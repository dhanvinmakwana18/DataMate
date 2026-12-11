"""Optional, deterministic anomaly diagnostics for tabular data.

Detection never changes the input frame. Callers explicitly choose whether to
flag or remove rows; the default DataMate ingestion path only records metadata.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class AnomalyPrecleaner:
    """Flag multivariate outliers and estimate steady-state row groups."""

    def __init__(
        self,
        contamination: float = 0.02,
        n_clusters: int = 4,
        random_state: int = 42,
        isolation_forest_params: Optional[Dict[str, Any]] = None,
    ):
        if not 0 < contamination <= 0.5:
            raise ValueError("contamination must be in (0, 0.5].")
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1.")
        self.contamination = contamination
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.isolation_forest_params = isolation_forest_params or {}

    @staticmethod
    def _empty_result(df: pd.DataFrame) -> Dict[str, Any]:
        return {
            "anomaly_mask": pd.Series(False, index=df.index, dtype=bool),
            "anomaly_indices": [],
            "cluster_labels": [0] * len(df),
            "steady_state_indices": df.index.tolist(),
            "scores": np.zeros(len(df), dtype=float),
            "numeric_columns": [],
        }

    def detect(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Return anomaly scores and cluster labels without modifying ``df``.

        Small samples, all-missing columns, and non-finite values are handled
        explicitly. KMeans is only fitted when at least two rows and two
        clusters are available.
        """
        if df.empty:
            return self._empty_result(df)

        numeric = df.select_dtypes(include=[np.number]).copy()
        numeric = numeric.dropna(axis=1, how="all")
        if numeric.empty:
            return self._empty_result(df)

        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        # A column can become all-missing after replacing infinities.
        numeric = numeric.dropna(axis=1, how="all")
        if numeric.empty:
            return self._empty_result(df)

        X = SimpleImputer(strategy="median").fit_transform(numeric)
        X_scaled = StandardScaler().fit_transform(X)

        if len(numeric) < 2:
            result = self._empty_result(df)
            result["numeric_columns"] = numeric.columns.tolist()
            return result

        iso = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            **self.isolation_forest_params,
        )
        predictions = iso.fit_predict(X_scaled)
        scores = iso.decision_function(X_scaled)
        anomaly_mask = predictions == -1

        effective_clusters = min(self.n_clusters, len(numeric))
        if effective_clusters >= 2:
            labels = KMeans(
                n_clusters=effective_clusters,
                random_state=self.random_state,
                n_init=10,
            ).fit_predict(X_scaled)
        else:
            labels = np.zeros(len(numeric), dtype=int)

        unique, counts = np.unique(labels, return_counts=True)
        dominant_cluster = unique[np.argmax(counts)]
        steady_state = labels == dominant_cluster

        return {
            "anomaly_mask": pd.Series(anomaly_mask, index=df.index),
            "anomaly_indices": df.index[anomaly_mask].tolist(),
            "cluster_labels": labels.tolist(),
            "steady_state_indices": df.index[steady_state].tolist(),
            "scores": scores,
            "numeric_columns": numeric.columns.tolist(),
        }

    def filter(self, df: pd.DataFrame, mode: str = "flag") -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Return a flagged or filtered copy and its diagnostics.

        ``mode='flag'`` preserves every row, ``remove`` drops isolation-forest
        outliers, and ``keep_steady`` keeps only the largest estimated regime.
        """
        if mode not in {"flag", "remove", "keep_steady"}:
            raise ValueError("mode must be 'flag', 'remove', or 'keep_steady'.")

        diagnostics = self.detect(df)
        if mode == "remove":
            filtered = df.loc[~diagnostics["anomaly_mask"]].copy()
        elif mode == "keep_steady":
            filtered = df.loc[diagnostics["steady_state_indices"]].copy()
        else:
            filtered = df.copy()
            filtered["_anomaly_flag"] = diagnostics["anomaly_mask"].astype(int).to_numpy()
            filtered["_anomaly_score"] = diagnostics["scores"]
            filtered["_cluster"] = diagnostics["cluster_labels"]
        return filtered, diagnostics


def detect_regime_anomalies(df: pd.DataFrame, contamination: float = 0.02) -> Dict[str, Any]:
    """Convenience wrapper around :class:`AnomalyPrecleaner`."""
    return AnomalyPrecleaner(contamination=contamination).detect(df)
