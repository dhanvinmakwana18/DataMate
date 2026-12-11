"""Class-imbalance diagnostics and imbalance-robust metric helpers."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, cohen_kappa_score


class ImbalanceDetector:
    """Detect severe imbalance and recommend weighting and robust metrics."""

    def __init__(self, minority_threshold: float = 0.1):
        if not 0 < minority_threshold <= 0.5:
            raise ValueError("minority_threshold must be in (0, 0.5].")
        self.minority_threshold = minority_threshold

    @staticmethod
    def _python_label(value: Any) -> Any:
        return value.item() if isinstance(value, np.generic) else value

    def analyze(self, y: pd.Series) -> Dict[str, Any]:
        counts = y.dropna().value_counts()
        total = int(counts.sum())
        if len(counts) < 2 or total == 0:
            return {
                "minority_class": None,
                "minority_fraction": 1.0 if total else 0.0,
                "is_severe": False,
                "recommended_metric": "accuracy",
                "recommended_strategy": "none",
                "class_counts": {self._python_label(k): int(v) for k, v in counts.items()},
            }

        minority_class = self._python_label(counts.idxmin())
        minority_fraction = float(counts.min() / total)
        is_severe = bool(minority_fraction < self.minority_threshold)
        return {
            "minority_class": minority_class,
            "minority_fraction": minority_fraction,
            "is_severe": is_severe,
            "recommended_metric": "pr_auc" if is_severe and len(counts) == 2 else ("f1_macro" if is_severe else "accuracy"),
            "recommended_strategy": "class_weight" if is_severe else "none",
            "class_counts": {self._python_label(k): int(v) for k, v in counts.items()},
        }

    def apply_class_weights(self, y: pd.Series) -> Optional[Dict[Any, float]]:
        """Compute inverse-frequency weights from the supplied training labels."""
        counts = y.dropna().value_counts()
        if counts.empty:
            return None
        total = int(counts.sum())
        n_classes = len(counts)
        return {
            self._python_label(label): float(total / (n_classes * count))
            for label, count in counts.items()
        }

    def resample_to_balance(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Oversample every minority class to the majority size.

        This helper is intended for training folds only; DataMate defaults to
        class weighting so validation rows are never resampled.
        """
        counts = y.value_counts()
        if len(counts) < 2:
            return X.copy(), y.copy()
        majority_count = int(counts.max())
        rng = np.random.default_rng(random_state)
        extra_indices = []
        for label, count in counts.items():
            needed = majority_count - int(count)
            if needed > 0:
                candidates = y.index[y == label].to_numpy()
                extra_indices.extend(rng.choice(candidates, size=needed, replace=True).tolist())
        if not extra_indices:
            return X.copy(), y.copy()
        X_balanced = pd.concat([X, X.loc[extra_indices]], ignore_index=True)
        y_balanced = pd.concat([y, y.loc[extra_indices]], ignore_index=True)
        return X_balanced, y_balanced


def compute_cohen_kappa(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(cohen_kappa_score(y_true, y_pred))


def compute_pr_auc(y_true: pd.Series, y_prob: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_prob))
