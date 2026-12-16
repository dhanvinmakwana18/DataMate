"""Reusable, picklable preprocessing and model-artifact primitives."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def normalize_tabular_features(X, numeric_cols=None, categorical_cols=None):
    """Apply stateless per-row normalization, including at inference time."""
    if not isinstance(X, pd.DataFrame):
        values = np.asarray(X, dtype=float).copy()
        values[np.isinf(values)] = np.nan
        return values

    if numeric_cols is not None or categorical_cols is not None:
        allowed = set(numeric_cols or []) | set(categorical_cols or [])
        expected = [c for c in X.columns if c in allowed]
        frame = X[expected].copy()
    else:
        frame = X.copy()
    for column in numeric_cols or []:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for column in categorical_cols or []:
        if column in frame:
            frame[column] = frame[column].map(lambda value: np.nan if pd.isna(value) else str(value))
    return frame


def make_tabular_preprocessor(
    X,
    numeric_transformer: Optional[Pipeline] = None,
    categorical_transformer: Optional[Pipeline] = None,
) -> Pipeline:
    """Build raw-input preprocessing that can be cloned inside every CV fold."""
    if not isinstance(X, pd.DataFrame):
        return Pipeline([
            ("normalize", FunctionTransformer(normalize_tabular_features)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(
        include=["object", "category", "string", "bool", "boolean"]
    ).columns.tolist()
    numeric_transformer = numeric_transformer or Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = categorical_transformer or Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", fill_value="__missing__")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    columns = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )
    normalizer = FunctionTransformer(
        normalize_tabular_features,
        kw_args={"numeric_cols": numeric_cols, "categorical_cols": categorical_cols},
        feature_names_out="one-to-one",
    )
    return Pipeline([("normalize", normalizer), ("columns", columns)])


class DataMateModel:
    """Persist a raw-input pipeline together with its target-label encoder."""

    def __init__(self, pipeline: Pipeline, label_encoder: Optional[object] = None):
        self.pipeline = pipeline
        self.label_encoder = label_encoder

    @property
    def named_steps(self):
        return self.pipeline.named_steps

    @property
    def classes_(self):
        return self.label_encoder.classes_ if self.label_encoder is not None else self.pipeline.classes_

    def predict(self, X):
        predictions = self.pipeline.predict(X)
        if self.label_encoder is not None:
            return self.label_encoder.inverse_transform(np.asarray(predictions, dtype=int))
        return predictions

    def predict_encoded(self, X):
        return self.pipeline.predict(X)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)
