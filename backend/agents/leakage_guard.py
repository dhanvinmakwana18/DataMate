"""Train/test split helpers with temporal and stratification safeguards."""
from __future__ import annotations

from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split


TIME_COLUMN_NAMES = {
    "date",
    "datetime",
    "timestamp",
    "time",
    "order_date",
    "created_at",
    "updated_at",
}


def find_time_column(df: pd.DataFrame) -> Optional[str]:
    """Return an explicit datetime column, without guessing from row order."""
    for column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            return column
    for column in df.columns:
        if str(column).lower() in TIME_COLUMN_NAMES:
            parsed = pd.to_datetime(df[column], errors="coerce")
            if parsed.notna().any():
                return column
    return None


def split_chronological(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    time_col: Optional[str] = None,
) -> tuple:
    """Sort by time and keep the latest rows as the held-out test set."""
    if len(df) < 2:
        raise ValueError("At least two rows are required for a train/test split.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    ordered = df.copy()
    if time_col is not None:
        if time_col not in ordered.columns:
            raise ValueError(f"Time column '{time_col}' does not exist.")
        ordered["_datamate_time"] = pd.to_datetime(ordered[time_col], errors="coerce")
        ordered = ordered.sort_values("_datamate_time", kind="stable").drop(columns=["_datamate_time"])

    n_test = max(1, int(len(ordered) * test_size))
    if n_test >= len(ordered):
        n_test = len(ordered) - 1
    boundary = len(ordered) - n_test
    train = ordered.iloc[:boundary].copy()
    test = ordered.iloc[boundary:].copy()

    return (
        train.drop(columns=[target_col]),
        test.drop(columns=[target_col]),
        train[target_col].copy(),
        test[target_col].copy(),
    )


def split_random_stratified(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Use stratification only when every class can be represented safely."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    counts = y.value_counts()
    n_classes = len(counts)
    n_test = max(1, int(len(df) * test_size))
    n_train = len(df) - n_test
    can_stratify = (
        n_classes > 1
        and counts.min() >= 2
        and n_train >= n_classes
        and n_test >= n_classes
    )
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )


def assert_no_leakage(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    target_col: Optional[str] = None,
) -> None:
    """Validate disjoint, non-empty splits and target exclusion."""
    del y_train, y_test  # indices on X and y are identical by construction
    if X_train.empty or X_test.empty:
        raise ValueError("Train or test set is empty.")
    overlap = X_train.index.intersection(X_test.index)
    if len(overlap):
        raise ValueError(f"Data leakage detected: {len(overlap)} rows occur in both splits.")
    if target_col is not None and (target_col in X_train.columns or target_col in X_test.columns):
        raise ValueError(f"Target column '{target_col}' occurs in the feature matrix.")
