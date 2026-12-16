"""Train/test split helpers with temporal and stratification safeguards."""
from __future__ import annotations

from typing import Optional

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


TIME_COLUMN_NAMES = {
    "date",
    "datetime",
    "timestamp",
    "time",
    "order_date",
    "created_at",
    "updated_at",
    "year",
    "yr",
    "month",
    "quarter",
    "period",
    "ds",
    "recorded_at",
    "event_time",
    "observation_date",
    "fiscal_year",
}

YEAR_COLUMN_NAMES = {"year", "yr", "fiscal_year"}

GROUP_COLUMN_NAMES = {
    "country",
    "country_code",
    "iso_code",
    "region",
    "state",
    "entity",
    "subject",
    "subject_id",
    "patient",
    "patient_id",
    "user_id",
    "customer_id",
    "client_id",
    "account_id",
    "company",
    "organization",
    "group",
    "group_id",
    "unit",
    "unit_number",
    "engine_id",
    "site",
    "store",
    "location_id",
}


def _parse_time_series(series: pd.Series, col_name: str = "") -> pd.Series:
    """Parse datetime or integer-year series into a sortable datetime/numeric key."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    name_lower = str(col_name).lower()
    if pd.api.types.is_numeric_dtype(series):
        non_null = series.dropna()
        if non_null.empty:
            return pd.Series(pd.NaT, index=series.index)
        is_int_like = pd.api.types.is_integer_dtype(non_null) or (non_null % 1 == 0).all()
        if name_lower in YEAR_COLUMN_NAMES and is_int_like:
            in_range = (non_null >= 1800) & (non_null <= 2100)
            if in_range.mean() >= 0.8 and non_null.nunique() > 1:
                years = series.where(series.notna()).map(
                    lambda v: f"{int(v):04d}" if pd.notna(v) and 1800 <= int(v) <= 2100 else None
                )
                return pd.to_datetime(years, format="%Y", errors="coerce")
        return pd.Series(pd.NaT, index=series.index)
    return pd.to_datetime(series, errors="coerce")


def find_time_column(df: pd.DataFrame) -> Optional[str]:
    """Return an explicit datetime or year column, without guessing from row order."""
    for column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            return column
    for column in df.columns:
        if str(column).lower() in TIME_COLUMN_NAMES:
            parsed = _parse_time_series(df[column], str(column))
            if parsed.notna().any() and parsed.dropna().nunique() > 1:
                return column
    return None


def find_group_column(df: pd.DataFrame, target_col: Optional[str] = None) -> Optional[str]:
    """Return an entity/group column when repeated observations exist per group."""
    if df is None or df.empty:
        return None
    for column in df.columns:
        if column == target_col:
            continue
        col_lower = str(column).lower()
        is_group_name = col_lower in GROUP_COLUMN_NAMES or col_lower.endswith("_id")
        if not is_group_name:
            continue
        series = df[column]
        if pd.api.types.is_float_dtype(series):
            non_null = series.dropna()
            if non_null.empty or not (non_null % 1 == 0).all():
                continue
        n_groups = int(series.dropna().nunique())
        non_null_count = int(series.notna().sum())
        if 3 <= n_groups < non_null_count and (non_null_count / n_groups) >= 1.5:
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
    has_repeated_timestamps = False
    if time_col is not None:
        if time_col not in ordered.columns:
            raise ValueError(f"Time column '{time_col}' does not exist.")
        ordered["_datamate_time"] = _parse_time_series(ordered[time_col], str(time_col))
        ordered = ordered.sort_values("_datamate_time", kind="stable")
        valid_times = ordered["_datamate_time"].dropna()
        has_repeated_timestamps = len(valid_times) > 0 and valid_times.nunique() < len(valid_times)

    n_test = max(1, int(len(ordered) * test_size))
    if n_test >= len(ordered):
        n_test = len(ordered) - 1
    boundary = len(ordered) - n_test

    if time_col is not None and has_repeated_timestamps and "_datamate_time" in ordered.columns:
        cutoff_time = ordered["_datamate_time"].iloc[boundary]
        if pd.notna(cutoff_time):
            train_mask = ordered["_datamate_time"] < cutoff_time
            test_mask = ordered["_datamate_time"] >= cutoff_time
            if not train_mask.any():
                train_mask = ordered["_datamate_time"] <= cutoff_time
                test_mask = ordered["_datamate_time"] > cutoff_time
            if train_mask.any() and test_mask.any():
                ordered_clean = ordered.drop(columns=["_datamate_time"])
                train = ordered_clean.loc[train_mask].copy()
                test = ordered_clean.loc[test_mask].copy()
                return (
                    train.drop(columns=[target_col]),
                    test.drop(columns=[target_col]),
                    train[target_col].copy(),
                    test[target_col].copy(),
                )

    ordered = ordered.drop(columns=["_datamate_time"], errors="ignore")
    train = ordered.iloc[:boundary].copy()
    test = ordered.iloc[boundary:].copy()

    return (
        train.drop(columns=[target_col]),
        test.drop(columns=[target_col]),
        train[target_col].copy(),
        test[target_col].copy(),
    )


def split_grouped(
    df: pd.DataFrame,
    target_col: str,
    group_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Split rows so all records sharing a group stay in either train or test."""
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' does not exist.")
    groups = df[group_col].fillna("__missing_group__")
    if groups.nunique() < 2:
        raise ValueError(f"Group column '{group_col}' needs at least 2 distinct groups for grouped split.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, df[target_col], groups=groups))
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()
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
