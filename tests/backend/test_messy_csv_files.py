"""
10 tests, one per messy CSV file type.

Each test generates a messy CSV into a temporary directory, runs the relevant
DataMate agent(s), and asserts the expected behavior.

No source code is modified. No network calls are made.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

# Ensure `backend/` is importable when pytest runs from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "data_gen"))

from backend.agents.room1_ingestion.csv_loader_agent import CSVLoaderAgent  # noqa: E402
from backend.agents.room2_processing.data_cleaner_agent import DataCleanerAgent  # noqa: E402
from backend.agents.room2_processing.data_quality_agent import DataQualityAgent  # noqa: E402
from make_messy_csvs import generate_all  # noqa: E402


@pytest.fixture
def messy_files(tmp_path: Path) -> dict[str, Path]:
    """Generate all 10 messy CSV files into a temp directory."""
    return generate_all(tmp_path)


# ---------------------------------------------------------------------------
# 1. Empty file (0 bytes) -> loader must raise ValueError
# ---------------------------------------------------------------------------
def test_empty_file_raises_value_error(messy_files: dict[str, Path]) -> None:
    loader = CSVLoaderAgent()
    with pytest.raises(ValueError, match="File is empty"):
        loader.execute(file_path=str(messy_files["empty"]))


# ---------------------------------------------------------------------------
# 2. Duplicate rows -> loader loads them, cleaner removes duplicates
# ---------------------------------------------------------------------------
def test_duplicate_rows_loaded_and_cleaned(messy_files: dict[str, Path]) -> None:
    loader = CSVLoaderAgent()
    loader_result = loader.execute(file_path=str(messy_files["duplicates"]))
    assert loader_result["status"] == "SUCCESS", loader_result
    df = loader_result["output"]
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 5  # contains duplicates

    cleaner = DataCleanerAgent()
    clean_result = cleaner.execute(df=df, rules={"drop_duplicates": True})
    assert clean_result["status"] == "SUCCESS", clean_result
    df_clean = clean_result["output"]
    assert isinstance(df_clean, pd.DataFrame)
    assert len(df_clean) == 3  # duplicates removed


# ---------------------------------------------------------------------------
# 3. Outliers -> quality agent detects outlier in numeric column
# ---------------------------------------------------------------------------
def test_outliers_detected(messy_files: dict[str, Path]) -> None:
    loader = CSVLoaderAgent()
    loader_result = loader.execute(file_path=str(messy_files["outliers"]))
    assert loader_result["status"] == "SUCCESS", loader_result
    df = loader_result["output"]
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 5

    quality = DataQualityAgent()
    q_result = quality.execute(df=df)
    assert q_result["status"] == "SUCCESS", q_result
    report = q_result["output"]
    assert "value" in report["iqr_outliers"]
    assert report["iqr_outliers"]["value"]["count"] == 1  # 1000.0 is the outlier


# ---------------------------------------------------------------------------
# 4. Whitespace -> cleaner strips leading/trailing whitespace
# ---------------------------------------------------------------------------
def test_whitespace_stripped(messy_files: dict[str, Path]) -> None:
    loader = CSVLoaderAgent()
    loader_result = loader.execute(file_path=str(messy_files["whitespace"]))
    assert loader_result["status"] == "SUCCESS", loader_result
    df = loader_result["output"]
    assert isinstance(df, pd.DataFrame)
    assert df["name"].iloc[0] == " Alice "

    cleaner = DataCleanerAgent()
    clean_result = cleaner.execute(df=df, rules={"strip_whitespace": True})
    assert clean_result["status"] == "SUCCESS", clean_result
    df_clean = clean_result["output"]
    assert isinstance(df_clean, pd.DataFrame)
    assert df_clean["name"].iloc[0] == "Alice"


# ---------------------------------------------------------------------------
# 5. Semicolon delimiter -> loader detects and parses correctly
# ---------------------------------------------------------------------------
def test_semicolon_delimiter_detected(messy_files: dict[str, Path]) -> None:
    loader = CSVLoaderAgent()
    loader_result = loader.execute(file_path=str(messy_files["semicolon"]))
    assert loader_result["status"] == "SUCCESS", loader_result
    df = loader_result["output"]
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert list(df.columns) == ["id", "name", "val"]


# ---------------------------------------------------------------------------
# 6. Shift-JIS encoding -> loader detects encoding, Japanese text readable
# ---------------------------------------------------------------------------
def test_shiftjis_encoding_detected(messy_files: dict[str, Path]) -> None:
    loader = CSVLoaderAgent()
    loader_result = loader.execute(file_path=str(messy_files["shiftjis"]))
    assert loader_result["status"] == "SUCCESS", loader_result
    df = loader_result["output"]
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert "名前" in df.columns
    assert df["名前"].iloc[0] == "田中"


# ---------------------------------------------------------------------------
# 7. ~40% missing values -> quality score drops below 60
# ---------------------------------------------------------------------------
def test_missing_40pct_low_quality_score(messy_files: dict[str, Path]) -> None:
    loader = CSVLoaderAgent()
    loader_result = loader.execute(file_path=str(messy_files["missing_40pct"]))
    assert loader_result["status"] == "SUCCESS", loader_result
    df = loader_result["output"]
    assert isinstance(df, pd.DataFrame)

    quality = DataQualityAgent()
    q_result = quality.execute(df=df)
    assert q_result["status"] == "SUCCESS", q_result
    report = q_result["output"]
    assert report["quality_score"] < 60


# ---------------------------------------------------------------------------
# 8. Single row -> loader loads exactly one row
# ---------------------------------------------------------------------------
def test_single_row_loaded(messy_files: dict[str, Path]) -> None:
    loader = CSVLoaderAgent()
    loader_result = loader.execute(file_path=str(messy_files["single_row"]))
    assert loader_result["status"] == "SUCCESS", loader_result
    df = loader_result["output"]
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert df["id"].iloc[0] == 1


# ---------------------------------------------------------------------------
# 9. Constant column -> quality agent flags it as constant_single_value
# ---------------------------------------------------------------------------
def test_constant_column_flagged(messy_files: dict[str, Path]) -> None:
    loader = CSVLoaderAgent()
    loader_result = loader.execute(file_path=str(messy_files["constant_col"]))
    assert loader_result["status"] == "SUCCESS", loader_result
    df = loader_result["output"]
    assert isinstance(df, pd.DataFrame)

    quality = DataQualityAgent()
    q_result = quality.execute(df=df)
    assert q_result["status"] == "SUCCESS", q_result
    report = q_result["output"]
    assert "constant" in report["cardinality_issues"]
    assert report["cardinality_issues"]["constant"]["issue"] == "constant_single_value"


# ---------------------------------------------------------------------------
# 10. Emoji column names -> loader loads without error
# ---------------------------------------------------------------------------
def test_emoji_column_names_loaded(messy_files: dict[str, Path]) -> None:
    loader = CSVLoaderAgent()
    loader_result = loader.execute(file_path=str(messy_files["emoji_cols"]))
    assert loader_result["status"] == "SUCCESS", loader_result
    df = loader_result["output"]
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert "😀" in df.columns
    assert "🚀" in df.columns
