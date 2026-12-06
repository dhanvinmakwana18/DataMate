"""
Dedicated Unit Tests for Room 2 Agent 9: DataValidatorAgent.
Covers:
- Schema contract validation (required columns, dtypes, not_null, numeric ranges, allowed_values, min_rows)
- Invalid input handling (None DataFrame, non-DataFrame input to validate_schema, missing columns, null violations)
"""

import pandas as pd
import pytest

from backend.agents.room2_processing import AGENTS
from backend.agents.room2_processing.data_validator_agent import DataValidatorAgent


def test_data_validator_agent_schema_contract():
    """Agent 9: Passes valid DataFrames and flags schema violations accurately."""
    df = pd.DataFrame({
        "user_id": [1, 2, 3],
        "price": [15.5, 25.0, 40.0],
        "status": ["active", "inactive", "active"],
    })
    schema = {
        "required_columns": ["user_id", "price", "status"],
        "dtypes": {"user_id": "int", "price": "float", "status": "string"},
        "not_null": ["user_id", "price"],
        "ranges": {"price": {"min": 0.0, "max": 100.0}},
        "allowed_values": {"status": ["active", "inactive"]},
        "min_rows": 2,
    }

    validator = DataValidatorAgent()
    assert DataValidatorAgent in AGENTS
    valid_res = validator.execute(df=df, schema=schema)
    assert valid_res["status"] == "SUCCESS"
    assert valid_res["valid"] is True
    assert valid_res["errors"] == []

    # Introduce violations: negative price and disallowed status
    bad_df = df.copy()
    bad_df.loc[0, "price"] = -10.0
    bad_df.loc[1, "status"] = "banned"
    invalid_res = validator.execute(df=bad_df, schema=schema)
    assert invalid_res["status"] == "FAILED"
    assert invalid_res["valid"] is False
    assert len(invalid_res["errors"]) == 2


def test_data_validator_agent_invalid_inputs_and_missing_columns():
    """Agent 9: Rejects None input in execute(), non-DataFrame in validate_schema(), and missing required columns."""
    validator = DataValidatorAgent()

    with pytest.raises(ValueError, match="No DataFrame supplied"):
        validator.execute(df=None)

    non_df_report = validator.validate_schema("not_a_dataframe")  # type: ignore[arg-type]
    assert non_df_report["valid"] is False
    assert any("Expected pandas DataFrame" in e for e in non_df_report["errors"])

    df = pd.DataFrame({"only_col": [1]})
    res = validator.execute(
        df=df,
        schema={"required_columns": ["only_col", "missing_col"], "min_rows": 2},
    )
    assert res["status"] == "FAILED"
    assert res["valid"] is False
    assert any("Missing required column" in e for e in res["errors"])
    assert any("below minimum required" in e for e in res["errors"])
