"""
Room 2 (Data Processing) - Agent 2.4 (Agent 9): Data Validator Agent
Checks a cleaned DataFrame against a schema contract:
- Required columns
- Data types (numeric, string, datetime, boolean, etc.)
- Nullability constraints (columns that must not have nulls)
- Value ranges (min/max bounds for numeric columns)
- Allowed values / categorical sets
- Minimum and maximum row count constraints

Acts as the contract gate between Room 2 (Processing) and Room 3 (Analysis).
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class DataValidatorAgent(DataMateAgent):
    """
    Room 2: Data Validator Specialist (Agent 2.4 / Agent 9 in Master Plan).
    Validates DataFrame schemas, constraints, value ranges, and row counts.
    Returns structured validation results with actionable error messages.
    """

    def __init__(
        self,
        name: str = "DataValidatorAgent",
        role: str = "Schema Contract Validator",
        room: str = "Room 2 (Processing)",
    ):
        super().__init__(name=name, role=role, room=room)

    def validate_schema(
        self,
        df: pd.DataFrame,
        schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Validate DataFrame against a schema specification.

        Schema structure:
        {
            "required_columns": ["id", "price", "category"],
            "dtypes": {"price": "float", "id": "int", "category": "object"},
            "not_null": ["id", "price"],
            "ranges": {"price": {"min": 0, "max": 1000000}},
            "allowed_values": {"status": ["active", "inactive", "pending"]},
            "min_rows": 1,
            "max_rows": 10000000
        }
        """
        errors: List[str] = []
        warnings: List[str] = []
        column_reports: Dict[str, Any] = {}

        if not isinstance(df, pd.DataFrame):
            errors.append(f"Expected pandas DataFrame input, got {type(df).__name__}")
            return {
                "valid": False,
                "status": "invalid",
                "errors": errors,
                "warnings": warnings,
                "column_reports": column_reports,
                "total_violations": len(errors),
            }

        schema = schema or {}

        # 1. Row count validation
        min_rows = schema.get("min_rows", 1)
        if len(df) < min_rows:
            errors.append(f"Row count {len(df)} is below minimum required {min_rows}.")

        max_rows = schema.get("max_rows")
        if max_rows is not None and len(df) > max_rows:
            warnings.append(f"Row count {len(df)} exceeds maximum expected {max_rows}.")

        # 2. Required columns check
        required_cols = schema.get("required_columns", [])
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            errors.append(f"Missing required column(s): {missing_cols}")

        # 3. Column-by-column checks
        not_null_cols = schema.get("not_null", [])
        expected_dtypes = schema.get("dtypes", {})
        ranges = schema.get("ranges", {})
        allowed_vals = schema.get("allowed_values", {})

        for col in df.columns:
            col_report = {
                "dtype": str(df[col].dtype),
                "null_count": int(df[col].isnull().sum()),
                "violations": [],
            }

            # Nullability check
            if col in not_null_cols:
                null_count = df[col].isnull().sum()
                if null_count > 0:
                    msg = f"Column '{col}' has {null_count} null value(s) but is marked not-null."
                    errors.append(msg)
                    col_report["violations"].append(msg)

            # Data type check
            if col in expected_dtypes:
                expected_type = expected_dtypes[col].lower()
                actual_dtype = str(df[col].dtype).lower()

                type_match = False
                if expected_type in ("int", "integer"):
                    type_match = "int" in actual_dtype
                elif expected_type in ("float", "numeric", "number"):
                    type_match = "float" in actual_dtype or "int" in actual_dtype
                elif expected_type in ("str", "string", "object"):
                    type_match = ("object" in actual_dtype or "string" in actual_dtype or "category" in actual_dtype)
                elif expected_type in ("bool", "boolean"):
                    type_match = "bool" in actual_dtype
                elif expected_type in ("datetime", "timestamp"):
                    type_match = "datetime" in actual_dtype

                if not type_match:
                    msg = f"Column '{col}' has type '{actual_dtype}', expected '{expected_type}'."
                    errors.append(msg)
                    col_report["violations"].append(msg)

            # Range checks for numeric columns
            if col in ranges and pd.api.types.is_numeric_dtype(df[col]):
                col_range = ranges[col]
                min_bound = col_range.get("min")
                max_bound = col_range.get("max")

                non_null_series = df[col].dropna()
                if min_bound is not None:
                    below_min = (non_null_series < min_bound).sum()
                    if below_min > 0:
                        msg = f"Column '{col}' has {below_min} value(s) below minimum {min_bound}."
                        errors.append(msg)
                        col_report["violations"].append(msg)

                if max_bound is not None:
                    above_max = (non_null_series > max_bound).sum()
                    if above_max > 0:
                        msg = f"Column '{col}' has {above_max} value(s) above maximum {max_bound}."
                        errors.append(msg)
                        col_report["violations"].append(msg)

            # Allowed values (categorical) check
            if col in allowed_vals:
                allowed_set = set(allowed_vals[col])
                non_null_vals = df[col].dropna()
                invalid_mask = ~non_null_vals.isin(allowed_set)
                invalid_count = invalid_mask.sum()
                if invalid_count > 0:
                    sample_invalids = non_null_vals[invalid_mask].unique()[:5].tolist()
                    msg = (
                        f"Column '{col}' contains {invalid_count} disallowed value(s). "
                        f"Samples: {sample_invalids}. Allowed: {sorted(list(allowed_set))}."
                    )
                    errors.append(msg)
                    col_report["violations"].append(msg)

            column_reports[col] = col_report

        is_valid = len(errors) == 0

        return {
            "valid": is_valid,
            "status": "valid" if is_valid else "invalid",
            "errors": errors,
            "warnings": warnings,
            "columns_analyzed": len(df.columns),
            "total_rows": len(df),
            "column_reports": column_reports,
            "total_violations": len(errors),
        }

    def execute(
        self,
        task: Any = None,
        df: Optional[pd.DataFrame] = None,
        schema: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Execute schema contract validation on the provided DataFrame.

        Args:
            df: Cleaned pandas DataFrame to validate.
            schema: Optional schema rules dictionary.
            task: Task description string.

        Returns:
            Standard DataMate execution envelope.
        """
        target_df = df if df is not None else kwargs.get("data")
        target_schema = schema if schema is not None else kwargs.get("contract")

        if target_df is None:
            raise ValueError("No DataFrame supplied to DataValidatorAgent for validation.")

        task_id = f"task_{int(time.time() * 1000)}"
        start_time = time.perf_counter()

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Validate DataFrame ({len(target_df)} rows, {len(target_df.columns)} columns)",
        )

        validation_result = self.validate_schema(target_df, target_schema)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS" if validation_result["valid"] else "FAILED"
        log.output = (
            f"Validation passed ({len(target_df)} rows, {len(target_df.columns)} columns)"
            if validation_result["valid"]
            else f"Validation failed with {len(validation_result['errors'])} error(s)"
        )
        log.latency_ms = latency_ms
        log.evaluation_score = 1.0 if validation_result["valid"] else 0.5
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": log.status,
            "output": validation_result,
            "valid": validation_result["valid"],
            "errors": validation_result["errors"],
            "warnings": validation_result["warnings"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
