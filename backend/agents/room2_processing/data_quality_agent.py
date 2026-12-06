"""
Room 2 (Data Processing) - Agent 2.1 (Agent 6): Data Quality Agent
Wraps backend/agents/quality.py and adds:
- Interquartile Range (IQR) outlier detection for numeric columns
- Low-cardinality column detection (potential categorical candidates or constant columns)
- Missing value percentages and duplicate row counts
- Overall dataset quality score (0 to 100)

Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.agents.quality import DataQualitySpecialist


class DataQualityAgent(DataMateAgent):
    """
    Room 2: Data Quality Specialist (Agent 2.1 / Agent 6 in Master Plan).
    Performs comprehensive data health inspection, IQR outlier checks,
    cardinality analysis, and computes a standardized quality score.
    """

    def __init__(
        self,
        name: str = "DataQualityAgent",
        role: str = "Data Quality Assessor",
        room: str = "Room 2 (Processing)",
    ):
        super().__init__(name=name, role=role, room=room)
        self._specialist = DataQualitySpecialist()

    def detect_iqr_outliers(
        self, df: pd.DataFrame, multiplier: float = 1.5
    ) -> Dict[str, Dict[str, Any]]:
        """
        Detect outliers across numeric columns using the Interquartile Range (IQR) method:
        IQR = Q3 - Q1
        Lower bound = Q1 - 1.5 * IQR
        Upper bound = Q3 + 1.5 * IQR
        """
        outlier_report: Dict[str, Dict[str, Any]] = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            clean_series = df[col].dropna()
            if len(clean_series) < 4:
                continue

            q1 = float(clean_series.quantile(0.25))
            q3 = float(clean_series.quantile(0.75))
            iqr = q3 - q1

            if iqr == 0:
                continue

            lower_bound = q1 - multiplier * iqr
            upper_bound = q3 + multiplier * iqr

            outliers_mask = (clean_series < lower_bound) | (clean_series > upper_bound)
            outlier_count = int(outliers_mask.sum())

            if outlier_count > 0:
                outlier_report[col] = {
                    "count": outlier_count,
                    "percentage": round((outlier_count / len(df)) * 100, 2),
                    "q1": round(q1, 3),
                    "q3": round(q3, 3),
                    "iqr": round(iqr, 3),
                    "lower_bound": round(lower_bound, 3),
                    "upper_bound": round(upper_bound, 3),
                }

        return outlier_report

    def detect_low_cardinality(
        self, df: pd.DataFrame, threshold_unique: int = 10
    ) -> Dict[str, Dict[str, Any]]:
        """
        Detect low-cardinality and single-value constant columns.
        """
        cardinality_report: Dict[str, Dict[str, Any]] = {}

        for col in df.columns:
            n_unique = df[col].nunique(dropna=False)
            if n_unique <= 1:
                cardinality_report[col] = {
                    "unique_count": n_unique,
                    "issue": "constant_single_value",
                    "values": df[col].dropna().unique()[:3].tolist(),
                }
            elif n_unique <= threshold_unique and not pd.api.types.is_numeric_dtype(df[col]):
                cardinality_report[col] = {
                    "unique_count": n_unique,
                    "issue": "low_cardinality_categorical",
                    "values": df[col].dropna().unique().tolist(),
                }

        return cardinality_report

    def compute_quality_score(
        self,
        total_rows: int,
        total_cells: int,
        missing_count: int,
        duplicate_count: int,
        outlier_count: int,
    ) -> float:
        """
        Calculate an authoritative cleanliness score from 0.0 to 100.0:
        Penalizes missing values, duplicate rows, and excessive outliers.
        """
        if total_cells == 0 or total_rows == 0:
            return 0.0

        missing_ratio = missing_count / total_cells
        dup_ratio = duplicate_count / total_rows
        outlier_ratio = min(1.0, outlier_count / total_rows)

        penalty = (missing_ratio * 120.0) + (dup_ratio * 35.0) + (outlier_ratio * 25.0)
        score = max(0.0, min(100.0, 100.0 - penalty))
        return round(score, 1)

    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Run the complete quality diagnostics suite.
        """
        total_rows = len(df)
        total_cols = len(df.columns)
        total_cells = total_rows * total_cols

        # 1. Base issues from DataQualitySpecialist
        base_issues = self._specialist.detect_issues(df)
        cleaning_suggestions = self._specialist.suggest_fixes(base_issues)

        # 2. Missing value breakdown
        missing_by_col = {
            col: {
                "count": int(df[col].isnull().sum()),
                "percentage": round((df[col].isnull().sum() / total_rows) * 100, 2),
            }
            for col in df.columns
            if df[col].isnull().sum() > 0
        }
        total_missing = sum(item["count"] for item in missing_by_col.values())

        # 3. IQR Outliers
        iqr_outliers = self.detect_iqr_outliers(df)
        total_outliers = sum(item["count"] for item in iqr_outliers.values())

        # 4. Low cardinality
        cardinality_issues = self.detect_low_cardinality(df)

        # 5. Quality Score
        quality_score = self.compute_quality_score(
            total_rows=total_rows,
            total_cells=total_cells,
            missing_count=total_missing,
            duplicate_count=base_issues.get("duplicate_rows", 0),
            outlier_count=total_outliers,
        )

        return {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "quality_score": quality_score,
            "missing_values": missing_by_col,
            "duplicate_rows": base_issues.get("duplicate_rows", 0),
            "iqr_outliers": iqr_outliers,
            "cardinality_issues": cardinality_issues,
            "cleaning_suggestions": cleaning_suggestions,
        }

    def execute(
        self,
        task: Any = None,
        df: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Standard execution template.
        """
        target_df = df if df is not None else kwargs.get("data")
        if target_df is None:
            raise ValueError("No DataFrame supplied to DataQualityAgent.")

        task_id = f"task_{int(time.time() * 1000)}"
        start_time = time.perf_counter()

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Analyze data quality ({len(target_df)} rows, {len(target_df.columns)} cols)",
        )

        report = self.analyze(target_df)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = f"Quality assessment complete: score {report['quality_score']}/100"
        log.latency_ms = latency_ms
        log.evaluation_score = report["quality_score"] / 100.0
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": log.status,
            "output": report,
            "quality_score": report["quality_score"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
