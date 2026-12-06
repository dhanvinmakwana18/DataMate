"""
Domain Pavilion - Agent 37: Patient Outcome Agent (Healthcare Domain)
Performs statistical outcome analysis on de-identified patient records.
Reuses Agent 11 (StatisticalAnalystAgent from backend/agents/room3_analysis/statistical_analyst_agent.py)
and enforces a mandatory PII/PHI de-identification & compliance check before processing any data.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.agents.room3_analysis.statistical_analyst_agent import StatisticalAnalystAgent

PROHIBITED_PHI_COLUMNS = {
    "patient_name",
    "full_name",
    "first_name",
    "last_name",
    "ssn",
    "social_security",
    "dob",
    "date_of_birth",
    "email",
    "phone",
    "phone_number",
    "address",
    "street_address",
    "mrn",
    "medical_record_number",
}


def verify_healthcare_deidentification(
    df: pd.DataFrame,
    deidentified_confirmed: bool = True,
) -> Dict[str, Any]:
    """
    Verify that `deidentified_confirmed` is True and no direct PII/PHI identifier columns
    appear in `df`. Raises ValueError if compliance check fails.
    """
    if not deidentified_confirmed:
        raise ValueError(
            "Healthcare compliance gate blocked execution: 'deidentified_confirmed' must be True "
            "before analyzing patient records."
        )

    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    flagged = [orig for low, orig in lower_map.items() if low in PROHIBITED_PHI_COLUMNS]
    if flagged:
        raise ValueError(
            f"Healthcare PHI compliance gate blocked execution: direct identifier column(s) "
            f"detected ({', '.join(flagged)}). Remove PHI columns before analysis."
        )

    return {
        "deidentified_confirmed": True,
        "phi_columns_detected": [],
        "compliance_status": "PASSED_DEIDENTIFIED_CHECK",
    }


class PatientOutcomeAgent(DataMateAgent):
    """
    Domain Pavilion: Patient Outcome Analysis Specialist (Agent 37 in Master Plan | Healthcare Domain).
    Analyzes de-identified patient outcome distributions, cohort recovery rates, and feature correlations.
    """

    def __init__(
        self,
        name: str = "PatientOutcomeAgent",
        role: str = "De-Identified Patient Outcome Specialist",
        room: str = "Domain Pavilion (Healthcare)",
    ):
        super().__init__(name=name, role=role, room=room)
        self._stats_agent = StatisticalAnalystAgent()

    def analyze_outcomes(
        self,
        df: pd.DataFrame,
        outcome_col: str,
        cohort_col: Optional[str] = None,
        deidentified_confirmed: bool = True,
        source: str = "patient_table",
    ) -> Dict[str, Any]:
        """
        Validate PHI compliance and compute cohort and overall patient outcome metrics.
        """
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("PatientOutcomeAgent requires a non-empty pandas DataFrame.")
        if outcome_col not in df.columns:
            raise ValueError(f"Outcome column '{outcome_col}' not found in DataFrame.")

        compliance = verify_healthcare_deidentification(
            df=df,
            deidentified_confirmed=deidentified_confirmed,
        )

        clean_df = df.dropna(subset=[outcome_col]).copy()
        if clean_df.empty:
            raise ValueError(f"Outcome column '{outcome_col}' contains only null values.")

        outcome_series = clean_df[outcome_col]
        if not pd.api.types.is_numeric_dtype(outcome_series):
            raise ValueError(
                f"Outcome column '{outcome_col}' must be numeric (e.g., 0/1 recovery indicator or clinical score)."
            )

        overall_summary = {
            "patient_count": int(len(clean_df)),
            "outcome_mean": round(float(outcome_series.mean()), 4),
            "outcome_median": round(float(outcome_series.median()), 4),
            "outcome_std": round(float(outcome_series.std()), 4) if len(clean_df) > 1 else 0.0,
            "outcome_min": round(float(outcome_series.min()), 4),
            "outcome_max": round(float(outcome_series.max()), 4),
        }

        cohort_outcomes: List[Dict[str, Any]] = []
        if cohort_col and cohort_col in clean_df.columns:
            for cohort_val, grp in clean_df.groupby(cohort_col, dropna=True):
                s = grp[outcome_col].dropna()
                if s.empty:
                    continue
                cohort_outcomes.append({
                    "cohort": str(cohort_val),
                    "patient_count": int(len(s)),
                    "outcome_mean": round(float(s.mean()), 4),
                    "outcome_median": round(float(s.median()), 4),
                    "outcome_std": round(float(s.std()), 4) if len(s) > 1 else 0.0,
                    "source": source,
                })
            cohort_outcomes.sort(key=lambda item: item["outcome_mean"], reverse=True)

        stats_res = self._stats_agent.execute(df=clean_df, target_col=outcome_col)

        return {
            "status": "valid",
            "outcome_column": outcome_col,
            "overall_outcome_summary": overall_summary,
            "cohort_outcomes": cohort_outcomes,
            "statistical_analysis": stats_res["output"],
            "compliance_check": compliance,
            "foundation_agent": self._stats_agent.name,
            "source": source,
        }

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        outcome_col: Optional[str] = None,
        cohort_col: Optional[str] = None,
        deidentified_confirmed: bool = True,
        source: str = "patient_table",
        task: str = "Analyze de-identified patient outcomes",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute de-identified patient outcome analysis with the standard DataMateAgent envelope.
        """
        target_df = df if df is not None else kwargs.get("data")
        o_col = outcome_col or kwargs.get("target_col") or kwargs.get("outcome_column")

        if not isinstance(target_df, pd.DataFrame) or target_df.empty or not o_col:
            raise ValueError(
                "PatientOutcomeAgent requires a non-empty DataFrame and 'outcome_col'."
            )

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Analyze patient outcome '{o_col}' across {len(target_df)} rows",
        )

        result = self.analyze_outcomes(
            df=target_df,
            outcome_col=o_col,
            cohort_col=cohort_col,
            deidentified_confirmed=deidentified_confirmed,
            source=source,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = (
            f"Analyzed {result['overall_outcome_summary']['patient_count']} patients; "
            f"mean={result['overall_outcome_summary']['outcome_mean']}"
        )
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": result,
            "overall_outcome_summary": result["overall_outcome_summary"],
            "cohort_outcomes": result["cohort_outcomes"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
