"""
Domain Pavilion - Agent 38: Treatment Optimization Agent (Healthcare Domain)
Compares treatment options against clinical outcomes on de-identified patient data.
Connects after Agent 37 (PatientOutcomeAgent), enforces the mandatory PII/PHI de-identification
gate, and performs Welch's t-test comparisons across treatment arms.
Outputs observational comparisons only (`clinical_review_required=True`, `auto_prescribe=False`).
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import stats

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.agents.domain_pavilion.patient_outcome_agent import verify_healthcare_deidentification


class TreatmentOptimizationAgent(DataMateAgent):
    """
    Domain Pavilion: Treatment Pathway Comparison Specialist (Agent 38 in Master Plan | Healthcare Domain).
    Compares treatment options against numeric outcomes with statistical significance testing
    and strict PHI de-identification checks.
    """

    def __init__(
        self,
        name: str = "TreatmentOptimizationAgent",
        role: str = "Clinical Treatment Comparison Specialist",
        room: str = "Domain Pavilion (Healthcare)",
        significance_threshold: float = 0.05,
    ):
        super().__init__(name=name, role=role, room=room)
        self.significance_threshold = significance_threshold

    def compare_treatments(
        self,
        df: pd.DataFrame,
        treatment_col: str,
        outcome_col: str,
        higher_is_better: bool = True,
        deidentified_confirmed: bool = True,
        source: str = "outcome_table",
    ) -> Dict[str, Any]:
        """
        Validate PHI compliance and compare treatment options against `outcome_col`.
        """
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("TreatmentOptimizationAgent requires a non-empty pandas DataFrame.")
        if treatment_col not in df.columns or outcome_col not in df.columns:
            raise ValueError(
                f"Required columns '{treatment_col}' and '{outcome_col}' must exist in DataFrame."
            )

        compliance = verify_healthcare_deidentification(
            df=df,
            deidentified_confirmed=deidentified_confirmed,
        )

        clean_df = df.dropna(subset=[treatment_col, outcome_col]).copy()
        if not pd.api.types.is_numeric_dtype(clean_df[outcome_col]):
            raise ValueError(f"Outcome column '{outcome_col}' must be numeric.")

        arms: Dict[str, pd.Series] = {}
        treatment_comparisons: List[Dict[str, Any]] = []

        for arm_name, grp in clean_df.groupby(treatment_col, dropna=True):
            s = grp[outcome_col].dropna().astype(float)
            if s.empty:
                continue
            key = str(arm_name)
            arms[key] = s
            n = len(s)
            mean_val = float(s.mean())
            std_val = float(s.std()) if n > 1 else 0.0
            se = (std_val / np.sqrt(n)) if n > 1 else 0.0

            treatment_comparisons.append({
                "treatment": key,
                "patient_count": int(n),
                "outcome_mean": round(mean_val, 4),
                "outcome_median": round(float(s.median()), 4),
                "outcome_std": round(std_val, 4),
                "ci_95_lower": round(float(mean_val - 1.96 * se), 4),
                "ci_95_upper": round(float(mean_val + 1.96 * se), 4),
                "source": source,
            })

        if len(treatment_comparisons) < 2:
            raise ValueError(
                "TreatmentOptimizationAgent requires at least 2 distinct treatment options to compare."
            )

        treatment_comparisons.sort(
            key=lambda item: item["outcome_mean"],
            reverse=higher_is_better,
        )
        top_treatment = treatment_comparisons[0]["treatment"]
        reference_treatment = treatment_comparisons[-1]["treatment"]
        ref_series = arms[reference_treatment]

        pairwise_tests: List[Dict[str, Any]] = []
        for comp in treatment_comparisons[:-1]:
            arm_key = comp["treatment"]
            arm_series = arms[arm_key]
            if len(arm_series) >= 2 and len(ref_series) >= 2:
                t_stat, p_val = stats.ttest_ind(arm_series, ref_series, equal_var=False)
                t_val = 0.0 if np.isnan(t_stat) else round(float(t_stat), 4)
                p_clean = 1.0 if np.isnan(p_val) else round(float(p_val), 6)
                pairwise_tests.append({
                    "treatment_a": arm_key,
                    "reference_treatment": reference_treatment,
                    "mean_difference": round(
                        float(arm_series.mean() - ref_series.mean()), 4
                    ),
                    "t_stat": t_val,
                    "p_value": p_clean,
                    "statistically_significant": bool(p_clean < self.significance_threshold),
                })

        return {
            "status": "valid",
            "treatment_column": treatment_col,
            "outcome_column": outcome_col,
            "higher_is_better": higher_is_better,
            "treatment_count": len(treatment_comparisons),
            "top_ranked_treatment": top_treatment,
            "treatment_comparisons": treatment_comparisons,
            "pairwise_tests": pairwise_tests,
            "compliance_check": compliance,
            "clinical_review_required": True,
            "auto_prescribe": False,
            "source": source,
        }

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        treatment_col: Optional[str] = None,
        outcome_col: Optional[str] = None,
        higher_is_better: bool = True,
        deidentified_confirmed: bool = True,
        source: str = "outcome_table",
        task: str = "Compare treatment options against clinical outcomes",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute treatment comparison analysis with the standard DataMateAgent envelope.
        """
        target_df = df if df is not None else kwargs.get("data")
        t_col = treatment_col or kwargs.get("treatment_column")
        o_col = outcome_col or kwargs.get("outcome_column") or kwargs.get("target_col")

        if not isinstance(target_df, pd.DataFrame) or target_df.empty or not t_col or not o_col:
            raise ValueError(
                "TreatmentOptimizationAgent requires a non-empty DataFrame, 'treatment_col', and 'outcome_col'."
            )

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Compare treatments in '{t_col}' on outcome '{o_col}' ({len(target_df)} rows)",
        )

        result = self.compare_treatments(
            df=target_df,
            treatment_col=t_col,
            outcome_col=o_col,
            higher_is_better=higher_is_better,
            deidentified_confirmed=deidentified_confirmed,
            source=source,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = (
            f"Compared {result['treatment_count']} treatments; "
            f"top_ranked='{result['top_ranked_treatment']}'"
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
            "treatment_comparisons": result["treatment_comparisons"],
            "top_ranked_treatment": result["top_ranked_treatment"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
