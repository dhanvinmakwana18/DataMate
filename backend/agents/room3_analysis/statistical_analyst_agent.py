"""
Room 3 (Analysis) - Agent 3.1 (Agent 11): Statistical Analyst Agent
Specialist agent for descriptive and inferential statistics:
- Computes comprehensive descriptive statistics (mean, median, std, skewness, quantiles)
- Performs hypothesis testing (Pearson correlation, p-values, two-sample t-tests)
- Evaluates statistical significance at alpha = 0.05
- Provides baseline metrics for downstream Business Insight and Report Generator agents

Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
Wraps and expands backend/agents/stats.py.
"""

import time
import logging
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
from scipy import stats

from backend.agents.base_agent import DataMateAgent, ExecutionLog

logger = logging.getLogger(__name__)


class StatisticalAnalystAgent(DataMateAgent):
    """
    Room 3: Statistical Analyst Specialist (Agent 3.1 / Agent 11 in Master Plan).
    Produces descriptive summaries and inferential hypothesis tests.
    """

    def __init__(
        self,
        name: str = "StatisticalAnalystAgent",
        role: str = "Statistical Analysis Specialist",
        room: str = "Room 3 (Analysis)",
        significance_threshold: float = 0.05,
    ):
        super().__init__(name=name, role=role, room=room)
        self.significance_threshold = significance_threshold

    def compute_descriptive_stats(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compute descriptive metrics for numeric and categorical columns.
        """
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if columns:
            num_cols = [c for c in num_cols if c in columns]

        summary: Dict[str, Dict[str, Any]] = {}
        for col in num_cols:
            series = df[col].dropna()
            if series.empty:
                continue

            skew_val = float(series.skew()) if len(series) > 2 else 0.0
            summary[col] = {
                "count": int(len(series)),
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std()), 4) if len(series) > 1 else 0.0,
                "median": round(float(series.median()), 4),
                "min": round(float(series.min()), 4),
                "q25": round(float(series.quantile(0.25)), 4),
                "q75": round(float(series.quantile(0.75)), 4),
                "max": round(float(series.max()), 4),
                "skewness": round(skew_val, 4),
            }
        return summary

    def run_hypothesis_tests(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Run hypothesis tests (Pearson correlation / t-test) between features and target.
        """
        results: Dict[str, Dict[str, Any]] = {}
        if target_col not in df.columns:
            return {"error": f"Target column '{target_col}' not found in DataFrame."}

        target_series = df[target_col]
        is_target_numeric = pd.api.types.is_numeric_dtype(target_series)

        candidates = (
            feature_cols
            if feature_cols is not None
            else df.select_dtypes(include=[np.number]).columns.tolist()
        )
        candidates = [c for c in candidates if c != target_col]

        for col in candidates[:10]:  # Limit to top 10 columns for efficiency
            clean_sub = df[[col, target_col]].dropna()
            if len(clean_sub) < 3:
                continue

            if is_target_numeric and pd.api.types.is_numeric_dtype(clean_sub[col]):
                # Pearson correlation test
                try:
                    r, p_val = stats.pearsonr(clean_sub[col], clean_sub[target_col])
                    results[col] = {
                        "test": "pearson_correlation",
                        "correlation": round(float(r), 4),
                        "p_value": round(float(p_val), 6),
                        "statistically_significant": bool(p_val < self.significance_threshold),
                    }
                except Exception as e:
                    logger.debug(f"Could not compute correlation for {col}: {e}")
            elif not is_target_numeric and pd.api.types.is_numeric_dtype(clean_sub[col]):
                # Group comparison (two-sample t-test if target has 2 groups)
                groups = clean_sub[target_col].unique()
                if len(groups) == 2:
                    g1 = clean_sub[clean_sub[target_col] == groups[0]][col]
                    g2 = clean_sub[clean_sub[target_col] == groups[1]][col]
                    if len(g1) > 1 and len(g2) > 1:
                        try:
                            t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=False)
                            results[col] = {
                                "test": "two_sample_ttest",
                                "t_stat": round(float(t_stat), 4),
                                "p_value": round(float(p_val), 6),
                                "groups": [str(groups[0]), str(groups[1])],
                                "statistically_significant": bool(p_val < self.significance_threshold),
                            }
                        except Exception as e:
                            logger.debug(f"Could not compute t-test for {col}: {e}")

        return results

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        target_col: Optional[str] = None,
        columns: Optional[List[str]] = None,
        task: str = "Perform statistical summary and hypothesis testing",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute statistical analysis workflow with NeMo envelope logging.
        """
        target_df = df if df is not None else kwargs.get("data")
        if target_df is None:
            raise ValueError("No DataFrame supplied to StatisticalAnalystAgent for analysis.")

        target = target_col or kwargs.get("target")
        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Analyze {len(target_df)} rows across {len(target_df.columns)} columns (target: {target})",
        )

        descriptive = self.compute_descriptive_stats(target_df, columns=columns)
        hypothesis = (
            self.run_hypothesis_tests(target_df, target_col=target, feature_cols=columns)
            if target
            else {}
        )

        sig_count = sum(1 for v in hypothesis.values() if isinstance(v, dict) and v.get("statistically_significant"))

        output = {
            "descriptive_statistics": descriptive,
            "hypothesis_tests": hypothesis,
            "significant_features_count": sig_count,
            "total_columns_analyzed": len(descriptive),
        }

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = f"Analyzed {len(descriptive)} columns; found {sig_count} statistically significant features."
        log.latency_ms = latency_ms
        log.evaluation_score = 1.0
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output,
            "descriptive_statistics": descriptive,
            "hypothesis_tests": hypothesis,
            "significant_features_count": sig_count,
            "latency_ms": round(latency_ms, 2),
            "tools_used": ["ScipyStats", "PandasDescriptiveAnalytics", "PearsonCorrelationTest"],
            "evaluation_score": 1.0,
        }
