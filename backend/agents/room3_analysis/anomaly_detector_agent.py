"""
Room 3 (Analysis) - Agent 3.3 (Agent 13): Anomaly Detector Agent
Specialist agent for univariate and multivariate outlier detection:
- Dual-detection architecture combining:
  1. Interquartile Range (IQR) thresholding (Q1 - 1.5*IQR, Q3 + 1.5*IQR) across numeric columns
  2. Scikit-learn Isolation Forest for multivariate anomaly detection
- Computes anomaly scores and flags outlier row indices
- Provides natural language anomaly explanations tied directly to numeric indicators

Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
Wraps and expands backend/agents/anomaly.py.
"""

import time
from backend.core.runtime_config import get_n_jobs
import logging
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from backend.agents.base_agent import DataMateAgent, ExecutionLog

logger = logging.getLogger(__name__)


class AnomalyDetectorAgent(DataMateAgent):
    """
    Room 3: Anomaly Detector Specialist (Agent 3.3 / Agent 13 in Master Plan).
    Identifies outliers using both univariate IQR bounds and multivariate Isolation Forests.
    """

    def __init__(
        self,
        name: str = "AnomalyDetectorAgent",
        role: str = "Anomaly Detection Specialist",
        room: str = "Room 3 (Analysis)",
        contamination: float = 0.02,
        iqr_multiplier: float = 1.5,
        max_rows_isolation_forest: int = 10000,
        random_state: int = 42,
    ):
        super().__init__(name=name, role=role, room=room)
        self.contamination = contamination
        self.iqr_multiplier = iqr_multiplier
        self.max_rows_isolation_forest = max_rows_isolation_forest
        self.random_state = random_state

    def detect_iqr_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Detect univariate outliers using Interquartile Range (IQR) for numeric columns.
        """
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if columns:
            num_cols = [c for c in num_cols if c in columns]

        column_outliers: Dict[str, Dict[str, Any]] = {}
        all_outlier_indices: Set[int] = set()

        for col in num_cols:
            series = df[col].dropna()
            if len(series) < 4:
                continue

            q25 = float(series.quantile(0.25))
            q75 = float(series.quantile(0.75))
            iqr = q75 - q25

            if iqr <= 0:
                continue

            lower_bound = q25 - (self.iqr_multiplier * iqr)
            upper_bound = q75 + (self.iqr_multiplier * iqr)

            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            outlier_indices = df[outlier_mask].index.tolist()

            if outlier_indices:
                column_outliers[col] = {
                    "lower_bound": round(lower_bound, 4),
                    "upper_bound": round(upper_bound, 4),
                    "outlier_count": len(outlier_indices),
                    "outlier_indices": outlier_indices[:50],  # capped for payload compactness
                }
                all_outlier_indices.update(outlier_indices)

        return {
            "columns": column_outliers,
            "total_iqr_outlier_rows": len(all_outlier_indices),
            "all_iqr_indices": sorted(list(all_outlier_indices)),
        }

    def detect_isolation_forest_anomalies(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Detect multivariate anomalies using Scikit-Learn IsolationForest.
        """
        num_df = df.select_dtypes(include=[np.number]).dropna()
        if columns:
            valid_cols = [c for c in columns if c in num_df.columns]
            if valid_cols:
                num_df = num_df[valid_cols]

        if num_df.empty or len(num_df) < 10:
            return {
                "anomalies_detected": 0,
                "anomaly_indices": [],
                "anomaly_scores": {},
            }

        # Subsample if necessary
        sample_df = num_df
        if len(num_df) > self.max_rows_isolation_forest:
            sample_df = num_df.sample(n=self.max_rows_isolation_forest, random_state=self.random_state)

        iso = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=get_n_jobs(),
        )

        preds = iso.fit_predict(sample_df)
        scores = iso.decision_function(sample_df)

        anomaly_mask = preds == -1
        anomaly_indices = sample_df.index[anomaly_mask].tolist()

        # Score mapping for anomalous rows (lower score = more anomalous)
        anomaly_scores = {
            int(idx): round(float(score), 4)
            for idx, score in zip(sample_df.index[anomaly_mask], scores[anomaly_mask])
        }

        return {
            "anomalies_detected": len(anomaly_indices),
            "anomaly_indices": anomaly_indices,
            "anomaly_scores": anomaly_scores,
        }

    def explain_anomalies(
        self,
        iqr_result: Dict[str, Any],
        iso_result: Dict[str, Any],
    ) -> List[str]:
        """
        Generate plain-text explanations tied directly to numeric evidence.
        """
        explanations: List[str] = []

        iqr_rows = iqr_result.get("total_iqr_outlier_rows", 0)
        iso_count = iso_result.get("anomalies_detected", 0)

        if iqr_rows == 0 and iso_count == 0:
            return ["No significant univariate or multivariate anomalies detected."]

        if iso_count > 0:
            explanations.append(
                f"Isolation Forest flagged {iso_count} multivariate outlier row(s) showing unexpected feature correlations."
            )

        for col, col_info in iqr_result.get("columns", {}).items():
            count = col_info["outlier_count"]
            low = col_info["lower_bound"]
            high = col_info["upper_bound"]
            explanations.append(
                f"Column '{col}' contains {count} univariate outlier value(s) outside IQR bounds [{low}, {high}]."
            )

        return explanations

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        columns: Optional[List[str]] = None,
        task: str = "Scan for univariate and multivariate outliers",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute outlier detection workflow with NeMo envelope logging.
        """
        target_df = df if df is not None else kwargs.get("data")
        if target_df is None:
            raise ValueError("No DataFrame supplied to AnomalyDetectorAgent for outlier detection.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Scan {len(target_df)} rows for anomalies",
        )

        iqr_result = self.detect_iqr_outliers(target_df, columns=columns)
        iso_result = self.detect_isolation_forest_anomalies(target_df, columns=columns)
        explanations = self.explain_anomalies(iqr_result, iso_result)

        combined_indices = sorted(list(set(iqr_result["all_iqr_indices"]).union(iso_result["anomaly_indices"])))

        output = {
            "iqr_outliers": iqr_result,
            "isolation_forest_anomalies": iso_result,
            "combined_anomaly_indices": combined_indices,
            "total_anomalies": len(combined_indices),
            "explanations": explanations,
        }

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = f"Identified {len(combined_indices)} anomalous rows ({iso_result['anomalies_detected']} multivariate, {iqr_result['total_iqr_outlier_rows']} IQR)."
        log.latency_ms = latency_ms
        log.evaluation_score = 1.0
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output,
            "total_anomalies": len(combined_indices),
            "anomaly_indices": combined_indices,
            "explanations": explanations,
            "latency_ms": round(latency_ms, 2),
            "tools_used": ["IQRThresholding", "IsolationForestMultivariate"],
            "evaluation_score": 1.0,
        }
