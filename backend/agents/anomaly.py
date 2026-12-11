"""Backward-compatible anomaly agent with opt-in row removal."""
from __future__ import annotations

import pandas as pd

from backend.agents.anomaly_precleaner import AnomalyPrecleaner


class AnomalyDetector:
    def detect_outliers(self, df: pd.DataFrame) -> dict:
        """Detect multivariate outliers without changing the input data."""
        print("[Anomaly Specialist] Scanning for critical outliers...")
        diagnostics = AnomalyPrecleaner(contamination=0.01, random_state=42).detect(df)
        return {
            "anomalies_detected": len(diagnostics["anomaly_indices"]),
            "indices": diagnostics["anomaly_indices"],
            "scores": diagnostics["scores"].tolist(),
        }

    def flag_anomalies(
        self,
        df: pd.DataFrame,
        target_col: str,
        remove: bool = False,
    ) -> tuple[pd.DataFrame, dict]:
        """Flag anomalies in metadata; remove them only when explicitly requested.

        The target is excluded from anomaly fitting. By default the original
        rows and schema are preserved for the subsequent leakage-safe split.
        """
        features = df.drop(columns=[target_col], errors="ignore")
        detection = self.detect_outliers(features)
        detection["removal_applied"] = bool(remove)
        output = df.drop(index=detection["indices"], errors="ignore").copy() if remove else df.copy()
        return output, detection

    def explain_anomaly(self, detection: dict) -> str:
        count = detection.get("anomalies_detected", 0)
        if count == 0:
            return "No critical anomalies detected."
        action = "removed" if detection.get("removal_applied") else "flagged"
        return f"Detected and {action} {count} multivariate outliers for review."
