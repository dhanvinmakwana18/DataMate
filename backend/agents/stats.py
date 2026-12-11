"""Statistical summaries, normality checks, correlations, and explicit alerts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


class StatisticalAnalyst:
    def hypothesis_test(self, df: pd.DataFrame, target_col: str):
        """Compute Pearson correlations for numeric feature/target pairs."""
        print("[Statistical Analyst] Validating statistical significance (p-values)...")
        results = {}
        if target_col not in df or not pd.api.types.is_numeric_dtype(df[target_col]):
            return {"note": "Target is categorical, skipping basic t-tests."}

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in num_cols:
            num_cols.remove(target_col)
        for col in num_cols[:5]:
            clean = df[[col, target_col]].dropna()
            if len(clean) > 2 and clean[col].nunique() > 1 and clean[target_col].nunique() > 1:
                r, p = stats.pearsonr(clean[col], clean[target_col])
                results[col] = {
                    "correlation": float(r),
                    "p_value": float(p),
                    "significant": bool(p < 0.05),
                }
        return results

    def confidence_intervals(self, metrics: dict):
        """Report CI availability honestly until fold-level samples are supplied."""
        if not metrics:
            return {"status": "not_computed", "reason": "No fold-level metric samples supplied."}
        return {"status": "not_computed", "reason": "Confidence intervals require fold-level samples."}

    @staticmethod
    def normality_checks(df: pd.DataFrame) -> dict:
        """Run D'Agostino-Pearson normality tests where n >= 8."""
        report = {}
        for column in df.select_dtypes(include=[np.number]).columns:
            values = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(values) < 8 or values.nunique() < 2:
                report[str(column)] = {"status": "insufficient_variation_or_rows", "rows": int(len(values))}
                continue
            statistic, p_value = stats.normaltest(values)
            report[str(column)] = {
                "status": "computed",
                "rows": int(len(values)),
                "statistic": float(statistic),
                "p_value": float(p_value),
                "normal_at_0_05": bool(p_value >= 0.05),
            }
        return report

    def execute(self, df: pd.DataFrame, target_col: str, model_metrics: dict) -> dict:
        numeric = df.select_dtypes(include=[np.number])
        normality = self.normality_checks(df)
        non_normal = [
            column for column, result in normality.items()
            if result.get("status") == "computed" and not result["normal_at_0_05"]
        ]
        alerts = []
        if non_normal:
            alerts.append(f"Normality rejected at alpha=0.05 for: {', '.join(non_normal)}.")
        residuals = model_metrics.get("residuals", {}) if isinstance(model_metrics, dict) else {}
        if residuals.get("worse_than_mean_baseline"):
            alerts.append("Held-out residual error exceeds the mean-prediction baseline.")

        return {
            "descriptive_statistics": numeric.describe().to_dict() if not numeric.empty else {},
            "correlation_matrix": numeric.corr().to_dict() if numeric.shape[1] > 1 else {},
            "normality": normality,
            "hypothesis_tests": self.hypothesis_test(df, target_col),
            "confidence_intervals": self.confidence_intervals(model_metrics),
            "alerts": alerts,
        }
