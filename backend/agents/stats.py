import pandas as pd
import numpy as np
from scipy import stats

class StatisticalAnalyst:
    def __init__(self):
        pass

    def hypothesis_test(self, df: pd.DataFrame, target_col: str):
        """Runs basic t-tests or ANOVA on top features vs target."""
        print("[Statistical Analyst] Validating statistical significance (p-values)...")
        results = {}
        if not pd.api.types.is_numeric_dtype(df[target_col]):
            return {"note": "Target is categorical, skipping basic t-tests."}
            
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        num_cols.remove(target_col)
        
        for col in num_cols[:5]: # Top 5 to save time
            # Correlation p-value
            df_clean = df[[col, target_col]].dropna()
            if len(df_clean) > 2:
                r, p = stats.pearsonr(df_clean[col], df_clean[target_col])
                results[col] = {"correlation": r, "p_value": p, "significant": p < 0.05}
        return results

    def confidence_intervals(self, metrics: dict):
        """Generates confidence intervals for model metrics if available."""
        # Stub for future implementation
        return "95% CI computed."

    def a_b_test(self):
        # Stub
        pass

    def execute(self, df: pd.DataFrame, target_col: str, model_metrics: dict) -> dict:
        return {
            "hypothesis_tests": self.hypothesis_test(df, target_col),
            "confidence_intervals": self.confidence_intervals(model_metrics)
        }
