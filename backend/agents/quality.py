import pandas as pd
import numpy as np
import logging

class DataQualitySpecialist:
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def detect_issues(self, df: pd.DataFrame) -> dict:
        """Detects missing values, duplicates, and general data issues."""
        issues = {
            "missing_values": df.isnull().sum().to_dict(),
            "duplicate_rows": int(df.duplicated().sum()),
            "total_rows": len(df)
        }
        return issues

    def suggest_fixes(self, issues: dict) -> list:
        """Suggests basic cleaning steps based on issues detected."""
        suggestions = []
        if issues["duplicate_rows"] > 0:
            suggestions.append(f"Remove {issues['duplicate_rows']} duplicate rows.")
        missing = {k: v for k, v in issues["missing_values"].items() if v > 0}
        if missing:
            suggestions.append(f"Impute missing values for columns: {list(missing.keys())}")
        return suggestions

    def validate(self, df: pd.DataFrame) -> dict:
        """Runs the full validation suite."""
        print("[Quality Specialist] Validating dataset cleanliness...")
        issues = self.detect_issues(df)
        fixes = self.suggest_fixes(issues)
        
        # Duplicate removal is deterministic row filtering. Imputation is
        # deliberately deferred until after the train/test split so statistics
        # from held-out rows cannot influence training preprocessing.
        df_clean = df.drop_duplicates().copy()

        return {
            "df_clean": df_clean,
            "issues_detected": issues,
            "cleaning_suggestions": fixes,
            "missing_values": int(sum(issues["missing_values"].values())),
            "imputation_deferred_until_after_split": True,
        }
