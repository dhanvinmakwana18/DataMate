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
        
        # Actually perform a basic clean for downstream agents
        df_clean = df.drop_duplicates()
        # Basic median/mode imputation
        for col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0:
                if pd.api.types.is_numeric_dtype(df_clean[col]):
                    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                else:
                    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Missing')
                    
        return {
            "df_clean": df_clean,
            "issues_detected": issues,
            "cleaning_suggestions": fixes
        }
