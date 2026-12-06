import pandas as pd
import numpy as np

class EDASpecialist:
    def __init__(self):
        pass

    def generate_summary(self, df: pd.DataFrame) -> dict:
        return df.describe(include='all').to_dict()

    def correlations(self, df: pd.DataFrame) -> dict:
        num_df = df.select_dtypes(include=[np.number])
        if num_df.empty:
            return {}
        corr_matrix = num_df.corr().abs()
        # Extract top correlations
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        correlations = {}
        for col in upper.columns:
            for row in upper.index:
                val = upper.loc[row, col]
                if pd.notna(val) and val > 0.5:
                    correlations[f"{row} & {col}"] = round(val, 3)
        return correlations

    def preliminary_insights(self, df: pd.DataFrame) -> dict:
        """Runs the EDA workflow to understand the dataset structure."""
        print("[EDA Specialist] Exploring dataset patterns and correlations...")
        return {
            "summary": self.generate_summary(df),
            "top_correlations": self.correlations(df)
        }
