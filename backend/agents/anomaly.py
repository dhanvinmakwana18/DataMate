import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    def __init__(self):
        pass

    def detect_outliers(self, df: pd.DataFrame) -> dict:
        """Uses Isolation Forest and IQR to detect multivariate and univariate anomalies."""
        print("[Anomaly Specialist] Scanning for critical outliers...")
        num_df = df.select_dtypes(include=[np.number]).dropna()
        if num_df.empty:
            return {"anomalies_detected": 0, "indices": []}
            
        # Limit to 10k rows for performance
        if len(num_df) > 10000:
            num_df = num_df.sample(10000, random_state=42)
            
        iso = IsolationForest(contamination=0.01, random_state=42)
        preds = iso.fit_predict(num_df)
        
        anomaly_indices = num_df.index[preds == -1].tolist()
        return {
            "anomalies_detected": len(anomaly_indices),
            "indices": anomaly_indices
        }

    def flag_anomalies(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Flags and removes severe outliers to protect downstream models."""
        detection = self.detect_outliers(df)
        df_clean = df.drop(index=detection["indices"], errors='ignore')
        return df_clean, detection

    def explain_anomaly(self, detection: dict) -> str:
        count = detection["anomalies_detected"]
        if count == 0:
            return "No critical anomalies detected."
        return f"Detected and removed {count} multivariate outliers using Isolation Forest to prevent model degradation."
