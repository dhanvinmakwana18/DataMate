"""
Domain Pavilion - Agent 36: Churn Prediction Agent (Sales Domain)
Scores each customer's risk of leaving (in [0.0, 1.0]) and identifies the top reasons/drivers.
Reuses Agent 12 (MLTrainerAgent from backend/agents/room3_analysis/ml_trainer_agent.py)
as its modeling foundation and optionally logs validated outcome metrics via Agent 24 (LearningAgent).
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.agents.room3_analysis.ml_trainer_agent import MLTrainerAgent


class ChurnPredictionAgent(DataMateAgent):
    """
    Domain Pavilion: Customer Churn Risk & Driver Specialist (Agent 36 in Master Plan | Sales Domain).
    Computes per-customer churn probabilities and top risk reasons grounded in feature importances
    and standardized customer deviations.
    """

    def __init__(
        self,
        name: str = "ChurnPredictionAgent",
        role: str = "Customer Churn Risk & Driver Specialist",
        room: str = "Domain Pavilion (Sales)",
        random_state: int = 42,
    ):
        super().__init__(name=name, role=role, room=room)
        self.random_state = random_state
        self._ml_trainer = MLTrainerAgent(random_state=self.random_state)

    def score_churn_risk(
        self,
        df: pd.DataFrame,
        churn_col: str,
        customer_id_col: Optional[str] = None,
        source: str = "customer_table",
    ) -> Dict[str, Any]:
        """
        Train baseline classifier via Agent 12 (`MLTrainerAgent`) and score each customer's churn risk
        along with top contributing reasons.
        """
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("ChurnPredictionAgent requires a non-empty pandas DataFrame.")
        if churn_col not in df.columns:
            raise ValueError(f"Churn column '{churn_col}' not found in DataFrame.")
        if len(df) < 10:
            raise ValueError("ChurnPredictionAgent requires at least 10 customer rows.")

        work_df = df.copy()
        drop_cols = [churn_col]
        if customer_id_col and customer_id_col in work_df.columns:
            drop_cols.append(customer_id_col)

        train_df = work_df.drop(columns=[c for c in drop_cols if c != churn_col], errors="ignore")
        trained = self._ml_trainer.train_baseline(
            df=train_df,
            target_col=churn_col,
            task_type="classification",
        )

        model = trained["model"]
        features_used: List[str] = trained["features_used"]
        importances: Dict[str, float] = trained["feature_importances"]
        top_drivers = list(importances.keys())[:3]

        X_full = work_df[features_used].copy()

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_full)
            risk_probs = proba[:, -1] if proba.shape[1] > 1 else proba[:, 0]
        else:
            preds = model.predict(X_full)
            risk_probs = np.clip(preds.astype(float), 0.0, 1.0)

        numeric_features = X_full.select_dtypes(include=[np.number]).columns.tolist()
        X_numeric = X_full[numeric_features].copy()
        X_numeric = X_numeric.fillna(X_numeric.median())
        col_means = X_numeric.mean()
        col_stds = X_numeric.std().replace(0, 1.0)
        z_matrix = ((X_numeric - col_means) / col_stds).abs()

        customer_scores: List[Dict[str, Any]] = []
        high_risk_count = 0

        for idx in range(len(work_df)):
            cid = (
                work_df.iloc[idx][customer_id_col]
                if (customer_id_col and customer_id_col in work_df.columns)
                else f"cust_{idx + 1}"
            )
            score = round(float(risk_probs[idx]), 4)
            if score >= 0.7:
                tier = "High"
                high_risk_count += 1
            elif score >= 0.4:
                tier = "Medium"
            else:
                tier = "Low"

            # Weight each feature's standardized deviation by model feature importance
            row_z = z_matrix.iloc[idx]
            weighted = {
                col: (
                    float(row_z[col]) * (importances.get(col, 0.01) + 0.01)
                    if col in numeric_features
                    else 0.0
                )
                for col in features_used
            }
            ranked_cols = sorted(weighted.keys(), key=lambda c: weighted[c], reverse=True)[:3]
            reasons = [
                (
                    f"{col}={round(float(X_full.iloc[idx][col]), 4)} "
                    f"(importance={round(importances.get(col, 0.0), 4)})"
                    if col in numeric_features and pd.notna(X_full.iloc[idx][col])
                    else f"{col}={X_full.iloc[idx][col]} "
                         f"(importance={round(importances.get(col, 0.0), 4)})"
                )
                for col in ranked_cols
            ]

            customer_scores.append({
                "customer_id": str(cid),
                "risk_score": score,
                "risk_tier": tier,
                "top_reasons": reasons,
                "source": source,
            })

        return {
            "status": "valid",
            "total_customers": len(customer_scores),
            "high_risk_count": high_risk_count,
            "top_churn_drivers": [
                {"feature": k, "importance": round(float(importances[k]), 4)}
                for k in top_drivers
            ],
            "baseline_model_metrics": trained["metrics"],
            "customer_risk_scores": customer_scores,
            "foundation_agent": self._ml_trainer.name,
            "source": source,
        }

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        churn_col: Optional[str] = None,
        customer_id_col: Optional[str] = None,
        source: str = "customer_table",
        task: str = "Score customer churn risk and top drivers",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute customer churn prediction with the standard DataMateAgent envelope.
        """
        target_df = df if df is not None else kwargs.get("data")
        c_col = churn_col or kwargs.get("target_col") or kwargs.get("target")

        if not isinstance(target_df, pd.DataFrame) or target_df.empty or not c_col:
            raise ValueError(
                "ChurnPredictionAgent requires a non-empty DataFrame and 'churn_col'."
            )

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Score churn risk on '{c_col}' across {len(target_df)} rows (source='{source}')",
        )

        result = self.score_churn_risk(
            df=target_df,
            churn_col=c_col,
            customer_id_col=customer_id_col,
            source=source,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = (
            f"Scored {result['total_customers']} customers; "
            f"high_risk_count={result['high_risk_count']}"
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
            "customer_risk_scores": result["customer_risk_scores"],
            "high_risk_count": result["high_risk_count"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
