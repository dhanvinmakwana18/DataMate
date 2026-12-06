"""
Domain Pavilion - Agent 34: Customer Segmentation Agent (Sales Domain)
Groups customers by behaviour and value metrics using deterministic K-Means clustering
on standardized numeric features and produces evidence-grounded segment profiles.
Connects after Room 3 (Analysis) and records segment patterns to SemanticMemory.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.core.memory import SemanticMemory


class CustomerSegmentationAgent(DataMateAgent):
    """
    Domain Pavilion: Customer Segmentation Specialist (Agent 34 in Master Plan | Sales Domain).
    Segments customers by behavioral and monetary value metrics with traceable segment profiles.
    """

    def __init__(
        self,
        name: str = "CustomerSegmentationAgent",
        role: str = "Customer Behaviour & Value Segmentation Specialist",
        room: str = "Domain Pavilion (Sales)",
        default_segments: int = 3,
        random_state: int = 42,
    ):
        super().__init__(name=name, role=role, room=room)
        self.default_segments = max(2, int(default_segments))
        self.random_state = random_state
        self._semantic_memory = SemanticMemory()

    def segment_customers(
        self,
        df: pd.DataFrame,
        value_col: Optional[str] = None,
        feature_cols: Optional[List[str]] = None,
        customer_id_col: Optional[str] = None,
        n_segments: Optional[int] = None,
        source: str = "customer_table",
    ) -> Dict[str, Any]:
        """
        Group customers into `n_segments` clusters and compute deterministic segment profiles.
        """
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("CustomerSegmentationAgent requires a non-empty pandas DataFrame.")

        k = max(2, int(n_segments or self.default_segments))
        if len(df) < k:
            raise ValueError(
                f"CustomerSegmentationAgent requires at least {k} rows to form {k} segments (got {len(df)})."
            )

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if customer_id_col and customer_id_col in num_cols and len(num_cols) > 1:
            num_cols = [c for c in num_cols if c != customer_id_col]

        selected_cols = (
            [c for c in feature_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
            if feature_cols
            else num_cols
        )
        if not selected_cols:
            raise ValueError("CustomerSegmentationAgent requires at least one numeric behavior/value column.")

        primary_val_col = (
            value_col
            if (value_col and value_col in selected_cols)
            else selected_cols[0]
        )

        work_df = df.copy()
        feature_matrix = work_df[selected_cols].copy()
        feature_matrix = feature_matrix.fillna(feature_matrix.median())

        scaler = StandardScaler()
        scaled_X = scaler.fit_transform(feature_matrix.values)

        kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
        raw_labels = kmeans.fit_predict(scaled_X)
        work_df["_raw_cluster"] = raw_labels

        # Rank clusters by mean primary_val_col descending for deterministic tier naming
        cluster_means = (
            work_df.groupby("_raw_cluster")[primary_val_col]
            .mean()
            .sort_values(ascending=False)
        )
        ranked_clusters = list(cluster_means.index)

        if k == 3:
            tier_names = ["High-Value", "Mid-Value", "Low-Value"]
        else:
            tier_names = [f"Segment_Tier_{i + 1}" for i in range(k)]

        cluster_to_name = {
            c_idx: tier_names[rank_idx] for rank_idx, c_idx in enumerate(ranked_clusters)
        }
        work_df["segment"] = work_df["_raw_cluster"].map(cluster_to_name)

        total_customers = len(work_df)
        segment_profiles: List[Dict[str, Any]] = []

        for seg_name in tier_names:
            seg_rows = work_df[work_df["segment"] == seg_name]
            count = int(len(seg_rows))
            share_pct = round((count / total_customers) * 100.0, 2) if total_customers else 0.0

            metrics_summary: Dict[str, Dict[str, float]] = {}
            for col in selected_cols:
                col_s = seg_rows[col].dropna()
                metrics_summary[col] = {
                    "mean": round(float(col_s.mean()), 4) if not col_s.empty else 0.0,
                    "median": round(float(col_s.median()), 4) if not col_s.empty else 0.0,
                }

            segment_profiles.append({
                "segment_name": seg_name,
                "customer_count": count,
                "share_pct": share_pct,
                "primary_value_mean": metrics_summary[primary_val_col]["mean"],
                "feature_profiles": metrics_summary,
                "source": source,
            })

        assignments = work_df.drop(columns=["_raw_cluster"]).to_dict(orient="records")

        self._semantic_memory.learn_pattern(
            "sales_customer_segmentation",
            {
                "n_segments": k,
                "total_customers": total_customers,
                "primary_value_column": primary_val_col,
                "source": source,
            },
        )

        return {
            "status": "valid",
            "n_segments": k,
            "total_customers": total_customers,
            "primary_value_column": primary_val_col,
            "features_used": selected_cols,
            "segments": segment_profiles,
            "customer_assignments": assignments,
            "source": source,
        }

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        value_col: Optional[str] = None,
        feature_cols: Optional[List[str]] = None,
        customer_id_col: Optional[str] = None,
        n_segments: Optional[int] = None,
        source: str = "customer_table",
        task: str = "Segment customers by behaviour and value",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute customer segmentation with the standard DataMateAgent envelope.
        """
        target_df = df if df is not None else kwargs.get("data")
        if not isinstance(target_df, pd.DataFrame) or target_df.empty:
            raise ValueError("CustomerSegmentationAgent requires a non-empty pandas DataFrame.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Segment {len(target_df)} customer rows (source='{source}')",
        )

        result = self.segment_customers(
            df=target_df,
            value_col=value_col,
            feature_cols=feature_cols,
            customer_id_col=customer_id_col,
            n_segments=n_segments,
            source=source,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = f"Segmented {result['total_customers']} customers into {result['n_segments']} tiers."
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": result,
            "segments": result["segments"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
