"""
Domain Pavilion - Agent 35: Revenue Forecasting Agent (Sales Domain)
Produces revenue forecasts per customer or market segment using Agent 16
(ForecasterAgent from backend/agents/room3_analysis/forecaster_agent.py) as the foundation.
Connects after Agent 16 and preserves full source traceability.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from typing import Any, Dict, List, Optional
import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.agents.room3_analysis.forecaster_agent import ForecasterAgent


class RevenueForecastingAgent(DataMateAgent):
    """
    Domain Pavilion: Segment Revenue Forecasting Specialist (Agent 35 in Master Plan | Sales Domain).
    Delegates per-segment time-series projection and baseline comparison to ForecasterAgent (Agent 16).
    """

    def __init__(
        self,
        name: str = "RevenueForecastingAgent",
        role: str = "Segment Revenue Forecasting Specialist",
        room: str = "Domain Pavilion (Sales)",
        default_horizon: int = 4,
    ):
        super().__init__(name=name, role=role, room=room)
        self.default_horizon = max(1, int(default_horizon))
        self._forecaster = ForecasterAgent(default_horizon=self.default_horizon)

    def forecast_by_segment(
        self,
        df: pd.DataFrame,
        date_col: str,
        revenue_col: str,
        segment_col: Optional[str] = None,
        horizon: Optional[int] = None,
        source: str = "sales_table",
    ) -> Dict[str, Any]:
        """
        Forecast revenue per segment using Agent 16 (`ForecasterAgent.forecast_series`).
        """
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("RevenueForecastingAgent requires a non-empty pandas DataFrame.")
        if date_col not in df.columns or revenue_col not in df.columns:
            raise ValueError(
                f"Required columns '{date_col}' and '{revenue_col}' must exist in DataFrame."
            )

        h = max(1, int(horizon or self.default_horizon))
        segment_forecasts: Dict[str, Dict[str, Any]] = {}
        skipped_segments: Dict[str, str] = {}

        if segment_col and segment_col in df.columns:
            grouped = df.groupby(segment_col, dropna=True)
            for seg_val, seg_df in grouped:
                seg_key = str(seg_val)
                agg_df = (
                    seg_df.groupby(date_col, as_index=False)[revenue_col]
                    .sum()
                    .sort_values(by=date_col)
                )
                if len(agg_df) < 5:
                    skipped_segments[seg_key] = (
                        f"Insufficient time points ({len(agg_df)} < 5 required by ForecasterAgent)."
                    )
                    continue

                f_res = self._forecaster.forecast_series(
                    df=agg_df,
                    date_col=date_col,
                    value_col=revenue_col,
                    horizon=h,
                )
                projected_sum = round(
                    sum(float(pt["predicted_value"]) for pt in f_res["forecast"]), 4
                )
                segment_forecasts[seg_key] = {
                    **f_res,
                    "projected_segment_revenue": projected_sum,
                    "source": source,
                }
        else:
            agg_df = (
                df.groupby(date_col, as_index=False)[revenue_col]
                .sum()
                .sort_values(by=date_col)
            )
            f_res = self._forecaster.forecast_series(
                df=agg_df,
                date_col=date_col,
                value_col=revenue_col,
                horizon=h,
            )
            projected_sum = round(
                sum(float(pt["predicted_value"]) for pt in f_res["forecast"]), 4
            )
            segment_forecasts["All_Segments"] = {
                **f_res,
                "projected_segment_revenue": projected_sum,
                "source": source,
            }

        if not segment_forecasts:
            raise ValueError(
                "No segment had at least 5 historical time points required for forecasting."
            )

        total_projected = round(
            sum(v["projected_segment_revenue"] for v in segment_forecasts.values()), 4
        )
        top_segment = max(
            segment_forecasts.items(),
            key=lambda kv: kv[1]["trend_slope"],
        )[0]

        return {
            "status": "valid",
            "horizon": h,
            "segment_count": len(segment_forecasts),
            "segment_forecasts": segment_forecasts,
            "skipped_segments": skipped_segments,
            "total_projected_revenue": total_projected,
            "top_growth_segment": top_segment,
            "foundation_agent": self._forecaster.name,
            "source": source,
        }

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        date_col: Optional[str] = None,
        revenue_col: Optional[str] = None,
        segment_col: Optional[str] = None,
        horizon: Optional[int] = None,
        source: str = "sales_table",
        task: str = "Forecast revenue by customer segment",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute per-segment revenue forecasting with the standard DataMateAgent envelope.
        """
        target_df = df if df is not None else kwargs.get("data")
        d_col = date_col or kwargs.get("date_column")
        r_col = revenue_col or kwargs.get("value_col") or kwargs.get("revenue_column")
        s_col = segment_col or kwargs.get("segment_column")

        if not isinstance(target_df, pd.DataFrame) or target_df.empty or not d_col or not r_col:
            raise ValueError(
                "RevenueForecastingAgent requires a non-empty DataFrame, 'date_col', and 'revenue_col'."
            )

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Forecast '{r_col}' by segment='{s_col or 'All_Segments'}' (source='{source}')",
        )

        result = self.forecast_by_segment(
            df=target_df,
            date_col=d_col,
            revenue_col=r_col,
            segment_col=s_col,
            horizon=horizon,
            source=source,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = (
            f"Forecasted {result['segment_count']} segment(s); "
            f"total_projected_revenue={result['total_projected_revenue']}"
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
            "segment_forecasts": result["segment_forecasts"],
            "total_projected_revenue": result["total_projected_revenue"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
