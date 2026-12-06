"""
Room 3 (Analysis) - Room Orchestrator
Coordinates Agents 11 to 16:
- Agent 11: StatisticalAnalystAgent (descriptive stats & hypothesis tests)
- Agent 12: MLTrainerAgent (baseline classification/regression model training)
- Agent 13: AnomalyDetectorAgent (IQR + Isolation Forest anomaly detection)
- Agent 14: BusinessInsightAgent (evidence-grounded business findings)
- Agent 15: OptimizerAgent (hyperparameter & threshold optimization recommendations)
- Agent 16: ForecasterAgent (time-series forecasting with 95% confidence intervals)
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional
import pandas as pd

from backend.agents.room3_analysis.statistical_analyst_agent import StatisticalAnalystAgent
from backend.agents.room3_analysis.ml_trainer_agent import MLTrainerAgent
from backend.agents.room3_analysis.anomaly_detector_agent import AnomalyDetectorAgent
from backend.agents.room3_analysis.business_insight_agent import BusinessInsightAgent
from backend.agents.room3_analysis.optimizer_agent import OptimizerAgent
from backend.agents.room3_analysis.forecaster_agent import ForecasterAgent


class DataAnalysisRoom:
    """
    Room 3: Analysis Department Orchestrator.
    Executes descriptive statistics, anomaly detection, optional ML training & optimization,
    optional time-series forecasting, and synthesizes grounded business insights.
    """

    def __init__(self):
        self.stats_agent = StatisticalAnalystAgent()
        self.ml_trainer = MLTrainerAgent()
        self.anomaly_detector = AnomalyDetectorAgent()
        self.insight_agent = BusinessInsightAgent()
        self.optimizer_agent = OptimizerAgent()
        self.forecaster_agent = ForecasterAgent()

    def execute(
        self,
        df: pd.DataFrame,
        target_col: Optional[str] = None,
        task_type: Optional[str] = None,
        date_col: Optional[str] = None,
        value_col: Optional[str] = None,
        forecast_horizon: int = 7,
    ) -> Dict[str, Any]:
        """
        Execute the Room 3 analytical suite on a validated DataFrame.
        """
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("DataAnalysisRoom requires a non-empty pandas DataFrame.")

        run_ml = bool(target_col and target_col in df.columns and len(df) >= 10)
        run_fc = bool(date_col and value_col and date_col in df.columns and value_col in df.columns)

        # Execute independent read-only analyses concurrently
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_stats = executor.submit(self.stats_agent.execute, df=df, target_col=target_col)
            future_anomaly = executor.submit(self.anomaly_detector.execute, df=df)
            future_ml = (
                executor.submit(self.ml_trainer.execute, df=df, target_col=target_col, task_type=task_type)
                if run_ml
                else None
            )
            future_fc = (
                executor.submit(
                    self.forecaster_agent.execute,
                    df=df,
                    date_col=date_col,
                    value_col=value_col,
                    horizon=forecast_horizon,
                )
                if run_fc
                else None
            )

            stats_res = future_stats.result()
            anomaly_res = future_anomaly.result()
            ml_res = future_ml.result() if future_ml is not None else None
            fc_res = future_fc.result() if future_fc is not None else None

        agents_executed: List[str] = [self.stats_agent.name, self.anomaly_detector.name]

        ml_output = None
        opt_output = None
        if ml_res is not None:
            agents_executed.append(self.ml_trainer.name)
            ml_output = ml_res["output"]

            opt_res = self.optimizer_agent.execute(
                metrics=ml_output["metrics"],
                task_type=ml_output["task_type"],
            )
            agents_executed.append(self.optimizer_agent.name)
            opt_output = opt_res["output"]

        forecast_output = None
        if fc_res is not None:
            agents_executed.append(self.forecaster_agent.name)
            forecast_output = fc_res["output"]

        # Grounded Business Insights (Agent 14) depends on upstream summaries
        insight_res = self.insight_agent.execute(
            stats_report=stats_res["output"],
            anomaly_report=anomaly_res["output"],
            model_metrics=ml_output,
        )
        agents_executed.append(self.insight_agent.name)

        return {
            "status": "SUCCESS",
            "statistics": stats_res["output"],
            "anomalies": anomaly_res["output"],
            "ml_model": ml_output,
            "optimization": opt_output,
            "forecast": forecast_output,
            "business_insights": insight_res["output"],
            "agents_executed": agents_executed,
        }
