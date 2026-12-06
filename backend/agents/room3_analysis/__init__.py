"""
Room 3: Analysis Agents
Agents 11 to 16 for Statistics, Machine Learning, Anomaly Detection, Business Insights, Optimization, and Forecasting.
"""

from .statistical_analyst_agent import StatisticalAnalystAgent
from .ml_trainer_agent import MLTrainerAgent
from .anomaly_detector_agent import AnomalyDetectorAgent
from .business_insight_agent import BusinessInsightAgent
from .optimizer_agent import OptimizerAgent
from .forecaster_agent import ForecasterAgent
from .room_orchestrator import DataAnalysisRoom

AnalysisRoom = DataAnalysisRoom

AGENTS = [
    StatisticalAnalystAgent,
    MLTrainerAgent,
    AnomalyDetectorAgent,
    BusinessInsightAgent,
    OptimizerAgent,
    ForecasterAgent,
]

__all__ = [
    "StatisticalAnalystAgent",
    "MLTrainerAgent",
    "AnomalyDetectorAgent",
    "BusinessInsightAgent",
    "OptimizerAgent",
    "ForecasterAgent",
    "DataAnalysisRoom",
    "AnalysisRoom",
    "AGENTS",
]
