"""
Domain Pavilion: Specialized Domain Agents (Agents 34 to 38)
- Sales Domain: CustomerSegmentationAgent (34), RevenueForecastingAgent (35), ChurnPredictionAgent (36)
- Healthcare Domain: PatientOutcomeAgent (37), TreatmentOptimizationAgent (38)
"""

from .customer_segmentation_agent import CustomerSegmentationAgent
from .revenue_forecasting_agent import RevenueForecastingAgent
from .churn_prediction_agent import ChurnPredictionAgent
from .patient_outcome_agent import PatientOutcomeAgent, verify_healthcare_deidentification
from .treatment_optimization_agent import TreatmentOptimizationAgent
from .room_orchestrator import DomainPavilion, DataDomainPavilion

AGENTS = [
    CustomerSegmentationAgent,
    RevenueForecastingAgent,
    ChurnPredictionAgent,
    PatientOutcomeAgent,
    TreatmentOptimizationAgent,
]

__all__ = [
    "CustomerSegmentationAgent",
    "RevenueForecastingAgent",
    "ChurnPredictionAgent",
    "PatientOutcomeAgent",
    "TreatmentOptimizationAgent",
    "verify_healthcare_deidentification",
    "DomainPavilion",
    "DataDomainPavilion",
    "AGENTS",
]
