"""
Alias package re-exporting the Domain Pavilion (Agents 34 to 38)
so both `backend.agents.domain_pavilion` and `backend.agents.domain` work seamlessly.
"""

from backend.agents.domain_pavilion import (
    AGENTS,
    CustomerSegmentationAgent,
    RevenueForecastingAgent,
    ChurnPredictionAgent,
    PatientOutcomeAgent,
    TreatmentOptimizationAgent,
    verify_healthcare_deidentification,
    DomainPavilion,
    DataDomainPavilion,
)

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
