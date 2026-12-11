from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any

class ModelMetric(BaseModel):
    name: str
    cv_score: float
    test_score: Optional[float] = None
    primary_metric_name: str = "Accuracy" # can be RMSE, Silhouette, etc.

class ChartData(BaseModel):
    title: str
    path: str
    what_it_means: str = "Interpretation not provided."
    why_it_matters: str = "Business impact not provided."

class ReportContext(BaseModel):
    # Meta
    dataset_name: str = "Unknown Dataset"
    file_paths: List[str] = Field(default_factory=list)
    integration_strategy: str = "Single file analyzed."
    task_type: str = "Unknown Task"
    target_column: str = "Unknown Target"
    num_rows: int = 0
    num_columns: int = 0
    
    # Data Quality
    dq_score: float = 0.0
    missing_values: int = 0
    anomalies_removed: int = 0
    
    # Feature Engineering
    features_engineered: List[str] = Field(default_factory=list)
    leakage_risks_checked: List[str] = Field(default_factory=list)
    
    # Model Evaluation
    models_tested: List[ModelMetric] = Field(default_factory=list)
    best_model: str = "None"
    best_test_score: Optional[float] = None
    best_metric_name: str = "Score"
    important_factors: List[str] = Field(default_factory=list)
    
    # Business Intelligence
    business_problem: str = "Analyze the provided dataset."
    insights: List[str] = Field(default_factory=list)
    business_interpretation: str = "No interpretation available."
    financial_impact: str = "Not available from the supplied data."
    risks_limitations: List[str] = Field(default_factory=list)
    deployment_readiness: str = "Not Ready"
    final_recommendation: str = "Insufficient data to form a recommendation."
    next_steps: List[str] = Field(default_factory=list)
    
    # Visualizations
    charts: List[ChartData] = Field(default_factory=list)
