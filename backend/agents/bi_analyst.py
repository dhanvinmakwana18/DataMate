import pandas as pd
from typing import Dict, Any, List
import json
from pydantic import BaseModel, Field

class BIReportSchema(BaseModel):
    insights: List[str] = Field(description="3 to 4 bullet points of deep business insights based on the data schema and ML metrics.")
    roi_projection: str = Field(description="A 1-2 sentence projection of business value and ROI (e.g., cost savings or revenue generation) if this model is deployed in production.")
    recommendations: List[str] = Field(description="3 highly actionable strategic recommendations for the executive team based on the analysis.")
    final_conclusion: str = Field(description="FINAL CONCLUSION AND RECOMMENDATIONS: A clear statement covering key findings, data quality, Best Model reasoning, risks (like data leakage or inflated metrics), business implications, and a definitive YES/NO on deployment readiness.")

class BusinessIntelligenceAgent:
    def __init__(self):
        """Initializes the BusinessIntelligenceAgent connected to NVIDIA Nemotron-3-Ultra."""
        from backend.cli.utils.dependency import get_intelligence_core
        self.llm = get_intelligence_core()

    def execute(self, df: pd.DataFrame, model_results: Dict[str, Any], goal: str = None) -> Dict[str, Any]:
        """
        Uses Nemotron-3-Ultra (via IntelligenceCore) to generate business insights and ROI.
        """
        model_name = model_results.get("name", "Unknown Model")
        metrics = model_results.get("metrics", {})
        
        accuracy = metrics.get('accuracy', model_results.get("accuracy", 0.0))
        cv_score = metrics.get('cv_score_mean', 'N/A')
        inflated = metrics.get('potentially_inflated', False)
        baseline = metrics.get('baseline_performance', {}).get('accuracy', 'N/A')
        precision = metrics.get('precision', 'N/A')
        recall = metrics.get('recall', 'N/A')
        
        # Build Schema dynamically
        schema = {
            "columns": df.columns.tolist(),
            "dtypes": {str(k): str(v) for k, v in df.dtypes.to_dict().items()},
            "rows": len(df),
            "nulls": df.isnull().sum().to_dict(),
            "categorical": df.select_dtypes('object').columns.tolist(),
            "numeric": df.select_dtypes('number').columns.tolist()
        }
        
        # Prepare context for Nemotron
        data_context = (
            f"Dataset Schema:\n{schema}\n\n"
            f"best ML Model: {model_name}\n"
            f"Validation Details:\n"
            f"- Test Set Accuracy: {accuracy * 100 if isinstance(accuracy, float) else accuracy}%\n"
            f"- Cross-Validation (CV) Score: {cv_score * 100 if isinstance(cv_score, float) else cv_score}%\n"
            f"- Precision: {precision}, Recall: {recall}\n"
            f"- Dumb Baseline Accuracy: {baseline * 100 if isinstance(baseline, float) else baseline}%\n"
            f"- Warning: Potentially Inflated/Leaked? {'YES' if inflated else 'NO'}\n"
        )
        
        system_prompt = (
            "You are an autonomous AI Data Scientist with 3-5 years of mid-level industry experience. "
            "Your job is to translate machine learning metrics into practical, realistic business insights. "
            "Explain the results in plain, simple English so non-technical managers can understand it. "
            "Provide realistic business value, ROI estimates, and straightforward recommendations based on the data. "
            "Do not use overly complex ML jargon. Be honest about whether the model is actually ready for production."
        )
        
        prompt = f"""
{data_context}

User Goal: {goal if goal else 'Identify actionable business insights from the model performance.'}

Analyze and provide insights focusing on business impact, statistical validity, and deployment readiness.
Provide the output strictly matching:
- insights: list of 3-4 bullet point strings of business insights
- roi_projection: string with 1-2 sentence projection of business value and ROI
- recommendations: list of 3 strings with strategic recommendations
- final_conclusion: string with comprehensive conclusion covering findings, risks, and deployment readiness
"""
        
        print("\n[BI Agent] Querying NVIDIA Nemotron-3-Ultra for Business Intelligence Strategy...")
        
        try:
            # Use structured_generate to enforce the schema output from Nemotron
            result = self.llm.structured_generate(
                prompt=prompt,
                system_prompt=system_prompt,
                schema=BIReportSchema
            )
            
            data = {}
            if hasattr(result, 'data') and result.data is not None:
                if hasattr(result.data, 'model_dump'):
                    data = result.data.model_dump()
                elif isinstance(result.data, dict):
                    data = result.data
                else:
                    data = dict(result.data)
            elif hasattr(result, 'content') and hasattr(result.content, 'model_dump'):
                data = result.content.model_dump()
            elif isinstance(result, dict):
                data = result.get('content', {}) or result.get('data', {})
                
            return {
                "insights": data.get("insights", ["Analysis generated successfully."]),
                "roi_projection": data.get("roi_projection", "Model shows strong ROI potential."),
                "recommendations": data.get("recommendations", ["Proceed with deployment."]),
                "final_conclusion": data.get("final_conclusion", "Insufficient evidence to make a definitive conclusion.")
            }
        except Exception as e:
            print(f"[BI Agent] Warning: Failed to query Nemotron. Falling back to rules-engine. Error: {e}")
            return {
                "insights": [f"The dataset contains {df.shape[0]} records.", f"Model accuracy is {accuracy*100:.1f}%."],
                "roi_projection": f"If deployed, this {model_name} model will drive efficiency improvements.",
                "recommendations": ["Deploy model to staging.", "Monitor for data drift.", "Evaluate feature importance."],
                "final_conclusion": f"The {model_name} model achieved {accuracy*100:.1f}%. Deployment should proceed with caution and continuous monitoring."
            }
