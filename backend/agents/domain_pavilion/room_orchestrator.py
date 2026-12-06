"""
Domain Pavilion - Orchestrator
Coordinates Domain Agents 34 to 38 across modular domain packs:
- Sales Domain (Agents 34-36):
  * Agent 34: CustomerSegmentationAgent
  * Agent 35: RevenueForecastingAgent (built on Agent 16: ForecasterAgent)
  * Agent 36: ChurnPredictionAgent (built on Agent 12: MLTrainerAgent)
- Healthcare Domain (Agents 37-38, gated by mandatory PII/PHI de-identification check):
  * Agent 37: PatientOutcomeAgent (built on Agent 11: StatisticalAnalystAgent)
  * Agent 38: TreatmentOptimizationAgent
Supports modular registration of future domain packs via `register_domain_agent()`.
"""

from typing import Any, Dict, List, Optional
import pandas as pd

from backend.agents.base_agent import DataMateAgent
from backend.agents.domain_pavilion.customer_segmentation_agent import CustomerSegmentationAgent
from backend.agents.domain_pavilion.revenue_forecasting_agent import RevenueForecastingAgent
from backend.agents.domain_pavilion.churn_prediction_agent import ChurnPredictionAgent
from backend.agents.domain_pavilion.patient_outcome_agent import PatientOutcomeAgent
from backend.agents.domain_pavilion.treatment_optimization_agent import TreatmentOptimizationAgent


class DomainPavilion:
    """
    Domain Pavilion Orchestrator for DataMate Castle (Agents 34–38).
    Provides modular domain pack loading and execution for Sales and Healthcare verticals,
    and allows dynamic registration of future domain specialists.
    """

    def __init__(self):
        self.segmentation_agent = CustomerSegmentationAgent()
        self.revenue_agent = RevenueForecastingAgent()
        self.churn_agent = ChurnPredictionAgent()
        self.patient_outcome_agent = PatientOutcomeAgent()
        self.treatment_opt_agent = TreatmentOptimizationAgent()

        self._domain_registry: Dict[str, Dict[str, DataMateAgent]] = {
            "sales": {
                "customer_segmentation": self.segmentation_agent,
                "revenue_forecasting": self.revenue_agent,
                "churn_prediction": self.churn_agent,
            },
            "healthcare": {
                "patient_outcome_prediction": self.patient_outcome_agent,
                "treatment_optimization": self.treatment_opt_agent,
            },
        }

    def load_domain_agents(self, domain: str) -> Dict[str, DataMateAgent]:
        """Return the dictionary of specialist agents registered for `domain`."""
        key = (domain or "").strip().lower()
        if key not in self._domain_registry:
            raise ValueError(
                f"Unknown domain '{domain}'. Registered domains: {sorted(self._domain_registry.keys())}"
            )
        return dict(self._domain_registry[key])

    def register_domain_agent(
        self,
        domain: str,
        capability_key: str,
        agent: DataMateAgent,
    ) -> None:
        """Register an additional domain specialist agent into the modular pavilion registry."""
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("Domain name must be a non-empty string.")
        if not isinstance(capability_key, str) or not capability_key.strip():
            raise ValueError("capability_key must be a non-empty string.")
        if not isinstance(agent, DataMateAgent):
            raise ValueError("Registered specialist must inherit from DataMateAgent.")
        d_key = domain.strip().lower()
        if d_key not in self._domain_registry:
            self._domain_registry[d_key] = {}
        self._domain_registry[d_key][capability_key.strip()] = agent

    def execute(
        self,
        domain: str,
        df: pd.DataFrame,
        source: str = "domain_table",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute the specialist workflow for `domain` ('sales' or 'healthcare').
        """
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("DomainPavilion requires a non-empty pandas DataFrame.")

        d_key = (domain or "").strip().lower()
        if d_key not in self._domain_registry:
            raise ValueError(
                f"Unsupported domain '{domain}'. Available domains: {sorted(self._domain_registry.keys())}"
            )

        agents_executed: List[str] = []

        if d_key == "sales":
            value_col = kwargs.get("value_col")
            date_col = kwargs.get("date_col")
            revenue_col = kwargs.get("revenue_col") or value_col
            churn_col = kwargs.get("churn_col")
            customer_id_col = kwargs.get("customer_id_col")
            n_segments = kwargs.get("n_segments", 3)
            horizon = kwargs.get("horizon", 4)

            # 1. Agent 34: CustomerSegmentationAgent
            seg_res = self.segmentation_agent.execute(
                df=df,
                value_col=value_col,
                customer_id_col=customer_id_col,
                n_segments=n_segments,
                source=source,
            )
            agents_executed.append(self.segmentation_agent.name)

            # Attach computed segment assignments for per-segment revenue forecasting if needed
            segmented_df = pd.DataFrame(seg_res["output"]["customer_assignments"])

            # 2. Agent 35: RevenueForecastingAgent (when date_col and revenue_col present)
            rev_out: Optional[Dict[str, Any]] = None
            if date_col and revenue_col and date_col in segmented_df.columns and revenue_col in segmented_df.columns:
                seg_col = kwargs.get("segment_col") or "segment"
                rev_res = self.revenue_agent.execute(
                    df=segmented_df,
                    date_col=date_col,
                    revenue_col=revenue_col,
                    segment_col=seg_col if seg_col in segmented_df.columns else None,
                    horizon=horizon,
                    source=source,
                )
                rev_out = rev_res["output"]
                agents_executed.append(self.revenue_agent.name)

            # 3. Agent 36: ChurnPredictionAgent (when churn_col present and len >= 10)
            churn_out: Optional[Dict[str, Any]] = None
            if churn_col and churn_col in df.columns and len(df) >= 10:
                churn_res = self.churn_agent.execute(
                    df=df,
                    churn_col=churn_col,
                    customer_id_col=customer_id_col,
                    source=source,
                )
                churn_out = churn_res["output"]
                agents_executed.append(self.churn_agent.name)

            return {
                "status": "SUCCESS",
                "domain": "sales",
                "segmentation": seg_res["output"],
                "revenue_forecast": rev_out,
                "churn_prediction": churn_out,
                "agents_executed": agents_executed,
                "source": source,
            }

        if d_key == "healthcare":
            outcome_col = kwargs.get("outcome_col")
            treatment_col = kwargs.get("treatment_col")
            cohort_col = kwargs.get("cohort_col") or treatment_col
            deidentified_confirmed = bool(kwargs.get("deidentified_confirmed", True))
            higher_is_better = bool(kwargs.get("higher_is_better", True))

            if not outcome_col:
                raise ValueError("Healthcare domain execution requires 'outcome_col'.")

            # 1. Agent 37: PatientOutcomeAgent
            out_res = self.patient_outcome_agent.execute(
                df=df,
                outcome_col=outcome_col,
                cohort_col=cohort_col,
                deidentified_confirmed=deidentified_confirmed,
                source=source,
            )
            agents_executed.append(self.patient_outcome_agent.name)

            # 2. Agent 38: TreatmentOptimizationAgent (when treatment_col present)
            treat_out: Optional[Dict[str, Any]] = None
            if treatment_col and treatment_col in df.columns:
                treat_res = self.treatment_opt_agent.execute(
                    df=df,
                    treatment_col=treatment_col,
                    outcome_col=outcome_col,
                    higher_is_better=higher_is_better,
                    deidentified_confirmed=deidentified_confirmed,
                    source=source,
                )
                treat_out = treat_res["output"]
                agents_executed.append(self.treatment_opt_agent.name)

            return {
                "status": "SUCCESS",
                "domain": "healthcare",
                "patient_outcomes": out_res["output"],
                "treatment_optimization": treat_out,
                "agents_executed": agents_executed,
                "source": source,
            }

        # Custom registered domain pack execution
        custom_outputs: Dict[str, Any] = {}
        for cap_key, agent in self._domain_registry[d_key].items():
            res = agent.execute(df=df, source=source, **kwargs)
            custom_outputs[cap_key] = res["output"]
            agents_executed.append(agent.name)

        return {
            "status": "SUCCESS",
            "domain": d_key,
            "results": custom_outputs,
            "agents_executed": agents_executed,
            "source": source,
        }


# Alias for naming consistency
DataDomainPavilion = DomainPavilion
