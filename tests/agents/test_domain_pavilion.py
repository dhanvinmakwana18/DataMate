"""
Focused offline verification & integration test suite for the Domain Pavilion (Agents 34-38).
"""

import pandas as pd
import pytest

from backend.agents.domain_pavilion import (
    AGENTS,
    CustomerSegmentationAgent,
    RevenueForecastingAgent,
    ChurnPredictionAgent,
    PatientOutcomeAgent,
    TreatmentOptimizationAgent,
    DomainPavilion,
)


def _build_sales_df() -> pd.DataFrame:
    """Create a deterministic synthetic sales/customer dataset with 15 rows across 3 segments."""
    dates = pd.date_range("2026-01-01", periods=5, freq="D").strftime("%Y-%m-%d").tolist() * 3
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:02d}" for i in range(1, 16)],
            "order_date": dates,
            "segment_hint": ["Enterprise"] * 5 + ["MidMarket"] * 5 + ["SMB"] * 5,
            "revenue": [
                1000, 1100, 1200, 1300, 1400,
                400, 420, 450, 470, 500,
                80, 85, 90, 95, 100,
            ],
            "frequency": [12, 14, 15, 16, 18, 6, 7, 7, 8, 8, 1, 2, 1, 2, 2],
            "support_tickets": [0, 1, 0, 1, 0, 2, 2, 3, 2, 3, 6, 7, 8, 7, 9],
            "churned": [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1],
        }
    )


def _build_healthcare_df() -> pd.DataFrame:
    """Create a deterministic de-identified synthetic clinical dataset."""
    return pd.DataFrame(
        {
            "patient_id": [f"P{i:03d}" for i in range(1, 13)],
            "cohort": ["Age_40_60"] * 6 + ["Age_60_Plus"] * 6,
            "treatment": ["Protocol_A", "Protocol_B"] * 6,
            "baseline_severity": [4.2, 5.1, 4.0, 5.3, 4.5, 5.0, 6.1, 6.8, 6.0, 7.0, 6.2, 6.9],
            "recovery_score": [88.0, 72.0, 90.0, 74.0, 86.0, 70.0, 82.0, 65.0, 84.0, 68.0, 80.0, 66.0],
        }
    )


def test_customer_segmentation_agent():
    """Verify Agent 34 segments customers by value and behavior with traceable profiles."""
    assert AGENTS == [
        CustomerSegmentationAgent,
        RevenueForecastingAgent,
        ChurnPredictionAgent,
        PatientOutcomeAgent,
        TreatmentOptimizationAgent,
    ]

    df = _build_sales_df()
    agent = CustomerSegmentationAgent()
    res = agent.execute(
        df=df,
        value_col="revenue",
        feature_cols=["revenue", "frequency", "support_tickets"],
        customer_id_col="customer_id",
        n_segments=3,
        source="sales_q1.csv",
    )
    assert res["status"] == "SUCCESS"
    assert res["output"]["status"] == "valid"
    assert res["output"]["n_segments"] == 3
    assert res["output"]["total_customers"] == 15
    assert res["output"]["segments"][0]["segment_name"] == "High-Value"
    assert res["output"]["segments"][0]["source"] == "sales_q1.csv"

    with pytest.raises(ValueError):
        agent.execute(df=pd.DataFrame())


def test_revenue_forecasting_agent():
    """Verify Agent 35 forecasts revenue per segment using Agent 16 (ForecasterAgent)."""
    df = _build_sales_df()
    agent = RevenueForecastingAgent()
    res = agent.execute(
        df=df,
        date_col="order_date",
        revenue_col="revenue",
        segment_col="segment_hint",
        horizon=3,
        source="sales_q1.csv",
    )
    assert res["status"] == "SUCCESS"
    assert res["output"]["status"] == "valid"
    assert res["output"]["segment_count"] == 3
    assert res["output"]["foundation_agent"] == "ForecasterAgent"
    assert res["output"]["total_projected_revenue"] > 0
    assert "Enterprise" in res["output"]["segment_forecasts"]

    with pytest.raises(ValueError):
        agent.execute(df=df, date_col="missing_col", revenue_col="revenue")


def test_churn_prediction_agent():
    """Verify Agent 36 scores customer churn risk and top drivers using Agent 12 (MLTrainerAgent)."""
    df = _build_sales_df()
    agent = ChurnPredictionAgent()
    res = agent.execute(
        df=df,
        churn_col="churned",
        customer_id_col="customer_id",
        source="sales_q1.csv",
    )
    assert res["status"] == "SUCCESS"
    assert res["output"]["status"] == "valid"
    assert res["output"]["total_customers"] == 15
    assert res["output"]["foundation_agent"] == "MLTrainerAgent"
    assert len(res["output"]["top_churn_drivers"]) >= 1
    first_cust = res["output"]["customer_risk_scores"][0]
    assert 0.0 <= first_cust["risk_score"] <= 1.0
    assert len(first_cust["top_reasons"]) >= 1

    with pytest.raises(ValueError):
        agent.execute(df=df.head(4), churn_col="churned")


def test_patient_outcome_and_treatment_optimization_agents_with_phi_gate():
    """Verify Agents 37 and 38 analyze de-identified clinical data and block raw PHI columns."""
    hc_df = _build_healthcare_df()

    # 1. Agent 37: PatientOutcomeAgent happy path
    outcome_agent = PatientOutcomeAgent()
    out_res = outcome_agent.execute(
        df=hc_df,
        outcome_col="recovery_score",
        cohort_col="cohort",
        deidentified_confirmed=True,
        source="clinical_trial_deid.csv",
    )
    assert out_res["status"] == "SUCCESS"
    assert out_res["output"]["compliance_check"]["compliance_status"] == "PASSED_DEIDENTIFIED_CHECK"
    assert out_res["output"]["overall_outcome_summary"]["patient_count"] == 12
    assert len(out_res["output"]["cohort_outcomes"]) == 2

    # 2. Agent 37: Block raw PHI column (e.g., patient_name or ssn)
    phi_df = hc_df.copy()
    phi_df["patient_name"] = "Jane Doe"
    with pytest.raises(ValueError, match="PHI compliance gate"):
        outcome_agent.execute(df=phi_df, outcome_col="recovery_score")

    # 3. Agent 38: TreatmentOptimizationAgent happy path
    treat_agent = TreatmentOptimizationAgent()
    treat_res = treat_agent.execute(
        df=hc_df,
        treatment_col="treatment",
        outcome_col="recovery_score",
        higher_is_better=True,
        deidentified_confirmed=True,
        source="clinical_trial_deid.csv",
    )
    assert treat_res["status"] == "SUCCESS"
    assert treat_res["output"]["top_ranked_treatment"] == "Protocol_A"
    assert treat_res["output"]["clinical_review_required"] is True
    assert treat_res["output"]["auto_prescribe"] is False
    assert len(treat_res["output"]["pairwise_tests"]) == 1


def test_domain_pavilion_orchestrator_sales_and_healthcare():
    """Verify DomainPavilion orchestrates both Sales (34-36) and Healthcare (37-38) packs."""
    pavilion = DomainPavilion()

    sales_res = pavilion.execute(
        domain="sales",
        df=_build_sales_df(),
        value_col="revenue",
        date_col="order_date",
        revenue_col="revenue",
        segment_col="segment_hint",
        churn_col="churned",
        customer_id_col="customer_id",
        source="sales_master.csv",
    )
    assert sales_res["status"] == "SUCCESS"
    assert sales_res["agents_executed"] == [
        "CustomerSegmentationAgent",
        "RevenueForecastingAgent",
        "ChurnPredictionAgent",
    ]

    hc_res = pavilion.execute(
        domain="healthcare",
        df=_build_healthcare_df(),
        outcome_col="recovery_score",
        treatment_col="treatment",
        cohort_col="cohort",
        deidentified_confirmed=True,
        source="clinical_deid.csv",
    )
    assert hc_res["status"] == "SUCCESS"
    assert hc_res["agents_executed"] == [
        "PatientOutcomeAgent",
        "TreatmentOptimizationAgent",
    ]
