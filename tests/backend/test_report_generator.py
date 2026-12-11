import os
from pathlib import Path
from backend.reporting.models import ReportContext, ModelMetric, ChartData
from backend.reporting.generator import ExecutiveReportGenerator

def test_dynamic_report_large_dataset(tmp_path):
    generator = ExecutiveReportGenerator(tmp_path)
    
    context = ReportContext(
        dataset_name="Enterprise_Churn_100k",
        file_paths=["users.csv", "transactions.csv", "logs.csv"],
        integration_strategy="Inner join on user_id across 3 tables.",
        task_type="Classification",
        target_column="churn",
        num_rows=105000,
        num_columns=45,
        dq_score=98.5,
        missing_values=12,
        anomalies_removed=450,
        features_engineered=["tenure_squared", "usage_per_month"],
        leakage_risks_checked=["Temporal split used"],
        models_tested=[
            ModelMetric(name="LogisticRegression", cv_score=0.72, test_score=0.71, primary_metric_name="ROC-AUC"),
            ModelMetric(name="RandomForest", cv_score=0.88, test_score=0.87, primary_metric_name="ROC-AUC"),
        ],
        best_model="RandomForest",
        best_test_score=0.87,
        best_metric_name="ROC-AUC",
        important_factors=["tenure", "monthly_charges"],
        business_problem="Predict customer churn to target retention campaigns.",
        insights=["Customers with tenure < 6 months churn at 3x the normal rate."],
        business_interpretation="Retention campaigns should focus on the first 6 months.",
        financial_impact="Estimated ROI is $1.2M annually by reducing churn 5%.",
        risks_limitations=["Assumes historical behavior represents future behavior."],
        deployment_readiness="Ready for Production",
        final_recommendation="Deploy the model to the retention team.",
        next_steps=["A/B test campaign effectiveness."],
        charts=[
            ChartData(
                title="Churn Distribution",
                path="dummy.png", # generator uses try/except so it won't crash if missing
                what_it_means="20% of users churned in this period.",
                why_it_matters="Identifies the baseline attrition rate."
            )
        ]
    )
    
    # Generate the report
    output_path = str(tmp_path / "large_report.pdf")
    res_path = generator.generate_pdf(context, output_path)
    
    assert os.path.exists(res_path)
    
    # Check consistency (no changes should be forced)
    assert context.deployment_readiness == "Ready for Production"
    assert "Deploy the model" in context.final_recommendation
    assert context.integration_strategy == "Inner join on user_id across 3 tables."
    assert context.best_metric_name == "ROC-AUC"

def test_dynamic_report_small_dataset_overfitting(tmp_path):
    generator = ExecutiveReportGenerator(tmp_path)
    
    context = ReportContext(
        dataset_name="Micro_Test",
        file_paths=["data.csv"],
        task_type="Regression",
        target_column="sales",
        num_rows=15,
        num_columns=3,
        dq_score=100.0,
        missing_values=0,
        anomalies_removed=0,
        models_tested=[
            ModelMetric(name="RandomForestRegressor", cv_score=1.0, test_score=1.0, primary_metric_name="R2"),
        ],
        best_model="RandomForestRegressor",
        best_test_score=1.0,
        best_metric_name="R2",
        business_problem="Predict sales for 15 branches.",
        insights=["Perfect accuracy achieved."],
        financial_impact="Strong ROI potential.",
        deployment_readiness="Ready for Production",
        final_recommendation="Deploy immediately based on 100% accuracy."
    )
    
    # Generate the report
    output_path = str(tmp_path / "small_report.pdf")
    res_path = generator.generate_pdf(context, output_path)
    
    assert os.path.exists(res_path)
    
    # The consistency checker should have intervened for a regression with R2=1.0 on 15 rows
    assert context.deployment_readiness == "Not Ready (Insufficient Data)"
    assert "quantitative roi calculation cannot be established" in context.financial_impact.lower()
    assert "suspend deployment" in context.final_recommendation.lower()


def test_report_never_reselects_cv_best_model_using_test_scores():
    generator = ExecutiveReportGenerator()
    context = ReportContext(
        task_type="Classification",
        num_rows=1000,
        models_tested=[
            ModelMetric(name="SVC", cv_score=0.91, test_score=None, primary_metric_name="average_precision"),
            ModelMetric(name="LogisticRegression", cv_score=0.80, test_score=0.99, primary_metric_name="average_precision"),
        ],
        best_model="SVC",
        best_test_score=None,
        best_metric_name="average_precision",
    )

    checked = generator._run_consistency_checks(context)
    assert checked.best_model == "SVC"
    assert checked.best_test_score is None

    fallback = generator._run_consistency_checks(context.model_copy(update={"best_model": "None"}, deep=True))
    assert fallback.best_model == "SVC"
    assert fallback.best_test_score is None
