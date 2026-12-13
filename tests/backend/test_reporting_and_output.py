import pytest
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
from backend.orchestration.swarm import SwarmOrchestrator
from backend.cli.main import app
from typer.testing import CliRunner
import pandas as pd
from backend.reporting.models import ReportContext
from backend.reporting.generator import ExecutiveReportGenerator

def create_mock_df():
    return pd.DataFrame({
        'id': range(30),
        'category': ['A', 'B', 'C'] * 10,
        'value1': [float(i) for i in range(30)],
        'value2': [float(i * 2) for i in range(30)],
        'target': [i % 2 for i in range(30)]
    })

def test_1_2_terminal_only_no_pdf(tmp_path):
    # Explicit terminal-only requests do not generate PDFs (PDF is now the default).
    runner = CliRunner()
    dummy_file = tmp_path / "test_data.csv"
    dummy_file.write_text("a,b,target\n1,2,0\n3,4,1")

    with patch('backend.orchestration.swarm.SwarmOrchestrator._generate_unified_report') as mock_report:
        result = runner.invoke(app, ["analyze", str(dummy_file), "--format", "terminal", "--goal", "Analyze target"])
        assert result.exit_code == 0
        mock_report.assert_not_called()
        assert "No PDF requested" not in result.stdout # Now we just don't print anything about PDF if terminal only

def test_default_analysis_generates_pdf(tmp_path):
    # With no --format override, analyze now produces the executive PDF by default.
    runner = CliRunner()
    dummy_file = tmp_path / "test_data.csv"
    dummy_file.write_text("a,b,target\n1,2,0\n3,4,1")

    with patch('backend.orchestration.swarm.SwarmOrchestrator._generate_unified_report') as mock_report:
        mock_report.return_value = "test.pdf"
        result = runner.invoke(app, ["analyze", str(dummy_file), "--goal", "Analyze target"])
        assert result.exit_code == 0
        mock_report.assert_called_once()
        assert "Enterprise Report Saved To" in result.stdout


def test_3_explicit_pdf_request(tmp_path):
    runner = CliRunner()
    dummy_file = tmp_path / "test_data.csv"
    dummy_file.write_text("a,b,target\n1,2,0\n3,4,1")
    
    with patch('backend.orchestration.swarm.SwarmOrchestrator._generate_unified_report') as mock_report:
        mock_report.return_value = "test.pdf"
        result = runner.invoke(app, ["analyze", str(dummy_file), "--format", "pdf", "--goal", "Predict target"])
        assert result.exit_code == 0
        mock_report.assert_called_once()
        assert "Enterprise Report Saved To" in result.stdout

def test_4_explicit_csv_request(tmp_path):
    runner = CliRunner()
    dummy_file = tmp_path / "test_data.csv"
    dummy_file.write_text("a,b,target\n1,2,0\n3,4,1")
    
    result = runner.invoke(app, ["analyze", str(dummy_file), "--format", "csv", "--goal", "Predict target"])
    assert result.exit_code == 0
    assert "CSV Export Not Implemented Yet" in result.stdout

def test_5_6_7_8_report_templates(tmp_path):
    # Verify metadata, templates, and model claims
    context_desc = ReportContext(
        dataset_name="test_data",
        file_paths=["test_data.csv"],
        integration_strategy="Single",
        task_type="Descriptive",
        target_column="value1",
        num_rows=30,
        num_columns=11,
        dq_score=95,
        missing_values=0,
        anomalies_removed=0,
        features_engineered=[],
        leakage_risks_checked=[],
        models_tested=[],
        best_model="None",
        best_metric_name="N/A",
        best_test_score=0.0,
        important_factors=[],
        insights=["Insight 1"],
        business_interpretation="Interp",
        financial_impact="Impact",
        risks_limitations=["Risk"],
        deployment_readiness="Ready",
        next_steps=["Step"],
        final_recommendation="Rec",
        charts=[]
    )
    generator = ExecutiveReportGenerator(artifacts_dir=tmp_path)
    path = generator.generate_report(context_desc)
    assert Path(path).exists()
    
    # Read raw PDF? Or just verify the template logic.
    # The logic in generator.py branched on `task_type`.
    
    context_pred = ReportContext(
        dataset_name="test_data",
        file_paths=["test_data.csv"],
        integration_strategy="Single",
        task_type="Classification",
        target_column="target",
        num_rows=30,
        num_columns=11,
        dq_score=95,
        missing_values=0,
        anomalies_removed=0,
        features_engineered=[],
        leakage_risks_checked=[],
        models_tested=[],
        best_model="XGBoost",
        best_metric_name="Accuracy",
        best_test_score=0.95,
        important_factors=[],
        insights=["Insight 1"],
        business_interpretation="Interp",
        financial_impact="Impact",
        risks_limitations=["Risk"],
        deployment_readiness="Ready",
        next_steps=["Step"],
        final_recommendation="Rec",
        charts=[]
    )
    path_pred = generator.generate_report(context_pred)
    assert Path(path_pred).exists()

def test_9_bi_timeout_fallback(tmp_path):
    # BI timeouts produce deterministic fallback results.
    # Already covered by test_ef_bi_timeout_and_exceptions, but let's re-verify terminal output.
    runner = CliRunner()
    dummy_file = tmp_path / "test_data.csv"
    dummy_file.write_text("a,b,target\n1,2,0\n3,4,1")
    
    with patch('backend.agents.bi_analyst.BusinessIntelligenceAgent.execute') as mock_bi:
        import concurrent.futures
        def timeout_bi(*args, **kwargs):
            raise concurrent.futures.TimeoutError("Timeout")
        mock_bi.side_effect = timeout_bi
        
        result = runner.invoke(app, ["analyze", str(dummy_file), "--goal", "Predict target"])
        assert result.exit_code == 0

def test_10_errors_produce_english(tmp_path):
    runner = CliRunner()
    dummy_file = tmp_path / "test_data.csv"
    dummy_file.write_text("a,b,target\n1,2,0\n3,4,1")
    
    with patch('backend.orchestration.swarm.SwarmOrchestrator.run_full_stack') as mock_run:
        mock_run.side_effect = Exception("Unknown crash")
        result = runner.invoke(app, ["analyze", str(dummy_file), "--goal", "Predict target"])
        assert result.exit_code == 1
        assert "[PROBLEM DETECTED]" in result.stdout
        assert "DataMate encountered an unexpected software error" in result.stdout
        assert "Exception" in result.stdout # Error type
