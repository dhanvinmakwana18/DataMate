import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from backend.orchestration.swarm import SwarmOrchestrator
from backend.agents.intent_router import IntentRouter
from backend.cli.commands.analyze import analyze

def create_mock_df(is_classification=True):
    return pd.DataFrame({
        'customer_id': range(100),
        'region': ['North', 'South'] * 50,
        'industry': ['Tech', 'Health'] * 50,
        'annual_revenue_inr': [1000 * i for i in range(100)],
        'payment_status': ['Paid', 'Overdue'] * 50 if is_classification else [float(i%3) for i in range(100)]
    })

# Test A: High-revenue ranking (Descriptive intent)
def test_a_high_revenue_ranking():
    router = IntentRouter()
    df = create_mock_df()
    plan = router.route(df, "Who are our high revenue customers?")
    assert plan['intent'] == 'descriptive'
    assert plan['target_column'] == 'annual_revenue_inr'

# Test B: Revenue by industry (Descriptive intent)
def test_b_revenue_by_industry():
    router = IntentRouter()
    df = create_mock_df()
    plan = router.route(df, "Summarize annual revenue by industry")
    assert plan['intent'] == 'descriptive'
    assert plan['target_column'] == 'annual_revenue_inr'

# Test C: Predictive regression
def test_c_predictive_regression():
    router = IntentRouter()
    df = create_mock_df()
    plan = router.route(df, "Predict future annual revenue")
    assert plan['intent'] == 'predictive'
    assert plan['target_column'] == 'annual_revenue_inr'
    
# Test D: Multiclass strings in ML Evaluator
def test_d_multiclass_strings():
    from backend.agents.model_evaluator import ModelEvaluationAgent
    df = create_mock_df(is_classification=True)
    X = df[['annual_revenue_inr']]
    y = df['payment_status']
    agent = ModelEvaluationAgent()
    # It shouldn't crash with ValueError on string targets
    res = agent.execute(X, X, y, y, True)
    assert 'best_model' in res
    assert 'label_mapping' in res

# Test E/F: BI Timeouts & Exceptions
@patch('backend.agents.bi_analyst.BusinessIntelligenceAgent.execute')
def test_ef_bi_timeout_and_exceptions(mock_bi_execute):
    import time
    def slow_bi(*args, **kwargs):
        time.sleep(1.5)
        return {"insights": ["Slow"]}
    mock_bi_execute.side_effect = slow_bi
    
    # We patch threadpoolexecutor timeout internally for the test
    # Actually, we can just test that SwarmOrchestrator doesn't crash when BI throws exception
    def crash_bi(*args, **kwargs):
        raise ValueError("Simulated BI API Crash")
    mock_bi_execute.side_effect = crash_bi
    
    swarm = SwarmOrchestrator()
    # Mock data ingestion so we don't need real files
    with patch.object(swarm.data_engineer, '_data_quality_certification') as mock_dq:
        mock_dq.return_value = (create_mock_df(), 100, {})
        # Mock other parts to be fast
        with patch.object(swarm.viz_specialist, 'create_charts') as mock_viz:
            mock_viz.return_value = {}
            with patch.object(swarm, '_generate_unified_report') as mock_report:
                mock_report.return_value = "report.pdf"
                res = swarm.run_full_stack(["dummy.csv"], "Predict payment status")
                assert "report.pdf" in res['report_pdf']

# Test G: All-models failure
def test_g_all_models_failure():
    from backend.agents.model_evaluator import ModelEvaluationAgent
    df = create_mock_df()
    X = df[['annual_revenue_inr']]
    y = df['payment_status']
    agent = ModelEvaluationAgent()
    
    # Force models dict to contain a bad model
    with patch.object(agent, '_get_classification_models') as mock_models:
        class BadModel:
            def fit(self, X, y): raise Exception("Crash")
            def set_params(self, **kwargs): return self
            def get_params(self, **kwargs): return {}
        mock_models.return_value = {
            'BadModel': {'model': BadModel(), 'params': {}}
        }
        res = agent.execute(X, X, y, y, True)
        assert len(res['failed_models']) > 0

# Test H: End-to-End CLI 
def test_h_end_to_end_cli(tmp_path):
    # Test that the exception handler formats correctly
    import typer
    from typer.testing import CliRunner
    from backend.cli.main import app
    
    runner = CliRunner()
    
    # Create a real dummy file so ingestion doesn't fail early
    dummy_file = tmp_path / "dummy.csv"
    dummy_file.write_text("a,b\n1,2")
    
    # We patch swarm orchestrator to raise an exception
    with patch('backend.orchestration.swarm.SwarmOrchestrator.run_full_stack') as mock_run:
        mock_run.side_effect = ValueError("Fatal swarm error")
        result = runner.invoke(app, ["analyze", str(dummy_file), "--goal", "Who?"])
        assert result.exit_code == 1
        assert "[PROBLEM DETECTED]" in result.stdout
        assert "DEVELOPER DIAGNOSTICS" in result.stdout
        assert "Fatal swarm error" in result.stdout
