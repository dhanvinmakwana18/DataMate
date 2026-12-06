import pytest
from pathlib import Path
import pandas as pd
from backend.cli.commands.analyze import print_results
from backend.room2_processing.rapids_accelerator import RAPIDSAcceleratedProcessing

def test_print_results_string_model():
    """Verify print_results handles string best_model without crashing."""
    result = {
        'elapsed_time': 1.2,
        'is_descriptive': False,
        'best_model': 'XGBoost',
        'model_accuracy': 0.885,
        'bi_report': {
            'insights': ['Revenue grew by 15%.'],
            'recommendations': ['Target segment A.'],
            'roi_projection': '$50k',
            'final_conclusion': 'High confidence.'
        },
        'report_pdf': 'No PDF requested (Terminal Only)'
    }
    # Should execute without throwing AttributeError
    print_results(result, goal="Predict revenue growth")

def test_print_results_string_na():
    """Verify print_results handles string 'N/A' without crashing."""
    result = {
        'elapsed_time': 0.5,
        'is_descriptive': False,
        'best_model': 'N/A',
        'model_accuracy': 0.0,
        'bi_report': {'insights': []},
        'report_pdf': 'No PDF requested (Terminal Only)'
    }
    print_results(result, goal="Exploratory query")

def test_print_results_string_descriptive():
    """Verify print_results handles descriptive analysis where best_model is a string."""
    result = {
        'elapsed_time': 0.8,
        'is_descriptive': True,
        'best_model': 'Descriptive Analysis Only',
        'model_accuracy': 1.0,
        'bi_report': {
            'insights': ['Top 5 categories identified.'],
            'final_conclusion': 'Summary complete.'
        },
        'report_pdf': 'No PDF requested (Terminal Only)'
    }
    print_results(result, goal="Rank top categories")

def test_print_results_dict_model():
    """Verify print_results handles dictionary best_model."""
    result = {
        'elapsed_time': 2.1,
        'is_descriptive': False,
        'best_model': {'name': 'Random Forest', 'accuracy': 0.923},
        'bi_report': {
            'insights': ['Churn is correlated with usage.'],
            'final_conclusion': 'Model validated.'
        },
        'report_pdf': 'No PDF requested (Terminal Only)'
    }
    print_results(result, goal="Predict churn")

def test_print_results_missing_or_invalid():
    """Verify print_results handles None or unexpected types gracefully."""
    result = {
        'elapsed_time': 0.1,
        'is_descriptive': False,
        'best_model': None,
        'bi_report': {}
    }
    print_results(result, goal="Empty result")

def test_rapids_accelerator_honest_reporting(tmp_path):
    """Verify RAPIDS accelerator reports honest execution backend and no synthetic multipliers."""
    csv_file = tmp_path / "test_data.csv"
    df = pd.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": [10, 20, 30, 40, 50]
    })
    df.to_csv(csv_file, index=False)

    proc = RAPIDSAcceleratedProcessing()
    outcome = proc.process_large_csv(str(csv_file))

    assert outcome["status"] == "SUCCESS"
    assert "execution_backend" in outcome
    assert "gpu_accelerated" in outcome
    assert outcome["input_rows"] == 5

    metrics = outcome["execution_metrics"]
    assert "total_execution_time_ms" in metrics
    # Verify no fabricated CPU baseline exists
    assert "estimated_cpu_baseline_ms" not in metrics
    # If not on genuine GPU, speedup must honestly state CPU execution
    if not outcome["gpu_accelerated"]:
        assert "CPU execution" in metrics["speedup_multiplier"]
