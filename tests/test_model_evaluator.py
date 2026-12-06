import os
import sys
import pandas as pd
import numpy as np

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
sys.path.insert(0, backend_dir)

from agents.feature_engineer import FeatureEngineeringAgent
from agents.model_evaluator import ModelEvaluationAgent

def test_feature_engineering_leakage():
    print("Testing Feature Engineering Leakage...")
    
    # Create dummy data
    np.random.seed(42)
    train_data = pd.DataFrame({
        'feature1': np.random.randn(100),
        'feature2': [np.nan] * 10 + list(np.random.randn(90)),
        'target': np.random.choice([0, 1], size=100)
    })
    
    test_data = pd.DataFrame({
        'feature1': np.random.randn(20),
        'feature2': [np.nan] * 5 + list(np.random.randn(15)),
        'target': np.random.choice([0, 1], size=20)
    })
    
    agent = FeatureEngineeringAgent()
    results = agent.execute(train_data, test_data, 'target')
    
    train_out = results['train_df']
    test_out = results['test_df']
    
    # Check that test_data was imputed using train_data's mean, NOT test_data's mean
    train_mean = train_data['feature2'].mean()
    test_mean = test_data['feature2'].mean()
    
    # The NaN values in test_out should equal train_mean
    imputed_vals = test_out['feature2'].head(5).values
    
    assert np.allclose(imputed_vals, train_mean), f"Leakage detected: Expected test imputation to be {train_mean}, got {imputed_vals[0]}"
    print("[PASS] Feature Engineering Leakage Test")

def test_model_evaluation_metrics():
    print("Testing Model Evaluation Metrics...")
    
    np.random.seed(42)
    X_train = pd.DataFrame(np.random.randn(100, 5))
    y_train = pd.Series(np.random.choice([0, 1], size=100))
    
    X_test = pd.DataFrame(np.random.randn(20, 5))
    y_test = pd.Series(np.random.choice([0, 1], size=20))
    
    agent = ModelEvaluationAgent()
    results = agent.execute(X_train, X_test, y_train, y_test, is_classification=True)
    
    assert 'metrics' in results, "Metrics dictionary missing"
    metrics = results['metrics']
    
    expected_keys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'cv_score_mean', 'baseline_performance', 'potentially_inflated']
    for key in expected_keys:
        assert key in metrics, f"Missing metric: {key}"
        
    print("[PASS] Model Evaluation Metrics Test")

if __name__ == "__main__":
    test_feature_engineering_leakage()
    test_model_evaluation_metrics()
