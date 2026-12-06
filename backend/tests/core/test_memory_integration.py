import pytest
import time
from pathlib import Path
import os
import sys

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
sys.path.insert(0, backend_dir)

from backend.agents.datamate import DataMateAgent
from backend.core.memory import episodic_memory

def test_datamate_episodic_memory_speedup(tmp_path):
    import pandas as pd
    
    # Create mock dataset
    csv_path = tmp_path / "mock_data.csv"
    pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "target": [0, 1, 0]}).to_csv(csv_path, index=False)
    
    agent = DataMateAgent()
    agent.artifacts_dir = tmp_path
    
    # Clear memory for test
    episodic_memory.episodes = []
    
    # Run 1: Normal execution
    start_time_1 = time.time()
    res_1 = agent.analyze([str(csv_path)])
    duration_1 = time.time() - start_time_1
    
    assert "eda_summary" in res_1 or "error" not in res_1
    assert len(episodic_memory.episodes) == 1
    
    # Run 2: Cached execution
    start_time_2 = time.time()
    res_2 = agent.analyze([str(csv_path)])
    duration_2 = time.time() - start_time_2
    
    assert res_1 == res_2
    assert duration_2 < duration_1
    # Run 2 should be virtually instantaneous
    assert duration_2 < 0.1
