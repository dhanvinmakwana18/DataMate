import os
import pytest
import pandas as pd
from pathlib import Path
from backend.core.session.manager import SessionManager
from backend.core.session.registry import DatasetRegistry
from backend.core.session.cache import ComputationCache

@pytest.fixture
def temp_dataset(tmp_path):
    df = pd.DataFrame({
        'customer_id': ['C1', 'C2', 'C3', 'C4'],
        'revenue': [1000, 2000, 500, 3000],
        'region': ['West', 'East', 'West', 'North'],
        'payment_status': ['Paid', 'Overdue', 'Paid', 'Paid']
    })
    path = tmp_path / "customers.csv"
    df.to_csv(path, index=False)
    return str(path)

@pytest.fixture
def session_env(tmp_path):
    db_path = tmp_path / "test_session.db"
    manager = SessionManager(db_path=db_path)
    registry = DatasetRegistry()
    cache = ComputationCache()
    return manager, registry, cache

def test_upload_and_multiple_questions(temp_dataset, session_env):
    manager, registry, cache = session_env
    session_id = manager.start_session()
    
    # 1. Upload dataset
    ds_id, df = registry.register_dataset(temp_dataset)
    manager.set_active_dataset(ds_id)
    assert manager.get_active_dataset() == ds_id
    assert len(df) == 4
    
    # Simulate a conversation
    manager.add_message("user", "Who are our top 2 customers by revenue?")
    
    # Simulate first analysis saving a derived dataset (top 2)
    top_2 = df.sort_values('revenue', ascending=False).head(2)
    derived_id = registry.register_derived_dataset(top_2, ds_id, "Top 2 customers")
    
    res_id = manager.record_analysis(
        dataset_id=ds_id,
        question="Who are our top 2 customers by revenue?",
        objective="Find top 2 customers by revenue",
        filters={},
        columns=['customer_id', 'revenue'],
        analysis_type="descriptive",
        status="success",
        structured_metadata={"derived_dataset_id": derived_id}
    )
    
    # 2. Second question reuses active dataset and resolves context
    recent = manager.get_recent_analyses(limit=5)
    assert len(recent) == 1
    assert recent[0]["structured_metadata"]["derived_dataset_id"] == derived_id

def test_missing_source_file_produces_error(temp_dataset, session_env):
    manager, registry, cache = session_env
    ds_id, df = registry.register_dataset(temp_dataset)
    
    # Delete the source file
    os.remove(temp_dataset)
    
    # Should return None when attempting to get the dataset because it changed and cannot be reloaded
    df_missing = registry.get_dataset(ds_id)
    assert df_missing is None

def test_modified_source_invalidates_cache(temp_dataset, session_env):
    manager, registry, cache = session_env
    ds_id, df = registry.register_dataset(temp_dataset)
    
    # Cache a mock result
    meta = registry.get_metadata(ds_id)
    fingerprint1 = meta["fingerprint"]
    cache.put(fingerprint1, "analyze", {"test": "result"}, "some goal", ds_id)
    
    assert cache.get(fingerprint1, "analyze", "some goal", ds_id) is not None
    
    # Modify the source file
    df_new = pd.concat([df, pd.DataFrame([{'customer_id':'C5', 'revenue':4000}])])
    df_new.to_csv(temp_dataset, index=False)
    
    # Getting dataset should reload and update fingerprint
    df_updated = registry.get_dataset(ds_id)
    assert len(df_updated) == 5
    
    meta2 = registry.get_metadata(ds_id)
    fingerprint2 = meta2["fingerprint"]
    
    assert fingerprint1 != fingerprint2
    assert cache.get(fingerprint2, "analyze", "some goal", ds_id) is None
    
def test_switching_datasets(temp_dataset, tmp_path, session_env):
    manager, registry, cache = session_env
    session_id = manager.start_session()
    
    ds_id1, _ = registry.register_dataset(temp_dataset)
    manager.set_active_dataset(ds_id1)
    
    path2 = tmp_path / "other.csv"
    pd.DataFrame({'a':[1]}).to_csv(path2, index=False)
    
    ds_id2, _ = registry.register_dataset(str(path2))
    manager.set_active_dataset(ds_id2)
    
    assert manager.get_active_dataset() == ds_id2
