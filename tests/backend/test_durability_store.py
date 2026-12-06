import os
import sys
import pytest

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.insert(0, backend_dir)

from backend.core.durability.sqlite_store import DurabilityStore

def test_workflow_pause_resume():
    store = DurabilityStore(":memory:")
    
    workflow_id = "test_wf_123"
    
    # Simulating a workflow running step by step
    # Step 1
    store.save_checkpoint(workflow_id, "step_1", {"agents": ["agent_1"]})
    
    # Step 2
    store.save_checkpoint(workflow_id, "step_2", {"agents": ["agent_1", "agent_2"]})
    
    # Step 3
    store.save_checkpoint(workflow_id, "step_3", {"agents": ["agent_1", "agent_2", "agent_3"]})
    
    # Workflow is paused midway
    store.pause_workflow(workflow_id)
    
    # Verify paused state
    chk = store.load_checkpoint(workflow_id)
    assert chk is not None
    assert chk["phase"] == "step_3"
    assert chk["status"] == "PAUSED"
    assert chk["agent_states"] == {"agents": ["agent_1", "agent_2", "agent_3"]}
    
    # Resume workflow
    resumed_chk = store.resume_workflow(workflow_id)
    assert resumed_chk is not None
    assert resumed_chk["phase"] == "step_3"
    assert resumed_chk["status"] == "RUNNING"
    
    # Continue to step 4
    store.save_checkpoint(workflow_id, "step_4", {"agents": ["agent_1", "agent_2", "agent_3", "agent_4"]})
    final_chk = store.load_checkpoint(workflow_id)
    assert final_chk["phase"] == "step_4"
    assert final_chk["status"] == "RUNNING"

def test_cleanup_old_checkpoints():
    store = DurabilityStore(":memory:")
    
    # Insert a checkpoint
    store.save_checkpoint("wf_cleanup", "step_1", {})
    
    # Manually backdate the checkpoint
    cursor = store.conn.cursor()
    cursor.execute("UPDATE workflow_checkpoints SET timestamp = datetime('now', '-10 days')")
    store.conn.commit()
    
    # Cleanup checkpoints older than 7 days
    store.cleanup_old_checkpoints(days=7)
    
    chk = store.load_checkpoint("wf_cleanup")
    assert chk is None
