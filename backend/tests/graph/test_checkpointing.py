import pytest
import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from unittest.mock import Mock, MagicMock
from core.graph.executor import ExecutionGraph
from core.durability.contracts import Checkpoint, WorkflowStatus, DurableStore
from core.graph.contracts import FailurePolicy, GraphNode, NodeResult, GraphState
from pydantic import BaseModel
from typing import Any

class DummyState(GraphState):
    val: str = ""

def test_superstep_completes_atomically():
    """All nodes in superstep complete before checkpoint"""
    store = Mock(spec=DurableStore)
    executor = ExecutionGraph(max_workers=2, store=store, workflow_id="test-1")
    
    node_a = Mock(spec=GraphNode)
    node_a.name = "A"
    node_a.execute.return_value = NodeResult(state_updates={"val": "a"})
    
    node_b = Mock(spec=GraphNode)
    node_b.name = "B"
    node_b.execute.return_value = NodeResult(state_updates={"val": "b"})
    
    node_c = Mock(spec=GraphNode)
    node_c.name = "C"
    node_c.execute.return_value = NodeResult(state_updates={"val": "c"})
    
    executor.add_node(node_a)
    executor.add_node(node_b)
    executor.add_node(node_c)
    
    # Dependencies: B and C depend on A
    executor.add_dependency("B", ["A"])
    executor.add_dependency("C", ["A"])
    
    executor.set_entry_point("A")
    executor.add_conditional_edge("A", lambda _: ["B", "C"])
    
    state = DummyState()
    result = executor.run(state)
    
    assert store.save_checkpoint.called
    
    # 2 supersteps:
    # 1. A runs
    # 2. B and C run
    # 4. Final completion checkpoint
    assert store.save_checkpoint.call_count == 4
    
    final_checkpoint = store.save_checkpoint.call_args_list[-1][0][0]
    assert "A" in final_checkpoint.completed_nodes
    assert "B" in final_checkpoint.completed_nodes
    assert "C" in final_checkpoint.completed_nodes

def test_resume_from_checkpoint():
    """Can resume execution from checkpoint"""
    checkpoint = Checkpoint(
        workflow_id="test-2",
        step_number=2,
        status=WorkflowStatus.RUNNING,
        state_data={"val": "a"},
        completed_nodes=["A"],
        failed_nodes=[],
        active_nodes=["B", "C"],
        trace_so_far=[],
        superstep_metadata={},
        trace_summary={}
    )
    
    store = Mock(spec=DurableStore)
    store.get_checkpoint.return_value = checkpoint
    
    executor = ExecutionGraph(max_workers=2, store=store, workflow_id="test-2")
    
    node_a = Mock(spec=GraphNode)
    node_a.name = "A"
    
    node_b = Mock(spec=GraphNode)
    node_b.name = "B"
    node_b.execute.return_value = NodeResult(state_updates={"val": "b"})
    
    node_c = Mock(spec=GraphNode)
    node_c.name = "C"
    node_c.execute.return_value = NodeResult(state_updates={"val": "c"})
    
    executor.add_node(node_a)
    executor.add_node(node_b)
    executor.add_node(node_c)
    
    # Should resume and only execute B and C
    result = executor.resume(DummyState)
    
    node_a.execute.assert_not_called()
    node_b.execute.assert_called_once()
    node_c.execute.assert_called_once()

def test_failed_node_saved_in_checkpoint():
    """Failed nodes recorded in checkpoint for resume"""
    store = Mock(spec=DurableStore)
    executor = ExecutionGraph(max_workers=2, store=store, workflow_id="test-3", failure_policy=FailurePolicy.FAIL_FAST)
    
    node_a = Mock(spec=GraphNode)
    node_a.name = "A"
    node_a.execute.side_effect = Exception("A failed")
    
    node_b = Mock(spec=GraphNode)
    node_b.name = "B"
    
    executor.add_node(node_a)
    executor.add_node(node_b)
    executor.add_edge("A", "B")
    executor.set_entry_point("A")
    
    state = DummyState()
    result = executor.run(state)
    
    assert result.success is False
    assert "A failed" in result.error
    
    checkpoint = store.save_checkpoint.call_args[0][0]
    assert "A" in checkpoint.failed_nodes
    assert "B" not in checkpoint.completed_nodes
    assert checkpoint.status == WorkflowStatus.FAILED
