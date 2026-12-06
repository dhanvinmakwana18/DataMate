import pytest
import json
import os
import sys
from datetime import datetime

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core.creation.spec import (
    GeneratedAISystemSpec,
    AISystemSpecification,
    GraphTopology,
    NodeSpecification,
    EdgeSpecification
)
from core.creation.runtime import GeneratedAISystem
from core.graph.executor import ExecutionGraph
from unittest.mock import Mock

def test_spec_is_fully_serializable():
    """Spec can be converted to/from JSON"""
    
    spec = GeneratedAISystemSpec(
        id="test-1",
        specification=AISystemSpecification(
            name="Test System",
            description="A test",
            goals=["Test goal"],
            capabilities_requested=["retrieval"]
        ),
        graph_topology=GraphTopology(
            nodes=[
                NodeSpecification(
                    name="A",
                    node_type="task",
                    capability="retrieval"
                )
            ],
            edges=[],
            entry_point="A"
        )
    )
    
    # Convert to JSON
    json_str = spec.to_json()
    assert isinstance(json_str, str)
    
    # Verify it's valid JSON
    json.loads(json_str)
    
    # Convert back
    restored = GeneratedAISystemSpec.from_json(json_str)
    assert restored.id == spec.id
    assert restored.specification.name == spec.specification.name

def test_spec_validation_works():
    """Invalid specs are rejected"""
    
    # Invalid node type
    with pytest.raises(ValueError):
        NodeSpecification(
            name="A",
            node_type="invalid_type",  # ← Invalid
            capability="retrieval"
        )
    
    # Entry point not in nodes
    with pytest.raises(ValueError):
        GraphTopology(
            nodes=[
                NodeSpecification(name="A", node_type="task", capability="retrieval")
            ],
            edges=[],
            entry_point="B"  # ← Does not exist
        )

def test_runtime_not_serializable():
    """Runtime system cannot be directly serialized"""
    
    spec = GeneratedAISystemSpec(
        id="test-1",
        specification=AISystemSpecification(
            name="Test System",
            description="A test",
            goals=["Test goal"],
            capabilities_requested=["retrieval"]
        ),
        graph_topology=GraphTopology(
            nodes=[
                NodeSpecification(
                    name="A",
                    node_type="task",
                    capability="retrieval"
                )
            ],
            edges=[],
            entry_point="A"
        )
    )
    container = Mock()
    mock_capability = Mock()
    mock_capability.build_node.return_value = Mock()
    container.get_capability.return_value = mock_capability
    
    # This should work (spec serializable)
    json_str = spec.to_json()
    
    # Build runtime
    runtime = GeneratedAISystem(spec, container)
    
    # This should fail (runtime not serializable)
    with pytest.raises(Exception):
        json.dumps(runtime)  # ← Fails (TypeError: Object of type GeneratedAISystem is not JSON serializable)

def test_spec_to_runtime_to_spec_roundtrip():
    """Can load spec, build runtime, get spec back"""
    
    original_spec = GeneratedAISystemSpec(
        id="test-1",
        specification=AISystemSpecification(
            name="Test System",
            description="A test",
            goals=["Test goal"],
            capabilities_requested=["retrieval"]
        ),
        graph_topology=GraphTopology(
            nodes=[
                NodeSpecification(
                    name="A",
                    node_type="task",
                    capability="retrieval"
                )
            ],
            edges=[],
            entry_point="A"
        )
    )
    
    container = Mock()
    mock_capability = Mock()
    mock_capability.build_node.return_value = Mock()
    container.get_capability.return_value = mock_capability
    
    # Load and build runtime
    runtime = GeneratedAISystem(original_spec, container)
    
    # Get spec back
    retrieved_spec = runtime.get_spec()
    
    # Should be identical
    assert retrieved_spec.id == original_spec.id
    assert retrieved_spec.graph_topology == original_spec.graph_topology
