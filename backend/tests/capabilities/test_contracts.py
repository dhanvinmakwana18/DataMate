import pytest
from unittest.mock import Mock
import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.core.capabilities.contracts import (
    CapabilityVersion,
    CapabilityContract,
    RetrievalCapabilityInterface,
    PlanningCapabilityInterface
)
from backend.core.capabilities.retrieval import RetrievalCapability
from backend.core.capabilities.planning import PlanningCapability
from backend.core.capabilities.registry import CapabilityRegistry

def test_capability_version_compatibility():
    """Version compatibility checks work"""
    v1_0_0 = CapabilityVersion(major=1, minor=0, patch=0)
    v1_2_3 = CapabilityVersion(major=1, minor=2, patch=3)
    v2_0_0 = CapabilityVersion(major=2, minor=0, patch=0)
    
    # Same major = compatible
    assert v1_0_0.is_compatible_with(v1_2_3)
    assert v1_2_3.is_compatible_with(v1_0_0)
    
    # Different major = incompatible
    assert not v1_0_0.is_compatible_with(v2_0_0)

def test_retrieval_implements_interface():
    """RetrievalCapability implements Protocol"""
    cap = RetrievalCapability()
    cap.initialize(Mock())
    
    # Must have these methods (Protocol check)
    assert hasattr(cap, 'build_pipeline')
    assert hasattr(cap, 'get_context_assembler')
    assert hasattr(cap, 'get_reranker')
    assert hasattr(cap, 'supports_streaming')
    
    # Can call them
    pipeline = cap.build_pipeline("dense")
    assembler = cap.get_context_assembler()
    assert pipeline is not None
    assert assembler is not None

def test_planning_requires_retrieval():
    """Planning capability declares retrieval requirement"""
    registry = CapabilityRegistry()
    planning_cap = PlanningCapability()
    
    # Without retrieval, verification should fail
    assert not planning_cap.verify_dependencies(registry)
    
    # Register retrieval
    retrieval_cap = RetrievalCapability()
    registry.register(
        name="retrieval",
        capability=retrieval_cap,
        contract=retrieval_cap.contract
    )
    
    # Now verification should pass
    assert planning_cap.verify_dependencies(registry)

def test_capability_registry_enforces_versions():
    """Registry enforces version compatibility"""
    registry = CapabilityRegistry()
    
    v1_cap = RetrievalCapability()
    registry.register(
        name="retrieval",
        capability=v1_cap,
        contract=CapabilityContract(
            name="retrieval",
            version=CapabilityVersion(major=1, minor=0, patch=0)
        )
    )
    
    # Upgrade to v1.1 (compatible)
    v1_1_cap = RetrievalCapability()
    registry.register(
        name="retrieval",
        capability=v1_1_cap,
        contract=CapabilityContract(
            name="retrieval",
            version=CapabilityVersion(major=1, minor=1, patch=0)
        )
    )
    
    # Try to downgrade to v2 (incompatible)
    with pytest.raises(ValueError):
        v2_cap = RetrievalCapability()
        registry.register(
            name="retrieval",
            capability=v2_cap,
            contract=CapabilityContract(
                name="retrieval",
                version=CapabilityVersion(major=2, minor=0, patch=0)
            )
        )

def test_no_string_based_coupling():
    """Capabilities use Protocols, not string matching"""
    planning_cap = PlanningCapability()
    retrieval_cap = RetrievalCapability()
    
    container = Mock()
    container.get_capability = Mock(return_value=retrieval_cap)
    
    retrieval_cap.initialize(container)
    planning_cap.initialize(container)
    
    # This should work without any string matching
    planner = planning_cap.build_planner([])
    assert planner is not None
