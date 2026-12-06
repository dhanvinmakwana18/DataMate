import pytest
import sys
import os

# Ensure the backend directory is in the python path for absolute imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core.container import build_container
from core.registry import ComponentRegistry
from core.registry.registration import ComponentRegistrar

def test_container_initialization():
    """No circular imports, side effects isolated"""
    container = build_container()
    assert container.registry is not None
    assert "qdrant" in container.registry.retrievers
    assert "bm25" in container.registry.retrievers
    assert "sentence_transformers" in container.registry.embedding_providers
    assert "rrf" in container.registry.fusions
    assert "neighbor_expansion" in container.registry.post_processors
    assert "cross_encoder" in container.registry.rerankers
    assert "default" in container.registry.context_assemblers
    assert "citation" in container.registry.verifiers

def test_with_mock_registrar():
    """Can inject mock providers"""
    registry = ComponentRegistry()
    
    class MockRetriever:
        pass

    class MockRegistrar(ComponentRegistrar):
        def register(self, r):
            r.register_retriever("mock", lambda **kwargs: MockRetriever())
    
    mock = MockRegistrar()
    mock.register(registry)
    
    # Check if the registry stored it properly
    assert "mock" in registry.retrievers
    
    retriever_factory = registry.retrievers["mock"]
    retriever = retriever_factory()
    assert isinstance(retriever, MockRetriever)
