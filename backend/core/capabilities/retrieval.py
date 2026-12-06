from backend.core.capabilities.base import BaseCapability, CapabilityRequirement
from backend.core.capabilities.contracts import (
    CapabilityContract,
    CapabilityVersion,
    RetrievalCapabilityInterface
)
from typing import Optional, List, Any

# Stub classes for the purpose of the architecture refactor
class DenseRetrievalPipeline:
    def __init__(self, *args): pass
class SparseRetrievalPipeline:
    def __init__(self, *args): pass
class HybridRetrievalPipeline:
    def __init__(self, *args): pass
class DefaultContextAssembler:
    def __init__(self, *args): pass
class CrossEncoderReranker:
    def __init__(self, *args): pass

class RetrievalCapability(BaseCapability):
    """Capability that provides retrieval.
    
    IMPLEMENTS the RetrievalCapabilityInterface Protocol.
    No longer relies on string matching.
    """
    
    @property
    def contract(self) -> CapabilityContract:
        """This capability provides retrieval v1.0"""
        return CapabilityContract(
            name="retrieval",
            version=CapabilityVersion(major=1, minor=0, patch=0),
            description="Semantic search and retrieval over documents"
        )
    
    @property
    def requires(self) -> List[CapabilityRequirement]:
        """Retrieval requires memory capability"""
        return [
            CapabilityRequirement(
                name="memory",
                version=CapabilityVersion(major=1, minor=0, patch=0),
                optional=False
            )
        ]
    
    def initialize(self, container: Any):
        # In a real app we'd grab from container:
        # self.vectorstore = container.get_vectorstore()
        # self.embeddings = container.get_embeddings()
        self.vectorstore = getattr(container, "get_vectorstore", lambda: None)()
        self.embeddings = getattr(container, "get_embeddings", lambda: None)()
    
    def build_pipeline(self, mode: str) -> Any:
        """Build retrieval pipeline (dense, sparse, hybrid)"""
        if mode == "dense":
            return DenseRetrievalPipeline(self.vectorstore, self.embeddings)
        elif mode == "sparse":
            return SparseRetrievalPipeline(self.vectorstore)
        elif mode == "hybrid":
            return HybridRetrievalPipeline(self.vectorstore, self.embeddings)
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")
    
    def get_context_assembler(self) -> Any:
        return DefaultContextAssembler()
    
    def get_reranker(self) -> Optional[Any]:
        return CrossEncoderReranker()
    
    def supports_streaming(self) -> bool:
        return True
    
    def apply(self, blueprint: Any, container: Any, spec: Any):
        """Apply retrieval to system"""
        pipeline = self.build_pipeline(mode="hybrid")
        if hasattr(blueprint, "add_retrieval_pipeline"):
            blueprint.add_retrieval_pipeline(pipeline)
