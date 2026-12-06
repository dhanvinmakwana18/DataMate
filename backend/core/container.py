from core.capabilities.registry import CapabilityRegistry
from core.capabilities.retrieval import RetrievalCapability
from core.capabilities.planning import PlanningCapability
from core.capabilities.memory import MemoryCapability
from core.capabilities.contracts import CapabilityContract, CapabilityVersion
import copy
from typing import Dict, Any, List
from core.registry import ComponentRegistry
from retrieval.engine import RetrievalPipeline
from core.graph import ExecutionGraph

class ApplicationContainer:
    def __init__(self, config: Dict[str, Any] = None, registry: ComponentRegistry = None, settings=None):
        from core.config import settings as default_settings
        self.config = config or {}
        self._instances = {}
        self.registry = registry if registry else ComponentRegistry()
        self.settings = settings if settings else default_settings
        self.capability_registry = CapabilityRegistry()
        self._initialize_capabilities()
        
    def _initialize_capabilities(self):
        """Register all capabilities with contracts.
        
        No string-based coupling
        Version constraints enforced
        Dependencies explicit
        """
        
        # Memory is foundational
        memory_cap = MemoryCapability()
        self.capability_registry.register(
            name="memory",
            capability=memory_cap,
            contract=memory_cap.contract
        )
        memory_cap.initialize(self)
        
        # Retrieval depends on memory
        retrieval_cap = RetrievalCapability()
        if not retrieval_cap.verify_dependencies(self.capability_registry):
            raise RuntimeError("Cannot initialize retrieval: dependencies not met")
        self.capability_registry.register(
            name="retrieval",
            capability=retrieval_cap,
            contract=retrieval_cap.contract
        )
        retrieval_cap.initialize(self)
        
        # Planning depends on retrieval
        planning_cap = PlanningCapability()
        if not planning_cap.verify_dependencies(self.capability_registry):
            raise RuntimeError("Cannot initialize planning: dependencies not met")
        self.capability_registry.register(
            name="planning",
            capability=planning_cap,
            contract=planning_cap.contract
        )
        planning_cap.initialize(self)
    
    def get_capability(self, name: str) -> Any:
        """Get capability by name (type-safe)"""
        cap = self.capability_registry.get(name)
        if not cap:
            raise ValueError(f"Capability {name} not registered")
        return cap
    
    def list_capabilities(self) -> Dict[str, str]:
        """List all capabilities and versions"""
        return self.capability_registry.list_capabilities()

    def get_embedding_provider(self, name: str = "sentence_transformers"):
        if "embedding_provider" not in self._instances:
            # Phase 12.5: Use NVIDIA Embedding if API key present
            if self.settings.NVIDIA_API_KEY:
                try:
                    from providers.nvidia_provider import NVIDIAEmbeddingProvider
                    self._instances["embedding_provider"] = NVIDIAEmbeddingProvider()
                    return self._instances["embedding_provider"]
                except Exception:
                    pass
            self._instances["embedding_provider"] = self.registry.get_embedding_provider(name)
        return self._instances["embedding_provider"]

    def get_vector_store(self, name: str = "qdrant"):
        if "vector_store" not in self._instances:
            emb = self.get_embedding_provider()
            self._instances["vector_store"] = self.registry.get_retriever(name, embedding_provider=emb)
        return self._instances["vector_store"]
        
    def get_bm25_store(self, name: str = "bm25"):
        if "bm25_store" not in self._instances:
            self._instances["bm25_store"] = self.registry.get_retriever(name)
        return self._instances["bm25_store"]

    def get_reranker(self, name: str = "cross_encoder"):
        if "reranker" not in self._instances:
            if self.settings.NVIDIA_API_KEY:
                try:
                    from providers.nvidia_provider import NVIDIAReranker
                    self._instances["reranker"] = NVIDIAReranker()
                    return self._instances["reranker"]
                except Exception:
                    pass
            self._instances["reranker"] = self.registry.get_reranker(name)
        return self._instances["reranker"]

    def get_intelligence(self):
        if "intelligence" not in self._instances:
            from intelligence.factory import IntelligenceFactory
            factory = IntelligenceFactory(self.settings, self.registry)
            self._instances["intelligence"] = factory.create()
        return self._instances["intelligence"]

    def build_pipeline(self, retrieval_mode: str = "rerank", expand_neighbors: bool = False, dense_weight: float = 1.0, sparse_weight: float = 1.0) -> RetrievalPipeline:
        retrievers = []
        if retrieval_mode in ["dense", "hybrid", "rerank"]:
            retrievers.append(self.get_vector_store())
        if retrieval_mode in ["sparse", "hybrid", "rerank"]:
            retrievers.append(self.get_bm25_store())

        fusion_strategy = None
        if len(retrievers) > 1:
            fusion_strategy = self.registry.get_fusion("rrf", weights=[dense_weight, sparse_weight])

        reranker = None
        if retrieval_mode == "rerank":
            reranker = self.get_reranker()

        post_processors = []
        if expand_neighbors:
            dense_r = self.get_vector_store()
            pp = self.registry.get_post_processor("neighbor_expansion", vector_store=dense_r.vector_store)
            post_processors.append(pp)

        return RetrievalPipeline(
            retrievers=retrievers,
            fusion_strategy=fusion_strategy,
            reranker=reranker,
            post_processors=post_processors
        )

    def build_graph(self, retrieval_mode: str = "rerank", expand_neighbors: bool = False) -> ExecutionGraph:
        from orchestration.nodes.basic_nodes import QueryNode, RetrieveNode, ContextNode, GenerateNode, VerifyNode
        
        query_proc = self.registry.get_query_processor("passthrough")
        retrieval_pipe = self.build_pipeline(retrieval_mode=retrieval_mode, expand_neighbors=expand_neighbors)
        context_assembler = self.registry.get_context_assembler("default")
        generator = self.registry.get_generator("standard", intelligence_core=self.get_intelligence())
        verifier = self.registry.get_verifier("citation")
        
        q_node = QueryNode(query_proc)
        r_node = RetrieveNode(retrieval_pipe)
        c_node = ContextNode(context_assembler)
        g_node = GenerateNode(generator)
        v_node = VerifyNode(verifier)
        
        graph = ExecutionGraph()
        graph.add_node(q_node)
        graph.add_node(r_node)
        graph.add_node(c_node)
        graph.add_node(g_node)
        graph.add_node(v_node)
        
        graph.set_entry_point("query_processing")
        graph.add_edge("query_processing", "retrieval")
        graph.add_edge("retrieval", "context_assembly")
        graph.add_edge("context_assembly", "generation")
        graph.add_edge("generation", "verification")
        graph.add_edge("verification", "END")
        
        return graph


    def build_agentic_graph(self) -> ExecutionGraph:
        from orchestration.agentic.nodes import PlannerNode, DecisionNode, ToolExecutionNode, CriticNode
        from orchestration.agentic.tools import RAGTool
        
        llm = self.get_intelligence()
        generator = self.registry.get_generator("standard", intelligence_core=llm)
        pipeline = self.build_pipeline(retrieval_mode="rerank")
        assembler = self.registry.get_context_assembler("default")
        
        rag_tool = RAGTool(pipeline, assembler)
        
        planner = PlannerNode(llm)
        decision = DecisionNode()
        tool_exec = ToolExecutionNode(tools=[rag_tool])
        critic = CriticNode(generator)
        
        graph = ExecutionGraph()
        graph.add_node(planner)
        graph.add_node(decision)
        graph.add_node(tool_exec)
        graph.add_node(critic)
        
        graph.set_entry_point("planner")
        graph.add_edge("planner", "decision")
        graph.add_edge("critic", "END")
        # decision routes conditionally, we already built that in DecisionNode routing_decision
        
        return graph

def build_container() -> ApplicationContainer:
    from vectorstore.qdrant_client import QdrantRegistrar
    from vectorstore.bm25_store import BM25Registrar
    from providers.embeddings import EmbeddingsRegistrar
    from retrieval.fusion import FusionRegistrar
    from retrieval.post_processors import PostProcessorsRegistrar
    from retrieval.reranker import RerankerRegistrar
    from retrieval.assembler import AssemblerRegistrar
    from verification.grounding import GroundingRegistrar
    from orchestration.nodes.processors import ProcessorsRegistrar
    
    registry = ComponentRegistry()
    
    # EXPLICIT registration - no side effects
    registrars = [
        QdrantRegistrar(),
        BM25Registrar(),
        EmbeddingsRegistrar(),
        FusionRegistrar(),
        PostProcessorsRegistrar(),
        RerankerRegistrar(),
        AssemblerRegistrar(),
        GroundingRegistrar(),
        ProcessorsRegistrar(),
    ]
    
    for registrar in registrars:
        registrar.register(registry)  # Called explicitly, testable
    
    return ApplicationContainer(registry=registry)
