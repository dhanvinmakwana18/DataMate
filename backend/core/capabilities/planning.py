from backend.core.capabilities.base import BaseCapability, CapabilityRequirement
from backend.core.capabilities.contracts import (
    CapabilityContract,
    CapabilityVersion,
    PlanningCapabilityInterface,
)
from typing import List, Any

# Stubs
class RAGTool:
    def __init__(self, *args): pass
class ReasoningPlanner:
    def __init__(self, *args, **kwargs): pass

class PlanningCapability(BaseCapability):
    """Capability that provides planning.
    
    REQUIRES retrieval (typed requirement, not string).
    IMPLEMENTS PlanningCapabilityInterface.
    """
    
    @property
    def contract(self) -> CapabilityContract:
        return CapabilityContract(
            name="planning",
            version=CapabilityVersion(major=1, minor=0, patch=0),
            description="Multi-step planning and reasoning"
        )
    
    @property
    def requires(self) -> List[CapabilityRequirement]:
        """Planning requires retrieval v1.x"""
        return [
            CapabilityRequirement(
                name="retrieval",
                version=CapabilityVersion(major=1, minor=0, patch=0),
                optional=False
            )
        ]
    
    def initialize(self, container: Any):
        self.intelligence = getattr(container, "get_intelligence", lambda: None)()
        self.retrieval = getattr(container, "get_capability", lambda x: None)("retrieval")
    
    def build_planner(self, tools: List[Any]) -> Any:
        """Build planner with given tools"""
        # Retrieval is type-safe (implements RetrievalCapabilityInterface)
        retrieval_pipeline = self.retrieval.build_pipeline("hybrid") if self.retrieval else None
        context_assembler = self.retrieval.get_context_assembler() if self.retrieval else None
        
        tools_list = []
        if retrieval_pipeline and context_assembler:
            tools_list.append(RAGTool(retrieval_pipeline, context_assembler))
            
        tools_list.extend(tools)
        
        return ReasoningPlanner(tools=tools_list, intelligence=self.intelligence)
    
    def supports_reasoning_depth(self, depth: int) -> bool:
        return depth <= 10
    
    def apply(self, blueprint: Any, container: Any, spec: Any):
        """Apply planning to system"""
        planner = self.build_planner(tools=[])
        if hasattr(blueprint, "add_planner"):
            blueprint.add_planner(planner)
