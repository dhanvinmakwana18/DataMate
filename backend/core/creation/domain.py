from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, ConfigDict

class SystemIdentity(BaseModel):
    id: str
    name: str
    version: str = "0.1.0"

class CapabilityRequirement(BaseModel):
    name: str
    version: Optional[str] = None
    constraints: Dict[str, Any] = Field(default_factory=dict)

class ModelRequirement(BaseModel):
    task: str
    structured_output: bool = False
    context_window: str = "default"
    local_preferred: bool = False
    reasoning_required: str = "standard"

class ToolRequirement(BaseModel):
    name: str
    version: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)

class KnowledgeRequirement(BaseModel):
    mode: str = "none" # none, sparse, dense, hybrid
    reranking: bool = False
    expand_neighbors: bool = False
    config: Dict[str, Any] = Field(default_factory=dict)

class EvaluationRequirement(BaseModel):
    metrics: List[str] = Field(default_factory=list)
    criteria: Dict[str, Any] = Field(default_factory=dict)

class AISystemSpecification(BaseModel):
    identity: SystemIdentity
    purpose: str
    capabilities: List[CapabilityRequirement] = Field(default_factory=list)
    inputs: List[str] = Field(default_factory=list)
    outputs: List[str] = Field(default_factory=list)
    models: List[ModelRequirement] = Field(default_factory=list)
    tools: List[ToolRequirement] = Field(default_factory=list)
    knowledge: Optional[KnowledgeRequirement] = None
    memory: Dict[str, Any] = Field(default_factory=dict)
    workflow: Dict[str, Any] = Field(default_factory=dict)
    evaluation: Optional[EvaluationRequirement] = None
    constraints: Dict[str, Any] = Field(default_factory=dict)

class EvaluationPlan(BaseModel):
    system_id: str
    system_version: str
    metrics: List[str]
    criteria: Dict[str, Any]


from datetime import datetime

# (Forward declare for typing)
class GeneratedAISystemSpec(BaseModel):
    pass

class AISystemCreationResult(BaseModel):
    """Result of AI system creation.
    
    Contains ONLY serializable data.
    Runtime system built on-demand.
    """
    
    # We use Any here to avoid circular imports if spec isn't fully defined yet, 
    # but normally we'd import GeneratedAISystemSpec
    spec: Any = Field(..., description="Serializable specification")
    status: str = Field(..., description="Creation status")
    metadata: Dict = Field(default_factory=dict)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
    
    def to_runtime(self, container: Any) -> Any:
        """Build runtime system from spec.
        
        Only happens when needed (lazy instantiation).
        """
        from core.creation.runtime import GeneratedAISystem
        return GeneratedAISystem(self.spec, container)
