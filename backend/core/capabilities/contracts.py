from typing import Protocol, List, Optional, Dict, Any, runtime_checkable
from abc import ABC, abstractmethod
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime

class CapabilityVersion(BaseModel):
    """Version identifier for capabilities"""
    major: int = Field(..., ge=0)
    minor: int = Field(..., ge=0)
    patch: int = Field(..., ge=0)
    
    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"
    
    def is_compatible_with(self, other: 'CapabilityVersion') -> bool:
        """Semantic versioning: major version must match"""
        return self.major == other.major

class CapabilityContract(BaseModel):
    """Formal contract that capability provides/requires"""
    name: str = Field(..., description="Contract name")
    version: CapabilityVersion = Field(..., description="Contract version")
    description: str = Field(default="", description="What this contract provides/requires")

@runtime_checkable
class RetrievalCapabilityInterface(Protocol):
    """Protocol: Retrieval capability MUST implement this.
    
    Any capability claiming to provide "retrieval" must implement these methods.
    No string matching. Type-checked at runtime.
    """
    
    def build_pipeline(self, mode: str) -> Any:
        """Build retrieval pipeline (dense, sparse, hybrid)"""
        ...
    
    def get_context_assembler(self) -> Any:
        """Get context assembly strategy"""
        ...
    
    def get_reranker(self) -> Optional[Any]:
        """Get reranker (optional)"""
        ...
    
    def supports_streaming(self) -> bool:
        """Whether streaming is supported"""
        ...

@runtime_checkable
class PlanningCapabilityInterface(Protocol):
    """Protocol: Planning capability MUST implement this"""
    
    def build_planner(self, tools: List[Any]) -> Any:
        """Build planner with given tools"""
        ...
    
    def supports_reasoning_depth(self, depth: int) -> bool:
        """Whether this depth of reasoning is supported"""
        ...

@runtime_checkable
class MemoryCapabilityInterface(Protocol):
    """Protocol: Memory capability MUST implement this"""
    
    def build_short_term_memory(self) -> Any:
        """Build short-term memory store"""
        ...
    
    def build_long_term_memory(self) -> Any:
        """Build long-term memory store"""
        ...

@runtime_checkable
class ToolExecutionCapabilityInterface(Protocol):
    """Protocol: Tool execution MUST implement this"""
    
    def execute_tool(self, tool_name: str, **kwargs) -> Any:
        """Execute named tool with kwargs"""
        ...
    
    def list_available_tools(self) -> List[str]:
        """List all available tools"""
        ...

# Mapping of capability names to their protocols
CAPABILITY_PROTOCOLS = {
    "retrieval": RetrievalCapabilityInterface,
    "planning": PlanningCapabilityInterface,
    "memory": MemoryCapabilityInterface,
    "tool_execution": ToolExecutionCapabilityInterface,
}
