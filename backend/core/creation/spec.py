from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Any, Optional
from enum import Enum
from datetime import datetime
import json

class NodeSpecification(BaseModel):
    """Serializable node specification (not runtime node)"""
    
    name: str = Field(..., description="Unique node identifier")
    node_type: str = Field(..., description="Node type: task, condition, loop, etc")
    capability: str = Field(..., description="Which capability this node uses")
    inputs: Dict[str, str] = Field(default_factory=dict, description="Input mapping")
    outputs: Dict[str, str] = Field(default_factory=dict, description="Output mapping")
    config: Dict[str, Any] = Field(default_factory=dict, description="Node configuration")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Node metadata")
    
    @field_validator('name')
    @classmethod
    def validate_name(cls, v):
        if not v or len(v) > 100:
            raise ValueError("Node name must be 1-100 characters")
        return v
    
    @field_validator('node_type')
    @classmethod
    def validate_node_type(cls, v):
        valid_types = {"task", "condition", "loop", "parallel", "sequential"}
        if v not in valid_types:
            raise ValueError(f"node_type must be one of {valid_types}")
        return v

class EdgeSpecification(BaseModel):
    """Serializable edge specification"""
    
    source: str = Field(..., description="Source node name")
    target: str = Field(..., description="Target node name")
    condition: Optional[str] = Field(None, description="Optional condition")
    metadata: Dict[str, Any] = Field(default_factory=dict)

class GraphTopology(BaseModel):
    """Serializable graph topology (structure only, no runtime)"""
    
    nodes: List[NodeSpecification] = Field(..., description="All nodes in graph")
    edges: List[EdgeSpecification] = Field(..., description="All edges in graph")
    entry_point: str = Field(..., description="Starting node name")
    exit_points: List[str] = Field(default_factory=list, description="Terminal nodes")
    
    @field_validator('entry_point')
    @classmethod
    def validate_entry_point(cls, v, info):
        # In Pydantic v2, we use info.data
        if not info.data or 'nodes' not in info.data:
            return v
        node_names = {n.name for n in info.data.get('nodes', [])}
        if v not in node_names:
            raise ValueError(f"entry_point '{v}' not in nodes")
        return v
    
    def get_node_by_name(self, name: str) -> Optional[NodeSpecification]:
        """Get node specification by name"""
        return next((n for n in self.nodes if n.name == name), None)
    
    def get_incoming_edges(self, node_name: str) -> List[EdgeSpecification]:
        """Get edges pointing TO this node"""
        return [e for e in self.edges if e.target == node_name]
    
    def get_outgoing_edges(self, node_name: str) -> List[EdgeSpecification]:
        """Get edges pointing FROM this node"""
        return [e for e in self.edges if e.source == node_name]

class AISystemSpecification(BaseModel):
    """High-level system specification from user"""
    
    name: str = Field(..., description="System name")
    description: str = Field(..., description="What this system does")
    goals: List[str] = Field(..., description="System goals")
    constraints: List[str] = Field(default_factory=list, description="System constraints")
    capabilities_requested: List[str] = Field(..., description="Requested capabilities")
    input_schema: Dict[str, Any] = Field(default_factory=dict, description="Input schema")
    output_schema: Dict[str, Any] = Field(default_factory=dict, description="Output schema")
    metadata: Dict[str, Any] = Field(default_factory=dict)

class GeneratedAISystemSpec(BaseModel):
    """SERIALIZABLE specification of a generated AI system.
    
    This is what gets stored in database/cache.
    The actual ExecutionGraph is built FROM this spec.
    No runtime objects (closures, thread pools, callbacks) stored here.
    """
    
    id: str = Field(..., description="Unique system ID")
    specification: AISystemSpecification = Field(..., description="Original user specification")
    
    # What the system resolved
    resolved_capabilities: List[str] = Field(default_factory=list, description="Capabilities actually used")
    capability_versions: Dict[str, str] = Field(default_factory=dict, description="Capability versions")
    
    # Graph structure (serializable data only)
    graph_topology: GraphTopology = Field(..., description="Graph structure and topology")
    
    # Configuration
    config: Dict[str, Any] = Field(default_factory=dict, description="System configuration")
    
    # Metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
    
    def to_json(self) -> str:
        """Convert to JSON (fully serializable)"""
        return self.model_dump_json()
    
    @classmethod
    def from_json(cls, json_str: str) -> 'GeneratedAISystemSpec':
        """Load from JSON"""
        return cls.model_validate_json(json_str)
    
    def get_node_dependencies(self, node_name: str) -> List[str]:
        """Get all nodes this node depends on"""
        incoming = self.graph_topology.get_incoming_edges(node_name)
        return [edge.source for edge in incoming]
