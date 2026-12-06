from backend.core.capabilities.base import BaseCapability, CapabilityRequirement
from backend.core.capabilities.contracts import (
    CapabilityContract,
    CapabilityVersion,
    MemoryCapabilityInterface
)
from typing import List, Any

class MemoryCapability(BaseCapability):
    """Capability that provides memory."""
    
    @property
    def contract(self) -> CapabilityContract:
        return CapabilityContract(
            name="memory",
            version=CapabilityVersion(major=1, minor=0, patch=0),
            description="Short-term and long-term memory"
        )
    
    @property
    def requires(self) -> List[CapabilityRequirement]:
        return []
        
    def initialize(self, container: Any):
        pass
        
    def build_short_term_memory(self) -> Any:
        return None
        
    def build_long_term_memory(self) -> Any:
        return None
        
    def apply(self, blueprint: Any, container: Any, spec: Any):
        pass
