from abc import ABC, abstractmethod
from typing import List, Any
from backend.core.capabilities.contracts import CapabilityContract, CapabilityVersion
from pydantic import BaseModel

class CapabilityRequirement(BaseModel):
    """Explicit requirement for another capability"""
    name: str
    version: CapabilityVersion
    optional: bool = False

class BaseCapability(ABC):
    """Base class for all capabilities.
    
    Subclasses MUST declare what they provide and require.
    """
    
    @property
    @abstractmethod
    def contract(self) -> CapabilityContract:
        """What this capability provides"""
        pass
    
    @property
    def requires(self) -> List[CapabilityRequirement]:
        """What other capabilities this depends on.
        
        OVERRIDE in subclass if you have dependencies.
        """
        return []
    
    @abstractmethod
    def initialize(self, container: Any) -> None:
        """Initialize capability (called once at startup)"""
        pass
    
    def verify_dependencies(self, registry: Any) -> bool:
        """Verify all required capabilities are available.
        
        Called before apply().
        """
        for requirement in self.requires:
            if not registry.verify_requirement(requirement.name, requirement.version):
                if not requirement.optional:
                    return False
        return True
    
    @abstractmethod
    def apply(self, blueprint: Any, container: Any, spec: Any) -> None:
        """Apply capability to system blueprint"""
        pass
