from typing import Dict, Type, List, Optional, Any
from backend.core.capabilities.contracts import CapabilityContract, CapabilityVersion
import structlog

log = structlog.get_logger()

class CapabilityRegistry:
    """Registry of available capabilities with version tracking"""
    
    def __init__(self):
        self._capabilities: Dict[str, Any] = {}
        self._contracts: Dict[str, CapabilityContract] = {}
    
    def register(
        self,
        name: str,
        capability: Any,
        contract: CapabilityContract
    ) -> None:
        """Register a capability with its contract.
        
        Args:
            name: Capability identifier
            capability: Capability implementation
            contract: Contract it fulfills
        """
        
        if name in self._capabilities:
            old_version = self._contracts[name].version
            new_version = contract.version
            
            if not new_version.is_compatible_with(old_version):
                raise ValueError(
                    f"Cannot replace {name} v{old_version} with incompatible v{new_version}"
                )
            
            log.info("capability_update", name=name, old_version=str(old_version), new_version=str(new_version))
        else:
            log.info("capability_registered", name=name, version=str(contract.version))
        
        self._capabilities[name] = capability
        self._contracts[name] = contract
    
    def get(self, name: str) -> Optional[Any]:
        """Get capability by name"""
        return self._capabilities.get(name)
    
    def get_contract(self, name: str) -> Optional[CapabilityContract]:
        """Get contract for capability"""
        return self._contracts.get(name)
    
    def list_capabilities(self) -> Dict[str, str]:
        """List all registered capabilities with versions"""
        return {
            name: str(self._contracts[name].version)
            for name in self._capabilities
        }
    
    def verify_requirement(
        self,
        required_name: str,
        required_version: CapabilityVersion
    ) -> bool:
        """Verify capability exists and is compatible.
        
        Args:
            required_name: Capability name required
            required_version: Minimum version required
        
        Returns:
            True if available and compatible
        """
        
        if required_name not in self._capabilities:
            log.error("capability_not_found", name=required_name)
            return False
        
        available_version = self._contracts[required_name].version
        
        if not available_version.is_compatible_with(required_version):
            log.error(
                "capability_version_mismatch",
                name=required_name,
                required=str(required_version),
                available=str(available_version)
            )
            return False
        
        log.info("capability_verified", name=required_name, version=str(available_version))
        return True
