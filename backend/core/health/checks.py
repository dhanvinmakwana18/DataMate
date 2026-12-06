from pydantic import BaseModel
from typing import Dict, Any, TYPE_CHECKING
from datetime import datetime

if TYPE_CHECKING:
    from backend.core.container import ApplicationContainer

class HealthStatus(BaseModel):
    status: str  # "healthy", "degraded", "unhealthy"
    timestamp: datetime
    components: Dict[str, Dict[str, Any]]

class HealthChecker:
    def __init__(self, container: 'ApplicationContainer'):
        self.container = container
    
    async def check(self) -> HealthStatus:
        """Check system health"""
        
        components = {}
        
        # Check registry/database
        try:
            # We don't have list_components necessarily in ComponentRegistry,
            # but we can check if registry exists
            if self.container.registry:
                components["database"] = {"status": "healthy"}
            else:
                components["database"] = {"status": "unhealthy", "error": "No registry"}
        except Exception as e:
            components["database"] = {"status": "unhealthy", "error": str(e)}
        
        # Check intelligence
        try:
            intelligence = self.container.get_intelligence()
            components["intelligence"] = {"status": "healthy"}
        except Exception as e:
            components["intelligence"] = {"status": "unhealthy", "error": str(e)}
        
        # Check vectorstore
        try:
            vectorstore = self.container.get_vector_store()
            components["vectorstore"] = {"status": "healthy"}
        except Exception as e:
            components["vectorstore"] = {"status": "unhealthy", "error": str(e)}
        
        # Determine overall status
        unhealthy = sum(1 for c in components.values() if c.get("status") == "unhealthy")
        if unhealthy > 0:
            overall = "unhealthy"
        else:
            overall = "healthy"
        
        return HealthStatus(
            status=overall,
            timestamp=datetime.utcnow(),
            components=components
        )
