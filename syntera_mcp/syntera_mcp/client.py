import httpx
import structlog
from .config import settings

log = structlog.get_logger()

class DataMateClient:
    def __init__(self):
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "SynteraMCP/0.1.0"
        }
        if settings.DATAMATE_API_KEY:
            headers["Authorization"] = f"Bearer {settings.DATAMATE_API_KEY}"
        
        self._client = httpx.AsyncClient(
            base_url=settings.DATAMATE_API_URL,
            headers=headers,
            timeout=settings.REQUEST_TIMEOUT,
        )
    
    async def execute_task(self, instruction: str, context: dict | None = None) -> dict:
        """
        Core execution endpoint.
        Calls DataMate's autonomous agent system.
        """
        payload = {
            "instruction": instruction,
            "context": context or {},
        }
        log.info("delegating_to_datamate", instruction=instruction[:100])
        
        try:
            resp = await self._client.post(
                "/api/v1/agent/execute",
                json=payload
            )
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as e:
            log.error("datamate_execution_failed", error=str(e))
            raise
    
    async def get_skills(self) -> list:
        """
        Introspection: List all available DataMate capabilities.
        """
        try:
            resp = await self._client.get("/api/v1/agent/skills")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as e:
            log.error("skill_fetch_failed", error=str(e))
            return []
    
    async def query_memory(self, query: str, top_k: int = 5) -> list:
        """
        RAG: Query DataMate's memory (episodic + semantic).
        """
        try:
            resp = await self._client.post(
                "/api/v1/memory/search",
                json={"query": query, "top_k": top_k}
            )
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as e:
            log.error("memory_query_failed", error=str(e))
            return []
    
    async def get_status(self) -> dict:
        """Health check + status."""
        try:
            resp = await self._client.get("/api/v1/health")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError:
            return {"status": "offline"}
    
    async def close(self):
        await self._client.aclose()

# Singleton
datamate = DataMateClient()
