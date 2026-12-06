import httpx
import structlog
from ..config import settings

log = structlog.get_logger()

class NemotronClient:
    def __init__(self):
        self._client = httpx.AsyncClient(
            base_url=settings.NEMOTRON_API_URL,
            headers={
                "Authorization": f"Bearer {settings.NEMOTRON_API_KEY}",
                "Content-Type": "application/json"
            },
            timeout=settings.REQUEST_TIMEOUT,
        )
    
    async def generate_code(
        self,
        requirement: str,
        context: dict | None = None
    ) -> str:
        """Generate code for DataMate agents."""
        # Trimmed system prompt for prefix caching efficiency
        prompt = f"""You are an expert Python engineer building DataMate agents.
Requirement: {requirement}
Context: {context or {}}
Generate production-ready Python code with type hints, docstrings, error handling."""
        
        try:
            resp = await self._client.post(
                "/completions",
                json={
                    "model": "nemotron-3-ultra",
                    "prompt": prompt,
                    "max_tokens": 512,  # HARD CAP for TTFT
                    "temperature": 0.1, # Low temp = faster sampling
                    "top_p": 0.9,
                    "presence_penalty": 0.0,
                    "frequency_penalty": 0.0,
                    "stream": False # Set false here since MCP doesn't natively stream, but ready for SSE
                }
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["text"]
        except httpx.HTTPError as e:
            log.error("nemotron_generation_failed", error=str(e))
            raise
    
    async def improve_agent(
        self,
        agent_code: str,
        current_score: float,
        target_metric: str
    ) -> str:
        """Ask Nemotron to improve agent code."""
        prompt = f"""Code (Score: {current_score}):
{agent_code}
Improve this to optimize for: {target_metric}. Code only."""
        
        try:
            resp = await self._client.post(
                "/completions",
                json={
                    "model": "nemotron-3-ultra",
                    "prompt": prompt,
                    "max_tokens": 512,
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "presence_penalty": 0.0,
                    "frequency_penalty": 0.0,
                }
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["text"]
        except httpx.HTTPError as e:
            log.error("nemotron_improvement_failed", error=str(e))
            raise
    
    async def route_decision(
        self,
        task_description: str,
        available_agents: list
    ) -> str:
        """Ask Nemotron which agent to use. (Fast Router)"""
        prompt = f"Task: {task_description}\nAgents: {', '.join(available_agents)}\nWhich agent? (Name only)"
        
        try:
            resp = await self._client.post(
                "/completions",
                json={
                    "model": "nemotron-3-8b", # Cascade/Router pattern: Use 8B for fast routing
                    "prompt": prompt,
                    "max_tokens": 32, # Minimal cap for routing
                    "temperature": 0.0, # Greedy decode for routing
                    "top_p": 1.0,
                }
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["text"].strip()
        except httpx.HTTPError as e:
            log.error("nemotron_routing_failed", error=str(e))
            return available_agents[0]
    
    async def close(self):
        await self._client.aclose()

# Singleton
nemotron = NemotronClient()
