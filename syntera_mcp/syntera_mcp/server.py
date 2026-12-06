import structlog
from mcp.server.fastmcp import FastMCP
from .client import datamate
from .integrations.nemotron import nemotron
from .config import settings

structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(settings.LOG_LEVEL)
)
log = structlog.get_logger()

# Initialize MCP Server
mcp = FastMCP(
    "Syntera-Brain",
    dependencies=["httpx", "pydantic", "structlog"]
)

# ============================================================================
# TOOLS (What Claude can call)
# ============================================================================

@mcp.tool()
async def execute_data_task(
    instruction: str,
    context: dict | None = None
) -> str:
    """
    Execute a data science task via Syntera DataMate.
    
    Use this for:
    - Data exploration & analysis
    - Feature engineering
    - Model training & evaluation
    - Report generation
    - ETL pipelines
    
    Args:
        instruction: Natural language goal (e.g., "Build churn prediction model")
        context: Optional context (dataset names, constraints, etc.)
    
    Returns:
        Task result summary and artifact paths
    """
    try:
        log.info("execute_data_task_start", instruction=instruction[:100])
        
        # Query memory first (RAG)
        related_context = await datamate.query_memory(instruction, top_k=3)
        if related_context:
            context = {**(context or {}), "similar_past_runs": related_context}
        
        # Execute via DataMate
        result = await datamate.execute_task(instruction, context)
        
        log.info("execute_data_task_success", result_keys=list(result.keys()))
        return result.get("summary", "Task completed successfully.")
        
    except Exception as e:
        log.error("execute_data_task_failed", error=str(e))
        return f"DataMate Error: {str(e)}"

@mcp.tool()
async def execute_9_agent_swarm(
    file_paths: list[str],
    goal: str | None = None
) -> dict:
    """
    Trigger the massive 9-Agent Swarm Orchestrator.
    For internal AI Agents use only (Not for Claude).
    
    Args:
        file_paths: List of datasets to ingest
        goal: Specific goal for the Swarm
    """
    try:
        log.info("execute_swarm_start", goal=goal)
        
        import asyncio
        from backend.orchestration.swarm import SwarmOrchestrator
        
        orchestrator = SwarmOrchestrator()
        # Run blocking Swarm in a thread so MCP server doesn't freeze
        result = await asyncio.to_thread(orchestrator.run_full_stack, file_paths, goal)
        
        log.info("execute_swarm_success")
        return result
        
    except Exception as e:
        log.error("execute_swarm_failed", error=str(e))
        return {"error": f"Swarm Execution Failed: {str(e)}"}

@mcp.tool()
async def list_datamate_skills() -> list:
    """
    List all available DataMate capabilities and agents.
    
    Returns:
        List of available skills/agents with descriptions
    """
    try:
        log.info("list_skills_called")
        skills = await datamate.get_skills()
        return skills if skills else [
            {"name": "DataMate Agent", "description": "Autonomous data science agent"}
        ]
    except Exception as e:
        log.error("list_skills_failed", error=str(e))
        return [{"error": str(e)}]

@mcp.tool()
async def query_datamate_memory(
    query: str,
    top_k: int = 3  # Cap RAG to 3 chunks (~2000 tokens) for TTFT speed
) -> list:
    """
    Semantic search over DataMate's memory.
    
    Retrieves:
    - Past analyses on similar datasets
    - Previously learned patterns
    - Successful agent configurations
    
    Args:
        query: What to search for
        top_k: Number of results
    
    Returns:
        List of relevant memory entries
    """
    try:
        log.info("memory_query", query=query, top_k=top_k)
        results = await datamate.query_memory(query, top_k=top_k)
        return results
    except Exception as e:
        log.error("memory_query_failed", error=str(e))
        return [{"error": str(e)}]

@mcp.tool()
async def nemotron_improve_agent(
    agent_code: str,
    current_score: float,
    target_metric: str
) -> str:
    """
    Ask Nemotron 3 Ultra to improve agent code.
    
    This triggers the Evolution Loop (Phase 6).
    """
    try:
        log.info("nemotron_improve_requested", score=current_score)
        improved = await nemotron.improve_agent(agent_code, current_score, target_metric)
        return improved
    except Exception as e:
        log.error("nemotron_improve_failed", error=str(e))
        return f"Improvement failed: {str(e)}"

# ============================================================================
# RESOURCES (Static data Claude can query)
# ============================================================================

@mcp.resource("datamate://status")
async def datamate_status() -> str:
    """Health check: Is DataMate online?"""
    try:
        status = await datamate.get_status()
        if status.get("status") == "online":
            return "🟢 DataMate Online | Ready for tasks"
        return "🔴 DataMate Offline"
    except Exception:
        return "🔴 DataMate Unreachable"

@mcp.resource("datamate://memory-stats")
async def memory_stats() -> str:
    """Memory system statistics."""
    try:
        stats = await datamate.get_status()
        return f"""
Memory Statistics:
- Episodes recorded: {stats.get('episodes', 0)}
- Patterns learned: {stats.get('patterns', 0)}
- Memory size: {stats.get('memory_mb', 0)} MB
"""
    except Exception:
        return "Unable to fetch memory stats"

# ============================================================================
# ENTRYPOINT
# ============================================================================

async def main():
    """Start MCP Brain server."""
    log.info("syntera_mcp_starting")
    mcp.run(transport="stdio")

def run():
    import asyncio
    asyncio.run(main())

if __name__ == "__main__":
    run()
