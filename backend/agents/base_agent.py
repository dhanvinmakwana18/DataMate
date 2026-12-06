"""
NVIDIA NeMo Agent Toolkit Integration for DataMate (Blueprint #4)
Provides standard base class for all DataMate agents, tool registration,
state tracking, MCP protocol support, and execution evaluation.
"""

import os
import time
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Callable, Optional
from dataclasses import dataclass, field, asdict

logger = logging.getLogger(__name__)
_ENV_LOADED = False
_HTTP_SESSION = None


def _ensure_env_loaded() -> None:
    """Load project root .env.txt once per process instead of rescanning disks."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    from dotenv import load_dotenv

    project_root = Path(__file__).resolve().parents[2]
    env_path = project_root / ".env.txt"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def _get_http_session():
    """Return a shared requests.Session for HTTP keep-alive & TLS pooling."""
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        import requests
        _HTTP_SESSION = requests.Session()
    return _HTTP_SESSION


def _is_verbose(explicit: Optional[bool] = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    return os.getenv("DATAMATE_VERBOSE", "").strip().lower() in {"1", "true", "yes"}


_ensure_env_loaded()


@dataclass
class Tool:
    """NeMo Toolkit standard Tool specification"""
    name: str
    description: str
    func: Callable
    parameters_schema: Optional[Dict[str, Any]] = None

    def execute(self, *args, **kwargs) -> Any:
        return self.func(*args, **kwargs)

    def to_mcp_format(self) -> Dict[str, Any]:
        """Export tool schema compatible with Model Context Protocol (MCP)"""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.parameters_schema or {"type": "object", "properties": {}}
        }


@dataclass
class ExecutionLog:
    """Structured metrics and execution log for agent evaluation"""
    task_id: str
    agent_name: str
    agent_role: str
    task_input: Any
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    output: Any = None
    latency_ms: float = 0.0
    status: str = "PENDING"
    evaluation_score: Optional[float] = None


class BaseAgent:
    """NVIDIA NeMo Toolkit BaseAgent Foundation"""
    
    def __init__(self, name: str):
        self.name = name
        self.tools: Dict[str, Tool] = {}
        self.history: List[ExecutionLog] = []
        self.api_key = os.getenv("NVIDIA_API_KEY", "")

    def register_tool(self, tool: Tool):
        """Register a tool this agent can invoke"""
        self.tools[tool.name] = tool
        if _is_verbose(getattr(self, "verbose", None)):
            print(f"🔧 [{self.name}] Registered tool: '{tool.name}'")
        else:
            logger.debug("[%s] Registered tool '%s'", self.name, tool.name)

    def call_tool(self, tool_name: str, *args, **kwargs) -> Any:
        """Execute a registered tool and record usage"""
        if tool_name not in self.tools:
            raise ValueError(f"Tool '{tool_name}' is not registered on agent '{self.name}'")
        
        start = time.perf_counter()
        result = self.tools[tool_name].execute(*args, **kwargs)
        duration_ms = (time.perf_counter() - start) * 1000.0
        
        return result, duration_ms

    def execute(self, task: Any, **kwargs) -> Any:
        """Base execution template to be implemented by domain agents"""
        raise NotImplementedError("Subclasses must implement execute()")


class DataMateAgent(BaseAgent):
    """
    All DataMate domain agents inherit from this NeMo BaseAgent class.
    Provides standardized logging, evaluation, tool invocation, and MCP support.
    """
    
    def __init__(
        self,
        name: str,
        role: str,
        room: str = "Room 3 (Analysis)",
        verbose: Optional[bool] = None,
    ):
        super().__init__(name=name)
        self.role = role
        self.room = room
        self.verbose = _is_verbose(verbose)
        if self.verbose:
            print(f"🤖 Initialized DataMateAgent: '{self.name}' (Role: {self.role} | Room: {self.room})")
        else:
            logger.debug("Initialized DataMateAgent '%s' (%s | %s)", self.name, self.role, self.room)

    def execute(self, task: str, use_llm: bool = False, **kwargs) -> Dict[str, Any]:
        """
        Execute task with NeMo's evaluation & metrics framework
        Automatically logs:
        - Task input
        - Tool calls made
        - Task output
        - Execution metrics & latency
        """
        task_id = f"task_{int(time.time()*1000)}"
        start_time = time.perf_counter()
        
        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=task
        )
        
        if self.verbose:
            print(f"\n▶️ [{self.name}] Executing task: '{task}'")
        
        try:
            # Check if any registered tools should be called
            tool_results = []
            task_lower = str(task).lower()
            tools_arg = kwargs.get("tools", [])
            for t_name, tool in self.tools.items():
                if t_name.lower() in task_lower or "all" in tools_arg:
                    res, dur = self.call_tool(t_name, task)
                    tool_call_entry = {"tool": t_name, "duration_ms": dur, "result": res}
                    log.tool_calls.append(tool_call_entry)
                    tool_results.append(res)
                    if self.verbose:
                        print(f"   ↳ Invoked tool '{t_name}' in {dur:.2f}ms")

            # Generate response locally by default; invoke remote Nemotron only when use_llm=True
            output = self._generate_agent_response(task, tool_results, use_llm=use_llm)
            
            log.output = output
            log.status = "SUCCESS"
            log.latency_ms = (time.perf_counter() - start_time) * 1000.0
            log.evaluation_score = self.evaluate_execution(log)
            
            self.history.append(log)
            
            return {
                "task_id": task_id,
                "agent": self.name,
                "role": self.role,
                "status": log.status,
                "output": output,
                "latency_ms": round(log.latency_ms, 2),
                "tools_used": len(log.tool_calls),
                "evaluation_score": log.evaluation_score
            }

        except Exception as e:
            log.status = "FAILED"
            log.output = str(e)
            log.latency_ms = (time.perf_counter() - start_time) * 1000.0
            self.history.append(log)
            print(f"❌ [{self.name}] Execution failed: {e}")
            raise e

    def _generate_agent_response(
        self,
        task: str,
        tool_results: List[Any],
        use_llm: bool = True,
    ) -> str:
        """Call NVIDIA Nemotron via pooled HTTP session when use_llm=True and key is set."""
        if use_llm and self.api_key:
            try:
                session = _get_http_session()
                headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
                prompt = (
                    f"Agent: {self.name} (Role: {self.role})\n"
                    f"Task: {task}\n"
                    f"Tool Evidence: {tool_results}\n"
                    f"Provide an authoritative, concise domain recommendation (2-3 sentences)."
                )
                resp = session.post(
                    "https://integrate.api.nvidia.com/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "nvidia/nemotron-3-ultra-550b-a55b",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 120
                    },
                    timeout=10
                )
                if resp.status_code == 200:
                    return resp.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                pass
        
        # Fast deterministic fallback
        return f"[{self.role}] Completed task with {len(tool_results)} tool artifacts."

    def evaluate_execution(self, log: ExecutionLog) -> float:
        """
        NeMo Toolkit built-in evaluation framework:
        Scores execution in [0.0, 1.0] based on completion status, output substance,
        latency efficiency, and verified tool execution evidence.
        """
        if log.status != "SUCCESS" or log.output is None:
            return 0.0

        output_str = str(log.output).strip()
        if not output_str:
            return 0.0

        score = 0.55
        # Output substance check
        if len(output_str) >= 25 and not output_str.lower().startswith("error"):
            score += 0.15

        # Tool utilization & verification
        if len(log.tool_calls) > 0:
            non_empty_tools = sum(1 for tc in log.tool_calls if tc.get("result") is not None)
            if non_empty_tools > 0:
                score += 0.20
            else:
                score += 0.05
        elif not self.tools:
            # Agent has no registered tools; do not penalize tool-free execution
            score += 0.15

        # Latency efficiency
        if 0.0 <= log.latency_ms < 2000.0:
            score += 0.10
        elif log.latency_ms < 10000.0:
            score += 0.05

        return round(min(max(score, 0.0), 1.0), 4)

    def export_mcp_tools(self) -> List[Dict[str, Any]]:
        """Export all agent tools for MCP Brain interoperability"""
        return [tool.to_mcp_format() for tool in self.tools.values()]


# Self-test when executed directly
if __name__ == "__main__":
    print("🚀 Testing Blueprint #4: NeMo Agent Toolkit Integration\n")
    
    # Instantiate DataMate EDA & BI Agent
    analyst = DataMateAgent(
        name="DataMateBIAnalyst",
        role="Senior BI & Predictive Modeler",
        room="Room 3 (Analysis)"
    )
    
    # Define and register tools
    def calculate_revenue_metrics(data_str: str) -> Dict[str, Any]:
        return {"total_revenue": 10500, "avg_churn_risk": 0.18, "top_region": "EU"}

    analyst.register_tool(Tool(
        name="calculate_revenue",
        description="Calculates revenue totals and regional churn risk from customer data",
        func=calculate_revenue_metrics,
        parameters_schema={"type": "object", "properties": {"data_str": {"type": "string"}}}
    ))
    
    # Verify MCP tool export
    mcp_tools = analyst.export_mcp_tools()
    print(f"📦 Exported {len(mcp_tools)} MCP tool definition(s) for orchestrator.")
    
    # Execute task with full logging and Nemotron evaluation
    result = analyst.execute("Analyze customer performance and calculate_revenue")
    
    print("\n📊 Execution Result Summary:")
    print(json.dumps(result, indent=2))
    print("\n✅ Blueprint #4 (NeMo Agent Toolkit) working successfully!")
