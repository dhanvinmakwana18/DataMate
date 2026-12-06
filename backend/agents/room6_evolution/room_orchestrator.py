"""
Room 6 (Evolution & Creation) - Room Orchestrator
Coordinates Agents 26 to 29:
- Agent 26: AgentCreatorAgent (drafts reviewable agent specifications; spec only, no auto-deploy)
- Agent 27: TaskComplexityAgent (labels tasks simple/medium/complex for model routing)
- Agent 28: AgentOptimizerAgent (reviews single-agent logs and Room 5 evidence for prompt/parameter tuning)
- Agent 29: SafetyValidatorAgent (static AST safety gate blocking shell calls, unapproved network, and writes outside outputs/)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend.agents.room6_evolution.agent_creator_agent import AgentCreatorAgent
from backend.agents.room6_evolution.task_complexity_agent import TaskComplexityAgent
from backend.agents.room6_evolution.agent_optimizer_agent import AgentOptimizerAgent
from backend.agents.room6_evolution.safety_validator_agent import SafetyValidatorAgent


class DataEvolutionRoom:
    """
    Room 6: Evolution & Creation Department Orchestrator.
    Coordinates task complexity routing, specialist agent spec drafting,
    single-agent log optimization, and static AST code safety validation.
    All evolution outputs require human review and never auto-modify production code.
    """

    def __init__(self, allowed_domains: Optional[List[str]] = None):
        self.creator_agent = AgentCreatorAgent()
        self.complexity_agent = TaskComplexityAgent()
        self.optimizer_agent = AgentOptimizerAgent()
        self.safety_agent = SafetyValidatorAgent(allowed_domains=allowed_domains)

    def execute(
        self,
        request: str,
        domain: str = "general",
        agent_logs: Optional[Union[List[Dict[str, Any]], str, Path]] = None,
        target_agent: Optional[str] = None,
        evolution_suggestions: Optional[List[Dict[str, Any]]] = None,
        candidate_code: Optional[str] = None,
        allowed_domains: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the Room 6 Evolution & Creation workflow:
        1. Classify task/request complexity (Agent 27: TaskComplexityAgent)
        2. Draft a structured agent specification for human review (Agent 26: AgentCreatorAgent)
        3. Review single-agent logs / Room 5 failure patterns if provided (Agent 28: AgentOptimizerAgent)
        4. Validate candidate Python code via static AST checks if provided (Agent 29: SafetyValidatorAgent)
        """
        if not isinstance(request, str) or not request.strip():
            raise ValueError("DataEvolutionRoom requires a non-empty 'request' string.")

        agents_executed: List[str] = []

        # 1. Task Complexity Assessment (Agent 27)
        comp_res = self.complexity_agent.execute(task_description=request)
        agents_executed.append(self.complexity_agent.name)

        # 2. Agent Specification Drafting (Agent 26 — connects to Agent 27 output)
        spec_res = self.creator_agent.execute(
            request=request,
            domain=domain,
            complexity_assessment=comp_res["output"],
        )
        agents_executed.append(self.creator_agent.name)

        # 3. Single-Agent Log Optimization (Agent 28 — optional when logs provided)
        opt_output: Optional[Dict[str, Any]] = None
        if agent_logs is not None:
            opt_res = self.optimizer_agent.execute(
                agent_logs=agent_logs,
                target_agent=target_agent,
                evolution_suggestions=evolution_suggestions,
            )
            opt_output = opt_res["output"]
            agents_executed.append(self.optimizer_agent.name)

        # 4. Static AST Safety Validation Gate (Agent 29 — optional when candidate_code provided)
        safety_output: Optional[Dict[str, Any]] = None
        if candidate_code is not None:
            safety_res = self.safety_agent.execute(
                code=candidate_code,
                allowed_domains=allowed_domains,
            )
            safety_output = safety_res["output"]
            agents_executed.append(self.safety_agent.name)

        return {
            "status": "SUCCESS",
            "complexity": comp_res["output"],
            "agent_spec": spec_res["output"],
            "optimization": opt_output,
            "safety_validation": safety_output,
            "agents_executed": agents_executed,
            "auto_deploy": False,
            "human_review_required": True,
        }


# Alias for naming consistency
EvolutionRoom = DataEvolutionRoom
