from backend.cli.utils.dependency import get_intelligence_core
from backend.intelligence.contracts import TaskComplexity
import re

class NemotronOrchestrator:
    """
    Orchestrates autonomous agent generation and evolution loops.
    """
    
    def __init__(self):
        self.core = get_intelligence_core()

    def _extract_code(self, response_text: str) -> str:
        # Sometimes models wrap code in ```python ... ``` even if told not to.
        match = re.search(r"```python(.*?)```", response_text, re.DOTALL)
        if match:
            return match.group(1).strip()
        match = re.search(r"```(.*?)```", response_text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return response_text.strip()

    def request_agent_generation(self, specification: str) -> str:
        """
        Prompts Nemotron 3 Ultra to write a complete Python class for a new agent.
        """
        system = "You are a senior elite backend engineer for an autonomous AGI system. Output ONLY raw Python code."
        prompt = (
            f"Write a complete Python class for a new agent based on the following specification:\n"
            f"{specification}\n\n"
            f"Requirements:\n"
            f"- Output ONLY raw Python code. Do not include any markdown formatting, backticks, or explanations.\n"
            f"- The class MUST have an execute() method."
        )
        # Use our updated IntelligenceCore routing which is hardcoded to Nemotron API
        res = self.core.generate(prompt=prompt, system_prompt=system, complexity=TaskComplexity.COMPLEX)
        return self._extract_code(res.content)

    def improve_agent(self, current_code: str, current_score: float, metric: str) -> str:
        """
        Prompts Nemotron 3 Ultra to refactor and optimize the agent's code.
        """
        system = "You are an elite code optimization engine. Rewrite the code to strictly improve performance. Output ONLY raw Python code."
        prompt = (
            f"Refactor and optimize the following agent code to improve the metric '{metric}'.\n"
            f"The current score for this metric is {current_score}.\n\n"
            f"Current Code:\n{current_code}\n\n"
            f"Requirements:\n"
            f"- Output ONLY raw Python code. Do not include any markdown formatting, backticks, or explanations.\n"
            f"- Preserve the execute() method signature."
        )
        res = self.core.generate(prompt=prompt, system_prompt=system, complexity=TaskComplexity.COMPLEX)
        return self._extract_code(res.content)
