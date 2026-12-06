import os
from pathlib import Path
from typing import Tuple

from backend.intelligence.core import IntelligenceCore
from backend.intelligence.contracts import TaskComplexity
from backend.intelligence.patterns import FabricPatternManager
from backend.core.self_coder import SelfCoder

class MetaAgent:
    """
    The core of Syntera's Self-Evolution Engine.
    Monitors agent performance, diagnoses failures, and rewrites their source code dynamically.
    """
    def __init__(self, core: IntelligenceCore):
        self.core = core
        self.self_coder = SelfCoder(core)
        
    def evolve_agent(self, agent_path: Path, feedback: str) -> Tuple[bool, str]:
        """
        Reads the target agent's code, applies the feedback, and rewrites the source code.
        """
        if not agent_path.exists():
            return False, f"Agent file not found: {agent_path}"
            
        current_code = agent_path.read_text(encoding="utf-8")
        
        # 1. Retrieve the optimal Fabric pattern for code evolution
        system_prompt = FabricPatternManager.get_pattern("improve_code")
        if "expert Python" not in system_prompt:
            # Fallback if pattern wasn't cached/found
            system_prompt = (
                "You are an Artificial Super Intelligence architect. "
                "Your job is to read the provided Python code and the execution feedback, "
                "and rewrite the entire file to resolve the bottlenecks or failures. "
                "Output ONLY the new Python code inside a markdown block. Maintain all existing imports unless obsolete."
            )
            
        # 2. Construct the evolutionary prompt
        evolution_prompt = f"""
TARGET FILE: {agent_path.name}

CURRENT SOURCE CODE:
```python
{current_code}
```

EXECUTION FEEDBACK / PERFORMANCE BOTTLENECK:
{feedback}

TASK:
Rewrite the source code to resolve the bottleneck and improve performance.
Return the COMPLETE refactored code in a single markdown code block.
"""

        print(f"[MetaAgent] Triggering evolution for {agent_path.name}...")
        
        # 3. Call the Intelligence Core to evolve the code
        res = self.core.generate(
            prompt=evolution_prompt,
            system_prompt=system_prompt,
            complexity=TaskComplexity.COMPLEX
        )
        
        if not res.success:
            return False, f"Evolution failed: {res.error}"
            
        # 4. Extract and apply the new code
        new_code = self.self_coder._extract_code(res.content)
        
        if not new_code or len(new_code) < 50:
            return False, "Evolution failed: Extracted code was empty or too small."
            
        # 5. Overwrite the agent's source code
        agent_path.write_text(new_code, encoding="utf-8")
        
        # 6. Attempt formatting
        try:
            import subprocess
            subprocess.run(["black", str(agent_path)], capture_output=True)
        except Exception:
            pass
            
        return True, "Agent successfully evolved and rewritten."
        
    def create_new_agent(self, mission: str, target_name: str) -> Tuple[bool, str]:
        """
        Dynamically generates a completely new agent based on a mission prompt.
        """
        print(f"[MetaAgent] Architecting new agent: {target_name}.py...")
        try:
            agent_path, test_path, status = self.self_coder.generate_agent(mission, target_name)
            return True, f"New agent created at {agent_path}"
        except Exception as e:
            return False, str(e)
