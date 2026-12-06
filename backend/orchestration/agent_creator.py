import ast
import os
from .nemotron import NemotronOrchestrator

class ValidationSuite:
    def run(self, code: str) -> tuple[bool, str]:
        """
        Validates the syntax and safety of the generated python code.
        Returns (is_valid, reason).
        """
        # 1. Check syntax
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"

        blocked_modules = {'os', 'subprocess', 'sys', 'shutil', 'requests', 'urllib', 'socket', 'dotenv', 'pathlib'}
        blocked_functions = {'eval', 'exec', 'open', '__import__', 'system', 'popen', 'environ'}

        # 2. Check for dangerous calls and imports
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, 'module', None) or (node.names[0].name if node.names else "")
                if any(b in mod for b in blocked_modules):
                    return False, f"Blocked import of sensitive/network module: {mod}"
            elif isinstance(node, ast.Call):
                func_id = None
                if isinstance(node.func, ast.Name):
                    func_id = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_id = node.func.attr
                
                if func_id in blocked_functions:
                    return False, f"Blocked execution of unsafe function: {func_id}"
            elif isinstance(node, ast.Attribute):
                if node.attr == 'environ':
                    return False, "Blocked access to os.environ (Secrets leak prevention)"
        
        return True, "Valid and safe"

class AgentCreatorAgent:
    def __init__(self, orchestrator: NemotronOrchestrator = None):
        self.orchestrator = orchestrator or NemotronOrchestrator()
        self.validator = ValidationSuite()

    def create_agent(self, specification: str, agent_name: str) -> bool:
        """
        Autonomous Agent Creation workflow.
        """
        print(f"\n[AgentCreator] Initiating creation of '{agent_name}' via Nemotron-3-Ultra...")
        for attempt in range(1, 4):
            print(f"[AgentCreator] Attempt {attempt} to generate code.")
            code = self.orchestrator.request_agent_generation(specification)
            
            is_valid, reason = self.validator.run(code)
            if is_valid:
                print(f"[AgentCreator] Code validation PASSED.")
                self.deploy_agent(code, agent_name)
                return True
            else:
                print(f"[AgentCreator] Code validation FAILED: {reason}. Asking Nemotron to retry...")
                # Could pass error logs here in a more advanced implementation
                
        print(f"[AgentCreator] Failed to generate a valid agent after 3 attempts.")
        return False

    def deploy_agent(self, code: str, agent_name: str):
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "agents", f"{agent_name}.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        print(f"[AgentCreator] Agent '{agent_name}' successfully deployed to {path}.")
