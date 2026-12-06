import os
import sys
import importlib
import inspect
from .nemotron import NemotronOrchestrator
from .agent_creator import ValidationSuite

class AutonomousEvolutionLoop:
    def __init__(
        self, 
        agent_name: str, 
        orchestrator: NemotronOrchestrator = None, 
        metric: str = "accuracy", 
        max_iterations: int = 5, 
        convergence_threshold: float = 0.01
    ):
        self.agent_name = agent_name
        self.orchestrator = orchestrator or NemotronOrchestrator()
        self.validator = ValidationSuite()
        self.metric = metric
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        
        self.best_score = -float('inf')
        self.best_code = None

    def _get_agent_path(self, suffix: str = "") -> str:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        backend_dir = os.path.dirname(current_dir)
        return os.path.join(backend_dir, "agents", f"{self.agent_name}{suffix}.py")

    def _read_agent_code(self) -> str:
        with open(self._get_agent_path(), "r", encoding="utf-8") as f:
            return f.read()

    def _write_agent_code(self, code: str, suffix: str = ""):
        with open(self._get_agent_path(suffix), "w", encoding="utf-8") as f:
            f.write(code)

    def _backup_agent(self):
        import shutil
        path = self._get_agent_path()
        if os.path.exists(path):
            shutil.copy(path, self._get_agent_path("_backup"))

    def _load_agent(self, suffix: str = ""):
        module_name = f"backend.agents.{self.agent_name}{suffix}"
        if module_name in sys.modules:
            del sys.modules[module_name]
            
        module = importlib.import_module(module_name)
        
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ == module_name and hasattr(obj, 'execute'):
                return obj()
                
        raise ImportError(f"No valid agent class with execute() found in {module_name}")

    def _evaluate_candidate(self, code: str, *args, **kwargs) -> float:
        import concurrent.futures
        
        # Write candidate
        self._write_agent_code(code, "_candidate")
        cand_path = self._get_agent_path("_candidate")
        
        try:
            agent = self._load_agent("_candidate")
            
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = executor.submit(agent.execute, *args, **kwargs)
            try:
                score = future.result(timeout=10.0) # 10 second timeout for safety
                return score
            except concurrent.futures.TimeoutError:
                print(f"[EvolutionLoop] Candidate execution TIMED OUT. Rolling back.")
                return -float('inf')
            finally:
                executor.shutdown(wait=False)
        except Exception as e:
            print(f"[EvolutionLoop] Candidate execution crashed: {e}. Rolling back.")
            return -float('inf')
        finally:
            if os.path.exists(cand_path):
                os.remove(cand_path)

    def run(self, *args, **kwargs):
        print(f"\n[EvolutionLoop] Starting Autonomous Evolution for '{self.agent_name}'.")
        self.best_code = self._read_agent_code()
        
        # Evaluate current baseline
        try:
            baseline_agent = self._load_agent()
            self.best_score = baseline_agent.execute(*args, **kwargs)
            print(f"[EvolutionLoop] Baseline Score: {self.best_score:.4f}")
        except Exception as e:
            print(f"[EvolutionLoop] Baseline execution crashed: {e}")
            self.best_score = -float('inf')
            
        for iteration in range(1, self.max_iterations + 1):
            print(f"\n--- Iteration {iteration} ---")
            
            # Prompt Nemotron to Improve
            print(f"[EvolutionLoop] Asking Nemotron-3-Ultra to rewrite and optimize code...")
            improved_code = self.orchestrator.improve_agent(
                current_code=self.best_code,
                current_score=self.best_score,
                metric=self.metric
            )
            
            # Validate
            is_valid, reason = self.validator.run(improved_code)
            if not is_valid:
                print(f"[EvolutionLoop] Nemotron's rewrite failed syntax/safety checks: {reason}. Keeping previous best.")
                continue
                
            print(f"[EvolutionLoop] Improvement validated syntactically. Evaluating candidate...")
            
            new_score = self._evaluate_candidate(improved_code, *args, **kwargs)
            print(f"[EvolutionLoop] Candidate Score: {new_score:.4f}")
            
            # Check Rollback or Converge
            if new_score <= self.best_score:
                print(f"[EvolutionLoop] Score degraded or plateaued. Dropping candidate.")
                break
                
            improvement = new_score - self.best_score if self.best_score != -float('inf') else 1.0
            
            print(f"[EvolutionLoop] Candidate improved score by {improvement:.4f}. Deploying rewrite.")
            
            from backend.core.memory import semantic_memory
            domain = f"evolution_{self.agent_name}"
            semantic_memory.learn_pattern(domain, f"Iteration {iteration}: Score improved by {improvement:.4f}")
            
            self._backup_agent()
            self._write_agent_code(improved_code)
            self.best_score = new_score
            self.best_code = improved_code
            
            if improvement < self.convergence_threshold:
                print(f"[EvolutionLoop] Improvement is below threshold. Converged.")
                break
                
        print(f"\n[EvolutionLoop] Evolution Complete. Final Best Score: {self.best_score:.4f}")
        return self.best_score, self.best_code
