import os
import sys

# Ensure backend is in path
backend_dir = os.path.join(os.path.abspath(os.path.dirname(__file__)), "backend")
sys.path.insert(0, backend_dir)

from orchestration.evolution import AutonomousEvolutionLoop
from orchestration.nemotron import NemotronOrchestrator

# 1. Create a poorly optimized dummy agent
dummy_code = """
class DummyMathAgent:
    def execute(self, dataset, target_col=None):
        # Goal: Calculate the exact sum of the dataset elements.
        # The score is the negative absolute error (0 is perfect, -100 is terrible).
        expected = sum(dataset)
        
        # INTENTIONALLY BAD IMPLEMENTATION
        # Instead of calculating the sum, it just guesses 10.
        prediction = 10 
        
        error = abs(expected - prediction)
        return -float(error)
"""

agents_dir = os.path.join(os.path.abspath(os.path.dirname(__file__)), "backend", "agents")
os.makedirs(agents_dir, exist_ok=True)
agent_path = os.path.join(agents_dir, "dummy_math_agent.py")

with open(agent_path, "w", encoding="utf-8") as f:
    f.write(dummy_code.strip())

print("--- Phase 6 Test: Autonomous Evolution Loop ---")
print("1. Deployed initial 'DummyMathAgent' (Hardcoded to predict 10).")

# 2. Setup the test dataset
test_dataset = [50, 25, 25]  # True sum is 100

# 3. Run the Evolution Loop
try:
    print(f"2. Initiating Evolution Loop. Dataset True Sum = {sum(test_dataset)}")
    
    orchestrator = NemotronOrchestrator()
    loop = AutonomousEvolutionLoop(
        agent_name="dummy_math_agent",
        orchestrator=orchestrator,
        metric="Negative Absolute Error (closer to 0 is better)",
        max_iterations=3,
        convergence_threshold=0.5 # Stop if improvement is less than 0.5
    )
    
    final_score, final_code = loop.run(dataset=test_dataset, target_col=None)
    
    print("\n--- TEST COMPLETE ---")
    print(f"Final Score: {final_score}")
    print("Final Evolved Code:\n")
    print(final_code)
    
except Exception as e:
    print(f"\n[Error] Test failed: {e}")
