import sys
import os

project_root = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, project_root)

from backend.orchestration.swarm import SwarmOrchestrator
import json

print("Starting debug run...")
swarm = SwarmOrchestrator()
res = swarm.run_full_stack(["dataset_a.csv"])
print("\nFinal Results:")
print(json.dumps(res, indent=2))
