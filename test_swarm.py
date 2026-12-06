from backend.orchestration.swarm import SwarmOrchestrator

try:
    swarm = SwarmOrchestrator()
    print("Swarm init success")
    swarm.run_full_stack(["C:\\Users\\TONY\\Downloads\\high_revenue_customers_test.csv"], goal="Who are our high revenue customers?")
except Exception as e:
    import traceback
    traceback.print_exc()
