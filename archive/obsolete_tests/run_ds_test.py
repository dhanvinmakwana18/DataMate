import pandas as pd
from backend.agents.data_scientist import DataScientistAgent
import json
import os
import traceback

try:
    print('Generating dummy data...')
    data = {
        'id': range(1, 101),
        'age': [25, 30, 35, 40, 45, 50, 55, 60, None, 70] * 10,
        'income': [50000, 60000, 70000, 80000, 90000, 100000, 110000, 120000, 130000, 140000] * 10,
        'category': ['A', 'B', 'A', 'B', 'A', 'B', 'A', 'B', 'A', 'B'] * 10,
        'score': [1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9, 10.0] * 10
    }
    df = pd.DataFrame(data)
    os.makedirs('artifacts', exist_ok=True)
    csv_path = 'artifacts/dummy_test_data.csv'
    df.to_csv(csv_path, index=False)

    print('Initializing Agent...')
    agent = DataScientistAgent()
    print('Running Analysis...')
    result = agent.analyze([csv_path], 'Predict customer score based on age and income.')
    
    print('\n--- Result ---')
    print(json.dumps(result, indent=2, default=str))
except Exception as e:
    print('--- ERROR TRACEBACK ---')
    traceback.print_exc()
