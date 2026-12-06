import pandas as pd
import numpy as np

# Dataset A
dfA = pd.DataFrame({'f1': np.random.rand(100), 'f2': np.random.rand(100), 'target': np.random.randint(0, 2, 100)})
dfA.to_csv('dataset_a.csv', index=False)

# Dataset B (Add missing values and noise so it scores worse)
dfB = dfA.copy()
dfB.loc[0:20, 'f1'] = np.nan
dfB['target'] = np.random.randint(0, 2, 100) # Pure noise, model will fail
dfB.to_csv('dataset_b.csv', index=False)
