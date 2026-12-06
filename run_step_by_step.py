import sys
import os
import pandas as pd

project_root = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, project_root)

print("Loading DataMate...")
from backend.agents.datamate import DataMateAgent
print("Loading FeatureEngineer...")
from backend.agents.feature_engineer import FeatureEngineeringAgent
print("Loading ModelEvaluator...")
from backend.agents.model_evaluator import ModelEvaluationAgent
print("Loading BI...")
from backend.agents.bi_analyst import BusinessIntelligenceAgent

print("Loading dataset...")
df = pd.read_csv("dataset_a.csv")
target_col = df.columns[-1]

print("1. Cleaning...")
ds = DataMateAgent()
df_clean, _, _ = ds._data_quality_certification(["dataset_a.csv"])

print("2. Splitting...")
from sklearn.model_selection import train_test_split
is_float = pd.api.types.is_float_dtype(df_clean[target_col])
is_class = (df_clean[target_col].nunique() < 20) and not is_float
train_df, test_df = train_test_split(df_clean, test_size=0.2, random_state=42, stratify=df_clean[target_col] if is_class else None)

print("3. Feature Engineering...")
fe = FeatureEngineeringAgent()
fe_res = fe.execute(train_df, test_df, target_col)
X_train = fe_res['train_df'].drop(columns=[target_col])
y_train = fe_res['train_df'][target_col]
X_test = fe_res['test_df'].drop(columns=[target_col])
y_test = fe_res['test_df'][target_col]

print("4. Model Evaluation...")
me = ModelEvaluationAgent()
me_res = me.execute(X_train, X_test, y_train, y_test, is_class)

print("5. BI...")
bi = BusinessIntelligenceAgent()
bi_res = bi.execute(pd.concat([fe_res['train_df'], fe_res['test_df']]), me_res)

print("Done.")
print("Best:", me_res['name'])
print("Accuracy:", me_res['accuracy'])
print("Inflated:", me_res['metrics'].get('potentially_inflated'))
print("Conclusion:", bi_res['final_conclusion'])
