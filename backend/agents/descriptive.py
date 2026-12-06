import pandas as pd
from typing import Dict, Any

class DescriptiveAnalyst:
    """Handles descriptive analytics like ranking, filtering, and aggregation."""
    
    def execute(self, df: pd.DataFrame, target_col: str, goal: str) -> Dict[str, Any]:
        print(f"\n[Descriptive Analyst] Analyzing goal: '{goal}' using measure: '{target_col}'...")
        insights = []
        
        # Determine sorting order based on goal keywords
        goal_lower = goal.lower() if goal else ""
        ascending = "lowest" in goal_lower or "worst" in goal_lower or "bottom" in goal_lower
        
        df_sorted_head = None
        display_cols = []
        if target_col and target_col in df.columns:
            if pd.api.types.is_numeric_dtype(df[target_col]):
                df_sorted = df.sort_values(by=target_col, ascending=ascending)
                df_sorted_head = df_sorted.head(5)
                # ... existing code ...
                
                cat_cols = df.select_dtypes(include=['object', 'string']).columns.tolist()
                display_cols = []
                for col in cat_cols:
                    if "name" in col.lower() or "id" in col.lower() or "title" in col.lower():
                        display_cols.append(col)
                if not display_cols and cat_cols:
                    display_cols = [cat_cols[0]]
                cols_to_show = display_cols + [target_col]
                display_cols = cols_to_show
                
                direction = "lowest" if ascending else "highest"
                insights.append(f"Top 5 records with {direction} {target_col}:")
                # Removed the ugly text-based loop so we can render it as a Rich Table later!
                
                total_val = df[target_col].sum()
                avg_val = df[target_col].mean()
                insights.append(f"Overall Total {target_col}: {total_val:,.2f}")
                insights.append(f"Overall Average {target_col}: {avg_val:,.2f}")
                
                group_col = None
                for col in cat_cols:
                    if col not in display_cols and df[col].nunique() < 20:
                        group_col = col
                        break
                        
                if group_col:
                    grouped = df.groupby(group_col)[target_col].sum().sort_values(ascending=False).head(3)
                    insights.append(f"Top 3 {group_col} by {target_col}:")
                    for k, v in grouped.items():
                        insights.append(f" - {k}: {v:,.2f}")
                        
            else:
                counts = df[target_col].value_counts().head(5)
                insights.append(f"Distribution of {target_col}:")
                for k, v in counts.items():
                    insights.append(f" - {k}: {v}")
                    
        else:
            insights.append("Could not determine a specific measure column to rank or aggregate.")
            
        return {
            "insights": insights,
            "target_column": target_col,
            "task_type": "Descriptive Analytics",
            "top_records": df_sorted_head,
            "display_cols": display_cols
        }
