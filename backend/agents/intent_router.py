from typing import Dict, Any, List
import pandas as pd

class IntentRouter:
    """Routes analytical intent based on user goal and dataset schema."""
    
    def route(self, df: pd.DataFrame, goal: str) -> Dict[str, Any]:
        goal_lower = goal.lower() if goal else ""
        
        # 1. Descriptive Keywords
        descriptive_keywords = ['who', 'which', 'what', 'top', 'rank', 'summarize', 'average', 'total', 'count', 'show']
        is_descriptive = any(goal_lower.startswith(kw) or f" {kw} " in goal_lower for kw in descriptive_keywords)
        
        # 2. Predictive Keywords
        predictive_keywords = ['predict', 'forecast', 'estimate', 'future']
        is_predictive = any(kw in goal_lower for kw in predictive_keywords)
        
        # 3. Clustering Keywords
        clustering_keywords = ['group', 'segment', 'cluster', 'discover']
        is_clustering = any(kw in goal_lower for kw in clustering_keywords)
        
        # Resolve target hint if any
        matched_cols = []
        for col in df.columns:
            if col.lower() in goal_lower:
                matched_cols.append(col)
                
        # Substring/keyword match
        for col in df.columns:
            if col not in matched_cols:
                col_words = set(col.lower().replace('_', ' ').split())
                goal_words = set(goal_lower.split())
                if col_words.intersection(goal_words):
                    matched_cols.append(col)
                    
        target_col = None
        if matched_cols:
            # If asking for revenue/top, prioritize numeric
            if "revenue" in goal_lower or "top" in goal_lower:
                for col in matched_cols:
                    if pd.api.types.is_numeric_dtype(df[col]):
                        target_col = col
                        break
            
            if not target_col:
                target_col = matched_cols[0]
                
        # Heuristic routing
        if is_predictive or "predict" in goal_lower or "classify" in goal_lower:
            intent = "predictive"
            requires_ml = True
        elif is_clustering:
            intent = "clustering"
            requires_ml = True
        elif is_descriptive or not goal:
            # Default to descriptive if asking a 'who/what/which' question
            intent = "descriptive"
            requires_ml = False
        else:
            intent = "predictive"
            requires_ml = True
            
        return {
            "intent": intent,
            "business_question": goal or "Analyze the dataset.",
            "target_column": target_col,
            "requires_supervised_ml": requires_ml
        }
