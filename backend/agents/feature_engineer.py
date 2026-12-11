import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, KBinsDiscretizer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
import logging

class FeatureEngineeringAgent:
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def _impute_missing(self, train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str):
        train_df = train_df.copy()
        test_df = test_df.copy()
        
        num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = train_df.select_dtypes(include=['object', 'category']).columns.tolist()

        if target_col in num_cols: num_cols.remove(target_col)
        if target_col in cat_cols: cat_cols.remove(target_col)

        if num_cols:
            imputer = SimpleImputer(strategy='mean')
            train_df[num_cols] = imputer.fit_transform(train_df[num_cols])
            test_df[num_cols] = imputer.transform(test_df[num_cols])
        
        if cat_cols:
            imputer = SimpleImputer(strategy='most_frequent')
            train_df[cat_cols] = imputer.fit_transform(train_df[cat_cols])
            test_df[cat_cols] = imputer.transform(test_df[cat_cols])
            
        return train_df, test_df

    def execute(self, train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str) -> dict:
        """
        Executes feature engineering on train and test data separately to prevent leakage.
        """
        if target_col not in train_df.columns:
            raise ValueError(f"Target column '{target_col}' not found.")
            
        self.logger.info("Starting feature engineering (Leakage-Free)...")
        
        # 1. Handle missing values
        train_clean, test_clean = self._impute_missing(train_df, test_df, target_col)
        
        from backend.core.memory import semantic_memory
        domain = "feature_engineering"
        recommendation = semantic_memory.recommend_approach(domain)
        self.logger.info(f"Semantic Memory Recommendation: {recommendation}")
        
        features_added = []
        from sklearn.preprocessing import LabelEncoder
        
        # 0. Encode Categorical Strings (CRITICAL BUG FIX for Scikit-Learn)
        cat_cols = train_clean.select_dtypes(include=['object', 'category']).columns.tolist()
        if target_col in cat_cols: cat_cols.remove(target_col)
        
        for col in cat_cols:
            le = LabelEncoder()
            # Convert to string and fill NaNs to prevent encoder crashes
            train_clean[col] = train_clean[col].astype(str).fillna('Missing')
            test_clean[col] = test_clean[col].astype(str).fillna('Missing')
            
            # Fit on train only. Test-only categories are mapped to a dedicated
            # unknown sentinel instead of being included in the fitted encoder.
            le.fit(train_clean[col])
            mapping = {label: index for index, label in enumerate(le.classes_)}
            train_clean[col] = train_clean[col].map(mapping).astype(int)
            test_clean[col] = test_clean[col].map(mapping).fillna(-1).astype(int)
            features_added.append(f"{col}_encoded")
            
        num_cols = train_clean.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in num_cols: num_cols.remove(target_col)
            
        # 2. Add Polynomial/Interaction Features
        if len(num_cols) > 0:
            poly_cols = num_cols[:min(5, len(num_cols))]
            poly = PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)
            
            try:
                # Fit on train, transform on both
                poly.fit(train_clean[poly_cols])
                poly_feature_names = poly.get_feature_names_out(poly_cols)
                new_features_idx = [i for i, name in enumerate(poly_feature_names) if name not in poly_cols]
                new_poly_names = [poly_feature_names[i] for i in new_features_idx]
                
                if new_poly_names:
                    train_poly = pd.DataFrame(poly.transform(train_clean[poly_cols])[:, new_features_idx], columns=new_poly_names, index=train_clean.index)
                    train_clean = pd.concat([train_clean, train_poly], axis=1)
                    
                    test_poly = pd.DataFrame(poly.transform(test_clean[poly_cols])[:, new_features_idx], columns=new_poly_names, index=test_clean.index)
                    test_clean = pd.concat([test_clean, test_poly], axis=1)
                    
                    features_added.extend(new_poly_names)
            except Exception as e:
                self.logger.warning(f"Could not compute polynomial features: {e}")
        
        # 3. Binning for Continuous Features
        if len(num_cols) > 0:
            bin_cols = num_cols[:min(3, len(num_cols))]
            kbins = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='uniform')
            
            try:
                # Fit on train, transform on both
                kbins.fit(train_clean[bin_cols])
                binned_names = [f"{col}_binned" for col in bin_cols]
                
                train_binned = pd.DataFrame(kbins.transform(train_clean[bin_cols]), columns=binned_names, index=train_clean.index)
                train_clean = pd.concat([train_clean, train_binned], axis=1)
                
                test_binned = pd.DataFrame(kbins.transform(test_clean[bin_cols]), columns=binned_names, index=test_clean.index)
                test_clean = pd.concat([test_clean, test_binned], axis=1)
                
                features_added.extend(binned_names)
            except Exception as e:
                self.logger.warning(f"Could not compute binned features: {e}")

        # 4. Feature Importance using Random Forest (on Train only)
        X = train_clean.select_dtypes(include=[np.number]).drop(columns=[target_col], errors='ignore')
        y = train_clean[target_col]
        
        importance_dict = {}
        if not X.empty:
            if pd.api.types.is_numeric_dtype(y) and len(y.unique()) > 20:
                rf = RandomForestRegressor(n_estimators=50, random_state=42)
            else:
                rf = RandomForestClassifier(n_estimators=50, random_state=42)
                if y.dtype == 'object' or y.dtype.name == 'category':
                    y = y.astype('category').cat.codes
                    
            try:
                X_clean = X.fillna(0)
                # Prevent massive OOM errors on large datasets (e.g., 60GB allocation) by sampling
                if len(X_clean) > 10000:
                    sample_idx = X_clean.sample(n=10000, random_state=42).index
                    X_clean = X_clean.loc[sample_idx]
                    y = y.loc[sample_idx]
                
                rf.fit(X_clean, y)
                importances = rf.feature_importances_
                importance_dict = dict(zip(X_clean.columns, importances))
                importance_dict = dict(sorted(importance_dict.items(), key=lambda item: item[1], reverse=True))
            except Exception as e:
                print(f"Could not compute feature importance: {e}")
                self.logger.warning(f"Could not compute feature importance: {e}")

        top_n = min(10, len(importance_dict))
        optimal_features = list(importance_dict.keys())[:top_n]

        result = {
            'train_df': train_clean,
            'test_df': test_clean,
            'features_added': features_added,
            'importance': importance_dict,
            'optimal_features': optimal_features
        }
        
        pattern = {"features_added_count": len(features_added), "top_feature": optimal_features[0] if optimal_features else None}
        semantic_memory.learn_pattern(domain, pattern)
        
        return result
