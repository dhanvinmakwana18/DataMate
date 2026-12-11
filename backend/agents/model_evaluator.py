import logging
import os
import warnings
from typing import Dict, Any, Optional

from backend.core.runtime_config import get_n_jobs

import numpy as np
import pandas as pd

# Ignore convergence warnings during hyperparameter tuning
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)
_XGB_DEVICE_CACHE: Optional[str] = None


def _get_xgb_device(row_count: int = 0) -> str:
    """Use CUDA only for datasets large enough to benefit from GPU execution (>= 5,000 rows)."""
    if row_count < 5000:
        return 'cpu'
    global _XGB_DEVICE_CACHE
    if _XGB_DEVICE_CACHE is None:
        try:
            import torch
            _XGB_DEVICE_CACHE = 'cuda' if torch.cuda.is_available() else 'cpu'
        except Exception:
            _XGB_DEVICE_CACHE = 'cpu'
    return _XGB_DEVICE_CACHE


class ModelEvaluationAgent:
    """
    An agent that automatically evaluates multiple machine learning algorithms
    for either classification or regression tasks, performing hyperparameter tuning
    and cross-validation to select the best model.
    """
    
    def __init__(self, fast_mode: bool = True, verbose: bool = False):
        self.fast_mode = fast_mode
        self.verbose = verbose or (os.getenv("DATAMATE_VERBOSE", "").strip().lower() in {"1", "true", "yes"})
        
    def _get_classification_models(self, fast_mode: Optional[bool] = None) -> dict:
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import (
            RandomForestClassifier,
            GradientBoostingClassifier,
            AdaBoostClassifier,
            ExtraTreesClassifier,
        )

        use_fast = self.fast_mode if fast_mode is None else fast_mode
        models = {
            'LogisticRegression': {
                'model': LogisticRegression(max_iter=1000),
                'params': {'C': [0.1, 1.0, 10.0], 'penalty': ['l2']}
            },
            'RandomForestClassifier': {
                'model': RandomForestClassifier(random_state=42, n_jobs=1),
                'params': {'n_estimators': [50, 100], 'max_depth': [None, 10]}
            },
        }
        try:
            from xgboost import XGBClassifier
            xgb_device = _get_xgb_device(getattr(self, '_current_row_count', 0))
            models['XGBoostClassifier'] = {
                'model': XGBClassifier(tree_method='hist', device=xgb_device, random_state=42, n_jobs=1),
                'params': {'n_estimators': [50, 100], 'learning_rate': [0.05, 0.1]}
            }
        except Exception:
            models['ExtraTreesClassifier'] = {
                'model': ExtraTreesClassifier(random_state=42, n_jobs=1),  # estimator stays serial; search layer owns parallelism
                'params': {'n_estimators': [50, 100], 'max_depth': [None, 10]}
            }

        if not use_fast:
            from sklearn.svm import SVC
            from sklearn.neighbors import KNeighborsClassifier
            from sklearn.tree import DecisionTreeClassifier
            from sklearn.naive_bayes import GaussianNB
            from sklearn.neural_network import MLPClassifier

            models.update({
                'GradientBoostingClassifier': {
                    'model': GradientBoostingClassifier(random_state=42),
                    'params': {'n_estimators': [50, 100], 'learning_rate': [0.01, 0.1, 0.2]}
                },
                'SVC': {
                    'model': SVC(probability=False, max_iter=1000, random_state=42),
                    'params': {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
                },
                'KNeighborsClassifier': {
                    'model': KNeighborsClassifier(),
                    'params': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']}
                },
                'DecisionTreeClassifier': {
                    'model': DecisionTreeClassifier(random_state=42),
                    'params': {'max_depth': [None, 5, 10, 20], 'min_samples_split': [2, 5, 10]}
                },
                'GaussianNB': {
                    'model': GaussianNB(),
                    'params': {'var_smoothing': np.logspace(0, -9, num=10)}
                },
                'MLPClassifier': {
                    'model': MLPClassifier(max_iter=200, early_stopping=True, random_state=42),
                    'params': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'alpha': [0.0001, 0.05]}
                },
                'AdaBoostClassifier': {
                    'model': AdaBoostClassifier(random_state=42),
                    'params': {'n_estimators': [50, 100], 'learning_rate': [0.1, 1.0]}
                },
                'ExtraTreesClassifier': {
                    'model': ExtraTreesClassifier(random_state=42, n_jobs=1),  # estimator stays serial; search layer owns parallelism
                    'params': {'n_estimators': [50, 100], 'max_depth': [None, 10, 20]}
                },
            })
        return models

    def _get_regression_models(self, fast_mode: Optional[bool] = None) -> dict:
        from sklearn.linear_model import Ridge, Lasso, ElasticNet
        from sklearn.ensemble import (
            RandomForestRegressor,
            GradientBoostingRegressor,
            AdaBoostRegressor,
            ExtraTreesRegressor,
        )

        use_fast = self.fast_mode if fast_mode is None else fast_mode
        models = {
            'Ridge': {
                'model': Ridge(),
                'params': {'alpha': [0.1, 1.0, 10.0]}
            },
            'RandomForestRegressor': {
                'model': RandomForestRegressor(random_state=42, n_jobs=1),
                'params': {'n_estimators': [50, 100], 'max_depth': [None, 10]}
            },
        }
        try:
            from xgboost import XGBRegressor
            xgb_device = _get_xgb_device(getattr(self, '_current_row_count', 0))
            models['XGBoostRegressor'] = {
                'model': XGBRegressor(tree_method='hist', device=xgb_device, random_state=42, n_jobs=1),
                'params': {'n_estimators': [50, 100], 'learning_rate': [0.05, 0.1]}
            }
        except Exception:
            models['ExtraTreesRegressor'] = {
                'model': ExtraTreesRegressor(random_state=42, n_jobs=1),  # estimator stays serial; search layer owns parallelism
                'params': {'n_estimators': [50, 100], 'max_depth': [None, 10]}
            }

        if not use_fast:
            from sklearn.svm import SVR
            from sklearn.neighbors import KNeighborsRegressor
            from sklearn.tree import DecisionTreeRegressor
            from sklearn.neural_network import MLPRegressor

            models.update({
                'Lasso': {
                    'model': Lasso(),
                    'params': {'alpha': [0.1, 1.0, 10.0]}
                },
                'ElasticNet': {
                    'model': ElasticNet(),
                    'params': {'alpha': [0.1, 1.0], 'l1_ratio': [0.2, 0.5, 0.8]}
                },
                'GradientBoostingRegressor': {
                    'model': GradientBoostingRegressor(random_state=42),
                    'params': {'n_estimators': [50, 100], 'learning_rate': [0.01, 0.1, 0.2]}
                },
                'SVR': {
                    'model': SVR(),
                    'params': {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
                },
                'KNeighborsRegressor': {
                    'model': KNeighborsRegressor(),
                    'params': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']}
                },
                'DecisionTreeRegressor': {
                    'model': DecisionTreeRegressor(random_state=42),
                    'params': {'max_depth': [None, 5, 10, 20], 'min_samples_split': [2, 5, 10]}
                },
                'MLPRegressor': {
                    'model': MLPRegressor(max_iter=200, early_stopping=True, random_state=42),
                    'params': {'hidden_layer_sizes': [(50,), (100,)], 'alpha': [0.0001, 0.05]}
                },
                'AdaBoostRegressor': {
                    'model': AdaBoostRegressor(random_state=42),
                    'params': {'n_estimators': [50, 100], 'learning_rate': [0.1, 1.0]}
                },
                'ExtraTreesRegressor': {
                    'model': ExtraTreesRegressor(random_state=42, n_jobs=1),  # estimator stays serial; search layer owns parallelism
                    'params': {'n_estimators': [50, 100], 'max_depth': [None, 10, 20]}
                },
            })
        return models

    def execute(
        self,
        X_train,
        X_test,
        y_train,
        y_test,
        is_classification: bool,
        fast_mode: Optional[bool] = None,
        time_ordered: bool = False,
    ) -> Dict[str, Any]:
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, average_precision_score, confusion_matrix, cohen_kappa_score,
            r2_score, mean_squared_error, mean_absolute_error,
        )
        from sklearn.model_selection import (
            RandomizedSearchCV, ParameterGrid, StratifiedKFold, KFold, TimeSeriesSplit,
        )
        from sklearn.preprocessing import LabelEncoder

        use_fast = self.fast_mode if fast_mode is None else fast_mode
        self._current_row_count = len(X_train) if hasattr(X_train, "__len__") else 0
        label_encoder = None
        label_mapping = None

        if is_classification:
            models = self._get_classification_models() if fast_mode is None else self._get_classification_models(fast_mode=use_fast)
            
            # Encode every classification target for consistent binary scoring
            # and XGBoost compatibility. Unknown held-out classes remain unknown
            # (-1) so they count as errors instead of being relabeled as majority.
            label_encoder = LabelEncoder()
            y_train = pd.Series(label_encoder.fit_transform(y_train), index=y_train.index)
            known_classes = set(label_encoder.classes_)
            y_test_encoded = [
                int(label_encoder.transform([value])[0]) if value in known_classes else -1
                for value in y_test
            ]
            y_test = pd.Series(y_test_encoded, index=y_test.index)
            label_mapping = {int(i): str(c) for i, c in enumerate(label_encoder.classes_)}
            label_mapping[-1] = "__unseen__"

            from backend.agents.imbalance_detector import ImbalanceDetector
            detector = ImbalanceDetector(minority_threshold=0.1)
            imbalance_info = detector.analyze(y_train)
            if imbalance_info['is_severe']:
                for config in models.values():
                    estimator = config['model']
                    if 'class_weight' in estimator.get_params():
                        estimator.set_params(class_weight='balanced')
                    elif len(y_train.unique()) == 2 and 'scale_pos_weight' in estimator.get_params():
                        counts = y_train.value_counts()
                        estimator.set_params(scale_pos_weight=float(counts.max() / counts.min()))
                scoring_metric = 'average_precision' if len(y_train.unique()) == 2 else 'f1_macro'
            else:
                scoring_metric = 'accuracy'

            cv = TimeSeriesSplit(n_splits=3) if time_ordered else StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        else:
            models = self._get_regression_models() if fast_mode is None else self._get_regression_models(fast_mode=use_fast)
            imbalance_info = {'is_severe': False, 'recommended_metric': 'r2'}
            cv = TimeSeriesSplit(n_splits=3) if time_ordered else KFold(n_splits=3, shuffle=True, random_state=42)
            scoring_metric = 'r2'

        best_model_name = None
        best_model = None
        best_score = -float('inf')  # We will use CV score or ROC-AUC for selection
        best_metrics = {}
        all_models = []
        failed_models = []

        # 1. Baseline Performance (Majority Class / Mean)
        baseline_metrics = {}
        if is_classification:
            majority_class = y_train.mode()[0]
            baseline_preds = [majority_class] * len(y_test)
            baseline_metrics['accuracy'] = accuracy_score(y_test, baseline_preds)
        else:
            try:
                y_train_num = pd.to_numeric(y_train, errors='coerce').fillna(0)
                mean_val = y_train_num.mean()
            except Exception:
                mean_val = 0
            baseline_preds = [mean_val] * len(y_test)
            try:
                baseline_metrics['r2'] = r2_score(y_test, baseline_preds) if len(y_test) >= 2 else None
                baseline_metrics['mse'] = mean_squared_error(y_test, baseline_preds)
            except Exception:
                baseline_metrics['r2'] = None
                baseline_metrics['mse'] = None

        max_iters = 2 if use_fast else 3
        # n_jobs is a setting (DATAMATE_N_JOBS env; default 1 in sandbox, -1 locally).
        # Estimators below keep n_jobs=1 so the search layer alone parallelizes.
        cv_n_jobs = get_n_jobs()
        for name, config in models.items():
            if self.verbose:
                print(f"Evaluating {name}...")
            from sklearn.pipeline import Pipeline
            from backend.agents.preprocessing import make_tabular_preprocessor

            # Raw-feature preprocessing is cloned inside every CV fold. This
            # prevents imputation/encoding statistics from validation folds
            # influencing model selection.
            estimator = Pipeline([
                ('preprocessor', make_tabular_preprocessor(X_train)),
                ('model', config['model']),
            ])
            param_distributions = {f"model__{key}": value for key, value in config['params'].items()}
            param_size = len(list(ParameterGrid(param_distributions)))
            n_iter = min(max_iters, param_size)

            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=param_distributions,
                n_iter=n_iter,
                cv=cv,
                scoring=scoring_metric,
                n_jobs=cv_n_jobs,
                random_state=42,
                error_score='raise',
            )
            
            try:
                search.fit(X_train, y_train)
                if not np.isfinite(search.best_score_):
                    raise ValueError("Cross-validation produced a non-finite score.")
                model = search.best_estimator_
                y_pred = model.predict(X_test)
                
                metrics = {}
                metrics['train_samples'] = len(X_train)
                metrics['test_samples'] = len(X_test)
                
                # Cross Validation Score derived directly from RandomizedSearchCV folds
                metrics['cv_score_mean'] = float(search.best_score_)
                metrics['cv_score_std'] = float(search.cv_results_['std_test_score'][search.best_index_])
                
                if is_classification:
                    acc = accuracy_score(y_test, y_pred)
                    metrics['accuracy'] = float(acc)
                    metrics['precision'] = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
                    metrics['recall'] = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
                    metrics['f1'] = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
                    metrics['f1_macro'] = float(f1_score(y_test, y_pred, average='macro', zero_division=0))
                    metrics['cohen_kappa'] = float(cohen_kappa_score(y_test, y_pred))
                    metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()
                    metrics['class_distribution'] = y_train.value_counts().to_dict()
                    
                    try:
                        if hasattr(model, "predict_proba"):
                            y_prob = model.predict_proba(X_test)
                            if len(np.unique(y_test)) > 2:
                                metrics['roc_auc'] = float(roc_auc_score(y_test, y_prob, multi_class='ovr'))
                                metrics['pr_auc'] = None
                            else:
                                metrics['roc_auc'] = float(roc_auc_score(y_test, y_prob[:, 1]))
                                metrics['pr_auc'] = float(average_precision_score(y_test, y_prob[:, 1]))
                        else:
                            metrics['roc_auc'] = None
                            metrics['pr_auc'] = None
                    except Exception:
                        metrics['roc_auc'] = None
                        metrics['pr_auc'] = None

                    # Select on training-fold CV only. Held-out metrics are never
                    # blended into model selection, and severe imbalance uses
                    # PR-AUC/F1-macro rather than deceptive raw accuracy.
                    selection_score = metrics['cv_score_mean']
                    
                    # Detect if accuracy is suspiciously high and variance is low
                    is_inflated = (metrics['accuracy'] > 0.98) and (metrics['cv_score_mean'] < 0.9)
                    metrics['potentially_inflated'] = bool(is_inflated)

                else:
                    metrics['r2'] = float(r2_score(y_test, y_pred)) if len(y_test) >= 2 else None
                    metrics['mse'] = float(mean_squared_error(y_test, y_pred))
                    metrics['mae'] = float(mean_absolute_error(y_test, y_pred))
                    from backend.agents.model_paradigm_selector import residual_diagnostics
                    metrics['residuals'] = residual_diagnostics(
                        np.asarray(y_test, dtype=float), np.asarray(y_pred, dtype=float)
                    )

                    selection_score = metrics['cv_score_mean']
                    
                    is_inflated = (metrics['r2'] is not None and metrics['r2'] > 0.98) and (metrics['cv_score_mean'] < 0.9)
                    metrics['potentially_inflated'] = bool(is_inflated)

                metrics['baseline_performance'] = baseline_metrics
                if scoring_metric == 'average_precision':
                    primary_test_score = metrics.get('pr_auc')
                elif scoring_metric == 'f1_macro':
                    primary_test_score = metrics.get('f1_macro')
                elif scoring_metric == 'accuracy':
                    primary_test_score = metrics.get('accuracy')
                else:
                    primary_test_score = metrics.get('r2')
                metrics['primary_test_score'] = primary_test_score

                if self.verbose:
                    print(f"{name} CV Score: {metrics['cv_score_mean']:.4f}, Test {scoring_metric}: {primary_test_score}")

                if selection_score > best_score:
                    best_score = selection_score
                    best_model_name = name
                    best_model = model
                    best_metrics = metrics
                    
                all_models.append({
                    'name': name,
                    'cv_score': metrics.get('cv_score_mean', 0.0),
                    'test_score': primary_test_score,
                    'metrics': metrics
                })

            except Exception as e:
                import traceback
                print(f"\n[MODEL ERROR DIAGNOSTIC] {name} evaluation failed.")
                failed_models.append({
                    'name': name,
                    'error': str(e),
                    'traceback': traceback.format_exc()
                })

        result = {
            'best_model': best_model,
            'name': best_model_name if best_model_name else "None",
            'metrics': best_metrics,
            'accuracy': best_metrics.get('accuracy', 0.0), # Maintained for legacy compatibility
            'test_score': best_metrics.get('primary_test_score'),
            'auc': best_metrics.get('roc_auc'),
            'all_models': all_models,
            'failed_models': failed_models,
            'label_mapping': label_mapping,
            'label_encoder': label_encoder,
            'task_type': 'Classification' if is_classification else 'Regression',
            'metric_name': scoring_metric,
            'imbalance_info': imbalance_info,
        }

        return result

    def execute_with_uncertainty(
        self,
        X_train,
        X_test,
        y_train,
        y_test,
        is_classification: bool,
        calibration_method: str = "auto",
        interval_method: str = "split_conformal",
        alpha: float = 0.1,
        calibration_size: float = 0.2,
        time_ordered: bool = False,
        fast_mode: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Opt-in uncertainty evaluation without changing baseline ``execute``."""
        from backend.core.uncertainty import evaluate_with_uncertainty
        return evaluate_with_uncertainty(
            self,
            X_train, X_test, y_train, y_test,
            is_classification=is_classification,
            calibration_method=calibration_method,
            interval_method=interval_method,
            alpha=alpha,
            calibration_size=calibration_size,
            time_ordered=time_ordered,
            fast_mode=fast_mode,
        )
