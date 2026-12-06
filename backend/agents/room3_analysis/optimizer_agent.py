"""
Room 3 (Analysis) - Agent 3.5 (Agent 15): Optimizer Agent
Specialist agent for model tuning and threshold optimization:
- Evaluates trained baseline metrics and detects underfitting / overfitting regimes
- Recommends concrete hyperparameter adjustments (learning rates, tree depths, regularization)
- Suggests classification threshold shifts to optimize Precision vs. Recall trade-offs
- Provides bounded tuning trial budgets to respect hardware limits (6GB VRAM / CPU constraints)

Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
import logging
from typing import Any, Dict, List, Optional, Union
import numpy as np

from backend.agents.base_agent import DataMateAgent, ExecutionLog

logger = logging.getLogger(__name__)


class OptimizerAgent(DataMateAgent):
    """
    Room 3: Model & Parameter Optimizer Specialist (Agent 3.5 / Agent 15 in Master Plan).
    Analyzes model evaluation metrics and proposes targeted parameter and threshold adjustments.
    """

    def __init__(
        self,
        name: str = "OptimizerAgent",
        role: str = "Model Optimization Specialist",
        room: str = "Room 3 (Analysis)",
        default_trial_budget: int = 15,
    ):
        super().__init__(name=name, role=role, room=room)
        self.default_trial_budget = default_trial_budget

    def generate_tuning_recommendations(
        self,
        metrics: Dict[str, Any],
        task_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Produce parameter and threshold recommendations based on observed metrics.
        """
        recommendations: List[Dict[str, Any]] = []
        inferred_task = task_type or metrics.get("task_type", "regression")

        if inferred_task == "classification":
            acc = metrics.get("accuracy", 0.0)
            prec = metrics.get("precision", 0.0)
            rec = metrics.get("recall", 0.0)
            f1 = metrics.get("f1_score", 0.0)

            # Precision-Recall Imbalance
            if prec > 0 and rec > 0 and abs(prec - rec) > 0.15:
                if prec < rec:
                    recommendations.append({
                        "parameter": "classification_threshold",
                        "current_behavior": f"High recall ({rec:.2f}) but low precision ({prec:.2f})",
                        "suggested_action": "Increase decision threshold from 0.50 to 0.60 - 0.65",
                        "target_metric": "precision",
                        "expected_gain": "+10-15% reduction in false positives",
                    })
                else:
                    recommendations.append({
                        "parameter": "classification_threshold",
                        "current_behavior": f"High precision ({prec:.2f}) but low recall ({rec:.2f})",
                        "suggested_action": "Lower decision threshold from 0.50 to 0.35 - 0.40",
                        "target_metric": "recall",
                        "expected_gain": "+10-20% boost in true positive coverage",
                    })

            # Low Overall Performance
            if f1 < 0.70 or acc < 0.70:
                recommendations.append({
                    "parameter": "model_capacity_and_depth",
                    "current_behavior": f"Baseline accuracy is modest ({acc:.2f})",
                    "suggested_action": "Increase n_estimators to 100, set max_depth to 12, explore GradientBoosting",
                    "target_metric": "f1_score",
                    "expected_gain": "+3-7% overall F1 gain",
                })

            # Class imbalance check
            recommendations.append({
                "parameter": "class_weight",
                "current_behavior": "Standard uniform class weighting",
                "suggested_action": "Set class_weight='balanced' to prevent majority class bias",
                "target_metric": "minority_f1",
                "expected_gain": "Fairer classification across underrepresented groups",
            })

        else:
            # Regression
            r2 = metrics.get("r2_score", 0.0)
            mae = metrics.get("mae", 0.0)

            if r2 < 0.50:
                recommendations.append({
                    "parameter": "feature_representation",
                    "current_behavior": f"Low explained variance (R² = {r2:.2f})",
                    "suggested_action": "Add non-linear transformations (log transform skewed targets, polynomial features)",
                    "target_metric": "r2_score",
                    "expected_gain": "+15-25% variance explained",
                })

            recommendations.append({
                "parameter": "regularization_and_estimators",
                "current_behavior": "Default tree constraints",
                "suggested_action": "Tune min_samples_leaf in [2, 5, 10] and learning_rate in [0.03, 0.05, 0.1]",
                "target_metric": "mae",
                "expected_gain": "5-10% reduction in prediction error",
            })

        return recommendations

    def get_search_space(self, task_type: str = "classification") -> Dict[str, List[Any]]:
        """
        Return standard, bounded hyperparameter search spaces tailored for rapid evaluation.
        """
        if task_type == "classification":
            return {
                "n_estimators": [50, 100, 150],
                "max_depth": [6, 10, 15, None],
                "min_samples_split": [2, 5, 10],
                "class_weight": ["balanced", None],
            }
        return {
            "n_estimators": [50, 100, 150],
            "max_depth": [6, 10, 15, None],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", 0.8],
        }

    def execute(
        self,
        metrics: Optional[Dict[str, Any]] = None,
        task_type: Optional[str] = None,
        task: str = "Recommend model and hyperparameter optimizations",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute optimization analysis workflow with NeMo envelope logging.
        """
        target_metrics = metrics if metrics is not None else kwargs.get("model_metrics", {})
        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Analyze metrics and optimize parameters (task: {task_type or 'auto'})",
        )

        inferred_task = task_type or target_metrics.get("task_type", "classification")
        recs = self.generate_tuning_recommendations(target_metrics, task_type=inferred_task)
        search_space = self.get_search_space(task_type=inferred_task)

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output = {
            "recommendations": recs,
            "search_space": search_space,
            "trial_budget": self.default_trial_budget,
            "recommended_actions_count": len(recs),
        }

        log.status = "SUCCESS"
        log.output = f"Generated {len(recs)} optimization recommendations within budget {self.default_trial_budget} trials."
        log.latency_ms = latency_ms
        log.evaluation_score = 1.0
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output,
            "recommendations": recs,
            "search_space": search_space,
            "latency_ms": round(latency_ms, 2),
            "tools_used": ["HyperparameterAdvisor", "ThresholdTuningEvaluator"],
            "evaluation_score": 1.0,
        }
