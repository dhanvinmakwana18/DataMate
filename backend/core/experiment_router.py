"""Baseline-first routing for experimental ML model families."""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from backend.core.data_gates import (
    GateReport,
    validate_anomaly_evaluation,
    validate_deepar_panel,
    validate_tabular_task,
)


class ExperimentRouter:
    """Route experiments through mandatory data gates before model training."""

    def route_deepar(self, df: pd.DataFrame, **gate_kwargs: Any) -> GateReport:
        return validate_deepar_panel(df, **gate_kwargs)

    def route_anomaly(self, df: pd.DataFrame, **gate_kwargs: Any) -> GateReport:
        return validate_anomaly_evaluation(df, **gate_kwargs)

    def route_tabular(
        self,
        df: pd.DataFrame,
        target_col: str,
        task_type: str,
        enable_deep: bool = False,
        baseline_results: Optional[Dict[str, Any]] = None,
    ) -> GateReport:
        return validate_tabular_task(
            df,
            target_col=target_col,
            task_type=task_type,
            enable_deep=enable_deep,
            baseline_results=baseline_results,
        )
