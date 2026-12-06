"""
Room 4 (Output & Reporting) - Agent 4.1 (Agent 17): Visualization Agent
Wraps backend/agents/visualization.py (VisualizationSpecialist) and extends it with
declarative chart specifications (histogram, bar, line, scatter, heatmap) using
matplotlib ('Agg' non-interactive backend).
Deterministically samples large DataFrames (> max_plot_rows) to bound memory and latency.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _get_plotting_libs() -> Tuple[Any, Any]:
    """Lazily import matplotlib and seaborn only when rendering charts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    return plt, sns


class VisualizationAgent(DataMateAgent):
    """
    Room 4: Visualization Specialist (Agent 4.1 / Agent 17 in Master Plan).
    Generates standard static charts (histogram, bar, line, scatter, heatmap)
    from a DataFrame and chart specification or target column.
    """

    SUPPORTED_CHART_TYPES = {"histogram", "bar", "line", "scatter", "heatmap"}

    def __init__(
        self,
        name: str = "VisualizationAgent",
        role: str = "Data Visualization Specialist",
        room: str = "Room 4 (Output)",
        output_dir: Optional[Union[str, Path]] = None,
        max_plot_rows: int = 5000,
    ):
        super().__init__(name=name, role=role, room=room)
        self._specialist_instance: Any = None
        default_dir = PROJECT_ROOT / "outputs" / "charts"
        self.output_dir = Path(output_dir) if output_dir is not None else default_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_plot_rows = max(100, int(max_plot_rows))

    @property
    def _specialist(self):
        if self._specialist_instance is None:
            from backend.agents.visualization import VisualizationSpecialist
            self._specialist_instance = VisualizationSpecialist()
            self._specialist_instance.output_dir = self.output_dir
        return self._specialist_instance

    @_specialist.setter
    def _specialist(self, value: Any) -> None:
        self._specialist_instance = value

    def _sample_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deterministically sample large DataFrames to keep plotting memory-bounded."""
        if len(df) > self.max_plot_rows:
            return df.sample(n=self.max_plot_rows, random_state=42)
        return df

    def render_chart_spec(
        self,
        df: pd.DataFrame,
        chart_spec: Dict[str, Any],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Render a single chart from a specification dictionary.

        Supported keys in chart_spec:
        - chart_type / type: 'histogram' | 'bar' | 'line' | 'scatter' | 'heatmap'
        - x: column name for x-axis (or primary column for histogram/bar)
        - y: column name for y-axis (required for line/scatter, optional for bar)
        - title: optional chart title
        - filename: optional output filename
        """
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("VisualizationAgent requires a non-empty pandas DataFrame.")
        if not isinstance(chart_spec, dict) or not chart_spec:
            raise ValueError("chart_spec must be a non-empty dictionary.")

        chart_type = str(
            chart_spec.get("chart_type") or chart_spec.get("type") or ""
        ).strip().lower()
        if chart_type not in self.SUPPORTED_CHART_TYPES:
            raise ValueError(
                f"Unsupported chart_type '{chart_type}'. "
                f"Supported types: {sorted(self.SUPPORTED_CHART_TYPES)}"
            )

        target_dir = Path(output_dir) if output_dir is not None else self.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        plot_df = self._sample_df(df)
        x_col = chart_spec.get("x") or chart_spec.get("column")
        y_col = chart_spec.get("y")
        ts = int(time.time() * 1000)
        filename = chart_spec.get("filename") or f"{chart_type}_{ts}.png"
        out_path = target_dir / filename

        plt, sns = _get_plotting_libs()
        fig, ax = plt.subplots(figsize=(8, 5))
        try:
            if chart_type == "histogram":
                if not x_col or x_col not in plot_df.columns:
                    raise ValueError(f"Histogram requires valid column 'x'; got '{x_col}'.")
                series = plot_df[x_col].dropna()
                ax.hist(series, bins=min(30, max(5, len(series) // 2 + 1)), color="#1E3A8A", edgecolor="white")
                ax.set_xlabel(str(x_col))
                ax.set_ylabel("Frequency")
                default_title = f"Distribution of {x_col}"

            elif chart_type == "bar":
                if not x_col or x_col not in plot_df.columns:
                    raise ValueError(f"Bar chart requires valid column 'x'; got '{x_col}'.")
                if y_col and y_col in plot_df.columns and pd.api.types.is_numeric_dtype(plot_df[y_col]):
                    grouped = (
                        plot_df.groupby(x_col, dropna=False)[y_col]
                        .mean()
                        .head(20)
                    )
                    ax.bar([str(k) for k in grouped.index], grouped.values, color="#2563EB")
                    ax.set_ylabel(f"Mean {y_col}")
                    default_title = f"Mean {y_col} by {x_col}"
                else:
                    counts = plot_df[x_col].astype(str).value_counts().head(20)
                    ax.bar(counts.index.tolist(), counts.values.tolist(), color="#2563EB")
                    ax.set_ylabel("Count")
                    default_title = f"Counts by {x_col}"
                ax.set_xlabel(str(x_col))
                plt.xticks(rotation=30, ha="right")

            elif chart_type == "line":
                if not x_col or x_col not in plot_df.columns:
                    raise ValueError(f"Line chart requires valid column 'x'; got '{x_col}'.")
                if not y_col or y_col not in plot_df.columns:
                    raise ValueError(f"Line chart requires valid column 'y'; got '{y_col}'.")
                ax.plot(plot_df[x_col], plot_df[y_col], marker="o", linewidth=1.8, color="#0F766E")
                ax.set_xlabel(str(x_col))
                ax.set_ylabel(str(y_col))
                default_title = f"{y_col} over {x_col}"

            elif chart_type == "scatter":
                if not x_col or x_col not in plot_df.columns:
                    raise ValueError(f"Scatter chart requires valid column 'x'; got '{x_col}'.")
                if not y_col or y_col not in plot_df.columns:
                    raise ValueError(f"Scatter chart requires valid column 'y'; got '{y_col}'.")
                ax.scatter(plot_df[x_col], plot_df[y_col], alpha=0.75, color="#7C3AED")
                ax.set_xlabel(str(x_col))
                ax.set_ylabel(str(y_col))
                default_title = f"{y_col} vs {x_col}"

            elif chart_type == "heatmap":
                num_df = plot_df.select_dtypes(include=[np.number])
                if num_df.shape[1] < 2:
                    raise ValueError("Heatmap requires at least 2 numeric columns.")
                corr = num_df.corr()
                sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
                default_title = "Feature Correlation Matrix"

            title = chart_spec.get("title") or default_title
            ax.set_title(str(title))
            fig.tight_layout()
            fig.savefig(out_path, dpi=150)
        finally:
            plt.close(fig)

        return {
            "chart_type": chart_type,
            "title": str(chart_spec.get("title") or default_title),
            "path": str(out_path),
            "x": x_col,
            "y": y_col,
            "rows_plotted": len(plot_df),
            "sampled": len(df) > self.max_plot_rows,
        }

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        chart_spec: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
        target_col: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        task: str = "Generate analytical visualizations",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute chart generation from explicit chart_spec(s) or automatic target_col profiling.
        """
        target_df = df if df is not None else kwargs.get("data")
        if not isinstance(target_df, pd.DataFrame) or target_df.empty:
            raise ValueError("VisualizationAgent requires a non-empty pandas DataFrame.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"
        target_dir = Path(output_dir) if output_dir is not None else self.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        self._specialist.output_dir = target_dir

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Render charts for DataFrame ({len(target_df)} rows, {len(target_df.columns)} cols)",
        )

        charts_generated: List[Dict[str, Any]] = []
        chart_paths: Dict[str, str] = {}

        if chart_spec is not None:
            specs = [chart_spec] if isinstance(chart_spec, dict) else list(chart_spec)
            if not specs:
                raise ValueError("chart_spec list cannot be empty.")
            for idx, spec in enumerate(specs):
                rendered = self.render_chart_spec(target_df, spec, output_dir=target_dir)
                charts_generated.append(rendered)
                key = spec.get("name") or f"{rendered['chart_type']}_{idx + 1}"
                chart_paths[str(key)] = rendered["path"]
        else:
            # Use wrapped VisualizationSpecialist when target_col is supplied or infer primary column
            col_to_plot = target_col if (target_col and target_col in target_df.columns) else target_df.columns[0]
            plot_df = self._sample_df(target_df)
            specialist_paths = self._specialist.create_charts(plot_df, str(col_to_plot))
            for key, path_str in specialist_paths.items():
                chart_paths[key] = path_str
                charts_generated.append({
                    "chart_type": "heatmap" if "heatmap" in key else "histogram",
                    "title": key.replace("_", " ").title(),
                    "path": path_str,
                    "x": str(col_to_plot),
                    "y": None,
                    "rows_plotted": len(plot_df),
                    "sampled": len(target_df) > self.max_plot_rows,
                })

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        output_payload = {
            "status": "valid",
            "charts": charts_generated,
            "chart_paths": chart_paths,
            "total_charts": len(charts_generated),
            "output_dir": str(target_dir),
        }

        log.status = "SUCCESS"
        log.output = f"Rendered {len(charts_generated)} chart(s) to {target_dir}"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output_payload,
            "charts": charts_generated,
            "chart_paths": chart_paths,
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
