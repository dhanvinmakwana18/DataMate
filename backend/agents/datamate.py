import pandas as pd
import numpy as np
import warnings
from pathlib import Path
import json
import time
import joblib
from typing import Union, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    TimeSeriesSplit,
    GroupKFold,
    StratifiedGroupKFold,
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    r2_score, mean_absolute_error, mean_squared_error, cohen_kappa_score,
    average_precision_score, confusion_matrix,
)
from backend.core.pipeline_cache import StepCache, file_sha256, dataframe_fingerprint
from backend.core.preview import sample_for_preview, preview_message
from backend.core.runtime_config import get_n_jobs

warnings.filterwarnings('ignore')


def _json_safe(value):
    """Convert scientific Python values to strict JSON-compatible objects."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    return value


def _format_metric(value, kind: str = "float", decimals: int = 3) -> str:
    """Format numeric metrics cleanly without noisy floating-point tails."""
    if value is None:
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(num):
        return "N/A"
    if kind == "pct":
        return f"{num * 100:.1f}%"
    if kind == "mape":
        return f"{num:.1f}%"
    if kind == "scale":
        abs_num = abs(num)
        if abs_num >= 1000:
            return f"{num:,.1f}"
        if abs_num >= 10:
            return f"{num:.2f}"
        return f"{num:.3f}"
    return f"{num:.{decimals}f}"


def _extract_top_correlated_pairs(corr: pd.DataFrame, top_n: int = 20) -> List[dict]:
    """Return top off-diagonal numeric correlation pairs sorted by |r| descending."""
    if corr is None or corr.empty or corr.shape[1] < 2:
        return []
    cols = list(corr.columns)
    values = corr.to_numpy(dtype=float)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = values[i, j]
            if np.isfinite(r):
                pairs.append({
                    "feature_1": str(cols[i]),
                    "feature_2": str(cols[j]),
                    "correlation": float(r),
                    "abs_correlation": float(abs(r)),
                })
    pairs.sort(key=lambda item: item["abs_correlation"], reverse=True)
    return pairs[:top_n]


def _shorten_label(label: str, max_len: int = 28) -> str:
    text = str(label)
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _build_correlation_heatmap(corr: pd.DataFrame, artifacts_dir: Path) -> tuple:
    """Render a readable correlation heatmap (filtered without annotations for wide data)."""
    if corr is None or corr.empty or corr.shape[1] < 2:
        return None, {
            "total_numeric_columns": 0 if corr is None else int(corr.shape[1]),
            "plotted_columns": 0,
            "filtered": False,
            "annotations_enabled": False,
            "selected_columns": [],
        }

    valid_cols = corr.columns[corr.notna().any(axis=0)].tolist()
    if len(valid_cols) >= 2:
        corr_clean = corr.loc[valid_cols, valid_cols]
    else:
        # Preserve small matrices that contain constant/degenerate columns
        corr_clean = corr.copy()
    total_numeric = int(corr_clean.shape[1])
    if total_numeric < 2:
        return None, {
            "total_numeric_columns": total_numeric,
            "plotted_columns": total_numeric,
            "filtered": False,
            "annotations_enabled": False,
            "selected_columns": [str(c) for c in corr_clean.columns],
        }

    max_wide_cols = 25
    is_wide = total_numeric > 15
    if is_wide:
        abs_corr = corr_clean.abs().copy()
        np.fill_diagonal(abs_corr.values, 0.0)
        strength = abs_corr.max(axis=0).fillna(0.0) + 0.01 * abs_corr.mean(axis=0).fillna(0.0)
        selected_cols = strength.sort_values(ascending=False).index.tolist()[:max_wide_cols]
        corr_plot = corr_clean.loc[selected_cols, selected_cols]
        annot = False
        filtered = total_numeric > len(selected_cols)
    else:
        selected_cols = list(corr_clean.columns)
        corr_plot = corr_clean
        annot = total_numeric <= 12
        filtered = False

    n_plot = int(corr_plot.shape[1])
    short_labels = [_shorten_label(c, 28) for c in corr_plot.columns]
    corr_display = corr_plot.copy()
    corr_display.index = short_labels
    corr_display.columns = short_labels

    fig_w = max(8.0, min(18.0, n_plot * 0.58 + 3.2))
    fig_h = max(6.0, min(16.0, n_plot * 0.50 + 2.6))
    tick_size = 9 if n_plot <= 12 else (8 if n_plot <= 20 else 7)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        corr_display,
        ax=ax,
        annot=annot,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        fmt=".2f" if annot else "",
        annot_kws={"size": 8} if annot else None,
        linewidths=0.3 if n_plot <= 25 else 0.0,
        cbar_kws={"shrink": 0.8},
    )
    title = (
        f"Feature Correlation Heatmap (Top {n_plot} of {total_numeric} Numeric Features)"
        if filtered
        else "Feature Correlation Heatmap"
    )
    ax.set_title(title, fontsize=12, pad=12)
    ax.tick_params(axis="x", labelsize=tick_size, labelrotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("right")
    ax.tick_params(axis="y", labelsize=tick_size, labelrotation=0)
    fig.tight_layout()

    heatmap_path = artifacts_dir / f"heatmap_{time.time_ns()}.png"
    fig.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    info = {
        "total_numeric_columns": total_numeric,
        "plotted_columns": n_plot,
        "filtered": bool(filtered),
        "annotations_enabled": bool(annot),
        "selected_columns": [str(c) for c in selected_cols],
    }
    return heatmap_path, info


def _run_high_score_leakage_audit(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    best_result: dict,
    is_classification: bool,
) -> dict:
    """Trigger additional leakage diagnostics when CV or test score is suspiciously high."""
    cv_mean = best_result.get("cv_mean")
    primary_score = best_result.get("primary_score")
    high_cv = cv_mean is not None and np.isfinite(cv_mean) and cv_mean >= 0.95
    high_test = primary_score is not None and np.isfinite(primary_score) and primary_score >= 0.95
    if not (high_cv or high_test):
        return {"triggered": False, "top_single_feature_predictors": [], "warning": None}

    y_num = pd.to_numeric(y_train, errors="coerce")
    top_predictors = []
    for col in X_train.columns:
        series = X_train[col]
        if pd.api.types.is_numeric_dtype(series) and y_num.notna().sum() >= 4:
            pair = pd.DataFrame({"x": pd.to_numeric(series, errors="coerce"), "y": y_num}).replace([np.inf, -np.inf], np.nan).dropna()
            if len(pair) >= 4 and pair["x"].nunique() > 1 and pair["y"].nunique() > 1:
                corr = float(pair["x"].corr(pair["y"]))
                if np.isfinite(corr) and abs(corr) >= 0.85:
                    top_predictors.append({"feature": str(col), "abs_correlation": float(abs(corr)), "correlation": corr})
    top_predictors.sort(key=lambda item: item["abs_correlation"], reverse=True)
    top_predictors = top_predictors[:10]

    metric_name = "score" if is_classification else "R²"
    top_desc = ", ".join(f"{p['feature']} (r={p['correlation']:.3f})" for p in top_predictors[:4])
    detail = f" Top correlated features: {top_desc}." if top_desc else ""
    warning = (
        f"Suspiciously high {metric_name} detected (CV={_format_metric(cv_mean)}, Test={_format_metric(primary_score)}). "
        f"High {metric_name} does not automatically prove model quality — audit for target leakage, derived features, or panel/temporal confounding.{detail}"
    )
    return {
        "triggered": True,
        "top_single_feature_predictors": top_predictors,
        "warning": warning,
    }


def _scaled_image_flowable(image_path: Path, max_width: float, max_height: float = 340.0) -> Image:
    """Build a ReportLab Image preserving aspect ratio within page bounds."""
    try:
        arr = mpimg.imread(str(image_path))
        img_h, img_w = arr.shape[:2]
        if img_w > 0 and img_h > 0:
            scale = min(max_width / float(img_w), max_height / float(img_h))
            return Image(str(image_path), width=float(img_w) * scale, height=float(img_h) * scale)
    except Exception:
        pass
    return Image(str(image_path), width=min(400.0, max_width), height=min(300.0, max_height))


class DataMateAgent:
    def __init__(self):
        from backend.core.paths import get_reports_dir
        self.artifacts_dir = get_reports_dir()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._cache = StepCache()
        self._preview_info = None
        self._anomaly_info = None
        self._data_quality_profile = None
        
    def analyze(
        self,
        file_paths: Union[str, List[str]],
        goal: str = None,
        mode: str = "aggregate",
        preview: Optional[bool] = None,
        target: Optional[str] = None,
        confirm_target: bool = False,
        group_col: Optional[str] = None,
    ) -> dict:
        """
        v2.0 Enterprise: Performs advanced CSV analysis, EDA, model comparison, and generates PDF reports.
        Supports both 'aggregate' (combine sources) and 'compare' (benchmark sources against each other).

        `preview`: sample large datasets down to PREVIEW_SAMPLE_SIZE rows before analysis
        (stratified by the target when known; evenly-spaced stride for time-ordered data).
        Defaults to True ("preview default is yes"); pass preview=False for a full pass.
        """
        self._preview_enabled = True if preview is None else bool(preview)
        self._preview_info = None
        if isinstance(file_paths, str):
            file_paths = [file_paths]
            
        if not file_paths:
            return {'error': 'No datasets provided.'}
            
        # Episodic Memory: key on resolved files, SHA-256 content hashes, and execution options
        from backend.core.memory import episodic_memory
        normalized_files = [
            str(Path(fp).resolve()) if Path(fp).exists() else str(fp)
            for fp in file_paths
        ]
        file_hashes = [
            file_sha256(Path(fp)) if Path(fp).exists() else None
            for fp in file_paths
        ]
        input_data = {
            "files": normalized_files,
            "file_hashes": file_hashes,
            "goal": goal,
            "mode": mode,
            "preview": bool(self._preview_enabled),
            "target": target,
            "confirm_target": bool(confirm_target),
            "group_col": group_col,
        }
        memories = episodic_memory.recall_similar(input_data)
        if memories:
            print("DataMate: Recalled redundant analysis from Episodic Memory. Skipping execution.")
            return memories[0]["output"]
            
        try:
            if mode == "compare" and len(file_paths) > 1:
                result = self._run_comparative_analysis(file_paths, goal, target=target, confirm_target=confirm_target, group_col=group_col)
                episodic_memory.record_episode("datamate_analyze", input_data, result, {})
                return result
                
            # Aggregate mode (default)
            # 1. Data Aggregation & Quality Certification
            df_combined, dq_score, missing = self._data_quality_certification(file_paths, target=target)
            
            # 2. Advanced Statistical Analysis
            stats_summary, heatmap_path = self._statistical_analysis(df_combined)
            
            # 3. Model Validation & Business Intelligence
            model_results = self._model_validation(
                df_combined,
                target_col=target,
                goal=goal,
                confirm_target=confirm_target,
                group_col=group_col,
            )
            biz_insights = self._business_intelligence(df_combined, model_results=model_results)
            
            # Extract dataset name for the PDF
            ds_name = Path(file_paths[0]).stem if file_paths else "dataset"
            
            # 4. Generate Professional PDF Report
            report_path = self._generate_pdf_report(
                df_combined, dq_score, missing, stats_summary, 
                model_results, biz_insights, heatmap_path, goal, ds_name
            )
            
            result = {
                'eda_summary': {
                    'files': len(file_paths), 
                    'total_rows': len(df_combined), 
                    'data_quality_score': f"{dq_score}/100",
                    'missing_values': missing
                },
                'data_quality_profile': self._data_quality_profile,
                'target_selection': {
                    'target': model_results.get('target'),
                    'status': model_results.get('target_status', 'selected' if model_results.get('target') else 'none'),
                    'task_type': model_results.get('task_type'),
                    'rationale': model_results.get('target_rationale'),
                    'requires_confirmation': bool(model_results.get('requires_target_confirmation', False)),
                    'candidates': model_results.get('candidate_targets', []),
                },
                'requires_target_confirmation': bool(model_results.get('requires_target_confirmation', False)),
                'candidate_targets': model_results.get('candidate_targets', []),
                'modeling_skipped': bool(model_results.get('modeling_skipped', False)),
                'leakage_diagnostics': model_results.get('leakage_diagnostics'),
                'models': model_results.get('models', []),
                'features_engineered': [f'{col}_encoded' for col in df_combined.columns[:5]],
                'best_model': model_results['best'],
                'deployment_code': 'model.predict(new_data)' if model_results.get('best', {}).get('model_path') else None,
                'report_pdf': str(report_path),
                'report_md': f'# Enterprise Data Science Report Generated\nSaved to: {report_path}',
                'preview': self._preview_info,
            }
            episodic_memory.record_episode("datamate_analyze", input_data, result, {})
            return result
        except Exception as e:
            return {'error': str(e)}

    def _data_quality_certification(self, file_paths: List[str], target: Optional[str] = None):
        """Aggregates files, pre-cleans anomalies, and computes Data Quality Score.

        PDF §10.3.1 + §10.4.1.1: automated data quality regime filtering and
        anomaly pre-cleaning before modeling.
        """
        from backend.agents.anomaly_precleaner import AnomalyPrecleaner
        from backend.agents.data_quality_enhancer import DataQualityEnhancer

        preview_on = getattr(self, "_preview_enabled", True)
        input_hashes = [file_sha256(Path(fp)) for fp in file_paths if Path(fp).exists()]
        cache_key = self._cache.key(
            "data_quality",
            [self._data_quality_certification],
            input_hashes,
            {"preview": bool(preview_on), "target": target},
        )
        if self._cache.exists(cache_key):
            try:
                print("[cache] data_quality: hit")
                meta = json.loads((Path(self._cache.root) / cache_key / "meta.json").read_text(encoding="utf-8"))
                df_cached = self._cache.load_dataframe(cache_key, "data.parquet")
                self._preview_info = meta.get("preview_info")
                if self._preview_info:
                    print(preview_message(self._preview_info))
                missing = {k: int(v) for k, v in meta.get("missing", {}).items()}
                self._anomaly_info = meta.get("anomaly_info")
                self._data_quality_profile = meta.get("data_quality_profile")
                return df_cached, int(meta["score"]), missing
            except Exception:
                pass  # corrupt cache entry -> recompute and overwrite

        dfs = []
        for fp in file_paths:
            target_path = Path(fp)
            if target_path.exists():
                dfs.append(pd.read_csv(target_path))

        if not dfs:
            raise ValueError("Could not read any of the provided CSV files.")

        df_combined = pd.concat(dfs, ignore_index=True)

        # Preview mode: sample before any heavier work (stratified by the
        # target when known; evenly-spaced stride for time-ordered data).
        self._preview_info = None
        if preview_on:
            df_combined, info = sample_for_preview(df_combined, target=target)
            if info is not None:
                self._preview_info = info
                print(preview_message(info))

        # PDF §10.4.1.1: anomaly pre-cleaning — flag outliers before downstream use.
        # Anomaly info is kept as metadata on self, NOT as DataFrame columns,
        # so it cannot leak into model features.
        precleaner = AnomalyPrecleaner(contamination=0.02)
        diag = precleaner.detect(df_combined)
        self._anomaly_info = {
            "anomaly_count": len(diag["anomaly_indices"]),
            "anomaly_indices": diag["anomaly_indices"][:100],
            "steady_state_indices": diag["steady_state_indices"][:100],
            "numeric_columns": diag["numeric_columns"],
            "filter_applied": False,
        }
        self._data_quality_profile = DataQualityEnhancer().analyze(df_combined)
        self._data_quality_profile["anomaly_detection"] = self._anomaly_info

        # Calculate missing values sorted descending by missing count
        raw_missing = {str(col): int(count) for col, count in df_combined.isnull().sum().items()}
        missing = dict(sorted(raw_missing.items(), key=lambda item: (-item[1], item[0])))

        # Quality Score Logic
        total_cells = df_combined.size
        missing_cells = sum(missing.values())
        completeness = 100 * (1 - (missing_cells / max(total_cells, 1)))

        # Deduplicate
        dupes = df_combined.duplicated().sum()
        consistency = 100 * (1 - (dupes / max(len(df_combined), 1)))

        score = int((completeness * 0.7) + (consistency * 0.3))

        try:
            self._cache.store(
                cache_key,
                meta={"step": "data_quality", "score": score, "missing": missing,
                      "preview_info": self._preview_info,
                      "anomaly_info": self._anomaly_info,
                      "data_quality_profile": self._data_quality_profile},
                dataframes={"data.parquet": df_combined},
            )
        except Exception:
            pass  # cache is best-effort

        return df_combined, score, missing

    def _statistical_analysis(self, df: pd.DataFrame):
        """Generates statistical summaries and visualizations."""
        fp = dataframe_fingerprint(df)
        cache_key = (
            self._cache.key(
                "statistical_analysis",
                [
                    DataMateAgent._statistical_analysis,
                    _build_correlation_heatmap,
                    _extract_top_correlated_pairs,
                ],
                [fp],
                {},
            )
            if fp else None
        )
        if cache_key and self._cache.exists(cache_key):
            try:
                print("[cache] statistical_analysis: hit")
                stats = self._cache.load_json(cache_key, "stats.json")
                heatmap_bytes = self._cache.load_bytes(cache_key, "heatmap.png")
                pca_bytes = self._cache.load_bytes(cache_key, "pca.png")
                if pca_bytes and stats.get("_pca"):
                    pca_path = self.artifacts_dir / f"pca_{time.time_ns()}.png"
                    pca_path.write_bytes(pca_bytes)
                    stats["_pca"]["plot_path"] = str(pca_path)
                if heatmap_bytes:
                    heatmap_path = self.artifacts_dir / f"heatmap_{time.time_ns()}.png"
                    heatmap_path.write_bytes(heatmap_bytes)
                    return stats, heatmap_path
                return stats, None
            except Exception:
                pass  # corrupt cache entry -> recompute and overwrite

        # Stats
        numerics = df.select_dtypes(include=[np.number])
        if numerics.empty:
            stats = {"message": "No numeric columns found for statistical analysis."}
            heatmap_path = None
        else:
            stats = numerics.describe().to_dict()
            from backend.agents.stats import StatisticalAnalyst
            stats["_normality"] = StatisticalAnalyst.normality_checks(df)
            corr = numerics.corr()
            stats["_correlation_matrix"] = corr.to_dict()
            stats["_top_correlated_pairs"] = _extract_top_correlated_pairs(corr, top_n=20)
            stats["_alerts"] = list((self._data_quality_profile or {}).get("alerts", []))

            heatmap_path, heatmap_info = _build_correlation_heatmap(corr, self.artifacts_dir)
            stats["_heatmap_info"] = heatmap_info

            # Couple the numerical PCA summary with a reproducible 2D plot.
            if len(numerics) >= 2 and numerics.shape[1] >= 2:
                from sklearn.decomposition import PCA
                clean = numerics.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
                if clean.shape[1] >= 2:
                    values = SimpleImputer(strategy="median").fit_transform(clean)
                    if values.shape[1] >= 2:
                        values = StandardScaler().fit_transform(values)
                        pca = PCA(n_components=2, random_state=42)
                        projection = pca.fit_transform(values)
                        pca_path = self.artifacts_dir / f"pca_{time.time_ns()}.png"
                        fig_pca, ax_pca = plt.subplots(figsize=(8, 5.5))
                        ax_pca.scatter(projection[:, 0], projection[:, 1], alpha=0.7)
                        ax_pca.set_xlabel("Principal Component 1")
                        ax_pca.set_ylabel("Principal Component 2")
                        ax_pca.set_title("PCA 2D Projection")
                        fig_pca.tight_layout()
                        fig_pca.savefig(pca_path, dpi=150, bbox_inches="tight")
                        plt.close(fig_pca)
                        stats["_pca"] = {
                            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                            "plot_path": str(pca_path),
                        }
                    else:
                        stats["_pca"] = {"status": "insufficient_finite_numeric_columns"}
                else:
                    stats["_pca"] = {"status": "insufficient_finite_numeric_columns"}

        try:
            self._cache.store(
                cache_key,
                meta={"step": "statistical_analysis"},
                json_items={"stats.json": _json_safe(stats)},
                bytes_items={
                    **({"heatmap.png": heatmap_path.read_bytes()} if heatmap_path and heatmap_path.exists() else {}),
                    **({"pca.png": Path(stats["_pca"]["plot_path"]).read_bytes()}
                       if stats.get("_pca", {}).get("plot_path") and Path(stats["_pca"]["plot_path"]).exists() else {}),
                },
            )
        except Exception:
            pass  # cache is best-effort

        return stats, heatmap_path

    def _model_validation(
        self,
        df: pd.DataFrame,
        target_col: Optional[str] = None,
        goal: Optional[str] = None,
        confirm_target: bool = False,
        group_col: Optional[str] = None,
    ):
        """Train and evaluate leakage-safe classification or regression pipelines.

        Target selection is explicit or unambiguously inferred (never blind
        last-column selection). Preprocessing is encapsulated inside each CV
        pipeline, temporal/group splits are respected, and suspicious scores
        trigger leakage diagnostics.
        """
        from backend.agents.imbalance_detector import ImbalanceDetector
        from backend.agents.leakage_guard import (
            assert_no_leakage,
            find_group_column,
            find_time_column,
            split_chronological,
            split_grouped,
        )
        from backend.agents.model_paradigm_selector import residual_diagnostics
        from backend.agents.target_validator import (
            detect_feature_leakage,
            infer_task_type,
            resolve_target_selection,
        )

        def error_result(
            message,
            train_samples=0,
            test_samples=0,
            models=None,
            target=None,
            target_status="error",
            target_rationale=None,
            requires_target_confirmation=False,
            candidate_targets=None,
            column_roles=None,
            leakage_diagnostics=None,
            modeling_skipped=False,
        ):
            return {
                "models": models or [],
                "best": {
                    "name": None,
                    "accuracy": None,
                    "auc": None,
                    "primary_score": None,
                    "primary_metric": None,
                    "selection_metric": None,
                    "cv_mean": None,
                    "cv_std": None,
                    "model_path": None,
                },
                "cv_mean": None,
                "cv_std": None,
                "shap_top_features": [],
                "train_samples": int(train_samples),
                "test_samples": int(test_samples),
                "target": target,
                "target_status": target_status,
                "target_rationale": target_rationale or str(message or ""),
                "requires_target_confirmation": bool(requires_target_confirmation),
                "candidate_targets": list(candidate_targets or []),
                "column_roles": column_roles,
                "leakage_diagnostics": leakage_diagnostics,
                "modeling_skipped": bool(modeling_skipped),
                "task_type": "eda_only" if modeling_skipped else None,
                "error": str(message) if message is not None else None,
            }

        df_clean = df.dropna(axis=1, how="all").copy()
        if len(df_clean.columns) < 2:
            return error_result("Not enough columns to train a model.")

        target_decision = resolve_target_selection(
            df_clean,
            target_col=target_col,
            goal=goal,
            confirm_target=confirm_target,
        )
        if target_decision["status"] in {"ambiguous", "no_target"}:
            return error_result(
                None,
                target=None,
                target_status=target_decision["status"],
                target_rationale=target_decision["rationale"],
                requires_target_confirmation=target_decision["requires_confirmation"],
                candidate_targets=target_decision["candidates"],
                column_roles=target_decision["column_roles"],
                modeling_skipped=True,
            )
        if target_decision["status"] != "selected" or not target_decision["target_col"]:
            return error_result(
                target_decision["rationale"],
                target_status=target_decision["status"],
                target_rationale=target_decision["rationale"],
                candidate_targets=target_decision["candidates"],
                column_roles=target_decision["column_roles"],
            )

        selected_target = target_decision["target_col"]
        target_rationale = target_decision["rationale"]
        column_roles = target_decision["column_roles"]

        df_clean = df_clean.dropna(subset=[selected_target]).copy()
        if len(df_clean) < 4:
            return error_result(
                "At least four rows with a non-missing target are required.",
                target=selected_target,
                target_status="selected",
                target_rationale=target_rationale,
                column_roles=column_roles,
            )

        X = df_clean.drop(columns=[selected_target])
        y = df_clean[selected_target]
        if X.empty:
            return error_result(
                "No feature columns are available.",
                target=selected_target,
                target_status="selected",
                target_rationale=target_rationale,
                column_roles=column_roles,
            )

        is_classification = infer_task_type(y) == "classification"

        # Split before constructing or fitting any preprocessing object or leakage filter.
        time_col = find_time_column(X)
        detected_group_col = (
            group_col
            if (group_col and group_col in X.columns)
            else find_group_column(X, target_col=selected_target)
        )
        split_strategy = "random"
        try:
            if time_col:
                X_train, X_test, y_train, y_test = split_chronological(
                    df_clean, selected_target, test_size=0.2, time_col=time_col
                )
                split_strategy = "chronological_panel" if detected_group_col else "chronological"
            elif detected_group_col:
                X_train, X_test, y_train, y_test = split_grouped(
                    df_clean, selected_target, group_col=detected_group_col, test_size=0.2, random_state=42
                )
                split_strategy = "group_aware"
            else:
                counts = y.value_counts()
                n_test = int(np.ceil(len(y) * 0.2))
                n_train = len(y) - n_test
                can_stratify = (
                    is_classification
                    and len(counts) > 1
                    and counts.min() >= 2
                    and n_train >= len(counts)
                    and n_test >= len(counts)
                )
                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=42,
                    stratify=y if can_stratify else None,
                )
                if can_stratify:
                    split_strategy = "random_stratified"
            assert_no_leakage(X_train, X_test, y_train, y_test, target_col=selected_target)
        except Exception as exc:
            return error_result(
                f"Could not create a leakage-safe split: {exc}",
                target=selected_target,
                target_status="selected",
                target_rationale=target_rationale,
                column_roles=column_roles,
            )

        groups_train = None
        if detected_group_col and detected_group_col in X_train.columns:
            groups_train = X_train[detected_group_col].fillna("__missing_group__").astype(str)

        # Train-only leakage & feature-role audit (identifiers, timestamps, direct target leakage)
        leakage_diag = detect_feature_leakage(
            X_train,
            y_train,
            target_col=selected_target,
            is_classification=is_classification,
            column_roles=column_roles,
            time_col=time_col,
        )
        leakage_diag["group_column"] = detected_group_col
        leakage_diag["time_column"] = time_col

        drop_features = list(leakage_diag["excluded_features"])
        if split_strategy == "group_aware" and detected_group_col and detected_group_col not in drop_features:
            drop_features.append(detected_group_col)

        if drop_features:
            X_train = X_train.drop(columns=drop_features, errors="ignore")
            X_test = X_test.drop(columns=drop_features, errors="ignore")

        if X_train.shape[1] == 0:
            return error_result(
                "No usable non-leaky feature columns remain after excluding identifiers, timestamps, and direct leakage features.",
                len(X_train),
                len(X_test),
                target=selected_target,
                target_status="selected",
                target_rationale=target_rationale,
                column_roles=column_roles,
                leakage_diagnostics=leakage_diag,
            )

        label_encoder = None
        label_mapping = None
        if is_classification:
            # Target encoding is also train-only. An unseen held-out class is an
            # explicit validation error rather than a silently remapped label.
            label_encoder = LabelEncoder()
            y_train_model = pd.Series(
                label_encoder.fit_transform(y_train), index=y_train.index, name=selected_target
            )
            unseen = sorted(set(y_test) - set(label_encoder.classes_))
            if unseen:
                return error_result(
                    f"Held-out target contains classes unseen during training: {unseen}",
                    len(X_train),
                    len(X_test),
                    target=selected_target,
                    target_status="selected",
                    target_rationale=target_rationale,
                    column_roles=column_roles,
                    leakage_diagnostics=leakage_diag,
                )
            y_test_model = pd.Series(
                label_encoder.transform(y_test), index=y_test.index, name=selected_target
            )
            if len(label_encoder.classes_) < 2:
                return error_result(
                    "Classification requires at least two target classes in the training split.",
                    len(X_train),
                    len(X_test),
                    target=selected_target,
                    target_status="selected",
                    target_rationale=target_rationale,
                    column_roles=column_roles,
                    leakage_diagnostics=leakage_diag,
                )
            label_mapping = {
                str(label): int(index) for index, label in enumerate(label_encoder.classes_)
            }
        else:
            y_train_model = pd.to_numeric(y_train, errors="raise")
            y_test_model = pd.to_numeric(y_test, errors="raise")

        detector = ImbalanceDetector(minority_threshold=0.1)
        imbalance_info = (
            detector.analyze(y_train_model)
            if is_classification
            else {
                "is_severe": False,
                "recommended_metric": "r2",
                "recommended_strategy": "none",
            }
        )
        class_weights = (
            detector.apply_class_weights(y_train_model)
            if imbalance_info.get("recommended_strategy") == "class_weight"
            else None
        )

        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X_train.select_dtypes(include=["object", "category", "string", "bool", "boolean"]).columns.tolist()
        if not numeric_cols and not categorical_cols:
            return error_result(
                "No numeric or categorical features are available.",
                len(X_train),
                len(X_test),
                target=selected_target,
                target_status="selected",
                target_rationale=target_rationale,
                column_roles=column_roles,
                leakage_diagnostics=leakage_diag,
            )

        X_train = X_train.copy()
        X_test = X_test.copy()
        from backend.agents.preprocessing import make_tabular_preprocessor
        numeric_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", fill_value="__missing__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        # Stateless mixed-type/inf normalization is inside this pipeline, so the
        # persisted artifact accepts the same raw inputs as training and CV.
        preprocessor = make_tabular_preprocessor(
            X_train,
            numeric_transformer=numeric_transformer,
            categorical_transformer=categorical_transformer,
        )

        n_jobs = get_n_jobs()
        if is_classification:
            models = {
                "Logistic Regression": LogisticRegression(
                    max_iter=2000, random_state=42, class_weight=class_weights
                ),
                "Random Forest": RandomForestClassifier(
                    n_estimators=100, random_state=42, n_jobs=n_jobs, class_weight=class_weights
                ),
            }
            if imbalance_info["is_severe"]:
                scoring = "average_precision" if len(label_encoder.classes_) == 2 else "f1_macro"
            else:
                scoring = "accuracy"
            selection_metric_label = {
                "average_precision": "Cross-validated PR-AUC",
                "f1_macro": "Cross-validated Macro F1",
                "accuracy": "Cross-validated Accuracy",
            }[scoring]
        else:
            models = {
                "Linear Regression": LinearRegression(),
                "Random Forest": RandomForestRegressor(
                    n_estimators=100, random_state=42, n_jobs=n_jobs
                ),
            }
            if X_train.shape[1] <= 30:
                models = {
                    "Linear Regression": models["Linear Regression"],
                    "Polynomial Regression": Pipeline(steps=[
                        ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
                        ("regressor", LinearRegression()),
                    ]),
                    "Random Forest": models["Random Forest"],
                }
            else:
                models["Ridge Regression"] = Ridge(alpha=1.0, random_state=42)
            scoring = "r2"
            selection_metric_label = "Cross-validated R²"

        min_class_count = int(y_train_model.value_counts().min()) if is_classification else len(X_train)
        use_group_cv = (
            not time_col
            and groups_train is not None
            and int(groups_train.nunique()) >= 3
        )
        cv_possible = len(X_train) >= 3 and (not is_classification or min_class_count >= 3)
        cv_unavailable_reason = None
        if not cv_possible:
            cv_unavailable_reason = (
                "Three-fold CV requires at least three training rows and three examples of every class."
            )

        cv_strategy = "time_series_split" if time_col else ("group_kfold" if use_group_cv else "kfold_3")

        results = []
        best_pipeline = None
        best_result = None
        best_selection_score = -float("inf")

        for name, estimator in models.items():
            pipeline = Pipeline(steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", clone(estimator)),
            ])
            cv_mean = None
            cv_std = None
            cv_error = cv_unavailable_reason
            if cv_possible:
                try:
                    if time_col:
                        cv_scores = cross_val_score(
                            pipeline, X_train, y_train_model,
                            cv=TimeSeriesSplit(n_splits=3), scoring=scoring,
                            n_jobs=n_jobs, error_score="raise",
                        )
                    elif use_group_cv:
                        n_group_splits = min(3, int(groups_train.nunique()))
                        group_splitter = (
                            StratifiedGroupKFold(n_splits=n_group_splits)
                            if is_classification and min_class_count >= n_group_splits
                            else GroupKFold(n_splits=n_group_splits)
                        )
                        try:
                            cv_scores = cross_val_score(
                                pipeline, X_train, y_train_model,
                                groups=groups_train,
                                cv=group_splitter, scoring=scoring,
                                n_jobs=n_jobs, error_score="raise",
                            )
                        except Exception:
                            cv_scores = cross_val_score(
                                pipeline, X_train, y_train_model,
                                groups=groups_train,
                                cv=GroupKFold(n_splits=n_group_splits), scoring=scoring,
                                n_jobs=n_jobs, error_score="raise",
                            )
                    else:
                        cv_scores = cross_val_score(
                            pipeline, X_train, y_train_model,
                            cv=3, scoring=scoring, n_jobs=n_jobs, error_score="raise",
                        )
                    if not np.all(np.isfinite(cv_scores)):
                        raise ValueError("Cross-validation produced non-finite scores.")
                    cv_mean = float(np.mean(cv_scores))
                    cv_std = float(np.std(cv_scores))
                    cv_error = None
                except Exception as exc:
                    cv_error = f"Three-fold CV failed: {exc}"

            try:
                pipeline.fit(X_train, y_train_model)
                y_pred = pipeline.predict(X_test)
                feature_importance = None
                final_estimator = pipeline.named_steps["model"]
                if hasattr(final_estimator, "feature_importances_"):
                    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
                    pairs = sorted(
                        zip(names, final_estimator.feature_importances_),
                        key=lambda pair: abs(pair[1]),
                        reverse=True,
                    )[:10]
                    feature_importance = [
                        {"feature": str(feature), "importance": float(importance)}
                        for feature, importance in pairs
                    ]

                residuals = None
                auc = None
                pr_auc = None
                metric_error = None
                if is_classification:
                    test_score = float(accuracy_score(y_test_model, y_pred))
                    prec = float(precision_score(y_test_model, y_pred, average="weighted", zero_division=0))
                    rec = float(recall_score(y_test_model, y_pred, average="weighted", zero_division=0))
                    f1_w = float(f1_score(y_test_model, y_pred, average="weighted", zero_division=0))
                    f1_m = float(f1_score(y_test_model, y_pred, average="macro", zero_division=0))
                    metrics = {
                        "accuracy": test_score,
                        "precision": prec,
                        "recall": rec,
                        "f1": f1_w,
                        "f1_macro": f1_m,
                        "cohen_kappa": float(cohen_kappa_score(y_test_model, y_pred)),
                        "confusion_matrix": confusion_matrix(y_test_model, y_pred).tolist(),
                    }
                    try:
                        if y_test_model.nunique() >= 2:
                            probabilities = pipeline.predict_proba(X_test)
                            if len(label_encoder.classes_) == 2:
                                auc = float(roc_auc_score(y_test_model, probabilities[:, 1]))
                                pr_auc = float(average_precision_score(y_test_model, probabilities[:, 1]))
                            else:
                                auc = float(roc_auc_score(
                                    y_test_model,
                                    probabilities,
                                    multi_class="ovr",
                                    average="weighted",
                                    labels=np.arange(len(label_encoder.classes_)),
                                ))
                        else:
                            metric_error = "ROC-AUC requires at least two classes in held-out test split."
                    except Exception as exc:
                        metric_error = f"ROC-AUC/PR-AUC unavailable: {exc}"
                    metrics.update({"roc_auc": auc, "pr_auc": pr_auc, "metric_error": metric_error})
                    primary_score = test_score
                    primary_metric = "Accuracy"
                    acc_compat = test_score
                else:
                    # R² is undefined for a one-row held-out set; keep it null
                    # rather than allowing NaN to poison model comparisons.
                    y_true_arr = y_test_model.to_numpy(dtype=float)
                    y_pred_arr = np.asarray(y_pred, dtype=float)
                    r2_val = float(r2_score(y_true_arr, y_pred_arr)) if len(y_true_arr) >= 2 else None
                    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
                    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
                    rmse = float(np.sqrt(mse))
                    mape = None
                    mape_note = None
                    if len(y_true_arr) >= 1 and np.all(np.abs(y_true_arr) > 1e-9):
                        mape = float(np.mean(np.abs((y_true_arr - y_pred_arr) / y_true_arr)) * 100.0)
                    else:
                        mape_note = "MAPE omitted because test target contains zero or near-zero values."
                    residuals = residual_diagnostics(y_true_arr, y_pred_arr)
                    metrics = {
                        "r2": r2_val,
                        "rmse": rmse,
                        "mae": mae,
                        "mse": mse,
                        "mape": mape,
                        "mape_note": mape_note,
                        "residuals": residuals,
                        "metric_error": None if r2_val is not None else "R² requires at least two held-out rows.",
                    }
                    primary_score = r2_val
                    primary_metric = "R²"
                    acc_compat = None

                result = {
                    "name": name,
                    "acc": acc_compat,
                    "auc": auc,
                    "primary_score": primary_score,
                    "primary_metric": primary_metric,
                    "cv_mean": cv_mean,
                    "cv_std": cv_std,
                    "cv_error": cv_error,
                    "metrics": metrics,
                    "feature_importance": feature_importance,
                    "residuals": residuals,
                }
                results.append(result)
                # Held-out metrics are evaluation only. If genuine CV is not
                # available, no model is promoted as "best" using the test set.
                if cv_mean is not None and np.isfinite(cv_mean) and cv_mean > best_selection_score:
                    best_selection_score = cv_mean
                    best_pipeline = pipeline
                    best_result = result
            except Exception as exc:
                results.append({
                    "name": name,
                    "acc": None,
                    "auc": None,
                    "primary_score": None,
                    "primary_metric": "Accuracy" if is_classification else "R²",
                    "cv_mean": cv_mean,
                    "cv_std": cv_std,
                    "cv_error": cv_error,
                    "error": str(exc),
                })

        if best_pipeline is None or best_result is None:
            return error_result(
                "No candidate had a finite three-fold CV score; held-out metrics were not used for model selection.",
                len(X_train),
                len(X_test),
                models=results,
                target=selected_target,
                target_status="selected",
                target_rationale=target_rationale,
                column_roles=column_roles,
                leakage_diagnostics=leakage_diag,
            )

        high_score_audit = _run_high_score_leakage_audit(
            X_train, y_train_model, best_result, is_classification
        )
        leakage_diag["high_score_audit"] = high_score_audit
        if high_score_audit.get("warning"):
            leakage_diag["alerts"].append(high_score_audit["warning"])

        from backend.agents.preprocessing import DataMateModel
        model_artifact = DataMateModel(best_pipeline, label_encoder=label_encoder)
        model_path = None
        persistence_error = None
        try:
            model_filename = self.artifacts_dir / f"best_model_{time.time_ns()}.joblib"
            joblib.dump(model_artifact, model_filename)
            model_path = str(model_filename)
        except Exception as exc:
            persistence_error = str(exc)

        best_metrics = best_result.get("metrics", {})
        best_entry = {
            "name": best_result["name"],
            "accuracy": best_result["acc"] if is_classification else None,
            "auc": best_result["auc"] if is_classification else None,
            "primary_score": best_result["primary_score"],
            "primary_metric": best_result["primary_metric"],
            "model_path": model_path,
            "selection_metric": scoring,
            "selection_metric_label": selection_metric_label,
            "cv_mean": best_result["cv_mean"],
            "cv_std": best_result["cv_std"],
        }
        if not is_classification:
            best_entry.update({
                "r2": best_metrics.get("r2"),
                "rmse": best_metrics.get("rmse"),
                "mae": best_metrics.get("mae"),
                "mape": best_metrics.get("mape"),
            })
        else:
            best_entry.update({
                "precision": best_metrics.get("precision"),
                "recall": best_metrics.get("recall"),
                "f1": best_metrics.get("f1"),
            })

        output = {
            "models": results,
            "best": best_entry,
            "cv_mean": best_result["cv_mean"],
            "cv_std": best_result["cv_std"],
            "selection_metric_label": selection_metric_label,
            "shap_top_features": best_result.get("feature_importance") or [],
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "imbalance_info": imbalance_info,
            "split_strategy": split_strategy,
            "cv_strategy": cv_strategy,
            "group_column": detected_group_col,
            "time_column": time_col,
            "task_type": "classification" if is_classification else "regression",
            "target": selected_target,
            "target_status": "selected",
            "target_rationale": target_rationale,
            "requires_target_confirmation": False,
            "candidate_targets": [selected_target],
            "column_roles": column_roles,
            "leakage_diagnostics": leakage_diag,
            "modeling_skipped": False,
            "label_mapping": label_mapping,
            "persistence_error": persistence_error,
        }

        fingerprint = dataframe_fingerprint(df_clean)
        if fingerprint:
            cache_key = self._cache.key(
                "model_validation",
                [DataMateAgent._model_validation, resolve_target_selection, detect_feature_leakage],
                [fingerprint],
                {
                    "target": selected_target,
                    "split": split_strategy,
                    "cv": cv_strategy,
                    "scoring": scoring,
                    "group_col": detected_group_col,
                },
            )
            if self._cache.store(
                cache_key,
                meta={"step": "model_validation", "model_path": model_path},
                json_items={"result.json": _json_safe(output)},
                models={"best_model.joblib": model_artifact},
            ):
                output["best"]["cache_key"] = cache_key
        return output

        
    def _business_intelligence(self, df: pd.DataFrame, model_results: Optional[dict] = None):
        """Extract dataset-grounded observations without fabricated model claims."""
        missing_count = int(df.isnull().sum().sum())
        observations = [
            f"Analysis covers {len(df)} rows and {len(df.columns)} columns.",
            f"Detected {missing_count} missing cells; imputation is fitted inside cross-validation folds on training data only.",
        ]
        if model_results:
            if model_results.get("modeling_skipped"):
                observations.append(
                    model_results.get("target_rationale")
                    or "No unambiguous prediction target selected; completed exploratory analysis without predictive modeling."
                )
            elif model_results.get("target"):
                observations.append(
                    f"Target '{model_results['target']}' ({model_results.get('task_type', 'unknown')}) evaluated with '{model_results.get('split_strategy', 'random')}' split."
                )
            leak_diag = model_results.get("leakage_diagnostics") or {}
            if leak_diag.get("direct_leakage_detected"):
                dropped = [item["feature"] for item in leak_diag.get("direct_leakage_features", [])]
                observations.append(f"Direct target leakage detected and excluded from modeling: {', '.join(dropped)}.")
            if (leak_diag.get("high_score_audit") or {}).get("triggered"):
                observations.append("Suspiciously high score triggered leakage audit; do not interpret high R²/accuracy alone as proof of model quality.")
        observations.append("Review held-out metrics, residual diagnostics, and data-quality alerts before deployment.")
        numeric = df.select_dtypes(include=[np.number])
        if numeric.shape[1] > 1:
            corr = numeric.corr().abs()
            np.fill_diagonal(corr.values, 0)
            if not corr.empty and float(corr.max().max()) >= 0.9:
                observations.append("A numeric feature pair has |correlation| >= 0.9; review potential redundancy.")
        return observations

    def _generate_pdf_report(self, df, dq_score, missing, stats, models, biz, heatmap, goal, ds_name="dataset"):
        """Generates the v2.0 Enterprise Professional PDF using ReportLab."""
        from xml.sax.saxutils import escape as _xml_escape

        timestamp = int(time.time())
        filename = self.artifacts_dir / f"{ds_name}_executive_report_{timestamp}.pdf"
        if filename.exists():
            filename = self.artifacts_dir / f"{ds_name}_executive_report_{time.time_ns()}.pdf"

        doc = SimpleDocTemplate(
            str(filename),
            pagesize=letter,
            leftMargin=48,
            rightMargin=48,
            topMargin=48,
            bottomMargin=48,
        )
        usable_width = float(doc.width)  # ~516 pt on letter with 48pt margins
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            'TitleStyle',
            parent=styles['Heading1'],
            fontSize=22,
            leading=26,
            spaceAfter=12,
            textColor=colors.HexColor('#1E3A8A'),
        )
        h2_style = ParagraphStyle(
            'H2',
            parent=styles['Heading2'],
            fontSize=14,
            leading=18,
            spaceBefore=14,
            spaceAfter=8,
            textColor=colors.HexColor('#2563EB'),
            keepWithNext=True,
        )
        subhead_style = ParagraphStyle(
            'SubHead',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=10,
            leading=14,
            spaceBefore=6,
            spaceAfter=4,
            keepWithNext=True,
        )
        normal_style = ParagraphStyle('BodyTextClean', parent=styles['Normal'], fontSize=9.5, leading=13, spaceAfter=4)
        cell_style = ParagraphStyle('TableCell', parent=styles['Normal'], fontSize=8.5, leading=11)
        header_cell_style = ParagraphStyle(
            'TableHeaderCell',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=8.5,
            leading=11,
            textColor=colors.whitesmoke,
        )

        elements = []

        # 1. Header & Executive Summary
        elements.append(Paragraph("Syntera Data Science Analysis Report", title_style))
        elements.append(Paragraph("Enterprise v2.0 AI Generated", styles['Italic']))
        if goal:
            elements.append(Spacer(1, 10))
            elements.append(Paragraph(f"<b>Business Goal:</b> {_xml_escape(str(goal))}", normal_style))
        elements.append(Spacer(1, 16))

        elements.append(Paragraph("1. Executive Summary", h2_style))
        for b in biz:
            elements.append(Paragraph(f"• {_xml_escape(str(b))}", normal_style))
        elements.append(Spacer(1, 10))

        # 2. Data Quality Certification
        elements.append(Paragraph("2. Data Quality Certification", h2_style))
        elements.append(Paragraph(f"<b>Total Rows Analyzed:</b> {len(df):,}", normal_style))
        elements.append(Paragraph(f"<b>Total Features:</b> {len(df.columns):,}", normal_style))
        if getattr(self, "_preview_info", None):
            pi = self._preview_info
            elements.append(Paragraph(
                f"<b>PREVIEW: sampled {pi['sampled']:,} of {pi['total']:,} rows</b> ({_xml_escape(str(pi['method']))})",
                normal_style,
            ))

        color_name = "green" if dq_score >= 90 else ("orange" if dq_score >= 70 else "red")
        elements.append(Paragraph(f"<b>Data Quality Score:</b> <font color='{color_name}'>{dq_score}/100</font>", normal_style))

        elements.append(Spacer(1, 8))
        sorted_missing = sorted(
            ((str(k), int(v)) for k, v in (missing or {}).items() if int(v) > 0),
            key=lambda item: (-item[1], item[0]),
        )[:10]
        if sorted_missing:
            missing_title = Paragraph("<b>Top 10 Columns by Missingness:</b>", subhead_style)
            total_rows = max(len(df), 1)
            missing_data = [[
                Paragraph("<b>Feature</b>", cell_style),
                Paragraph("<b>Missing Count</b>", cell_style),
                Paragraph("<b>Missing %</b>", cell_style),
            ]]
            for col_name, count in sorted_missing:
                pct = (count / total_rows) * 100.0
                missing_data.append([
                    Paragraph(_xml_escape(col_name), cell_style),
                    Paragraph(f"{count:,}", cell_style),
                    Paragraph(f"{pct:.1f}%", cell_style),
                ])
            t_missing = Table(
                missing_data,
                colWidths=[usable_width * 0.56, usable_width * 0.22, usable_width * 0.22],
                repeatRows=1,
            )
            t_missing.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#F1F5F9')),
                ('ALIGN', (1, 0), (-1, -1), 'RIGHT'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ]))
            elements.append(KeepTogether([missing_title, t_missing]))
        else:
            elements.append(Paragraph("<b>Missing Values Overview:</b> No missing values detected across any column (0 cells, 0.0%).", normal_style))

        # 3. Exploratory Data Analysis (no forced PageBreak; keep headings, captions, and charts together)
        sec3_heading = Paragraph("3. Exploratory Data Analysis", h2_style)
        heatmap_info = stats.get("_heatmap_info", {}) if isinstance(stats, dict) else {}
        if heatmap and Path(heatmap).exists():
            if heatmap_info.get("filtered"):
                heatmap_caption = (
                    f"Correlation Heatmap (Top {heatmap_info.get('plotted_columns')} of "
                    f"{heatmap_info.get('total_numeric_columns')} numeric features; annotations disabled for readability):"
                )
            else:
                heatmap_caption = "Correlation Heatmap:"
            elements.append(KeepTogether([
                sec3_heading,
                Paragraph(_xml_escape(heatmap_caption), subhead_style),
                Spacer(1, 4),
                _scaled_image_flowable(Path(heatmap), max_width=min(470.0, usable_width), max_height=340.0),
                Spacer(1, 10),
            ]))
        else:
            elements.append(sec3_heading)

        top_pairs = stats.get("_top_correlated_pairs", []) if isinstance(stats, dict) else []
        if top_pairs:
            pairs_title = Paragraph("<b>Top Correlated Feature Pairs:</b>", subhead_style)
            pair_rows = [[
                Paragraph("Feature 1", header_cell_style),
                Paragraph("Feature 2", header_cell_style),
                Paragraph("Pearson r", header_cell_style),
            ]]
            for pair in top_pairs[:10]:
                pair_rows.append([
                    Paragraph(_xml_escape(str(pair["feature_1"])), cell_style),
                    Paragraph(_xml_escape(str(pair["feature_2"])), cell_style),
                    Paragraph(f"{pair['correlation']:.3f}", cell_style),
                ])
            t_pairs = Table(
                pair_rows,
                colWidths=[usable_width * 0.41, usable_width * 0.41, usable_width * 0.18],
                repeatRows=1,
            )
            t_pairs.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E3A8A')),
                ('ALIGN', (2, 0), (2, -1), 'RIGHT'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ]))
            elements.append(KeepTogether([pairs_title, t_pairs, Spacer(1, 10)]))

        pca_info = stats.get("_pca", {}) if isinstance(stats, dict) else {}
        pca_path = Path(pca_info.get("plot_path", "")) if pca_info.get("plot_path") else None
        if pca_path and pca_path.is_file():
            pca_caption = (
                "PCA 2D Projection — explained variance: "
                + ", ".join(f"{value:.1%}" for value in pca_info.get("explained_variance_ratio", []))
            )
            elements.append(KeepTogether([
                Paragraph(_xml_escape(pca_caption), subhead_style),
                Spacer(1, 4),
                _scaled_image_flowable(pca_path, max_width=min(440.0, usable_width), max_height=300.0),
                Spacer(1, 10),
            ]))

        alerts = list(stats.get("_alerts", [])) if isinstance(stats, dict) else []
        leak_diag = models.get("leakage_diagnostics") or {}
        alerts.extend(leak_diag.get("alerts", []))
        if models.get("imbalance_info", {}).get("is_severe"):
            alerts.append("Severe target imbalance: accuracy is secondary to PR-AUC/F1 and Cohen's kappa.")
        if models.get("best", {}).get("name") and models.get("cv_mean") is None:
            alerts.append("Three-fold cross-validation was unavailable; held-out metrics require caution.")
        for model in models.get("models", []):
            residuals = model.get("residuals") or {}
            if residuals.get("worse_than_mean_baseline"):
                alerts.append(f"{model['name']}: residual error exceeds the mean-prediction baseline.")
        if models.get("error"):
            alerts.append(models["error"])
        if alerts:
            alert_items = [Paragraph("<b>Diagnostic Alerts</b>", subhead_style)]
            for alert in dict.fromkeys(alerts):
                alert_items.append(Paragraph(f"• {_xml_escape(str(alert))}", normal_style))
            elements.append(KeepTogether(alert_items[:6]))
            for extra_alert in alert_items[6:]:
                elements.append(extra_alert)

        # 4. Target Selection & Model Performance Comparison
        elements.append(Paragraph("4. Target Selection & Model Validation", h2_style))
        if models.get("target"):
            elements.append(Paragraph(f"<b>Selected Target:</b> {_xml_escape(str(models['target']))}", normal_style))
        if models.get("target_rationale"):
            elements.append(Paragraph(f"<b>Target Selection Rationale:</b> {_xml_escape(str(models['target_rationale']))}", normal_style))
        if models.get("split_strategy"):
            elements.append(Paragraph(
                f"<b>Validation Split Strategy:</b> {_xml_escape(str(models['split_strategy']))} "
                f"(CV: {_xml_escape(str(models.get('cv_strategy', 'kfold_3')))}, "
                f"train={models.get('train_samples', 0):,}, test={models.get('test_samples', 0):,})",
                normal_style,
            ))

        if models.get("modeling_skipped"):
            elements.append(Spacer(1, 6))
            elements.append(Paragraph(
                "<b>Modeling Status:</b> Predictive modeling skipped — exploratory data analysis completed.",
                normal_style,
            ))
            if models.get("candidate_targets"):
                cands = ", ".join(_xml_escape(str(c)) for c in models["candidate_targets"][:10])
                elements.append(Paragraph(f"<b>Candidate Target Columns:</b> {cands}", normal_style))
        elif models.get("models"):
            elements.append(Spacer(1, 6))
            task_type = (models.get("task_type") or "").lower()
            if task_type == "classification":
                model_data = [[
                    Paragraph("Model Name", header_cell_style),
                    Paragraph("Accuracy", header_cell_style),
                    Paragraph("Precision", header_cell_style),
                    Paragraph("Recall", header_cell_style),
                    Paragraph("F1", header_cell_style),
                    Paragraph("ROC-AUC", header_cell_style),
                    Paragraph("CV Mean ± Std", header_cell_style),
                ]]
                for m in models["models"]:
                    mm = m.get("metrics") or {}
                    cv_str = (
                        f"{_format_metric(m.get('cv_mean'))} ± {_format_metric(m.get('cv_std'))}"
                        if m.get("cv_mean") is not None
                        else "N/A"
                    )
                    model_data.append([
                        Paragraph(_xml_escape(str(m.get("name", "N/A"))), cell_style),
                        Paragraph(_format_metric(mm.get("accuracy", m.get("acc")), "pct"), cell_style),
                        Paragraph(_format_metric(mm.get("precision"), "pct"), cell_style),
                        Paragraph(_format_metric(mm.get("recall"), "pct"), cell_style),
                        Paragraph(_format_metric(mm.get("f1"), "pct"), cell_style),
                        Paragraph(_format_metric(mm.get("roc_auc", m.get("auc")), "float", 3), cell_style),
                        Paragraph(cv_str, cell_style),
                    ])
                col_widths = [116, 56, 56, 52, 52, 60, 124]
            else:
                model_data = [[
                    Paragraph("Model Name", header_cell_style),
                    Paragraph("R²", header_cell_style),
                    Paragraph("RMSE", header_cell_style),
                    Paragraph("MAE", header_cell_style),
                    Paragraph("MAPE", header_cell_style),
                    Paragraph("CV Mean ± Std", header_cell_style),
                ]]
                for m in models["models"]:
                    mm = m.get("metrics") or {}
                    cv_str = (
                        f"{_format_metric(m.get('cv_mean'))} ± {_format_metric(m.get('cv_std'))}"
                        if m.get("cv_mean") is not None
                        else "N/A"
                    )
                    model_data.append([
                        Paragraph(_xml_escape(str(m.get("name", "N/A"))), cell_style),
                        Paragraph(_format_metric(mm.get("r2"), "float", 3), cell_style),
                        Paragraph(_format_metric(mm.get("rmse"), "scale"), cell_style),
                        Paragraph(_format_metric(mm.get("mae"), "scale"), cell_style),
                        Paragraph(_format_metric(mm.get("mape"), "mape"), cell_style),
                        Paragraph(cv_str, cell_style),
                    ])
                col_widths = [124, 58, 72, 72, 66, 124]

            t_model = Table(model_data, colWidths=col_widths, repeatRows=1)
            t_model.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E3A8A')),
                ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ]))

            best_info = models.get("best") or {}
            best_name = best_info.get("name") or "None"
            sel_label = models.get("selection_metric_label") or best_info.get("selection_metric") or "CV score"
            cv_mean_fmt = _format_metric(models.get("cv_mean"))
            cv_std_fmt = _format_metric(models.get("cv_std"))
            best_summary = Paragraph(
                f"<b>Best Model Selected:</b> {_xml_escape(str(best_name))} "
                f"(selected by {_xml_escape(str(sel_label))}: CV Mean = {cv_mean_fmt} ± {cv_std_fmt})",
                normal_style,
            )
            elements.append(KeepTogether([t_model, Spacer(1, 10), best_summary]))

        # Build PDF
        doc.build(elements)
        return filename

    def _run_comparative_analysis(
        self,
        file_paths: List[str],
        goal: str,
        target: Optional[str] = None,
        confirm_target: bool = False,
        group_col: Optional[str] = None,
    ) -> dict:
        """Benchmarks multiple datasets against each other (Phase 2)."""
        comparisons = []
        best_overall = None
        best_score = -1.0

        for fp in file_paths:
            try:
                # Run the standard pipeline for a single file
                df, dq_score, missing = self._data_quality_certification([fp], target=target)
                stats, heatmap = self._statistical_analysis(df)
                model_results = self._model_validation(
                    df, target_col=target, goal=goal, confirm_target=confirm_target, group_col=group_col
                )

                best_info = model_results.get('best', {})
                primary_score = best_info.get('primary_score')
                if primary_score is None:
                    primary_score = best_info.get('accuracy')
                metric_label = best_info.get('primary_metric') or ('Accuracy' if model_results.get('task_type') == 'classification' else 'Score')
                numeric_score = float(primary_score) if isinstance(primary_score, (int, float)) and np.isfinite(primary_score) else 0.0

                comparisons.append({
                    'source': Path(fp).name,
                    'rows': len(df),
                    'dq_score': dq_score,
                    'primary_score': primary_score,
                    'metric_label': metric_label,
                    'best_model': best_info.get('name') or 'N/A (EDA only)',
                })

                bounded_score = max(0.0, min(1.0, numeric_score))
                combined_score = (bounded_score * 0.7 * 100) + (dq_score * 0.3)
                if combined_score > best_score:
                    best_score = combined_score
                    best_overall = comparisons[-1]

            except Exception as e:
                comparisons.append({
                    'source': Path(fp).name,
                    'error': str(e)
                })

        # Generate Comparative PDF
        timestamp = int(time.time())
        report_path = self.artifacts_dir / f"syntera_comparative_benchmark_{timestamp}.pdf"

        doc = SimpleDocTemplate(str(report_path), pagesize=letter, leftMargin=48, rightMargin=48, topMargin=48, bottomMargin=48)
        styles = getSampleStyleSheet()
        elements = [
            Paragraph("Syntera Multi-Source Benchmark Report", styles['Title']),
            Spacer(1, 20),
            Paragraph("Phase 2 AGI Infrastructure: Comparative Analysis", styles['Italic']),
            Spacer(1, 20)
        ]

        data = [["Data Source", "Rows", "DQ Score", "Best Model", "Primary Metric"]]
        for comp in comparisons:
            if 'error' in comp:
                data.append([comp['source'], "ERROR", "N/A", "N/A", "N/A"])
            else:
                score_val = comp.get('primary_score')
                if score_val is None:
                    score_txt = "N/A"
                elif comp.get('metric_label') == 'Accuracy':
                    score_txt = f"{score_val * 100:.1f}% (Acc)"
                else:
                    score_txt = f"{score_val:.3f} ({comp.get('metric_label')})"
                data.append([
                    comp['source'],
                    str(comp['rows']),
                    f"{comp['dq_score']}/100",
                    comp['best_model'],
                    score_txt,
                ])

        t = Table(data, colWidths=[140, 60, 65, 135, 110], repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E3A8A')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
        ]))
        elements.append(t)

        if best_overall:
            elements.append(Spacer(1, 20))
            elements.append(Paragraph(f"<b>Optimal Data Source Recommendation:</b> {best_overall['source']}", styles['Heading3']))
            score_val = best_overall.get('primary_score')
            score_desc = _format_metric(score_val, "pct" if best_overall.get("metric_label") == "Accuracy" else "float")
            elements.append(Paragraph(
                f"This source achieved the highest weighted score between Data Quality ({best_overall['dq_score']}/100) and Model Score ({best_overall.get('metric_label')}: {score_desc}).",
                styles['Normal'],
            ))

        doc.build(elements)

        return {
            'eda_summary': {'files': len(file_paths), 'data_quality_score': f"{best_overall['dq_score']}/100" if best_overall else "N/A"},
            'best_model': {
                'name': f"Optimal Source: {best_overall['source']}" if best_overall else "N/A",
                'primary_score': best_overall.get('primary_score') if best_overall else None,
            },
            'report_pdf': str(report_path)
        }

