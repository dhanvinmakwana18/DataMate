import time
from pathlib import Path
from typing import List, Dict, Any
import concurrent.futures

import pandas as pd


def _missingness_chart(quality_results: Dict[str, Any], artifacts_dir: Path):
    """Build a real missing-value chart from quality results, or return None."""
    issues = quality_results.get("issues_detected", {}) if isinstance(quality_results, dict) else {}
    raw_missing = issues.get("missing_values", {})
    if not isinstance(raw_missing, dict):
        return None

    pairs = []
    for column, count in raw_missing.items():
        try:
            value = float(count)
        except (TypeError, ValueError):
            continue
        if value > 0:
            pairs.append((str(column), value))
    if not pairs:
        return None

    pairs.sort(key=lambda item: item[1], reverse=True)
    top = pairs[:12]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [name if len(name) <= 38 else name[:35] + "..." for name, _ in top]
    values = [count for _, count in top]
    labels.reverse()
    values.reverse()

    fig_height = max(3.5, 1.8 + 0.36 * len(top))
    fig, ax = plt.subplots(figsize=(8.5, fig_height))
    ax.barh(labels, values, color="#E8483F")
    ax.set_title("Top Columns by Missing-Value Count")
    ax.set_xlabel("Missing values in the analyzed sample")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    path = artifacts_dir / f"missingness_{time.time_ns()}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    from backend.reporting.models import ChartData

    return ChartData(
        title="Missing Values by Column",
        path=str(path),
        what_it_means=f"Ranks the top {len(top)} columns by observed missing-value count in the analyzed sample.",
        why_it_matters="Identifies which fields require cleaning or caution before modeling and interpretation.",
    )


class SwarmOrchestrator:
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        from backend.core.paths import get_reports_dir
        self.artifacts_dir = get_reports_dir()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        # Initialize 9 Agents lazily on orchestrator construction (keeps CLI import fast)
        from backend.agents.datamate import DataMateAgent # (1) Data Engineer
        from backend.agents.quality import DataQualitySpecialist # (2) Quality
        from backend.agents.eda import EDASpecialist # (3) EDA
        from backend.agents.anomaly import AnomalyDetector # (4) Anomaly
        from backend.agents.feature_engineer import FeatureEngineeringAgent # (5) Feature Engineer
        from backend.agents.model_evaluator import ModelEvaluationAgent # (6) ML Evaluator
        from backend.agents.stats import StatisticalAnalyst # (7) Stats
        from backend.agents.visualization import VisualizationSpecialist # (8) Viz
        from backend.agents.bi_analyst import BusinessIntelligenceAgent # (9) Business Analyst
        from backend.agents.target_validator import TargetInferenceEngine
        from backend.agents.descriptive import DescriptiveAnalyst
        from backend.agents.intent_router import IntentRouter

        self.data_engineer = DataMateAgent()
        self.quality_specialist = DataQualitySpecialist()
        self.eda_specialist = EDASpecialist()
        self.anomaly_detector = AnomalyDetector()
        self.feature_engineer = FeatureEngineeringAgent()
        self.ml_evaluator = ModelEvaluationAgent()
        self.statistical_analyst = StatisticalAnalyst()
        self.viz_specialist = VisualizationSpecialist()
        self.business_analyst = BusinessIntelligenceAgent()
        self.target_validator = TargetInferenceEngine()
        self.descriptive_analyst = DescriptiveAnalyst()
        self.intent_router = IntentRouter()

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def run_full_stack(self, file_paths: List[str] = None, goal: str = None, format_output: str = None, df_provided: Any = None) -> Dict[str, Any]:
        self._log("\n[Orchestrator] 🚀 Initiating Full-Stack Swarm Execution...")
        start_time = time.time()
        import concurrent.futures
        
        # Output format resolution: default to generating the PDF report — the
        # Executive Report is the primary deliverable. Use format_output="terminal"
        # (or --format terminal) to skip PDF generation.
        if not format_output:
            format_output = "pdf"
        
        # ---------------------------------------------------------
        # PHASE 1: Data Ingestion & Intent Routing
        # ---------------------------------------------------------
        self._log("\n[Orchestrator] Phase 1: Ingestion & Intent Validation...")
        if df_provided is not None:
            df_raw = df_provided.copy()
            dq_score = 100
            missing = 0
        else:
            if not file_paths:
                return {'error': "No data provided."}
            df_raw, dq_score, missing = self.data_engineer._data_quality_certification(file_paths)
            
        intent_plan = self.intent_router.route(df_raw, goal)
        intent = intent_plan.get("intent", "predictive")
        is_descriptive = (intent == "descriptive")
        
        if is_descriptive:
            self._log("\n[ANALYSIS PLAN CORRECTED]")
            self._log("What happened:\nYour question asks for analysis that can be derived directly from the dataset.")
            self._log("DataMate is switching to descriptive analysis and ranking/aggregating data.")
            self._log("Machine-learning training is not required for this request.")
            target_col = intent_plan.get("target_column") or df_raw.columns[-1]
        else:
            target_hint = None
            if goal:
                for col in df_raw.columns:
                    if col.lower() in goal.lower():
                        target_hint = col
                        break
            
            target_col, validation_result = self.target_validator.infer_target_column(df_raw, target_hint)
            self._log(f"[Target Validator] 🎯 Inferred Target: {target_col} (Type: {validation_result.target_type.value})")
            
            # Check and drop blockers
            cols_to_drop = []
            for col in df_raw.columns:
                if col != target_col:
                    res = self.target_validator.validate_target_column(df_raw, col)
                    if res.target_type.value in ["id_column", "free_text"]:
                        cols_to_drop.append(col)
                        
            if cols_to_drop:
                self._log(f"[Target Validator] 🗑️ Dropping ID/Text columns: {', '.join(cols_to_drop)}")
                df_raw = df_raw.drop(columns=cols_to_drop)
                
            if not target_col:
                target_col = df_raw.columns[-1]
                self._log(f"[Target Validator] ⚠️ Target not found. Falling back to {target_col}")

        # ---------------------------------------------------------
        # PHASE 2: Parallel Quality & EDA
        # ---------------------------------------------------------
        self._log("\n[Orchestrator] Phase 2: Parallel Validation & Exploration...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            future_quality = executor.submit(self.quality_specialist.validate, df_raw.copy())
            future_eda = executor.submit(self.eda_specialist.preliminary_insights, df_raw.copy())
            quality_results = future_quality.result()
            eda_results = future_eda.result()

        df_clean = quality_results['df_clean']

        fe_results = {}
        me_results = {}
        stat_results = {}
        
        if is_descriptive:
            # ---------------------------------------------------------
            # PHASE 3: Descriptive Analytics
            # ---------------------------------------------------------
            self._log("\n[Orchestrator] Phase 3: Descriptive Analysis & Ranking...")
            desc_results = self.descriptive_analyst.execute(df_clean, target_col, goal)
            
            full_engineered_df = df_clean.copy()
            # Construct a fallback structure so reporting doesn't crash
            me_results = {
                'name': 'Descriptive Analysis Only',
                'accuracy': 1.0,
                'metrics': {},
                'task_type': 'Descriptive',
                'metric_name': 'N/A'
            }
            # Pre-feed the insights from descriptive analysis
            bi_insights = desc_results.get("insights", [])
            
        else:
            # ---------------------------------------------------------
            # PHASE 3: Sequential Anomaly & Feature Engineering
            # ---------------------------------------------------------
            self._log("\n[Orchestrator] Phase 3: Anomaly Detection & Feature Engineering...")
            df_clean, anomaly_results = self.anomaly_detector.flag_anomalies(df_clean, target_col)
            
            is_numeric = pd.api.types.is_numeric_dtype(df_clean[target_col])
            n_unique_target = df_clean[target_col].nunique()
            is_classification = (not is_numeric) or (n_unique_target < 20)
            
            if is_classification and n_unique_target > 100:
                print("\n[PROBLEM DETECTED]")
                self._log("What happened:\nThe selected target column has too many unique categories.")
                print("Why it happened:\nHigh cardinality targets (e.g. IDs) cause memory crashes.")
                print("Impact:\nCannot evaluate predictive models safely.")
                print("Status:\nFailed")
                raise ValueError(f"Target column '{target_col}' has {n_unique_target} unique classes. Too high for classification.")
                
            from backend.agents.leakage_guard import (
                find_time_column,
                split_chronological,
                split_random_stratified,
            )

            df_clean = df_clean.dropna(subset=[target_col]).copy()
            time_col = find_time_column(df_clean.drop(columns=[target_col]))
            if time_col:
                X_train_split, X_test_split, y_train_split, y_test_split = split_chronological(
                    df_clean, target_col, test_size=0.2, time_col=time_col
                )
            else:
                X_train_split, X_test_split, y_train_split, y_test_split = split_random_stratified(
                    df_clean, target_col, test_size=0.2, random_state=42
                )

            train_df = X_train_split.copy()
            test_df = X_test_split.copy()
            train_df[target_col] = y_train_split
            test_df[target_col] = y_test_split
            # The timestamp defines the split boundary and is not one-hot encoded
            # as a high-cardinality model feature.
            train_df = train_df.drop(columns=[time_col], errors="ignore")
            test_df = test_df.drop(columns=[time_col], errors="ignore")

            fe_results = self.feature_engineer.execute(train_df, test_df, target_col)
            df_train_eng = fe_results.get('train_df', train_df)
            df_test_eng = fe_results.get('test_df', test_df)
            
            # ModelEvaluationAgent owns fold-internal preprocessing. Feature
            # engineering above remains available for diagnostics/reporting but
            # its full-training-partition transforms are not passed into CV.
            X_train = train_df.drop(columns=[target_col])
            y_train = train_df[target_col]
            X_test = test_df.drop(columns=[target_col])
            y_test = test_df[target_col]

            # ---------------------------------------------------------
            # PHASE 4: Parallel ML Training & Statistical Validation
            # ---------------------------------------------------------
            self._log("\n[Orchestrator] Phase 4: Parallel ML Training & Statistical Validation...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                future_ml = executor.submit(
                    self.ml_evaluator.execute,
                    X_train, X_test, y_train, y_test, is_classification,
                    time_ordered=bool(time_col),
                )
                future_stats = executor.submit(self.statistical_analyst.execute, df_clean, target_col, {})
                me_results = future_ml.result()
                stat_results = future_stats.result()
                
            full_engineered_df = pd.concat([df_train_eng, df_test_eng])
            bi_insights = None

        # ---------------------------------------------------------
        # PHASE 5: Parallel Visualization & BI Reporting
        # ---------------------------------------------------------
        self._log("\n[Orchestrator] Phase 5: Visualization & BI Reporting...")
        
        viz_results = {}
        if is_descriptive:
            self._log("[Orchestrator] ⏩ Bypassing external BI and Visualizations for simple descriptive request.")
            bi_results = {
                "insights": bi_insights,
                "roi_projection": "Not applicable for descriptive analysis.",
                "recommendations": ["Review the core data directly."],
                "final_conclusion": "Descriptive analysis complete.",
                "business_problem": goal or "Explore the supplied dataset and summarize observed patterns.",
                "business_interpretation": "Descriptive findings summarize the supplied data; no predictive model is claimed.",
                "deployment_readiness": "Not applicable (descriptive analysis)",
                "recommendation": "Descriptive analysis complete.",
                "risks": ["Interpretation is limited to the supplied data and selected analysis scope."],
                "target_column": desc_results.get("target_column"),
                "top_records": desc_results.get("top_records"),
                "display_cols": desc_results.get("display_cols")
            }
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                future_viz = executor.submit(self.viz_specialist.create_charts, df_clean, target_col)
                future_bi = executor.submit(self.business_analyst.execute, full_engineered_df, me_results, goal=goal)
                
                try:
                    viz_results = future_viz.result(timeout=60)
                except concurrent.futures.TimeoutError:
                    print("\n[ANALYSIS COMPONENT TOOK TOO LONG]")
                    self._log("What happened:\nThe visualization agent timed out.")
                    print("Impact:\nCharts will not be included in the final report.")
                    print("Action:\nDataMate is proceeding without visualizations.")
                    viz_results = {}
                except Exception as e:
                    import traceback
                    print(f"\n[DEVELOPER DIAGNOSTIC] Visualization failed: {e}")
                    print(traceback.format_exc())
                    viz_results = {}
                    
                try:
                    bi_results = future_bi.result(timeout=60)
                    if is_descriptive and bi_insights:
                        bi_results["insights"] = bi_insights + bi_results.get("insights", [])
                        bi_results["roi_projection"] = "Not applicable for descriptive analysis."
                except concurrent.futures.TimeoutError:
                    print("\n[ANALYSIS COMPONENT TOOK TOO LONG]")
                    self._log("What happened:\nThe business-intelligence component did not finish within its configured time limit.")
                    print("Impact:\nThe numerical results are available, but the additional AI-generated explanation could not be completed.")
                    print("Action:\nYour completed data analysis has been preserved. DataMate is generating a standard business summary instead of waiting indefinitely.")
                    bi_results = {
                        "insights": bi_insights if is_descriptive else ["Predictive ML training completed."],
                        "roi_projection": "Not generated due to AI timeout.",
                        "recommendations": ["Review the core data and charts directly."],
                        "final_conclusion": "The analysis succeeded but AI insights timed out."
                    }
                except Exception as e:
                    import traceback
                    print(f"\n[DEVELOPER DIAGNOSTIC] BI execution failed: {e}")
                    print(traceback.format_exc())
                    print("\n[ANALYSIS PARTIALLY COMPLETED]")
                    self._log("What happened:\nDataMate successfully calculated core results, but the optional reporting component failed.")
                    print("Impact:\nThe additional AI-generated explanation could not be completed.")
                    print("Action:\nGenerating a standard business summary from core results.")
                    bi_results = {
                        "insights": bi_insights if is_descriptive else ["Predictive ML training completed."],
                        "roi_projection": "Not generated due to AI failure.",
                        "recommendations": ["Review the core data and charts directly."],
                        "final_conclusion": "The analysis succeeded but AI insights failed."
                    }

        # ---------------------------------------------------------
        # Generate Unified Report
        # ---------------------------------------------------------
        ds_name = Path(file_paths[0]).stem if file_paths else "dataset"
        
        if 'anomaly_results' not in locals():
            anomaly_results = {}
            
        if format_output == "pdf":
            report_path = self._generate_unified_report(dq_score, quality_results, eda_results, anomaly_results, 
fe_results, me_results, stat_results, viz_results, bi_results, ds_name, df_clean.shape[0], df_clean.shape[1])
            report_str = str(report_path)
        elif format_output == "csv":
            report_str = "CSV Export Not Implemented Yet"
        else:
            report_str = "No PDF requested (Terminal Only)"
        
        total_time = round(time.time() - start_time, 2)
        self._log(f"\n[Orchestrator] ✅ Swarm Execution Complete in {total_time}s.")
        
        return {
            'best_model': me_results.get('name', 'N/A'),
            'model_accuracy': me_results.get('accuracy', 0),
            'roi_projection': bi_results.get('roi_projection', 'N/A'),
            'insights': bi_results.get('insights', []),
            'recommendations': bi_results.get('recommendations', []),
            'final_conclusion': bi_results.get('final_conclusion', ''),
            'report_pdf': report_str,
            'elapsed_time': total_time,
            'is_descriptive': is_descriptive,
            'top_records': bi_results.get('top_records'),
            'display_cols': bi_results.get('display_cols')
        }
        
    def _generate_unified_report(self, dq, quality, eda, anomaly, fe, me, stats, viz, bi, ds_name="dataset", actual_rows=0, actual_cols=0) -> Path:
        import time
        from backend.reporting.models import ReportContext, ModelMetric, ChartData
        from backend.reporting.generator import ExecutiveReportGenerator

        timestamp = int(time.time())
        path = self.artifacts_dir / f"{ds_name}_9agent_swarm_report_{timestamp}.pdf"
        
        models_tested = []
        if 'all_models' in me and isinstance(me['all_models'], list):
            for m in me['all_models']:
                models_tested.append(ModelMetric(
                    name=m.get('name', 'Unknown'),
                    cv_score=m.get('cv_score', 0.0),
                    test_score=m.get('test_score', 0.0),
                    primary_metric_name=me.get('metric_name', 'Accuracy')
                ))
        if not models_tested and 'name' in me:
             models_tested.append(ModelMetric(
                 name=me.get('name'), 
                 cv_score=me.get('metrics', {}).get('cv_score_mean', 0.0),
                 test_score=me.get('test_score'),
                 primary_metric_name=me.get('metric_name', 'Accuracy')
             ))
        
        rows = actual_rows
        cols = actual_cols
        
        charts = []
        if isinstance(viz, dict):
            for title, fpath in viz.items():
                if isinstance(fpath, str) and fpath.endswith('.png'):
                    charts.append(ChartData(
                        title=title.replace('_', ' ').title(),
                        path=fpath,
                        what_it_means=bi.get(f"{title}_meaning", "Distribution metrics indicate core patterns in the dataset."),
                        why_it_matters=bi.get(f"{title}_business", "Identifies baseline characteristics needed for operational planning.")
                    ))

        # Descriptive runs intentionally bypass the visualization agent. Preserve
        # their real missing-value findings as an appendix chart when available.
        if not charts:
            missing_chart = _missingness_chart(quality, self.artifacts_dir)
            if missing_chart is not None:
                charts.append(missing_chart)

        context = ReportContext(
            dataset_name=ds_name,
            file_paths=[ds_name + ".csv"],
            integration_strategy="Single file analyzed.",
            task_type=me.get('task_type', 'Classification'),
            target_column=bi.get('target_column') or me.get('target', 'Unknown'),
            num_rows=rows,
            num_columns=cols,
            dq_score=dq,
            missing_values=quality.get('missing_values', 0),
            anomalies_removed=anomaly.get('anomalies_detected', 0) if anomaly.get('removal_applied') else 0,
            features_engineered=fe.get('features_added', []),
            models_tested=models_tested,
            best_model=me.get('name', 'None'),
            best_test_score=me.get('test_score'),
            best_metric_name=me.get('metric_name', 'Accuracy'),
            important_factors=fe.get('optimal_features', []),
            insights=bi.get('insights', ['General insights established.']),
            business_problem=bi.get('business_problem', 'Determine key drivers and construct a predictive model.'),
            business_interpretation=bi.get('business_interpretation', 'Model correlates features to outcome.'),
            financial_impact=bi.get('roi_projection', 'Not available from the supplied data.'),
            risks_limitations=bi.get('risks', ['Data quality dictates model reliability.']),
            deployment_readiness=bi.get('deployment_readiness', 'Ready' if (me.get('test_score') is not None and me.get('test_score') > 0.7) else 'Not Ready'),
            final_recommendation=bi.get('recommendation', 'Proceed with pilot.' if (me.get('test_score') is not None and me.get('test_score') > 0.7) else 'Hold deployment.'),
            next_steps=bi.get('recommendations', ['Monitor performance.']),
            charts=charts
        )
        
        generator = ExecutiveReportGenerator(self.artifacts_dir)
        generator.generate_pdf(context, str(path))
        return path
