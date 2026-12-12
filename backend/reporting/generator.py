from pathlib import Path
from typing import Optional, Union
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from backend.reporting.models import ReportContext, ModelMetric, ChartData
from backend.core.paths import get_reports_dir

class ExecutiveReportGenerator:
    def __init__(self, output_dir: Optional[Union[Path, str]] = None, artifacts_dir: Optional[Union[Path, str]] = None):
        target = output_dir if output_dir is not None else (artifacts_dir if artifacts_dir is not None else get_reports_dir())
        self.output_dir = Path(target)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.styles = getSampleStyleSheet()
        self.title_style = ParagraphStyle('TitleStyle', parent=self.styles['Heading1'], fontSize=20, spaceAfter=20, textColor=colors.darkblue)
        self.heading_style = ParagraphStyle('HeadingStyle', parent=self.styles['Heading2'], fontSize=14, spaceAfter=10, spaceBefore=15, textColor=colors.HexColor('#2c3e50'))
        self.normal_style = ParagraphStyle('NormalStyle', parent=self.styles['Normal'], fontSize=10, spaceAfter=8, leading=14)
        self.bold_style = ParagraphStyle('BoldStyle', parent=self.styles['Normal'], fontSize=10, spaceAfter=8, leading=14, fontName='Helvetica-Bold')
        self.alert_style = ParagraphStyle('AlertStyle', parent=self.styles['Normal'], fontSize=10, spaceAfter=8, leading=14, textColor=colors.darkred)

    def _run_consistency_checks(self, context: ReportContext) -> ReportContext:
        """Enforces logical consistency before generating the report."""
        # Overfitting check for supervised learning
        if context.task_type.lower() in ['classification', 'regression'] and context.num_rows < 100:
            # For classification, near 1.0 is overfitting. For regression, depends on metric, but we flag the sample size regardless.
            if context.best_test_score is not None and context.best_test_score > 0.95 and context.best_metric_name in ['Accuracy', 'R2', 'F1', 'ROC-AUC']:
                msg = f"EXTREME OVERFITTING RISK: A near-perfect score ({context.best_test_score}) on a microscopic dataset (<100 rows) is a statistical artifact."
                if msg not in context.risks_limitations:
                    context.risks_limitations.append(msg)
                context.deployment_readiness = "Not Ready (Insufficient Data)"
                context.final_recommendation = "Suspend deployment. The dataset is vastly too small for machine learning. Gather more data."
            
        # Financial impact hallucinations
        if "roi" in context.financial_impact.lower() and context.num_rows < 100:
            context.financial_impact = "Quantitative ROI calculation cannot be established. Dataset is too small for reliable financial projections."
            
        # Preserve the evaluator's CV-selected model even when its held-out
        # metric is unavailable. Reporting must never reselect on test scores.
        if context.models_tested:
            tested_names = [m.name for m in context.models_tested]
            invalid_best = str(context.best_model).lower() in ["none", "n/a", "unknown", ""]
            if invalid_best or context.best_model not in tested_names:
                # Fallback selection also uses training-fold CV only.
                if context.task_type.lower() == 'regression' and context.best_metric_name in ['RMSE', 'MAE']:
                    selected_model = min(context.models_tested, key=lambda m: m.cv_score)
                else:
                    selected_model = max(context.models_tested, key=lambda m: m.cv_score)
                context.best_model = selected_model.name
            else:
                selected_model = next(m for m in context.models_tested if m.name == context.best_model)
            context.best_test_score = selected_model.test_score
                
        # Deployment readiness consistency
        if "not ready" in context.deployment_readiness.lower() and "proceed" in context.final_recommendation.lower():
            context.final_recommendation = "Do not deploy until risks and limitations are fully addressed."
            
        return context

    def generate_report(self, context: ReportContext, output_path: Optional[str] = None) -> str:
        """Generate report and return path, saving to self.output_dir if output_path is not specified."""
        if not output_path:
            filename = f"{context.dataset_name}_{context.task_type.lower()}_report.pdf"
            output_path = str(self.output_dir / filename)
        return self.generate_pdf(context, output_path)

    def generate_pdf(self, context: ReportContext, output_path: str) -> str:
        context = self._run_consistency_checks(context)
        
        doc = SimpleDocTemplate(output_path, pagesize=letter, rightMargin=50, leftMargin=50, topMargin=50, bottomMargin=50)
        elements = []
        
        is_predictive = context.task_type.lower() in ['classification', 'regression', 'predictive']
        
        # Title
        task_label = "Predictive" if is_predictive else "Descriptive"
        elements.append(Paragraph(f"Executive Analytics Report ({task_label})", self.title_style))
        elements.append(Spacer(1, 10))
        
        # 1. Executive Summary
        elements.append(Paragraph("1. Executive Summary", self.heading_style))
        sum_text = f"This report presents an automated {context.task_type.lower()} analysis. "
        if is_predictive and str(context.best_model).lower() not in ["none", "n/a", ""]:
            best_score_text = "N/A" if context.best_test_score is None else f"{context.best_test_score:.4f}"
            sum_text += f"The Best Model is {context.best_model} with a {context.best_metric_name} of {best_score_text}. "
        sum_text += f"Final Recommendation: {context.final_recommendation}"
        elements.append(Paragraph(sum_text, self.normal_style))
        
        # 2. Business Problem & Objective
        elements.append(Paragraph("2. Business Problem & Objective", self.heading_style))
        elements.append(Paragraph(context.business_problem, self.normal_style))
        
        # 3. Dataset Overview
        elements.append(Paragraph("3. Dataset Overview", self.heading_style))
        file_desc = ", ".join(context.file_paths) if context.file_paths else context.dataset_name
        elements.append(Paragraph(f"<b>Data Sources:</b> {file_desc}", self.normal_style))
        elements.append(Paragraph(f"<b>Volume:</b> {context.num_rows} rows and {context.num_columns} columns.", self.normal_style))
        target_text = f"<b>Target/Measure:</b> '{context.target_column}'" if context.target_column != "Unknown Target" else "<b>Task Type:</b> Unsupervised/Exploratory"
        elements.append(Paragraph(target_text, self.normal_style))
        
        # 4. Data Quality
        elements.append(Paragraph("4. Data Quality", self.heading_style))
        elements.append(Paragraph(f"Data Quality Score: {context.dq_score}/100. Missing values detected: {context.missing_values}.", self.normal_style))
        
        # 5. Key Findings & Insights
        elements.append(Paragraph("5. Key Findings & Insights", self.heading_style))
        if context.insights:
            for insight in context.insights:
                elements.append(Paragraph(f"• {insight}", self.normal_style))
        else:
            elements.append(Paragraph("No significant insights discovered.", self.normal_style))
            
        if is_predictive:
            # 6. Feature Engineering (Predictive Only)
            elements.append(Paragraph("6. Feature Engineering", self.heading_style))
            fe_text = ", ".join(context.features_engineered) if context.features_engineered else "Standard preparation applied."
            elements.append(Paragraph(fe_text, self.normal_style))
            
            # 7. Leakage & Validation
            elements.append(Paragraph("7. Leakage & Validation Risks", self.heading_style))
            leak_text = ", ".join(context.leakage_risks_checked) if context.leakage_risks_checked else "Standard train/test split utilized."
            elements.append(Paragraph(f"Checks performed: {leak_text}", self.normal_style))
            
            elements.append(PageBreak())
            
            # 8. Model Comparison
            elements.append(Paragraph("8. Model Comparison", self.heading_style))
            if context.models_tested:
                for m in context.models_tested:
                    test_score_text = "N/A" if m.test_score is None else f"{m.test_score:.4f}"
                    elements.append(Paragraph(f"• <b>{m.name}</b>: CV {m.primary_metric_name} = {m.cv_score}, Test {m.primary_metric_name} = {test_score_text}", self.normal_style))
            else:
                elements.append(Paragraph("No predictive models were evaluated.", self.normal_style))
                
            # 9. Best Model
            if context.best_model and str(context.best_model).lower() not in ["none", "n/a", "unknown", ""]:
                elements.append(Paragraph("9. Best Model", self.heading_style))
                best_score_text = "N/A" if context.best_test_score is None else f"{context.best_test_score:.4f}"
                elements.append(Paragraph(f"The {context.best_model} model outperformed competitors, achieving a test {context.best_metric_name} of {best_score_text}.", self.normal_style))
                
            # 10. Important Factors
            elements.append(Paragraph("10. Explainability / Important Factors", self.heading_style))
            factors_text = ", ".join(context.important_factors) if context.important_factors else "Not available."
            elements.append(Paragraph(f"Top drivers/factors: {factors_text}", self.normal_style))
            
            # 11. Deployment Readiness
            elements.append(Paragraph("11. Deployment Readiness", self.heading_style))
            elements.append(Paragraph(context.deployment_readiness, self.bold_style))
            
            # 12. Business Impact
            elements.append(Paragraph("12. Business Impact & ROI", self.heading_style))
            elements.append(Paragraph(context.financial_impact, self.normal_style))
            
            sec_risk = "13"
            sec_rec = "14"
            sec_conc = "15"
            sec_tech = "16"
        else:
            sec_risk = "6"
            sec_rec = "7"
            sec_conc = "8"
            sec_tech = "9"
        
        # Shared: Risks & Limitations
        elements.append(Paragraph(f"{sec_risk}. Risks & Limitations", self.heading_style))
        if context.risks_limitations:
            for risk in context.risks_limitations:
                elements.append(Paragraph(f"• {risk}", self.alert_style))
        else:
            elements.append(Paragraph("No critical risks identified.", self.normal_style))
            
        # Shared: Recommended Actions
        elements.append(Paragraph(f"{sec_rec}. Recommended Actions", self.heading_style))
        if context.next_steps:
            for step in context.next_steps:
                elements.append(Paragraph(f"• {step}", self.normal_style))
        else:
            elements.append(Paragraph("None specified.", self.normal_style))
            
        # Shared: Final Conclusion
        elements.append(Paragraph(f"{sec_conc}. Conclusion", self.heading_style))
        elements.append(Paragraph(context.final_recommendation, self.normal_style))
        
        elements.append(PageBreak())
        
        # Shared: Technical Appendix & Visualizations
        elements.append(Paragraph(f"{sec_tech}. Technical Appendix & Visualizations", self.heading_style))
        if context.charts:
            for chart in context.charts:
                if Path(chart.path).exists():
                    try:
                        elements.append(Paragraph(f"<b>{chart.title}</b>", self.normal_style))
                        elements.append(Image(chart.path, width=400, height=250))
                        elements.append(Paragraph(f"<b>What does this mean?</b> {chart.what_it_means}", self.normal_style))
                        elements.append(Paragraph(f"<b>Why does this matter to the business?</b> {chart.why_it_matters}", self.normal_style))
                        elements.append(Spacer(1, 20))
                    except Exception:
                        pass
                else:
                    elements.append(Paragraph(f"<b>{chart.title}</b>", self.normal_style))
                    elements.append(Paragraph(f"[Image not found at {chart.path}]", self.normal_style))
                    elements.append(Paragraph(f"<b>What does this mean?</b> {chart.what_it_means}", self.normal_style))
                    elements.append(Spacer(1, 20))
        else:
            elements.append(Paragraph("No visual assets generated.", self.normal_style))
            
        doc.build(elements)
        return output_path
