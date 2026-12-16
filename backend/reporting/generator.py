"""Premium executive PDF report rendering.

Public API is intentionally unchanged. The consistency checks remain the source of
truth for model selection and deployment warnings; this module only renders the
resulting ReportContext.
"""

from datetime import datetime
from pathlib import Path
from typing import Optional, Union
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from backend.core.paths import get_reports_dir
from backend.reporting.models import ChartData, ModelMetric, ReportContext


INK = colors.HexColor("#1B1E28")
RED = colors.HexColor("#E8483F")
RED_DARK = colors.HexColor("#B42318")
PANEL = colors.HexColor("#F5F4F2")
LINE = colors.HexColor("#E3E1DE")
MUTED = colors.HexColor("#667085")
WHITE = colors.white
BEST_ROW = colors.HexColor("#FDECEA")

PAGE_WIDTH, PAGE_HEIGHT = letter
MARGIN_X = 44
CONTENT_WIDTH = PAGE_WIDTH - (2 * MARGIN_X)


def _escape_text(value) -> str:
    """Escape arbitrary data for ReportLab's Paragraph mini-markup language."""
    if value is None:
        return ""
    return escape(str(value)).replace("\r\n", "\n").replace("\n", "<br/>")


def _shorten(value: str, limit: int = 44) -> str:
    text = str(value or "")
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _format_score(value) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _format_int(value) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "N/A"


class _ReportCanvas(canvas.Canvas):
    """Canvas that adds page chrome after the total page count is known."""

    def __init__(self, *args, dataset_name: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self._dataset_name = dataset_name
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            if self._pageNumber > 1:  # the cover intentionally has no chrome
                self._draw_page_chrome(self._pageNumber, total_pages)
            super().showPage()
        super().save()

    def _draw_page_chrome(self, page_number: int, total_pages: int) -> None:
        self.saveState()

        # Header: charcoal band, red rule, brand left and dataset right.
        self.setFillColor(INK)
        self.rect(0, PAGE_HEIGHT - 42, PAGE_WIDTH, 30, fill=1, stroke=0)
        self.setFillColor(RED)
        self.rect(0, PAGE_HEIGHT - 44, PAGE_WIDTH, 2, fill=1, stroke=0)
        self.setFillColor(WHITE)
        self.setFont("Helvetica-Bold", 7.5)
        self.drawString(MARGIN_X, PAGE_HEIGHT - 31, "DATAMATE — EXECUTIVE REPORT")
        self.setFont("Helvetica", 7.5)
        self.drawRightString(
            PAGE_WIDTH - MARGIN_X,
            PAGE_HEIGHT - 31,
            _shorten(self._dataset_name),
        )

        # Footer: hairline, report label, page count, confidentiality marker.
        self.setStrokeColor(LINE)
        self.setLineWidth(0.6)
        self.line(MARGIN_X, 42, PAGE_WIDTH - MARGIN_X, 42)
        self.setFillColor(MUTED)
        self.setFont("Helvetica", 7.5)
        self.drawString(MARGIN_X, 29, "DataMate — Executive Report")
        self.drawCentredString(PAGE_WIDTH / 2, 29, f"Page {page_number} of {total_pages}")
        self.drawRightString(PAGE_WIDTH - MARGIN_X, 29, "CONFIDENTIAL")
        self.restoreState()


class ExecutiveReportGenerator:
    def __init__(self, output_dir: Optional[Union[Path, str]] = None, artifacts_dir: Optional[Union[Path, str]] = None):
        target = output_dir if output_dir is not None else (artifacts_dir if artifacts_dir is not None else get_reports_dir())
        self.output_dir = Path(target)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Keep the legacy attributes for compatibility with existing callers.
        self.styles = getSampleStyleSheet()
        self.title_style = ParagraphStyle(
            "PremiumTitle",
            parent=self.styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=27,
            leading=33,
            textColor=INK,
            spaceAfter=12,
        )
        self.heading_style = ParagraphStyle(
            "PremiumSection",
            parent=self.styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=WHITE,
            spaceAfter=0,
            keepWithNext=True,
        )
        self.normal_style = ParagraphStyle(
            "PremiumNormal",
            parent=self.styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            textColor=INK,
            spaceAfter=7,
        )
        self.bold_style = ParagraphStyle(
            "PremiumBold",
            parent=self.normal_style,
            fontName="Helvetica-Bold",
        )
        self.alert_style = ParagraphStyle(
            "PremiumAlert",
            parent=self.normal_style,
            textColor=RED_DARK,
        )
        self.small_style = ParagraphStyle(
            "PremiumSmall",
            parent=self.normal_style,
            fontSize=8.2,
            leading=11.5,
            textColor=MUTED,
            spaceAfter=4,
        )
        self.muted_style = ParagraphStyle(
            "PremiumMuted",
            parent=self.small_style,
            fontSize=8.5,
            leading=12,
        )
        self.bullet_style = ParagraphStyle(
            "PremiumBullet",
            parent=self.normal_style,
            leftIndent=14,
            firstLineIndent=-10,
            spaceAfter=4,
        )
        self.dataset_style = ParagraphStyle(
            "PremiumDataset",
            parent=self.normal_style,
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=21,
            spaceAfter=8,
        )
        self.center_style = ParagraphStyle(
            "PremiumCenter",
            parent=self.normal_style,
            alignment=TA_CENTER,
        )
        self.number_style = ParagraphStyle(
            "PremiumNumber",
            parent=self.normal_style,
            alignment=TA_RIGHT,
            spaceAfter=0,
        )
        self.table_text_style = ParagraphStyle(
            "PremiumTableText",
            parent=self.normal_style,
            fontSize=8.5,
            leading=11,
            spaceAfter=0,
        )
        self.table_number_style = ParagraphStyle(
            "PremiumTableNumber",
            parent=self.table_text_style,
            alignment=TA_RIGHT,
        )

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

    def _p(self, value, style: Optional[ParagraphStyle] = None) -> Paragraph:
        return Paragraph(_escape_text(value), style or self.normal_style)

    def _section(self, number: int, title: str):
        heading = self._p(f"{number}. {title.upper()}", self.heading_style)
        band = Table([[heading]], colWidths=[CONTENT_WIDTH])
        band.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), INK),
            ("LINEBELOW", (0, 0), (-1, -1), 2, RED),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        return [Spacer(1, 10), band, Spacer(1, 9)]

    def _kpi_cell(self, value: str, label: str, value_size: int = 18) -> Paragraph:
        markup = (
            f'<font name="Helvetica-Bold" size="{value_size}" color="#E8483F">{_escape_text(value)}</font>'
            f'<br/><font name="Helvetica" size="7.5" color="#667085">{_escape_text(label.upper())}</font>'
        )
        return Paragraph(markup, self.center_style)

    def _cover_kpis(self, context: ReportContext, is_predictive: bool) -> list:
        best_cv = next(
            (m.cv_score for m in context.models_tested if m.name == context.best_model),
            None,
        )
        if is_predictive and context.models_tested:
            fourth_value = _format_score(best_cv)
            fourth_label = f"Best CV {context.best_metric_name}"
            fourth_size = 18
        else:
            fourth_value = context.task_type
            fourth_label = "Task type"
            fourth_size = 11
        return [
            self._kpi_cell(_format_int(context.num_rows), "Rows analyzed"),
            self._kpi_cell(_format_int(context.num_columns), "Columns"),
            self._kpi_cell(f"{context.dq_score:g}/100", "Data quality"),
            self._kpi_cell(fourth_value, fourth_label, fourth_size),
        ]

    def _cover(self, context: ReportContext, is_predictive: bool) -> list:
        brand = Paragraph(
            '<font name="Helvetica-Bold" size="13" color="#E8483F">D A T A M A T E</font>',
            self.normal_style,
        )
        engine = Paragraph(
            '<font name="Helvetica" size="8" color="#667085">ANALYTICS ENGINE</font>',
            ParagraphStyle("CoverEngine", parent=self.small_style, alignment=TA_RIGHT),
        )
        brand_row = Table([[brand, engine]], colWidths=[CONTENT_WIDTH * 0.6, CONTENT_WIDTH * 0.4])
        brand_row.setStyle(TableStyle([
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))

        kpi = Table([self._cover_kpis(context, is_predictive)], colWidths=[CONTENT_WIDTH / 4] * 4)
        kpi.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PANEL),
            ("BOX", (0, 0), (-1, -1), 0.5, LINE),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, LINE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 13),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 13),
        ]))

        file_desc = ", ".join(context.file_paths) if context.file_paths else context.dataset_name
        generated = datetime.now().strftime("%d %B %Y")
        contents = (
            "Executive summary  ·  Dataset & data quality  ·  Findings & business impact  ·  "
            "Modeling & validation (predictive runs)  ·  Risks & next steps  ·  Visual appendix"
        )
        return [
            HRFlowable(width="100%", thickness=3, color=RED, spaceAfter=18),
            brand_row,
            Spacer(1, 48),
            self._p("Executive Analytics Report", self.title_style),
            HRFlowable(width=72, thickness=4, color=RED, hAlign="LEFT", spaceAfter=18),
            self._p(context.dataset_name, self.dataset_style),
            self._p(file_desc, self.muted_style),
            Spacer(1, 5),
            self._p(f"Generated {generated}", self.muted_style),
            Spacer(1, 30),
            kpi,
            Spacer(1, 30),
            self._p("IN THIS REPORT", self.bold_style),
            Spacer(1, 4),
            self._p(contents, self.muted_style),
            Spacer(1, 26),
            self._p(
                "Prepared by DataMate. Metrics and findings are rendered from the analysis outputs; "
                "no values are added by the report generator.",
                self.small_style,
            ),
        ]

    def _dataset_facts(self, context: ReportContext) -> Table:
        file_desc = ", ".join(context.file_paths) if context.file_paths else context.dataset_name
        target_label = "Target / measure" if context.target_column != "Unknown Target" else "Task type"
        target_value = context.target_column if context.target_column != "Unknown Target" else "Unsupervised / exploratory"
        rows = [
            [self._p("Data sources", self.small_style), self._p(file_desc, self.table_text_style)],
            [self._p("Rows analyzed", self.small_style), self._p(_format_int(context.num_rows), self.table_text_style)],
            [self._p("Columns", self.small_style), self._p(_format_int(context.num_columns), self.table_text_style)],
            [self._p(target_label, self.small_style), self._p(target_value, self.table_text_style)],
            [self._p("Integration", self.small_style), self._p(context.integration_strategy, self.table_text_style)],
        ]
        table = Table(rows, colWidths=[130, CONTENT_WIDTH - 130])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), PANEL),
            ("GRID", (0, 0), (-1, -1), 0.4, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        return table

    def _model_table(self, context: ReportContext) -> Table:
        data = [["MODEL", "CV SCORE", "TEST SCORE", "METRIC"]]
        for model in context.models_tested:
            data.append([
                self._p(model.name, self.table_text_style),
                self._p(_format_score(model.cv_score), self.table_number_style),
                self._p(_format_score(model.test_score), self.table_number_style),
                self._p(model.primary_metric_name, self.table_number_style),
            ])
        table = Table(data, colWidths=[250, 82, 82, CONTENT_WIDTH - 414], repeatRows=1)
        commands = [
            ("BACKGROUND", (0, 0), (-1, 0), INK),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, LINE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]
        for index, model in enumerate(context.models_tested, start=1):
            if index % 2 == 0:
                commands.append(("BACKGROUND", (0, index), (-1, index), PANEL))
            if model.name == context.best_model:
                commands.append(("BACKGROUND", (0, index), (-1, index), BEST_ROW))
        table.setStyle(TableStyle(commands))
        return table

    def _scaled_chart(self, chart_path: str) -> Image:
        """Scale an image without distorting its aspect ratio."""
        width, height = ImageReader(chart_path).getSize()
        if width <= 0 or height <= 0:
            raise ValueError("Chart image has invalid dimensions")
        max_width = min(CONTENT_WIDTH, 6.6 * inch)
        max_height = 4.5 * inch
        scale = min(max_width / width, max_height / height)
        image = Image(chart_path, width=width * scale, height=height * scale)
        image.hAlign = "CENTER"
        return image

    def _chart_block(self, chart: ChartData) -> list:
        title = self._p(chart.title, self.bold_style)
        path = Path(chart.path)
        if not path.is_file():
            missing = self._p(f"Image not found at {chart.path}", self.small_style)
            return [Spacer(1, 8), title, Spacer(1, 4), missing, Spacer(1, 12)]
        try:
            image = self._scaled_chart(str(path))
        except Exception as exc:
            unavailable = self._p(f"Chart could not be rendered: {exc}", self.small_style)
            return [Spacer(1, 8), title, Spacer(1, 4), unavailable, Spacer(1, 12)]

        caption_text = (
            f"WHAT THIS SHOWS\n{chart.what_it_means}\n\n"
            f"WHY IT MATTERS\n{chart.why_it_matters}"
        )
        caption = Table([[self._p(caption_text, self.small_style)]], colWidths=[CONTENT_WIDTH])
        caption.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PANEL),
            ("LINEBEFORE", (0, 0), (0, -1), 3, RED),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ]))
        return [KeepTogether([
            Spacer(1, 8),
            title,
            Spacer(1, 5),
            image,
            Spacer(1, 5),
            caption,
            Spacer(1, 14),
        ])]

    def generate_report(self, context: ReportContext, output_path: Optional[str] = None) -> str:
        """Generate report and return path, saving to self.output_dir if output_path is not specified."""
        if not output_path:
            filename = f"{context.dataset_name}_{context.task_type.lower()}_report.pdf"
            output_path = str(self.output_dir / filename)
        return self.generate_pdf(context, output_path)

    def generate_pdf(self, context: ReportContext, output_path: str) -> str:
        context = self._run_consistency_checks(context)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        doc = BaseDocTemplate(
            str(output),
            pagesize=letter,
            title=f"Executive Analytics Report — {context.dataset_name}",
            author="DataMate",
            subject="DataMate executive analytics report",
            leftMargin=MARGIN_X,
            rightMargin=MARGIN_X,
            topMargin=58,
            bottomMargin=50,
        )
        cover_frame = Frame(
            MARGIN_X,
            44,
            CONTENT_WIDTH,
            PAGE_HEIGHT - 88,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="cover_frame",
        )
        content_frame = Frame(
            MARGIN_X,
            52,
            CONTENT_WIDTH,
            PAGE_HEIGHT - 114,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="content_frame",
        )
        doc.addPageTemplates([
            PageTemplate(id="Cover", frames=[cover_frame]),
            PageTemplate(id="Content", frames=[content_frame]),
        ])

        is_predictive = context.task_type.lower() in ["classification", "regression", "predictive"]
        elements = [NextPageTemplate("Content")]
        elements.extend(self._cover(context, is_predictive))
        elements.append(PageBreak())

        # 1. Executive Summary
        elements.extend(self._section(1, "Executive Summary"))
        summary = f"This report presents an automated {context.task_type.lower()} analysis. "
        if is_predictive and str(context.best_model).lower() not in ["none", "n/a", ""]:
            summary += (
                f"The best model is {context.best_model} with a {context.best_metric_name} "
                f"of {_format_score(context.best_test_score)}. "
            )
        summary += f"Final recommendation: {context.final_recommendation}"
        elements.append(self._p(summary))

        # 2. Business Problem & Objective
        elements.extend(self._section(2, "Business Problem & Objective"))
        elements.append(self._p(context.business_problem))

        # 3. Dataset Overview
        elements.extend(self._section(3, "Dataset Overview"))
        elements.append(self._dataset_facts(context))

        # 4. Data Quality
        elements.extend(self._section(4, "Data Quality"))
        quality = (
            f"Data Quality Score: {context.dq_score:g}/100. "
            f"Missing values detected: {_format_int(context.missing_values)}."
        )
        elements.append(self._p(quality))
        if context.anomalies_removed:
            elements.append(self._p(f"Anomalies removed: {context.anomalies_removed}.", self.small_style))

        # 5. Key Findings & Insights
        elements.extend(self._section(5, "Key Findings & Insights"))
        if context.insights:
            for insight in context.insights:
                elements.append(self._p(f"• {insight}", self.bullet_style))
        else:
            elements.append(self._p("No significant insights discovered."))

        if is_predictive:
            # 6. Feature Engineering
            elements.extend(self._section(6, "Feature Engineering"))
            features = ", ".join(context.features_engineered) if context.features_engineered else "Standard preparation applied."
            elements.append(self._p(features))

            # 7. Leakage & Validation Risks
            elements.extend(self._section(7, "Leakage & Validation Risks"))
            checks = ", ".join(context.leakage_risks_checked) if context.leakage_risks_checked else "Standard train/test split utilized."
            elements.append(self._p(f"Checks performed: {checks}"))

            # 8. Model Comparison
            elements.extend(self._section(8, "Model Comparison"))
            if context.models_tested:
                elements.append(self._model_table(context))
            else:
                elements.append(self._p("No predictive models were evaluated."))

            # 9. Best Model
            if context.best_model and str(context.best_model).lower() not in ["none", "n/a", "unknown", ""]:
                elements.extend(self._section(9, "Best Model"))
                best = (
                    f"The {context.best_model} model was selected using cross-validation. "
                    f"Its held-out {context.best_metric_name} is {_format_score(context.best_test_score)}."
                )
                elements.append(self._p(best))

            # 10. Important Factors
            elements.extend(self._section(10, "Explainability / Important Factors"))
            factors = ", ".join(context.important_factors) if context.important_factors else "Not available."
            elements.append(self._p(f"Top drivers/factors: {factors}"))

            # 11. Deployment Readiness
            elements.extend(self._section(11, "Deployment Readiness"))
            elements.append(self._p(context.deployment_readiness, self.bold_style))

            # 12. Business Impact
            elements.extend(self._section(12, "Business Impact & ROI"))
            elements.append(self._p(context.financial_impact))

            sec_risk, sec_rec, sec_conc, sec_tech = 13, 14, 15, 16
        else:
            sec_risk, sec_rec, sec_conc, sec_tech = 6, 7, 8, 9

        # Shared: Risks & Limitations
        elements.extend(self._section(sec_risk, "Risks & Limitations"))
        if context.risks_limitations:
            for risk in context.risks_limitations:
                elements.append(self._p(f"• {risk}", self.alert_style))
        else:
            elements.append(self._p("No critical risks identified."))

        # Shared: Recommended Actions
        elements.extend(self._section(sec_rec, "Recommended Actions"))
        if context.next_steps:
            for step in context.next_steps:
                elements.append(self._p(f"• {step}", self.bullet_style))
        else:
            elements.append(self._p("None specified."))

        # Shared: Final Conclusion
        elements.extend(self._section(sec_conc, "Conclusion"))
        elements.append(self._p(context.final_recommendation))

        # Shared: Technical Appendix & Visualizations
        elements.extend(self._section(sec_tech, "Technical Appendix & Visualizations"))
        if context.charts:
            for chart in context.charts:
                elements.extend(self._chart_block(chart))
        else:
            elements.append(self._p("No visual assets generated."))

        def canvas_factory(*args, **kwargs):
            return _ReportCanvas(*args, dataset_name=context.dataset_name, **kwargs)

        doc.build(elements, canvasmaker=canvas_factory)
        return str(output)
