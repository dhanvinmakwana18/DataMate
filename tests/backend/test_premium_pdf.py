"""Tests for the premium executive PDF rendering layer."""

from pathlib import Path

import pytest
from PIL import Image as PILImage

from backend.reporting.generator import ExecutiveReportGenerator
from backend.reporting.models import ChartData, ModelMetric, ReportContext


def _make_image(path: Path, size=(200, 100)) -> Path:
    PILImage.new("RGB", size, color=(232, 72, 63)).save(path)
    return path


def _predictive_context(chart_path: Path) -> ReportContext:
    return ReportContext(
        dataset_name="A&B <Energy>",
        file_paths=["energy & emissions.csv"],
        integration_strategy="Single file analyzed.",
        task_type="Classification",
        target_column="high_emissions",
        num_rows=1200,
        num_columns=12,
        dq_score=91.5,
        missing_values=7,
        features_engineered=["gdp_per_capita"],
        leakage_risks_checked=["Chronological split used"],
        models_tested=[
            ModelMetric(name="Logistic Regression", cv_score=0.81, test_score=0.79, primary_metric_name="ROC-AUC"),
            ModelMetric(name="Random Forest", cv_score=0.88, test_score=0.86, primary_metric_name="ROC-AUC"),
        ],
        best_model="Random Forest",
        best_test_score=0.86,
        best_metric_name="ROC-AUC",
        important_factors=["coal_share", "gdp"],
        business_problem="Identify high-emissions countries.",
        insights=["A&B <Energy> uses x < y & z as an escaped insight."],
        financial_impact="No ROI claim is made.",
        risks_limitations=["Historic trends may not persist."],
        deployment_readiness="Not Ready",
        final_recommendation="Review data coverage before deployment.",
        next_steps=["Validate on a later time window."],
        charts=[ChartData(
            title="Energy mix <2025> & emissions",
            path=str(chart_path),
            what_it_means="A wide test image.",
            why_it_matters="Checks chart captions and aspect ratio.",
        )],
    )


def test_premium_pdf_cover_chrome_metadata_and_escaping(tmp_path):
    fitz = pytest.importorskip("fitz")
    chart = _make_image(tmp_path / "wide.png")
    output = tmp_path / "premium.pdf"

    result = ExecutiveReportGenerator(tmp_path).generate_pdf(
        _predictive_context(chart), str(output)
    )

    assert Path(result).is_file()
    document = fitz.open(result)
    assert document.page_count >= 2
    assert document.metadata.get("author") == "DataMate"
    assert "A&B <Energy>" in document.metadata.get("title", "")

    cover_text = document[0].get_text()
    assert "Executive Analytics Report" in cover_text
    assert "A&B <Energy>" in cover_text
    assert "1,200" in cover_text

    content_text = document[1].get_text()
    assert "DATAMATE" in content_text
    assert f"Page 2 of {document.page_count}" in content_text
    assert "CONFIDENTIAL" in content_text

    all_text = "\n".join(page.get_text() for page in document)
    assert "x < y & z" in all_text
    assert "MODEL" in all_text
    assert "Random Forest" in all_text
    document.close()


def test_descriptive_pdf_handles_no_charts(tmp_path):
    fitz = pytest.importorskip("fitz")
    output = tmp_path / "descriptive.pdf"
    context = ReportContext(
        dataset_name="Descriptive Dataset",
        task_type="Descriptive",
        num_rows=25,
        num_columns=3,
        dq_score=100,
        insights=["A descriptive finding."],
        final_recommendation="Descriptive analysis complete.",
    )

    result = ExecutiveReportGenerator(tmp_path).generate_pdf(context, str(output))

    document = fitz.open(result)
    all_text = "\n".join(page.get_text() for page in document)
    assert document.page_count >= 2
    assert "No visual assets generated" in all_text
    assert "Descriptive Dataset" in document[0].get_text()
    document.close()


def test_chart_scaling_preserves_aspect_ratio(tmp_path):
    generator = ExecutiveReportGenerator(tmp_path)
    wide = _make_image(tmp_path / "wide.png", size=(200, 100))
    tall = _make_image(tmp_path / "tall.png", size=(100, 200))

    wide_image = generator._scaled_chart(str(wide))
    tall_image = generator._scaled_chart(str(tall))

    assert wide_image.drawWidth / wide_image.drawHeight == pytest.approx(2.0)
    assert tall_image.drawWidth / tall_image.drawHeight == pytest.approx(0.5)
