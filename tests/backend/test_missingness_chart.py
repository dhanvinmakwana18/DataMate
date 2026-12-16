"""Tests for honest missing-value appendix charts in descriptive reports."""

from pathlib import Path

from backend.orchestration.swarm import _missingness_chart


def test_missingness_chart_uses_quality_results(tmp_path):
    quality = {
        "issues_detected": {
            "missing_values": {"complete": 0, "coal_share": 12, "gdp": 4},
            "total_rows": 20,
        }
    }

    chart = _missingness_chart(quality, tmp_path)

    assert chart is not None
    assert chart.title == "Missing Values by Column"
    assert Path(chart.path).is_file()
    assert Path(chart.path).stat().st_size > 0
    assert "top 2" in chart.what_it_means.lower()
    assert "cleaning" in chart.why_it_matters.lower()


def test_missingness_chart_skips_complete_data(tmp_path):
    quality = {"issues_detected": {"missing_values": {"a": 0, "b": 0}}}
    assert _missingness_chart(quality, tmp_path) is None
    assert _missingness_chart({}, tmp_path) is None
