"""Tests for the eight-file ground-truth evaluation report."""

from scripts.evaluate_ground_truth import (
    DETECTOR_GROUND_TRUTH_TYPES,
    evaluate_ground_truth,
    markdown_report,
)
from scripts.generate_messy_business_csvs import generate_all


def test_ground_truth_evaluation_covers_every_detector_and_lists_evidence(tmp_path):
    generate_all(tmp_path)
    result = evaluate_ground_truth(tmp_path)

    assert {row["type"] for row in result["rows"]} == set(DETECTOR_GROUND_TRUTH_TYPES)
    assert not [miss for miss in result["misses"] if miss["type"] == "mixed_date_format"]
    assert not [miss for miss in result["misses"] if miss["type"] == "exact_duplicate_row"]
    assert not [
        alarm for alarm in result["false_alarms"] if alarm["type"] == "arithmetic_mismatch"
    ]
    assert not [
        alarm for alarm in result["false_alarms"] if alarm["type"] == "negative_quantity"
    ]

    report = markdown_report(result)
    assert "## Misses (false negatives)" in report
    assert "## False alarms (false positives)" in report
    assert "Precision" in report and "Recall" in report


def test_ground_truth_report_is_deterministic(tmp_path):
    generate_all(tmp_path)
    first = markdown_report(evaluate_ground_truth(tmp_path))
    second = markdown_report(evaluate_ground_truth(tmp_path))
    assert first == second
