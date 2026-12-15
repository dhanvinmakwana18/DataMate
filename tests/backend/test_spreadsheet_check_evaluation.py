"""Tests for independent spreadsheet ground truth and metric calculations."""

from backend.core.spreadsheet_check import CSVTable, run_all_detectors
from datetime import date

from backend.core.spreadsheet_check.evaluation import (
    objective_ground_truth,
    one_edit_candidates,
    predicted_facts,
    score_facts,
)


def test_one_edit_candidates_cover_insertions_and_substitutions():
    table = CSVTable(
        fieldnames=("Country", "city"),
        rows=(("Iran", "Mumbai"), ("Iraq", "Mumba")),
    )
    assert one_edit_candidates(table) == {
        ("Country", "iran", "iraq"),
        ("city", "mumba", "mumbai"),
    }


def test_score_facts_counts_and_undefined_metrics():
    score = score_facts({1, 2}, {2, 3})
    assert score == {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5}
    empty = score_facts(set(), set())
    assert empty == {"tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None}


def test_independent_ground_truth_matches_all_detector_fact_types():
    table = CSVTable(
        fieldnames=("name", "city", "empty", " Sales"),
        rows=(
            ("A", "Mumbai", "", "100"),
            ("A", "Mumbai", "", "100"),
            ("B", "mumbai", "", "200"),
            ("", "Bombay", "", "300"),
            ("", "", "", ""),
        ),
    )
    truth = objective_ground_truth(table)
    predicted = predicted_facts(run_all_detectors(table))

    assert truth["exact_duplicate_row"] == {frozenset({1, 2})}
    assert truth["blank_row"] == {5}
    assert truth["blank_column"] == {"empty"}
    assert ("name", 4) in truth["missing_value"]
    assert (" Sales", 0) in truth["leading_or_trailing_whitespace"]
    assert ("city", frozenset({1, 2, 3})) in truth["inconsistent_casing"]
    assert ("city", frozenset({1, 2, 3, 4})) in truth["near_duplicate_text"]
    assert predicted == truth


def test_value_detector_ground_truth_and_predictions_agree():
    table = CSVTable(
        fieldnames=("quantity", "unit_price", "total", "order_date", "success_rate_percentage"),
        rows=(
            ("1", "10", "10", "25/12/2020", "99"),
            ("2", "10", "25", "12/26/2020", "101"),
            ("3", "10", "30", "27/12/2020", "100"),
            ("100", "10", "1000", "28/12/2020", "100"),
        ),
    )
    reference = date(2021, 1, 1)
    truth = objective_ground_truth(table, reference_date=reference)
    predicted = predicted_facts(run_all_detectors(table, reference_date=reference))

    assert ("order_date", 2) in truth["mixed_date_format"]
    assert ("success_rate_percentage", 2) in truth["percentage_above_100"]
    assert ("total", 2) in truth["arithmetic_mismatch"]
    assert ("quantity", 4) in truth["iqr_outlier"]
    assert predicted == truth
