"""Ground-truth tests for deterministic spreadsheet-quality detectors."""

import json

import pytest

from backend.core.spreadsheet_check import (
    CSVTable,
    detect_blank_columns,
    detect_blank_rows,
    detect_exact_duplicate_rows,
    detect_inconsistent_casing,
    detect_leading_or_trailing_whitespace,
    detect_missing_values,
    detect_near_duplicate_text,
    load_csv,
    run_all_detectors,
)
from scripts.generate_messy_business_csvs import generate_all


@pytest.fixture()
def generated(tmp_path):
    created = generate_all(tmp_path)
    manifest = json.loads(created["ground_truth"].read_text(encoding="utf-8"))
    tables = {
        filename: load_csv(tmp_path / filename)
        for filename in manifest["csv_files"]
    }
    return manifest, tables


def _problems(manifest, filename, problem_types):
    return [
        problem
        for problem in manifest["problems"]
        if problem["file"] == filename and problem["type"] in problem_types
    ]


def test_duplicate_detectors_match_ground_truth(generated):
    manifest, tables = generated
    near_duplicate_types = {
        "city_case_variant",
        "city_spelling_variant",
        "city_spacing_variant",
    }

    for filename, table in tables.items():
        expected_duplicates = _problems(manifest, filename, {"duplicate_customer"})
        duplicate_issues = detect_exact_duplicate_rows(table)
        if expected_duplicates:
            assert len(duplicate_issues) == 1
            expected = expected_duplicates[0]
            assert duplicate_issues[0]["rows"] == [
                expected["duplicate_of_row"], expected["row"]
            ]
        else:
            assert duplicate_issues == []

        expected_near = _problems(manifest, filename, near_duplicate_types)
        near_issues = detect_near_duplicate_text(table)
        for expected in expected_near:
            assert any(
                issue["column"] == expected["column"]
                and expected["row"] in issue["rows"]
                for issue in near_issues
            ), expected
        for issue in near_issues:
            assert any(
                expected["column"] == issue["column"]
                and expected["row"] in issue["rows"]
                for expected in expected_near
            ), issue


def test_missing_and_blank_detectors_match_ground_truth(generated):
    manifest, tables = generated
    for filename, table in tables.items():
        expected_blank_rows = {
            problem["row"]
            for problem in _problems(manifest, filename, {"blank_row"})
        }
        blank_row_issues = detect_blank_rows(table)
        actual_blank_rows = {
            row for issue in blank_row_issues for row in issue["rows"]
        }
        assert actual_blank_rows == expected_blank_rows

        expected_blank_columns = {
            problem["column"]
            for problem in _problems(manifest, filename, {"blank_column"})
        }
        actual_blank_columns = {
            issue["column"] for issue in detect_blank_columns(table)
        }
        assert actual_blank_columns == expected_blank_columns

        expected_missing = {
            (problem["column"], problem["row"])
            for problem in _problems(manifest, filename, {"missing_value"})
        }
        for issue in detect_missing_values(table):
            for row in issue["rows"]:
                assert (
                    (issue["column"], row) in expected_missing
                    or issue["column"] in expected_blank_columns
                ), (filename, issue)
        actual_missing = {
            (issue["column"], row)
            for issue in detect_missing_values(table)
            for row in issue["rows"]
        }
        assert expected_missing <= actual_missing


def test_whitespace_and_casing_detectors_match_ground_truth(generated):
    manifest, tables = generated
    whitespace_types = {"trailing_whitespace", "leading_whitespace"}
    for filename, table in tables.items():
        expected_whitespace = {}
        for problem in _problems(manifest, filename, whitespace_types):
            expected_whitespace.setdefault(problem["column"], set()).add(problem["row"])
        actual_whitespace = {
            issue["column"]: set(issue["rows"])
            for issue in detect_leading_or_trailing_whitespace(table)
        }
        assert actual_whitespace == expected_whitespace

        expected_casing = _problems(manifest, filename, {"city_case_variant"})
        casing_issues = detect_inconsistent_casing(table)
        for expected in expected_casing:
            assert any(
                issue["column"] == expected["column"]
                and expected["row"] in issue["rows"]
                for issue in casing_issues
            ), expected
        for issue in casing_issues:
            assert any(
                expected["column"] == issue["column"]
                and expected["row"] in issue["rows"]
                for expected in expected_casing
            ), issue


def test_issue_contract_and_determinism(generated):
    _, tables = generated
    required_keys = {"type", "severity", "column", "rows", "explanation"}
    all_issues = []
    for table in tables.values():
        first = run_all_detectors(table)
        second = run_all_detectors(table)
        assert first == second
        all_issues.extend(first)
        for issue in first:
            assert set(issue) == required_keys
            assert issue["severity"] in {"low", "medium", "high"}
            assert issue["column"] is None or issue["column"] in table.fieldnames
            assert issue["rows"] == sorted(set(issue["rows"]))
            assert all(isinstance(row, int) and row >= 0 for row in issue["rows"])
            if 0 in issue["rows"]:
                assert issue["type"] == "leading_or_trailing_whitespace"
                assert issue["rows"] == [0]
            assert issue["explanation"].strip()

    assert all_issues
    assert {issue["type"] for issue in all_issues} == {
        "exact_duplicate_row",
        "near_duplicate_text",
        "missing_value",
        "blank_row",
        "blank_column",
        "leading_or_trailing_whitespace",
        "inconsistent_casing",
        "mixed_date_format",
        "number_stored_as_text",
        "wrong_length_id",
        "negative_quantity",
        "future_date",
        "percentage_above_100",
        "iqr_outlier",
        "arithmetic_mismatch",
    }


def test_fuzzy_spelling_avoids_real_data_false_positives():
    table = CSVTable(
        fieldnames=("Country", "Launch Site"),
        rows=(("Iran", "Benjaminfurt"), ("Iraq", "Benjaminfort")),
    )
    assert detect_near_duplicate_text(table) == []

    city_table = CSVTable(fieldnames=("city",), rows=(("Mumbai",), ("Mumba",)))
    issues = detect_near_duplicate_text(city_table)
    assert len(issues) == 1
    assert issues[0]["rows"] == [1, 2]


def test_header_whitespace_uses_row_zero():
    table = CSVTable(fieldnames=(" Sales",), rows=(("100",),))
    issues = detect_leading_or_trailing_whitespace(table)
    assert issues == [
        {
            "type": "leading_or_trailing_whitespace",
            "severity": "low",
            "column": " Sales",
            "rows": [0],
            "explanation": "Header ' Sales' has leading or trailing spaces.",
        }
    ]
