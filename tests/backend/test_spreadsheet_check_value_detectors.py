"""Ground-truth tests for date, numeric, ID, outlier, and arithmetic detectors."""

from datetime import date
import json

import pytest

from backend.core.spreadsheet_check import (
    CSVTable,
    detect_arithmetic_mismatch,
    detect_impossible_values,
    detect_iqr_outliers,
    detect_mixed_date_formats,
    detect_numbers_stored_as_text,
    detect_wrong_length_ids,
    load_csv,
)
from scripts.generate_messy_business_csvs import generate_all


@pytest.fixture()
def generated(tmp_path):
    created = generate_all(tmp_path)
    manifest = json.loads(created["ground_truth"].read_text(encoding="utf-8"))
    tables = {name: load_csv(tmp_path / name) for name in manifest["csv_files"]}
    return manifest, tables


def _expected(manifest, filename, problem_type):
    return {
        (problem["column"], problem["row"])
        for problem in manifest["problems"]
        if problem["file"] == filename and problem["type"] == problem_type
    }


def _actual(issues):
    return {(issue["column"], row) for issue in issues for row in issue["rows"]}


def test_mixed_date_formats_match_ground_truth(generated):
    manifest, tables = generated
    for filename, table in tables.items():
        assert _actual(detect_mixed_date_formats(table)) == _expected(
            manifest, filename, "mixed_date_format"
        )


def test_formatted_numbers_match_ground_truth_and_currency_examples(generated):
    manifest, tables = generated
    for filename, table in tables.items():
        assert _actual(detect_numbers_stored_as_text(table)) == _expected(
            manifest, filename, "rupee_amount_text_indian_grouping"
        )

    table = CSVTable(
        fieldnames=("amount",),
        rows=(("₹1,00,000",), ("Rs. 2,50,500",), ("INR 1,000.50",), ("1,23",)),
    )
    assert _actual(detect_numbers_stored_as_text(table)) == {
        ("amount", 1), ("amount", 2), ("amount", 3)
    }


def test_wrong_length_ids_match_ground_truth_without_government_validation(generated):
    manifest, tables = generated
    for filename, table in tables.items():
        issues = detect_wrong_length_ids(table)
        actual = _actual(issue for issue in issues if issue["column"] == "gstin")
        assert actual == _expected(manifest, filename, "gstin_wrong_length")


def test_impossible_values_match_ground_truth_with_fixed_reference_date(generated):
    manifest, tables = generated
    expected_types = {
        "negative_quantity",
        "future_date",
        "percentage_above_100",
    }
    for filename, table in tables.items():
        issues = detect_impossible_values(table, reference_date=date(2027, 1, 1))
        for problem_type in expected_types:
            actual = _actual(issue for issue in issues if issue["type"] == problem_type)
            assert actual == _expected(manifest, filename, problem_type)


def test_iqr_outlier_and_arithmetic_mismatch_match_ground_truth(generated):
    manifest, tables = generated
    inventory_outliers = _actual(detect_iqr_outliers(tables["inventory.csv"]))
    assert ("quantity_on_hand", 7) in inventory_outliers

    for filename in ("sales.csv", "purchase_orders.csv"):
        assert _actual(detect_arithmetic_mismatch(tables[filename])) == _expected(
            manifest, filename, "total_mismatch"
        )


def test_iqr_outlier_direct_example():
    table = CSVTable(
        fieldnames=("value",),
        rows=tuple((str(value),) for value in (1, 2, 3, 4, 100)),
    )
    issues = detect_iqr_outliers(table)
    assert len(issues) == 1
    assert issues[0]["rows"] == [5]


def test_arithmetic_check_respects_fractional_discounts():
    table = CSVTable(
        fieldnames=("quantity", "unit_price", "total", "discount"),
        rows=(("10", "100", "900", "0.1"), ("10", "100", "800", "0.1")),
    )
    issues = detect_arithmetic_mismatch(table)
    assert len(issues) == 1
    assert issues[0]["rows"] == [2]


def test_variable_length_ids_require_a_documented_length():
    table = CSVTable(fieldnames=("customer_id",), rows=(("A",), ("BB",), ("CCC",)))
    assert detect_wrong_length_ids(table) == []
    issues = detect_wrong_length_ids(table, expected_lengths={"customer_id": 2})
    assert _actual(issues) == {("customer_id", 1), ("customer_id", 3)}


def test_zero_iqr_can_still_have_an_outlier():
    table = CSVTable(
        fieldnames=("value",), rows=(("1",), ("1",), ("1",), ("1",), ("100",))
    )
    issues = detect_iqr_outliers(table)
    assert len(issues) == 1
    assert issues[0]["rows"] == [5]
