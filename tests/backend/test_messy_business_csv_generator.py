"""Tests for the synthetic messy-business CSV generator."""

import csv
import json

from scripts.generate_messy_business_csvs import (
    DEFAULT_SEED,
    REQUIRED_PROBLEM_TYPES,
    generate_all,
)


EXPECTED_CSV_FILES = {
    "sales.csv",
    "customers.csv",
    "inventory.csv",
    "expenses.csv",
    "suppliers.csv",
    "purchase_orders.csv",
    "shipments.csv",
    "payments.csv",
}


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


def test_file_set_problem_coverage_and_ground_truth_addresses(tmp_path):
    created = generate_all(tmp_path, seed=DEFAULT_SEED)

    assert len(created) == 9
    assert {path.name for path in created.values() if path.suffix == ".csv"} == EXPECTED_CSV_FILES
    manifest = json.loads(created["ground_truth"].read_text(encoding="utf-8"))
    problems = manifest["problems"]

    assert manifest["seed"] == DEFAULT_SEED
    assert set(manifest["csv_files"]) == EXPECTED_CSV_FILES
    assert manifest["problem_count"] == len(problems)
    assert {problem["type"] for problem in problems} == REQUIRED_PROBLEM_TYPES

    csv_cache = {}
    for problem in problems:
        assert {"file", "column", "row", "type", "observed"} <= set(problem)
        filename = problem["file"]
        if filename not in csv_cache:
            csv_cache[filename] = _read_csv(tmp_path / filename)
        header, rows = csv_cache[filename]
        row_index = problem["row"] - 1
        assert 0 <= row_index < len(rows)
        raw_row = rows[row_index]

        if problem["type"] == "blank_row":
            assert problem["column"] is None
            assert raw_row == []
        else:
            assert problem["column"] in header
            raw_value = raw_row[header.index(problem["column"])]
            assert str(raw_value) == str(problem["observed"])


def test_planted_values_obey_the_declared_business_rules(tmp_path):
    created = generate_all(tmp_path)
    manifest = json.loads(created["ground_truth"].read_text(encoding="utf-8"))
    csv_cache = {}

    for problem in manifest["problems"]:
        problem_type = problem["type"]
        if problem_type == "gstin_wrong_length":
            assert len(problem["observed"]) != 15
            assert problem["actual_length"] == len(problem["observed"])
        elif problem_type == "negative_quantity":
            assert problem["observed"] < 0
        elif problem_type == "trailing_whitespace":
            assert problem["observed"] != problem["observed"].rstrip()
            assert problem["expected"] == problem["observed"].rstrip()
        elif problem_type in {"total_mismatch", "duplicate_customer"}:
            filename = problem["file"]
            if filename not in csv_cache:
                csv_cache[filename] = _read_csv(tmp_path / filename)
            header, rows = csv_cache[filename]
            raw_row = rows[problem["row"] - 1]

            if problem_type == "total_mismatch":
                quantity = int(raw_row[header.index("quantity")])
                unit_price = int(raw_row[header.index("unit_price_rupee")])
                assert problem["expected"] == quantity * unit_price
                assert problem["observed"] != problem["expected"]
            else:
                duplicate_source = rows[problem["duplicate_of_row"] - 1]
                assert raw_row == duplicate_source


def test_generation_is_reproducible_and_seed_changes_data(tmp_path):
    left = generate_all(tmp_path / "left", seed=12345)
    right = generate_all(tmp_path / "right", seed=12345)
    different = generate_all(tmp_path / "different", seed=54321)

    for name, left_path in left.items():
        assert left_path.read_bytes() == right[name].read_bytes()

    assert any(
        left[name].read_bytes() != different[name].read_bytes()
        for name in left
        if left[name].suffix == ".csv"
    )
