"""Tests for copy-only fixes, change logging, and undo."""

import json

import pytest

from backend.core.spreadsheet_check import CSVTable, apply_fixes, run_fixes, undo_fixes


def test_original_is_byte_identical_and_undo_restores_exact_bytes(tmp_path):
    original = tmp_path / "original.csv"
    original_bytes = (
        b"name,city,amount,order_date\r\n"
        b" Alice ,mumbai,\"1,00,000\",25/12/2026\r\n"
        b"Alice,MUMBAI,200,01/02/2026\r\n"
        b"Alice,Mumbai,200,01/02/2026\r\n"
    )
    original.write_bytes(original_bytes)
    output = tmp_path / "fixed.csv"

    result = run_fixes(original, output)

    assert original.read_bytes() == original_bytes
    assert result.fixed_table.rows == (
        ("Alice", "mumbai", "100000", "2026-12-25"),
        ("Alice", "mumbai", "200", "01/02/2026"),
    )
    reasons = {change["reason"] for change in result.changes}
    assert reasons == {
        "trim_whitespace",
        "convert_number_as_text",
        "parse_unambiguous_date",
        "standardize_casing",
        "remove_exact_duplicate",
    }
    assert all(
        set(change) == {"file", "row", "column", "before", "after", "reason"}
        for change in result.changes
    )
    numeric_change = next(
        change for change in result.changes if change["reason"] == "convert_number_as_text"
    )
    assert numeric_change["after"] == 100000

    logged = json.loads(result.change_log_path.read_text(encoding="utf-8"))
    assert logged["changes"] == result.changes
    assert len(logged["skipped"]) == 2

    undone = undo_fixes(result, tmp_path / "undone.csv")
    assert undone.read_bytes() == original_bytes
    assert original.read_bytes() == original_bytes


def test_ambiguous_dates_are_never_guessed():
    table = CSVTable(
        fieldnames=("order_date",),
        rows=(("01/02/2026",), ("25/12/2026",)),
    )
    result = apply_fixes(table, file_name="dates.csv")

    assert result.fixed_table.rows == (("01/02/2026",), ("2026-12-25",))
    assert result.skipped == [
        {
            "file": "dates.csv",
            "row": 1,
            "column": "order_date",
            "before": "01/02/2026",
            "after": "01/02/2026",
            "reason": "ambiguous_date_skipped",
        }
    ]
    assert table.rows == (("01/02/2026",), ("25/12/2026",))


def test_copy_only_paths_are_enforced(tmp_path):
    source = tmp_path / "data.csv"
    source.write_text("name\nAlice\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Output must differ"):
        run_fixes(source, source)


def test_in_memory_undo_restores_original_data(tmp_path):
    source = tmp_path / "data.csv"
    source.write_bytes(b"name\nAlice\nAlice\n")
    result = run_fixes(source, tmp_path / "fixed.csv")
    assert len(result.fixed_table.rows) == 1

    undone = undo_fixes(result, tmp_path / "undone.csv")
    assert undone.read_bytes() == source.read_bytes()
    assert result.original_table.rows == (("Alice",), ("Alice",))


def test_completely_blank_rows_are_preserved_without_index_errors():
    table = CSVTable(
        fieldnames=("name", "city"),
        rows=(("Alice", "Mumbai"), (), ("Bob", "Delhi")),
    )
    result = apply_fixes(table)
    assert result.fixed_table.rows == (("Alice", "Mumbai"), (), ("Bob", "Delhi"))
    assert result.changes == []
