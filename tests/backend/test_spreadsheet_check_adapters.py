"""Synthetic tests for XLSX, protein, and audit adapters."""

from openpyxl import Workbook

from backend.core.spreadsheet_check import (
    detect_blank_columns,
    detect_blank_rows,
    detect_leading_or_trailing_whitespace,
    detect_missing_values,
    load_protein,
    load_xlsx,
)
from scripts.audit_spreadsheet_check import audit_path


def test_xlsx_adapter_preserves_rows_cells_and_source_lines(tmp_path):
    path = tmp_path / "sample.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["name", "city", "empty"])
    sheet.append([" Alice ", "Mumbai", None])
    sheet.append([None, None, None])
    sheet.append(["Bob", "Bombay", None])
    workbook.save(path)
    workbook.close()

    table = load_xlsx(path)
    assert table.fieldnames == ("name", "city", "empty")
    assert table.rows[1] == ("", "", "")
    assert table.source_rows == (2, 3, 4)
    assert detect_blank_rows(table)[0]["rows"] == [2]
    assert detect_blank_columns(table)[0]["rows"] == [1, 3]
    assert detect_leading_or_trailing_whitespace(table)[0]["rows"] == [1]


def test_protein_adapter_skips_structure_but_preserves_real_blanks(tmp_path):
    path = tmp_path / "protein.train"
    path.write_text("# comment\n\n<>\nG _\nend\n<>\n\nV e\n<end>\n", encoding="utf-8")

    table = load_protein(path)
    assert table.fieldnames == ("amino_acid", "secondary_structure")
    assert table.rows == (("G", "_"), ("", ""), ("V", "e"))
    assert table.source_rows == (4, 7, 8)
    assert detect_blank_rows(table)[0]["rows"] == [2]
    assert detect_missing_values(table) == []


def test_audit_path_returns_counts_and_complete_issue_objects(tmp_path):
    path = tmp_path / "duplicates.csv"
    path.write_text("name,city\nA,Mumbai\nA,Mumbai\n", encoding="utf-8")

    result = audit_path("sample", path)
    assert result["area"] == "sample"
    assert result["row_count"] == 2
    assert result["column_count"] == 2
    assert result["issue_counts"] == {"exact_duplicate_row": 1}
    assert result["issues"] == [
        {
            "type": "exact_duplicate_row",
            "severity": "medium",
            "column": None,
            "rows": [1, 2],
            "explanation": "Rows 1, 2 contain exactly identical values.",
        }
    ]
