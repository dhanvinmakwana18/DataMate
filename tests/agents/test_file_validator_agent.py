import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from backend.agents.room1_ingestion.file_validator_agent import FileValidatorAgent
from backend.agents.room1_ingestion.format_router_agent import FormatRouterAgent

try:
    import openpyxl  # noqa: F401
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

try:
    import xlrd  # noqa: F401
    HAS_XLRD = True
except ImportError:
    HAS_XLRD = False

try:
    import pyarrow  # noqa: F401
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False


def test_file_validator_supported_extensions_match_format_router():
    """Verify FileValidatorAgent accepts the exact same extensions as FormatRouterAgent."""
    assert set(FileValidatorAgent.SUPPORTED_EXTENSIONS.keys()) == set(
        FormatRouterAgent.SUPPORTED_EXTENSIONS.keys()
    )


def test_file_validator_agent_valid(tmp_path: Path):
    """Valid CSV: small CSV in tmp_path, output status 'valid', rows_estimated and columns correct."""
    csv_file = tmp_path / "valid.csv"
    data = {
        "col_a": [1, 2, 3],
        "col_b": ["alpha", "beta", "gamma"],
    }
    pd.DataFrame(data).to_csv(csv_file, index=False)

    agent = FileValidatorAgent(
        name="TestFileValidator",
        role="File Validation Specialist",
        room="Room 1 (Ingestion)",
    )

    result = agent.execute(file_path=str(csv_file))

    assert result["agent"] == "TestFileValidator"
    assert result["role"] == "File Validation Specialist"
    assert result["status"] == "SUCCESS"
    assert "task_id" in result
    assert "latency_ms" in result
    assert "evaluation_score" in result
    assert result["tools_used"] == 0

    out = result["output"]
    assert out["status"] == "valid"
    assert out["errors"] == []
    assert out["rows_estimated"] == 3
    assert out["columns"] == ["col_a", "col_b"]


def test_file_validator_agent_valid_tsv(tmp_path: Path):
    """Valid TSV: tab-separated file passes validation with accurate row estimate and columns."""
    tsv_file = tmp_path / "valid.tsv"
    pd.DataFrame(
        {"emp_id": [10, 20, 30, 40], "dept": ["R&D", "Sales", "Ops", "QA"]}
    ).to_csv(tsv_file, sep="\t", index=False)

    agent = FileValidatorAgent()
    result = agent.execute(file_path=str(tsv_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "valid"
    assert out["errors"] == []
    assert out["rows_estimated"] == 4
    assert out["columns"] == ["emp_id", "dept"]


def test_file_validator_agent_valid_json(tmp_path: Path):
    """Valid JSON: JSON array of records passes validation with accurate row estimate and columns."""
    json_file = tmp_path / "valid.json"
    records = [
        {"sensor": "S1", "reading": 12.4},
        {"sensor": "S2", "reading": 15.1},
        {"sensor": "S3", "reading": None},
    ]
    json_file.write_text(json.dumps(records), encoding="utf-8")

    agent = FileValidatorAgent()
    result = agent.execute(file_path=str(json_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "valid"
    assert out["errors"] == []
    assert out["rows_estimated"] == 3
    assert out["columns"] == ["sensor", "reading"]
    assert any("Missing values detected" in w for w in out["warnings"])


@pytest.mark.skipif(not HAS_OPENPYXL, reason="openpyxl is not installed.")
def test_file_validator_agent_valid_xlsx(tmp_path: Path):
    """Valid XLSX: Excel workbook passes validation without full memory load when openpyxl is installed."""
    xlsx_file = tmp_path / "valid.xlsx"
    pd.DataFrame(
        {"item": ["bolt", "nut", "washer"], "price": [0.25, 0.15, 0.05]}
    ).to_excel(xlsx_file, index=False, engine="openpyxl")

    agent = FileValidatorAgent()
    result = agent.execute(file_path=str(xlsx_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "valid"
    assert out["errors"] == []
    assert out["rows_estimated"] == 3
    assert out["columns"] == ["item", "price"]


@pytest.mark.skipif(not HAS_XLRD, reason="xlrd is not installed.")
def test_file_validator_agent_valid_xls(tmp_path: Path):
    """Valid XLS: Legacy Excel workbook passes validation when xlrd is installed."""
    xls_file = tmp_path / "valid.xls"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_excel(xls_file, index=False)

    agent = FileValidatorAgent()
    result = agent.execute(file_path=str(xls_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "valid"
    assert out["errors"] == []
    assert out["rows_estimated"] == 2
    assert out["columns"] == ["a", "b"]


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed.")
def test_file_validator_agent_valid_parquet(tmp_path: Path):
    """Valid Parquet: Parquet file passes validation via metadata and batch sampling when pyarrow is installed."""
    parquet_file = tmp_path / "valid.parquet"
    pd.DataFrame(
        {"region": ["NA", "EU", "APAC", "LATAM", "MEA"], "sales": [100, 200, 150, 80, 60]}
    ).to_parquet(parquet_file, engine="pyarrow")

    agent = FileValidatorAgent()
    result = agent.execute(file_path=str(parquet_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "valid"
    assert out["errors"] == []
    assert out["rows_estimated"] == 5
    assert out["columns"] == ["region", "sales"]


def test_file_validator_agent_unsupported_txt(tmp_path: Path):
    """Unsupported TXT: .txt extension must be rejected with a clear error message."""
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("col1,col2\n1,2\n", encoding="utf-8")

    agent = FileValidatorAgent()
    result = agent.execute(file_path=str(txt_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "invalid"
    assert any("Unsupported file extension" in err and ".txt" in err for err in out["errors"])


def test_file_validator_agent_nonexistent_file(tmp_path: Path):
    """Nonexistent file: output status 'invalid', error 'File does not exist'."""
    agent = FileValidatorAgent()
    missing_file = tmp_path / "missing_file.csv"

    result = agent.execute(file_path=str(missing_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "invalid"
    assert any("File does not exist" in err for err in out["errors"])


def test_file_validator_agent_empty_file(tmp_path: Path):
    """Empty file: output status 'invalid', error 'File is empty'."""
    agent = FileValidatorAgent()
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("")

    result = agent.execute(file_path=str(empty_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "invalid"
    assert any("File is empty" in err for err in out["errors"])


def test_file_validator_agent_warning_extra_column(tmp_path: Path):
    """Warning: CSV with a row that has an extra column, output status 'valid' with a warning mentioning the row."""
    agent = FileValidatorAgent()
    csv_file = tmp_path / "extra_column.csv"
    csv_file.write_text("col1,col2\n10,20\n30,40,extra\n50,60\n", encoding="utf-8")

    result = agent.execute(file_path=str(csv_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "valid"
    assert out["errors"] == []
    assert out["columns"] == ["col1", "col2"]

    assert len(out["warnings"]) > 0
    warning_text = " ".join(out["warnings"]).lower()
    assert "row 3" in warning_text


def test_file_validator_agent_malformed_input(tmp_path: Path):
    """Malformed files (corrupted JSON, binary bytes in CSV, corrupted XLSX/Parquet) return status 'invalid'."""
    agent = FileValidatorAgent()

    # 1. Malformed JSON syntax
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not_valid_json: [1, 2", encoding="utf-8")
    res_json = agent.execute(file_path=str(bad_json))
    assert res_json["output"]["status"] == "invalid"
    assert any("Malformed JSON" in err for err in res_json["output"]["errors"])

    # 2. Binary null bytes masquerading as CSV
    bad_csv = tmp_path / "binary.csv"
    bad_csv.write_bytes(b"col1,col2\x00\x00\xff\xfe\n1,2\n")
    res_csv = agent.execute(file_path=str(bad_csv))
    assert res_csv["output"]["status"] == "invalid"
    assert any("Cannot read file" in err for err in res_csv["output"]["errors"])

    # 3. Corrupted XLSX when openpyxl is available
    if HAS_OPENPYXL:
        bad_xlsx = tmp_path / "corrupt.xlsx"
        bad_xlsx.write_bytes(b"not_a_valid_zip_or_excel_workbook")
        res_xlsx = agent.execute(file_path=str(bad_xlsx))
        assert res_xlsx["output"]["status"] == "invalid"
        assert any(".xlsx" in err for err in res_xlsx["output"]["errors"])


def test_file_validator_agent_missing_optional_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Missing optional dependencies (openpyxl, xlrd, pyarrow) are caught cleanly without crashing."""
    agent = FileValidatorAgent()

    # 1. Simulate missing openpyxl
    dummy_xlsx = tmp_path / "sample.xlsx"
    dummy_xlsx.write_bytes(b"PK\x03\x04dummy")
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    res_xlsx = agent.execute(file_path=str(dummy_xlsx))
    assert res_xlsx["output"]["status"] == "invalid"
    assert any("openpyxl" in err for err in res_xlsx["output"]["errors"])

    # 2. Simulate missing xlrd
    dummy_xls = tmp_path / "sample.xls"
    dummy_xls.write_bytes(b"\xd0\xcf\x11\xe0dummy")
    monkeypatch.setitem(sys.modules, "xlrd", None)
    res_xls = agent.execute(file_path=str(dummy_xls))
    assert res_xls["output"]["status"] == "invalid"
    assert any("xlrd" in err for err in res_xls["output"]["errors"])

    # 3. Simulate missing pyarrow
    dummy_parquet = tmp_path / "sample.parquet"
    dummy_parquet.write_bytes(b"PAR1dummy")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    res_pq = agent.execute(file_path=str(dummy_parquet))
    assert res_pq["output"]["status"] == "invalid"
    assert any("pyarrow" in err for err in res_pq["output"]["errors"])
