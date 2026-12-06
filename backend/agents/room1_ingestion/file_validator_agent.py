"""
Room 1 (Data Ingestion) - Agent 1.5: File Validator Agent
Specialist agent for validating tabular file integrity across all formats supported
by FormatRouterAgent (.csv, .tsv, .xlsx, .xls, .json, .parquet), verifying existence,
size, file extension, optional dependency availability, header consistency, and row
estimates before downstream processing.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog


@dataclass
class ValidationResult:
    """
    Structured outcome of file integrity validation.
    """

    status: str = "valid"
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    rows_estimated: int = 0
    columns: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FileValidatorAgent(DataMateAgent):
    """
    Room 1: File Validation Specialist.
    Executes sequential integrity gates on candidate data files:
    1. File existence and regular-file check
    2. Non-empty file size
    3. Supported extension check (.csv, .tsv, .xlsx, .xls, .json, .parquet)
    4. Format-specific sample readability & optional dependency guards (openpyxl, xlrd, pyarrow)
    Also scans for missing column values and raw row column count mismatches as warnings.
    """

    SUPPORTED_EXTENSIONS: Dict[str, str] = {
        ".csv": "csv",
        ".tsv": "tsv",
        ".xlsx": "excel",
        ".xls": "excel_legacy",
        ".json": "json",
        ".parquet": "parquet",
    }

    def __init__(
        self,
        name: str = "FileValidatorAgent",
        role: str = "File Validation Specialist",
        room: str = "Room 1 (Ingestion)",
    ):
        super().__init__(name=name, role=role, room=room)

    def estimate_rows(self, file_path: Union[str, Path]) -> int:
        """
        Estimate data rows for line-based text files (CSV/TSV) by streaming line count
        without loading the full file into memory. Subtracts 1 for the header line.
        """
        path = Path(file_path)
        total_lines = 0
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for _ in f:
                total_lines += 1
        return max(0, total_lines - 1)

    def scan_raw_row_mismatches(
        self, file_path: Union[str, Path], delimiter: str = ","
    ) -> List[str]:
        """
        Scan raw delimited text file with the standard csv module to detect rows with
        column counts differing from the header.
        """
        path = Path(file_path)
        warnings: List[str] = []
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f, delimiter=delimiter)
                header = next(reader)
                header_count = len(header)
                mismatches = []
                for row_idx, row in enumerate(reader, start=2):
                    if row and len(row) != header_count:
                        mismatches.append((row_idx, len(row)))

                if mismatches:
                    row_details = [
                        f"row {idx} (found {cnt} cols, expected {header_count})"
                        for idx, cnt in mismatches
                    ]
                    warnings.append(
                        f"Found {len(mismatches)} row(s) with column count differing from header: {', '.join(row_details)}"
                    )
        except Exception:
            pass
        return warnings

    def _validate_delimited_sample(
        self, path: Path, delimiter: str
    ) -> Tuple[Optional[pd.DataFrame], int, List[str], Optional[str]]:
        """
        Validate a CSV or TSV file using a small sample and streaming row estimation.
        Returns (df_sample, rows_estimated, warnings, error_message).
        """
        with open(path, "rb") as bf:
            head_bytes = bf.read(4096)
        if b"\x00" in head_bytes:
            return None, 0, [], "Cannot read file: binary null bytes detected in text file"

        try:
            with open(path, "r", encoding="utf-8") as tf:
                sample_reader = csv.reader(tf, delimiter=delimiter)
                first_row = next(sample_reader, None)
                for _, _ in zip(range(10), sample_reader):
                    pass
        except UnicodeDecodeError as ude:
            return None, 0, [], f"Cannot decode text file as UTF-8: {ude}"
        except csv.Error as ce:
            return None, 0, [], f"Malformed delimited text structure: {ce}"

        if not first_row or all(str(col).strip() == "" for col in first_row):
            return None, 0, [], "Cannot read file: missing or empty header row"

        try:
            df_sample = pd.read_csv(path, sep=delimiter, nrows=10)
        except Exception as e_initial:
            try:
                df_sample = pd.read_csv(
                    path, sep=delimiter, nrows=10, on_bad_lines="skip"
                )
            except Exception:
                return None, 0, [], f"Cannot read file: {e_initial}"

        if len(df_sample.columns) == 0:
            return None, 0, [], "Cannot read file: zero columns parsed"

        rows_estimated = self.estimate_rows(path)
        warnings = self.scan_raw_row_mismatches(path, delimiter=delimiter)
        return df_sample, rows_estimated, warnings, None

    def _validate_xlsx_sample(
        self, path: Path
    ) -> Tuple[Optional[pd.DataFrame], int, List[str], Optional[str]]:
        """
        Validate an .xlsx file with an optional dependency guard for openpyxl.
        Uses read_only mode to avoid loading large workbooks into memory.
        """
        try:
            import openpyxl
        except ImportError:
            return (
                None,
                0,
                [],
                "Missing optional dependency 'openpyxl' required to validate .xlsx files.",
            )

        wb = None
        try:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            sheetnames = wb.sheetnames
            if not sheetnames:
                return None, 0, [], "Malformed .xlsx file: workbook contains no sheets"

            ws = wb[sheetnames[0]]
            sample_rows = list(ws.iter_rows(max_row=11, values_only=True))
            if not sample_rows:
                return None, 0, [], "Malformed .xlsx file: sheet is empty"

            raw_header = sample_rows[0]
            if not raw_header or all(cell is None for cell in raw_header):
                return None, 0, [], "Malformed .xlsx file: header row is empty"

            columns = [
                str(cell) if cell is not None else f"Unnamed: {idx}"
                for idx, cell in enumerate(raw_header)
            ]
            data_rows = sample_rows[1:11]
            df_sample = pd.DataFrame(data_rows, columns=columns)

            max_row = ws.max_row
            if max_row is not None and max_row >= 1:
                rows_estimated = max(0, int(max_row) - 1)
            else:
                rows_estimated = len(data_rows)

            warnings: List[str] = []
            if len(sheetnames) > 1:
                warnings.append(
                    f"Workbook contains multiple sheets {sheetnames}; validated first sheet '{sheetnames[0]}'."
                )
            return df_sample, rows_estimated, warnings, None
        except Exception as exc:
            return None, 0, [], f"Malformed or unreadable .xlsx file: {exc}"
        finally:
            if wb is not None:
                try:
                    wb.close()
                except Exception:
                    pass

    def _validate_xls_sample(
        self, path: Path
    ) -> Tuple[Optional[pd.DataFrame], int, List[str], Optional[str]]:
        """
        Validate a legacy .xls file with an optional dependency guard for xlrd.
        Uses on_demand=True to avoid loading all sheets into memory.
        """
        try:
            import xlrd
        except ImportError:
            return (
                None,
                0,
                [],
                "Missing optional dependency 'xlrd' required to validate .xls files.",
            )

        book = None
        try:
            book = xlrd.open_workbook(str(path), on_demand=True)
            if book.nsheets == 0:
                return None, 0, [], "Malformed .xls file: workbook contains no sheets"

            sheet = book.sheet_by_index(0)
            if sheet.nrows == 0 or sheet.ncols == 0:
                return None, 0, [], "Malformed .xls file: sheet is empty"

            columns = [
                str(sheet.cell_value(0, col_idx))
                if str(sheet.cell_value(0, col_idx)).strip()
                else f"Unnamed: {col_idx}"
                for col_idx in range(sheet.ncols)
            ]
            sample_limit = min(sheet.nrows, 11)
            data_rows = [
                [sheet.cell_value(row_idx, col_idx) for col_idx in range(sheet.ncols)]
                for row_idx in range(1, sample_limit)
            ]
            df_sample = pd.DataFrame(data_rows, columns=columns)
            rows_estimated = max(0, int(sheet.nrows) - 1)
            return df_sample, rows_estimated, [], None
        except Exception as exc:
            return None, 0, [], f"Malformed or unreadable .xls file: {exc}"
        finally:
            if book is not None and hasattr(book, "release_resources"):
                try:
                    book.release_resources()
                except Exception:
                    pass

    def _validate_json_sample(
        self, path: Path
    ) -> Tuple[Optional[pd.DataFrame], int, List[str], Optional[str]]:
        """
        Validate a .json file (JSON array of records, column-oriented object, or JSON Lines).
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw_text = f.read()
        except Exception as exc:
            return None, 0, [], f"Cannot read .json file: {exc}"

        stripped = raw_text.strip()
        if not stripped:
            return None, 0, [], "File is empty"

        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                if len(parsed) == 0:
                    return None, 0, [], "Malformed JSON file: empty JSON array"
                if not all(isinstance(item, dict) for item in parsed[:10]):
                    return (
                        None,
                        0,
                        [],
                        "Malformed JSON file: array elements must be JSON objects (records)",
                    )
                rows_estimated = len(parsed)
                df_sample = pd.DataFrame(parsed[:10])
            elif isinstance(parsed, dict):
                if len(parsed) == 0:
                    return None, 0, [], "Malformed JSON file: empty JSON object"
                if all(isinstance(v, list) for v in parsed.values()):
                    lengths = [len(v) for v in parsed.values()]
                    if len(set(lengths)) > 1:
                        return (
                            None,
                            0,
                            [],
                            "Malformed JSON file: column arrays have inconsistent lengths",
                        )
                    rows_estimated = lengths[0] if lengths else 0
                    sample_dict = {k: v[:10] for k, v in parsed.items()}
                    df_sample = pd.DataFrame(sample_dict)
                else:
                    rows_estimated = 1
                    df_sample = pd.DataFrame([parsed])
            else:
                return (
                    None,
                    0,
                    [],
                    "Malformed JSON file: root value must be an array of objects or an object",
                )
        except json.JSONDecodeError as jde:
            # Attempt JSON Lines (NDJSON) fallback
            lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
            if len(lines) > 1:
                records = []
                try:
                    for ln in lines[:10]:
                        obj = json.loads(ln)
                        if not isinstance(obj, dict):
                            return (
                                None,
                                0,
                                [],
                                "Malformed JSONL file: each line must be a JSON object",
                            )
                        records.append(obj)
                    df_sample = pd.DataFrame(records)
                    rows_estimated = len(lines)
                except Exception:
                    return None, 0, [], f"Malformed JSON file: {jde}"
            else:
                return None, 0, [], f"Malformed JSON file: {jde}"

        if len(df_sample.columns) == 0:
            return None, 0, [], "Malformed JSON file: zero tabular columns found"

        return df_sample, rows_estimated, [], None

    def _validate_parquet_sample(
        self, path: Path
    ) -> Tuple[Optional[pd.DataFrame], int, List[str], Optional[str]]:
        """
        Validate a .parquet file with an optional dependency guard for pyarrow.
        Reads metadata and at most 10 sample rows via ParquetFile.iter_batches.
        """
        try:
            import pyarrow  # noqa: F401
            import pyarrow.parquet as pq
        except ImportError:
            return (
                None,
                0,
                [],
                "Missing optional dependency 'pyarrow' required to validate .parquet files.",
            )

        try:
            pf = pq.ParquetFile(path)
            rows_estimated = int(pf.metadata.num_rows) if pf.metadata is not None else 0
            batch_iter = pf.iter_batches(batch_size=10)
            first_batch = next(batch_iter, None)
            if first_batch is not None:
                df_sample = first_batch.to_pandas()
            else:
                schema_names = pf.schema.names if pf.schema is not None else []
                df_sample = pd.DataFrame(columns=schema_names)

            if len(df_sample.columns) == 0:
                return None, 0, [], "Malformed .parquet file: zero columns in schema"

            return df_sample, rows_estimated, [], None
        except Exception as exc:
            return None, 0, [], f"Malformed or unreadable .parquet file: {exc}"

    def validate_file(self, file_path: Union[str, Path]) -> ValidationResult:
        """
        Execute sequential validation gates, stopping on first error.
        Supports: .csv, .tsv, .xlsx, .xls, .json, .parquet.
        """
        path = Path(file_path)
        result = ValidationResult()

        # Gate 1: File existence
        if not path.exists():
            result.status = "invalid"
            result.errors.append("File does not exist")
            return result

        if not path.is_file():
            result.status = "invalid"
            result.errors.append("Target path is not a regular file")
            return result

        # Gate 2: Non-empty file
        if path.stat().st_size == 0:
            result.status = "invalid"
            result.errors.append("File is empty")
            return result

        # Gate 3: Extension check (.csv, .tsv, .xlsx, .xls, .json, .parquet)
        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            result.status = "invalid"
            result.errors.append(
                f"Unsupported file extension: '{ext or '<none>'}'. "
                f"Supported extensions: {', '.join(self.SUPPORTED_EXTENSIONS.keys())}"
            )
            return result

        # Gate 4: Format-specific sample validation
        fmt = self.SUPPORTED_EXTENSIONS[ext]
        if fmt == "csv":
            df_sample, rows_estimated, fmt_warnings, err = self._validate_delimited_sample(
                path, delimiter=","
            )
        elif fmt == "tsv":
            df_sample, rows_estimated, fmt_warnings, err = self._validate_delimited_sample(
                path, delimiter="\t"
            )
        elif fmt == "excel":
            df_sample, rows_estimated, fmt_warnings, err = self._validate_xlsx_sample(path)
        elif fmt == "excel_legacy":
            df_sample, rows_estimated, fmt_warnings, err = self._validate_xls_sample(path)
        elif fmt == "json":
            df_sample, rows_estimated, fmt_warnings, err = self._validate_json_sample(path)
        elif fmt == "parquet":
            df_sample, rows_estimated, fmt_warnings, err = self._validate_parquet_sample(
                path
            )
        else:
            df_sample, rows_estimated, fmt_warnings, err = (
                None,
                0,
                [],
                f"Unsupported format: {fmt}",
            )

        if err is not None or df_sample is None:
            result.status = "invalid"
            result.errors.append(err or "Cannot read file")
            return result

        # Passed all 4 error gates
        result.status = "valid"
        result.columns = [str(c) for c in df_sample.columns]
        result.rows_estimated = rows_estimated

        # Warning Check A: Missing values in sample columns
        missing_cols = [
            str(col) for col in df_sample.columns if df_sample[col].isnull().any()
        ]
        if missing_cols:
            result.warnings.append(
                f"Missing values detected in sample columns: {missing_cols}"
            )

        # Warning Check B: Format-specific warnings (e.g. row column count mismatches)
        result.warnings.extend(fmt_warnings)

        return result

    def execute(
        self,
        file_path: Optional[Union[str, Path]] = None,
        task: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Execute file integrity validation task.

        Args:
            file_path: Path to target file.
            task: Task description or file path string for dispatcher compatibility.

        Returns:
            Dict[str, Any]: Standard DataMateAgent execution envelope with validation dictionary in `output`.
        """
        target = file_path or task or kwargs.get("file_path")
        if not target:
            raise ValueError("No file path provided to FileValidatorAgent.")

        file_str = str(target).strip()

        task_id = f"task_{int(time.time() * 1000)}"
        start_time = time.perf_counter()

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=file_str,
        )

        try:
            validation_res = self.validate_file(file_str)
            output_dict = validation_res.to_dict()

            latency_ms = (time.perf_counter() - start_time) * 1000.0

            log.output = (
                f"Validation verdict: {validation_res.status} "
                f"({len(validation_res.errors)} errors, {len(validation_res.warnings)} warnings)"
            )
            log.status = "SUCCESS"
            log.latency_ms = latency_ms
            log.evaluation_score = self.evaluate_execution(log)
            self.history.append(log)

            return {
                "task_id": task_id,
                "agent": self.name,
                "role": self.role,
                "status": log.status,
                "output": output_dict,
                "latency_ms": round(latency_ms, 2),
                "tools_used": len(log.tool_calls),
                "evaluation_score": log.evaluation_score,
            }

        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            log.status = "FAILED"
            log.output = str(e)
            log.latency_ms = latency_ms
            log.evaluation_score = 0.0
            self.history.append(log)
            raise e
