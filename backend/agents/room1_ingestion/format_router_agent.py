"""
Room 1 (Data Ingestion) - Agent 1.6: Format Router Agent
Specialist agent acting as the unified front door for uploaded data files.
Detects format via file extension and content byte sniffing, validates against
disagreements, routes to appropriate readers, and returns standardized tabular output.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import csv
import json
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class FormatRouterAgent(DataMateAgent):
    """
    Room 1: Format Router Specialist.
    Unified entrypoint for file uploads. Detects file formats (csv, tsv, excel,
    excel_legacy, json, parquet), prevents format mismatches, handles optional
    engines gracefully, and emits standardized DataMate execution envelopes.
    """

    SUPPORTED_EXTENSIONS = {
        ".csv": "csv",
        ".tsv": "tsv",
        ".xlsx": "excel",
        ".xls": "excel_legacy",
        ".json": "json",
        ".parquet": "parquet",
    }

    def __init__(
        self,
        name: str = "FormatRouterAgent",
        role: str = "Format Router Specialist",
        room: str = "Room 1 (Ingestion)",
    ):
        super().__init__(name=name, role=role, room=room)

    def sniff_content(self, file_path: Path) -> str:
        """
        Inspect header bytes and textual content to determine the true format.

        Rules:
        - "PK\\x03\\x04" -> xlsx (if valid zip containing Excel workbook structure)
        - "\\xd0\\xcf\\x11\\xe0" -> excel_legacy (.xls)
        - "PAR1" -> parquet
        - first non-whitespace character "{" or "[" -> json
        - decodes as text -> csv or tsv using csv.Sniffer
        - anything else -> ValueError
        """
        with open(file_path, "rb") as f:
            header_bytes = f.read(8192)

        if not header_bytes:
            raise ValueError(f"File is empty: {file_path}")

        # 1. Excel (ZIP-based .xlsx)
        if header_bytes.startswith(b"PK\x03\x04"):
            try:
                if zipfile.is_zipfile(file_path):
                    with zipfile.ZipFile(file_path, "r") as zf:
                        names = zf.namelist()
                        if any(n.startswith("xl/") or n == "[Content_Types].xml" for n in names):
                            return "excel"
                        raise ValueError("ZIP archive is not an Excel workbook")
                raise ValueError("File has PK zip signature but is not a valid zip archive")
            except Exception as e:
                raise ValueError(f"File has PK zip signature but is not an Excel workbook: {e}")

        # 2. Legacy Excel (.xls / OLE CF)
        if header_bytes.startswith(b"\xd0\xcf\x11\xe0"):
            return "excel_legacy"

        # 3. Apache Parquet
        if header_bytes.startswith(b"PAR1"):
            return "parquet"

        # 4. Text-based formats (JSON, CSV, TSV)
        decoded_text = ""
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                decoded_text = header_bytes.decode(encoding)
                break
            except Exception:
                continue

        if decoded_text:
            stripped = decoded_text.strip()
            if stripped and stripped[0] in ("{", "["):
                return "json"

            sample = decoded_text[:4096]
            try:
                sniffer = csv.Sniffer()
                dialect = sniffer.sniff(sample, delimiters=[",", "\t", ";", "|"])
                if dialect.delimiter == "\t":
                    return "tsv"
                return "csv"
            except Exception:
                if "\t" in sample and "," not in sample:
                    return "tsv"
                return "csv"

        raise ValueError("Unsupported or unrecognized file format")

    def detect_format(self, file_path: Path) -> Tuple[str, str]:
        """
        Determine format by extension and content sniffing.
        Returns (format_detected, detection_method).
        Raises ValueError or returns mismatch indication if extension and content disagree.
        """
        ext = file_path.suffix.lower()
        ext_format = self.SUPPORTED_EXTENSIONS.get(ext)
        sniffed_format = self.sniff_content(file_path)

        if ext_format is not None:
            if ext_format != sniffed_format:
                raise ValueError(
                    f"Format mismatch: file extension indicates '{ext_format}' "
                    f"but sniffed content indicates '{sniffed_format}'"
                )
            return ext_format, "extension"

        return sniffed_format, "content"

    def _read_dataframe(
        self,
        file_path: Path,
        format_name: str,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Reads DataFrame using format-specific reader, enforcing isolated optional drivers.
        """
        opts = options or {}
        warnings: List[str] = []

        if format_name == "csv":
            sep = opts.get("sep", ",")
            df = pd.read_csv(file_path, sep=sep)

        elif format_name == "tsv":
            sep = opts.get("sep", "\t")
            df = pd.read_csv(file_path, sep=sep)

        elif format_name == "excel":
            try:
                import openpyxl
            except ImportError:
                raise ImportError(
                    "openpyxl is not installed. It is optional. Install it only after approval."
                )

            sheet_name = opts.get("sheet_name", 0)
            try:
                wb = openpyxl.load_workbook(file_path, read_only=True)
                sheets = wb.sheetnames
                if len(sheets) > 1:
                    warnings.append(
                        f"File contains multiple sheets: {sheets}. Loaded sheet '{sheet_name}'."
                    )
                wb.close()
            except Exception:
                pass

            df = pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")

        elif format_name == "excel_legacy":
            try:
                import xlrd
            except ImportError:
                raise ImportError(
                    "xlrd is not installed. It is optional. Install it only after approval."
                )

            sheet_name = opts.get("sheet_name", 0)
            df = pd.read_excel(file_path, sheet_name=sheet_name, engine="xlrd")

        elif format_name == "json":
            try:
                df = pd.read_json(file_path)
            except Exception:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    df = pd.DataFrame(data)
                elif isinstance(data, dict):
                    df = pd.DataFrame([data])
                else:
                    raise ValueError("JSON content could not be converted to a tabular DataFrame.")

        elif format_name == "parquet":
            try:
                import pyarrow
            except ImportError:
                raise ImportError(
                    "pyarrow is not installed. It is optional. Install it only after approval."
                )

            df = pd.read_parquet(file_path)

        else:
            raise ValueError(f"Unsupported reader format: '{format_name}'")

        if len(df.columns) == 0:
            warnings.append("Loaded DataFrame has zero columns.")

        return df, warnings

    def execute(
        self,
        file_path: Optional[Union[str, Path]] = None,
        options: Optional[Dict[str, Any]] = None,
        task: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Execute format routing and tabular ingestion.

        Args:
            file_path: Path to target file.
            options: Optional parser options (sheet_name, sep).
            task: Task description or path for dispatcher compatibility.

        Returns:
            Dict[str, Any]: Standard DataMateAgent execution envelope.
        """
        target = file_path or task or kwargs.get("file_path")
        if not target:
            raise ValueError("No file path provided to FormatRouterAgent.")

        file_str = str(target).strip()
        path = Path(file_str)

        if not path.exists():
            raise ValueError(f"File does not exist: {file_str}")
        if not path.is_file():
            raise ValueError(f"Target path is not a regular file: {file_str}")
        if path.stat().st_size == 0:
            raise ValueError(f"File is empty: {file_str}")

        task_id = f"task_{int(time.time() * 1000)}"
        start_time = time.perf_counter()

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=file_str,
        )

        # 1. Format Detection & Disagreement Check
        try:
            format_detected, detection_method = self.detect_format(path)
        except ValueError as ve:
            err_msg = str(ve)
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            log.status = "ERROR"
            log.output = err_msg
            log.latency_ms = latency_ms
            log.evaluation_score = 0.0
            self.history.append(log)

            return {
                "task_id": task_id,
                "agent": self.name,
                "role": self.role,
                "status": "ERROR",
                "output": {
                    "status": "error",
                    "error": err_msg,
                    "message": err_msg,
                    "format_detected": "unknown",
                    "detection_method": "content_mismatch" if "mismatch" in err_msg.lower() else "unrecognized",
                    "rows_loaded": 0,
                    "columns": [],
                    "dataframe": pd.DataFrame(),
                    "warnings": [],
                },
                "latency_ms": round(latency_ms, 2),
                "tools_used": 0,
                "evaluation_score": 0.0,
            }

        # 2. Reading DataFrame & Optional Engine Check
        try:
            df, warnings = self._read_dataframe(path, format_detected, options=options)
            latency_ms = (time.perf_counter() - start_time) * 1000.0

            output_dict = {
                "status": "success",
                "format_detected": format_detected,
                "detection_method": detection_method,
                "rows_loaded": len(df),
                "columns": list(df.columns),
                "dataframe": df,
                "warnings": warnings,
            }

            log.output = f"Successfully loaded {len(df)} rows ({format_detected}) via {detection_method}"
            log.status = "SUCCESS"
            log.latency_ms = latency_ms
            log.evaluation_score = self.evaluate_execution(log)
            self.history.append(log)

            return {
                "task_id": task_id,
                "agent": self.name,
                "role": self.role,
                "status": "SUCCESS",
                "output": output_dict,
                "latency_ms": round(latency_ms, 2),
                "tools_used": len(log.tool_calls),
                "evaluation_score": log.evaluation_score,
            }

        except ImportError as ie:
            err_msg = str(ie)
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            log.status = "ERROR"
            log.output = err_msg
            log.latency_ms = latency_ms
            log.evaluation_score = 0.0
            self.history.append(log)

            return {
                "task_id": task_id,
                "agent": self.name,
                "role": self.role,
                "status": "ERROR",
                "output": {
                    "status": "error",
                    "error": err_msg,
                    "message": err_msg,
                    "format_detected": format_detected,
                    "detection_method": detection_method,
                    "rows_loaded": 0,
                    "columns": [],
                    "dataframe": pd.DataFrame(),
                    "warnings": [],
                },
                "latency_ms": round(latency_ms, 2),
                "tools_used": 0,
                "evaluation_score": 0.0,
            }
