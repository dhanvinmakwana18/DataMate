"""
Room 1 (Data Ingestion) - Agent 1.1: CSV Loader Agent
Specialist agent for loading, validating, and standardizing CSV files from local storage.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import csv
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class CSVLoaderAgent(DataMateAgent):
    """
    Room 1: Data Ingestion Specialist for CSV sources.
    Loads local tabular files with automated encoding detection, delimiter sniffing,
    chunked streaming for large files, and execution evaluation.
    """

    def __init__(
        self,
        name: str = "CSVLoaderAgent",
        role: str = "Data Ingestion Specialist",
        room: str = "Room 1 (Ingestion)",
        large_file_threshold_mb: float = 50.0,
    ):
        super().__init__(name=name, role=role, room=room)
        self.large_file_threshold_mb = large_file_threshold_mb

    def detect_encoding(self, file_path: Union[str, Path]) -> str:
        """
        Detect file encoding using chardet if available, with fallback to utf-8 and latin-1.
        """
        path = Path(file_path)
        try:
            import chardet

            with open(path, "rb") as f:
                raw = f.read(65536)
            detected = chardet.detect(raw)
            encoding = detected.get("encoding")
            confidence = detected.get("confidence", 0.0)
            if encoding and confidence >= 0.7:
                return encoding
        except (ImportError, Exception):
            pass

        for enc in ["utf-8", "utf-8-sig", "shift_jis", "cp932", "latin-1"]:
            try:
                with open(path, "r", encoding=enc) as f:
                    f.read(4096)
                return enc
            except (UnicodeDecodeError, Exception):
                continue

        return "utf-8"

    def detect_delimiter(self, file_path: Union[str, Path], encoding: str = "utf-8") -> str:
        """
        Detect CSV delimiter using csv.Sniffer on sample lines, falling back to comma.
        """
        path = Path(file_path)
        sample = ""
        try:
            with open(path, "r", encoding=encoding, errors="replace") as f:
                lines = [f.readline() for _ in range(10)]
                sample = "".join([line for line in lines if line])

            if sample:
                sniffer = csv.Sniffer()
                dialect = sniffer.sniff(sample, delimiters=[",", ";", "\t", "|", ":"])
                if dialect and dialect.delimiter:
                    return dialect.delimiter
        except Exception:
            pass

        return ","

    def is_large_file(self, file_path: Union[str, Path]) -> bool:
        """
        Determine if file size exceeds large_file_threshold_mb (default 50 MB).
        """
        path = Path(file_path)
        file_size_bytes = path.stat().st_size
        threshold_bytes = self.large_file_threshold_mb * 1024 * 1024
        return file_size_bytes > threshold_bytes

    def load_streaming(
        self,
        file_path: Union[str, Path],
        delimiter: str,
        encoding: str,
        chunk_size: int = 10000,
    ) -> Tuple[pd.DataFrame, int]:
        """
        Stream large tabular files in chunks and concatenate into a single DataFrame.
        """
        chunks = []
        total_rows = 0
        for chunk in pd.read_csv(
            file_path,
            delimiter=delimiter,
            encoding=encoding,
            chunksize=chunk_size,
        ):
            total_rows += len(chunk)
            chunks.append(chunk)

        if chunks:
            df = pd.concat(chunks, ignore_index=True)
        else:
            df = pd.DataFrame()
        return df, total_rows

    def execute(
        self,
        file_path: Optional[Union[str, Path]] = None,
        options: Optional[Dict[str, Any]] = None,
        task: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Execute CSV ingestion task.

        Args:
            file_path: Local path to the CSV file.
            options: Optional parser options (e.g., custom encoding, delimiter, chunk_size).
            task: Task description or file path string for dispatch compatibility.

        Returns:
            Dict[str, Any]: Standard DataMateAgent execution envelope with DataFrame in `output`.
        """
        target = file_path or task or kwargs.get("file_path")
        if not target:
            raise ValueError("No file path provided to CSVLoaderAgent.")

        file_str = str(target).strip()

        # Reject remote sources in this step
        for prefix in ("http://", "https://", "s3://", "ftp://"):
            if file_str.lower().startswith(prefix):
                raise NotImplementedError(
                    f"Remote data ingestion for scheme '{prefix.rstrip(':/')}' is out of scope for this step. Local files only."
                )

        path = Path(file_str)
        if not path.exists():
            raise ValueError(f"File not found: {file_str}")
        if not path.is_file():
            raise ValueError(f"Target path is not a regular file: {file_str}")
        if path.stat().st_size == 0:
            raise ValueError(f"File is empty (0 bytes): {file_str}")

        task_id = f"task_{int(time.time() * 1000)}"
        start_time = time.perf_counter()

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=file_str,
        )

        try:
            opts = options or {}
            encoding = opts.get("encoding") or self.detect_encoding(path)
            delimiter = opts.get("delimiter") or self.detect_delimiter(path, encoding=encoding)

            if self.is_large_file(path):
                chunk_size = int(opts.get("chunk_size", 10000))
                df, rows_loaded = self.load_streaming(
                    path, delimiter=delimiter, encoding=encoding, chunk_size=chunk_size
                )
            else:
                df = pd.read_csv(path, delimiter=delimiter, encoding=encoding)
                rows_loaded = len(df)

            latency_ms = (time.perf_counter() - start_time) * 1000.0

            log.output = f"Successfully loaded {rows_loaded} rows from '{path.name}'"
            log.status = "SUCCESS"
            log.latency_ms = latency_ms
            log.evaluation_score = self.evaluate_execution(log)
            self.history.append(log)

            return {
                "task_id": task_id,
                "agent": self.name,
                "role": self.role,
                "status": log.status,
                "output": df,
                "rows_loaded": rows_loaded,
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
