"""
Room 1 (Data Ingestion) - Agent 1.4: Streaming Ingestion Agent
Specialist agent for streaming large tabular datasets in memory-bounded chunks,
tracking in-memory checkpointing, row counters, and progress percentages.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class StreamingIngestionAgent(DataMateAgent):
    """
    Room 1: Streaming Ingestion Specialist.
    Streams large CSV files in manageable chunks without blowing memory,
    maintains in-memory checkpoints, and concatenates results into a unified DataFrame.
    """

    def __init__(
        self,
        name: str = "StreamingIngestionAgent",
        role: str = "Streaming Ingestion Specialist",
        room: str = "Room 1 (Ingestion)",
        default_chunk_size: int = 10000,
    ):
        super().__init__(name=name, role=role, room=room)
        self.default_chunk_size = default_chunk_size

    def count_total_rows(self, file_path: Union[str, Path]) -> int:
        """
        Count total data lines (excluding header) by streaming line count,
        without loading the full tabular structure into memory.
        """
        path = Path(file_path)
        total_lines = 0
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for _ in f:
                total_lines += 1
        return max(0, total_lines - 1)

    def execute(
        self,
        file_path: Optional[Union[str, Path]] = None,
        chunk_size: Optional[int] = None,
        task: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Execute streaming CSV ingestion task.

        Args:
            file_path: Local path to the CSV file.
            chunk_size: Number of rows per chunk (must be a positive integer).
            task: Task description or file path string for dispatcher compatibility.

        Returns:
            Dict[str, Any]: Standard DataMateAgent execution envelope with DataFrame in `output`.
        """
        target = file_path or task or kwargs.get("file_path")
        if not target:
            raise ValueError("No file path provided to StreamingIngestionAgent.")

        file_str = str(target).strip()
        path = Path(file_str)

        # Validate file existence and non-empty status
        if not path.exists():
            raise ValueError(f"File not found: {file_str}")
        if not path.is_file():
            raise ValueError(f"Target path is not a regular file: {file_str}")
        if path.stat().st_size == 0:
            raise ValueError(f"File is empty: {file_str}")

        # Validate chunk_size
        actual_chunk_size = self.default_chunk_size if chunk_size is None else chunk_size
        if (
            isinstance(actual_chunk_size, bool)
            or not isinstance(actual_chunk_size, int)
            or actual_chunk_size <= 0
        ):
            raise ValueError(
                f"chunk_size must be a positive integer, got: {actual_chunk_size}"
            )

        task_id = f"task_{int(time.time() * 1000)}"
        start_time = time.perf_counter()

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Streaming: {file_str} | Chunk Size: {actual_chunk_size}",
        )

        try:
            total_expected_rows = self.count_total_rows(path)

            chunks = []
            rows_processed = 0
            chunks_processed = 0
            last_checkpoint_row = 0
            progress_pct = 0.0

            for chunk in pd.read_csv(path, chunksize=actual_chunk_size):
                chunk_len = len(chunk)
                rows_processed += chunk_len
                chunks_processed += 1
                last_checkpoint_row = rows_processed

                if total_expected_rows > 0:
                    progress_pct = round(
                        min(100.0, (rows_processed / total_expected_rows) * 100.0), 2
                    )
                else:
                    progress_pct = 100.0

                chunks.append(chunk)

            if chunks:
                df_out = pd.concat(chunks, ignore_index=True)
            else:
                df_out = pd.DataFrame()

            latency_ms = (time.perf_counter() - start_time) * 1000.0

            log.output = (
                f"Streamed {rows_processed} rows in {chunks_processed} chunks "
                f"({progress_pct}% complete, last checkpoint row: {last_checkpoint_row})"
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
                "output": df_out,
                "rows_processed": rows_processed,
                "chunks_processed": chunks_processed,
                "last_checkpoint_row": last_checkpoint_row,
                "progress_pct": progress_pct,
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
