"""
Room 2 (Data Processing) - Agent 2.5 (Agent 10): Chunking Agent
Specialist agent for tabular batching, stream bridging, and memory management:
- Splits massive DataFrames (500k+ rows) into manageable row batches
- Automatically calculates optimal batch sizes based on memory headroom
- Provides both in-memory list chunking and memory-efficient streaming generators
- Bridges Room 1 Streaming Ingestion (Agent 4) with Room 2 Processing Agents (Agents 6-9)
- Recombines processed batch partitions with schema integrity

Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import math
import time
from typing import Any, Dict, Generator, Iterator, List, Optional, Union
import numpy as np
import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class ChunkingAgent(DataMateAgent):
    """
    Room 2: Tabular Batch & Stream Chunker (Agent 2.5 / Agent 10 in Master Plan).
    Partitions large DataFrames to prevent out-of-memory errors during processing.
    """

    def __init__(
        self,
        name: str = "ChunkingAgent",
        role: str = "Tabular Batch & Stream Chunker",
        room: str = "Room 2 (Processing)",
        default_batch_size: int = 50000,
        max_batch_mb: float = 50.0,
    ):
        super().__init__(name=name, role=role, room=room)
        self.default_batch_size = default_batch_size
        self.max_batch_mb = max_batch_mb

    def calculate_optimal_batch_size(
        self,
        df: pd.DataFrame,
        target_mb: Optional[float] = None,
    ) -> int:
        """
        Estimate the memory footprint per row and compute optimal batch size to fit within target MB.
        """
        target = target_mb or self.max_batch_mb
        total_rows = len(df)
        if total_rows == 0:
            return self.default_batch_size

        try:
            # Sample up to 1000 rows for memory calculation
            sample_size = min(total_rows, 1000)
            sample_df = df.iloc[:sample_size]
            sample_bytes = sample_df.memory_usage(index=True, deep=True).sum()
            bytes_per_row = max(sample_bytes / sample_size, 1.0)

            target_bytes = target * 1024 * 1024
            optimal_rows = int(target_bytes / bytes_per_row)
            # Bound between 100 and 500,000 rows
            return max(100, min(optimal_rows, 500000))
        except Exception:
            return self.default_batch_size

    def chunk_dataframe(
        self,
        df: pd.DataFrame,
        batch_size: Optional[int] = None,
        max_batch_mb: Optional[float] = None,
    ) -> List[pd.DataFrame]:
        """
        Partition a DataFrame into a list of row chunks.
        """
        if df.empty:
            return []

        effective_batch_size = (
            batch_size
            if batch_size is not None
            else self.calculate_optimal_batch_size(df, target_mb=max_batch_mb)
        )

        total_rows = len(df)
        chunks: List[pd.DataFrame] = []
        for start_idx in range(0, total_rows, effective_batch_size):
            end_idx = min(start_idx + effective_batch_size, total_rows)
            chunk = df.iloc[start_idx:end_idx].copy().reset_index(drop=True)
            chunks.append(chunk)

        return chunks

    def iter_chunks(
        self,
        df: pd.DataFrame,
        batch_size: Optional[int] = None,
        max_batch_mb: Optional[float] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """
        Yield row chunks sequentially to conserve memory for large datasets.
        """
        if df.empty:
            return

        effective_batch_size = (
            batch_size
            if batch_size is not None
            else self.calculate_optimal_batch_size(df, target_mb=max_batch_mb)
        )

        total_rows = len(df)
        for start_idx in range(0, total_rows, effective_batch_size):
            end_idx = min(start_idx + effective_batch_size, total_rows)
            yield df.iloc[start_idx:end_idx].copy().reset_index(drop=True)

    def merge_chunks(self, chunks: List[pd.DataFrame]) -> pd.DataFrame:
        """
        Recombine processed chunk partitions into a single unified DataFrame.
        """
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        batch_size: Optional[int] = None,
        max_batch_mb: Optional[float] = None,
        task: str = "Partition DataFrame into scalable processing batches",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute batch partitioning with NeMo envelope logging.
        """
        target_df = df if df is not None else kwargs.get("data")
        if target_df is None:
            raise ValueError("No DataFrame supplied to ChunkingAgent for chunking.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        total_rows = len(target_df)
        effective_batch_size = (
            batch_size
            if batch_size is not None
            else self.calculate_optimal_batch_size(target_df, target_mb=max_batch_mb)
        )

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Chunk DataFrame with {total_rows} rows into batches of {effective_batch_size}",
        )

        chunks = self.chunk_dataframe(target_df, batch_size=effective_batch_size, max_batch_mb=max_batch_mb)
        batch_count = len(chunks)

        # Estimate memory usage
        try:
            mem_mb = target_df.memory_usage(index=True, deep=True).sum() / (1024 * 1024)
        except Exception:
            mem_mb = 0.0

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = f"Partitioned {total_rows} rows into {batch_count} chunk(s) (approx. {mem_mb:.2f} MB total)"
        log.latency_ms = latency_ms
        log.evaluation_score = 1.0
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": {
                "chunks": chunks,
                "batch_count": batch_count,
                "batch_size": effective_batch_size,
                "total_rows": total_rows,
                "total_memory_mb": round(mem_mb, 2),
            },
            "batch_count": batch_count,
            "batch_size": effective_batch_size,
            "total_rows": total_rows,
            "latency_ms": round(latency_ms, 2),
            "tools_used": ["PandasBatchSlicer", "MemoryFootprintEstimator"],
            "evaluation_score": 1.0,
        }
