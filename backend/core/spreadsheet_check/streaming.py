"""Bounded-memory CSV chunks and resumable exact/preview scans."""

from __future__ import annotations

import codecs
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

from .detectors import _parse_decimal


@dataclass(frozen=True)
class Chunk:
    rows: Tuple[Tuple[str, ...], ...]
    first_row: int
    next_row: int
    start_offset: int
    next_offset: int
    progress: float


class _HashingReader(io.RawIOBase):
    """Hash bytes while TextIOWrapper reads them; no second file scan."""

    def __init__(self, raw):
        self._raw = raw
        self.digest = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        data = self._raw.read(len(buffer))
        buffer[: len(data)] = data
        if data:
            self.digest.update(data)
        return len(data)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._raw.seek(offset, whence)

    def tell(self) -> int:
        return self._raw.tell()

    def close(self) -> None:
        self._raw.close()
        super().close()


class ChunkedTable:
    """Read CSV rows in bounded chunks with byte-offset checkpoints."""

    def __init__(
        self,
        path: Union[Path, str],
        chunk_size: int = 10_000,
        encoding: str = "utf-8-sig",
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        self.path = Path(path)
        self.chunk_size = chunk_size
        self.encoding = encoding
        self.total_bytes = self.path.stat().st_size
        buffered, _, reader = self._open_csv()
        try:
            try:
                self.fieldnames = tuple(next(reader))
            except StopIteration as exc:
                raise ValueError(f"CSV has no header: {self.path}") from exc
            self.data_offset = buffered.tell()
        finally:
            buffered.close()
        with self.path.open("rb") as raw:
            self._header_bytes = raw.read(self.data_offset)
        self._content_hash: Optional[str] = None

    def _open_csv(self):
        """Open incremental-decoded CSV input with reliable binary offsets."""
        hashing = _HashingReader(self.path.open("rb"))
        buffered = io.BufferedReader(hashing)
        decoder = codecs.getincrementaldecoder(self.encoding)()

        def lines():
            for raw_line in buffered:
                yield decoder.decode(raw_line)

        return buffered, hashing, csv.reader(lines())

    @property
    def content_hash(self) -> Optional[str]:
        """SHA-256 available after a complete scan from the first data row."""
        return self._content_hash

    def iter_chunks(
        self, start_offset: Optional[int] = None, start_row: int = 1
    ) -> Iterator[Chunk]:
        if start_row < 1:
            raise ValueError("start_row must be at least 1")
        offset = self.data_offset if start_offset is None else start_offset
        buffered, hashing, reader = self._open_csv()
        if start_row == 1:
            hashing.digest.update(self._header_bytes)
        buffered.seek(offset)
        complete = False
        try:
            row_number = start_row
            while True:
                start = buffered.tell()
                rows: List[Tuple[str, ...]] = []
                while len(rows) < self.chunk_size:
                    try:
                        rows.append(tuple(next(reader)))
                    except StopIteration:
                        complete = True
                        break
                if not rows:
                    break
                next_row = row_number + len(rows)
                next_offset = buffered.tell()
                yield Chunk(
                    rows=tuple(rows),
                    first_row=row_number,
                    next_row=next_row,
                    start_offset=start,
                    next_offset=next_offset,
                    progress=(next_offset / self.total_bytes if self.total_bytes else 1.0),
                )
                row_number = next_row
        finally:
            if complete and start_row == 1:
                self._content_hash = hashing.digest.hexdigest()
            buffered.close()


@dataclass(frozen=True)
class ScanResult:
    mode: str
    complete: bool
    metrics: Dict[str, object]
    content_hash: Optional[str]
    bytes_processed: int
    total_bytes: int
    checkpoint_path: Optional[str]


class ScanPlan:
    """Compute simple exact metrics and sums without creating a full DataFrame."""

    def __init__(
        self,
        table: ChunkedTable,
        sum_columns: Tuple[str, ...] = (),
        group_by: Optional[Tuple[str, str]] = None,
    ) -> None:
        self.table = table
        self.sum_columns = sum_columns
        self.group_by = group_by
        required = set(sum_columns)
        if group_by:
            required.update(group_by)
        missing = required - set(table.fieldnames)
        if missing:
            raise ValueError(f"Unknown aggregation columns: {sorted(missing)}")

    def _config(self) -> Dict[str, object]:
        return {
            "sum_columns": list(self.sum_columns),
            "group_by": list(self.group_by) if self.group_by else None,
        }

    def _initial_state(self) -> Dict[str, object]:
        return {
            "next_offset": self.table.data_offset,
            "next_row": 1,
            "row_count": 0,
            "blank_rows": 0,
            "whitespace_cells": 0,
            "missing_values": {column: 0 for column in self.table.fieldnames},
            "sums": {column: "0" for column in self.sum_columns},
            "group_totals": {},
            "complete": False,
        }

    def _fingerprint(self) -> Dict[str, object]:
        stat = self.table.path.stat()
        return {
            "path": str(self.table.path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

    def _save_checkpoint(self, path: Path, state: Dict[str, object]) -> None:
        if path.resolve() == self.table.path.resolve():
            raise ValueError("Checkpoint must not overwrite the source CSV")
        payload = {
            "fingerprint": self._fingerprint(),
            "config": self._config(),
            "state": state,
            "content_hash": self.table.content_hash,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _load_checkpoint(self, path: Path) -> Dict[str, object]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["fingerprint"] != self._fingerprint():
            raise ValueError("Source file changed since the checkpoint was written")
        if payload["config"] != self._config():
            raise ValueError("ScanPlan configuration differs from the checkpoint")
        return payload["state"]

    def scan(
        self,
        max_chunks: Optional[int] = None,
        checkpoint_path: Optional[Union[Path, str]] = None,
        resume: bool = False,
    ) -> ScanResult:
        """Run or resume a scan; unfinished results are always labeled preview."""
        if max_chunks is not None and max_chunks < 1:
            raise ValueError("max_chunks must be at least 1")
        checkpoint = Path(checkpoint_path) if checkpoint_path else None
        state = self._load_checkpoint(checkpoint) if resume else self._initial_state()
        if state.get("complete"):
            return self._result(state, checkpoint)
        if resume and checkpoint is None:
            raise ValueError("resume requires checkpoint_path")

        chunks_scanned = 0
        for chunk in self.table.iter_chunks(
            start_offset=state["next_offset"], start_row=state["next_row"]
        ):
            self._consume(chunk.rows, state)
            state["next_offset"] = chunk.next_offset
            state["next_row"] = chunk.next_row
            chunks_scanned += 1
            if checkpoint:
                self._save_checkpoint(checkpoint, state)
            if max_chunks is not None and chunks_scanned >= max_chunks:
                return self._result(state, checkpoint)

        state["complete"] = True
        if checkpoint:
            self._save_checkpoint(checkpoint, state)
        return self._result(state, checkpoint)

    def _consume(self, rows: Tuple[Tuple[str, ...], ...], state: Dict[str, object]) -> None:
        for row in rows:
            state["row_count"] += 1
            blank = not row or all(not value.strip() for value in row)
            if blank:
                state["blank_rows"] += 1
                continue
            for index, column in enumerate(self.table.fieldnames):
                value = row[index] if index < len(row) else ""
                if value != value.strip():
                    state["whitespace_cells"] += 1
                if not value.strip():
                    state["missing_values"][column] += 1
                if column in self.sum_columns:
                    number = _parse_decimal(value)
                    if number is not None:
                        state["sums"][column] = str(Decimal(state["sums"][column]) + number)
            if self.group_by:
                group_column, value_column = self.group_by
                group_index = self.table.fieldnames.index(group_column)
                value_index = self.table.fieldnames.index(value_column)
                group = row[group_index] if group_index < len(row) else ""
                number = _parse_decimal(row[value_index] if value_index < len(row) else "")
                if number is not None:
                    totals = state["group_totals"]
                    totals[group] = str(Decimal(totals.get(group, "0")) + number)

    def _result(self, state: Dict[str, object], checkpoint: Optional[Path]) -> ScanResult:
        complete = bool(state["complete"])
        metrics = {
            key: value
            for key, value in state.items()
            if key not in {"next_offset", "next_row", "complete"}
        }
        return ScanResult(
            mode="exact" if complete else "preview",
            complete=complete,
            metrics=metrics,
            content_hash=self.table.content_hash if complete else None,
            bytes_processed=int(state["next_offset"]),
            total_bytes=self.table.total_bytes,
            checkpoint_path=str(checkpoint) if checkpoint else None,
        )
