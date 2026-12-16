"""Tests for bounded CSV chunks and resumable ScanPlan execution."""

import hashlib

import pytest

from backend.core.spreadsheet_check import ChunkedTable, ScanPlan


def _write_sample(path):
    path.write_bytes(
        b"region,amount,note\n"
        b"West,10, A \n"
        b"East,20,B\n"
        b"\n"
        b"West,30,C\n"
        b"East,,D\n"
        b"West,40,E\n"
    )


def _plan(path, chunk_size=2):
    return ScanPlan(
        ChunkedTable(path, chunk_size=chunk_size),
        sum_columns=("amount",),
        group_by=("region", "amount"),
    )


def test_chunks_preserve_rows_offsets_and_content_hash(tmp_path):
    source = tmp_path / "data.csv"
    _write_sample(source)
    original = source.read_bytes()
    table = ChunkedTable(source, chunk_size=2)

    chunks = list(table.iter_chunks())
    assert [len(chunk.rows) for chunk in chunks] == [2, 2, 2]
    assert [chunk.first_row for chunk in chunks] == [1, 3, 5]
    assert chunks[-1].next_row == 7
    assert all(
        left.next_offset < right.next_offset
        for left, right in zip(chunks, chunks[1:])
    )
    assert table.fieldnames == ("region", "amount", "note")
    assert table.content_hash == hashlib.sha256(original).hexdigest()
    assert source.read_bytes() == original


def test_scan_plan_exact_aggregates_and_preview_label(tmp_path):
    source = tmp_path / "data.csv"
    _write_sample(source)
    plan = _plan(source)

    preview = plan.scan(max_chunks=1)
    assert preview.mode == "preview"
    assert preview.complete is False
    assert preview.metrics["row_count"] == 2

    result = plan.scan()
    assert result.mode == "exact"
    assert result.complete is True
    assert result.metrics == {
        "row_count": 6,
        "blank_rows": 1,
        "whitespace_cells": 1,
        "missing_values": {"region": 0, "amount": 1, "note": 0},
        "sums": {"amount": "100"},
        "group_totals": {"West": "80", "East": "20"},
    }


def test_resume_produces_the_same_result_as_an_uninterrupted_scan(tmp_path):
    source = tmp_path / "data.csv"
    _write_sample(source)
    checkpoint = tmp_path / "scan.checkpoint.json"
    original = source.read_bytes()

    preview = _plan(source).scan(max_chunks=1, checkpoint_path=checkpoint)
    assert preview.complete is False
    resumed = _plan(source).scan(checkpoint_path=checkpoint, resume=True)
    expected = _plan(source).scan()

    assert resumed.complete is True
    assert resumed.mode == "exact"
    assert resumed.metrics == expected.metrics
    assert source.read_bytes() == original


def test_resume_rejects_changed_source(tmp_path):
    source = tmp_path / "data.csv"
    _write_sample(source)
    checkpoint = tmp_path / "scan.checkpoint.json"
    _plan(source).scan(max_chunks=1, checkpoint_path=checkpoint)
    source.write_text(source.read_text(encoding="utf-8") + "East,50,F\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Source file changed"):
        _plan(source).scan(checkpoint_path=checkpoint, resume=True)


def test_checkpoint_cannot_overwrite_source(tmp_path):
    source = tmp_path / "data.csv"
    _write_sample(source)
    with pytest.raises(ValueError, match="must not overwrite"):
        _plan(source).scan(max_chunks=1, checkpoint_path=source)
