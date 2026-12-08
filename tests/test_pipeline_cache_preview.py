"""Unit tests for the step cache (backend/core/pipeline_cache.py) and
preview sampling (backend/core/preview.py)."""

import numpy as np
import pandas as pd

from backend.core.preview import (
    sample_for_preview,
    preview_message,
    PREVIEW_SAMPLE_SIZE,
)
from backend.core.pipeline_cache import StepCache, dataframe_fingerprint, file_sha256


# ---------- preview sampling ----------

def _df(n):
    rng = np.arange(n)
    return pd.DataFrame({"f1": rng, "target": [i % 3 for i in range(n)]})


def test_preview_passthrough_small_df():
    df = _df(50)
    out, info = sample_for_preview(df, sample_size=10_000)
    assert info is None
    assert len(out) == 50


def test_preview_stratified_when_target_known():
    df = _df(1500)
    out, info = sample_for_preview(df, sample_size=100, target="target", random_state=0)
    assert len(out) == 100
    assert info["method"].startswith("stratified")
    frac_in = (df["target"] == 0).mean()
    frac_out = (out["target"] == 0).mean()
    assert abs(frac_in - frac_out) < 0.05


def test_preview_time_ordered_never_random():
    dates = pd.date_range("2024-01-01", periods=2000, freq="D")
    df = pd.DataFrame({"order_date": dates, "value": np.arange(2000)})
    out, info = sample_for_preview(df, sample_size=100)
    assert info["method"].startswith("time-ordered")
    assert out["value"].is_monotonic_increasing


def test_preview_message_format():
    msg = preview_message({"sampled": 10, "total": 100, "method": "stratified by 'target'", "target": "target"})
    assert msg.startswith("PREVIEW: sampled 10 of 100 rows")


# ---------- step cache ----------

def test_cache_roundtrip_and_key_stability(tmp_path):
    cache = StepCache(root=tmp_path / "steps")

    def step_fn(x):
        return x * 2

    k1 = cache.key("demo", [step_fn], ["a" * 64], {"p": 1})
    k2 = cache.key("demo", [step_fn], ["a" * 64], {"p": 1})
    assert k1 == k2
    assert cache.store(k1, meta={"step": "demo", "score": 7}, json_items={"r.json": {"score": 7}}) is True
    assert cache.load_json(k1, "r.json") == {"score": 7}
    assert cache.exists(k1)


def test_cache_key_changes_with_inputs_and_source(tmp_path):
    cache = StepCache(root=tmp_path / "steps")

    def step_a(x):
        return x * 2

    def step_b(x):
        return x * 3

    base = cache.key("demo", [step_a], ["a" * 64], {})
    assert base != cache.key("demo", [step_a], ["b" * 64], {})
    assert base != cache.key("demo", [step_b], ["a" * 64], {})
    assert base != cache.key("demo", [step_a], ["a" * 64], {"p": 1})


def test_cache_dataframe_roundtrip(tmp_path):
    cache = StepCache(root=tmp_path / "steps")
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    fp = dataframe_fingerprint(df)
    key = cache.key("dfstep", [lambda x: x], [fp], {})
    assert cache.store(key, meta={"step": "dfstep"}, dataframes={"data.parquet": df}) is True
    loaded = cache.load_dataframe(key, "data.parquet")
    pd.testing.assert_frame_equal(df, loaded)
    assert dataframe_fingerprint(df) == fp == dataframe_fingerprint(loaded)


def test_file_sha256_stable(tmp_path):
    f = tmp_path / "f.bin"
    f.write_bytes(b"abc" * 1000)
    assert file_sha256(f) == file_sha256(f)
    assert len(file_sha256(f)) == 64
