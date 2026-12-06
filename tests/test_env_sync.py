"""Unit tests for the zero-leak `.env.txt` loader."""

from __future__ import annotations

import os
from pathlib import Path

from backend.core.env_sync import _parse_env_file, get_active_nvidia_key, sync_env_files_silently


def test_parse_env_file_supports_key_value_and_bare_tokens(tmp_path: Path):
    env_path = tmp_path / ".env.txt"
    env_path.write_text(
        "# comment line\nNVIDIA_API_KEY=nvapi-abc123456789\nhf_token456789\n",
        encoding="utf-8",
    )
    parsed = _parse_env_file(env_path)
    assert parsed["NVIDIA_API_KEY"] == "nvapi-abc123456789"
    assert parsed["HUGGINGFACE_API_KEY"] == "hf_token456789"


def test_sync_env_files_loads_only_from_env_txt_without_creating_env(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    env_txt = tmp_path / ".env.txt"
    original_content = "LLM_PROVIDER=nvidia\nNVIDIA_API_KEY=nvapi-active-key-123\n"
    env_txt.write_text(original_content, encoding="utf-8")

    synced_keys = sync_env_files_silently(project_roots=[tmp_path])
    assert "NVIDIA_API_KEY" in synced_keys
    assert "LLM_PROVIDER" in synced_keys
    assert os.environ["NVIDIA_API_KEY"] == "nvapi-active-key-123"
    assert os.environ["LLM_PROVIDER"] == "nvidia"
    assert not (tmp_path / ".env").exists()
    assert env_txt.read_text(encoding="utf-8") == original_content


def test_get_active_nvidia_key_prefers_env_txt_over_stale_env(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    (tmp_path / ".env").write_text("NVIDIA_API_KEY=nvapi-stale-key-999\n", encoding="utf-8")
    (tmp_path / ".env.txt").write_text("NVIDIA_API_KEY=nvapi-main-key-456\n", encoding="utf-8")

    assert get_active_nvidia_key(project_roots=[tmp_path]) == "nvapi-main-key-456"
