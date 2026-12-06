"""Zero-leak environment & API key loader.

Loads API keys strictly from the DataMate project root `.env.txt` file into
`os.environ` without duplicating keys into `.env` or external directories, and
without logging or exposing secret values.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List


_PROJECT_ROOT = Path(__file__).resolve().parents[2]


_PLACEHOLDER_VALUES = {
    "",
    "your_api_key_here",
    "your-api-key-here",
    "nvapi-xxx",
    "changeme",
    "none",
    "null",
    "dummy",
}

_NVIDIA_KEY_NAMES = {
    "NVIDIA_API_KEY",
    "NGC_API_KEY",
    "NEMOTRON_API_KEY",
    "API_KEY",
    "NVIDIA_KEY",
}


def _clean_secret_value(raw_val: str) -> str:
    """Clean quotes, whitespace, inline comments, and accidental prefixes."""
    val = raw_val.strip().strip('"').strip("'").strip()
    if val.lower().startswith("bearer "):
        val = val[7:].strip()
    for prefix in ("NVIDIA_API_KEY=", "API_KEY=", "NGC_API_KEY="):
        if val.startswith(prefix):
            val = val[len(prefix):].strip().strip('"').strip("'")
    if " #" in val:
        val = val.split(" #", 1)[0].strip().strip('"').strip("'")
    return val


def _extract_nvidia_tokens_from_text(text: str) -> List[str]:
    """Find all `nvapi-...` tokens in text without logging values."""
    tokens: List[str] = []
    for match in re.finditer(r"(nvapi-[A-Za-z0-9_\-]+)", text):
        tok = match.group(1).strip()
        if tok.lower() not in _PLACEHOLDER_VALUES and len(tok) > 10 and tok not in tokens:
            tokens.append(tok)
    return tokens


def _parse_env_file(fpath: Path) -> Dict[str, str]:
    """Parse KEY=VALUE pairs from a file without logging secrets."""
    if not fpath.exists():
        return {}
    parsed: Dict[str, str] = {}
    try:
        lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return {}

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, val = line.split("=", 1)
            key = key.strip()
            val = _clean_secret_value(val)
            if key and val and val.lower() not in _PLACEHOLDER_VALUES:
                if key.upper() in _NVIDIA_KEY_NAMES or val.startswith("nvapi-"):
                    parsed["NVIDIA_API_KEY"] = val
                else:
                    parsed[key] = val
        else:
            token = _clean_secret_value(line)
            if token.startswith("nvapi-") and token.lower() not in _PLACEHOLDER_VALUES:
                parsed["NVIDIA_API_KEY"] = token
            elif token.startswith("hf_"):
                parsed["HUGGINGFACE_API_KEY"] = token
            elif token.startswith("sk-ant-"):
                parsed["ANTHROPIC_API_KEY"] = token
            elif token.startswith("sk-"):
                parsed["OPENAI_API_KEY"] = token
    return parsed


def get_active_nvidia_key(project_roots: List[Path] | None = None) -> str:
    """Return the active NVIDIA API key strictly from `.env.txt` (then process env)."""
    if project_roots is None:
        project_roots = [_PROJECT_ROOT]

    for root in project_roots:
        env_txt = root / ".env.txt"
        if env_txt.exists():
            parsed = _parse_env_file(env_txt)
            if "NVIDIA_API_KEY" in parsed:
                return parsed["NVIDIA_API_KEY"]

    env_val = _clean_secret_value(os.environ.get("NVIDIA_API_KEY", ""))
    if env_val and env_val.lower() not in _PLACEHOLDER_VALUES:
        return env_val

    return ""


def get_all_candidate_nvidia_keys(project_roots: List[Path] | None = None) -> List[str]:
    """Return candidate NVIDIA keys with `.env.txt` prioritized at index 0."""
    primary_key = get_active_nvidia_key(project_roots)
    if primary_key:
        return [primary_key]
    return []


def persist_working_nvidia_key(working_key: str, project_roots: List[Path] | None = None) -> None:
    """Persist a working NVIDIA key into process env and the primary `.env.txt`."""
    cleaned = _clean_secret_value(working_key)
    if not cleaned:
        return
    os.environ["NVIDIA_API_KEY"] = cleaned

    if project_roots is None:
        project_roots = [_PROJECT_ROOT]

    for root in project_roots:
        if not root.exists():
            continue
        _write_env_file(root / ".env.txt", {"NVIDIA_API_KEY": cleaned})


def _write_env_file(target_path: Path, merged_vars: Dict[str, str]) -> None:
    """Write/update key-values in .env preserving other variables."""
    existing_lines: List[str] = []
    if target_path.exists():
        try:
            existing_lines = target_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            existing_lines = []

    updated_keys = set()
    output_lines: List[str] = []

    for raw_line in existing_lines:
        stripped = raw_line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in merged_vars:
                if key not in updated_keys:
                    output_lines.append(f"{key}={merged_vars[key]}")
                    updated_keys.add(key)
                continue
            if key.upper() in _NVIDIA_KEY_NAMES and "NVIDIA_API_KEY" in merged_vars:
                if "NVIDIA_API_KEY" not in updated_keys:
                    output_lines.append(f"NVIDIA_API_KEY={merged_vars['NVIDIA_API_KEY']}")
                    updated_keys.add("NVIDIA_API_KEY")
                continue
        elif stripped.startswith("nvapi-") and "NVIDIA_API_KEY" in merged_vars:
            if "NVIDIA_API_KEY" not in updated_keys:
                output_lines.append(f"NVIDIA_API_KEY={merged_vars['NVIDIA_API_KEY']}")
                updated_keys.add("NVIDIA_API_KEY")
            continue
        output_lines.append(raw_line)

    for key, val in merged_vars.items():
        if key not in updated_keys:
            output_lines.append(f"{key}={val}")

    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
    except OSError:
        pass


def sync_env_files_silently(project_roots: List[Path] | None = None) -> List[str]:
    """Load environment variables strictly from `.env.txt` into `os.environ` without modifying files."""
    if project_roots is None:
        project_roots = [_PROJECT_ROOT]

    merged_vars: Dict[str, str] = {}
    for root in project_roots:
        env_txt_path = root / ".env.txt"
        if env_txt_path.exists():
            merged_vars.update(_parse_env_file(env_txt_path))

    for key, val in merged_vars.items():
        os.environ[key] = val

    return sorted(merged_vars.keys())
