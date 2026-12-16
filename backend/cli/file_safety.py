"""Shared workspace-file safety checks for CLI file readers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union


MAX_WORKSPACE_FILE_BYTES = 50 * 1024 * 1024
_KEY_SUFFIXES = {".key", ".pem", ".p12", ".pfx", ".jks", ".keystore", ".kdbx"}
_KEY_FILENAMES = {
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    "credentials", "credentials.json", "secrets.json", "tokens.json",
    ".local_github_tokens_vault",
}


class FileSafetyError(ValueError):
    """Raised when a path fails a workspace safety rule."""


def _sensitive_path(relative: Path) -> bool:
    for part in relative.parts:
        lowered = part.casefold()
        if lowered == ".env" or lowered.startswith(".env."):
            return True
    name = relative.name.casefold()
    return name in _KEY_FILENAMES or relative.suffix.casefold() in _KEY_SUFFIXES


def validate_workspace_file(
    file_path: Union[Path, str],
    workspace: Optional[Union[Path, str]] = None,
    max_bytes: int = MAX_WORKSPACE_FILE_BYTES,
) -> Path:
    """Return a verified regular file inside workspace, or raise FileSafetyError."""
    root = Path(workspace or Path.cwd()).resolve()
    raw = Path(file_path)
    candidate = raw if raw.is_absolute() else root / raw
    candidate = Path(os.path.abspath(candidate))
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise FileSafetyError("File must be inside the workspace") from exc
    if _sensitive_path(relative):
        raise FileSafetyError("Environment and key files are refused")

    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise FileSafetyError("Symbolic links are refused")
    if not candidate.exists():
        raise FileSafetyError(f"File does not exist: {file_path}")
    if not candidate.is_file():
        raise FileSafetyError(f"Not a regular file: {file_path}")
    size = candidate.stat().st_size
    if size > max_bytes:
        raise FileSafetyError(f"File exceeds the {max_bytes}-byte size limit")

    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise FileSafetyError("File must be inside the workspace") from exc
    return resolved
