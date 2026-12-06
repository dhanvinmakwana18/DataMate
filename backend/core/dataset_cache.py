"""Persistent Dataset Cache & Separate Task Workspace Manager.

Provides source-normalized dataset lookup, atomic download/extraction tracking,
manifest reconstruction, corruption recovery, registration of pre-existing local
datasets (e.g. C:\\Users\\TONY\\temp_nasa\\CMaps), and strict separation between
persistent dataset storage and ephemeral task workspaces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import zipfile


class DatasetState(str, Enum):
    COMPLETE_AND_VALID = "COMPLETE_AND_VALID"
    PARTIALLY_DOWNLOADED = "PARTIALLY_DOWNLOADED"
    DOWNLOADED_NOT_EXTRACTED = "DOWNLOADED_NOT_EXTRACTED"
    MANIFEST_MISSING = "MANIFEST_MISSING"
    CORRUPTED = "CORRUPTED"
    NOT_PRESENT = "NOT_PRESENT"


@dataclass
class NormalizedDatasetRef:
    source: str
    dataset_id: str
    dataset_name: str
    aliases: List[str] = field(default_factory=list)


@dataclass
class DatasetLookupResult:
    ref: NormalizedDatasetRef
    state: DatasetState
    cache_dir: Path
    manifest_path: Path
    local_path: Path
    manifest: Optional[Dict[str, Any]] = None
    archive_path: Optional[Path] = None
    partial_path: Optional[Path] = None
    issues: List[str] = field(default_factory=list)
    download_required: bool = False
    reused: bool = False


DEFAULT_KNOWN_ALIASES: List[Tuple[Tuple[str, ...], NormalizedDatasetRef]] = [
    (
        (
            "behrad3d/nasa-cmaps",
            "nasa-cmaps",
            "nasa cmapss",
            "nasa_cmapss",
            "cmapss",
            "cmaps",
            "turbofan engine degradation",
            "fd001",
            "fd002",
            "fd003",
            "fd004",
        ),
        NormalizedDatasetRef(
            source="kaggle",
            dataset_id="behrad3d/nasa-cmaps",
            dataset_name="NASA CMAPSS",
            aliases=[
                "behrad3d/nasa-cmaps",
                "nasa cmapss",
                "nasa-cmaps",
                "cmapss",
                "cmaps",
                "turbofan engine degradation",
                "fd001",
                "fd002",
                "fd003",
                "fd004",
            ],
        ),
    ),
]

DEFAULT_KNOWN_LOCAL_PATHS: Dict[str, List[Path]] = {
    "kaggle:behrad3d/nasa-cmaps": [Path(r"C:\Users\TONY\temp_nasa\CMaps")],
}


def default_cache_root() -> Path:
    """Returns persistent dataset cache root (%LOCALAPPDATA%\\DataMate\\datasets on Windows)."""
    override = os.environ.get("DATAMATE_CACHE_DIR")
    if override:
        return Path(override).resolve()
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        return (base / "DataMate" / "datasets").resolve()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return (base / "DataMate" / "datasets").resolve()


def default_workspace_root(cache_root: Optional[Path] = None) -> Path:
    """Returns task workspace root, strictly separate from the persistent dataset cache."""
    override = os.environ.get("DATAMATE_WORKSPACE_DIR")
    if override:
        return Path(override).resolve()
    c_root = cache_root or default_cache_root()
    return (c_root.parent / "workspaces").resolve()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_dataset_parts(dataset_id: str) -> List[str]:
    clean = dataset_id.strip().strip("/\\")
    parts = [re.sub(r"[^A-Za-z0-9._\-]", "_", p) for p in clean.split("/") if p]
    return parts or ["unknown_dataset"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_files_metadata(root: Path, compute_hashes: bool = False) -> Tuple[List[Dict[str, Any]], int]:
    """Inspects files under `root` (skipping manifest & temp part files)."""
    files: List[Dict[str, Any]] = []
    total_size = 0
    if not root.exists():
        return files, 0

    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        if item.name in ("dataset_manifest.json", "registry_index.json"):
            continue
        if item.suffix in (".part", ".tmp"):
            continue
        size = item.stat().st_size
        total_size += size
        rel = str(item.relative_to(root)).replace("\\", "/")
        entry: Dict[str, Any] = {
            "name": item.name,
            "relative_path": rel,
            "path": str(item.resolve()),
            "size_bytes": size,
        }
        if compute_hashes:
            entry["sha256"] = _sha256_file(item)
        files.append(entry)
    return files, total_size


def _is_valid_zip(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            return len(names) > 0 and zf.testzip() is None
    except Exception:
        return False


def default_kaggle_downloader(dataset_id: str, dest_dir: Path, env_info: Any = None) -> Path:
    """Downloads a Kaggle dataset archive or directory cleanly using Kaggle CLI or kagglehub."""
    import subprocess
    import sys

    dest_dir.mkdir(parents=True, exist_ok=True)
    part_path = dest_dir / f"{dataset_id.split('/')[-1]}.zip.part"

    kaggle_exe = getattr(env_info, "kaggle_cli_path", None) if env_info else shutil.which("kaggle")
    if kaggle_exe:
        cmd = [kaggle_exe, "datasets", "download", "-d", dataset_id, "-p", str(dest_dir)]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode == 0:
            zips = sorted(dest_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
            if zips:
                return zips[0]

    # Fallback to Python kagglehub (cross-platform)
    try:
        import kagglehub  # type: ignore

        downloaded_path = Path(kagglehub.dataset_download(dataset_id))
        if downloaded_path.is_dir():
            # Pack or copy safely into dest_dir without leaving partial artifacts
            target_dir = dest_dir / "files"
            target_dir.mkdir(parents=True, exist_ok=True)
            for item in downloaded_path.rglob("*"):
                if item.is_file():
                    rel = item.relative_to(downloaded_path)
                    out_file = target_dir / rel
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, out_file)
            return target_dir
        if downloaded_path.is_file():
            final_zip = dest_dir / downloaded_path.name
            shutil.copy2(downloaded_path, part_path)
            part_path.replace(final_zip)
            return final_zip
    except Exception as exc:
        raise RuntimeError(f"Failed to download Kaggle dataset '{dataset_id}': {exc}") from exc

    raise RuntimeError(
        f"Failed to download Kaggle dataset '{dataset_id}' using {kaggle_exe or sys.executable}."
    )


class PersistentDatasetCache:
    """Manages normalized persistent dataset caching, manifests, recovery, and workspaces."""

    def __init__(
        self,
        cache_root: Optional[Path] = None,
        workspace_root: Optional[Path] = None,
        known_local_paths: Optional[Dict[str, List[Path]]] = None,
        downloader: Optional[Callable[[str, Path, Any], Path]] = None,
    ):
        self.cache_root = (Path(cache_root) if cache_root else default_cache_root()).resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.workspace_root = (
            Path(workspace_root) if workspace_root else default_workspace_root(self.cache_root)
        ).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_root / "registry_index.json"
        self.known_local_paths = (
            known_local_paths if known_local_paths is not None else dict(DEFAULT_KNOWN_LOCAL_PATHS)
        )
        self.downloader = downloader or default_kaggle_downloader

    def _load_index(self) -> Dict[str, Any]:
        if not self.index_path.is_file():
            return {"datasets": {}}
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return {"datasets": {}}

    def _save_index(self, index_data: Dict[str, Any]) -> None:
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    def _update_index(self, manifest: Dict[str, Any]) -> None:
        idx = self._load_index()
        key = f"{manifest['source']}:{manifest['dataset_id']}"
        idx.setdefault("datasets", {})[key] = {
            "source": manifest["source"],
            "dataset_id": manifest["dataset_id"],
            "dataset_name": manifest.get("dataset_name", manifest["dataset_id"]),
            "aliases": manifest.get("aliases", []),
            "local_path": manifest["local_path"],
            "manifest_path": str((self.get_cache_dir(manifest["source"], manifest["dataset_id"]) / "dataset_manifest.json").resolve()),
        }
        idx["active_dataset"] = key
        self._save_index(idx)

    def normalize_reference(
        self,
        query_or_id: str,
        source_hint: Optional[str] = None,
    ) -> NormalizedDatasetRef:
        """Normalizes natural-language descriptions, URLs, CLI commands, and slugs to a canonical ref."""
        raw = (query_or_id or "").strip()
        lowered = raw.lower()

        # 1. Exact Kaggle URL or owner/dataset pattern inside text
        url_match = re.search(r"kaggle\.com/datasets/([A-Za-z0-9_\-]+/[A-Za-z0-9._\-]+)", raw, re.IGNORECASE)
        if url_match:
            slug = url_match.group(1).strip("/.")
            return self._enrich_known_ref("kaggle", slug)

        # Prefixed form: kaggle:owner/dataset
        prefix_match = re.search(r"\b(kaggle|github|local|url):([A-Za-z0-9_\-]+/[A-Za-z0-9._\-]+)", raw, re.IGNORECASE)
        if prefix_match:
            src = prefix_match.group(1).lower()
            slug = prefix_match.group(2).strip("/.")
            return self._enrich_known_ref(src, slug)

        # Direct owner/dataset slug anywhere in text (skip Windows paths / URLs handled above)
        slug_match = re.search(r"(?<![A-Za-z0-9:/\\])([A-Za-z0-9][A-Za-z0-9_\-]*/[A-Za-z0-9][A-Za-z0-9._\-]*)", raw)
        if slug_match:
            slug = slug_match.group(1).strip(".")
            # Ignore obvious filenames/extensions unless valid Kaggle slug
            if "/" in slug and not slug.lower().startswith(("http/", "https/", "file/")):
                return self._enrich_known_ref(source_hint or "kaggle", slug)

        # 2. Match against built-in canonical dataset aliases (e.g. NASA CMAPSS)
        for tokens, ref in DEFAULT_KNOWN_ALIASES:
            if any(tok in lowered for tok in tokens):
                return NormalizedDatasetRef(
                    source=ref.source,
                    dataset_id=ref.dataset_id,
                    dataset_name=ref.dataset_name,
                    aliases=list(ref.aliases),
                )

        # 3. Match against persisted registry_index.json aliases/names (verified entries only)
        idx = self._load_index()
        for entry in idx.get("datasets", {}).values():
            mp = entry.get("manifest_path")
            if mp and not Path(mp).is_file():
                continue
            lp = entry.get("local_path")
            if lp and not Path(lp).exists():
                continue
            candidates = [
                entry.get("dataset_id", ""),
                entry.get("dataset_name", ""),
                *entry.get("aliases", []),
            ]
            for alias in candidates:
                if alias and alias.lower() in lowered:
                    return NormalizedDatasetRef(
                        source=entry["source"],
                        dataset_id=entry["dataset_id"],
                        dataset_name=entry.get("dataset_name", entry["dataset_id"]),
                        aliases=list(dict.fromkeys(candidates)),
                    )

        # 3b. Bare follow-up query referencing active verified cached dataset
        is_followup = any(
            kw in lowered
            for kw in (
                "correlation",
                "descriptive",
                "statistic",
                "list existing",
                "dataset files",
                "existing files",
                "inspect sensor",
                "sensor distribution",
            )
        )
        has_new_target = any(kw in lowered for kw in ("download", "fetch", "get ", "kaggle", "github", "http"))
        if is_followup and not has_new_target:
            datasets_map = idx.get("datasets", {})
            active_key = idx.get("active_dataset")
            active_entry = datasets_map.get(active_key) if active_key else None
            if active_entry is None and len(datasets_map) == 1:
                active_entry = next(iter(datasets_map.values()))
            if active_entry:
                mp = active_entry.get("manifest_path")
                lp = active_entry.get("local_path")
                if (not mp or Path(mp).is_file()) and (not lp or Path(lp).exists()):
                    return NormalizedDatasetRef(
                        source=active_entry["source"],
                        dataset_id=active_entry["dataset_id"],
                        dataset_name=active_entry.get("dataset_name", active_entry["dataset_id"]),
                        aliases=list(dict.fromkeys(active_entry.get("aliases", []))),
                    )

        # 4. Fallback normalized slug
        clean_id = re.sub(r"[^A-Za-z0-9._\-/]+", "-", lowered).strip("-") or "dataset"
        return NormalizedDatasetRef(
            source=(source_hint or "kaggle").lower(),
            dataset_id=clean_id,
            dataset_name=raw or clean_id,
            aliases=[raw] if raw else [],
        )

    def _enrich_known_ref(self, source: str, dataset_id: str) -> NormalizedDatasetRef:
        key_lower = dataset_id.lower()
        for tokens, ref in DEFAULT_KNOWN_ALIASES:
            if ref.source == source and ref.dataset_id.lower() == key_lower:
                return NormalizedDatasetRef(
                    source=ref.source,
                    dataset_id=ref.dataset_id,
                    dataset_name=ref.dataset_name,
                    aliases=list(ref.aliases),
                )
        return NormalizedDatasetRef(
            source=source.lower(),
            dataset_id=dataset_id,
            dataset_name=dataset_id.split("/")[-1],
            aliases=[dataset_id],
        )

    def get_cache_dir(self, source: str, dataset_id: str) -> Path:
        parts = _safe_dataset_parts(dataset_id)
        return (self.cache_root / source.lower() / Path(*parts)).resolve()

    def build_manifest(
        self,
        ref: NormalizedDatasetRef,
        local_path: Path,
        download_status: str = "complete",
        extraction_status: str = "complete",
        archive_path: Optional[Path] = None,
        downloaded_at: Optional[str] = None,
        compute_hashes: bool = False,
    ) -> Dict[str, Any]:
        files, total_bytes = _collect_files_metadata(local_path, compute_hashes=compute_hashes)
        integrity_ok = (
            download_status == "complete"
            and extraction_status == "complete"
            and local_path.exists()
            and len(files) > 0
            and total_bytes > 0
        )
        manifest: Dict[str, Any] = {
            "source": ref.source,
            "dataset_id": ref.dataset_id,
            "dataset_name": ref.dataset_name,
            "downloaded_at": downloaded_at or _utc_now_iso(),
            "download_status": download_status,
            "extraction_status": extraction_status,
            "local_path": str(local_path.resolve()),
            "files": files,
            "file_count": len(files),
            "total_size_bytes": total_bytes,
            "integrity_verified": integrity_ok,
            "aliases": list(dict.fromkeys([ref.dataset_id, ref.dataset_name, *ref.aliases])),
            "archive_path": str(archive_path.resolve()) if archive_path else None,
        }
        return manifest

    def write_manifest(self, cache_dir: Path, manifest: Dict[str, Any]) -> Path:
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = cache_dir / "dataset_manifest.json"
        tmp = cache_dir / "dataset_manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(manifest_path)
        if manifest.get("integrity_verified") is True and manifest.get("download_status") == "complete":
            self._update_index(manifest)
        return manifest_path

    def register_existing_dataset(
        self,
        source: str,
        dataset_id: str,
        existing_dir: Path,
        dataset_name: Optional[str] = None,
        aliases: Optional[List[str]] = None,
    ) -> DatasetLookupResult:
        """Registers an already-extracted local directory in persistent cache without moving/copying."""
        resolved_dir = Path(existing_dir).resolve()
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"Existing dataset directory does not exist: {existing_dir}")

        ref = self._enrich_known_ref(source, dataset_id)
        if dataset_name:
            ref.dataset_name = dataset_name
        if aliases:
            ref.aliases = list(dict.fromkeys([*ref.aliases, *aliases]))

        files, total_bytes = _collect_files_metadata(resolved_dir)
        if not files or total_bytes <= 0:
            raise ValueError(f"Existing dataset directory has no valid files: {resolved_dir}")

        cache_dir = self.get_cache_dir(ref.source, ref.dataset_id)
        manifest = self.build_manifest(
            ref=ref,
            local_path=resolved_dir,
            download_status="complete",
            extraction_status="complete",
        )
        manifest_path = self.write_manifest(cache_dir, manifest)
        return DatasetLookupResult(
            ref=ref,
            state=DatasetState.COMPLETE_AND_VALID,
            cache_dir=cache_dir,
            manifest_path=manifest_path,
            local_path=resolved_dir,
            manifest=manifest,
            download_required=False,
            reused=True,
        )

    def _check_known_local_recovery(self, ref: NormalizedDatasetRef) -> Optional[Path]:
        key = f"{ref.source}:{ref.dataset_id}"
        for candidate in self.known_local_paths.get(key, []):
            cand_path = Path(candidate)
            if cand_path.is_dir():
                files, total = _collect_files_metadata(cand_path)
                if files and total > 0:
                    return cand_path.resolve()
        return None

    def inspect_dataset(
        self,
        query_or_id: str,
        source_hint: Optional[str] = None,
    ) -> DatasetLookupResult:
        """Inspects cache state without triggering network downloads."""
        ref = self.normalize_reference(query_or_id, source_hint=source_hint)
        cache_dir = self.get_cache_dir(ref.source, ref.dataset_id)
        manifest_path = cache_dir / "dataset_manifest.json"
        files_dir = cache_dir / "files"

        part_files = list(cache_dir.glob("*.part")) + list(cache_dir.glob("*.tmp")) if cache_dir.exists() else []
        zip_files = list(cache_dir.glob("*.zip")) if cache_dir.exists() else []
        valid_zip = next((z for z in zip_files if _is_valid_zip(z)), None)
        invalid_zip = next((z for z in zip_files if not _is_valid_zip(z)), None)

        manifest: Optional[Dict[str, Any]] = None
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                return DatasetLookupResult(
                    ref=ref,
                    state=DatasetState.CORRUPTED,
                    cache_dir=cache_dir,
                    manifest_path=manifest_path,
                    local_path=files_dir if files_dir.exists() else cache_dir,
                    archive_path=valid_zip,
                    issues=[f"Unreadable dataset_manifest.json: {exc}"],
                    download_required=valid_zip is None,
                )

        # Partial download markers take priority unless already marked complete & intact
        if part_files or (manifest and manifest.get("download_status") == "partial"):
            return DatasetLookupResult(
                ref=ref,
                state=DatasetState.PARTIALLY_DOWNLOADED,
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                local_path=Path(manifest["local_path"]) if manifest and manifest.get("local_path") else files_dir,
                manifest=manifest,
                partial_path=part_files[0] if part_files else None,
                issues=["Partial download detected."],
                download_required=True,
            )

        if invalid_zip is not None and not files_dir.exists():
            return DatasetLookupResult(
                ref=ref,
                state=DatasetState.PARTIALLY_DOWNLOADED,
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                local_path=files_dir,
                manifest=manifest,
                partial_path=invalid_zip,
                issues=[f"Incomplete or corrupt archive: {invalid_zip.name}"],
                download_required=True,
            )

        # Manifest present -> verify declared local_path & files
        if manifest is not None:
            declared_local = Path(manifest.get("local_path", files_dir))
            if manifest.get("download_status") == "complete" and manifest.get("extraction_status") != "complete":
                if valid_zip is not None:
                    return DatasetLookupResult(
                        ref=ref,
                        state=DatasetState.DOWNLOADED_NOT_EXTRACTED,
                        cache_dir=cache_dir,
                        manifest_path=manifest_path,
                        local_path=declared_local,
                        manifest=manifest,
                        archive_path=valid_zip,
                        download_required=False,
                    )

            declared_files = manifest.get("files", [])
            issues: List[str] = []
            if not declared_local.is_dir() or not declared_files:
                issues.append("Cached local_path missing or manifest declares zero files.")
            else:
                for f_meta in declared_files:
                    f_path = declared_local / f_meta["relative_path"]
                    if not f_path.is_file():
                        issues.append(f"Missing file: {f_meta['relative_path']}")
                        break
                    actual_size = f_path.stat().st_size
                    if actual_size != f_meta.get("size_bytes") or actual_size <= 0:
                        issues.append(
                            f"Size mismatch for {f_meta['relative_path']}: expected {f_meta.get('size_bytes')}, got {actual_size}"
                        )
                        break

            if not issues and manifest.get("download_status") == "complete" and manifest.get("extraction_status") == "complete":
                return DatasetLookupResult(
                    ref=ref,
                    state=DatasetState.COMPLETE_AND_VALID,
                    cache_dir=cache_dir,
                    manifest_path=manifest_path,
                    local_path=declared_local.resolve(),
                    manifest=manifest,
                    archive_path=valid_zip,
                    download_required=False,
                    reused=True,
                )

            # Check if a local un-manifested zip can extract cleanly
            if valid_zip is not None and not declared_files:
                return DatasetLookupResult(
                    ref=ref,
                    state=DatasetState.DOWNLOADED_NOT_EXTRACTED,
                    cache_dir=cache_dir,
                    manifest_path=manifest_path,
                    local_path=files_dir,
                    manifest=manifest,
                    archive_path=valid_zip,
                    issues=issues,
                    download_required=False,
                )

            return DatasetLookupResult(
                ref=ref,
                state=DatasetState.CORRUPTED,
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                local_path=declared_local,
                manifest=manifest,
                archive_path=valid_zip,
                issues=issues or ["Dataset integrity verification failed."],
                download_required=valid_zip is None,
            )

        # Manifest missing: check cache files_dir, cache_dir non-zip files, archive, or known local paths
        candidate_dir: Optional[Path] = None
        if files_dir.is_dir():
            f_list, f_bytes = _collect_files_metadata(files_dir)
            if f_list and f_bytes > 0:
                candidate_dir = files_dir
        elif cache_dir.is_dir():
            non_zip = [
                f for f in _collect_files_metadata(cache_dir)[0]
                if not f["name"].lower().endswith(".zip")
            ]
            if non_zip:
                candidate_dir = cache_dir

        if candidate_dir is not None:
            return DatasetLookupResult(
                ref=ref,
                state=DatasetState.MANIFEST_MISSING,
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                local_path=candidate_dir.resolve(),
                archive_path=valid_zip,
                download_required=False,
            )

        if valid_zip is not None:
            return DatasetLookupResult(
                ref=ref,
                state=DatasetState.DOWNLOADED_NOT_EXTRACTED,
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                local_path=files_dir,
                archive_path=valid_zip,
                download_required=False,
            )

        # Check pre-existing local recovery path (e.g. C:\Users\TONY\temp_nasa\CMaps)
        known_existing = self._check_known_local_recovery(ref)
        if known_existing is not None:
            return DatasetLookupResult(
                ref=ref,
                state=DatasetState.MANIFEST_MISSING,
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                local_path=known_existing,
                download_required=False,
            )

        return DatasetLookupResult(
            ref=ref,
            state=DatasetState.NOT_PRESENT,
            cache_dir=cache_dir,
            manifest_path=manifest_path,
            local_path=files_dir,
            download_required=True,
        )

    def _extract_archive(self, archive_path: Path, target_dir: Path, remove_archive: bool = True) -> None:
        if not _is_valid_zip(archive_path):
            raise ValueError(f"Archive is invalid or corrupt: {archive_path}")
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                # Guard against zip slip traversal
                dest_path = (target_dir / member.filename).resolve()
                if not str(dest_path).startswith(str(target_dir.resolve())):
                    raise ValueError(f"Unsafe zip member path detected: {member.filename}")
            zf.extractall(target_dir)
        if remove_archive:
            archive_path.unlink(missing_ok=True)

    def resolve_or_acquire(
        self,
        query_or_id: str,
        source_hint: Optional[str] = None,
        env_info: Any = None,
        keep_archive: bool = False,
    ) -> DatasetLookupResult:
        """Resolves dataset from persistent cache or acquires/repairs it cleanly once."""
        inspection = self.inspect_dataset(query_or_id, source_hint=source_hint)
        ref = inspection.ref
        cache_dir = inspection.cache_dir
        files_dir = cache_dir / "files"

        if inspection.state == DatasetState.COMPLETE_AND_VALID:
            return inspection

        if inspection.state == DatasetState.MANIFEST_MISSING:
            manifest = self.build_manifest(ref=ref, local_path=inspection.local_path)
            manifest_path = self.write_manifest(cache_dir, manifest)
            return DatasetLookupResult(
                ref=ref,
                state=DatasetState.COMPLETE_AND_VALID,
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                local_path=inspection.local_path,
                manifest=manifest,
                download_required=False,
                reused=True,
            )

        if inspection.state == DatasetState.DOWNLOADED_NOT_EXTRACTED and inspection.archive_path:
            self._extract_archive(inspection.archive_path, files_dir, remove_archive=not keep_archive)
            manifest = self.build_manifest(
                ref=ref,
                local_path=files_dir,
                archive_path=inspection.archive_path if keep_archive else None,
            )
            manifest_path = self.write_manifest(cache_dir, manifest)
            return DatasetLookupResult(
                ref=ref,
                state=DatasetState.COMPLETE_AND_VALID,
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                local_path=files_dir.resolve(),
                manifest=manifest,
                download_required=False,
                reused=True,
            )

        if inspection.state == DatasetState.CORRUPTED and inspection.archive_path and _is_valid_zip(inspection.archive_path):
            if files_dir.exists():
                shutil.rmtree(files_dir, ignore_errors=True)
            self._extract_archive(inspection.archive_path, files_dir, remove_archive=not keep_archive)
            manifest = self.build_manifest(
                ref=ref,
                local_path=files_dir,
                archive_path=inspection.archive_path if keep_archive else None,
            )
            manifest_path = self.write_manifest(cache_dir, manifest)
            return DatasetLookupResult(
                ref=ref,
                state=DatasetState.COMPLETE_AND_VALID,
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                local_path=files_dir.resolve(),
                manifest=manifest,
                download_required=False,
                reused=True,
            )

        # Clean up broken/partial download markers before re-downloading
        cache_dir.mkdir(parents=True, exist_ok=True)
        for stale in list(cache_dir.glob("*.part")) + list(cache_dir.glob("*.tmp")):
            stale.unlink(missing_ok=True)
        if inspection.partial_path and inspection.partial_path.exists():
            inspection.partial_path.unlink(missing_ok=True)
        if inspection.state == DatasetState.CORRUPTED and files_dir.exists():
            shutil.rmtree(files_dir, ignore_errors=True)

        # Write partial manifest first so interrupted download is accurately recorded
        partial_manifest = {
            "source": ref.source,
            "dataset_id": ref.dataset_id,
            "dataset_name": ref.dataset_name,
            "downloaded_at": _utc_now_iso(),
            "download_status": "partial",
            "extraction_status": "pending",
            "local_path": str(files_dir.resolve()),
            "files": [],
            "file_count": 0,
            "total_size_bytes": 0,
            "integrity_verified": False,
            "aliases": list(dict.fromkeys([ref.dataset_id, ref.dataset_name, *ref.aliases])),
            "archive_path": None,
        }
        self.write_manifest(cache_dir, partial_manifest)

        downloaded = Path(self.downloader(ref.dataset_id, cache_dir, env_info)).resolve()
        archive_kept: Optional[Path] = None
        if downloaded.is_file() and downloaded.suffix.lower() == ".zip":
            self._extract_archive(downloaded, files_dir, remove_archive=not keep_archive)
            archive_kept = downloaded if keep_archive else None
            target_local = files_dir
        elif downloaded.is_dir():
            target_local = downloaded
        else:
            files_dir.mkdir(parents=True, exist_ok=True)
            target_file = files_dir / downloaded.name
            if downloaded != target_file:
                shutil.move(str(downloaded), str(target_file))
            target_local = files_dir

        manifest = self.build_manifest(
            ref=ref,
            local_path=target_local,
            download_status="complete",
            extraction_status="complete",
            archive_path=archive_kept,
        )
        if not manifest["integrity_verified"]:
            raise RuntimeError(f"Downloaded dataset '{ref.dataset_id}' failed integrity check (0 files).")

        manifest_path = self.write_manifest(cache_dir, manifest)
        return DatasetLookupResult(
            ref=ref,
            state=DatasetState.COMPLETE_AND_VALID,
            cache_dir=cache_dir,
            manifest_path=manifest_path,
            local_path=target_local.resolve(),
            manifest=manifest,
            archive_path=archive_kept,
            download_required=True,
            reused=False,
        )

    def create_workspace(self, task_id: str) -> Path:
        """Creates an isolated task workspace directory separate from the dataset cache."""
        safe_id = re.sub(r"[^A-Za-z0-9._\-]", "_", task_id)
        ws = (self.workspace_root / safe_id).resolve()
        ws.mkdir(parents=True, exist_ok=True)
        return ws

    def cleanup_workspace(self, workspace_dir: Path, keep_reports: bool = False) -> None:
        """Cleans task workspace safely while guaranteeing the dataset cache is never touched."""
        ws = Path(workspace_dir).resolve()
        if str(ws).startswith(str(self.cache_root)):
            raise PermissionError("Refusing to clean inside persistent dataset cache.")
        if not ws.exists():
            return
        if not keep_reports:
            shutil.rmtree(ws, ignore_errors=True)
            return
        for item in ws.iterdir():
            if (
                item.name in ("reports", "charts", "task_state.json")
                or item.name.endswith("eda_report.md")
                or item.name.endswith("eda_summary.json")
            ):
                continue
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)

    @staticmethod
    def format_ux_block(result: DatasetLookupResult) -> str:
        """Renders the [DATASET] terminal UX block from real verified cache state."""
        cache_status = "FOUND" if result.reused else "DOWNLOADED"
        integrity = (
            "VERIFIED"
            if (result.manifest and result.manifest.get("integrity_verified"))
            else result.state.value
        )
        dl_req = "YES" if result.download_required else "NO"
        note = "Using existing dataset." if result.reused else f"Cached at {result.local_path}."
        return "\n".join(
            [
                "[DATASET]",
                f"Dataset: {result.ref.dataset_id}",
                f"Cache status: {cache_status}",
                f"Integrity: {integrity}",
                f"Download required: {dl_req}",
                note,
            ]
        )
