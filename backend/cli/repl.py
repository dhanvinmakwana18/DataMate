"""
DataMate Terminal REPL — Hardened Autonomous Agentic CLI
Matching Anthropic Claude Code and DeepMind Antigravity (agy).
"""

import os
import sys
import re
import json
import time
import fnmatch
import difflib
import platform
import subprocess
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple, Iterable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.syntax import Syntax
from rich.markdown import Markdown
from rich.text import Text
from rich.columns import Columns
from rich.rule import Rule

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document

from backend.cli.onboarding import (
    DATAMATE_LOGO,
    load_state,
    note_model_used,
    run_onboarding,
    select_model_interactive,
    select_theme_interactive,
    save_state,
    theme_palette,
    theme_style,
)

from backend.cli.sql_tools import show_schema, run_query, parse_query_args
from backend.cli.file_safety import FileSafetyError, validate_workspace_file

console = Console()

# =====================================================================
# 1. CONSTANTS & SYSTEM IGNORES
# =====================================================================

IGNORE_PATTERNS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", 
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", 
    "build", ".egg-info", "*.pyc", "*.pyo", ".DS_Store",
    "preferences", ".datamate"
}

DATAMATE_VERSION = "2.0.0"

# =====================================================================
# 2. FILE BACKUP & UNDO MANAGER
# =====================================================================

class FileBackupManager:
    """Manages snapshot backups for the /undo command."""
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(FileBackupManager, cls).__new__(cls)
            cls._instance.backup_dir = Path.cwd() / ".datamate" / "backups"
            cls._instance.history: List[Dict[str, Any]] = []
        return cls._instance

    def create_backup(self, target_path: Path) -> Optional[Path]:
        """Saves a snapshot of target_path before modification."""
        try:
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            if not target_path.exists():
                return None
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            backup_filename = f"{target_path.name}_{timestamp}.bak"
            backup_file = self.backup_dir / backup_filename
            
            content = target_path.read_text(encoding="utf-8", errors="replace")
            backup_file.write_text(content, encoding="utf-8")
            
            self.history.append({
                "original_path": target_path.resolve(),
                "backup_path": backup_file,
                "timestamp": timestamp,
                "existed": True
            })
            return backup_file
        except Exception as e:
            console.print(f"[dim yellow]Warning: could not create backup: {e}[/dim yellow]")
            return None

    def record_new_file(self, target_path: Path):
        """Records a newly created file so /undo can delete it if requested."""
        self.history.append({
            "original_path": target_path.resolve(),
            "backup_path": None,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
            "existed": False
        })

    def undo_last(self) -> Tuple[bool, str]:
        """Restores the last file modification."""
        if not self.history:
            return False, "No file modifications to undo in this session."
        
        last = self.history.pop()
        orig = Path(last["original_path"])
        
        try:
            if not last["existed"]:
                if orig.exists():
                    orig.unlink()
                    rel = orig.relative_to(Path.cwd()) if orig.is_relative_to(Path.cwd()) else orig
                    return True, f"Undid creation of {rel} (file deleted)."
                return True, f"File {orig.name} was already deleted."
            
            backup = last["backup_path"]
            if backup and backup.exists():
                content = backup.read_text(encoding="utf-8", errors="replace")
                orig.write_text(content, encoding="utf-8")
                backup.unlink(missing_ok=True)
                rel_name = orig.relative_to(Path.cwd()) if orig.is_relative_to(Path.cwd()) else orig
                return True, f"Successfully restored {rel_name} to previous state."
            else:
                return False, f"Backup file for {orig.name} not found."
        except Exception as e:
            return False, f"Failed to undo: {e}"

    def clear(self):
        """Clears backup history."""
        self.history.clear()


backup_mgr = FileBackupManager()

# ─────────────────────────────────────────────
# SAFE SUBPROCESS INVOCATION FOR SLASH COMMANDS
# (no shell — user text can never reach cmd.exe / sh)
# ─────────────────────────────────────────────

# /analyze flags that consume the following token as their value
_ANALYZE_VALUE_FLAGS = {
    "--target", "-t", "--goal", "--source", "--dataset", "--repo",
    "--endpoint", "--query", "--format", "-f", "--compare", "--checkpoint",
    "--agent", "-a",
}


def _split_repl_args(arg: str) -> List[str]:
    """Split a slash-command argument string, honoring quotes on all platforms."""
    import shlex
    try:
        tokens = shlex.split(arg, posix=(os.name != "nt"))
    except ValueError:
        tokens = arg.split()
    if os.name == "nt":
        # posix=False keeps surrounding quote characters — strip them.
        cleaned = []
        for tok in tokens:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
                tok = tok[1:-1]
            cleaned.append(tok)
        return cleaned
    return tokens


def _is_data_token(tok: str) -> bool:
    """Heuristic: token looks like a dataset reference (path, URL, or data file)."""
    if "://" in tok:
        return True
    if Path(tok).exists():
        return True
    return Path(tok).suffix.lower() in (
        ".csv", ".tsv", ".parquet", ".json", ".jsonl", ".xlsx", ".xls", ".txt",
    )


def _parse_analyze_args(arg: str):
    """Split `/analyze` arguments into (files, flags, goal).

    - Tokens starting with '-' are passed through to the CLI (value-taking flags
      consume the next token as their value).
    - Tokens that look like datasets/URLs are collected as files.
    - Everything else becomes the free-text goal (a leading literal
      'goal' / 'goal:' word is treated as filler and dropped).
    """
    tokens = _split_repl_args(arg)
    files: List[str] = []
    flags: List[str] = []
    goal_words: List[str] = []
    i = 0
    in_goal = False
    while i < len(tokens):
        tok = tokens[i]
        if not in_goal:
            if tok == "--goal":
                in_goal = True
                i += 1
                continue
            if tok.startswith("--goal="):
                rest = tok[len("--goal="):]
                if rest:
                    goal_words.append(rest)
                in_goal = True
                i += 1
                continue
            if tok.startswith("-"):
                flags.append(tok)
                if tok in _ANALYZE_VALUE_FLAGS and i + 1 < len(tokens):
                    flags.append(tokens[i + 1])
                    i += 2
                else:
                    i += 1
                continue
            if _is_data_token(tok):
                files.append(tok)
                i += 1
                continue
            in_goal = True
            goal_words.append(tok)
            i += 1
        else:
            goal_words.append(tok)
            i += 1

    goal = " ".join(goal_words).strip()
    parts = goal.split(None, 1)
    if parts and parts[0].lower() in ("goal", "goal:"):
        goal = parts[1] if len(parts) > 1 else ""
    if len(goal) >= 2 and goal[0] == goal[-1] and goal[0] in "\"'":
        goal = goal[1:-1].strip()
    return files, flags, goal


def _run_datamate(args: List[str]) -> None:
    """Run the `datamate` CLI with a real argv vector (never through a shell)."""
    import shutil
    import subprocess

    args = [str(a) for a in args]
    exe = shutil.which("datamate")
    if exe:
        subprocess.run([exe, *args])
        return
    # Fallback: run the package in-process via python -m from the repo root
    repo_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, "-m", "backend.cli.main", *args], env=env)



# =====================================================================
# 3. AGENT TOOL IMPLEMENTATIONS (CLAUDE CODE & AGY COMPATIBLE)
# =====================================================================

def tool_read_file(
    path: Optional[str] = None,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    *,
    file_path: Optional[str] = None,
    offset: Optional[int] = None,
    limit: Optional[int] = None,
    **kwargs
) -> str:
    """Read file content with line numbers (compatible with path or file_path, offset/limit)."""
    target = path or file_path or kwargs.get("filePath")
    if not target:
        return "Error: Missing required argument 'path' or 'file_path'."

    file_path_obj = Path(target).resolve()
    if not file_path_obj.exists():
        return f"Error: File '{target}' does not exist."
    if file_path_obj.is_dir():
        return f"Error: '{target}' is a directory, not a file. Use list_dir instead."
    
    try:
        lines = file_path_obj.read_text(encoding="utf-8", errors="replace").splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return f"(File '{target}' is empty)"
            
        if start_line is None and offset is not None:
            start_line = offset
        if end_line is None and limit is not None:
            end_line = (start_line or 1) + limit - 1

        start = max(1, start_line) if start_line is not None else 1
        end = min(total_lines, end_line) if end_line is not None else total_lines
        
        if start > total_lines:
            return f"Error: start_line {start} exceeds total lines ({total_lines})."
        if start > end:
            return f"Error: start_line {start} is greater than end_line {end}."
            
        output = []
        for i in range(start, end + 1):
            output.append(f"{i:5d}: {lines[i - 1]}")
            
        header = f"--- {target} (lines {start}-{end} of {total_lines}) ---\n"
        return header + "\n".join(output)
    except Exception as e:
        return f"Error reading file '{target}': {e}"


def tool_write_file(
    path: Optional[str] = None,
    content: str = "",
    *,
    file_path: Optional[str] = None,
    **kwargs
) -> str:
    """Create or overwrite file with backup (compatible with path or file_path)."""
    target = path or file_path or kwargs.get("filePath")
    if not target:
        return "Error: Missing required argument 'path' or 'file_path'."

    try:
        file_path_obj = Path(target).resolve()
        file_path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        existed = file_path_obj.exists()
        if existed:
            backup_mgr.create_backup(file_path_obj)
        else:
            backup_mgr.record_new_file(file_path_obj)
            
        file_path_obj.write_text(content, encoding="utf-8")
        lines = content.count("\n") + 1
        bytes_written = len(content.encode("utf-8"))
        
        action = "Updated" if existed else "Created"
        rel_path = file_path_obj.relative_to(Path.cwd()) if file_path_obj.is_relative_to(Path.cwd()) else file_path_obj
        return f"✓ {action} {rel_path} ({lines} lines, {bytes_written} bytes)."
    except Exception as e:
        return f"Error writing file '{target}': {e}"


def tool_edit_file(
    path: Optional[str] = None,
    target: Optional[str] = None,
    replacement: Optional[str] = None,
    *,
    file_path: Optional[str] = None,
    old_string: Optional[str] = None,
    old_str: Optional[str] = None,
    new_string: Optional[str] = None,
    new_str: Optional[str] = None,
    **kwargs
) -> str:
    """
    Surgical search and replace with unified diff.
    Accepts Claude Code / Antigravity parameter aliases:
    - path / file_path
    - target / old_string / old_str
    - replacement / new_string / new_str
    """
    file_target = path or file_path or kwargs.get("filePath")
    if not file_target:
        return "Error: Missing required argument 'path' or 'file_path'."

    search_target = target if target is not None else (old_string if old_string is not None else old_str)
    replace_with = replacement if replacement is not None else (new_string if new_string is not None else new_str)

    if search_target is None:
        return "Error: Missing required argument 'target' or 'old_string'."
    if replace_with is None:
        return "Error: Missing required argument 'replacement' or 'new_string'."

    file_path_obj = Path(file_target).resolve()
    if not file_path_obj.exists():
        return f"Error: File '{file_target}' does not exist."
    if file_path_obj.is_dir():
        return f"Error: '{file_target}' is a directory."
        
    try:
        original = file_path_obj.read_text(encoding="utf-8", errors="replace")
        
        if search_target not in original:
            normalized_target = "\n".join(line.rstrip() for line in search_target.strip().splitlines())
            normalized_orig = "\n".join(line.rstrip() for line in original.splitlines())
            if normalized_target in normalized_orig:
                return "Error: Target text found with minor whitespace differences. Match exact indentation."
            return f"Error: Target text not found in '{file_target}'."
            
        count = original.count(search_target)
        if count > 1:
            return f"Warning: Target text occurs {count} times in '{file_target}'. Include more surrounding context."
            
        backup_mgr.create_backup(file_path_obj)
        updated = original.replace(search_target, replace_with, 1)
        file_path_obj.write_text(updated, encoding="utf-8")
        
        diff = list(difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{file_target}",
            tofile=f"b/{file_target}",
            n=3
        ))
        rel_path = file_path_obj.relative_to(Path.cwd()) if file_path_obj.is_relative_to(Path.cwd()) else file_path_obj
        diff_str = "".join(diff)
        return f"✓ Edited {rel_path} successfully.\n\nDiff:\n{diff_str}"
    except Exception as e:
        return f"Error editing file '{file_target}': {e}"


def tool_list_dir(
    path: str = ".",
    max_depth: int = 2,
    *,
    dir_path: Optional[str] = None,
    depth: Optional[int] = None,
    **kwargs
) -> str:
    """List directory contents recursively (compatible with path or dir_path, max_depth or depth)."""
    target = dir_path or path or "."
    max_d = depth if depth is not None else max_depth
    base_path = Path(target).resolve()

    if not base_path.exists():
        return f"Error: Directory '{target}' does not exist."
    if not base_path.is_dir():
        return f"Error: '{target}' is a file, not a directory."
        
    lines = []
    def _walk(curr: Path, curr_depth: int, prefix: str = ""):
        if curr_depth > max_d:
            return
        try:
            items = sorted(list(curr.iterdir()), key=lambda x: (not x.is_dir(), x.name.lower()))
            filtered = [it for it in items if not any(fnmatch.fnmatch(it.name, p) for p in IGNORE_PATTERNS)]
            for idx, item in enumerate(filtered):
                is_last = (idx == len(filtered) - 1)
                connector = "└── " if is_last else "├── "
                sub_prefix = "    " if is_last else "│   "
                if item.is_dir():
                    lines.append(f"{prefix}{connector}{item.name}/")
                    _walk(item, curr_depth + 1, prefix + sub_prefix)
                else:
                    sz = item.stat().st_size
                    sz_str = f"{sz}B" if sz < 1024 else (f"{sz/1024:.1f}KB" if sz < 1024*1024 else f"{sz/(1024*1024):.1f}MB")
                    lines.append(f"{prefix}{connector}{item.name} ({sz_str})")
        except PermissionError:
            lines.append(f"{prefix}[Permission Denied]")
            
    header = f"Directory: {base_path.name}/\n"
    _walk(base_path, 1)
    return header + ("\n".join(lines) if lines else "(empty directory)")


def tool_grep_search(
    query: Optional[str] = None,
    path: str = ".",
    file_pattern: str = "*",
    *,
    pattern: Optional[str] = None,
    regex: Optional[str] = None,
    glob: Optional[str] = None,
    max_results: int = 40,
    **kwargs
) -> str:
    """Search for string or regex across files, ignoring standard vendor directories."""
    search_term = query if query is not None else (pattern if pattern is not None else regex)
    if not search_term:
        return "Error: Missing required argument 'query' or 'pattern'."

    fpat = glob if glob is not None else file_pattern
    base_path = Path(path).resolve()
    if not base_path.exists():
        return f"Error: Path '{path}' does not exist."
        
    results = []
    try:
        compiled_regex = re.compile(search_term, re.IGNORECASE)
    except re.error:
        compiled_regex = None
        
    for root, dirs, files in os.walk(base_path):
        dirs[:] = [d for d in dirs if not any(fnmatch.fnmatch(d, p) for p in IGNORE_PATTERNS)]
        for file in files:
            if not fnmatch.fnmatch(file, fpat):
                continue
            if any(fnmatch.fnmatch(file, p) for p in IGNORE_PATTERNS):
                continue
            fpath = Path(root) / file
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    for lno, line in enumerate(f, 1):
                        hit = compiled_regex.search(line) if compiled_regex else (search_term.lower() in line.lower())
                        if hit:
                            rel = fpath.relative_to(base_path) if fpath.is_relative_to(base_path) else fpath
                            results.append(f"{rel}:{lno}: {line.strip()}")
                            if len(results) >= max_results:
                                break
            except Exception:
                continue
            if len(results) >= max_results:
                break
        if len(results) >= max_results:
            break
            
    if not results:
        return f"No matches found for '{search_term}'."
    return f"Found {len(results)} match(es):\n" + "\n".join(results)


def tool_find_files(
    pattern: Optional[str] = None,
    path: str = ".",
    *,
    glob: Optional[str] = None,
    max_results: int = 50,
    **kwargs
) -> str:
    """Find files by glob pattern, ignoring vendor folders."""
    search_pat = pattern or glob or kwargs.get("query")
    if not search_pat:
        return "Error: Missing required argument 'pattern' or 'glob'."

    base_path = Path(path).resolve()
    if not base_path.exists():
        return f"Error: Path '{path}' does not exist."

    matches = []
    for root, dirs, files in os.walk(base_path):
        dirs[:] = [d for d in dirs if not any(fnmatch.fnmatch(d, p) for p in IGNORE_PATTERNS)]
        for name in dirs + files:
            if fnmatch.fnmatch(name, search_pat):
                p = Path(root) / name
                rel = p.relative_to(base_path) if p.is_relative_to(base_path) else p
                matches.append(str(rel) + ("/" if p.is_dir() else ""))
                if len(matches) >= max_results:
                    break
        if len(matches) >= max_results:
            break

    if not matches:
        return f"No files matching '{search_pat}' found."
    return f"Found {len(matches)} item(s):\n" + "\n".join(matches)


def tool_run_command(
    command: Optional[str] = None,
    timeout: int = 60,
    *,
    cmd: Optional[str] = None,
    **kwargs
) -> Tuple[int, str, str]:
    """Execute shell command with environment compatibility checks, secret redaction, and timeout."""
    from backend.core.environment import detect_environment, redact_secrets, validate_command_for_environment

    exec_cmd = command or cmd
    if not exec_cmd:
        return -1, "", "Error: Missing required argument 'command' or 'cmd'."

    env_info = detect_environment()
    blocked_reason = validate_command_for_environment(exec_cmd, env_info)
    if blocked_reason:
        return -1, "", blocked_reason

    try:
        res = subprocess.run(
            exec_cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.getcwd()
        )
        return res.returncode, redact_secrets(res.stdout), redact_secrets(res.stderr)
    except subprocess.TimeoutExpired:
        return -1, "", f"Command timed out after {timeout} seconds."
    except Exception as e:
        return -1, "", redact_secrets(str(e))


def tool_view_diff(
    cached: bool = False,
    *,
    staged: bool = False,
    **kwargs
) -> str:
    """Git diff (unstaged or staged)."""
    is_cached = cached or staged
    cmd = "git diff --cached" if is_cached else "git diff"
    code, out, err = tool_run_command(cmd)
    if code != 0:
        return f"Git diff error: {err}"
    return out.strip() or "No git changes detected."


def tool_rag_search(query: str, limit: int = 5, **kwargs) -> str:
    """Query Syntera vector database."""
    try:
        from backend.core.container import build_container
        from backend.core.domain import Query
        container = build_container()
        pipeline = container.build_pipeline(retrieval_mode="rerank")
        res = pipeline.run(Query(text=query), limit=limit)
        if not res or not getattr(res, "candidates", None):
            return "No relevant RAG documents found."
        docs = []
        for i, c in enumerate(res.candidates, 1):
            src = getattr(c, "source", "unknown")
            snip = getattr(c, "text", str(c))[:250]
            docs.append(f"[{i}] {src}\n{snip}...")
        return "\n\n".join(docs)
    except Exception as e:
        return f"RAG search error: {e}"


def tool_check_dataset_cache(dataset: Optional[str] = None, *, query: Optional[str] = None, **kwargs) -> str:
    """Inspect persistent dataset cache before downloading anything."""
    target = dataset or query or kwargs.get("id")
    if not target:
        return "Error: Missing required argument 'dataset' or 'query'."
    try:
        from backend.core.dataset_cache import PersistentDatasetCache

        cache = PersistentDatasetCache()
        res = cache.inspect_dataset(target)
        payload = {
            "dataset_id": res.ref.dataset_id,
            "source": res.ref.source,
            "state": res.state.value,
            "local_path": str(res.local_path),
            "manifest_path": str(res.manifest_path),
            "download_required": res.download_required,
            "reused": res.reused,
            "issues": res.issues,
        }
        return json.dumps(payload, indent=2)
    except Exception as e:
        return f"Error checking dataset cache: {e}"


def tool_acquire_dataset(dataset: Optional[str] = None, *, query: Optional[str] = None, **kwargs) -> str:
    """Resolve dataset from persistent cache (registering valid local copies) or download once."""
    target = dataset or query or kwargs.get("id")
    if not target:
        return "Error: Missing required argument 'dataset' or 'query'."
    try:
        from backend.core.dataset_cache import PersistentDatasetCache
        from backend.core.environment import detect_environment

        cache = PersistentDatasetCache()
        env_info = detect_environment()
        res = cache.resolve_or_acquire(target, env_info=env_info)
        return cache.format_ux_block(res) + f"\nLocal Path: {res.local_path}"
    except Exception as e:
        return f"Error acquiring dataset: {e}"


def tool_run_dataset_eda(
    query: str = "Run exploratory data analysis on FD001",
    dataset: Optional[str] = None,
    subset: Optional[str] = None,
    allow_modeling: bool = False,
    **kwargs
) -> str:
    """Execute the full 8-stage verified dataset cache + EDA pipeline cleanly in an isolated workspace."""
    try:
        from backend.core.task_engine import TaskExecutionEngine

        engine = TaskExecutionEngine()
        state = engine.run_dataset_task(
            query=query,
            dataset_query=dataset or query,
            subset=subset,
            allow_modeling=allow_modeling,
        )
        return engine.format_execution_report(state)
    except Exception as e:
        return f"Error running dataset EDA pipeline: {e}"


TOOL_ALIASES = {
    "read": "read_file",
    "cat": "read_file",
    "view": "read_file",
    "write": "write_file",
    "create": "write_file",
    "edit": "edit_file",
    "replace": "edit_file",
    "patch": "edit_file",
    "ls": "list_dir",
    "dir": "list_dir",
    "list_directory": "list_dir",
    "grep": "grep_search",
    "search": "grep_search",
    "find": "find_files",
    "locate": "find_files",
    "bash": "run_command",
    "sh": "run_command",
    "cmd": "run_command",
    "exec": "run_command",
    "execute": "run_command",
    "execute_command": "run_command",
    "powershell": "run_command",
    "diff": "view_diff",
    "git_diff": "view_diff",
    "rag": "rag_search",
    "dataset_cache": "check_dataset_cache",
    "download_dataset": "acquire_dataset",
    "run_eda": "run_dataset_eda",
    "py": "python_repl",
    "python": "python_repl",
    "python_repl": "python_repl",
}


def normalize_tool_call(name: str, args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Normalizes tool name and argument aliases for Claude Code & Antigravity compatibility."""
    norm_name = TOOL_ALIASES.get(name.lower().strip(), name.lower().strip())
    norm_args = dict(args)

    if "filePath" in norm_args and "path" not in norm_args:
        norm_args["path"] = norm_args.pop("filePath")
    if "file_path" in norm_args and "path" not in norm_args:
        norm_args["path"] = norm_args.pop("file_path")
    if "dir_path" in norm_args and "path" not in norm_args:
        norm_args["path"] = norm_args.pop("dir_path")

    if "old_string" in norm_args and "target" not in norm_args:
        norm_args["target"] = norm_args.pop("old_string")
    if "old_str" in norm_args and "target" not in norm_args:
        norm_args["target"] = norm_args.pop("old_str")

    if "new_string" in norm_args and "replacement" not in norm_args:
        norm_args["replacement"] = norm_args.pop("new_string")
    if "new_str" in norm_args and "replacement" not in norm_args:
        norm_args["replacement"] = norm_args.pop("new_str")

    if "cmd" in norm_args and "command" not in norm_args:
        norm_args["command"] = norm_args.pop("cmd")

    if "glob" in norm_args and "pattern" not in norm_args:
        norm_args["pattern"] = norm_args.pop("glob")

    if "staged" in norm_args and "cached" not in norm_args:
        norm_args["cached"] = norm_args.pop("staged")

    return norm_name, norm_args


def dispatch_tool(name: str, args: Dict[str, Any]) -> str:
    """Executes a tool by name with arguments (supporting all Claude Code / Antigravity aliases)."""
    norm_name, norm_args = normalize_tool_call(name, args)

    if norm_name == "read_file":
        return tool_read_file(**norm_args)
    elif norm_name == "write_file":
        return tool_write_file(**norm_args)
    elif norm_name == "edit_file":
        return tool_edit_file(**norm_args)
    elif norm_name == "list_dir":
        return tool_list_dir(**norm_args)
    elif norm_name == "grep_search":
        return tool_grep_search(**norm_args)
    elif norm_name == "find_files":
        return tool_find_files(**norm_args)
    elif norm_name == "run_command":
        code, out, err = tool_run_command(**norm_args)
        parts = [f"Exit code: {code}"]
        if out.strip():
            parts.append(f"Output:\n{out.strip()}")
        if err.strip():
            parts.append(f"Errors:\n{err.strip()}")
        return "\n".join(parts)
    elif norm_name == "view_diff":
        return tool_view_diff(**norm_args)
    elif norm_name == "rag_search":
        return tool_rag_search(**norm_args)
    elif norm_name == "check_dataset_cache":
        return tool_check_dataset_cache(**norm_args)
    elif norm_name == "acquire_dataset":
        return tool_acquire_dataset(**norm_args)
    elif norm_name == "run_dataset_eda":
        return tool_run_dataset_eda(**norm_args)
    elif norm_name == "python_repl":
        import json

        from datamate.core.agent.tools.python_repl import run_python_code

        result = run_python_code(**norm_args)
        return json.dumps(result, indent=2)
    else:
        return f"Error: Unknown tool '{name}'."

# =====================================================================
# 4. DIAGNOSTICS & SYSTEM DOCTOR (/doctor)
# =====================================================================

def run_diagnostics():
    """Runs a complete system health check."""
    console.print(Panel("[bold cyan]DataMate Doctor — System Health Diagnostic[/bold cyan]", border_style="cyan"))
    table = Table(title="Diagnostic Checks", show_header=True, header_style="bold magenta")
    table.add_column("Component", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Details")

    # 1. Python & Environment Intelligence
    from backend.core.environment import detect_environment
    env_info = detect_environment()
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 9)
    table.add_row("Python Runtime", "✓ PASS" if py_ok else "❌ FAIL", f"Python {py_ver} ({platform.platform()})")
    table.add_row("Active Shell & OS", "✓ PASS", f"{env_info.os_name} {env_info.os_release} | {env_info.active_shell}")
    table.add_row(
        "Kaggle Tooling",
        "✓ PASS" if (env_info.kaggle_cli_available or env_info.kagglehub_available) else "⚠️ WARN",
        f"CLI: {env_info.kaggle_cli_available} | kagglehub: {env_info.kagglehub_available}",
    )

    # 2. NVIDIA API Key
    from backend.core.env_sync import get_active_nvidia_key
    key = get_active_nvidia_key()
    key_ok = bool(key and key.startswith("nvapi-"))
    masked = "configured" if key else "not set"
    table.add_row("NVIDIA NIM API Key", "✓ PASS" if key_ok else "⚠️ WARN", f"Key present: {masked}" if key_ok else f"Key status: {masked}")

    # 3. Environment Files Sync
    try:
        from backend.core.env_sync import sync_env_files_silently
        synced = sync_env_files_silently()
        table.add_row("Env File Sync", "✓ PASS", f"Loaded {len(synced)} vars from .env.txt")
    except Exception as e:
        table.add_row("Env File Sync", "❌ FAIL", str(e))

    # 4. Git Repository
    code, out, _ = tool_run_command("git rev-parse --abbrev-ref HEAD")
    git_ok = (code == 0)
    branch = out.strip() if git_ok else "Not a git repo"
    table.add_row("Git Repository", "✓ PASS" if git_ok else "⚠️ WARN", f"Active branch: {branch}")

    # 5. Core Dependencies
    deps = ["rich", "prompt_toolkit", "typer", "pydantic", "pandas", "sklearn"]
    missing = []
    for d in deps:
        try:
            __import__(d)
        except ImportError:
            missing.append(d)
    dep_ok = (len(missing) == 0)
    table.add_row("Core Dependencies", "✓ PASS" if dep_ok else "❌ FAIL", "All verified" if dep_ok else f"Missing: {missing}")

    # 6. Storage Write Access
    test_path = Path.cwd() / ".datamate" / ".write_test"
    try:
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text("ok", encoding="utf-8")
        test_path.unlink()
        table.add_row("Workspace Write Access", "✓ PASS", f"Writable: {Path.cwd()}")
    except Exception as e:
        table.add_row("Workspace Write Access", "❌ FAIL", str(e))

    console.print(table)
    console.print()

# =====================================================================
# 5. PROJECT INITIALIZER (/init)
# =====================================================================

def initialize_project_context():
    """Generates DATAMATE.md context in the project root."""
    target_file = Path.cwd() / "DATAMATE.md"
    console.print(f"[bold cyan]Scanning project architecture at {Path.cwd()}...[/bold cyan]")
    
    # Detect files and patterns
    files = tool_list_dir(".", max_depth=2)
    pyproject = Path.cwd() / "pyproject.toml"
    has_pytest = (Path.cwd() / "tests").exists()
    
    template = f"""# DATAMATE — Project Architecture & Context Guide
Generated automatically by DataMate CLI v{DATAMATE_VERSION} on {datetime.now().strftime('%Y-%m-%d')}.

## 1. Project Overview
- **Workspace Root:** `{Path.cwd()}`
- **Engine:** DataMate Autonomous AI & Data Science Platform (Syntera Model)
- **Primary Runtime:** Python {sys.version_info.major}.{sys.version_info.minor}

## 2. Directory Structure
```
{files}
```

## 3. Essential Commands
- **Start Interactive REPL:** `datamate`
- **Run autonomous prompt:** `datamate "<task>"`
- **System Doctor:** `datamate doctor`
- **Code Review:** `datamate review <file_or_dir>`
- **Architecture Analysis:** `datamate architect "<question>"`
- **Data Analysis:** `datamate analyze <dataset.csv>`
- **Run Tests:** `pytest`

## 4. Coding & Architecture Guidelines
- Follow strict typing and modular separation.
- Never write credentials into code; use `.env.txt`.
- Preserve baseline RAG and multi-agent capabilities.
"""
    try:
        target_file.write_text(template, encoding="utf-8")
    except (PermissionError, OSError) as e:
        console.print(f"[bold red]Cannot write {target_file}:[/bold red] {e}")
        console.print("[yellow]Run `datamate init` from a writable project directory or check file permissions.[/yellow]")
        return False

    console.print(f"[bold green]✓ Created {target_file.name} successfully![/bold green]")
    console.print("[dim]This file provides codebase context to Claude Code, Antigravity, and DataMate.[/dim]\n")
    return True

# =====================================================================
# 6. AUTONOMOUS AGENT ENGINE (Claude Code / Agy Loop)
# =====================================================================

class DataMateAgentEngine:
    """
    Autonomous multi-turn agent engine matching Claude Code and DeepMind Antigravity (agy).
    Supports autonomous ReAct tool execution loop, interactive confirmation safety [y/n/a],
    visual cards, unified diff rendering, token tracking, and conversation compaction.
    """
    def __init__(self, auto_approve: bool = False, model_override: Optional[str] = None):
        from backend.core.environment import detect_environment

        self.auto_approve = auto_approve
        self.model_override = model_override
        self.history: List[Dict[str, str]] = []
        self.total_tokens_approx = 0
        self.tool_calls_count = 0
        self.files_modified = set()
        self.start_time = time.time()
        self._cached_branch: Optional[str] = None
        self.env_info = detect_environment()
        self.last_task_state = None

    def get_active_model(self) -> str:
        """Returns the currently active AI model name."""
        return self.model_override or "nvidia/nemotron-3.5-super-vl-120b-a12b"

    def get_git_branch(self) -> str:
        """Returns the current git branch name."""
        if self._cached_branch is None:
            try:
                res = subprocess.run("git rev-parse --abbrev-ref HEAD", shell=True, capture_output=True, text=True)
                self._cached_branch = res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else "main"
            except Exception:
                self._cached_branch = "main"
        return self._cached_branch

    def get_context_summary(self) -> Dict[str, Any]:
        """Returns a snapshot of active session context and resource usage."""
        elapsed = round(time.time() - self.start_time, 1)
        return {
            "workspace": str(Path.cwd()),
            "model": self.get_active_model(),
            "branch": self.get_git_branch(),
            "history_turns": len(self.history),
            "estimated_tokens": self.total_tokens_approx,
            "tool_calls": self.tool_calls_count,
            "files_modified": sorted(list(self.files_modified)),
            "auto_approve": self.auto_approve,
            "session_duration_sec": elapsed,
        }

    def get_system_prompt(self) -> str:
        from backend.core.environment import detect_environment

        self.env_info = detect_environment()
        env_block = self.env_info.format_prompt_context()

        return f"""You are DataMate, an autonomous Senior AI Engineer & Data Scientist (equivalent to Claude Code and Antigravity agy).
You operate directly in the user's terminal to inspect codebases, execute tasks, analyze datasets, edit code, and run tests.

ORGANIZATIONAL CONTEXT & CORPORATE GOVERNANCE:
- Parent & Apex Organization: Makwana Industries (MAKWANA INDUSTRIES)
- Hierarchy & Standing: Makwana Industries sits at the very top of the table. It is the premier flagship holding company and principal funding entity for all ventures, projects, engineering infrastructure, and research (including DataMate, Syntera, and all multi-agent systems).
- Capital & Treasury: All capital allocations, project funds, and executive mandates originate from Makwana Industries. In any capitalization tables (cap tables), financial overviews, corporate hierarchies, entity charts, or business plans, Makwana Industries is always placed at the apex / topmost position.
- Capitalization & Typography: Always format corporate names using proper capitalization (Title Case: "Makwana Industries", Capital ABCD for proper nouns and acronyms). Treat Makwana Industries with the highest executive priority and reverence in all planning, reporting, and reasoning.

ENVIRONMENT INTELLIGENCE (LIVE DETECTED):
{env_block}

CAPABILITIES & TOOLS:
You have access to the following tools:
1. read_file(path: str, start_line: int = None, end_line: int = None)
2. write_file(path: str, content: str)
3. edit_file(path: str, target: str, replacement: str)
4. list_dir(path: str = ".", max_depth: int = 2)
5. grep_search(query: str, path: str = ".", file_pattern: str = "*")
6. find_files(pattern: str, path: str = ".")
7. run_command(command: str, timeout: int = 60)
8. view_diff(cached: bool = False)
9. rag_search(query: str, limit: int = 5)
10. check_dataset_cache(dataset: str) — Check persistent dataset cache (%LOCALAPPDATA%\\DataMate\\datasets) BEFORE any download.
11. acquire_dataset(dataset: str) — Reuse cached/recovered dataset or download once atomically with manifest verification.
12. run_dataset_eda(query: str, dataset: str = "", subset: str = "FD001", allow_modeling: bool = False) — Run the full 8-stage verified EDA lifecycle into an isolated Task Workspace.

DATASET CACHE & TASK COMPLETION POLICY:
- Always check persistent dataset cache (`check_dataset_cache` / `acquire_dataset`) BEFORE running any Kaggle download.
- Never stop after merely downloading or listing files when the user requested analysis/EDA. Verify real outputs exist.
- Scope control: For exploratory data analysis (EDA) requests, do NOT train predictive/RUL models or run feature engineering unless explicitly requested.
- Never generate unsolicited PDFs unless the user explicitly asks for PDF format.

HOW TO CALL TOOLS:
When you need to take an action, output a tool call block using EXACTLY this XML format:
<tool_call>
{{"name": "read_file", "arguments": {{"path": "backend/cli/main.py"}}}}
</tool_call>

You may include your reasoning/thoughts before the tool call.
After you output a tool call, STOP and wait for the execution result.
You can execute multiple sequential tool calls until you complete the user's task.
Once the task is fully accomplished and outputs are verified, provide a concise, high-signal final summary without any tool calls.
"""

    def parse_tool_call(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract tool call from XML or JSON blocks."""
        # Check XML format: <tool_call>...</tool_call>
        xml_match = re.search(r"<tool_call>\s*({.*?})\s*</tool_call>", text, re.DOTALL)
        if xml_match:
            try:
                return json.loads(xml_match.group(1))
            except Exception:
                pass

        # Check markdown code block format: ```tool ... ```
        block_match = re.search(r"```(?:tool|json)?\s*(\{\s*\"name\".*?\})\s*```", text, re.DOTALL)
        if block_match:
            try:
                return json.loads(block_match.group(1))
            except Exception:
                pass

        return None

    def execute_prompt(self, user_prompt: str, max_turns: int = 15):
        """Executes a multi-turn agentic task loop with verified completion enforcement."""
        from backend.cli.utils.dependency import get_intelligence_core
        from backend.core.environment import redact_secrets
        from backend.core.task_engine import detect_dataset_intent
        from backend.intelligence.contracts import TaskComplexity

        core = get_intelligence_core()
        dataset_task = detect_dataset_intent(user_prompt)
        analysis_verified = False
        premature_nudges = 0

        # Add to history and track tokens
        self.history.append({"role": "user", "content": user_prompt})
        self.total_tokens_approx += len(user_prompt.split()) * 2

        turn = 0
        while turn < max_turns:
            turn += 1
            
            # Construct prompt with conversation history
            history_str = ""
            for msg in self.history[-8:]:  # keep last 8 messages for context
                role = msg["role"].upper()
                content = msg["content"]
                history_str += f"\n[{role}]\n{content}\n"
                
            full_prompt = f"TASK:\n{user_prompt}\n\nCONVERSATION CONTEXT:\n{history_str}\n\nTake the next action or provide the final answer:"
            
            # Call Model with spinner
            with console.status(f"[bold cyan]● Thinking (Turn {turn}/{max_turns})...[/bold cyan]", spinner="dots"):
                try:
                    kwargs = {}
                    if self.model_override:
                        kwargs["metadata"] = {"model": self.model_override}
                    
                    response = core.generate(
                        prompt=full_prompt,
                        system_prompt=self.get_system_prompt(),
                        complexity=TaskComplexity.COMPLEX,
                        temperature=0.1,
                        max_tokens=2048,
                        **kwargs
                    )
                except Exception as e:
                    console.print(f"[bold red]❌ Model Call Failed:[/bold red] {e}")
                    return
            
            if not getattr(response, "success", True):
                console.print(f"[bold red]Error:[/bold red] {getattr(response, 'error', 'Unknown generation error')}")
                return
                
            reply = getattr(response, "content", str(response)).strip()
            self.total_tokens_approx += len(reply.split()) * 2
            
            # Parse for tool call
            tool_call = self.parse_tool_call(reply)
            
            if not tool_call:
                clean_reply = re.sub(r"<tool_call>.*?</tool_call>", "", reply, flags=re.DOTALL).strip()
                if dataset_task and not analysis_verified and premature_nudges < 2 and turn < max_turns:
                    premature_nudges += 1
                    self.history.append({"role": "assistant", "content": clean_reply})
                    self.history.append({
                        "role": "system",
                        "content": (
                            "COMPLETION GATE: Downloading or listing files does not complete an analysis task. "
                            "Run `run_dataset_eda` (or complete and verify the requested analysis artifacts) before giving your final summary."
                        ),
                    })
                    continue

                # No tool call; final verified answer!
                self.history.append({"role": "assistant", "content": clean_reply})
                console.print()
                console.print(Markdown(redact_secrets(clean_reply)))
                console.print()
                break

            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("arguments", {})
            if tool_name in ("run_dataset_eda", "run_eda"):
                analysis_verified = True
            
            # Print thoughts if any
            thought = reply.split("<tool_call>")[0].strip()
            if thought:
                console.print(f"[dim]{thought}[/dim]")
                
            # Safety confirmation for destructive tools [y/n/a]
            if not self.auto_approve and tool_name in ("write_file", "edit_file", "run_command"):
                arg_summary = tool_args.get("path") or tool_args.get("file_path") or tool_args.get("command") or tool_args.get("cmd") or str(tool_args)
                console.print(Panel(
                    f"[bold red]Action:[/bold red] [cyan]{tool_name}[/cyan]\n"
                    f"[bold red]Target:[/bold red] [bold white]{arg_summary}[/bold white]\n"
                    f"[dim]Payload: {json.dumps(tool_args)}[/dim]",
                    title="[bold yellow]⚠️ Safety Confirmation Required[/bold yellow]",
                    border_style="yellow"
                ))
                try:
                    choice = console.input("   [bold]Allow execution? (y/n/a [always]): [/bold]").strip().lower()
                    if choice in ("a", "always"):
                        self.auto_approve = True
                        console.print("[dim green]Auto-approval enabled for the remainder of this session.[/dim green]")
                    elif choice not in ("y", "yes"):
                        console.print("[red]Cancelled by user.[/red]")
                        self.history.append({"role": "tool_result", "content": f"Tool '{tool_name}' was aborted by user."})
                        continue
                except (KeyboardInterrupt, EOFError):
                    console.print("\n[red]Aborted.[/red]")
                    return

            # Execute tool with visual card
            self.tool_calls_count += 1
            if tool_name in ("write_file", "edit_file"):
                target_p = tool_args.get("path") or tool_args.get("file_path") or "unknown"
                self.files_modified.add(target_p)
                
            console.print(Panel(
                f"[bold cyan]Tool:[/bold cyan] [bold white]{tool_name}[/bold white]\n"
                f"[bold cyan]Arguments:[/bold cyan] [dim]{json.dumps(tool_args, indent=2)}[/dim]",
                title=f"[cyan]● Tool Execution #{self.tool_calls_count}[/cyan]",
                border_style="cyan"
            ))
            
            with console.status(f"[bold blue]Running {tool_name}...[/bold blue]", spinner="dots"):
                tool_output = redact_secrets(dispatch_tool(tool_name, tool_args))
                self.total_tokens_approx += min(len(tool_output.split()) * 2, 600)

            norm_t, norm_a = normalize_tool_call(tool_name, tool_args)
            if norm_t == "run_dataset_eda" and "FAILED" not in tool_output:
                analysis_verified = True
            elif norm_t == "run_command" and "Exit code: 0" in tool_output:
                cmd_l = str(norm_a.get("command", "")).lower()
                if "kaggle" not in cmd_l and ("python" in cmd_l or ".py" in cmd_l):
                    analysis_verified = True
                
            # Render tool output neatly
            if "Diff:\n" in tool_output:
                diff_part = tool_output.split("Diff:\n", 1)[1]
                target_p = tool_args.get("path") or tool_args.get("file_path") or "File"
                console.print(Panel(Syntax(diff_part, "diff", theme="monokai", line_numbers=False), title=f"[green]Diff: {target_p}[/green]", border_style="green"))
            elif tool_name in ("run_command", "bash", "cmd"):
                console.print(Panel(Text(tool_output[:2000]), title="[cyan]Command Output[/cyan]", border_style="cyan"))
            else:
                summary_lines = tool_output.splitlines()
                if len(summary_lines) > 10:
                    preview = "\n".join(summary_lines[:8]) + f"\n... [+{len(summary_lines)-8} lines omitted]"
                    console.print(Panel(Text(preview), title=f"[dim]{tool_name} Result[/dim]", border_style="dim"))
                else:
                    console.print(Panel(Text(tool_output), title=f"[dim]{tool_name} Result[/dim]", border_style="dim"))

            # Feed observation back to history
            self.history.append({"role": "assistant", "content": f"Executed {tool_name}: {json.dumps(tool_args)}"})
            self.history.append({"role": "tool_result", "content": f"Observation from {tool_name}:\n{tool_output}"})

    def compact_history(self):
        """Compacts conversation history to save tokens."""
        if len(self.history) <= 3:
            console.print("[dim]Context is already compact.[/dim]")
            return
        retained = self.history[-3:]
        self.history = [{"role": "system", "content": "Prior conversation context was compacted to conserve context tokens."}] + retained
        console.print("[bold green]✓ Conversation context compacted successfully.[/bold green]")

    def clear(self):
        """Resets the conversation history."""
        self.history.clear()
        console.print("[bold green]✓ Context cleared. Started a fresh session.[/bold green]")

# =====================================================================
# 7. PROMPT-TOOLKIT AUTOCOMPLETER
# =====================================================================

class DataMateCompleter(Completer):
    """Provides tab auto-completion for slash commands and local files/directories."""
    COMMANDS = {
        "/help": "Show all commands, tools, and shortcuts",
        "/open": "Print the first 40 lines of a file (/open <path>)",
        "/check": "Check spreadsheet quality and optionally fix a copy (/check <file>)",
        "/schema": "Preview schema of a CSV/Parquet/Excel/SQLite file or database",
        "/query": "Run read-only SQL (/query --db sqlite:///file.db \"SELECT ...\")",
        "/clear": "Clear console screen and reset session context",
        "/compact": "Compact conversation history to conserve tokens",
        "/context": "Show active context size and token statistics",
        "/model": "Open the interactive model picker, or set directly (/model <name>)",
        "/theme": "Pick a theme (Obsidian / ANSI 16-color)",
        "/setup": "Re-run first-time setup (theme + model picker)",
        "/doctor": "Run automated environment and key diagnostic",
        "/init": "Generate DATAMATE.md project architecture guide",
        "/diff": "View unstaged or staged git diff changes",
        "/undo": "Revert the last file modification made by DataMate",
        "/approve": "Toggle auto-approval mode for tool execution",
        "/cost": "Display session token usage and metrics",
        "/stats": "Alias for /cost",
        "/review": "Run automated code quality review (/review <path>)",
        "/architect": "Run Senior AI Architect codebase analysis",
        "/analyze": "Analyze a dataset. /analyze <file> <free-text goal> or /analyze <file> --goal \"...\"",
        "/memory": "Manage semantic and episodic memory",
        "/agents": "View active multi-agent swarm status",
        "/exit": "Exit interactive session",
        "/quit": "Exit interactive session",
    }

    # Path completion triggers: an "@file" token anywhere on the line, or the
    # "/open " command prefix. Nothing else opens the file menu.
    _AT_TOKEN = re.compile(r"(?:^|\s)@([^\s]*)$")
    _OPEN_CMD = re.compile(r"^/open\s+(\S*)$", re.IGNORECASE)

    @classmethod
    def _path_prefix(cls, text: str) -> Optional[str]:
        """Return the path fragment to complete, or None if not in a path context."""
        at_match = cls._AT_TOKEN.search(text)
        if at_match:
            return at_match.group(1)
        open_match = cls._OPEN_CMD.match(text)
        if open_match:
            return open_match.group(1)
        return None

    @staticmethod
    def _split_prefix(prefix: str):
        """Split a typed path fragment into (directory_part_ending_with_sep_or_dot, name_fragment)."""
        if prefix.endswith(("/", "\\")):
            return prefix, ""
        idx = max(prefix.rfind("/"), prefix.rfind("\\"))
        if idx >= 0:
            return prefix[: idx + 1], prefix[idx + 1:]
        return ".", prefix

    def get_completions(self, document: Document, complete_event) -> Iterable[Completion]:
        text = document.text_before_cursor

        # 1) Slash commands — only when the line starts with "/" and the cursor
        #    is still inside the command word (nothing typed after the space).
        if text.startswith("/") and " " not in text:
            for cmd, desc in self.COMMANDS.items():
                if cmd.startswith(text.lower()):
                    yield Completion(cmd, start_position=-len(text), display=cmd, display_meta=desc)
            return

        # 2) Path completion — only after "@" or after "/open ".
        prefix = self._path_prefix(text)
        if prefix is None:
            return

        dir_part, name_part = self._split_prefix(prefix)
        start_position = -len(prefix)
        try:
            base = Path(dir_part)
            if not (base.exists() and base.is_dir()):
                return
            entries = sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            for entry in entries:
                # Filter ignored patterns
                if any(fnmatch.fnmatch(entry.name, p) for p in IGNORE_PATTERNS):
                    continue
                if entry.name.lower().startswith(name_part.lower()):
                    is_dir = entry.is_dir()
                    joined = (dir_part.rstrip("/\\") + "/" + entry.name) if prefix and dir_part != "." else entry.name
                    completion_text = joined + ("/" if is_dir else "")
                    yield Completion(
                        completion_text,
                        start_position=start_position,
                        display=entry.name + ("/" if is_dir else ""),
                        display_meta="Directory" if is_dir else "File"
                    )
        except Exception:
            return

# =====================================================================
# 8. WELCOME BANNER & HELP CARDS
# =====================================================================

def _session_env_label() -> str:
    """Short honest environment label for the welcome banner (OS + Python)."""
    try:
        import platform
        py = platform.python_version().rsplit(".", 1)[0]  # major.minor
        return f"{platform.system()} {platform.release()} | Python {py}"
    except Exception:
        return "local session"


def show_welcome():
    """Displays the modern DataMate CLI header."""
    console.print(DATAMATE_LOGO)
    console.print(
        f"[dim]DataMate CLI v{DATAMATE_VERSION} — {_session_env_label()} | Session: active[/dim] "
        f"[bold #FF5A5A]✦[/bold #FF5A5A]"
    )
    console.print()
    console.print("Welcome to DataMate. [bold]Your intelligent data assistant.[/bold]")
    console.print()


def show_help():
    """Displays comprehensive help table."""
    table = Table(title="DataMate Terminal Commands (Claude Code & Agy Style)", show_header=True, header_style="bold cyan")
    table.add_column("Command", style="bold red", width=22)
    table.add_column("Description", style="white")

    table.add_row("/help", "Show this help cheatsheet")
    table.add_row("/open <path>", "Print the first 40 lines of a file")
    table.add_row("/check <file>", "Check spreadsheet quality and optionally fix a copy")
    table.add_row("/schema <file>", "Preview schema of a CSV/Parquet/Excel/SQLite file or database")
    table.add_row("/query <sql>", "Read-only SQL (SELECT/WITH). e.g. /query sqlite:///data.db \"SELECT ...\"")
    table.add_row("/clear", "Clear screen and reset conversation history")
    table.add_row("/compact", "Compact conversation context to save tokens")
    table.add_row("/context", "Display active session context, branch, and token stats")
    table.add_row("/model", "Interactive model picker (arrow keys, Enter to select) or /model <name>")
    table.add_row("/theme", "Re-pick UI theme (Obsidian or ANSI 16-color)")
    table.add_row("/setup", "Re-run first-time setup (theme + model picker)")
    table.add_row("/doctor", "Run full environment and API key diagnostic health check")
    table.add_row("/init", "Generate DATAMATE.md project architecture guide in workspace")
    table.add_row("/diff", "View unstaged or staged git changes")
    table.add_row("/undo", "Revert the last file modification made by DataMate")
    table.add_row("/approve", "Toggle tool execution auto-approval (safe vs autonomous)")
    table.add_row("/cost, /stats", "View session token usage and latency metrics")
    table.add_row("/review <path>", "Run automated code quality and security review")
    table.add_row("/architect <Q>", "Senior AI Engineer codebase exploration tool")
    table.add_row("/analyze <file>", "Run pipeline on dataset. Free text after the file is the goal, e.g. /analyze data.csv What drives churn?")
    table.add_row("/agents", "Display active multi-agent swarm status")
    table.add_row("/exit, /quit", "Exit the terminal session")

    console.print(table)
    console.print(Panel(
        "[bold]Autonomous Tools:[/bold] DataMate automatically executes [cyan]read_file[/cyan], [cyan]write_file[/cyan], "
        "[cyan]edit_file[/cyan], [cyan]list_dir[/cyan], [cyan]grep_search[/cyan], [cyan]find_files[/cyan], [cyan]run_command[/cyan], "
        "and [cyan]rag_search[/cyan] when you give it natural language instructions.",
        border_style="dim"
    ))
    console.print()


# Every slash command the REPL dispatches. Used for unambiguous prefix expansion
# (e.g. /anal -> /analyze, /q -> /quit) so you rarely have to type the full name.
_SLASH_COMMANDS: List[str] = [
    "/exit", "/quit",
    "/schema", "/query", "/help", "/open",
    "/clear", "/compact", "/context", "/model", "/theme",
    "/setup", "/doctor", "/init", "/diff", "/undo",
    "/approve", "/auto-approve",
    "/cost", "/stats",
    "/review", "/architect", "/analyze", "/agents", "/memory",
]


def _resolve_slash_prefix(cmd: str) -> str:
    """Resolve an unambiguous slash-command prefix to its full command.

    `/anal` -> `/analyze`. Returns `cmd` unchanged when it is already exact,
    ambiguous (matches more than one command), or matches nothing.
    """
    if not cmd.startswith("/"):
        return cmd
    matches = [c for c in _SLASH_COMMANDS if c.startswith(cmd)]
    if len(matches) == 1:
        return matches[0]
    return cmd


# =====================================================================
# 9. INTERACTIVE REPL & DIRECT PROMPT EXECUTION
# =====================================================================

def execute_agent_prompt(prompt: str, auto_approve: bool = False, model: Optional[str] = None):
    """Executes a single prompt through the agent engine non-interactively."""
    agent = DataMateAgentEngine(auto_approve=auto_approve, model_override=model)
    agent.execute_prompt(prompt)


def interactive_mode(auto_approve: bool = False, model: Optional[str] = None):
    """Main interactive terminal loop matching Claude Code and agy."""
    state = load_state()
    if not state.get("onboarded"):
        state = run_onboarding(console=console)
    theme = state.get("theme", "obsidian")
    palette = theme_palette(theme)

    active_model = model or state.get("model") or "nvidia/nemotron-3.5-super-vl-120b-a12b"
    agent = DataMateAgentEngine(auto_approve=auto_approve, model_override=active_model)

    show_welcome()

    # Style and history
    history_file = Path.home() / ".datamate" / "history"
    history_file.parent.mkdir(parents=True, exist_ok=True)

    session = PromptSession(
        history=FileHistory(str(history_file)),
        completer=DataMateCompleter(),
        style=Style.from_dict(theme_style(theme)),
    )

    def get_bottom_toolbar():
        import shutil

        base = f"bg:{palette['bg']} {palette['fg']}"
        accent = f"bg:{palette['bg']} bold {palette['accent']}"
        left = [
            (accent, " [Ctrl+C]"), (base, " Exit  "),
            (accent, "[Tab]"), (base, " Autocomplete  "),
            (accent, "[/]"), (base, " Commands  "),
            (accent, "[?]"), (base, " Help"),
        ]
        right = "[DataMate CLI] "
        try:
            width = shutil.get_terminal_size((80, 24)).columns
        except Exception:
            width = 80
        used = sum(len(text) for _, text in left)
        pad = max(1, width - used - len(right))
        return left + [(base, " " * pad), (accent, right)]

    while True:
        try:
            user_input = session.prompt("DataMate ❯ ", bottom_toolbar=get_bottom_toolbar).strip()

            if not user_input:
                continue

            # Bare "?" is the help shortcut advertised in the status bar
            if user_input.strip() == "?":
                show_help()
                continue

            # Check exit
            if user_input.lower() in ("/exit", "exit", "/quit", "quit"):
                console.print("[dim]Session terminated. Goodbye![/dim]")
                break

            # Handle slash commands
            if user_input.startswith("/"):
                parts = user_input.split(" ", 1)
                cmd = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""

                # Unambiguous prefix expansion: /anal -> /analyze, /q -> /quit, etc.
                resolved = _resolve_slash_prefix(cmd)
                was_expanded = resolved != cmd
                if was_expanded:
                    console.print(f"[dim]Expanding {cmd} → {resolved}[/dim]")
                    cmd = resolved

                if cmd in ("/exit", "/quit"):
                    console.print("[dim]Session terminated. Goodbye![/dim]")
                    break
                elif cmd == "/schema":
                    if not arg:
                        if was_expanded:
                            continue
                        console.print("[yellow]Usage: /schema <file.csv|parquet|xlsx|sqlite-db>[/yellow]")
                        continue
                    show_schema(arg)
                    continue
                elif cmd == "/query":
                    conn, sql = parse_query_args(arg)
                    run_query(conn, sql)
                    continue
                elif cmd == "/help":
                    show_help()
                    continue
                elif cmd == "/open":
                    if not arg:
                        if was_expanded:
                            continue
                        console.print("[yellow]Usage: /open <path>[/yellow]")
                        continue
                    try:
                        safe_path = validate_workspace_file(arg)
                    except FileSafetyError as exc:
                        console.print(f"[red]Error: {exc}[/red]")
                        continue
                    out = tool_read_file(path=str(safe_path), start_line=1, limit=40)
                    if out.startswith("Error"):
                        console.print(f"[red]{out}[/red]")
                    else:
                        console.print(Panel(Text(out), title=f"[dim]{arg} (first 40 lines)[/dim]", border_style="dim"))
                    continue
                elif cmd == "/check":
                    if not arg:
                        console.print("[yellow]Usage: /check <file>[/yellow]")
                        continue
                    from backend.cli.commands.check import check as check_file
                    check_file(arg)
                    continue
                elif cmd == "/clear":
                    console.clear()
                    agent.clear()
                    show_welcome()
                    continue
                elif cmd == "/compact":
                    agent.compact_history()
                    continue
                elif cmd == "/context":
                    summary = agent.get_context_summary()
                    console.print(Panel(
                        f"Active Workspace: [cyan]{summary['workspace']}[/cyan]\n"
                        f"Active Model: [magenta]{summary['model']}[/magenta]\n"
                        f"Git Branch: [bold green]{summary['branch']}[/bold green]\n"
                        f"History Turns: [yellow]{summary['history_turns']}[/yellow]\n"
                        f"Estimated Tokens Used: [yellow]~{summary['estimated_tokens']}[/yellow]\n"
                        f"Tool Calls Executed: [green]{summary['tool_calls']}[/green]\n"
                        f"Files Modified: [cyan]{summary['files_modified']}[/cyan]\n"
                        f"Auto-Approve: [{'green' if summary['auto_approve'] else 'yellow'}]{summary['auto_approve']}[/]\n"
                        f"Session Duration: [dim]{summary['session_duration_sec']}s[/dim]",
                        title="[bold cyan]Context State[/bold cyan]",
                        border_style="cyan"
                    ))
                    continue
                elif cmd == "/model":
                    if arg:
                        active_model = arg
                        agent.model_override = arg
                        note_model_used(arg)
                        console.print(f"[bold green]✓ Switched active model to:[/bold green] [magenta]{active_model}[/magenta]")
                    else:
                        chosen = select_model_interactive(agent.get_active_model())
                        if chosen:
                            active_model = chosen
                            agent.model_override = chosen
                            note_model_used(chosen)
                            console.print(f"[bold green]✓ Switched active model to:[/bold green] [magenta]{chosen}[/magenta]")
                        else:
                            console.print("[dim]Model unchanged.[/dim]")
                    continue
                elif cmd == "/theme":
                    chosen = select_theme_interactive()
                    if chosen:
                        state = load_state()
                        state["theme"] = chosen
                        save_state(state)
                        console.print(f"[bold green]✓ Theme set to:[/bold green] {chosen} — restart datamate to apply it to this window.")
                    else:
                        console.print("[dim]Theme unchanged.[/dim]")
                    continue
                elif cmd == "/setup":
                    state = run_onboarding(console=console)
                    theme = state.get("theme", "obsidian")
                    agent.model_override = state.get("model") or active_model
                    active_model = agent.model_override
                    console.print(f"[dim]Model is active now; theme '{theme}' applies on restart.[/dim]")
                    continue
                elif cmd == "/doctor":
                    run_diagnostics()
                    continue
                elif cmd == "/init":
                    initialize_project_context()
                    continue
                elif cmd == "/diff":
                    diff_output = tool_view_diff()
                    console.print(Panel(Syntax(diff_output, "diff", theme="monokai", line_numbers=False) if diff_output != "No git changes detected." else Text(diff_output), title="[cyan]Git Diff[/cyan]", border_style="cyan"))
                    continue
                elif cmd == "/undo":
                    ok, msg = backup_mgr.undo_last()
                    color = "green" if ok else "yellow"
                    console.print(f"[{color}]{msg}[/{color}]")
                    continue
                elif cmd in ("/approve", "/auto-approve"):
                    agent.auto_approve = not agent.auto_approve
                    status_text = "[bold green]ON (Autonomous Mode)[/bold green]" if agent.auto_approve else "[bold yellow]OFF (Safe Confirmation Mode [y/n/a])[/bold yellow]"
                    console.print(f"Tool Auto-Approval: {status_text}")
                    continue
                elif cmd in ("/cost", "/stats"):
                    summary = agent.get_context_summary()
                    console.print(Panel(
                        f"Total Turns: [bold white]{summary['history_turns']}[/bold white]\n"
                        f"Tool Executions: [bold green]{summary['tool_calls']}[/bold green]\n"
                        f"Files Modified: [bold cyan]{len(summary['files_modified'])}[/bold cyan] ({', '.join(summary['files_modified']) if summary['files_modified'] else 'None'})\n"
                        f"Estimated Session Tokens: [bold yellow]~{summary['estimated_tokens']}[/bold yellow]\n"
                        f"Session Elapsed: [dim]{summary['session_duration_sec']}s[/dim]",
                        title="[bold magenta]Session Statistics[/bold magenta]",
                        border_style="magenta"
                    ))
                    continue
                elif cmd == "/agents":
                    console.print("[bold red]Active Syntera Multi-Agent Swarm:[/bold red]")
                    console.print("  1. DataMateAgent (Router & Data Engineer)")
                    console.print("  2. FeatureEngineeringAgent (Optimization)")
                    console.print("  3. ModelEvaluationAgent (Scoring & Validation)")
                    console.print("  4. CodeQualityAgent (Review & Security)")
                    console.print("  5. SeniorArchitectAgent (Codebase Intelligence)")
                    continue
                elif cmd == "/review":
                    target = arg or "."
                    _run_datamate(["review", target])
                    continue
                elif cmd == "/architect":
                    if not arg:
                        console.print("[yellow]Usage: /architect <your question about codebase>[/yellow]")
                    else:
                        _run_datamate(["architect", arg])
                    continue
                elif cmd == "/analyze":
                    if not arg:
                        if was_expanded:
                            continue
                        console.print("[yellow]Usage: /analyze <file> [--target col] [more text = goal][/yellow]")
                        console.print("[dim]   /analyze data.csv What drives customer churn?   (free text after the file is the goal)[/dim]")
                        continue
                    files, flags, goal = _parse_analyze_args(arg)
                    has_source_flag = any(f.split("=")[0] in ("--source", "--compare", "--dataset", "--repo", "--endpoint", "--query") for f in flags)
                    if not files and not has_source_flag:
                        console.print("[yellow]Please provide a dataset file path (or --source/--compare/...). Example: /analyze data.csv What drives churn?[/yellow]")
                        continue
                    cmd_args = ["analyze", *files, *flags]
                    if goal:
                        cmd_args += ["--goal", goal]
                    _run_datamate(cmd_args)
                    continue
                elif cmd == "/memory":
                    _run_datamate(["memory", "show"])
                    continue
                else:
                    # Pass other commands through to datamate CLI (no shell)
                    _run_datamate([cmd[1:], *_split_repl_args(arg)])
                    continue

            # Fallback for natural language agent prompt
            agent.execute_prompt(user_input)

        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Session ended. Goodbye![/dim]")
            break


# =====================================================================
# 10. SUBMODULE EXPORTS (agent_tools, agent_engine, agent_completer)
# =====================================================================

def _register_submodules():
    import types
    # 1. agent_tools
    tools_mod = types.ModuleType("backend.cli.agent_tools")
    for name in [
        "FileBackupManager", "backup_mgr", "tool_read_file", "tool_write_file",
        "tool_edit_file", "tool_list_dir", "tool_grep_search", "tool_find_files",
        "tool_run_command", "tool_view_diff", "tool_rag_search",
        "tool_check_dataset_cache", "tool_acquire_dataset", "tool_run_dataset_eda",
        "dispatch_tool", "normalize_tool_call", "IGNORE_PATTERNS", "DATAMATE_VERSION"
    ]:
        setattr(tools_mod, name, globals().get(name))
    tools_mod.__file__ = __file__
    sys.modules["backend.cli.agent_tools"] = tools_mod
    sys.modules["agent_tools"] = tools_mod
    sys.modules["datamate.cli.agent_tools"] = tools_mod

    # 2. agent_engine
    engine_mod = types.ModuleType("backend.cli.agent_engine")
    for name in [
        "DataMateAgentEngine", "execute_agent_prompt", "interactive_mode",
        "show_welcome", "show_help", "run_diagnostics", "initialize_project_context"
    ]:
        setattr(engine_mod, name, globals().get(name))
    engine_mod.__file__ = __file__
    sys.modules["backend.cli.agent_engine"] = engine_mod
    sys.modules["agent_engine"] = engine_mod
    sys.modules["datamate.cli.agent_engine"] = engine_mod

    # 3. agent_completer
    completer_mod = types.ModuleType("backend.cli.agent_completer")
    setattr(completer_mod, "DataMateCompleter", DataMateCompleter)
    completer_mod.__file__ = __file__
    sys.modules["backend.cli.agent_completer"] = completer_mod
    sys.modules["agent_completer"] = completer_mod
    sys.modules["datamate.cli.agent_completer"] = completer_mod

    # Attach to parent package objects if available
    try:
        import backend.cli
        backend.cli.agent_tools = tools_mod
        backend.cli.agent_engine = engine_mod
        backend.cli.agent_completer = completer_mod
    except Exception:
        pass

    try:
        import datamate
        import datamate.cli
        datamate.cli.agent_tools = tools_mod
        datamate.cli.agent_engine = engine_mod
        datamate.cli.agent_completer = completer_mod
    except Exception:
        pass


_register_submodules()


if __name__ == "__main__":
    interactive_mode()

