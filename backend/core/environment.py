"""Environment Intelligence Layer for DataMate.

Detects operating system, active shell, working directory, Python runtime,
terminal executables, package managers, Git/Kaggle availability, and credential
availability (boolean presence only — never credential values).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import sys
from typing import Any, Dict, List, Optional


_UNIX_ONLY_BINARIES = {
    "ls",
    "pwd",
    "which",
    "head",
    "tail",
    "cat",
    "rm",
    "touch",
    "cp",
    "mv",
    "chmod",
    "chown",
    "ln",
    "sed",
    "awk",
    "grep",
    "wc",
    "unzip",
}

_SENSITIVE_ENV_VARS = (
    "NVIDIA_API_KEY",
    "NGC_API_KEY",
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "KAGGLE_API_TOKEN",
    "OPENAI_API_KEY",
    "HF_TOKEN",
)


def redact_secrets(text: str) -> str:
    """Scrubs API keys, tokens, and credential assignments from text."""
    if not text:
        return text
    redacted = re.sub(r"nvapi-[A-Za-z0-9_\-]+", "[REDACTED_NVIDIA_KEY]", text)
    redacted = re.sub(
        r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}",
        r"\1[REDACTED_TOKEN]",
        redacted,
    )
    redacted = re.sub(
        r"(?i)((?:NVIDIA_API_KEY|NGC_API_KEY|KAGGLE_KEY|KAGGLE_API_TOKEN|OPENAI_API_KEY|HF_TOKEN|API_KEY|PASSWORD|SECRET)\s*[=:]\s*)([\"']?)[^\s\"',;\}]+([\"']?)",
        r"\1\2[REDACTED]\3",
        redacted,
    )
    return redacted


def _find_executable(names: List[str], extra_dirs: Optional[List[Path]] = None) -> Optional[str]:
    """Cross-platform executable lookup without invoking shell `which`."""
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    if extra_dirs:
        exts = ("", ".exe", ".cmd", ".bat") if os.name == "nt" else ("",)
        for directory in extra_dirs:
            if not directory.exists():
                continue
            for name in names:
                for ext in exts:
                    candidate = directory / f"{name}{ext}"
                    if candidate.is_file():
                        return str(candidate)
    return None


def _is_wsl() -> bool:
    """Detects whether execution is running inside WSL."""
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    if platform.system() == "Linux":
        try:
            proc_version = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
            return "microsoft" in proc_version or "wsl" in proc_version
        except OSError:
            return False
    return False


def detect_active_shell(
    os_name: Optional[str] = None,
    shell_override: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> str:
    """Classifies active shell into Windows CMD, Windows PowerShell, Linux Bash, or WSL Ubuntu."""
    if shell_override:
        return shell_override

    env_map = env if env is not None else os.environ
    current_os = os_name or platform.system()

    if current_os == "Windows":
        # PowerShell exposes PSModulePath (with PowerShell segments) or PSEdition / PROMPT hints
        ps_edition = env_map.get("PSEdition", "")
        ps_mod_path = env_map.get("PSModulePath", "")
        term_program = env_map.get("TERM_PROGRAM", "").lower()
        shell_env = env_map.get("SHELL", "").lower()
        if "bash" in shell_env:
            return "Windows Git Bash"
        if ps_edition or "powershell" in ps_mod_path.lower() or "pwsh" in term_program:
            # Verify whether PROMPT (CMD-specific) or PowerShell prompt is active
            if not env_map.get("PROMPT") or ps_edition:
                return "Windows PowerShell"
        # Default safe Windows assumption when launched via cmd.exe / .cmd wrappers
        if env_map.get("COMSPEC", "").lower().endswith("cmd.exe"):
            return "Windows CMD"
        return "Windows PowerShell" if ps_mod_path else "Windows CMD"

    if current_os == "Linux":
        distro = env_map.get("WSL_DISTRO_NAME", "")
        if _is_wsl() or distro:
            return f"WSL {distro}" if distro else "WSL Ubuntu"
        shell_path = env_map.get("SHELL", "")
        if "zsh" in shell_path:
            return "Linux Zsh"
        return "Linux Bash"

    shell_path = env_map.get("SHELL", "")
    if shell_path:
        return f"{current_os} {Path(shell_path).name}"
    return current_os


@dataclass
class EnvironmentInfo:
    """Structured snapshot of the local runtime environment."""

    os_name: str
    os_release: str
    os_version: str
    architecture: str
    is_windows: bool
    is_wsl: bool
    active_shell: str
    cwd: str
    python_executable: str
    python_version: str
    terminal_executables: Dict[str, Optional[str]] = field(default_factory=dict)
    package_managers: Dict[str, Optional[str]] = field(default_factory=dict)
    git_available: bool = False
    git_path: Optional[str] = None
    kaggle_cli_available: bool = False
    kaggle_cli_path: Optional[str] = None
    kagglehub_available: bool = False
    env_availability: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Returns a JSON-serializable dict (never contains credential values)."""
        return asdict(self)

    def format_ux_block(self) -> str:
        """Renders the concise [ENVIRONMENT] terminal status block."""
        os_label = f"{self.os_name} {self.os_release}".strip()
        lines = [
            "[ENVIRONMENT]",
            f"{os_label} detected.",
            f"Active shell: {self.active_shell}.",
            f"Working directory: {self.cwd}",
            f"Python: Available ({self.python_version} at {self.python_executable}).",
            f"Kaggle CLI: {'Available' if self.kaggle_cli_available else 'Unavailable'}"
            + (f" | kagglehub: Available." if self.kagglehub_available else "."),
            f"Git: {'Available' if self.git_available else 'Unavailable'}.",
        ]
        return "\n".join(lines)

    def format_prompt_context(self) -> str:
        """Returns compact cross-platform guidance to inject into agent system prompts."""
        installed_pm = [k for k, v in self.package_managers.items() if v]
        avail_terms = [k for k, v in self.terminal_executables.items() if v]
        cred_flags = [f"{k}={'SET' if v else 'UNSET'}" for k, v in self.env_availability.items()]
        rules = [
            f"- Never emit Unix/Bash commands (ls, pwd, which, head, tail, cat, rm -rf, unzip) when Active Shell is {self.active_shell}."
            if self.is_windows and "bash" not in self.active_shell.lower()
            else "- Only emit commands valid for the active shell shown above.",
            f"- Always invoke Python using exact path: \"{self.python_executable}\" instead of assuming `python` or `python3`.",
            "- Prefer DataMate structured tools (read_file, write_file, edit_file, list_dir, grep_search, find_files) and Python stdlib (pathlib, zipfile, shutil, pandas) over shell text pipelines.",
            "- Never print, log, or write environment variable secrets or Kaggle credentials into files or reports.",
        ]
        return "\n".join(
            [
                f"- OS: {self.os_name} {self.os_release} ({self.architecture})",
                f"- Active Shell: {self.active_shell}",
                f"- Working Directory: {self.cwd}",
                f"- Python Executable: {self.python_executable} (v{self.python_version})",
                f"- Terminal Executables: {', '.join(avail_terms) if avail_terms else 'none'}",
                f"- Package Managers: {', '.join(installed_pm) if installed_pm else 'none'}",
                f"- Git Available: {self.git_available}",
                f"- Kaggle CLI Available: {self.kaggle_cli_available} (kagglehub: {self.kagglehub_available})",
                f"- Credential Availability (presence only): {', '.join(cred_flags)}",
                "CROSS-PLATFORM EXECUTION RULES:",
                *rules,
            ]
        )


def detect_environment(
    cwd: Optional[str] = None,
    shell_override: Optional[str] = None,
) -> EnvironmentInfo:
    """Detects live OS, active shell, executables, tools, and safe env presence."""
    os_name = platform.system()
    os_release = platform.release()
    os_version = platform.version()
    architecture = platform.machine()
    is_windows = os_name == "Windows"
    wsl = _is_wsl()
    active_shell = detect_active_shell(os_name=os_name, shell_override=shell_override)
    resolved_cwd = str(Path(cwd).resolve() if cwd else Path.cwd().resolve())

    py_exe = sys.executable
    py_ver = platform.python_version()
    py_dir = Path(py_exe).resolve().parent
    extra_dirs = [py_dir, py_dir / "Scripts"] if is_windows else [py_dir]

    terminal_executables = {
        "cmd": _find_executable(["cmd"], extra_dirs) if is_windows else None,
        "powershell": _find_executable(["powershell"], extra_dirs) if is_windows else None,
        "pwsh": _find_executable(["pwsh"], extra_dirs),
        "bash": _find_executable(["bash"], extra_dirs),
        "wsl": _find_executable(["wsl"], extra_dirs) if is_windows else None,
    }

    package_managers = {
        "pip": _find_executable(["pip", "pip3"], extra_dirs),
        "uv": _find_executable(["uv"], extra_dirs),
        "conda": _find_executable(["conda"], extra_dirs),
        "poetry": _find_executable(["poetry"], extra_dirs),
        "npm": _find_executable(["npm"], extra_dirs),
        "bun": _find_executable(["bun"], extra_dirs),
    }

    git_path = _find_executable(["git"], extra_dirs)
    kaggle_path = _find_executable(["kaggle"], extra_dirs)

    import importlib.util

    kagglehub_available = importlib.util.find_spec("kagglehub") is not None

    env_availability: Dict[str, bool] = {}
    for var in _SENSITIVE_ENV_VARS:
        val = os.environ.get(var, "")
        env_availability[var] = bool(val and val.strip())

    # Check standard Kaggle credentials file without reading secret content
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    env_availability["KAGGLE_JSON_FILE"] = kaggle_json.is_file()
    env_availability["LOCALAPPDATA"] = bool(os.environ.get("LOCALAPPDATA"))

    return EnvironmentInfo(
        os_name=os_name,
        os_release=os_release,
        os_version=os_version,
        architecture=architecture,
        is_windows=is_windows,
        is_wsl=wsl,
        active_shell=active_shell,
        cwd=resolved_cwd,
        python_executable=py_exe,
        python_version=py_ver,
        terminal_executables=terminal_executables,
        package_managers=package_managers,
        git_available=git_path is not None,
        git_path=git_path,
        kaggle_cli_available=kaggle_path is not None,
        kaggle_cli_path=kaggle_path,
        kagglehub_available=kagglehub_available,
        env_availability=env_availability,
    )


def validate_command_for_environment(command: str, env: EnvironmentInfo) -> Optional[str]:
    """Returns an actionable error string if a command uses unsupported Linux shell syntax on Windows."""
    if not env.is_windows or "bash" in env.active_shell.lower():
        return None

    stripped = command.strip()
    if not stripped:
        return None

    # Split chained commands on &&, ||, ;, | outside quoted Python one-liners cleanly
    first_line = stripped.splitlines()[0].strip()
    try:
        tokens = shlex.split(first_line, posix=False)
    except ValueError:
        tokens = first_line.split()

    if not tokens:
        return None

    head_cmd = Path(tokens[0].strip("\"'")).name.lower()
    # Allow running python / script / cmd / powershell explicitly
    if head_cmd in ("python", "python.exe", "python3", "py", "pytest", "git", "kaggle", "pip", "uv", "powershell", "pwsh", "cmd"):
        return None

    # Check if command or chained segments invoke Unix-only utilities on Windows CMD/PowerShell
    segments = re.split(r"\s*(?:&&|\|\||;|\|)\s*", stripped)
    bad_cmds: List[str] = []
    for seg in segments:
        seg_tokens = seg.strip().split()
        if not seg_tokens:
            continue
        cmd_tok = Path(seg_tokens[0].strip("\"'")).name.lower()
        if cmd_tok in ("python", "python.exe", "python3", "py") and len(seg_tokens) > 1:
            break
        if cmd_tok in _UNIX_ONLY_BINARIES:
            # In Windows PowerShell some aliases like ls/cat exist, but mission explicitly requires
            # rejecting unsupported Linux shell commands instead of assuming Linux shell tools.
            if env.active_shell == "Windows CMD" or cmd_tok in {"pwd", "which", "head", "tail", "touch", "chmod", "chown", "ln", "sed", "awk", "grep", "wc", "unzip", "ls", "cat"}:
                bad_cmds.append(cmd_tok)

    if bad_cmds:
        joined = ", ".join(dict.fromkeys(bad_cmds))
        return (
            f"Blocked unsupported Linux shell command(s) [{joined}] under {env.active_shell}. "
            f"Use DataMate tools (list_dir, read_file, grep_search, find_files) or \"{env.python_executable}\" instead."
        )
    return None
