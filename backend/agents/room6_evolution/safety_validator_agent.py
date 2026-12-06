"""
Room 6 (Evolution & Creation) - Agent 6.4 (Agent 29): Safety Validator Agent
Static AST security gate for any generated or candidate Python code.
Blocks:
1. Syntax errors
2. Shell/system execution and dangerous builtins (os.system, subprocess, eval, exec, __import__, os.environ)
3. Network calls outside an explicit domain allowlist
4. File writes outside the project's `outputs/` directory (or path traversal `..`)
Reuses ValidationSuite from backend/orchestration/agent_creator.py and extends it with
allowlisted network and `outputs/` folder write-boundary checks.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import ast
import re
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.orchestration.agent_creator import ValidationSuite


class SafetyValidatorAgent(DataMateAgent):
    """
    Room 6: Static AST Code Safety Gate (Agent 6.4 / Agent 29 in Master Plan).
    Validates generated Python code before any file is saved or executed.
    """

    _SHELL_AND_SYS_MODULES = {"os", "subprocess", "sys", "shutil", "dotenv", "pty", "ctypes"}
    _NETWORK_MODULES = {"requests", "urllib", "socket", "http", "httpx", "aiohttp", "websocket"}
    _UNSAFE_CALLS = {"eval", "exec", "compile", "__import__", "system", "popen", "spawn", "fork"}
    _WRITE_METHODS = {"to_csv", "to_excel", "to_parquet", "to_json", "to_feather", "to_pickle"}

    def __init__(
        self,
        name: str = "SafetyValidatorAgent",
        role: str = "Static AST Code Safety Gate",
        room: str = "Room 6 (Evolution)",
        allowed_domains: Optional[List[str]] = None,
    ):
        super().__init__(name=name, role=role, room=room)
        self._legacy_suite = ValidationSuite()
        self.allowed_domains = [d.lower().strip() for d in (allowed_domains or []) if d.strip()]

    @staticmethod
    def _is_safe_outputs_path(path_str: str) -> bool:
        """Return True only if `path_str` is a relative path strictly inside `outputs/` without `..`."""
        cleaned = path_str.strip().replace("\\", "/")
        if not cleaned:
            return False
        if ".." in cleaned.split("/"):
            return False
        if cleaned.startswith("/") or re.match(r"^[A-Za-z]:", cleaned):
            return False
        if cleaned.startswith("./"):
            cleaned = cleaned[2:]
        return cleaned.startswith("outputs/") and len(cleaned) > len("outputs/")

    def validate_code(
        self,
        code: str,
        allowed_domains: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run static AST checks on `code` and return `{status, passed, reasons}`.
        """
        if not isinstance(code, str) or not code.strip():
            raise ValueError("SafetyValidatorAgent requires a non-empty 'code' string.")

        effective_allowlist = (
            [d.lower().strip() for d in allowed_domains if d.strip()]
            if allowed_domains is not None
            else self.allowed_domains
        )

        reasons: List[str] = []

        # 1. Syntax check
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return {
                "status": "invalid",
                "passed": False,
                "reasons": [f"SyntaxError: {exc}"],
            }

        url_literals: List[str] = []
        network_module_imported = False

        # 2. AST walk for imports, calls, attributes, and URL string literals
        for node in ast.walk(tree):
            # Collect URL literals
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value.strip()
                if val.startswith("http://") or val.startswith("https://"):
                    url_literals.append(val)

            # Check imports
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules: List[str] = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    modules.append(node.module)
                for alias in node.names:
                    if alias.name:
                        modules.append(alias.name)

                for mod in modules:
                    root_mod = mod.split(".")[0]
                    if root_mod in self._SHELL_AND_SYS_MODULES:
                        reasons.append(f"Blocked shell/system module import: '{mod}'")
                    elif root_mod in self._NETWORK_MODULES:
                        network_module_imported = True
                        if not effective_allowlist:
                            reasons.append(
                                f"Blocked network module import '{mod}' (no allowed_domains configured)"
                            )

            # Check attribute access (e.g. os.environ)
            elif isinstance(node, ast.Attribute):
                if node.attr == "environ":
                    reasons.append("Blocked access to 'environ' (secrets leak prevention)")

            # Check function and method calls
            elif isinstance(node, ast.Call):
                func_name = None
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr

                if func_name in self._UNSAFE_CALLS:
                    reasons.append(f"Blocked unsafe function call: '{func_name}'")

                # Inspect `open(file, mode=...)`
                elif func_name == "open":
                    path_arg: Optional[str] = None
                    mode_arg: str = "r"
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        path_arg = node.args[0].value
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                        mode_arg = node.args[1].value
                    for kw in node.keywords:
                        if kw.arg == "file" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            path_arg = kw.value.value
                        elif kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            mode_arg = kw.value.value

                    is_write_mode = any(ch in mode_arg for ch in ("w", "a", "x", "+"))
                    if is_write_mode:
                        if path_arg is None or not self._is_safe_outputs_path(path_arg):
                            reasons.append(
                                f"Blocked file write via open() outside 'outputs/' folder: {path_arg or '<dynamic_path>'}"
                            )
                    elif path_arg is not None and (".." in path_arg or ".env" in path_arg):
                        reasons.append(f"Blocked unsafe file read path in open(): '{path_arg}'")

                # Inspect DataFrame export calls (to_csv, to_parquet, etc.)
                elif func_name in self._WRITE_METHODS:
                    target_path: Optional[str] = None
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        target_path = node.args[0].value
                    for kw in node.keywords:
                        if kw.arg in ("path", "path_or_buf", "buf", "excel_writer", "fname") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            target_path = kw.value.value
                    if target_path is None or not self._is_safe_outputs_path(target_path):
                        reasons.append(
                            f"Blocked '{func_name}()' write outside 'outputs/' folder: {target_path or '<dynamic_path>'}"
                        )

                # Inspect Path.write_text / Path.write_bytes
                elif func_name in ("write_text", "write_bytes"):
                    reasons.append(
                        f"Blocked direct '{func_name}()' call; writes must use validated 'outputs/' paths"
                    )

        # 3. Validate URL literals against allowlist
        if network_module_imported and effective_allowlist and not url_literals:
            reasons.append(
                "Network module imported without an explicit allowlisted URL literal"
            )

        for url in url_literals:
            parsed = urlparse(url)
            host = (parsed.hostname or "").lower()
            if not effective_allowlist or not any(
                host == dom or host.endswith(f".{dom}") for dom in effective_allowlist
            ):
                reasons.append(f"Blocked network URL outside allowlist: '{url}'")

        # Deduplicate while preserving order
        unique_reasons = list(dict.fromkeys(reasons))
        passed = len(unique_reasons) == 0

        return {
            "status": "valid" if passed else "invalid",
            "passed": passed,
            "reasons": unique_reasons if not passed else ["Valid and safe"],
        }

    def execute(
        self,
        code: Optional[str] = None,
        allowed_domains: Optional[List[str]] = None,
        task: str = "Validate generated code safety via static AST analysis",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute static AST safety validation with the standard DataMateAgent envelope.
        """
        code_str = code if code is not None else kwargs.get("generated_code")
        if not isinstance(code_str, str) or not code_str.strip():
            raise ValueError("SafetyValidatorAgent requires a non-empty 'code' string.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"AST safety check ({len(code_str.splitlines())} line(s))",
        )

        verdict = self.validate_code(code=code_str, allowed_domains=allowed_domains)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output_payload = {
            "status": verdict["status"],
            "passed": verdict["passed"],
            "reasons": verdict["reasons"],
        }

        log.status = "SUCCESS"
        log.output = f"Safety check status={verdict['status']} (passed={verdict['passed']})"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output_payload,
            "passed": verdict["passed"],
            "reasons": verdict["reasons"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
