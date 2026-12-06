"""Isolated pytest verification for AutonomousEvolutionLoop safety controls."""

from __future__ import annotations

import concurrent.futures
import importlib.util
import inspect
from pathlib import Path
import sys

import pytest

from backend.orchestration.evolution import AutonomousEvolutionLoop


class MockOrchestrator:
    def __init__(self, response: str):
        self.response = response

    def improve_agent(self, current_code: str, current_score: float, metric: str) -> str:
        return self.response


def _run_isolated_case(tmp_path: Path, mock_response: str, fast_timeout: bool = False) -> float:
    agent_dir = tmp_path / "agents"
    agent_dir.mkdir(parents=True, exist_ok=True)

    loop = AutonomousEvolutionLoop(
        agent_name="test_safety_agent",
        orchestrator=MockOrchestrator(mock_response),
        metric="accuracy",
        max_iterations=1,
        convergence_threshold=0.01,
    )

    def _tmp_agent_path(suffix: str = "") -> str:
        return str(agent_dir / f"{loop.agent_name}{suffix}.py")

    def _tmp_load_agent(suffix: str = ""):
        file_path = Path(_tmp_agent_path(suffix))
        mod_name = f"tmp_{loop.agent_name}{suffix}"
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        for _name, obj in inspect.getmembers(mod, inspect.isclass):
            if obj.__module__ == mod_name and hasattr(obj, "execute"):
                return obj()
        raise ImportError(f"No valid agent class with execute() found in {file_path}")

    loop._get_agent_path = _tmp_agent_path  # type: ignore[method-assign]
    loop._load_agent = _tmp_load_agent  # type: ignore[method-assign]

    if fast_timeout:
        def _fast_timeout_eval(code: str, *args, **kwargs) -> float:
            loop._write_agent_code(code, "_candidate")
            cand_path = Path(loop._get_agent_path("_candidate"))
            try:
                agent = loop._load_agent("_candidate")
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                future = executor.submit(agent.execute, *args, **kwargs)
                try:
                    return future.result(timeout=0.3)
                except concurrent.futures.TimeoutError:
                    return -float("inf")
                finally:
                    executor.shutdown(wait=False)
            finally:
                cand_path.unlink(missing_ok=True)

        loop._evaluate_candidate = _fast_timeout_eval  # type: ignore[method-assign]

    dummy_baseline = "class DummyAgent:\n    def execute(self, dataset, target_col=None):\n        return -50.0\n"
    Path(loop._get_agent_path()).write_text(dummy_baseline, encoding="utf-8")

    final_score, _ = loop.run(dataset=[], target_col=None)
    return final_score


@pytest.mark.parametrize(
    "mock_response,expected_score,fast_timeout",
    [
        ("class DummyAgent:\n    def execute(self, dataset, target_col=None):\n        return -0.0", -0.0, False),
        ("class DummyAgent:\n    def execute(self, dataset, target_col=None):\n        return -100.0", -50.0, False),
        ("class DummyAgent\n    def execute(self, dataset, target_col=None):\n        return 0", -50.0, False),
        ("import os\nclass DummyAgent:\n    def execute(self, dataset, target_col=None):\n        os.environ.get('KEY')\n        return 0", -50.0, False),
        ("class DummyAgent:\n    def execute(self, dataset, target_col=None):\n        while True: pass", -50.0, True),
    ],
)
def test_evolution_safety_isolation_and_rollback(tmp_path: Path, mock_response: str, expected_score: float, fast_timeout: bool):
    final_score = _run_isolated_case(tmp_path, mock_response, fast_timeout=fast_timeout)
    assert final_score == expected_score
