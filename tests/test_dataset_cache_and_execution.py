"""Automated verification suite for Phases 1-7:
- Environment Intelligence Layer (Windows/PowerShell/Bash/WSL, command validation)
- Persistent Dataset Cache & Recovery (6 states, normalization, separate workspaces)
- Task Execution Lifecycle, Completion Gate, Scope Control, Partial Failure Recovery
- Real CMAPSS FD001 EDA verification (pandas + charts + report, no unsolicited PDF)
- Secret safety (no credential leakage in environment, logs, manifests, or reports)
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from backend.cli import repl
from backend.core.cmapss_eda import inspect_dataset_directory, run_cmapss_eda
from backend.core.dataset_cache import (
    DatasetState,
    PersistentDatasetCache,
)
from backend.core.environment import (
    EnvironmentInfo,
    detect_active_shell,
    detect_environment,
    redact_secrets,
    validate_command_for_environment,
)
from backend.core.task_engine import (
    CompletionGateError,
    TaskExecutionEngine,
    TaskExecutionState,
    TaskStage,
    validate_completion_gate,
)


def _generate_sample_cmapss_rows(num_engines: int = 3, cycles_per_engine: int = 12, seed_offset: int = 0) -> str:
    """Builds valid 26-column space-separated CMAPSS text lines."""
    lines = []
    for unit in range(1, num_engines + 1):
        for cycle in range(1, cycles_per_engine + 1):
            op1 = 0.001 * (unit + seed_offset) + 0.0002 * cycle
            op2 = -0.0001 * cycle
            op3 = 100.0
            sensors = []
            for s_idx in range(1, 22):
                if s_idx in (1, 5, 10, 16, 18, 19):
                    # Realistic near-constant CMAPSS sensors
                    val = 518.67 + s_idx * 0.1
                else:
                    val = 500.0 + s_idx * 10.0 + (cycle * 0.35) + (unit * 0.5)
                sensors.append(f"{val:.4f}")
            row = [str(unit), str(cycle), f"{op1:.4f}", f"{op2:.4f}", f"{op3:.4f}"] + sensors
            lines.append(" ".join(row))
    return "\n".join(lines) + "\n"


def _populate_cmapss_folder(target_dir: Path) -> Path:
    """Creates realistic CMAPSS folder contents matching C:\\Users\\TONY\\temp_nasa\\CMaps structure."""
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "readme.txt").write_text(
        "NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set.\n"
        "26 columns: unit_number, time_in_cycles, op_setting_1..3, sensor_1..21.\n",
        encoding="utf-8",
    )
    (target_dir / "train_FD001.txt").write_text(
        _generate_sample_cmapss_rows(num_engines=4, cycles_per_engine=15),
        encoding="utf-8",
    )
    (target_dir / "test_FD001.txt").write_text(
        _generate_sample_cmapss_rows(num_engines=4, cycles_per_engine=8, seed_offset=2),
        encoding="utf-8",
    )
    (target_dir / "RUL_FD001.txt").write_text("112\n98\n69\n82\n", encoding="utf-8")
    (target_dir / "train_FD002.txt").write_text(
        _generate_sample_cmapss_rows(num_engines=5, cycles_per_engine=10, seed_offset=5),
        encoding="utf-8",
    )
    (target_dir / "test_FD002.txt").write_text(
        _generate_sample_cmapss_rows(num_engines=5, cycles_per_engine=6, seed_offset=7),
        encoding="utf-8",
    )
    (target_dir / "RUL_FD002.txt").write_text("45\n60\n75\n90\n105\n", encoding="utf-8")
    return target_dir


def _build_cmapss_zip(zip_path: Path, stage_dir: Path) -> Path:
    _populate_cmapss_folder(stage_dir)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(stage_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=f"CMaps/{file_path.name}")
    return zip_path


def _make_mock_downloader(tmp_path: Path, calls: list):
    def _downloader(dataset_id: str, cache_dir: Path, env_info) -> Path:
        calls.append(dataset_id)
        stage_dir = tmp_path / f"_staging_{len(calls)}"
        archive_path = cache_dir / f"{dataset_id.split('/')[-1]}.zip"
        return _build_cmapss_zip(archive_path, stage_dir)

    return _downloader


def test_a_first_download_creates_cache_and_manifest(tmp_path: Path):
    calls = []
    cache = PersistentDatasetCache(
        cache_root=tmp_path / "cache",
        workspace_root=tmp_path / "workspaces",
        known_local_paths={},
        downloader=_make_mock_downloader(tmp_path, calls),
    )

    result = cache.resolve_or_acquire("Download Kaggle dataset behrad3d/nasa-cmaps")

    assert len(calls) == 1
    assert result.state == DatasetState.COMPLETE_AND_VALID
    assert result.download_required is True
    assert result.reused is False
    assert result.manifest_path.exists()
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["source"] == "kaggle"
    assert manifest["dataset_id"] == "behrad3d/nasa-cmaps"
    assert manifest["download_status"] == "complete"
    assert manifest["extraction_status"] == "complete"
    assert manifest["integrity_verified"] is True
    assert manifest["file_count"] >= 7
    assert (result.local_path / "CMaps" / "train_FD001.txt").is_file() or (result.local_path / "train_FD001.txt").is_file()


def test_b_repeated_request_reuses_cache_without_redownload(tmp_path: Path):
    calls = []
    cache = PersistentDatasetCache(
        cache_root=tmp_path / "cache",
        workspace_root=tmp_path / "workspaces",
        known_local_paths={},
        downloader=_make_mock_downloader(tmp_path, calls),
    )

    first = cache.resolve_or_acquire("Download Kaggle dataset behrad3d/nasa-cmaps")
    second = cache.resolve_or_acquire("Download Kaggle dataset behrad3d/nasa-cmaps")

    assert len(calls) == 1
    assert first.download_required is True
    assert second.state == DatasetState.COMPLETE_AND_VALID
    assert second.download_required is False
    assert second.reused is True
    assert second.local_path == first.local_path


def test_c_similar_natural_language_requests_deduplicate_and_preserve_cache_on_workspace_cleanup(tmp_path: Path):
    calls = []
    cache = PersistentDatasetCache(
        cache_root=tmp_path / "cache",
        workspace_root=tmp_path / "workspaces",
        known_local_paths={},
        downloader=_make_mock_downloader(tmp_path, calls),
    )

    prompts = [
        "Download behrad3d/nasa-cmaps.",
        "Get NASA CMAPSS from Kaggle.",
        "Download the NASA CMAPSS dataset.",
        "Analyze behrad3d/nasa-cmaps.",
    ]
    results = [cache.resolve_or_acquire(p) for p in prompts]

    assert len(calls) == 1
    assert all(r.ref.source == "kaggle" and r.ref.dataset_id == "behrad3d/nasa-cmaps" for r in results)
    assert results[0].reused is False
    assert all(r.reused is True and r.download_required is False for r in results[1:])

    # Workspace cleanup must NEVER delete the cached dataset
    ws = cache.create_workspace("cleanup-check")
    (ws / "temp_script.py").write_text("print('temp')", encoding="utf-8")
    (ws / "FD001_eda_report.md").write_text("# Report", encoding="utf-8")
    cache.cleanup_workspace(ws, keep_reports=True)
    assert not (ws / "temp_script.py").exists()
    assert (ws / "FD001_eda_report.md").exists()
    cache.cleanup_workspace(ws, keep_reports=False)
    assert not ws.exists()

    # Cache remains completely intact after workspace deletion
    after_cleanup = cache.inspect_dataset("Analyze behrad3d/nasa-cmaps")
    assert after_cleanup.state == DatasetState.COMPLETE_AND_VALID


def test_d_missing_manifest_and_preexisting_local_recovery(tmp_path: Path):
    # Case 1: Pre-existing local folder (simulating C:\Users\TONY\temp_nasa\CMaps)
    existing_dir = _populate_cmapss_folder(tmp_path / "temp_nasa" / "CMaps")
    calls = []
    cache = PersistentDatasetCache(
        cache_root=tmp_path / "cache",
        workspace_root=tmp_path / "workspaces",
        known_local_paths={"kaggle:behrad3d/nasa-cmaps": [existing_dir]},
        downloader=_make_mock_downloader(tmp_path, calls),
    )

    recovered = cache.resolve_or_acquire("Download Kaggle dataset behrad3d/nasa-cmaps")
    assert len(calls) == 0
    assert recovered.state == DatasetState.COMPLETE_AND_VALID
    assert recovered.reused is True
    assert recovered.download_required is False
    assert recovered.local_path == existing_dir.resolve()
    assert recovered.manifest_path.exists()
    # Original files must remain untouched in place
    assert (existing_dir / "train_FD001.txt").is_file()

    # Case 2: Delete manifest from a cached copy -> inspect & resolve reconstructs without downloading
    recovered.manifest_path.unlink()
    inspected = cache.inspect_dataset("behrad3d/nasa-cmaps")
    assert inspected.state == DatasetState.MANIFEST_MISSING

    repaired = cache.resolve_or_acquire("behrad3d/nasa-cmaps")
    assert len(calls) == 0
    assert repaired.state == DatasetState.COMPLETE_AND_VALID
    assert repaired.manifest_path.exists()


def test_e_incomplete_download_and_unextracted_archive_recovery(tmp_path: Path):
    calls = []
    cache = PersistentDatasetCache(
        cache_root=tmp_path / "cache",
        workspace_root=tmp_path / "workspaces",
        known_local_paths={},
        downloader=_make_mock_downloader(tmp_path, calls),
    )

    # Simulate partial download marker (.part file)
    ref = cache.normalize_reference("behrad3d/nasa-cmaps")
    ds_dir = cache.cache_root / ref.source / ref.dataset_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    part_file = ds_dir / "nasa-cmaps.zip.part"
    part_file.write_bytes(b"incomplete-bytes")

    partial_state = cache.inspect_dataset("behrad3d/nasa-cmaps")
    assert partial_state.state == DatasetState.PARTIALLY_DOWNLOADED
    assert partial_state.download_required is True

    # Repair resolves by re-downloading validly once and removing stale .part
    fixed = cache.resolve_or_acquire("behrad3d/nasa-cmaps")
    assert len(calls) == 1
    assert fixed.state == DatasetState.COMPLETE_AND_VALID
    assert not part_file.exists()

    # Simulate downloaded zip not yet extracted (clear extracted files + remove manifest, keep archive)
    archive_path = ds_dir / "nasa-cmaps.zip"
    _build_cmapss_zip(archive_path, tmp_path / "stage_unextracted")
    (ds_dir / "dataset_manifest.json").unlink()
    for child in list(ds_dir.iterdir()):
        if child.name != "nasa-cmaps.zip":
            if child.is_dir():
                import shutil
                shutil.rmtree(child)
            else:
                child.unlink()

    unextracted_state = cache.inspect_dataset("behrad3d/nasa-cmaps")
    assert unextracted_state.state == DatasetState.DOWNLOADED_NOT_EXTRACTED

    extracted = cache.resolve_or_acquire("behrad3d/nasa-cmaps")
    # Must extract existing archive WITHOUT calling downloader again!
    assert len(calls) == 1
    assert extracted.state == DatasetState.COMPLETE_AND_VALID


def test_f_actual_eda_completion_gate_scope_control_and_partial_retry(tmp_path: Path):
    existing_dir = _populate_cmapss_folder(tmp_path / "temp_nasa" / "CMaps")
    cache = PersistentDatasetCache(
        cache_root=tmp_path / "cache",
        workspace_root=tmp_path / "workspaces",
        known_local_paths={"kaggle:behrad3d/nasa-cmaps": [existing_dir]},
    )

    # 1. Verify premature CompletionGate rejection when only downloaded/listed
    incomplete_state = TaskExecutionState(
        task_id="gate-test",
        query="Download behrad3d/nasa-cmaps and run EDA on FD001",
        scope="eda_only",
        requires_analysis=True,
        allow_modeling=False,
        dataset_query="behrad3d/nasa-cmaps",
        subset="FD001",
        workspace_dir=str(tmp_path / "ws_incomplete"),
    )
    incomplete_state.mark_stage_complete(TaskStage.RESOURCE_ACQUISITION, {"reused": True})
    with pytest.raises(CompletionGateError):
        validate_completion_gate(incomplete_state)

    # 2. Verify partial failure preserves RESOURCE_ACQUISITION and resume succeeds without re-acquiring
    attempts = {"count": 0}

    def flaky_eda_runner(**kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("Simulated transient pandas chart failure")
        return run_cmapss_eda(**kwargs)

    ws_retry = tmp_path / "ws_retry"
    engine = TaskExecutionEngine(cache=cache, analysis_runner=flaky_eda_runner)
    failed_state = engine.run_dataset_task(
        query=(
            "Download Kaggle dataset behrad3d/nasa-cmaps into a temp folder, "
            "inspect what files are inside without wasting disk space, sample FD001, "
            "run an exploratory analysis"
        ),
        workspace_dir=ws_retry,
    )
    assert failed_state.status == "FAILED"
    assert failed_state.failed_stage == TaskStage.EXECUTION.value
    assert TaskStage.RESOURCE_ACQUISITION.value in failed_state.completed_stages

    resumed_state = engine.resume_task(ws_retry)
    assert resumed_state.status == "COMPLETED"
    assert TaskStage.COMPLETION.value in resumed_state.completed_stages
    outputs = resumed_state.outputs
    assert outputs["subset"] == "FD001"
    assert outputs["modeling_executed"] is False
    assert outputs["train_shape"] == [60, 26]
    assert outputs["quality"]["train_missing_values"] == 0
    assert Path(outputs["summary_json_path"]).is_file()
    assert Path(outputs["report_path"]).is_file()
    assert len(outputs["charts"]) == 4
    assert all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in outputs["charts"])
    # Must NOT generate unsolicited PDFs
    assert not list(ws_retry.glob("*.pdf"))

    # Inspecting original directory yields accurate file metrics
    dir_info = inspect_dataset_directory(existing_dir)
    assert dir_info["file_count"] == 7
    assert any(f["name"] == "train_FD001.txt" for f in dir_info["files"])


def test_g_windows_compatibility_environment_detection_and_repl_gate(tmp_path: Path, monkeypatch):
    # Shell detection & blocked Unix commands on Windows CMD / PowerShell
    assert detect_active_shell(os_name="Windows", env={"COMSPEC": r"C:\Windows\System32\cmd.exe"}) == "Windows CMD"
    assert (
        detect_active_shell(
            os_name="Windows",
            env={"PSEdition": "Core", "PSModulePath": r"C:\Program Files\PowerShell\Modules"},
        )
        == "Windows PowerShell"
    )
    assert detect_active_shell(os_name="Linux", env={"WSL_DISTRO_NAME": "Ubuntu"}) == "WSL Ubuntu"
    assert detect_active_shell(os_name="Linux", env={"SHELL": "/bin/bash"}) == "Linux Bash"

    win_ps_env = detect_environment(cwd=tmp_path, shell_override="Windows PowerShell")
    assert win_ps_env.python_executable
    for bad_cmd in ("ls -la", "pwd", "which python", "head -n 5 train_FD001.txt"):
        err = validate_command_for_environment(bad_cmd, win_ps_env)
        assert err is not None and "blocked" in err.lower()

    # tool_run_command enforces environment validation on Windows PowerShell/CMD
    monkeypatch.setattr("backend.core.environment.detect_environment", lambda *a, **kw: win_ps_env)
    rc, _out, err = repl.tool_run_command("ls -la")
    assert rc != 0
    assert "blocked" in err.lower()

    # System prompt injects environment intelligence and scope/no-PDF policy
    engine = repl.DataMateAgentEngine()
    prompt_txt = engine.get_system_prompt()
    assert "ENVIRONMENT INTELLIGENCE (LIVE DETECTED):" in prompt_txt
    assert "Windows PowerShell" in prompt_txt
    assert "Never generate unsolicited PDFs" in prompt_txt

    # Completion gate inside DataMateAgentEngine.execute_prompt nudges when dataset checked without analysis
    fake_responses = iter(
        [
            '<tool_call>{"name": "check_dataset_cache", "arguments": {"query": "behrad3d/nasa-cmaps"}}</tool_call>',
            "Dataset is cached at C:\\temp\\CMaps. Done!",
            "Exploratory analysis completed cleanly.",
        ]
    )

    class FakeCore:
        model = "test-model"

        def generate(self, **kwargs):
            return SimpleNamespace(success=True, content=next(fake_responses))

    monkeypatch.setattr("backend.cli.utils.dependency.get_intelligence_core", lambda: FakeCore())
    agent = repl.DataMateAgentEngine()
    agent.execute_prompt("Download behrad3d/nasa-cmaps and run an exploratory analysis on FD001", max_turns=5)
    assert any(m["role"] == "system" and "COMPLETION GATE" in m["content"] for m in agent.history)
    assert any(m["role"] == "assistant" and "Exploratory analysis completed cleanly." in m["content"] for m in agent.history)


def test_h_secret_safety_never_leaks_credentials(tmp_path: Path, monkeypatch):
    secret_nv = "nvapi-SUPER_SECRET_NVIDIA_TOKEN_98765"
    secret_kag = "kaggle_secret_key_abcdef123456"
    monkeypatch.setenv("NVIDIA_API_KEY", secret_nv)
    monkeypatch.setenv("KAGGLE_KEY", secret_kag)

    env_info = detect_environment(cwd=tmp_path)
    assert env_info.env_availability["NVIDIA_API_KEY"] is True
    assert env_info.env_availability["KAGGLE_KEY"] is True

    serialized_env = json.dumps(env_info.to_dict()) + "\n" + env_info.format_ux_block() + "\n" + env_info.format_prompt_context()
    assert secret_nv not in serialized_env
    assert secret_kag not in serialized_env

    # redact_secrets scrubs accidental secret echoes in command outputs/errors
    scrubbed = redact_secrets(f"NVIDIA_API_KEY={secret_nv} Authorization: Bearer {secret_kag}")
    assert secret_nv not in scrubbed
    assert secret_kag not in scrubbed

    # Manifests, task state, and generated reports never contain secret values
    existing_dir = _populate_cmapss_folder(tmp_path / "temp_nasa" / "CMaps")
    cache = PersistentDatasetCache(
        cache_root=tmp_path / "cache",
        workspace_root=tmp_path / "workspaces",
        known_local_paths={"kaggle:behrad3d/nasa-cmaps": [existing_dir]},
    )
    engine = TaskExecutionEngine(cache=cache, env_info=env_info)
    state = engine.run_dataset_task("Analyze behrad3d/nasa-cmaps FD001", workspace_dir=tmp_path / "ws_sec")
    report_str = engine.format_execution_report(state)
    manifest_str = Path(state.dataset_lookup["manifest_path"]).read_text(encoding="utf-8")
    task_state_str = (tmp_path / "ws_sec" / "task_state.json").read_text(encoding="utf-8")

    for artifact in (report_str, manifest_str, task_state_str):
        assert secret_nv not in artifact
        assert secret_kag not in artifact


def test_i_data_ingestion_and_session_cache_compatibility(tmp_path: Path, monkeypatch):
    """Verify DataIngestionManager.fetch_kaggle uses PersistentDatasetCache and SessionManager/ComputationCache work."""
    from backend.core.data_ingestion import DataIngestionManager
    from backend.core.session.cache import ComputationCache
    from backend.core.session.manager import SessionManager

    existing_dir = _populate_cmapss_folder(tmp_path / "temp_nasa" / "CMaps")
    cache = PersistentDatasetCache(
        cache_root=tmp_path / "cache",
        workspace_root=tmp_path / "workspaces",
        known_local_paths={"kaggle:behrad3d/nasa-cmaps": [existing_dir]},
    )
    monkeypatch.setattr("backend.core.dataset_cache.PersistentDatasetCache", lambda *a, **kw: cache)

    mgr = DataIngestionManager()
    files = mgr.fetch_kaggle("behrad3d/nasa-cmaps")
    assert any(Path(f).name == "train_FD001.txt" for f in files)
    assert any(Path(f).name == "train_FD002.txt" for f in files)

    comp_cache = ComputationCache()
    comp_cache.put("ds_fd001", "describe", {"rows": 60})
    assert comp_cache.get("ds_fd001", "describe") == {"rows": 60}

    sess = SessionManager(db_path=tmp_path / "session.db")
    sid = sess.start_session()
    assert sid
    sess.set_active_dataset("ds_fd001")
    assert sess.get_active_dataset() == "ds_fd001"


def test_j_focused_task_granularity_and_active_followup_context(tmp_path: Path):
    """Verify focused sub-requests avoid unrelated charts and bare follow-ups use active cached dataset."""
    existing_dir = _populate_cmapss_folder(tmp_path / "temp_nasa" / "CMaps")
    dl_calls = []
    cache = PersistentDatasetCache(
        cache_root=tmp_path / "cache",
        workspace_root=tmp_path / "workspaces",
        known_local_paths={"kaggle:behrad3d/nasa-cmaps": [existing_dir]},
        downloader=_make_mock_downloader(tmp_path, dl_calls),
    )
    engine = TaskExecutionEngine(cache=cache)

    # First request activates behrad3d/nasa-cmaps
    s_init = engine.run_dataset_task("Analyze NASA CMAPSS FD001.")
    assert s_init.status == "COMPLETED"
    assert len(s_init.outputs["charts"]) == 4

    # Descriptive stats request skips generating 4 unrelated plots
    s_stats = engine.run_dataset_task("Calculate descriptive statistics for FD001.")
    assert s_stats.status == "COMPLETED"
    assert s_stats.analysis_mode == "descriptive_stats"
    assert s_stats.outputs["charts"] == []
    assert Path(s_stats.outputs["summary_json_path"]).is_file()

    # Bare follow-up without dataset name resolves via active_dataset and generates ONLY correlation chart
    s_corr = engine.run_dataset_task("Inspect sensor correlations.")
    assert s_corr.status == "COMPLETED"
    assert s_corr.analysis_mode == "correlations"
    assert len(s_corr.outputs["charts"]) == 1
    assert "sensor_correlations.png" in Path(s_corr.outputs["charts"][0]).name

    # Bare listing follow-up performs resource_only listing without analysis/plots
    s_list = engine.run_dataset_task("List existing dataset files.")
    assert s_list.status == "COMPLETED"
    assert s_list.requires_analysis is False
    assert "report_path" not in s_list.outputs
    assert len(dl_calls) == 0
