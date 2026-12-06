# DataMate: context brief for AI models

Read this whole file before you change anything. It records what is verified, what is not, and what needs a human decision. If this brief conflicts with a file in the repo, stop and report the conflict. Do not resolve it by guessing.

---

## 1. What DataMate is

DataMate is a Python command-line tool that analyses tabular data (CSV, Excel, JSON, Parquet, URLs, databases) and produces checked analysis results and reports. The owner is building it as a solo project, aiming first at a real user with a real spreadsheet problem.

The product promise is a checked answer with evidence: every number traces back to the data and the step that produced it. Language models explain results in plain words. They never do the calculations.

## 2. Environment

- Owner's machine: Windows 11, NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM, Python 3.14.
- Single project folder: `C:\Users\TONY\Downloads\DataMate`. This is the only working copy. Older copies (syntera19, dhanvin-makwana, Portfolio) were consolidated and must not be edited.
- Test runner: pytest, configured in `pyproject.toml`.
- Secrets: the NVIDIA API key lives in a `.env` file. The file must be named exactly `.env`, not `.env.txt`. Never print, log, commit, or paste the key.

## 3. Hard rules

1. **Build one agent per cycle.** Read first, build one file, run only that agent's test file, report, stop.
2. **Read before writing.** Quote and summarise the relevant existing files before any edit.
3. **No new dependencies without approval.** Do not install packages or change `requirements.txt` on your own. Optional drivers (psycopg2, mysql, bigquery, openpyxl, xlrd, pyarrow) are imported inside the branch that uses them and tests skip when they are missing.
4. **No China-origin models.** The owner excludes models from China-based providers (for example DeepSeek, and Qwen under a strict reading). Propose only US or EU origin models, with licenses checked.
5. **Tests must be offline.** No network calls, no live API calls, no requirement for `NVIDIA_API_KEY`, no GPU libraries. Use local fixtures such as `tmp_path`, and `unittest.mock` for HTTP.
6. **Do not invent.** Do not invent agent names, dates, benchmark numbers, test results, or model IDs. Use `null`, "unknown", or "to confirm" instead.
7. **No hardcoded paths.** Build paths from the project root, never from a typed username or drive letter. This is a known cleanup item.
8. **Never mark something built and tested without a passing test you can point to.** A file existing is not the same as it working.
9. **Read-only steps stay read-only.** When asked for a report, do not edit files.

## 4. Conventions for every castle agent

- Class inherits from `DataMateAgent` in `backend/agents/base_agent.py`.
- Constructor: `super().__init__(name=..., role=..., room=...)`. Zero-argument construction is not allowed.
- `execute(...)` returns the standard envelope: `task_id`, `agent`, `role`, `status`, `output`, `latency_ms`, `tools_used`, `evaluation_score`.
- Envelope `status` means the agent ran: `"success"` or `"error"`. The validity verdict, where relevant, goes in `output["status"]` as `"valid"` or `"invalid"`.
- Typed public functions, Google-style docstrings, `ValueError` with a clear message on bad input.
- File names are snake_case with an `_agent.py` suffix, one agent per file. Each room is a package under `backend/agents/roomN_<name>/` with an `__init__.py` that exposes an `AGENTS` list.
- Each agent has one test file in `tests/agents/`, with at least a happy path and a bad-input test.

## 5. Architecture

```
Input (file, URL, database)
  -> Room 1 Ingestion      (load and validate)
  -> Room 2 Processing     (quality, clean, features, contract check, chunking)
  -> Room 3 Analysis       (statistics, models, anomalies, insights, forecast)
  -> Room 4 Output         (charts, report, summary, story, export)
  -> Room 5 Memory         (store and recall runs, learn from outcomes)
  -> Room 6 Evolution      (propose agent changes; suggestions only, never auto-edit)
  -> Room 7 Communication  (external services; all disabled by default)

MCP Brain: central coordinator. Routes requests to rooms. Not counted as an agent.
Existing 9-agent swarm: working today, in backend/orchestration/swarm.py. Not counted in the castle total.
NVIDIA blueprints (RAG, flywheel, deep researcher, NeMo toolkit, NIM, RAPIDS, Milvus): dependencies the rooms call. Not agents.
```

## 6. Verified status (as of the last reconciliation report)

Verified means: the file exists, and its own test file passed in a recorded run.

| Agent | Name | Status |
|---|---|---|
| 1 | CSVLoaderAgent | Built and tested (2 tests) |
| 2 | URLFetcherAgent | Built and tested (3 tests, HTTP mocked) |
| 3 | DatabaseConnectorAgent | Built and tested for sqlite (5 passed, 2 skipped: optional drivers) |
| 4 | StreamingIngestionAgent | Built and tested (3 tests) |
| 5 | FileValidatorAgent | Built and tested (4 tests). Known gap: rejects all non-CSV files |
| extra | FormatRouterAgent | Built. Excel and Parquet tests depend on optional packages. Excel path not confirmed passing in a recorded run |
| 6 to 10 | Room 2 agents | Files exist with one test each in `test_room2_processing.py`. Not yet verified per agent. Several re-implement logic instead of wrapping existing swarm code |
| 9 | DataValidatorAgent | In progress when last reported |
| 11 to 16 | Room 3 agents | Files exist. Tests combine some agents (14 and 15). Several re-implement logic. Not yet verified per agent |
| 17 to 33 | Rooms 4 to 7 | Not started |
| 34 to 38 | Domain agents | Not started. Named in the master plan under sales and healthcare |
| 39 to 41 | Unnamed | Not named anywhere in the master plan. Do not invent |

Existing 9-agent swarm, running today: data engineer, quality, EDA, anomaly, feature engineer, model evaluator, statistics, visualization, BI analyst. Plus support engines: target validator, descriptive analyst, intent router.

Test count recorded for `tests/agents/`: 47 collected across 10 files, one of which is an empty stub (`test_data_scientist.py`). Collection is not the same as passing.

## 7. Open decisions (a human must decide)

1. **Total agent count.** The master plan names 38 agents, not 41. Either name agents 39 to 41, or change the total to 38. Do not choose for the owner.
2. **Healthcare scope.** Agents 37 and 38 (patient outcomes, treatment optimisation) need privacy and compliance work. In scope or deferred?
3. **Wrap or rewrite for agents 6 to 16.** Should these wrap the existing swarm modules, or stay as separate implementations? The reconciliation report recommends wrapping.
4. **Canonical names.** Registry names for agents 12, 13, 15, 16, 27 and 30 differ from the master plan's older names. Confirm which set is authoritative.
5. **Domain agent location and codes.** Confirm the folder (for example `backend/agents/domain/`) and plan codes for agents 34 to 38.
6. **Agent 30 naming.** Keep it provider-neutral, since the stack is NVIDIA-first.

## 8. Known gaps to fix before claiming progress

- FileValidatorAgent rejects non-CSV files, so Excel and JSON uploads fail at the validator before the format router runs.
- The Excel path has no confirmed passing test run.
- Hardcoded `C:\Users\TONY\...` paths exist in the codebase and must be replaced with project-relative paths.
- Checks of `.gitignore` for `.env`, `outputs/`, and vector-database folders are not yet confirmed.
- The flywheel and memory layers are not connected to the swarm. The current `evaluation_score` only measures speed and tool use. It is not a correctness score and must not be used as training signal.
- Several claims made earlier were never measured: the 831x speedup is a synthetic benchmark against the project's own CPU baseline, and VRAM and throughput figures are estimates.

## 9. Recommended order of work

1. Settle open decisions 1 and 2 with the owner.
2. Delete the empty test stub and confirm `.gitignore` covers `.env`.
3. Run the Excel test for the format router and record the real output.
4. Make FileValidatorAgent accept the formats the router supports, with its own tests.
5. Per agent, for agents 6 to 16: wrap the existing module, add a per-agent test, run only that test, then mark it built and tested.
6. Build Room 2's remaining work (agent 9 and agent 10) the same way.
7. Only after Room 2 and Room 3 are verified, start Room 4.
8. Rooms 5 to 7 and domain agents come last, and only where the owner confirms they are needed.

## 10. What to report back after every cycle

- Files created or changed (paths)
- Test command run and its verbatim result (passed, failed, skipped, with reasons)
- Any failure message, verbatim
- Deviations from this brief, or "none"
- Open questions

Do not start the next agent until the owner approves the report.
