# DataMate

**DataMate** is a local-first, agent-based data science platform. It orchestrates specialized agents across a complete data science pipeline: **Ingest → Validate → Clean → Feature Engineer → Train → Evaluate → Report**. Syntera (RAG) is an optional supporting component, not the product.

---

## 🏗️ System Design Map

<p align="center">
  <img src="docs/images/system-design-map.png" alt="DataMate System Design Map — Local-First Multiagent Data Science" width="100%">
</p>

> **DataMate Architecture at a glance:** 7 layers, 42 agents across 6 rooms, an 8-stage task execution lifecycle, and a 7-stage data pipeline — all running locally in a hardened Docker sandbox. Built for Senior AI Engineers who want full control, full privacy, and full reproducibility.

---


## Project Status

| Status | Details |
|--------|---------|
| Version | 2.0.0 |
| Python | >=3.9 |
| Package name | `datamate-cli` |
| Entry points | `datamate`, `syntera` |
| Sandbox | Docker-based (`datamate-sandbox:latest`) |

---

## Quick Start

### Install

```bash
pip install -r requirements.txt
pip install -e .
```

### Verify Installation

```bash
datamate --help
syntera --help
```

### Run Tests

```bash
pytest tests/backend/test_eval_30_tasks.py -v
```

---

## Project Architecture

```
DataMate/
├── backend/                 # Main backend application
│   ├── agents/              # 42 agent implementations across 7 rooms
│   │   ├── room1_ingestion/    # CSV loader, file validator, URL fetcher
│   │   ├── room2_processing/   # Data cleaner, data quality, feature engineer
│   │   ├── room3_analysis/     # ML trainer, business insight, anomaly detector
│   │   ├── room4_output/       # Report generator, export, visualization
│   │   ├── room5_memory/       # Episodic, semantic, learning, evolution memory
│   │   ├── room6_evolution/    # Agent creator, optimizer, safety validator
│   │   └── room7_communication/ # API gateway, integration, webhook
│   ├── api/                  # FastAPI backend API
│   ├── core/                 # Core framework
│   ├── retrieval/            # Dense + sparse retrieval engine
│   ├── vectorstore/          # Qdrant and BM25 stores
│   ├── memory/               # Memory management
│   ├── providers/            # NVIDIA, Ollama, HuggingFace providers
│   ├── reporting/            # Report generator models
│   ├── mcp_brain/            # MCP brain integration
│   ├── swarm/                # Swarm orchestration
│   ├── verification/         # Verification tools
│   └── tests/                # Backend test suite
├── datamate/                 # Main Python package
│   ├── cli/                  # CLI commands and UI
│   ├── config/               # Configuration settings
│   ├── core/
│   │   ├── agent/            # Agent core (graph, state, nodes, tools)
│   │   │   ├── nodes/        # Coder, executor, planner, reviewer
│   │   │   └── tools/        # fs, python_repl, sql, viz, sandbox_runner
│   │   └── runtime/          # Sandbox runtime
│   └── reports/              # Generated report outputs
├── frontend/                 # Streamlit frontend
├── tests/                    # Root-level test suite
├── syntera_mcp/              # Syntera MCP server package
├── evaluation/               # Evaluation datasets
├── experiments/              # Experiment scripts
├── data/                     # Source documents
├── docs/                     # Documentation
├── scripts/                  # Utility scripts
└── .env / .env.example       # Environment configuration
```

---

## Core Pipeline

DataMate follows a seven-stage data science pipeline:

| Stage | Agent | File |
|-------|-------|------|
| 1. Ingest | CSV Loader Agent | `backend/agents/room1_ingestion/csv_loader_agent.py` |
| 2. Validate | Data Quality Agent | `backend/agents/room2_processing/data_quality_agent.py` |
| 3. Clean | Data Cleaner Agent | `backend/agents/room2_processing/data_cleaner_agent.py` |
| 4. Feature Engineer | Feature Engineer Agent | `backend/agents/room2_processing/feature_engineer_agent.py` |
| 5. Train | ML Trainer Agent | `backend/agents/room3_analysis/ml_trainer_agent.py` |
| 6. Evaluate | Evaluation scripts | `evaluation/` |
| 7. Report | Report Generator Agent | `backend/agents/room4_output/report_generator_agent.py` |

---

## Agent Rooms

### Room 1 — Ingestion
- CSV Loader Agent — loads and validates CSV files
- File Validator Agent — validates file formats
- URL Fetcher Agent — fetches data from URLs
- Streaming Ingestion Agent — streams large files
- Database Connector Agent — connects to databases
- Format Router Agent — routes files by format

### Room 2 — Processing
- Data Cleaner Agent — deduplication, cleaning, imputation
- Data Quality Agent — quality scoring (0–100), outlier detection
- Feature Engineer Agent — encoding, binning, polynomial features
- Data Validator Agent — validates data integrity

### Room 3 — Analysis
- ML Trainer Agent — compares RandomForest with logistic/ridge baselines on mixed numeric/categorical data using leakage-safe preprocessing and held-out metrics
- Business Insight Agent — translates insights to business context
- Forecaster Agent — time-series forecasting
- Anomaly Detector Agent — detects anomalies
- Optimizer Agent — optimizes model performance
- Statistical Analyst Agent — statistical analysis

### Room 4 — Output
- Report Generator Agent — generates Markdown and PDF reports
- Export Agent — exports results
- Visualization Agent — creates visualizations
- Executive Summary Agent — generates executive summaries
- Data Story Agent — creates data stories

### Room 5 — Memory
- Semantic Memory Agent — semantic memory storage
- Episodic Memory Agent — episodic memory storage
- Learning Agent — learning agent
- Evolution Agent — evolution tracking

### Room 6 — Evolution
- Agent Creator Agent — creates new agents
- Agent Optimizer Agent — optimizes agent performance
- Safety Validator Agent — validates safety
- Task Complexity Agent — assesses task complexity

### Room 7 — Communication
- API Gateway Agent — API gateway
- Integration Agent — system integration
- Webhook Agent — webhook handling
- External Reasoning Agent — external reasoning

### Domain Pavilion (Specialized Agents)
- Churn Prediction Agent
- Customer Segmentation Agent
- Patient Outcome Agent
- Revenue Forecasting Agent
- Treatment Optimization Agent

---

## Core Agent Framework

The `datamate/core/agent/` module provides the agent framework:

- **Graph** (`graph.py`) — Agent execution graph
- **State** (`state.py`) — Agent state management
- **Nodes** (`nodes/`) — Coder, Executor, Planner, Reviewer
- **Tools** (`tools/`) — File system, Python REPL, SQL, Visualization
- **Sandbox Runner** (`sandbox_runner.py`) — Sandboxed code execution

### Sandbox Runner

The sandbox runner (`datamate/core/agent/tools/sandbox_runner.py`) executes Python code in an ephemeral Docker container (`datamate-sandbox:latest`, built from `datamate/core/agent/tools/Dockerfile`, Python 3.12-slim, pandas/numpy/scikit-learn/matplotlib, `sandbox_user` uid 1000):

- **No network** (`--network none`)
- **Read-only root filesystem** (`--read-only`); only `/tmp` is writable, as a 16 MB `noexec` tmpfs
- **Resource limits** — 512 MB memory (no swap), 1 CPU, 50 PID limit, all capabilities dropped, `no-new-privileges`
- **Read-only input mount** (`-v <input>:/input:ro`) — the script and input files live here; **read-only output mount** at `/output` — the only writable path besides `/tmp`
- **Thread limits** — `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` inside the container (PID limit counts threads)
- **Non-root** — container runs as uid 1000; `HOME=/tmp` and `MPLCONFIGDIR=/tmp` (set in the image)
- **Timeout** — 30 s wall-clock; on expiry the runner issues `docker kill` + `docker rm -f`
- **Total 5 MB output cap, enforced while the container runs** — a watchdog polls the output directory (~10 ms) and kills the container when the total exceeds 5 MB
- **Per-file 1 MB read-back cap** and **symlink filtering** on results
- Temp parent folder is created `0700` (output subfolder `0777` so uid 1000 can write) and is deleted afterwards; named containers (`datamate-sbx-*`) are always removed

**Measured behavior and caveats (2026-12-05):**
- The 5 MB cap is enforced by detection + `docker kill`; signal delivery is not instantaneous. In a fast-writer test the cap was detected at 5,767,168 bytes (+512 KB over), and the process kept writing until the kill landed. What the caller receives is always bounded by the 5 MB total read-back cap and 1 MB per-file cap.
- The container kills itself reliably for OOM (exit 137), timeout, and output-cap violations — see test evidence below.
- Requires the Docker daemon to be running (Docker Desktop on Windows). If it is not, `run_in_sandbox` returns `status="error"` with the Docker error on stderr.
- Docker Desktop shares files via the VM; the boundary is the container, not host ACLs.

**Test evidence (2026-12-05, this machine, Docker Desktop / Docker Engine 29.10.1):**

```
$ python -m pytest tests/backend/test_sandbox_runner.py -v
...
29 passed in 87.50s
```

Passed (29): simple code, output write, input-folder write blocked, input read, host-secret blocked (x2), symlink not returned, stdout cap, stderr cap, timeout kill, large-file read-back cap, network blocked, OOM kill (exit 137), fork bomb contained (pids limit), non-root uid 1000, `/tmp` 16 MB cap, `/tmp` noexec, `/etc` read-only, 5 MB total cap at runtime (chunked and fast writer), 5 MB total read-back cap (unit test of the output reader), RandomForest + matplotlib under read-only rootfs, cgroup CPU quota = 1 CPU (`cpu.max = 100000 100000`), all capabilities dropped + `no_new_privs=1`, OMP/OPENBLAS thread limits, host environment not leaked into the container, Docker socket absent in container, no leftover `datamate-sbx-*` containers. Skipped: 0. Failed: 0.

**Verified by direct probe, not by test:** `pandas 2.2.3`, `numpy 1.26.4`, `scikit-learn 1.5.2`, `matplotlib 3.8.4` import inside the image; container env contains only image defaults + `HOSTNAME` (verified via `docker run ... env`).

```
$ docker run --rm --network none --read-only --user 1000 -e MPLCONFIGDIR=/tmp datamate-sandbox:latest python -c "import os; print('HOME=', os.environ.get('HOME')); print('MPLCONFIGDIR=', os.environ.get('MPLCONFIGDIR')); print('uid=', os.getuid())"
HOME= /tmp
MPLCONFIGDIR= /tmp
uid= 1000
```

---

## Verification Status

| Test / Claim | Status | Evidence |
|---|---|---|
| `test_eval_30_tasks.py` — 30 tasks | **Verified** | `python -m pytest tests/backend/test_eval_30_tasks.py -q` → `30 passed, 2 warnings in 4.84s` (2026-12-08) |
| `test_ml_trainer_mixed_data.py` | **Verified** | `python -m pytest tests/agents/test_ml_trainer_mixed_data.py -v` → `6 passed in 2.04s` (2026-12-08) |
| Room 3 and domain ML compatibility | **Verified** | `python -m pytest tests/test_room3_analysis.py tests/agents/test_room3_analysis.py tests/agents/test_domain_pavilion.py tests/agents/test_ml_trainer_mixed_data.py -q` → `24 passed in 5.87s` (2026-12-08) |
| `test_sandbox_runner.py` | **Verified** | `python -m pytest tests/backend/test_sandbox_runner.py -v` → `29 passed in 87.50s` (2026-12-05) |
| Sandbox network isolation | Verified | `test_sandbox_network_blocked` — connection to 1.1.1.1:80 blocked (`--network none`) |
| Sandbox memory limit | Verified (kill, not the exact 512 MB byte boundary) | `test_sandbox_memory_limit_oom_kill` — OOM-killed, exit code 137 |
| Sandbox CPU quota (1 CPU) | Verified | `test_sandbox_cpu_quota_one_cpu` — cgroup `cpu.max = 100000 100000` |
| Sandbox capabilities | Verified | `test_sandbox_capabilities_dropped_no_new_privs` — `CapEff: 0`, `NoNewPrivs: 1` |
| Sandbox thread limits | Verified | `test_sandbox_thread_limits` — `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` |
| Sandbox non-root execution | Verified | `test_sandbox_runs_as_non_root` — `os.getuid() == 1000` |
| Sandbox /tmp limits | Verified | `test_sandbox_tmp_size_capped` (16 MB) and `test_sandbox_tmp_noexec` pass |
| Sandbox /etc read-only | Verified | `test_sandbox_etc_not_writable` passes |
| Sandbox 5 MB total output cap (runtime) | Verified | `test_sandbox_total_output_cap_enforced` and `test_sandbox_total_output_cap_fast_writer` pass; fast-writer overshoot measured at +512 KB before kill landed |
| Sandbox 5 MB total cap (read-back) | Verified | `test_read_output_files_total_cap` — unit test of the output reader |
| Sandbox timeout enforcement | Verified | `test_sandbox_timeout_killed` passes |
| Sandbox per-file 1 MB read-back cap | Verified | `test_sandbox_large_output_file_capped` passes |
| Sandbox stderr cap | Verified | `test_sandbox_stderr_capped` passes |
| Sandbox host-secret isolation | Verified | `test_sandbox_host_secret_unreadable`, `test_sandbox_reads_input_and_blocks_host_secret` pass |
| Sandbox env/secret non-leakage | Verified | `test_sandbox_host_env_not_leaked` — host env vars not visible in container |
| Docker socket not mounted | Verified | `test_sandbox_no_docker_socket` |
| `test_end_to_end_sandbox.py` | **Unverified** | Not run in this session |
| `test_full_ds_pipeline.py` | **Verified** | `python -m pytest tests/backend/test_full_ds_pipeline.py -q` → `1 passed in 1.49s` (2026-12-08) |
| `pandas` importability | Verified | `from backend.agents.room2_processing.data_quality_agent import DataQualityAgent` succeeded |
| `datamate` package imports | Verified | `from datamate.core.agent.tools.sandbox_runner import run_in_sandbox` succeeded |
| NVIDIA provider retry logic | Verified | Direct Python assertion passed |

**Sandbox claims not directly tested (stated honestly):**
- The exact 512 MB byte boundary of the memory limit is not probed; the test proves the container is OOM-killed (exit 137), not where the limit trips.
- The 5 MB runtime cap is detection-then-kill; overshoot before the kill lands is real (measured +512 KB on this machine). Callers are protected by the 5 MB total read-back cap.
- Fork-bomb containment is verified as "pids limit blocks `fork()`", not as immunity to every possible resource-exhaustion pattern.
- Host-directory ACLs are irrelevant on this platform; isolation relies on the container boundary and is verified via the tests above, not via Windows ACL checks.
- `/usr`, `/lib` and other rootfs read-only paths were not individually probed; `/etc` and `/tmp` were.

---

## Known Issues

1. **Pytest hangs on Windows.** Running `pytest` on this machine causes the process to hang indefinitely, often after tests collect but before or during execution. Root cause under investigation. Use direct Python execution or targeted `pytest` with `--import-mode=importlib` and short timeouts.

2. **Qdrant locks the storage folder.** `backend/core/config.py` creates `data/qdrant/` on import. If that directory already exists and is locked (`.lock` file present), the application fails to start. Tests set `TESTING=true` to use in-memory Qdrant instead of disk storage.

3. **Docker is required for the sandbox.** Docker Desktop (Docker Engine 29.10.1) is installed and the `datamate-sandbox:latest` image is built. If the Docker daemon is not running, `run_in_sandbox` returns `status="error"` with the Docker error on stderr instead of executing code. The pre-2026-12 subprocess-based runner was replaced by the Docker runner; it did not enforce network isolation, filesystem isolation, or the read-only input mount (verified failing tests before the migration: 4 tests failed against the subprocess runner, 23/23 pass against Docker).

4. **`.env` contains a real NVIDIA API key.** The file exists in the repository and in `.gitignore`. It should not be committed. The real key must be rotated if it was ever exposed.

5. **`.gitignore` now excludes `.env` and `.env.txt`**, but the real key was present before this change.

6. **Import paths require `PYTHONPATH=backend`** or running from the repository root. Tests import `from backend.agents...` which requires `backend/` to be importable as a top-level package.

7. **No `AGENTS.md` file exists** in the repository. The file referenced in prior sessions does not exist.

8. mcp_poc tests depend on machine-specific absolute paths and only run on the original machine (Unverified elsewhere).

---

## Environment Configuration

Create a `.env` file from the example:

```bash
cp .env.example .env
```

Then edit `.env` to add your configuration:

```ini
NVIDIA_API_KEY=your_nvidia_api_key_here
```

**Note:** `.env` is gitignored. Do not commit real API keys.

---

## Key Commands

| Command | Description |
|---------|-------------|
| `datamate --help` | Show CLI help |
| `syntera --help` | Alternative CLI entry point |
| `pytest tests/backend/test_eval_30_tasks.py -v` | Run 30-task evaluation suite |
| `pytest tests/backend/test_sandbox_runner.py -v` | Run sandbox tests |
| `pytest tests/backend/test_end_to_end_sandbox.py -v` | Run end-to-end sandbox test |
| `pytest tests/ -v` | Run all tests |
| `streamlit run ds_frontend.py` | Launch Streamlit frontend |
| `datamate` | Launch interactive CLI |

---

## Dependencies

### Core Dependencies
- Python >= 3.9
- typer>=0.9.0
- rich>=13.0.0
- pandas>=2.0.0
- scikit-learn>=1.3.0
- xgboost>=2.0.0
- reportlab>=4.0.0
- pydantic>=2.0.0
- pytest>=7.0.0
- requests>=2.31.0
- prompt-toolkit>=3.0.0

### Additional Dependencies
- fastapi>=0.100.0
- uvicorn>=0.23.0
- python-dotenv>=1.0.0
- httpx>=0.24.0
- numpy>=1.24.0
- lightgbm>=4.0.0
- kagglehub>=0.1.0
- matplotlib>=3.7.0
- seaborn>=0.12.0
- streamlit>=1.20.0
- plotly>=5.15.0
- prometheus-client>=0.17.1
- nbformat>=5.9.2
- ipykernel>=6.25.1

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make your changes
4. Run the test suite (`pytest tests/ -v`)
5. Commit your changes (`git commit -am 'Add feature'`)
6. Push to the branch (`git push origin feature/your-feature`)
7. Open a Pull Request

## License

MIT License. See LICENSE file for details.

## Contact

- Author: Syntera Team
- Email: admin@makwanaindustries.com
- Repository: C:\Users\TONY\Downloads\DataMate

---

## Related Documents

- `docs/OVERVIEW.md` — Project overview and architecture
- `DATAMATE.md` — Project master plan
- `DATAMATE_41_AGENTS_DETAILED.md` — Detailed agent documentation
- `DATAMATE_MASTER_PLAN_COMPLETE.md` — Complete master plan
- `DATAMATE_MODEL_STACK_STRATEGY.md` — Model stack strategy
- `NVIDIA_BLUEPRINTS_FOR_DATAMATE.md` — NVIDIA blueprints integration
- `Syntera_Startup_Prototype.pdf` — Startup prototype documentation
