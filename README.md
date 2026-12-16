# DataMate

**DataMate** is a local-first, agent-based data science platform. It orchestrates specialized agents across a complete data science pipeline: **Ingest → Validate → Clean → Feature Engineer → Train → Evaluate → Report**. Syntera (RAG) is an optional supporting component, not the product.

---

## What DataMate Does

DataMate helps teams explore, clean, analyze, and model tabular data through an autonomous multi-agent pipeline. It runs locally on your machine, keeping your data private and under your control.

## Quick Start

### Install

```bash
pip install -r requirements.txt
pip install -e .
```

### Run

```bash
datamate --help
syntera --help
```

### Run Tests

```bash
pytest tests/ -v
```

---

## What's Inside

- **Data ingestion & validation** — load and validate CSV and other tabular data
- **Exploratory data analysis** — profiling, statistics, and visualizations
- **Machine learning** — baseline model training and evaluation
- **Reporting** — generate reports and visualizations from your analysis
- **Sandboxed execution** — isolated code execution for safety
- **Agent orchestration** — multi-agent workflow coordination

---

## Key Commands

| Command | Description |
|---------|-------------|
| `datamate --help` | Show CLI help |
| `syntera --help` | Alternative CLI entry point |
| `pytest tests/ -v` | Run the test suite |
| `streamlit run ds_frontend.py` | Launch Streamlit frontend |
| `datamate` | Launch interactive CLI |

---

## Dependencies

### Core
- Python >= 3.9
- typer, rich, pandas, scikit-learn, xgboost
- reportlab, pydantic, pytest, requests, prompt-toolkit

### Additional
- fastapi, uvicorn, python-dotenv, httpx, numpy
- lightgbm, kagglehub, matplotlib, seaborn, streamlit, plotly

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

## Verification

Spreadsheet-check documentation: [How it works and its limits](docs/SPREADSHEET_CHECK.md). The [ground-truth report](docs/SPREADSHEET_CHECK_EVALUATION.md) lists every miss and false alarm.

| Check | Evidence (command) | Date | Result |
|---|---|---|---|
| Ground-truth evaluator tests | `python -m pytest tests/backend/test_ground_truth_evaluation.py -q -p no:cacheprovider --tb=short` | 2026-12-15 | 2 passed, 0 failed, 0 skipped |
| Eight-file ground-truth comparison | `python scripts/evaluate_ground_truth.py C:\Users\TONY\AppData\Local\Temp\opencode\ground_truth_eval_0un1dcn0 --output docs/SPREADSHEET_CHECK_EVALUATION.md` | 2026-12-15 | 15 problem types; 0 misses and 8 false alarms, all IQR. IQR precision 0.111 and recall 1.000; every other type scored 1.000 for both |
| CLI safety and normal runs | `python -m pytest tests/backend/test_check_command.py -q -p no:cacheprovider --tb=short` | 2026-12-15 | 5 passed, 1 skipped (symlink unavailable), 0 failed |
| Docker sandbox runner | `python -m pytest tests/backend/test_sandbox_runner.py -q -p no:cacheprovider --tb=short` | 2026-12-15 | 31 passed, 0 failed, 0 skipped in 82.44s with Docker running |

## Known issues

- **IQR needs review:** outliers are statistical flags, not proof of bad data. In the eight-file ground-truth comparison, IQR produced all 8 unplanted flags (precision 0.111); every other detector had no misses or false alarms.
- **Heuristic score:** severity weights are labeled “heuristic, not validated.” The score prioritizes cleaning and is not a probability of data accuracy.
- **Limited automatic fixes:** copy-only fixes currently support CSV. XLSX is supported for checking, not automatic fixing.
- **Dates and IDs:** ambiguous dates are skipped rather than guessed. ID checks compare length only and do not validate government identifiers.
- **Platform-dependent symlink test:** one CLI safety test skipped because the system could not create a symlink.

---

## License

MIT License. See LICENSE file for details.

---

## Contact

- Author: Syntera Team
- Email: admin@makwanaindustries.com