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

## License

MIT License. See LICENSE file for details.

---

## Contact

- Author: Syntera Team
- Email: admin@makwanaindustries.com