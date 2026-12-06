# DataMate — Project Overview

DataMate is a local-first data science platform. It is **not** a RAG system, not a chatbot wrapper, and not an autonomous agent. It is an agent-based platform for the data science lifecycle: ingest, validate, clean, feature engineer, train, evaluate, and report on tabular data.

Syntera (RAG) is an **optional supporting component**, not the product. DataMate can run without Syntera.

---

## Pipeline

DataMate is organized around a single data science pipeline:

1. **Ingest** — Load tabular data (CSV, Parquet, SQLite) with encoding and delimiter detection. Agent: `csv_loader_agent`.
2. **Validate** — Assess data quality: missing values, duplicates, outliers, cardinality, and a 0–100 quality score. Agent: `data_quality_agent`.
3. **Clean** — Deterministic cleaning: drop duplicates, strip whitespace, impute missing values (median for numeric, mode for categorical), with an immutable change log. Agent: `data_cleaner_agent`.
4. **Feature engineering** — Encode categorical variables, bin continuous features, add bounded polynomial/interaction features, and select top features without data leakage. Agent: `feature_engineer_agent`.
5. **Train** — Infer task type (classification vs. regression), stratified train/test split, train RandomForest baseline, compute metrics (accuracy/precision/recall/F1 or MAE/RMSE/R²), and return feature importances. Agent: `ml_trainer_agent`.
6. **Evaluate** — Evaluation datasets and scripts live in `evaluation/` (`eval_dataset.json`, `eval_dataset_v2.json`, `evaluate.py`, `evaluate_v2.py`, `run_final_benchmark*.py`).
7. **Report** — Generate Markdown and PDF reports from findings, charts, and model metrics. Agent: `report_generator_agent`.

---

## What Is Built

The following agent implementations exist in the repository under `backend/agents/`:

| Agent | File | Role |
|-------|------|------|
| CSV Loader | `backend/agents/room1_ingestion/csv_loader_agent.py` | Ingest CSV files |
| Data Quality | `backend/agents/room2_processing/data_quality_agent.py` | Validate data quality |
| Data Cleaner | `backend/agents/room2_processing/data_cleaner_agent.py` | Clean data |
| Feature Engineer | `backend/agents/room2_processing/feature_engineer_agent.py` | Engineer features |
| ML Trainer | `backend/agents/room3_analysis/ml_trainer_agent.py` | Train baseline models |
| Report Generator | `backend/agents/room4_output/report_generator_agent.py` | Generate reports |

Test files exist under `tests/backend/test_ai_creation.py`, `tests/backend/test_nvidia_provider.py`, and related locations. The `datamate` Python package and `backend` package import successfully.

---

## What Is NOT Built Yet

The following are **not implemented** and should not be assumed to work:

- **Sandboxed Python REPL** — `datamate/core/agent/tools/python_repl.py` exists but is empty (0 bytes). There is no isolated, no-network, resource-limited code execution environment.
- **Sandbox** — `datamate/core/agent/tools/sandbox_runner.py` runs model-generated code in an ephemeral Docker container (`datamate-sandbox:latest`, see `datamate/core/agent/tools/Dockerfile`): read-only rootfs, no network, non-root uid 1000, 5 MB total output cap enforced at runtime, 30 s timeout. Verified by `tests/backend/test_sandbox_runner.py` (23 tests, all passing on 2026-12-05). `datamate/core/runtime/sandbox.py` remains a placeholder comment.
- **Free-form code execution** — No agent can safely execute arbitrary user-provided Python code in an isolated environment.
- **Adaptive retrieval depth** — No production QPP (Query Performance Prediction) routing or dynamic K selection.
- **Parent-child retrieval** — Not implemented; remains a research hypothesis.
- **NLI / grounding verification** — Not integrated as a production evaluator.

---

## Syntera / RAG (Optional Supporting Component)

Syntera is a separate RAG architecture (dense + sparse retrieval, RRF fusion, cross-encoder reranking, structural context assembly, LLM generation, grounding checks). It is **not** the product. DataMate does not require Syntera to run the data science pipeline above.

If Syntera is connected, it serves only as an optional retrieval layer for document-backed queries. DataMate does not depend on Qdrant, BM25 indexes, or cross-encoder scores to run its core data science pipeline.

---

## What Is NOT Claimed

- No retrieval metrics (Recall@K, MRR, nDCG) measure final answer quality or data science correctness.
- No QPP thresholds, autonomous routing, or post-RRF variance interpretation is used in production.
- No parent-child retrieval, adaptive retrieval depth, or NLI grounding verification is implemented.
- No claim is made that any agent or pipeline passes a held-out evaluation unless that test has been run and passed.
