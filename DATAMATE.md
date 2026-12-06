# DATAMATE — Project Architecture & Context Guide
Generated automatically by DataMate CLI v2.0.0 on 2026-11-14.

## 1. Project Overview
- **Workspace Root:** `C:\Users\TONY\Downloads\DataMate`
- **Engine:** DataMate Autonomous AI & Data Science Platform (Syntera Model)
- **Primary Runtime:** Python 3.14

## 2. Directory Structure
```
Directory: DataMate/
├── artifacts/
│   ├── downloads/
│   ├── scratch/
│   ├── uploads/
│   ├── dummy_test_data.csv (2.1KB)
│   ├── heatmap_1790438889.png (29.9KB)
│   ├── heatmap_1790439986.png (232.7KB)
│   ├── heatmap_1790519424.png (23.9KB)
│   ├── heatmap_1790519981.png (23.9KB)
│   ├── heatmap_1790520197.png (23.9KB)
│   ├── heatmap_1790520213.png (23.9KB)
│   ├── heatmap_1790520439.png (23.9KB)
│   ├── heatmap_1790520453.png (46.1KB)
│   ├── heatmap_1790523286.png (22.3KB)
│   ├── heatmap_1790615627.png (232.7KB)
│   ├── heatmap_1790615668.png (232.7KB)
│   ├── heatmap_1790615719.png (232.7KB)
│   ├── heatmap_1790616224.png (244.9KB)
│   ├── heatmap_1790617211.png (33.6KB)
│   ├── heatmap_1790621252.png (33.6KB)
│   ├── heatmap_1790621299.png (244.9KB)
│   ├── heatmap_1790621330.png (232.7KB)
│   ├── syntera_analysis_report_1790438889.pdf (46.4KB)
│   ├── syntera_analysis_report_1790439987.pdf (252.4KB)
│   ├── syntera_analysis_report_1790519424.pdf (42.4KB)
│   ├── syntera_analysis_report_1790519982.pdf (42.4KB)
│   ├── syntera_analysis_report_1790520197.pdf (42.4KB)
│   ├── syntera_analysis_report_1790520214.pdf (42.4KB)
│   ├── syntera_analysis_report_1790520439.pdf (42.3KB)
│   ├── syntera_analysis_report_1790520454.pdf (68.0KB)
│   ├── syntera_analysis_report_1790615886.pdf (253.8KB)
│   ├── syntera_analysis_report_1790615915.pdf (253.8KB)
│   ├── syntera_analysis_report_1790615950.pdf (253.8KB)
│   ├── syntera_analysis_report_1790616235.pdf (268.3KB)
│   ├── syntera_analysis_report_1790617216.pdf (53.8KB)
│   ├── syntera_analysis_report_1790621257.pdf (53.8KB)
│   ├── syntera_analysis_report_1790621311.pdf (268.3KB)
│   ├── syntera_comparative_benchmark_1790523287.pdf (2.4KB)
│   ├── syntera_fullstack_report_1790528364.pdf (2.2KB)
│   ├── syntera_fullstack_report_1790616445.pdf (1.9KB)
│   └── test_data.csv (233B)
├── backend/
│   ├── agents/
│   ├── api/
│   ├── blueprints/
│   ├── cli/
│   ├── core/
│   ├── evaluation/
│   ├── evolution/
│   ├── ingestion/
│   ├── intelligence/
│   ├── mcp_brain/
│   ├── memory/
│   ├── models/
│   ├── orchestration/
│   ├── providers/
│   ├── reporting/
│   ├── retrieval/
│   ├── room2_processing/
│   ├── room5_memory/
│   ├── swarm/
│   ├── tests/
│   ├── tools/
│   ├── vectorstore/
│   ├── verification/
│   ├── .env.example (279B)
│   ├── __init__.py (0B)
│   ├── main.py (1018B)
│   ├── namo3_agent_builder.py (12.9KB)
│   ├── nim-deployment.yaml (1.6KB)
│   ├── requirements.txt (304B)
│   ├── run_server.py (197B)
│   └── syntera_design.txt (5.8KB)
├── configs/
├── data/
│   ├── documents/
│   ├── evaluations/
│   ├── qdrant/
│   └── sqlite/
├── datamate/
│   ├── cli/
│   ├── config/
│   ├── core/
│   ├── reports/
│   ├── __init__.py (131B)
│   └── __main__.py (273B)
├── datamate_cli.egg-info/
│   ├── dependency_links.txt (1B)
│   ├── entry_points.txt (81B)
│   ├── PKG-INFO (2.5KB)
│   ├── requires.txt (161B)
│   ├── SOURCES.txt (420B)
│   └── top_level.txt (17B)
├── docker/
├── docs/
│   ├── archive/
│   ├── AGENTIC_GRAPH_ARCHITECTURE.md (3.1KB)
│   ├── AI_CREATION_ARCHITECTURE.md (2.7KB)
│   ├── ARCHITECTURE.md (3.9KB)
│   ├── BENCHMARK_PHASE12.md (1.6KB)
│   ├── CURRENT_ARCHITECTURE_REALITY_AUDIT.md (7.1KB)
│   ├── daily_ceo_scorecard.png (96.1KB)
│   ├── daily_ceo_senior_engineer_checklist.png (231.4KB)
│   ├── datamate_3d_map.html (114.9KB)
│   ├── DATAMATE_AI_CONTEXT.md (8.6KB)
│   ├── DESIGN.md (4.1KB)
│   ├── FINAL_BENCHMARK.md (3.4KB)
│   ├── MEMORY.md (3.0KB)
│   ├── PRD.md (3.2KB)
│   ├── RAG_RETRIEVAL_ABLATION.md (19.1KB)
│   ├── RECONCILIATION_REPORT.md (29.6KB)
│   ├── RULES.md (2.9KB)
│   ├── SYNTERA_EVOLUTION_ARCHITECTURE.md (2.2KB)
│   ├── SYNTERA_INTELLIGENCE_ARCHITECTURE.md (7.2KB)
│   ├── SYNTERA_MULTI_AGENT_ARCHITECTURE.md (3.7KB)
│   ├── SYNTERA_PHASE11_DURABLE_MEMORY_ARCHITECTURE.md (5.6KB)
│   ├── TASKS.md (2.1KB)
│   └── test.txt (4B)
├── evaluation/
│   ├── datasets/
│   ├── results/
│   └── scripts/
├── experiments/
│   ├── demos/
│   ├── models/
│   ├── results/
│   ├── scripts/
│   ├── benchmark_nemotron.py (2.9KB)
│   └── terminal_chat.py (2.9KB)
├── frontend/
│   ├── public/
│   ├── src/
│   ├── .gitignore (253B)
│   ├── .oxlintrc.json (245B)
│   ├── index.html (360B)
│   ├── package-lock.json (77.2KB)
│   ├── package.json (707B)
│   ├── README.md (1.2KB)
│   ├── tsconfig.app.json (655B)
│   ├── tsconfig.json (119B)
│   ├── tsconfig.node.json (558B)
│   └── vite.config.ts (281B)
├── logs/
│   └── datamate-cli.log (2.4MB)
├── milvus_data.db/
│   ├── .database-staging/
│   ├── collections/
│   ├── databases/
│   └── LOCK (0B)
├── milvus_memory.db/
│   ├── .database-staging/
│   ├── collections/
│   ├── databases/
│   └── LOCK (0B)
├── production_logs/
│   └── traffic_logs.parquet (7.0KB)
├── scripts/
│   ├── benchmark_phase12.py (4.7KB)
│   ├── smoke_test_nvidia.py (1.3KB)
│   ├── test_semantic.py (3.1KB)
│   └── test_semantic_dump.py (331B)
├── syntera_mcp/
│   ├── syntera_mcp/
│   ├── tests/
│   ├── .env.example (320B)
│   ├── pyproject.toml (607B)
│   └── README.md (610B)
├── test_data/
│   ├── documents/
│   └── sqlite/
├── tests/
│   ├── agents/
│   ├── backend/
│   ├── e2e/
│   ├── __init__.py (0B)
│   ├── test_cli_repl.py (12.3KB)
│   ├── test_dataset_cache_and_execution.py (18.0KB)
│   ├── test_env_sync.py (1.5KB)
│   ├── test_evolution_safety.py (3.5KB)
│   ├── test_model_evaluator.py (2.4KB)
│   ├── test_room2_processing.py (5.3KB)
│   └── test_room3_analysis.py (5.1KB)
├── .env (87B)
├── .env.bak (163B)
├── .env.example (114B)
├── .env.txt (87B)
├── .gitignore (433B)
├── .local_github_tokens_vault (415B)
├── AGENTS.md (19.0KB)
├── bm25_index.pkl (3.0KB)
├── daily_ceo_scorecard.png (96.1KB)
├── daily_ceo_senior_engineer_checklist.png (231.4KB)
├── datamate.cmd (95B)
├── DATAMATE.md (9.2KB)
├── DATAMATE_41_AGENTS_DETAILED.md (23.3KB)
├── DATAMATE_MASTER_PLAN_COMPLETE.md (76.7KB)
├── DATAMATE_MODEL_STACK_STRATEGY.md (30.4KB)
├── dataset_a.csv (4.1KB)
├── dataset_b.csv (3.7KB)
├── Dockerfile (391B)
├── ds_frontend.py (5.5KB)
├── LICENSE (1.1KB)
├── make_prototype_pdf.py (6.2KB)
├── nemotron_india_personas.csv (12.0KB)
├── NVIDIA_BLUEPRINTS_FOR_DATAMATE.md (27.1KB)
├── pyproject.toml (726B)
├── README.md (3.8KB)
├── repair_environment.bat (1.8KB)
├── requirements.txt (493B)
├── run_compare_test.py (434B)
├── run_ds_test.py (1.0KB)
├── run_evolution_test.py (2.0KB)
├── run_step_by_step.py (1.8KB)
├── run_swarm_debug.py (349B)
├── setup.py (413B)
├── sync_api_key.bat (815B)
├── syntera.cmd (95B)
├── Syntera_Startup_Prototype.pdf (5.7KB)
├── syntera_state.db (20.0KB)
├── test_agent.py (1.2KB)
├── test_data.csv (110B)
├── test_hy.py (298B)
├── test_nvidia_call.bat (392B)
├── test_nvidia_call.py (2.2KB)
├── test_personas.py (946B)
└── test_swarm.py (332B)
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
- Never write credentials into code; use `.env`.
- Preserve baseline RAG and multi-agent capabilities.
