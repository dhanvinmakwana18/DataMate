# DataMate: 41 Castle Agents, Detailed Registry

Numbering: agents are numbered 1 to 41 in build order by room. The master plan's room codes (1.1, 2.4, and so on) are mapped to these numbers in the Plan ref column.

Status key:
- **Built and tested**: file exists and its own test file passes. No dates recorded here.
- **In progress**: code being written or test not yet passing.
- **Not started**: no file yet.

Totals: 33 room agents + 8 domain agents = 41. Only agents 1 to 5 are built and tested. Agent 6 (2.4 DataValidator) is in progress; agents 7 to 10 are not started. Everything else is not started.

---

## Pipeline overview

```
User upload (CSV, TSV, Excel, JSON, Parquet, URL, database)
   |
   v
ROOM 1 Ingestion (agents 1-5)
   file validator (5) -> format/loader (1, 2, 3, 4) -> DataFrame
   |
   v
ROOM 2 Processing (agents 6-10)
   quality (6) -> cleaner (7) -> feature engineer (8) -> validator (9) -> chunker (10, for large files)
   |
   v
ROOM 3 Analysis (agents 11-16)
   stats (11), anomaly (13), ML trainer (12), business insight (14), optimizer (15), forecaster (16)
   |
   v
ROOM 4 Output (agents 17-21)
   visualization (17) -> report (18) -> executive summary (19) and data story (20) -> export (21)
   |
   v
User result

Side paths:
- ROOM 5 Memory (22-25): stores every run from room 3 and 4; serves recall to any room.
- ROOM 6 Evolution (26-29): reads logs from room 5 and proposes changes. Suggestions only, never auto-edit.
- ROOM 7 Communication (30-33): the only room that talks to external services, and only when enabled.
- DOMAIN agents (34-41): optional specialist analyses, called by room 3 for matching industries.
- MCP BRAIN (not counted): routes each request to the right room and agent.
```

Shared contract for every agent: takes typed inputs, returns the standard result envelope (task_id, agent, role, status, output, latency_ms, tools_used, evaluation_score). Failures return status "error" with a reason, never a silent empty result.

---

## Room 1: Ingestion (agents 1 to 5)

### Agent 1: CSVLoaderAgent
- File: backend/agents/room1_ingestion/csv_loader_agent.py
- Plan ref: 1.1
- Status: built and tested
- Role now: loads local CSV files with delimiter and encoding detection; switches to chunked reading for large files.
- Future role: the default reader inside the format router (agent 1 is the CSV path, agent 6 receives its output).
- Scalability: chunked reads; safe for files larger than RAM once agent 4 handles streaming. Later can use DuckDB for SQL over the file.
- Input: file_path, options. Output: DataFrame in output, rows_loaded.
- Connects: called by FormatRouterAgent (extra, not counted) and the Room 1 orchestrator (not built yet).

### Agent 2: URLFetcherAgent
- File: backend/agents/room1_ingestion/url_fetcher_agent.py
- Plan ref: 1.2
- Status: built and tested (3 tests, HTTP mocked)
- Role now: fetches JSON, CSV, HTML tables, or XML from an http or https URL, with 3 retries and a 50 MB cap.
- Future role: remote data source for scheduled refreshes.
- Scalability: request-level only; each fetch is independent, so many URLs can run in parallel later.
- Input: url, format. Output: parsed data (DataFrame or dict).
- Connects: feeds agent 1's output shape to room 2.

### Agent 3: DatabaseConnectorAgent
- File: backend/agents/room1_ingestion/database_connector_agent.py
- Plan ref: 1.3
- Status: built and tested (sqlite tested; postgres and mysql tests skipped because drivers are optional)
- Role now: runs one read-only SELECT or WITH query against a database and returns a DataFrame.
- Future role: connects client databases (Postgres, MySQL) once the drivers are approved and installed.
- Scalability: limited by the query result size; add a row cap and paging before large pulls.
- Input: connection_string, query, database_type. Output: DataFrame.
- Connects: same downstream path as agent 1.

### Agent 4: StreamingIngestionAgent
- File: backend/agents/room1_ingestion/streaming_ingestion_agent.py
- Plan ref: 1.4
- Status: built and tested (3 tests)
- Role now: reads a CSV in chunks, tracks rows and checkpoint in memory, returns the combined DataFrame.
- Future role: the large-file path. Chunks can be passed directly to room 2's chunker (agent 10) instead of being concatenated.
- Scalability: this is the file size guard. Right now it still concatenates, so the memory limit is the combined size. Next change: keep chunks streaming end-to-end.
- Input: file_path, chunk_size. Output: DataFrame, rows_processed, chunks_processed, progress_pct.
- Connects: upstream of agents 10 and 6.

### Agent 5: FileValidatorAgent
- File: backend/agents/room1_ingestion/file_validator_agent.py
- Plan ref: 1.5
- Status: built and tested (4 tests)
- Role now: checks a CSV before loading: exists, non-empty, .csv extension, readable sample, column-count warnings.
- Future role: first gate for every upload, accepting all formats the format router supports (CSV, TSV, Excel, JSON, Parquet). Currently it rejects non-CSV files, which is a known gap.
- Scalability: checks only a sample plus a line count, so it stays fast on large files.
- Input: file_path. Output: ValidationResult dict (status valid or invalid, errors, warnings, rows_estimated, columns).
- Connects: runs before agents 1 to 4 in the pipeline.

---

## Room 2: Processing (agents 6 to 10)

Plan ref for this room: 2.1 to 2.5. Agents 6 and 8 wrap existing code.

### Agent 6: DataQualityAgent
- File: backend/agents/room2_processing/data_quality_agent.py
- Plan ref: 2.1
- Status: not started (wraps backend/agents/quality.py; IQR outlier check and low-cardinality check still to add)
- Role now: reports missing-value percentage, duplicate rows, outliers (IQR), low-cardinality columns.
- Future role: the first check on every dataset; its report decides what the cleaner must fix.
- Scalability: column-wise vectorised pandas; can use the RAPIDS path when cuDF is available.
- Input: DataFrame. Output: quality_report (issues per column, score).
- Connects: reads from agents 1 to 4; its report goes to agent 7 and to agent 25 (learning).

### Agent 7: DataCleanerAgent
- File: backend/agents/room2_processing/data_cleaner_agent.py
- Plan ref: 2.2
- Status: not started (wraps the cleaning code in quality.py and feature_engineer.py)
- Role now: fills nulls (median for numbers, mode for text), drops duplicates, standardises types. Returns the cleaned data and a change log.
- Future role: rule-driven cleaning. Rules come from agent 6 and from learned patterns (agent 25), so the same issue is fixed the same way each time.
- Scalability: deterministic and vectorised; safe to run on each chunk.
- Input: DataFrame, rules. Output: cleaned DataFrame, change_log.
- Connects: after agent 6, before agent 8.

### Agent 8: FeatureEngineerAgent
- File: backend/agents/room2_processing/feature_engineer_agent.py
- Plan ref: 2.3
- Status: not started (wraps backend/agents/feature_engineer.py; GPU path from rapids_accelerator.py)
- Role now: adds polynomial, interaction, and binned features; encodes categories. Fits on train and applies to test to avoid leakage.
- Future role: domain feature packs (sales, healthcare, manufacturing) selected by the MCP brain.
- Scalability: uses cuDF on the GPU when present, pandas otherwise. Feature count must be capped for wide tables.
- Input: train DataFrame, test DataFrame, target. Output: features added, importance, optimal features.
- Connects: after agent 7; feeds agents 11 to 16.

### Agent 9: DataValidatorAgent
- File: backend/agents/room2_processing/data_validator_agent.py
- Plan ref: 2.4
- Status: in progress (test file and implementation being built)
- Role now: checks a cleaned DataFrame against a schema contract: required columns, dtypes, nullability, ranges, allowed values, minimum rows. Reports every violation.
- Future role: the contract gate between room 2 and room 3. A failed contract stops the run and explains why.
- Scalability: checks column by column; cost scales with column count, not row count.
- Input: df, schema. Output: status valid or invalid, errors, warnings.
- Connects: after agent 7 or 8; blocks room 3 on failure.

### Agent 10: ChunkingAgent
- File: backend/agents/room2_processing/chunking_agent.py
- Plan ref: 2.5
- Status: not started (new; the existing chunkers are for text documents, not DataFrames)
- Role now: splits a large DataFrame into row batches for processing.
- Future role: parallel batch processing across CPU cores, and the bridge between agent 4's stream and the room 2 agents.
- Scalability: batch size set from available memory. This is the agent that makes 500K+ row files manageable.
- Input: DataFrame or chunk iterator, batch_size. Output: list or iterator of batches.
- Connects: receives from agent 4; sends batches to agents 6 to 9.

---

## Room 3: Analysis (agents 11 to 16)

Existing code: the working swarm already has agents for stats, anomaly, ML evaluation, and BI. These are not counted here until they are wrapped as castle agents.

### Agent 11: StatisticalAnalystAgent
- File: backend/agents/room3_analysis/statistical_analyst_agent.py
- Plan ref: 3.1
- Status: not started (wraps backend/agents/stats.py once reconciled)
- Role now: descriptive statistics and simple inferential tests on chosen columns.
- Future role: the first analysis every run gets, so other analysts start from the same numbers.
- Scalability: column-wise; fast. Can run per batch and combine results.
- Input: DataFrame, columns. Output: stats report.
- Connects: after room 2; feeds agents 14 and 19.

### Agent 12: MLTrainerAgent
- File: backend/agents/room3_analysis/ml_trainer_agent.py
- Plan ref: 3.2
- Status: not started (ML code exists in the swarm; to be reconciled)
- Role now: trains one baseline model (fixed random seed) on a named target and reports metrics.
- Future role: model trainer for VEM19 datasets and for customer-specific predictions.
- Scalability: sampling for large tables; the model size is the limit, not row count.
- Input: DataFrame, target, task_type. Output: model, metrics.
- Connects: after agent 9; results go to agent 15 and to room 5.

### Agent 13: AnomalyDetectorAgent
- File: backend/agents/room3_analysis/anomaly_detector_agent.py
- Plan ref: 3.3
- Status: not started (anomaly.py uses IsolationForest; IQR is not implemented despite the docstring)
- Role now: flags outlier rows using IQR and isolation forest, returns indices and scores.
- Future role: continuous monitoring of recurring uploads; alerts when new data breaks the pattern.
- Scalability: isolation forest scales roughly linearly with rows; sample for very large data.
- Input: DataFrame, columns. Output: anomaly indices, scores.
- Connects: after agent 9; results go to agents 14 and 19.

### Agent 14: BusinessInsightAgent
- File: backend/agents/room3_analysis/business_insight_agent.py
- Plan ref: 3.4
- Status: not started
- Role now: turns statistics and anomalies into plain-language findings, each tied to a number.
- Future role: the main source of business findings, with the model (Nemotron or a later local model) only rewording the findings, not inventing them.
- Scalability: works on summaries, so model token use stays small.
- Input: stats report, anomalies. Output: list of findings, each with its evidence.
- Connects: after agents 11 and 13; feeds agents 19 and 20.

### Agent 15: OptimizerAgent
- File: backend/agents/room3_analysis/optimizer_agent.py
- Plan ref: 3.5
- Status: not started
- Role now: suggests parameter or threshold changes for a trained model, with the metric each change is expected to move.
- Future role: automated tuning loop for the domain models.
- Scalability: runs a bounded number of trials; cost is set by the trial budget.
- Input: model, metrics. Output: recommendations.
- Connects: after agent 12.

### Agent 16: ForecasterAgent
- File: backend/agents/room3_analysis/forecaster_agent.py
- Plan ref: 3.6
- Status: not started
- Role now: time-series forecast with a simple baseline first, then a stronger model only if it beats the baseline.
- Future role: revenue and demand forecasts, the main sales use case.
- Scalability: one series at a time; many series can run in parallel.
- Input: DataFrame, date_col, value_col, horizon. Output: forecast, interval.
- Connects: after room 2; feeds agent 19.

---

## Room 4: Output and reporting (agents 17 to 21)

### Agent 17: VisualizationAgent
- File: backend/agents/room4_output/visualization_agent.py
- Plan ref: 4.1
- Status: not started (visualization code exists in the swarm)
- Role now: makes standard charts (histogram, bar, line, scatter) with matplotlib from a chart spec.
- Future role: interactive charts for the web frontend.
- Scalability: charts sample large data; the image size is fixed.
- Input: DataFrame, chart spec. Output: image file.
- Connects: after room 3; feeds agent 18.

### Agent 18: ReportGeneratorAgent
- File: backend/agents/room4_output/report_generator_agent.py
- Plan ref: 4.2
- Status: not started (PDF logic exists in the swarm)
- Role now: builds a structured report (markdown, then PDF) from findings and charts.
- Future role: the report template layer; each customer can have their own layout.
- Scalability: one report per run; pages grow with findings.
- Input: findings, charts. Output: report file.
- Connects: after agents 14, 16, and 17.

### Agent 19: ExecutiveSummaryAgent
- File: backend/agents/room4_output/executive_summary_agent.py
- Plan ref: 4.3
- Status: not started
- Role now: five-bullet summary for a non-technical reader, taken from the top findings.
- Future role: the first thing a buyer reads; its wording is reviewed against the evidence.
- Scalability: works on the findings list, not raw data.
- Input: report. Output: summary text.
- Connects: after agent 18.

### Agent 20: DataStoryAgent
- File: backend/agents/room4_output/data_story_agent.py
- Plan ref: 4.4
- Status: not started
- Role now: explains findings in order, from what the data is, to what changed, to what to do.
- Future role: narrative output for presentations.
- Scalability: works on summaries.
- Input: findings. Output: narrative text.
- Connects: after agent 14.

### Agent 21: ExportAgent
- File: backend/agents/room4_output/export_agent.py
- Plan ref: 4.5
- Status: not started
- Role now: writes results to CSV, XLSX, JSON, or PDF.
- Future role: the single delivery point for every output format.
- Scalability: writes in chunks for large results.
- Input: result, format. Output: file path.
- Connects: last step of every run.

---

## Room 5: Memory and learning (agents 22 to 25)

### Agent 22: EpisodicMemoryAgent
- File: backend/agents/room5_memory/episodic_memory_agent.py
- Plan ref: 5.1
- Status: not started (the Milvus engine exists in room5_memory/milvus_integration.py)
- Role now: stores each run (query, result, time) and recalls similar past runs.
- Future role: lets repeated questions skip recomputation.
- Scalability: vector index; grows with the number of stored runs.
- Input: query, result. Output: stored id, recalled items.
- Connects: writes after every run; read by the MCP brain.

### Agent 23: SemanticMemoryAgent
- File: backend/agents/room5_memory/semantic_memory_agent.py
- Plan ref: 5.2
- Status: not started
- Role now: searches schemas and past findings by meaning.
- Future role: finds the right prior analysis for a new dataset that looks similar.
- Scalability: same vector store as agent 22.
- Input: query. Output: ranked matches.
- Connects: used by the MCP brain before routing.

### Agent 24: LearningAgent
- File: backend/agents/room5_memory/learning_agent.py
- Plan ref: 5.3
- Status: not started
- Role now: records outcomes and quality scores into the training log (the flywheel input).
- Future role: produces the clean dataset that retrains the local models.
- Scalability: append-only log; partitioned by month later.
- Input: run record. Output: log entry.
- Connects: receives from every room; feeds agent 25 and the training pipeline.

### Agent 25: EvolutionAgent
- File: backend/agents/room5_memory/evolution_agent.py
- Plan ref: 5.4
- Status: not started
- Role now: reads the log and suggests improvements from repeated failures. Suggestions only.
- Future role: feeds agent 28 with evidence.
- Scalability: reads the log in batches.
- Input: failure log. Output: suggestions.
- Connects: reads from agent 24; sends to room 6.

---

## Room 6: Evolution and creation (agents 26 to 29)

### Agent 26: AgentCreatorAgent
- File: backend/agents/room6_evolution/agent_creator_agent.py
- Plan ref: 6.1
- Status: not started (an existing agent_creator.py in orchestration needs review)
- Role now: writes an agent spec from a request. Spec only, no code.
- Future role: proposes new specialist agents for a customer's domain, reviewed by a person before any code is written.
- Scalability: one spec at a time; human review is the limit.
- Input: request. Output: agent spec.
- Connects: outputs go to agent 27 for complexity check, then to a person.

### Agent 27: TaskComplexityAgent
- File: backend/agents/room6_evolution/task_complexity_agent.py
- Plan ref: 6.2
- Status: not started
- Role now: labels a task simple, medium, or complex, with a reason.
- Future role: decides whether a request can use the small local model or needs the large one.
- Scalability: cheap rule-based check first; model call only when unsure.
- Input: task description. Output: label, reason.
- Connects: used by the MCP brain for routing.

### Agent 28: AgentOptimizerAgent
- File: backend/agents/room6_evolution/agent_optimizer_agent.py
- Plan ref: 6.3
- Status: not started
- Role now: reviews one agent's logs and suggests prompt or parameter changes.
- Future role: keeps agent prompts and thresholds current as data changes.
- Scalability: one agent at a time.
- Input: agent logs. Output: suggestions.
- Connects: reads from agent 25; suggestions reviewed before any change.

### Agent 29: SafetyValidatorAgent
- File: backend/agents/room6_evolution/safety_validator_agent.py
- Plan ref: 6.4
- Status: not started
- Role now: blocks generated code that uses shell calls, network calls outside an allowlist, or writes outside the outputs folder. Plain Python checks, no sandbox yet.
- Future role: the gate for any code an agent writes. Later, a sandbox if generated code runs on customer data.
- Scalability: static checks are fast; they run on every generated file.
- Input: generated code. Output: pass or fail, reasons.
- Connects: runs before any generated code is saved or executed.

---

## Room 7: Communication hub (agents 30 to 33)

All four are disabled by default. Each external call needs an explicit setting.

### Agent 30: ExternalReasoningAgent (plan name: ClaudeIntegrationAgent)
- File: backend/agents/room7_communication/external_reasoning_agent.py
- Plan ref: 7.1
- Status: not started
- Role now: optional call to an external model for a second opinion. Off by default.
- Future role: a provider-neutral reasoning call, so the model can change without rewriting agents.
- Note: the plan names this after one provider. Rename to a neutral name before building, since the stack is NVIDIA-first.
- Scalability: rate limited; costs scale with calls, so keep it off unless needed.
- Input: prompt. Output: response.
- Connects: called only by the MCP brain, never by room 1 to 6 directly.

### Agent 31: APIGatewayAgent
- File: backend/agents/room7_communication/api_gateway_agent.py
- Plan ref: 7.2
- Status: not started
- Role now: exposes agents through one FastAPI route set.
- Future role: the single entry point for the product's web and mobile clients.
- Scalability: standard web scaling; the bottleneck is the agents behind it.
- Input: request. Output: response.
- Connects: front door to the MCP brain.

### Agent 32: WebhookAgent
- File: backend/agents/room7_communication/webhook_agent.py
- Plan ref: 7.3
- Status: not started
- Role now: receives and checks signed inbound events.
- Future role: triggers runs when a customer's system sends new data.
- Scalability: queue-based later, so bursts do not drop events.
- Input: HTTP payload. Output: event record.
- Connects: starts runs through agent 1 to 5.

### Agent 33: IntegrationAgent
- File: backend/agents/room7_communication/integration_agent.py
- Plan ref: 7.4
- Status: not started
- Role now: connects to one configured external service at a time.
- Future role: connectors for CRMs, spreadsheets, and warehouses, one at a time.
- Scalability: one connector per customer setup.
- Input: service config, request. Output: response.
- Connects: fed by agent 31; writes results through agent 21.

---

## Domain agents (agents 34 to 41)

These come from the master plan's domain castle. Only five names appear in the earlier audit. The rest must be confirmed against the master plan file before they are built. Do not invent names.

### Agent 34: CustomerSegmentationAgent
- Status: not started (name from audit)
- Role now: groups customers by behaviour and value.
- Future role: sales segmentation for the first domain pack.
- Input: customer table. Output: segments with profiles.
- Connects: after room 3.

### Agent 35: RevenueForecastingAgent
- Status: not started (name from audit)
- Role now: revenue forecast per segment, using agent 16 as the base.
- Future role: the main number a sales buyer asks for.
- Input: sales table. Output: forecast by segment.
- Connects: after agent 16.

### Agent 36: ChurnPredictionAgent
- Status: not started (name from audit)
- Role now: scores each customer's risk of leaving, with the top reasons.
- Future role: retention actions, measured against outcomes logged by agent 24.
- Input: customer table. Output: risk score per customer.
- Connects: after agent 12.

### Agent 37: PatientOutcomeAgent
- Status: not started (name from audit; healthcare vertical)
- Role now: outcome analysis on patient records.
- Future role: only if healthcare is in scope. Requires privacy and compliance work before any real data is used.
- Input: patient table. Output: outcome report.
- Connects: after room 3.

### Agent 38: TreatmentOptimizationAgent
- Status: not started (name from audit; healthcare vertical)
- Role now: compares treatment options against outcomes.
- Future role: same scope condition as agent 37.
- Input: outcome table. Output: comparison report.
- Connects: after agent 37.

### Agent 39: to confirm from master plan
- Status: not started (name not in the audit)
- Connects: TBD.

### Agent 40: to confirm from master plan
- Status: not started (name not in the audit)
- Connects: TBD.

### Agent 41: to confirm from master plan
- Status: not started (name not in the audit)
- Connects: TBD.

---

## Decisions needed before building

1. **Healthcare scope (agents 37 and 38).** Decide whether healthcare is in the product. It needs privacy and compliance work that the sales path does not.
2. **Agents 39 to 41.** Read the master plan's domain section and fill these in by exact name.
3. **Agent 30 name.** Rename to a provider-neutral name before building.
4. **Agent 9 and the validator gap.** The file validator (agent 5) still rejects non-CSV uploads. Fix that before the upload path is tested end to end.
5. **Reconcile existing swarm agents** (quality, feature engineer, stats, anomaly, model evaluator, BI, visualization, PDF) with agents 6, 8, 11, 12, 13, 14, 17, and 18 before building new ones. Wrap, don't duplicate.

## Not counted in the 41

- Format router (FormatRouterAgent): an extra in room 1. It is the planned front door for all upload formats, and it is built, with its Excel and Parquet tests still depending on optional drivers.
- Existing 9-agent swarm: runs today, separate from the castle.
- MCP Brain: coordinator, not an agent.
- NVIDIA blueprints (RAG, flywheel, deep researcher, NeMo toolkit, NIM, RAPIDS, Milvus): dependencies the rooms call, not castle agents.
