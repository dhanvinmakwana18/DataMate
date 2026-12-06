# DataMate Read-Only Reconciliation Report

- **Registry Path:** `C:\DataMate\DATAMATE_41_AGENTS_DETAILED.md` (also present at `C:\Users\TONY\Downloads\DataMate\DATAMATE_41_AGENTS_DETAILED.md`)
- **Master Plan Path:** `C:\DataMate\DATAMATE_MASTER_PLAN_COMPLETE.md`
- **Project Root:** `C:\DataMate`

---

## Master plan total (per room and overall)

### Per-Room Summary Count

| Room / Section | Master Plan Claimed Count | Master Plan Actual Named Count | Registry Count | Matches 41 Total? |
| :--- | :--- | :--- | :--- | :--- |
| Room 1: Data Ingestion | 5 | 5 | 5 (Agents 1–5) | — |
| Room 2: Data Processing | 5 | 5 | 5 (Agents 6–10) | — |
| Room 3: Analysis | 6 | 6 | 6 (Agents 11–16) | — |
| Room 4: Output & Reporting | 5 | 5 | 5 (Agents 17–21) | — |
| Room 5: Memory & Learning | 4 | 4 | 4 (Agents 22–25) | — |
| Room 6: Evolution & Creation | 4 | 4 | 4 (Agents 26–29) | — |
| Room 7: Communication Hub | 4 | 4 | 4 (Agents 30–33) | — |
| Domain Agents (`Castle.load_domain_agents`) | 8 (implied by 41 − 33) | 5 (3 sales, 2 healthcare) | 8 (Agents 34–38 named; 39–41 unnamed) | — |
| **Overall Total** | **41** (line 4: `**Total Agents:** 41 (per castle)`) | **38** (33 room + 5 domain) | **41** (38 named + 3 placeholders) | **No (38 named in plan, not 41)** |

### Master Plan Agent List (Room by Room)

| # | Room | Plan Code | Exact Plan Heading Name | Exact Plan Class Name | Plan Line | Purpose in Master Plan |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Room 1: Data Ingestion | `1.1` | `Agent 1.1: CSV Loader Agent` | `CSVLoaderAgent` | L218 | Load CSV files from local or remote sources |
| 2 | Room 1: Data Ingestion | `1.2` | `Agent 1.2: URL Fetcher Agent` | `URLFetcherAgent` | L269 | Fetch data from URLs (JSON, CSV, XML, HTML tables) |
| 3 | Room 1: Data Ingestion | `1.3` | `Agent 1.3: Database Connector Agent` | `DatabaseConnectorAgent` | L332 | Connect to databases and extract data |
| 4 | Room 1: Data Ingestion | `1.4` | `Agent 1.4: Streaming Ingestion Agent` | `StreamingIngestionAgent` | L381 | Handle 500K+ row files by streaming in chunks |
| 5 | Room 1: Data Ingestion | `1.5` | `Agent 1.5: File Validator Agent` | `FileValidatorAgent` | L426 | Validate file integrity before processing |
| 6 | Room 2: Data Processing | `2.1` | `Agent 2.1: Data Quality Agent` | `DataQualityAgent` | L554 | Detect and report data quality issues |
| 7 | Room 2: Data Processing | `2.2` | `Agent 2.2: Data Cleaner Agent` | `DataCleanerAgent` | L622 | Clean data: handle nulls, duplicates, types |
| 8 | Room 2: Data Processing | `2.3` | `Agent 2.3: Feature Engineer Agent` | `FeatureEngineerAgent` | L694 | Create and select important features |
| 9 | Room 2: Data Processing | `2.4` | `Agent 2.4: Data Validator Agent` | `DataValidatorAgent` | L747 | Validate cleaned data for analysis readiness |
| 10 | Room 2: Data Processing | `2.5` | `Agent 2.5: Chunking Agent (for 500K+ rows)` | `ChunkingAgent` | L799 | Split large datasets into manageable chunks |
| 11 | Room 3: Analysis | `3.1` | `Agent 3.1: Statistical Analyst Agent` | `StatisticalAnalystAgent` | L909 | Statistical analysis: distributions, correlations, hypothesis testing |
| 12 | Room 3: Analysis | `3.2` | `Agent 3.2: ML Model Trainer Agent` | `MLModelTrainerAgent` | L971 | Train multiple ML models and compare |
| 13 | Room 3: Analysis | `3.3` | `Agent 3.3: Anomaly Detection Agent` | `AnomalyDetectionAgent` | L1053 | Detect anomalies and outliers |
| 14 | Room 3: Analysis | `3.4` | `Agent 3.4: Business Insight Agent` | `BusinessInsightAgent` | L1107 | Translate technical findings to business value |
| 15 | Room 3: Analysis | `3.5` | `Agent 3.5: Optimization Agent` | `OptimizationAgent` | L1166 | Find optimization opportunities |
| 16 | Room 3: Analysis | `3.6` | `Agent 3.6: Forecasting Agent` | `ForecastingAgent` | L1211 | Time series analysis and forecasting |
| 17 | Room 4: Output & Reporting | `4.1` | `Agent 4.1: Visualization Agent` | `VisualizationAgent` | L1328 | Create charts and visualizations |
| 18 | Room 4: Output & Reporting | `4.2` | `Agent 4.2: Report Generator Agent` | `ReportGeneratorAgent` | L1385 | Generate PDF reports |
| 19 | Room 4: Output & Reporting | `4.3` | `Agent 4.3: Executive Summary Agent` | `ExecutiveSummaryAgent` | L1449 | Generate executive summaries |
| 20 | Room 4: Output & Reporting | `4.4` | `Agent 4.4: Data Story Agent` | `DataStoryAgent` | L1487 | Create narrative around data insights |
| 21 | Room 4: Output & Reporting | `4.5` | `Agent 4.5: Export Agent` | `ExportAgent` | L1523 | Export results in multiple formats |
| 22 | Room 5: Memory & Learning | `5.1` | `Agent 5.1: Episodic Memory Agent` | `EpisodicMemoryAgent` | L1637 | Store and recall past analyses |
| 23 | Room 5: Memory & Learning | `5.2` | `Agent 5.2: Semantic Memory Agent` | `SemanticMemoryAgent` | L1702 | Store domain knowledge and patterns |
| 24 | Room 5: Memory & Learning | `5.3` | `Agent 5.3: Learning Agent` | `LearningAgent` | L1758 | Analyze what worked and improve |
| 25 | Room 5: Memory & Learning | `5.4` | `Agent 5.4: Evolution Agent (Phase 6)` | `EvolutionAgent` | L1808 | Self-improve and create new agents |
| 26 | Room 6: Evolution & Creation | `6.1` | `Agent 6.1: Agent Creator Agent` | `AgentCreatorAgent` | L1921 | Design and code new agents |
| 27 | Room 6: Evolution & Creation | `6.2` | `Agent 6.2: Task Complexity Analyzer` | `TaskComplexityAnalyzerAgent` | L1968 | Analyze if task needs a new specialist agent |
| 28 | Room 6: Evolution & Creation | `6.3` | `Agent 6.3: Agent Optimizer Agent` | `AgentOptimizerAgent` | L2005 | Improve existing agents |
| 29 | Room 6: Evolution & Creation | `6.4` | `Agent 6.4: Safety Validator Agent` | `SafetyValidatorAgent` | L2044 | Test new agents for safety |
| 30 | Room 7: Communication Hub | `7.1` | `Agent 7.1: Claude Integration Agent` | `ClaudeIntegrationAgent` | L2158 | Connect to Claude via MCP Brain |
| 31 | Room 7: Communication Hub | `7.2` | `Agent 7.2: API Gateway Agent` | `APIGatewayAgent` | L2195 | Expose DataMate as REST API |
| 32 | Room 7: Communication Hub | `7.3` | `Agent 7.3: Webhook Agent` | `WebhookAgent` | L2227 | Listen for and trigger analyses |
| 33 | Room 7: Communication Hub | `7.4` | `Agent 7.4: Integration Agent` | `IntegrationAgent` | L2262 | Connect to third-party tools |
| 34 | Multi-Castle (`sales` domain) | None | `'customer_segmentation': CustomerSegmentationAgent()` | `CustomerSegmentationAgent` | L2365 | Load domain-specific sales agent for customer segmentation |
| 35 | Multi-Castle (`sales` domain) | None | `'revenue_forecasting': RevenueForecastingAgent()` | `RevenueForecastingAgent` | L2366 | Load domain-specific sales agent for revenue forecasting |
| 36 | Multi-Castle (`sales` domain) | None | `'churn_prediction': ChurnPredictionAgent()` | `ChurnPredictionAgent` | L2367 | Load domain-specific sales agent for churn prediction |
| 37 | Multi-Castle (`healthcare` domain) | None | `'patient_outcome_prediction': PatientOutcomeAgent()` | `PatientOutcomeAgent` | L2371 | Load domain-specific healthcare agent for patient outcome prediction |
| 38 | Multi-Castle (`healthcare` domain) | None | `'treatment_optimization': TreatmentOptimizationAgent()` | `TreatmentOptimizationAgent` | L2372 | Load domain-specific healthcare agent for treatment optimization |

### Agents 39, 40, and 41 in Master Plan

- **Finding:** `DATAMATE_MASTER_PLAN_COMPLETE.md` **does not name** Agents 39, 40, or 41 anywhere in its 2,757 lines.
- **Exact Quote from Master Plan (lines 2361–2375):**
  - Line 2361: `def load_domain_agents(self, domain: str):`
  - Line 2363–2367: `if domain == 'sales': return { 'customer_segmentation': CustomerSegmentationAgent(), 'revenue_forecasting': RevenueForecastingAgent(), 'churn_prediction': ChurnPredictionAgent(), }`
  - Line 2369–2373: `elif domain == 'healthcare': return { 'patient_outcome_prediction': PatientOutcomeAgent(), 'treatment_optimization': TreatmentOptimizationAgent(), }`
  - Line 2374: `# etc.`
- **Additional Quote (line 2387):** `'manufacturing': Castle('Mfg Castle', 'manufacturing'),` — references a manufacturing castle but defines no agent names for it.

---

## Mismatches (table)

### A. Registry vs. Master Plan Mismatches (Name, Room, Plan Code, File Path)

| Registry # | Registry Name | Plan Name (Heading / Class) | Difference |
| :--- | :--- | :--- | :--- |
| 1–33 | All Room 1–7 Agents (`*_agent.py`) | All Room 1–7 Agents (`*.py` without `_agent` suffix) | Registry file paths append `_agent.py` (e.g., `csv_loader_agent.py`), whereas Master Plan file paths omit `_agent` (e.g., `csv_loader.py` at L262). |
| 6 & 9 | Summary line 10: `Agent 6 (2.4 DataValidator) is in progress` | `Agent 2.1: Data Quality Agent` / `Agent 2.4: Data Validator Agent` | Registry line 10 mislabels Agent 6 as `2.4 DataValidator`; in the Registry body, Agent 6 is `2.1 DataQualityAgent` (L108) and Agent 9 is `2.4 DataValidatorAgent` (L138). |
| 12 | `MLTrainerAgent` (ref `3.2`) | `Agent 3.2: ML Model Trainer Agent` / `MLModelTrainerAgent` (L971–973) | Registry shortens class/agent name from `MLModelTrainerAgent` to `MLTrainerAgent` and file from `ml_model_trainer.py` to `ml_trainer_agent.py`. |
| 13 | `AnomalyDetectorAgent` (ref `3.3`) | `Agent 3.3: Anomaly Detection Agent` / `AnomalyDetectionAgent` (L1053–1055) | Registry uses `AnomalyDetectorAgent` (`anomaly_detector_agent.py`) instead of `AnomalyDetectionAgent` (`anomaly_detection.py`). |
| 15 | `OptimizerAgent` (ref `3.5`) | `Agent 3.5: Optimization Agent` / `OptimizationAgent` (L1166–1168) | Registry uses `OptimizerAgent` (`optimizer_agent.py`) instead of `OptimizationAgent` (`optimization.py`). |
| 16 | `ForecasterAgent` (ref `3.6`) | `Agent 3.6: Forecasting Agent` / `ForecastingAgent` (L1211–1213) | Registry uses `ForecasterAgent` (`forecaster_agent.py`) instead of `ForecastingAgent` (`forecasting.py`). |
| 22 | `EpisodicMemoryAgent` (ref `5.1`) | `Agent 5.1: Episodic Memory Agent` / `EpisodicMemoryAgent` (L1637, L1695) | Registry file is `episodic_memory_agent.py`; Master Plan file is `episodic.py` (L1695). |
| 23 | `SemanticMemoryAgent` (ref `5.2`) | `Agent 5.2: Semantic Memory Agent` / `SemanticMemoryAgent` (L1702, L1751) | Registry file is `semantic_memory_agent.py`; Master Plan file is `semantic.py` (L1751). |
| 27 | `TaskComplexityAgent` (ref `6.2`) | `Agent 6.2: Task Complexity Analyzer` / `TaskComplexityAnalyzerAgent` (L1968–1970) | Registry shortens `TaskComplexityAnalyzerAgent` (`task_complexity_analyzer.py`) to `TaskComplexityAgent` (`task_complexity_agent.py`). |
| 30 | `ExternalReasoningAgent (plan name: ClaudeIntegrationAgent)` (ref `7.1`) | `Agent 7.1: Claude Integration Agent` / `ClaudeIntegrationAgent` (L2158–2160) | Registry renames `ClaudeIntegrationAgent` (`claude_integration.py`) to `ExternalReasoningAgent` (`external_reasoning_agent.py`). |
| 34–38 | `CustomerSegmentationAgent`, `RevenueForecastingAgent`, `ChurnPredictionAgent`, `PatientOutcomeAgent`, `TreatmentOptimizationAgent` | Inline dict entries in `Castle.load_domain_agents()` (L2365–2372) | Neither Registry nor Master Plan assigns plan codes or file paths; Master Plan places them under `Multi-Castle Infrastructure` rather than a numbered room. |
| 39–41 | `to confirm from master plan` | Not present in Master Plan (L2374: `# etc.`) | Registry lists 3 unnamed placeholders to reach 41; Master Plan does not define or name Agents 39, 40, or 41. |

### B. Registry vs. Disk Verification (Agents 1 to 41)

| Registry # | Registry Agent Name | Registry File Path | Exists on Disk? | Registry Status | Actual Disk & Test Status | Matches Registry Status? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `CSVLoaderAgent` | `backend/agents/room1_ingestion/csv_loader_agent.py` | Yes | `built and tested` | File exists; 2 tests collected in `test_csv_loader_agent.py` (tests not executed in this step) | Yes (pending test execution) |
| 2 | `URLFetcherAgent` | `backend/agents/room1_ingestion/url_fetcher_agent.py` | Yes | `built and tested` | File exists; 3 tests collected in `test_url_fetcher_agent.py` (tests not executed in this step) | Yes (pending test execution) |
| 3 | `DatabaseConnectorAgent` | `backend/agents/room1_ingestion/database_connector_agent.py` | Yes | `built and tested` | File exists; 7 tests collected in `test_database_connector_agent.py` (tests not executed in this step) | Yes (pending test execution) |
| 4 | `StreamingIngestionAgent` | `backend/agents/room1_ingestion/streaming_ingestion_agent.py` | Yes | `built and tested` | File exists; 3 tests collected in `test_streaming_ingestion_agent.py` (tests not executed in this step) | Yes (pending test execution) |
| 5 | `FileValidatorAgent` | `backend/agents/room1_ingestion/file_validator_agent.py` | Yes | `built and tested` | File exists; 4 tests collected in `test_file_validator_agent.py` (tests not executed in this step) | Yes (pending test execution) |
| 6 | `DataQualityAgent` | `backend/agents/room2_processing/data_quality_agent.py` | Yes | `not started` | File exists (220 lines); 1 test collected in `test_room2_processing.py` (not executed in this step) | **No** (file & test exist on disk) |
| 7 | `DataCleanerAgent` | `backend/agents/room2_processing/data_cleaner_agent.py` | Yes | `not started` | File exists (195 lines); 1 test collected in `test_room2_processing.py` (not executed in this step) | **No** (file & test exist on disk) |
| 8 | `FeatureEngineerAgent` | `backend/agents/room2_processing/feature_engineer_agent.py` | Yes | `not started` | File exists (288 lines); 1 test collected in `test_room2_processing.py` (not executed in this step) | **No** (file & test exist on disk) |
| 9 | `DataValidatorAgent` | `backend/agents/room2_processing/data_validator_agent.py` | Yes | `in progress` | File exists (242 lines); 1 test collected in `test_room2_processing.py` (not executed in this step) | Yes (`in progress` until test pass verified) |
| 10 | `ChunkingAgent` | `backend/agents/room2_processing/chunking_agent.py` | Yes | `not started` | File exists (192 lines); 1 test collected in `test_room2_processing.py` (not executed in this step) | **No** (file & test exist on disk) |
| 11 | `StatisticalAnalystAgent` | `backend/agents/room3_analysis/statistical_analyst_agent.py` | Yes | `not started` | File exists (196 lines); 1 test collected in `test_room3_analysis.py` (not executed in this step) | **No** (file & test exist on disk) |
| 12 | `MLTrainerAgent` | `backend/agents/room3_analysis/ml_trainer_agent.py` | Yes | `not started` | File exists (230 lines); 1 test collected in `test_room3_analysis.py` (not executed in this step) | **No** (file & test exist on disk) |
| 13 | `AnomalyDetectorAgent` | `backend/agents/room3_analysis/anomaly_detector_agent.py` | Yes | `not started` | File exists (235 lines); 1 test collected in `test_room3_analysis.py` (not executed in this step) | **No** (file & test exist on disk) |
| 14 | `BusinessInsightAgent` | `backend/agents/room3_analysis/business_insight_agent.py` | Yes | `not started` | File exists (202 lines); 1 shared test collected in `test_room3_analysis.py` (not executed in this step) | **No** (file & test exist on disk) |
| 15 | `OptimizerAgent` | `backend/agents/room3_analysis/optimizer_agent.py` | Yes | `not started` | File exists (186 lines); 1 shared test collected in `test_room3_analysis.py` (not executed in this step) | **No** (file & test exist on disk) |
| 16 | `ForecasterAgent` | `backend/agents/room3_analysis/forecaster_agent.py` | Yes | `not started` | File exists (171 lines); 1 test collected in `test_room3_analysis.py` (not executed in this step) | **No** (file & test exist on disk) |
| 17 | `VisualizationAgent` | `backend/agents/room4_output/visualization_agent.py` | No | `not started` | `not started` (directory `backend/agents/room4_output` does not exist) | Yes |
| 18 | `ReportGeneratorAgent` | `backend/agents/room4_output/report_generator_agent.py` | No | `not started` | `not started` | Yes |
| 19 | `ExecutiveSummaryAgent` | `backend/agents/room4_output/executive_summary_agent.py` | No | `not started` | `not started` | Yes |
| 20 | `DataStoryAgent` | `backend/agents/room4_output/data_story_agent.py` | No | `not started` | `not started` | Yes |
| 21 | `ExportAgent` | `backend/agents/room4_output/export_agent.py` | No | `not started` | `not started` | Yes |
| 22 | `EpisodicMemoryAgent` | `backend/agents/room5_memory/episodic_memory_agent.py` | No | `not started` | `not started` (directory `backend/agents/room5_memory` does not exist) | Yes |
| 23 | `SemanticMemoryAgent` | `backend/agents/room5_memory/semantic_memory_agent.py` | No | `not started` | `not started` | Yes |
| 24 | `LearningAgent` | `backend/agents/room5_memory/learning_agent.py` | No | `not started` | `not started` | Yes |
| 25 | `EvolutionAgent` | `backend/agents/room5_memory/evolution_agent.py` | No | `not started` | `not started` | Yes |
| 26 | `AgentCreatorAgent` | `backend/agents/room6_evolution/agent_creator_agent.py` | No | `not started` | `not started` (directory `backend/agents/room6_evolution` does not exist) | Yes |
| 27 | `TaskComplexityAgent` | `backend/agents/room6_evolution/task_complexity_agent.py` | No | `not started` | `not started` | Yes |
| 28 | `AgentOptimizerAgent` | `backend/agents/room6_evolution/agent_optimizer_agent.py` | No | `not started` | `not started` | Yes |
| 29 | `SafetyValidatorAgent` | `backend/agents/room6_evolution/safety_validator_agent.py` | No | `not started` | `not started` | Yes |
| 30 | `ExternalReasoningAgent` | `backend/agents/room7_communication/external_reasoning_agent.py` | No | `not started` | `not started` (directory `backend/agents/room7_communication` does not exist) | Yes |
| 31 | `APIGatewayAgent` | `backend/agents/room7_communication/api_gateway_agent.py` | No | `not started` | `not started` | Yes |
| 32 | `WebhookAgent` | `backend/agents/room7_communication/webhook_agent.py` | No | `not started` | `not started` | Yes |
| 33 | `IntegrationAgent` | `backend/agents/room7_communication/integration_agent.py` | No | `not started` | `not started` | Yes |
| 34 | `CustomerSegmentationAgent` | None specified in registry | No | `not started` | `not started` | Yes |
| 35 | `RevenueForecastingAgent` | None specified in registry | No | `not started` | `not started` | Yes |
| 36 | `ChurnPredictionAgent` | None specified in registry | No | `not started` | `not started` | Yes |
| 37 | `PatientOutcomeAgent` | None specified in registry | No | `not started` | `not started` | Yes |
| 38 | `TreatmentOptimizationAgent` | None specified in registry | No | `not started` | `not started` | Yes |
| 39 | `to confirm from master plan` | None specified in registry | No | `not started` | `not started` | Yes |
| 40 | `to confirm from master plan` | None specified in registry | No | `not started` | `not started` | Yes |
| 41 | `to confirm from master plan` | None specified in registry | No | `not started` | `not started` | Yes |

---

## Missing from registry

- **None (0 agents).** Every one of the 38 agents named in `DATAMATE_MASTER_PLAN_COMPLETE.md` (33 room agents `1.1`–`7.4` plus 5 domain agents in `Castle.load_domain_agents`) has a corresponding entry in `DATAMATE_41_AGENTS_DETAILED.md`.

---

## Extra files not in registry

| File Path on Disk | Category / Role | In 41-Agent Registry? | Status on Disk |
| :--- | :--- | :--- | :--- |
| `backend/agents/room1_ingestion/format_router_agent.py` | Room 1 extra agent (`FormatRouterAgent`) | Listed only under "Not counted in the 41" (L478) | Exists; 10 tests collected in `tests/agents/test_format_router_agent.py` |
| `backend/agents/room1_ingestion/room_orchestrator.py` | Room 1 orchestrator (`Room1Orchestrator`) | Registry L60 says `(not built yet)` | Exists; 6 tests collected in `tests/agents/test_room_orchestrator.py` |
| `backend/agents/room2_processing/room_orchestrator.py` | Room 2 orchestrator (`DataProcessingRoom`) | No | Exists; 1 test collected in `tests/agents/test_room2_processing.py` |
| `backend/agents/room3_analysis/room_orchestrator.py` | Room 3 orchestrator (`DataAnalysisRoom`) | No | Exists; 1 test collected in `tests/agents/test_room3_analysis.py` |
| `backend/agents/base_agent.py` | Base NeMo agent class (`DataMateAgent`) | No (shared base class) | Exists; tested via agent and blueprint suites |
| `backend/agents/datamate.py` | Swarm Agent 1: Data Engineer (`DataMateAgent`) | Listed generally under "Not counted in the 41" (L479) | Exists; used by `SwarmOrchestrator` |
| `backend/agents/quality.py` | Swarm Agent 2: Quality (`DataQualitySpecialist`) | Mentioned as wrapped target for Agent 6 (L111) | Exists; used by `SwarmOrchestrator` and `DataQualityAgent` |
| `backend/agents/eda.py` | Swarm Agent 3: EDA (`EDASpecialist`) | No | Exists; used by `SwarmOrchestrator` |
| `backend/agents/anomaly.py` | Swarm Agent 4: Anomaly (`AnomalyDetector`) | Mentioned in Agent 13 note (L187) | Exists; used by `SwarmOrchestrator` |
| `backend/agents/feature_engineer.py` | Swarm Agent 5: Feature Engineer (`FeatureEngineeringAgent`) | Mentioned as wrapped target for Agent 8 (L131) | Exists; used by `SwarmOrchestrator` |
| `backend/agents/model_evaluator.py` | Swarm Agent 6: ML Evaluator (`ModelEvaluationAgent`) | No | Exists; used by `SwarmOrchestrator` |
| `backend/agents/stats.py` | Swarm Agent 7: Stats (`StatisticalAnalyst`) | Mentioned as wrapped target for Agent 11 (L167) | Exists; used by `SwarmOrchestrator` |
| `backend/agents/visualization.py` | Swarm Agent 8: Visualization (`VisualizationSpecialist`) | No | Exists; used by `SwarmOrchestrator` |
| `backend/agents/bi_analyst.py` | Swarm Agent 9: BI (`BusinessIntelligenceAgent`) | No | Exists; used by `SwarmOrchestrator` |
| `backend/agents/descriptive.py` | Swarm helper: `DescriptiveAnalyst` | No | Exists; used by `SwarmOrchestrator` |
| `backend/agents/intent_router.py` | Swarm helper: `IntentRouter` | No | Exists; used by `SwarmOrchestrator` |
| `backend/agents/target_validator.py` | Swarm helper: `TargetInferenceEngine` | No | Exists; used by `SwarmOrchestrator` |
| `backend/agents/csv_loader.py` | Legacy top-level `CSVLoaderAgent` | No (superseded by `room1_ingestion/csv_loader_agent.py`) | Exists; no dedicated test in `tests/agents/` |
| `backend/agents/code_quality.py` | Standalone `CodeQualityAgent` | No | Exists; no dedicated test in `tests/agents/` |
| `backend/agents/dummy_math_agent.py` | Sandbox/test dummy math agent | No | Exists; no dedicated test in `tests/agents/` |
| `backend/agents/dummy_math_agent_backup.py` | Backup of dummy math agent | No | Exists; no dedicated test in `tests/agents/` |
| `backend/agents/test_safety_agent.py` | Top-level safety test fixture file | No | Exists; not collected under `tests/agents/` |
| `backend/room2_processing/rapids_accelerator.py` | Blueprint #6 GPU processing (`RAPIDSAcceleratedProcessing`) | Listed under "Not counted in the 41" (L481) | Exists outside `backend/agents/` |
| `backend/room5_memory/milvus_integration.py` | Blueprint #7 vector memory (`MilvusSemanticMemory`) | Mentioned in Agent 22 note (L285) | Exists outside `backend/agents/` |
| `backend/orchestration/swarm.py` | 9-Agent `SwarmOrchestrator` | Listed under "Not counted in the 41" (L479) | Exists; tested in `tests/backend/test_datamate_orchestrator.py` |
| `backend/orchestration/agent_creator.py` | Legacy `AgentCreator` in orchestration | Mentioned in Agent 26 note (L329) | Exists; no test in `tests/agents/` |
| `backend/orchestration/evolution.py` | Legacy evolution module in orchestration | No | Exists; no test in `tests/agents/` |
| `backend/orchestration/meta_agent.py` | Legacy meta-agent orchestrator | No | Exists; no test in `tests/agents/` |
| `backend/orchestration/nemotron.py` | Legacy Nemotron client in orchestration | No | Exists; no test in `tests/agents/` |
| `backend/orchestration/router.py` | Legacy router in orchestration | No | Exists; no test in `tests/agents/` |
| `backend/orchestration/state.py` | Legacy state definitions in orchestration | No | Exists; no test in `tests/agents/` |
| `backend/orchestration/agentic/*` (`nodes.py`, `state.py`, `tools.py`, `workflow.py`) | Agentic LangGraph workflow modules | No | Exist; no tests in `tests/agents/` |
| `backend/orchestration/ieg/*` (`orchestrator.py`, `schemas.py`) | IEG orchestration modules | No | Exist; no tests in `tests/agents/` |
| `backend/orchestration/nodes/*` (`basic_nodes.py`, `processors.py`) | Orchestration node helpers | No | Exist; no tests in `tests/agents/` |
| `backend/swarm/*` (`capabilities.py`, `contracts.py`, `events.py`, `nodes.py`) | Swarm contract and event definitions | No | Exist; no tests in `tests/agents/` |

---

## Swarm overlap decisions

| Castle Agent | Existing Swarm File(s) | Decision |
| :--- | :--- | :--- |
| **Agent 6 (`DataQualityAgent`)** | `backend/agents/quality.py` (`DataQualitySpecialist`) | **Wrap** `DataQualitySpecialist` (already instantiated as `self._specialist` inside `data_quality_agent.py`) while adding IQR outlier and low-cardinality checks. |
| **Agent 8 (`FeatureEngineerAgent`)** | `backend/agents/feature_engineer.py` (`FeatureEngineeringAgent`) | **Wrap** `FeatureEngineeringAgent` (and `backend/room2_processing/rapids_accelerator.py` when GPU is enabled) so `SwarmOrchestrator` and Room 2 share one leakage-free feature pipeline. |
| **Agent 11 (`StatisticalAnalystAgent`)** | `backend/agents/stats.py` (`StatisticalAnalyst`) and `backend/agents/eda.py` (`EDASpecialist`) | **Wrap** `StatisticalAnalyst` and `EDASpecialist` inside `StatisticalAnalystAgent` so descriptive stats and p-value hypothesis tests come from one implementation. |
| **Agent 12 (`MLTrainerAgent`)** | `backend/agents/model_evaluator.py` (`ModelEvaluationAgent`) | **Wrap** `ModelEvaluationAgent` for multi-model tournament runs while keeping `MLTrainerAgent.train_baseline()` as the fast single-seed baseline mode. |
| **Agent 13 (`AnomalyDetectorAgent`)** | `backend/agents/anomaly.py` (`AnomalyDetector`) | **Wrap** `AnomalyDetector` for IsolationForest detection and extend it with the univariate IQR thresholding implemented in `anomaly_detector_agent.py`. |
| **Agent 14 (`BusinessInsightAgent`)** | `backend/agents/bi_analyst.py` (`BusinessIntelligenceAgent`) and `backend/agents/descriptive.py` (`DescriptiveAnalyst`) | **Wrap** `BusinessIntelligenceAgent` (Nemotron LLM synthesis) and `DescriptiveAnalyst` on top of `BusinessInsightAgent`'s deterministic evidence-grounded findings. |
| **Agent 17 (`VisualizationAgent`)** | `backend/agents/visualization.py` (`VisualizationSpecialist`) | **Wrap** `VisualizationSpecialist` inside `backend/agents/room4_output/visualization_agent.py` using the standard Castle result envelope. |
| **Agent 18 (`ReportGeneratorAgent`)** | `backend/orchestration/swarm.py` (`SwarmOrchestrator._generate_unified_report` + `backend/reporting/generator.py`) | **Wrap** `ExecutiveReportGenerator` and the PDF assembly logic from `SwarmOrchestrator._generate_unified_report` inside `backend/agents/room4_output/report_generator_agent.py`. |

---

## Collected test counts per file

Executed command: `python -m pytest tests/agents/ -v --co -q` (collection only; tests not executed).

| Test File in `tests/agents/` | Collected Test Count | Notes |
| :--- | :--- | :--- |
| `tests/agents/test_csv_loader_agent.py` | 2 | Agent 1 (`CSVLoaderAgent`) |
| `tests/agents/test_database_connector_agent.py` | 7 | Agent 3 (`DatabaseConnectorAgent`) |
| `tests/agents/test_data_scientist.py` | 0 | Contains only `# Failed to generate tests` (1 line) |
| `tests/agents/test_file_validator_agent.py` | 4 | Agent 5 (`FileValidatorAgent`) |
| `tests/agents/test_format_router_agent.py` | 10 | Extra Room 1 agent (`FormatRouterAgent`) |
| `tests/agents/test_room2_processing.py` | 6 | Agents 6–10 (1 test each) + `DataProcessingRoom` orchestrator (1 test) |
| `tests/agents/test_room3_analysis.py` | 6 | Agents 11–13, 16 (1 test each), Agents 14–15 (1 combined test) + `DataAnalysisRoom` orchestrator (1 test) |
| `tests/agents/test_room_orchestrator.py` | 6 | Room 1 orchestrator (`Room1Orchestrator`) |
| `tests/agents/test_streaming_ingestion_agent.py` | 3 | Agent 4 (`StreamingIngestionAgent`) |
| `tests/agents/test_url_fetcher_agent.py` | 3 | Agent 2 (`URLFetcherAgent`) |
| **Total (`tests/agents/`)** | **47** | **Across 10 test files (9 active modules, 1 empty stub)** |

---

## Open questions

1. **Agents 39, 40, and 41 Identities:** Since `DATAMATE_MASTER_PLAN_COMPLETE.md` stops at `# etc.` on line 2374 after naming 33 room agents and 5 domain agents (38 total), what are the exact names and domains (e.g., Manufacturing Castle on line 2387) for Agents 39, 40, and 41, or should the official total be revised to 38?
2. **Domain Agent Paths and Codes (Agents 34–38):** Should Domain Agents 34–38 live in `backend/agents/domain/` (or `backend/agents/room8_domain/`) and be assigned plan codes `8.1`–`8.5`?
3. **Healthcare Vertical Scope (Agents 37–38):** Are `PatientOutcomeAgent` (Agent 37) and `TreatmentOptimizationAgent` (Agent 38) in scope for the current build, or deferred?
4. **Canonical Class & File Naming for Agents 12, 13, 15, 16, 27, and 30:** Should the Registry names (`MLTrainerAgent`, `AnomalyDetectorAgent`, `OptimizerAgent`, `ForecasterAgent`, `TaskComplexityAgent`, `ExternalReasoningAgent`) and `*_agent.py` file suffix remain authoritative over the Master Plan's older class/file names?
5. **Agents 6–16 Implementation Reconciliation:** Agents 6–16 already exist on disk under `backend/agents/room2_processing/` and `backend/agents/room3_analysis/` (with 12 tests in `test_room2_processing.py` and `test_room3_analysis.py`), but Agents 8, 11, 12, 13, and 14 currently re-implement logic rather than wrapping `backend/agents/feature_engineer.py`, `stats.py`, `model_evaluator.py`, `anomaly.py`, and `bi_analyst.py`. Should these existing Room 2–3 files be updated to wrap the Swarm agents and given per-agent test files before marking them `built and tested` in the Registry?
6. **Empty Test File (`tests/agents/test_data_scientist.py`):** Should `tests/agents/test_data_scientist.py` (currently a 1-line comment `# Failed to generate tests`) be removed or repurposed?
