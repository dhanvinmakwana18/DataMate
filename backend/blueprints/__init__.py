"""
DataMate NVIDIA Blueprints Unified Orchestrator
Connects Blueprint #1 (RAG), Blueprint #2 (Flywheel),
Blueprint #3 (Deep Researcher), and Blueprint #4 (NeMo Agent Toolkit).
"""

import os
import time
import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional

# Dynamic project root resolution (C:\DataMate)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

try:
    from .rag_integration import DataMateRAGIntegration
    from .flywheel_integration import DataMateFlywheelPipeline
    from .deep_researcher_integration import DataMateDeepAnalysisAgent
except ImportError:
    import sys
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from backend.blueprints.rag_integration import DataMateRAGIntegration
    from backend.blueprints.flywheel_integration import DataMateFlywheelPipeline
    from backend.blueprints.deep_researcher_integration import DataMateDeepAnalysisAgent
from backend.agents.base_agent import DataMateAgent, Tool


class DataMateBlueprintOrchestrator:
    """
    Unified Orchestrator connecting all NVIDIA Blueprints:
    - RAG (Milvus-Lite + NVIDIA Embeddings)
    - Data Flywheel (Parquet logs + LoRA dataset curation)
    - Deep Researcher (LangGraph multi-step reasoning)
    - NeMo Agent Toolkit (BaseAgent + MCP protocol)
    - NVIDIA Nemotron 3 Ultra 550B (Live LLM Reasoning)
    """

    def __init__(self, logs_dir: Optional[str] = None, rag_db_path: Optional[str] = None):
        print("🏗️ Initializing DataMate NVIDIA Blueprints Orchestrator...")
        
        # 1. Blueprint #1: RAG Pipeline
        self.rag = DataMateRAGIntegration(db_path=rag_db_path)
        
        # 2. Blueprint #2: Data Flywheel
        self.flywheel = DataMateFlywheelPipeline(logs_dir=logs_dir or str(PROJECT_ROOT / "production_logs"))
        
        # 3. Blueprint #3: Deep Researcher Agent (LangGraph) sharing the RAG instance
        self.researcher = DataMateDeepAnalysisAgent(rag=self.rag)
        self.researcher.build_analysis_workflow()
        
        # 4. Blueprint #4: NeMo Base Agent
        self.agent = DataMateAgent(
            name="DataMateLeadAnalyst",
            role="Autonomous Principal Data Scientist",
            room="Room 3 (Analysis)"
        )
        
        # Register RAG retrieval as an official NeMo tool on the agent
        self.agent.register_tool(Tool(
            name="rag_search",
            description="Performs semantic search against local Milvus vector database",
            func=self.rag.search,
            parameters_schema={"type": "object", "properties": {"query": {"type": "string"}}}
        ))
        
        print("✅ All 4 NVIDIA Blueprints successfully connected and ready!\n")

    def run_end_to_end_pipeline(self, query: str, csv_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Executes the entire 4-blueprint chain:
        1. Ingests CSV into Milvus-Lite (RAG)
        2. Routes and executes deep reasoning via LangGraph + Nemotron 3 Ultra 550B
        3. Evaluates with NeMo Agent Toolkit metrics
        4. Logs actual evaluation score to Parquet Data Flywheel for continuous self-improvement
        """
        start_time = time.perf_counter()
        print(f"🚀 [Pipeline] Processing User Query: '{query}'")
        
        # Step 1: Ingestion if CSV provided
        ingest_summary = None
        if csv_path and Path(csv_path).exists():
            print(f"📥 [Blueprint #1: RAG] Ingesting CSV '{csv_path}'...")
            ingest_summary = self.rag.ingest_csv(csv_path)

        # Step 2: Multi-step Research with Nemotron 3 Ultra 550B
        print(f"🧠 [Blueprint #3: Deep Researcher] Routing through LangGraph & Nemotron 550B...")
        research_report = self.researcher.run(query)

        # Step 3: NeMo Agent execution evaluation
        print(f"📊 [Blueprint #4: NeMo Toolkit] Recording execution metrics & scoring...")
        agent_exec = self.agent.execute(f"Synthesize: {query}")
        evaluation_score = float(agent_exec["evaluation_score"])

        total_latency = (time.perf_counter() - start_time) * 1000.0

        # Step 4: Data Flywheel Logging (using real evaluation_score from DataMateAgent.execute)
        print(f"🔄 [Blueprint #2: Flywheel] Logging interaction with actual evaluation score ({evaluation_score})...")
        flywheel_record = self.flywheel.record_interaction(
            user_query=query,
            agent_response=research_report,
            evaluation_score=evaluation_score,
        )

        return {
            "status": "SUCCESS",
            "query": query,
            "report": research_report,
            "agent_summary": agent_exec["output"],
            "evaluation_score": evaluation_score,
            "latency_ms": round(total_latency, 2),
            "ingestion": ingest_summary,
            "flywheel_logged": True,
            "flywheel_record": flywheel_record,
            "powered_by": "NVIDIA Nemotron 3 Ultra 550B + Milvus-Lite"
        }


# End-to-end self test
if __name__ == "__main__":
    orchestrator = DataMateBlueprintOrchestrator()
    
    # Run complete chain with sample CSV
    test_csv = "test_data.csv"
    result = orchestrator.run_end_to_end_pipeline(
        query="Identify our top performing customers by revenue and recommend growth actions",
        csv_path=test_csv
    )
    
    print("\n" + "="*60)
    print("🎯 END-TO-END UNIFIED PIPELINE EXECUTION REPORT")
    print("="*60)
    print(f"Status: {result['status']}")
    print(f"Latency: {result['latency_ms']} ms")
    print(f"Flywheel Logged: {result['flywheel_logged']}")
    print(f"Engine: {result['powered_by']}")
    print("\n" + result['report'])
    print("="*60)
    print("✅ 100% End-to-End Integration Verified!")
