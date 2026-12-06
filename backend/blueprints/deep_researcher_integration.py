import os
import re
from pathlib import Path
from typing import Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

try:
    from backend.blueprints.rag_integration import DataMateRAGIntegration
except ImportError:
    from rag_integration import DataMateRAGIntegration

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_project_env() -> None:
    """Load environment variables dynamically from project root .env.txt."""
    env_path = PROJECT_ROOT / ".env.txt"
    if env_path.exists():
        load_dotenv(env_path, override=True)

    if not os.getenv("NVIDIA_API_KEY"):
        try:
            from backend.core.env_sync import get_active_nvidia_key

            key = get_active_nvidia_key([PROJECT_ROOT])
            if key:
                os.environ["NVIDIA_API_KEY"] = key
        except Exception:
            pass


# State definition for LangGraph
class AgentState(TypedDict):
    user_query: str
    intent: str
    data: list
    analysis: str
    final_report: str


class DataMateDeepAnalysisAgent:
    """NVIDIA Deep Researcher framework for DataMate (Local Implementation)"""

    _FINANCIAL_TERMS = {
        "revenue",
        "customer",
        "customers",
        "sales",
        "profit",
        "margin",
        "price",
        "pricing",
        "cost",
        "billing",
        "arpu",
        "ltv",
        "income",
    }

    _DATA_QUERY_TERMS = {
        "analyze",
        "analysis",
        "dataset",
        "data",
        "csv",
        "table",
        "record",
        "records",
        "row",
        "rows",
        "column",
        "columns",
        "churn",
        "region",
        "regions",
        "trend",
        "trends",
        "anomaly",
        "anomalies",
        "outlier",
        "outliers",
        "top",
        "highest",
        "lowest",
        "average",
        "mean",
        "median",
        "sum",
        "total",
        "count",
        "rate",
        "score",
        "scores",
        "segment",
        "segments",
        "forecast",
        "predict",
        "patient",
        "patients",
        "treatment",
        "outcome",
        "outcomes",
        "sensor",
        "defect",
        "fraud",
        "compare",
        "correlation",
        "distribution",
        "summary",
        "summarize",
        "find",
        "list",
        "show",
        "identify",
        "metric",
        "metrics",
        "performance",
        "group",
        "category",
        "status",
    }

    _NON_DATA_CHITCHAT_PATTERNS = (
        "weather",
        "joke",
        "tell me a joke",
        "who is the president",
        "what time is it",
        "good morning",
        "good night",
    )

    def __init__(self, rag: Optional[DataMateRAGIntegration] = None):
        _load_project_env()
        self.project_root = PROJECT_ROOT
        self.api_key = os.getenv("NVIDIA_API_KEY")
        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY not found in .env.txt")

        # Hook into Blueprint 1 (RAG), allowing shared instance injection
        self.rag = rag if rag is not None else DataMateRAGIntegration()

        # Initialize the LangGraph
        self.graph_builder = StateGraph(AgentState)
        print("✅ Deep Researcher Agent initialized")

    def build_analysis_workflow(self):
        """
        Create LangGraph workflow for data analysis

        Uses Deep Researcher pattern:
        1. Query understanding
        2. Data retrieval
        3. Multi-step reasoning
        4. Result synthesis
        """
        self.graph_builder = StateGraph(AgentState)

        # Add nodes
        self.graph_builder.add_node("router", self.route_query)
        self.graph_builder.add_node("data_retrieval", self.retrieve_data)
        self.graph_builder.add_node("analysis", self.analyze_data)
        self.graph_builder.add_node("synthesis", self.synthesize_results)

        # Add edges
        self.graph_builder.set_entry_point("router")
        self.graph_builder.add_edge("router", "data_retrieval")
        self.graph_builder.add_edge("data_retrieval", "analysis")
        self.graph_builder.add_edge("analysis", "synthesis")
        self.graph_builder.add_edge("synthesis", END)

        self.workflow = self.graph_builder.compile()
        return self.workflow

    def _is_dataset_relevant_query(self, query: str) -> str:
        """
        Dataset-aware query classification.
        Returns 'financial_analysis', 'dataset_analysis', or 'general_query'.
        """
        q_lower = (query or "").strip().lower()
        if not q_lower:
            return "general_query"

        tokens = set(re.findall(r"[a-z0-9_]+", q_lower))

        # 1. Check known dataset columns first
        known_cols: set = set()
        if hasattr(self.rag, "get_known_columns"):
            try:
                known_cols = {c.lower() for c in self.rag.get_known_columns()}
            except Exception:
                known_cols = set()

        has_financial_term = bool(tokens & self._FINANCIAL_TERMS) or any(
            term in q_lower for term in ("revenue", "customer")
        )
        if has_financial_term:
            return "financial_analysis"

        # Pure non-data smalltalk check (unless query explicitly mentions a known column)
        matches_known_col = bool(tokens & known_cols) or any(
            col in q_lower for col in known_cols if len(col) > 2
        )
        if not matches_known_col and any(pat in q_lower for pat in self._NON_DATA_CHITCHAT_PATTERNS):
            return "general_query"

        if matches_known_col or bool(tokens & self._DATA_QUERY_TERMS):
            return "dataset_analysis"

        # If dataset is loaded in RAG and query is a question/directive not matching chitchat, allow retrieval
        has_data = False
        if hasattr(self.rag, "has_ingested_data"):
            try:
                has_data = bool(self.rag.has_ingested_data())
            except Exception:
                has_data = False

        if has_data and len(tokens) >= 2:
            return "dataset_analysis"

        return "general_query"

    def route_query(self, state: AgentState):
        """Step 1: Understand query intent (dataset-aware)"""
        query = state.get("user_query", "")
        print(f"🚦 [Node: Router] Classifying intent for: '{query}'")

        intent = self._is_dataset_relevant_query(query)
        state["intent"] = intent
        return state

    def retrieve_data(self, state: AgentState):
        """Step 2: Fetch relevant data using RAG Blueprint for any dataset-relevant query"""
        print(f"🔍 [Node: Retrieval] Fetching data for intent: {state['intent']}")

        if state["intent"] in ("financial_analysis", "dataset_analysis"):
            results = self.rag.search(state["user_query"], top_k=3)
            state["data"] = results
        else:
            state["data"] = []

        return state
    
    def analyze_data(self, state: AgentState):
        """Step 3: Deep analysis"""
        print(f"🧠 [Node: Analysis] Running deep reasoning on retrieved data...")
        
        data = state['data']
        if not data:
            state['analysis'] = "No relevant data found to analyze."
            return state
            
        analysis = f"Found {len(data)} relevant records. Top record indicates: {data[0].get('text', '')}"
        state['analysis'] = analysis
        return state
    
    def synthesize_results(self, state: AgentState):
        """Step 4: Create final report using Nemotron 3 Ultra 550B"""
        print(f"✍️ [Node: Synthesis] Generating final executive report with Nemotron...")
        
        nemotron_report = ""
        try:
            import requests
            headers = {'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'}
            prompt = f"User asked: '{state['user_query']}'. Data retrieved: {state['analysis']}. Write a concise, 2-sentence executive summary."
            resp = requests.post(
                'https://integrate.api.nvidia.com/v1/chat/completions',
                headers=headers,
                json={
                    'model': 'nvidia/nemotron-3-ultra-550b-a55b',
                    'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': 100
                },
                timeout=15
            )
            if resp.status_code == 200:
                nemotron_report = resp.json()['choices'][0]['message']['content'].strip()
        except Exception:
            pass
            
        if not nemotron_report:
            nemotron_report = f"Analysis Summary: {state['analysis']}"

        report = (
            f"--- DEEP RESEARCH REPORT (NVIDIA NEMOTRON 3 ULTRA 550B) ---\n"
            f"Original Query: {state['user_query']}\n"
            f"Intent Detected: {state['intent']}\n"
            f"Executive Summary:\n{nemotron_report}\n"
            f"----------------------------------------------------------"
        )
        
        state['final_report'] = report
        return state
    
    def run(self, query: str):
        """Execute the graph"""
        print(f"\n🚀 Starting Deep Research workflow for query: '{query}'")
        initial_state = {
            "user_query": query,
            "intent": "",
            "data": [],
            "analysis": "",
            "final_report": ""
        }
        
        # Invoke the LangGraph workflow
        result = self.workflow.invoke(initial_state)
        return result['final_report']


if __name__ == "__main__":
    agent = DataMateDeepAnalysisAgent()
    agent.build_analysis_workflow()
    
    # Test 1: Financial Query (Should trigger RAG)
    report1 = agent.run("Who are our high revenue customers?")
    print(f"\n{report1}\n")
    
    # Test 2: General Query
    report2 = agent.run("What is the weather today?")
    print(f"\n{report2}\n")
