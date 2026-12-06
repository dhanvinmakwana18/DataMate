import json
import time
import uuid
import sqlite3
import hashlib
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
from pathlib import Path

# =====================================================================
# STAGE 1: TELEMETRY & STRUCTURED SCHEMA
# =====================================================================

class TaskTrace(BaseModel):
    """Standardized schema for Agent Telemetry (The Replay Buffer)"""
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str
    timestamp: float = Field(default_factory=time.time)
    input_hash: str
    output_hash: str
    tool_calls: List[str] = Field(default_factory=list)
    latency_ms: float
    token_usage: Optional[int] = 0
    user_feedback: Optional[str] = None
    ground_truth: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

class TelemetryStore:
    """Append-Only Event Store (Local SQLite mimicking Kafka/Delta Lake)"""
    def __init__(self, db_path: str = "datamate/telemetry.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS task_traces (
                    trace_id TEXT PRIMARY KEY,
                    agent_id TEXT,
                    timestamp REAL,
                    input_hash TEXT,
                    output_hash TEXT,
                    tool_calls TEXT,
                    latency_ms REAL,
                    token_usage INTEGER,
                    user_feedback TEXT,
                    ground_truth TEXT,
                    metadata TEXT
                )
            ''')
            
    def _hash_data(self, data: Any) -> str:
        """Creates a stable hash for inputs and outputs."""
        return hashlib.sha256(str(data).encode()).hexdigest()

    def log_trace(self, agent_id: str, input_data: Any, output_data: Any, 
                  latency_ms: float, metadata: dict = None) -> TaskTrace:
        """Logs a structured trace to the Event Store."""
        trace = TaskTrace(
            agent_id=agent_id,
            input_hash=self._hash_data(input_data),
            output_hash=self._hash_data(output_data),
            latency_ms=latency_ms,
            metadata=metadata or {}
        )
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT INTO task_traces 
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                trace.trace_id, trace.agent_id, trace.timestamp,
                trace.input_hash, trace.output_hash, json.dumps(trace.tool_calls),
                trace.latency_ms, trace.token_usage, trace.user_feedback,
                trace.ground_truth, json.dumps(trace.metadata)
            ))
            
        return trace

# Global Telemetry Instance
logger = TelemetryStore()
