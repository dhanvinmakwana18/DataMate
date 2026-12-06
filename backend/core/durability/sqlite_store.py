import sqlite3
from datetime import datetime
import json
from typing import Optional

from .contracts import Checkpoint, DurableStore, FailureRecord

class DurabilityStore:
    def __init__(self, db_path="syntera_state.db"):
        # Use check_same_thread=False for easy testing
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()
    
    def _init_schema(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS workflow_checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_id TEXT,
                phase TEXT,
                state TEXT,
                status TEXT DEFAULT 'RUNNING',
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS agent_states (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT,
                code TEXT,
                metrics TEXT,
                iteration INTEGER,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analysis_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_hash TEXT,
                results TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        self.conn.commit()
    
    def save_checkpoint(self, workflow_id, phase, agent_states):
        cursor = self.conn.cursor()
        state_json = json.dumps(agent_states)
        cursor.execute(
            'INSERT INTO workflow_checkpoints (workflow_id, phase, state) VALUES (?, ?, ?)',
            (workflow_id, phase, state_json)
        )
        self.conn.commit()
    
    def load_checkpoint(self, workflow_id):
        cursor = self.conn.cursor()
        cursor.execute(
            'SELECT phase, state, status FROM workflow_checkpoints WHERE workflow_id = ? ORDER BY timestamp DESC, id DESC LIMIT 1',
            (workflow_id,)
        )
        row = cursor.fetchone()
        if row:
            phase, state_json, status = row
            return {
                "phase": phase,
                "agent_states": json.loads(state_json),
                "status": status
            }
        return None
    
    def pause_workflow(self, workflow_id):
        cursor = self.conn.cursor()
        cursor.execute(
            "UPDATE workflow_checkpoints SET status = 'PAUSED' WHERE workflow_id = ? AND id = (SELECT id FROM workflow_checkpoints WHERE workflow_id = ? ORDER BY timestamp DESC, id DESC LIMIT 1)",
            (workflow_id, workflow_id)
        )
        self.conn.commit()
    
    def resume_workflow(self, workflow_id):
        cursor = self.conn.cursor()
        cursor.execute(
            "UPDATE workflow_checkpoints SET status = 'RUNNING' WHERE workflow_id = ? AND id = (SELECT id FROM workflow_checkpoints WHERE workflow_id = ? ORDER BY timestamp DESC, id DESC LIMIT 1)",
            (workflow_id, workflow_id)
        )
        self.conn.commit()
        return self.load_checkpoint(workflow_id)
    
    def cleanup_old_checkpoints(self, days=7):
        cursor = self.conn.cursor()
        cursor.execute(
            "DELETE FROM workflow_checkpoints WHERE timestamp < datetime('now', ?)",
            (f'-{days} days',)
        )
        self.conn.commit()


class SqliteStore(DurableStore):
    """Durable checkpoint and failure store implementing the DurableStore contract."""

    def __init__(self, db_path: str = ":memory:"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        cursor = self.conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS durable_checkpoints (
                workflow_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS durable_failures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_id TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self.conn.commit()

    def save_checkpoint(self, checkpoint: Checkpoint) -> None:
        payload = checkpoint.model_dump_json() if hasattr(checkpoint, "model_dump_json") else checkpoint.json()
        cursor = self.conn.cursor()
        cursor.execute(
            """
            INSERT INTO durable_checkpoints (workflow_id, payload, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(workflow_id) DO UPDATE SET
                payload = excluded.payload,
                updated_at = CURRENT_TIMESTAMP
            """,
            (checkpoint.workflow_id, payload),
        )
        self.conn.commit()

    def get_checkpoint(self, workflow_id: str) -> Optional[Checkpoint]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT payload FROM durable_checkpoints WHERE workflow_id = ?",
            (workflow_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        data = json.loads(row[0])
        return Checkpoint(**data)

    def log_failure(self, workflow_id: str, failure: FailureRecord) -> None:
        payload = failure.model_dump_json() if hasattr(failure, "model_dump_json") else failure.json()
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO durable_failures (workflow_id, payload) VALUES (?, ?)",
            (workflow_id, payload),
        )
        self.conn.commit()
