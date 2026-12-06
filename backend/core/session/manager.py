import sqlite3
import json
import uuid
import time
from typing import Dict, List, Any, Optional
from pathlib import Path

class SessionManager:
    """Manages persistent interactive analytical sessions."""
    
    def __init__(self, db_path: Optional[str] = None):
        if not db_path:
            project_root = Path(__file__).resolve().parent.parent.parent.parent
            db_path = project_root / "syntera_sessions.db"
        self.db_path = str(db_path)
        self._init_db()
        self.active_session_id = None
        
    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at REAL,
                    last_activity REAL,
                    active_dataset_id TEXT,
                    status TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    role TEXT,
                    content TEXT,
                    timestamp REAL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analysis_results (
                    result_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    dataset_id TEXT,
                    question TEXT,
                    objective TEXT,
                    filters TEXT,
                    columns TEXT,
                    analysis_type TEXT,
                    timestamp REAL,
                    status TEXT,
                    structured_metadata TEXT
                )
            """)
            conn.commit()

    def start_session(self) -> str:
        session_id = str(uuid.uuid4())
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, created_at, last_activity, status) VALUES (?, ?, ?, ?)",
                (session_id, now, now, "active")
            )
            conn.commit()
        self.active_session_id = session_id
        return session_id
        
    def resume_session(self, session_id: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT session_id FROM sessions WHERE session_id = ?", (session_id,))
            if cursor.fetchone():
                self.active_session_id = session_id
                self._update_activity()
                return True
        return False
        
    def _update_activity(self):
        if self.active_session_id:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("UPDATE sessions SET last_activity = ? WHERE session_id = ?", (time.time(), self.active_session_id))
                conn.commit()

    def set_active_dataset(self, dataset_id: str):
        if not self.active_session_id:
            raise ValueError("No active session")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("UPDATE sessions SET active_dataset_id = ? WHERE session_id = ?", (dataset_id, self.active_session_id))
            conn.commit()
        self._update_activity()
        
    def get_active_dataset(self) -> Optional[str]:
        if not self.active_session_id:
            return None
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT active_dataset_id FROM sessions WHERE session_id = ?", (self.active_session_id,))
            row = cursor.fetchone()
            return row[0] if row else None

    def add_message(self, role: str, content: str):
        if not self.active_session_id:
            raise ValueError("No active session")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO conversation_history (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                (self.active_session_id, role, content, time.time())
            )
            conn.commit()
        self._update_activity()
        
    def get_history(self) -> List[Dict[str, str]]:
        if not self.active_session_id:
            return []
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT role, content FROM conversation_history WHERE session_id = ? ORDER BY timestamp ASC", (self.active_session_id,))
            return [{"role": row[0], "content": row[1]} for row in cursor.fetchall()]

    def record_analysis(self, dataset_id: str, question: str, objective: str, filters: dict, columns: list, analysis_type: str, status: str, structured_metadata: dict) -> str:
        if not self.active_session_id:
            raise ValueError("No active session")
        result_id = str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO analysis_results (result_id, session_id, dataset_id, question, objective, filters, columns, analysis_type, timestamp, status, structured_metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (result_id, self.active_session_id, dataset_id, question, objective, json.dumps(filters), json.dumps(columns), analysis_type, time.time(), status, json.dumps(structured_metadata))
            )
            conn.commit()
        self._update_activity()
        return result_id

    def get_recent_analyses(self, limit: int = 5) -> List[Dict[str, Any]]:
        if not self.active_session_id:
            return []
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT result_id, question, objective, filters, structured_metadata FROM analysis_results WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?", 
                (self.active_session_id, limit)
            )
            results = []
            for row in cursor.fetchall():
                results.append({
                    "result_id": row[0],
                    "question": row[1],
                    "objective": row[2],
                    "filters": json.loads(row[3]) if row[3] else {},
                    "structured_metadata": json.loads(row[4]) if row[4] else {}
                })
            return results
