import sqlite3
import json
import logging
from typing import List, Dict, Any
from pathlib import Path

# =====================================================================
# STAGE 3: CURATION & MINING (The "Knowledge Extractor")
# =====================================================================

class TraceMiner:
    """Mines the Append-Only Event Store for successful behaviors and failures."""
    
    def __init__(self, db_path: str = "datamate/telemetry.db"):
        self.db_path = Path(db_path)
        self.logger = logging.getLogger("TraceMiner")

    def fetch_successful_traces(self, agent_id: str = None) -> List[Dict[str, Any]]:
        """
        Retrieves traces that resulted in high accuracy or positive user feedback.
        These become 'Few-Shot Examples' for future runs.
        """
        if not self.db_path.exists():
            return []
            
        query = '''
            SELECT * FROM task_traces 
            WHERE user_feedback = 'positive' OR ground_truth LIKE '%success%'
        '''
        if agent_id:
            query += f" AND agent_id = '{agent_id}'"
            
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(query).fetchall()
                return [dict(row) for row in rows]
        except Exception as e:
            self.logger.error(f"Failed to mine traces: {e}")
            return []

class PatternCurator:
    """Synthesizes raw traces into abstract 'Rules' or 'Patterns'."""
    
    def __init__(self):
        self.miner = TraceMiner()
        self.learned_patterns_db = Path("datamate/learned_patterns.json")
        if not self.learned_patterns_db.exists():
            with open(self.learned_patterns_db, "w") as f:
                json.dump({"patterns": []}, f)

    def extract_and_store_patterns(self):
        """
        In production, this passes successful traces to the LLM (Nemotron) 
        to ask: "What did we learn here?" and saves the generalized rule.
        """
        successful_runs = self.miner.fetch_successful_traces()
        if not successful_runs:
            return "No new successful traces to mine."
            
        new_patterns = []
        for run in successful_runs:
            # Example heuristic pattern extraction
            metadata = json.loads(run.get("metadata", "{}"))
            if "best_model" in metadata:
                pattern = {
                    "domain": metadata.get("dataset_domain", "general"),
                    "rule": f"Use {metadata['best_model']} as baseline.",
                    "confidence": 0.85,
                    "source_trace": run["trace_id"]
                }
                new_patterns.append(pattern)
                
        # Save to semantic memory
        with open(self.learned_patterns_db, "r+") as f:
            data = json.load(f)
            data["patterns"].extend(new_patterns)
            f.seek(0)
            json.dump(data, f, indent=4)
            
        return f"Curated {len(new_patterns)} new knowledge patterns."
