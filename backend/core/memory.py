"""
DataMate Core Memory Module
Provides lightweight episodic and semantic memory support for DataMate agents.
Compatible with Room 5 Memory Agents and NeMo Agent Architecture.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class SemanticMemory:
    """
    Stores learned facts, domain recommendations, and pattern heuristics.
    Persists patterns to local disk under .memory/semantic_memory.json if writable.
    """

    def __init__(self, storage_path: Optional[Path] = None):
        project_root = Path(__file__).resolve().parents[2]
        self.storage_path = storage_path or (project_root / ".memory" / "semantic_memory.json")
        self._memory: Dict[str, Any] = {
            "feature_engineering": [
                "Cap polynomial expansion at degree 2 to prevent feature explosion",
                "Fit encoders and scalers strictly on train splits to prevent leakage",
                "Bin continuous features with high skew into ordinal buckets"
            ],
            "data_cleaning": [
                "Impute median for skewed numeric columns and mode for categorical columns",
                "Strip leading and trailing whitespace from string columns"
            ],
            "patterns": {}
        }
        self._load()

    def _load(self):
        try:
            if self.storage_path.exists():
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._memory.update(data)
        except Exception as e:
            logger.debug(f"Could not load semantic memory: {e}")

    def _save(self):
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(self._memory, f, indent=2)
        except Exception as e:
            logger.debug(f"Could not save semantic memory: {e}")

    def recommend_approach(self, domain: str) -> List[str]:
        """Return recommended heuristics or past best practices for a domain."""
        return self._memory.get(domain, [f"Apply standard robust preprocessing for {domain}"])

    def learn_pattern(self, domain: str, pattern: Dict[str, Any]) -> None:
        """Record an observed successful pattern or metric."""
        if "patterns" not in self._memory:
            self._memory["patterns"] = {}
        if domain not in self._memory["patterns"]:
            self._memory["patterns"][domain] = []
        self._memory["patterns"][domain].append(pattern)
        self._save()


# Singleton instance used by legacy and core agents
semantic_memory = SemanticMemory()
