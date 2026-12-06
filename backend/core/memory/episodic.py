import hashlib
import json
from typing import Dict, Any, List

class EpisodicMemory:
    def __init__(self):
        self.episodes = []
        
    def _hash_input(self, input_data: Any) -> str:
        s = json.dumps(input_data, sort_keys=True, default=str)
        return hashlib.md5(s.encode('utf-8')).hexdigest()

    def record_episode(self, workflow_id: str, input_data: Any, output: Any, metrics: Dict[str, Any]):
        episode = {
            "workflow_id": workflow_id,
            "input_hash": self._hash_input(input_data),
            "input_data": input_data,
            "output": output,
            "metrics": metrics
        }
        self.episodes.append(episode)
        
    def recall_similar(self, current_input: Any, top_k: int = 3) -> List[Dict[str, Any]]:
        target_hash = self._hash_input(current_input)
        matches = [e for e in self.episodes if e["input_hash"] == target_hash]
        return matches[:top_k]
        
    def get_success_patterns(self) -> List[Dict[str, Any]]:
        return self.episodes
