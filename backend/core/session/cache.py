import time
import hashlib
from typing import Dict, Any

class ComputationCache:
    """Caches deterministic analytical results to avoid recalculating."""
    
    def __init__(self):
        # Key: (fingerprint, operation, args_hash) -> Result Dict
        self.cache: Dict[str, Any] = {}
        
    def _hash_args(self, *args, **kwargs) -> str:
        # Simple string representation hash for deterministic args
        return hashlib.md5(f"{args}-{kwargs}".encode()).hexdigest()
        
    def get(self, fingerprint: str, operation: str, *args, **kwargs) -> Any:
        h = self._hash_args(*args, **kwargs)
        key = f"{fingerprint}_{operation}_{h}"
        return self.cache.get(key)
        
    def put(self, fingerprint: str, operation: str, result: Any, *args, **kwargs):
        h = self._hash_args(*args, **kwargs)
        key = f"{fingerprint}_{operation}_{h}"
        self.cache[key] = result
        
    def invalidate_dataset(self, fingerprint: str):
        keys_to_delete = [k for k in self.cache.keys() if k.startswith(f"{fingerprint}_")]
        for k in keys_to_delete:
            del self.cache[k]
