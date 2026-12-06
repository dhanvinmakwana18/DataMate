import os
import hashlib
import uuid
from typing import Dict, Optional, Tuple
import pandas as pd
from pathlib import Path

class DatasetRegistry:
    """Manages loaded datasets in memory for interactive sessions."""
    
    def __init__(self):
        # Maps dataset_id -> {"df": pd.DataFrame, "path": str, "schema": dict, "fingerprint": str}
        self.datasets: Dict[str, Dict] = {}
        # Maps fingerprint -> dataset_id
        self._fingerprint_map: Dict[str, str] = {}
        
    def _compute_fingerprint(self, file_path: str) -> str:
        """Computes a basic fingerprint based on path and modified time to detect changes."""
        path_obj = Path(file_path).resolve()
        if not path_obj.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
            
        mtime = path_obj.stat().st_mtime
        size = path_obj.stat().st_size
        return hashlib.md5(f"{path_obj}-{mtime}-{size}".encode()).hexdigest()

    def register_dataset(self, file_path: str) -> Tuple[str, pd.DataFrame]:
        """Loads and registers a dataset, avoiding reloading if unchanged."""
        fingerprint = self._compute_fingerprint(file_path)
        
        # Check if already loaded
        if fingerprint in self._fingerprint_map:
            dataset_id = self._fingerprint_map[fingerprint]
            if dataset_id in self.datasets:
                return dataset_id, self.datasets[dataset_id]["df"]
                
        # Load it
        df = pd.read_csv(file_path)
        
        dataset_id = str(uuid.uuid4())
        self.datasets[dataset_id] = {
            "df": df,
            "path": str(Path(file_path).resolve()),
            "schema": df.dtypes.astype(str).to_dict(),
            "fingerprint": fingerprint,
            "rows": len(df),
            "cols": len(df.columns)
        }
        self._fingerprint_map[fingerprint] = dataset_id
        return dataset_id, df

    def register_derived_dataset(self, df: pd.DataFrame, parent_id: str, description: str) -> str:
        """Registers a filtered/subset dataframe in memory, returning a new dataset ID."""
        dataset_id = str(uuid.uuid4())
        
        # A derived dataset doesn't have a file path, so fingerprint is just based on parent + a random uuid for now
        # since it's transient and tied to this session process.
        fingerprint = f"derived_{parent_id}_{dataset_id}"
        
        self.datasets[dataset_id] = {
            "df": df,
            "path": f"derived from {parent_id}",
            "schema": df.dtypes.astype(str).to_dict(),
            "fingerprint": fingerprint,
            "rows": len(df),
            "cols": len(df.columns),
            "description": description,
            "is_derived": True
        }
        self._fingerprint_map[fingerprint] = dataset_id
        return dataset_id

    def get_dataset(self, dataset_id: str) -> Optional[pd.DataFrame]:
        """Returns the in-memory dataframe if valid and unchanged."""
        if dataset_id not in self.datasets:
            return None
            
        info = self.datasets[dataset_id]
        try:
            current_fingerprint = self._compute_fingerprint(info["path"])
            if current_fingerprint != info["fingerprint"]:
                # Source file changed! Invalidate and reload.
                print(f"[DatasetRegistry] File {info['path']} was modified. Reloading...")
                new_id, new_df = self.register_dataset(info["path"])
                # We could replace the old id entirely, but let's just return the new one conceptually.
                # Actually, to keep references valid, let's update in place:
                self.datasets[dataset_id]["df"] = new_df
                self.datasets[dataset_id]["fingerprint"] = current_fingerprint
                self.datasets[dataset_id]["schema"] = new_df.dtypes.astype(str).to_dict()
                self._fingerprint_map[current_fingerprint] = dataset_id
                return new_df
        except FileNotFoundError:
            print(f"[DatasetRegistry] Error: Source file {info['path']} is missing.")
            return None
            
        return info["df"]

    def get_metadata(self, dataset_id: str) -> Optional[Dict]:
        if dataset_id not in self.datasets:
            return None
        info = self.datasets[dataset_id]
        return {
            "path": info["path"],
            "rows": info["rows"],
            "cols": info["cols"],
            "schema": info["schema"],
            "fingerprint": info["fingerprint"]
        }
