import os
import requests
import pandas as pd
import sqlite3
from pathlib import Path
from typing import List, Optional
import kagglehub

class DataIngestionManager:
    def __init__(self):
        self.download_dir = Path("artifacts/downloads")
        self.download_dir.mkdir(parents=True, exist_ok=True)

    def fetch_kaggle(self, dataset: str) -> List[str]:
        """Fetches dataset via persistent cache first, falling back to kagglehub/Kaggle CLI only if missing."""
        from backend.core.dataset_cache import PersistentDatasetCache
        from backend.core.environment import detect_environment

        cache = PersistentDatasetCache()
        env_info = detect_environment()
        lookup = cache.resolve_or_acquire(dataset, source_hint="kaggle", env_info=env_info)
        dataset_dir = Path(lookup.local_path)

        csv_files = [str(f) for f in sorted(dataset_dir.rglob("*.csv")) if f.is_file()]
        if csv_files:
            return csv_files

        # Support tabular text datasets (e.g. NASA C-MAPSS *.txt) when no CSV exists
        txt_files = [
            str(f)
            for f in sorted(dataset_dir.rglob("*.txt"))
            if f.is_file() and f.name.lower() not in ("readme.txt", "x.txt")
        ]
        if txt_files:
            return txt_files

        # Preserve historical error expectation when a Kaggle dataset lacks tabular files
        print(f"[Ingestion] Downloading Kaggle dataset: {dataset}")
        path = kagglehub.dataset_download(dataset)
        downloaded_files = [str(file) for file in Path(path).glob("*.csv")]
        if not downloaded_files:
            raise ValueError(f"No CSV files found in Kaggle dataset {dataset} at {path}")
        return downloaded_files

    def fetch_github(self, repo_path: str) -> List[str]:
        """Fetches raw CSV from GitHub (format: username/repo/branch/path.csv or raw URL)."""
        print(f"[Ingestion] Fetching from GitHub: {repo_path}")
        if repo_path.startswith("http"):
            url = repo_path
            filename = url.split("/")[-1]
        else:
            # Assume username/repo/branch/path.csv
            parts = repo_path.split("/")
            if len(parts) >= 4:
                url = f"https://raw.githubusercontent.com/{parts[0]}/{parts[1]}/{parts[2]}/{'/'.join(parts[3:])}"
                filename = parts[-1]
            else:
                raise ValueError("GitHub path must be a raw URL or username/repo/branch/file.csv")
        
        resp = requests.get(url)
        resp.raise_for_status()
        
        local_path = self.download_dir / filename
        with open(local_path, "wb") as f:
            f.write(resp.content)
        return [str(local_path)]

    def fetch_url(self, url: str) -> List[str]:
        """Fetches raw CSV/JSON data from any arbitrary URL."""
        print(f"[Ingestion] Fetching from URL: {url}")
        resp = requests.get(url)
        resp.raise_for_status()
        
        filename = url.split("/")[-1].split("?")[0]
        if not filename.endswith('.csv') and not filename.endswith('.json'):
            filename += '.csv'
            
        local_path = self.download_dir / filename
        
        # If it's JSON, try converting to CSV
        if filename.endswith('.json') or resp.headers.get('content-type', '').startswith('application/json'):
            try:
                df = pd.DataFrame(resp.json())
                df.to_csv(local_path, index=False)
                return [str(local_path)]
            except Exception:
                pass
                
        # Otherwise save raw text
        with open(local_path, "wb") as f:
            f.write(resp.content)
        return [str(local_path)]

    def fetch_api(self, endpoint: str) -> List[str]:
        """Fetches JSON/CSV data from an API."""
        print(f"[Ingestion] Fetching from API: {endpoint}")
        resp = requests.get(endpoint)
        resp.raise_for_status()
        
        local_path = self.download_dir / "api_data.csv"
        try:
            # Try parsing as JSON first
            df = pd.DataFrame(resp.json())
        except Exception:
            # Fallback to CSV text
            from io import StringIO
            df = pd.read_csv(StringIO(resp.text))
            
        df.to_csv(local_path, index=False)
        return [str(local_path)]

    def fetch_warehouse(self, query: str) -> List[str]:
        """Mocks a data warehouse connection (SQLite for MVP)."""
        print(f"[Ingestion] Executing Warehouse Query: {query}")
        # Mocking a warehouse by connecting to a dummy local DB, 
        # or just creating one if it doesn't exist so it doesn't crash.
        db_path = self.download_dir / "warehouse_mock.db"
        
        # Insert mock data if db is empty so queries don't fail immediately
        conn = sqlite3.connect(db_path)
        try:
            pd.DataFrame({'sales': [100, 200, 300], 'region': ['North', 'South', 'East']}).to_sql('sales', conn, if_exists='replace', index=False)
            df = pd.read_sql_query(query, conn)
        except Exception as e:
            raise ValueError(f"Warehouse query failed: {str(e)}")
        finally:
            conn.close()
            
        local_path = self.download_dir / "warehouse_export.csv"
        df.to_csv(local_path, index=False)
        return [str(local_path)]

    def resolve_sources(self, source: str, dataset: str, repo: str, endpoint: str, query: str) -> List[str]:
        if source == "kaggle" and dataset:
            return self.fetch_kaggle(dataset)
        elif source == "github" and repo:
            return self.fetch_github(repo)
        elif source == "api" and endpoint:
            return self.fetch_api(endpoint)
        elif source == "warehouse" and query:
            return self.fetch_warehouse(query)
        else:
            raise ValueError(f"Invalid source configuration: {source}")

    def resolve_compare(self, compare_str: str) -> List[str]:
        """Parses a compare string like 'kaggle:titanic,local:data.csv'"""
        files = []
        sources = compare_str.split(",")
        for src in sources:
            parts = src.split(":", 1)
            if len(parts) != 2:
                continue
            s_type, val = parts[0].strip(), parts[1].strip()
            
            if s_type == "local":
                if Path(val).exists():
                    files.append(val)
                else:
                    print(f"[Warning] Local file not found: {val}")
            elif s_type == "kaggle":
                files.extend(self.fetch_kaggle(val))
            elif s_type == "github":
                files.extend(self.fetch_github(val))
            elif s_type == "api":
                files.extend(self.fetch_api(val))
            elif s_type == "warehouse":
                files.extend(self.fetch_warehouse(val))
        return files
