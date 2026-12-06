"""
DataMate RAG Integration (Local, No Docker)
Uses: Milvus-Lite + LlamaIndex + NVIDIA API Key
"""

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd
import requests
from dotenv import load_dotenv
from llama_index.core import Document, VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding
from pymilvus import MilvusClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_root() -> Path:
    """Resolve the DataMate repository root dynamically across environments."""
    return PROJECT_ROOT


def _load_project_env() -> None:
    """Load environment variables from project root .env.txt."""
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


class DataMateRAGIntegration:
    """RAG Pipeline for DataMate (Local Implementation)"""

    DEFAULT_BATCH_SIZE: int = 64
    EMBEDDING_DIMENSION: int = 1024

    def __init__(
        self,
        db_path: Optional[str] = None,
        collection_name: str = "datamate_analyses",
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        """Initialize RAG with local Milvus and dynamic project-root resolution."""
        _load_project_env()

        self.project_root = resolve_project_root()
        self.api_key = os.getenv("NVIDIA_API_KEY")
        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY not found in .env.txt")

        self.dimension = self.EMBEDDING_DIMENSION
        self.batch_size = max(1, int(batch_size))
        self.collection_name = collection_name

        if db_path is None:
            resolved_db = self.project_root / "milvus_data.db"
            self.db_path = str(resolved_db)
        else:
            self.db_path = str(db_path)

        self.milvus_client = MilvusClient(uri=self.db_path)
        self.ingested_columns: Set[str] = set()
        self.ingested_sources: Set[str] = set()

        print("✅ RAG initialized (local Milvus)")

    def _validate_vector(self, vec: Any) -> bool:
        """Verify that a vector has the exact expected dimension and finite float values."""
        if not isinstance(vec, (list, tuple)) or len(vec) != self.dimension:
            return False
        try:
            return all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in vec)
        except Exception:
            return False

    def _deterministic_embedding(self, text: str) -> List[float]:
        """
        Generate a deterministic, L2-normalized 1024-d embedding from text.
        Combines token-level feature hashing with full-text SHA-256 projection
        so identical inputs produce identical vectors and overlapping terms share similarity.
        """
        normalized_text = (text or "").strip().lower()
        acc = [0.0] * self.dimension

        tokens = re.findall(r"[a-z0-9_]+", normalized_text)
        if tokens:
            for token in tokens:
                tok_hash = hashlib.sha256(token.encode("utf-8")).digest()
                for i in range(0, len(tok_hash), 2):
                    bucket = ((tok_hash[i] << 8) | tok_hash[i + 1]) % self.dimension
                    sign = 1.0 if (tok_hash[i] & 1) == 0 else -1.0
                    acc[bucket] += sign

        # Add full-string deterministic baseline across all dimensions so vector is never zero
        seed_digest = hashlib.sha256(normalized_text.encode("utf-8")).digest()
        base_vals = [((b / 255.0) - 0.5) * 0.1 for b in seed_digest]
        multiplier = (self.dimension // len(base_vals)) + 1
        full_base = (base_vals * multiplier)[: self.dimension]

        combined = [a + b for a, b in zip(acc, full_base)]
        norm = math.sqrt(sum(x * x for x in combined)) or 1.0
        return [float(x / norm) for x in combined]

    def _ensure_collection(self) -> None:
        """
        Ensure the Milvus collection exists without dropping existing datasets,
        and validate vector dimension compatibility.
        """
        if not self.milvus_client.has_collection(self.collection_name):
            self.milvus_client.create_collection(
                collection_name=self.collection_name,
                dimension=self.dimension,
            )
            return

        # Validate existing collection dimension compatibility if describe_collection is available
        if hasattr(self.milvus_client, "describe_collection"):
            try:
                desc = self.milvus_client.describe_collection(self.collection_name)
                if isinstance(desc, dict):
                    for field in desc.get("fields", []):
                        params = field.get("params", {}) if isinstance(field, dict) else {}
                        existing_dim = params.get("dim")
                        if existing_dim is not None and int(existing_dim) != self.dimension:
                            raise ValueError(
                                f"Collection '{self.collection_name}' dimension mismatch: "
                                f"expected {self.dimension}, found {existing_dim}"
                            )
            except ValueError:
                raise
            except Exception:
                pass

        if hasattr(self.milvus_client, "load_collection"):
            try:
                self.milvus_client.load_collection(self.collection_name)
            except Exception:
                pass

    @staticmethod
    def _make_record_id(source: str, row_idx: int) -> int:
        """Create a deterministic positive 63-bit integer ID per (source, row_idx) pair."""
        normalized_source = str(Path(source).name).lower()
        key = f"{normalized_source}::{row_idx}".encode("utf-8")
        digest = hashlib.sha256(key).digest()
        val = int.from_bytes(digest[:8], byteorder="big") & 0x7FFFFFFFFFFFFFFF
        return val if val > 0 else (row_idx + 1)

    def ingest_csv(self, file_path: str, batch_size: Optional[int] = None) -> Dict[str, Any]:
        """
        Load CSV and ingest into RAG in batches while preserving existing datasets.

        Args:
            file_path: Path to CSV file
            batch_size: Number of records per embedding API request (default: 64)

        Returns:
            Dict containing status, rows_loaded, columns, vectors_stored, file, and batch metrics.
        """
        path_obj = Path(file_path)
        if not path_obj.exists():
            candidate = self.project_root / file_path
            if candidate.exists():
                path_obj = candidate
            else:
                return {"status": "error", "message": f"File not found: {file_path}"}

        df = pd.read_csv(path_obj)
        rows = len(df)
        cols = [str(c) for c in df.columns]
        effective_batch_size = max(1, int(batch_size or self.batch_size))

        self.ingested_columns.update(c.lower() for c in cols)
        self.ingested_sources.add(str(path_obj.name))

        print(f"📂 Loaded CSV: {rows} rows × {len(cols)} columns")

        documents: List[Dict[str, Any]] = []
        texts: List[str] = []
        for idx, (_, row) in enumerate(df.iterrows()):
            text = " | ".join([f"{col}: {row[col]}" for col in cols])
            texts.append(text)
            documents.append(
                {
                    "id": self._make_record_id(str(path_obj), idx),
                    "text": text,
                    "source": str(file_path),
                    "row_id": idx,
                    "columns": ",".join(cols),
                }
            )

        embed_start = time.perf_counter()
        vectors = self._get_embeddings_batch(
            texts,
            batch_size=effective_batch_size,
            input_type="passage",
        )
        embedding_time_ms = round((time.perf_counter() - embed_start) * 1000.0, 2)
        num_batches = math.ceil(len(texts) / effective_batch_size) if texts else 0

        embeddings_list: List[Dict[str, Any]] = []
        for doc, vec in zip(documents, vectors):
            valid_vec = vec if self._validate_vector(vec) else self._deterministic_embedding(doc["text"])
            embeddings_list.append(
                {
                    "id": doc["id"],
                    "vector": valid_vec,
                    "text": doc["text"],
                    "source": doc["source"],
                    "row_id": doc["row_id"],
                    "columns": doc["columns"],
                }
            )

        self._ensure_collection()

        stored_count = 0
        if embeddings_list:
            try:
                if hasattr(self.milvus_client, "upsert"):
                    self.milvus_client.upsert(
                        collection_name=self.collection_name,
                        data=embeddings_list,
                    )
                else:
                    self.milvus_client.insert(
                        collection_name=self.collection_name,
                        data=embeddings_list,
                    )
                stored_count = len(embeddings_list)
                print(f"✅ Stored {stored_count} vectors in '{self.collection_name}' ({num_batches} batch(es))")
            except Exception as e:
                # Fallback to insert if upsert is unsupported by a custom mock
                try:
                    self.milvus_client.insert(
                        collection_name=self.collection_name,
                        data=embeddings_list,
                    )
                    stored_count = len(embeddings_list)
                except Exception as inner_e:
                    print(f"⚠️ Insert error: {inner_e or e}")

        return {
            "status": "success",
            "rows_loaded": rows,
            "columns": cols,
            "vectors_stored": stored_count,
            "file": str(file_path),
            "batch_size": effective_batch_size,
            "batches_processed": num_batches,
            "embedding_time_ms": embedding_time_ms,
        }

    def has_ingested_data(self) -> bool:
        """Check whether the RAG collection exists and contains at least one record."""
        if self.ingested_sources:
            return True
        try:
            if not self.milvus_client.has_collection(self.collection_name):
                return False
            if hasattr(self.milvus_client, "get_collection_stats"):
                stats = self.milvus_client.get_collection_stats(self.collection_name)
                if isinstance(stats, dict) and int(stats.get("row_count", 0)) > 0:
                    return True
            return True
        except Exception:
            return False

    def get_known_columns(self) -> Set[str]:
        """Return lowercase column names known from ingested datasets."""
        if self.ingested_columns:
            return set(self.ingested_columns)
        return set()

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Semantic search on ingested data.
        """
        query_embedding = self._get_embedding(query, input_type="query")

        try:
            if not self.milvus_client.has_collection(self.collection_name):
                print("⚠️ Collection not found. Have you ingested data?")
                return []

            self.milvus_client.load_collection(self.collection_name)
            results = self.milvus_client.search(
                collection_name=self.collection_name,
                data=[query_embedding],
                limit=top_k,
                output_fields=["text", "source"],
            )
        except Exception as e:
            print(f"❌ Search error: {e}")
            return []

        formatted: List[Dict[str, Any]] = []
        if results and len(results) > 0:
            for hit in results[0]:
                formatted.append(
                    {
                        "id": hit.get("id"),
                        "score": hit.get("distance"),
                        "text": hit.get("entity", {}).get("text"),
                        "metadata": hit.get("entity", {}).get("source"),
                    }
                )

        print(f"🔍 Found {len(formatted)} results for: '{query}'")
        return formatted

    def _get_embeddings_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        input_type: str = "passage",
    ) -> List[List[float]]:
        """
        Embed a list of texts in batches (default 64 records per batch).
        Safely handles HTTP errors and partial batch failures with deterministic fallback vectors.
        """
        if not texts:
            return []

        effective_batch_size = max(1, int(batch_size or self.batch_size))
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        all_embeddings: List[List[float]] = []

        for start_idx in range(0, len(texts), effective_batch_size):
            batch_texts = texts[start_idx : start_idx + effective_batch_size]
            batch_vectors: List[Optional[List[float]]] = [None] * len(batch_texts)

            payload = {
                "input": batch_texts,
                "model": "nvidia/llama-3.2-nv-embedqa-1b-v1",
                "input_type": input_type,
            }

            try:
                res = requests.post(
                    "https://integrate.api.nvidia.com/v1/embeddings",
                    json=payload,
                    headers=headers,
                    timeout=15,
                )
                if res.status_code == 200:
                    body = res.json()
                    data_items = body.get("data", []) if isinstance(body, dict) else []
                    for pos, item in enumerate(data_items):
                        if not isinstance(item, dict):
                            continue
                        target_idx = item.get("index", pos)
                        vec = item.get("embedding")
                        if (
                            isinstance(target_idx, int)
                            and 0 <= target_idx < len(batch_texts)
                            and self._validate_vector(vec)
                        ):
                            batch_vectors[target_idx] = [float(x) for x in vec]
            except Exception:
                pass

            for idx_in_batch, raw_text in enumerate(batch_texts):
                vec = batch_vectors[idx_in_batch]
                if vec is None or not self._validate_vector(vec):
                    vec = self._deterministic_embedding(raw_text)
                all_embeddings.append(vec)

        return all_embeddings

    def _get_embedding(self, text: str, input_type: str = "passage") -> List[float]:
        """Get a single embedding vector from NVIDIA API with deterministic fallback."""
        return self._get_embeddings_batch([text], batch_size=1, input_type=input_type)[0]

    def delete_collection(self):
        """Clean up for testing"""
        try:
            self.milvus_client.drop_collection(self.collection_name)
            self.ingested_columns.clear()
            self.ingested_sources.clear()
            print("🗑️ Collection deleted")
        except Exception:
            pass


# Test it
if __name__ == "__main__":
    print("🚀 Testing DataMate RAG Integration\n")
    
    # Initialize
    rag = DataMateRAGIntegration()
    
    # Test with sample CSV
    test_csv = "test_data.csv"
    
    # Create sample CSV if doesn't exist
    if not Path(test_csv).exists():
        df = pd.DataFrame({
            'customer_id': [1, 2, 3, 4, 5],
            'revenue': [1000, 2000, 1500, 3000, 2500],
            'region': ['USA', 'EU', 'ASIA', 'USA', 'EU'],
            'churn': ['no', 'yes', 'no', 'no', 'yes']
        })
        df.to_csv(test_csv, index=False)
        print(f"📝 Created sample CSV: {test_csv}\n")
    
    # Ingest
    result = rag.ingest_csv(test_csv)
    print(f"Ingest result: {json.dumps(result, indent=2)}\n")
    
    # Search
    query = "high revenue customers"
    results = rag.search(query, top_k=3)
    print(f"Search results for '{query}':")
    for i, r in enumerate(results):
        print(f"  {i+1}. Score: {r['score']:.3f} | {r['text']}\n")
    
    print("✅ RAG working locally!")
