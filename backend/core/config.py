import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

try:
    from backend.core.env_sync import sync_env_files_silently
    sync_env_files_silently()
except Exception:
    try:
        from core.env_sync import sync_env_files_silently
        sync_env_files_silently()
    except Exception:
        pass


class Settings(BaseSettings):
    PROJECT_NAME: str = "Syntera"
    API_V1_STR: str = "/api/v1"
    
    TESTING: bool = os.getenv("TESTING", "False").lower() in ("true", "1", "yes", "t")
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR: str = os.path.join(os.path.dirname(BASE_DIR), "test_data" if TESTING else "data")
    QDRANT_STORAGE_PATH: str = ":memory:" if TESTING else os.path.join(DATA_DIR, "qdrant")
    SQLITE_DB_PATH: str = os.path.join(DATA_DIR, "sqlite", "nexus.db")
    DOCUMENTS_DIR: str = os.path.join(DATA_DIR, "documents")
    
    # Primary provider selection
    LLM_PROVIDER: str = "nvidia"  # Options: nvidia, ollama, huggingface, local
    
    # NVIDIA settings
    NVIDIA_API_KEY: Optional[str] = None
    NVIDIA_API_URL: str = "https://integrate.api.nvidia.com/v1"
    NVIDIA_MODELS: list[str] = [
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "nvidia/nemotron-3.5-bolt-e4b",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "nvidia/nemotron-3-ultra-550b-a55b",
    ]
    
    # Ollama settings
    OLLAMA_ENABLED: bool = False
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODELS: list[str] = ["mistral", "neural-chat"]
    
    # HuggingFace settings
    HUGGINGFACE_ENABLED: bool = False
    HUGGINGFACE_API_KEY: Optional[str] = None
    HUGGINGFACE_MODELS: list[str] = ["meta-llama/Llama-2-7b"]

    # OpenAI-compatible provider (Moonshot/Kimi, OpenRouter, Together, etc.)
    OPENAI_COMPATIBLE_ENABLED: bool = False
    OPENAI_COMPATIBLE_API_KEY: Optional[str] = None
    OPENAI_COMPATIBLE_BASE_URL: str = "https://api.moonshot.ai/v1"
    OPENAI_COMPATIBLE_MODEL: str = "moonshot-v1-8k"

    # Local model settings
    LOCAL_MODEL_ENABLED: bool = False
    LOCAL_MODEL_PATH: str = "/models/local_model"
    LOCAL_MODEL_DEVICE: str = "cuda"  # or "cpu"

    # Retrieval configuration
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    QDRANT_COLLECTION_NAME: str = "nexus_knowledge"
    MAX_UPLOAD_SIZE_MB: int = 50
    
    # RAG Tuning Parameters (Configurable)
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    RETRIEVAL_K: int = 5
    DENSE_WEIGHT: float = 1.0
    SPARSE_WEIGHT: float = 1.0
    
    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env.txt"),
        extra="ignore",
    )


settings = Settings()

# Ensure directories exist
if settings.QDRANT_STORAGE_PATH != ":memory:":
    os.makedirs(settings.QDRANT_STORAGE_PATH, exist_ok=True)
os.makedirs(os.path.dirname(settings.SQLITE_DB_PATH), exist_ok=True)
os.makedirs(os.path.dirname(settings.DOCUMENTS_DIR) if not os.path.isdir(settings.DOCUMENTS_DIR) else settings.DOCUMENTS_DIR, exist_ok=True)
os.makedirs(settings.DOCUMENTS_DIR, exist_ok=True)
