from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    # DataMate API Connection
    DATAMATE_API_URL: str = Field(
        default="http://localhost:8000",
        description="DataMate REST API endpoint"
    )
    DATAMATE_API_KEY: str | None = Field(
        default=None,
        description="Authentication token for DataMate"
    )
    
    # Nemotron 3 Ultra Connection
    NEMOTRON_API_URL: str = Field(
        default="https://api.nvidia.com/v1/nemotron",
        description="Nemotron 3 Ultra API endpoint"
    )
    NEMOTRON_API_KEY: str = Field(
        default="",
        description="NVIDIA Nemotron API key"
    )
    
    # MCP Server Config
    LOG_LEVEL: str = "INFO"
    REQUEST_TIMEOUT: float = 300.0
    MAX_CONCURRENT_TASKS: int = 5
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

settings = Settings()
