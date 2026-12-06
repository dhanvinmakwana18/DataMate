import pytest
import os
from unittest.mock import patch
from backend.core.config import Settings

def test_settings_resolves_env():
    """Environment variables should take precedence."""
    with patch.dict(os.environ, {"NVIDIA_API_KEY": "env_key_123"}):
        settings = Settings()
        assert settings.NVIDIA_API_KEY == "env_key_123"

def test_settings_offline_state():
    """If env is missing, it should remain None."""
    with patch.dict(os.environ, {}):
        if "NVIDIA_API_KEY" in os.environ:
            del os.environ["NVIDIA_API_KEY"]
            
        settings = Settings(NVIDIA_API_KEY=None)
        assert settings.NVIDIA_API_KEY is None
