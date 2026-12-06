import pytest
import sys
import os
from unittest.mock import Mock, patch

# Ensure the backend directory is in the python path for absolute imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from intelligence.factory import IntelligenceFactory
from core.config import Settings
from core.registry import ComponentRegistry

def test_factory_creates_intelligence_with_nvidia():
    """Factory creates IntelligenceCore with NVIDIA provider"""
    settings = Settings(
        LLM_PROVIDER="nvidia",
        NVIDIA_API_KEY="test-key"
    )
    registry = ComponentRegistry()
    
    with patch('providers.nvidia_provider.NVIDIAProvider') as mock_nvidia:
        mock_provider = Mock()
        mock_provider.profile.name = "test-model"
        mock_nvidia.return_value = mock_provider
        
        factory = IntelligenceFactory(settings, registry)
        intelligence = factory.create()
        
        assert intelligence is not None
        assert mock_provider in intelligence.router.fabric._providers.values()

def test_factory_registers_multiple_providers():
    """Factory registers all enabled providers"""
    settings = Settings(
        LLM_PROVIDER="nvidia",
        NVIDIA_API_KEY="test-key",
        OLLAMA_ENABLED=True,
        HUGGINGFACE_ENABLED=True,
    )
    registry = ComponentRegistry()
    
    with patch('providers.nvidia_provider.NVIDIAProvider') as mock_nvidia, \
         patch('providers.ollama_provider.OllamaProvider') as mock_ollama, \
         patch('providers.hf_provider.HuggingFaceProvider') as mock_hf:
        
        mock_provider_n = Mock()
        mock_provider_n.profile.name = "nvidia-test"
        mock_nvidia.return_value = mock_provider_n
        
        mock_provider_o = Mock()
        mock_provider_o.profile.name = "ollama-test"
        mock_ollama.return_value = mock_provider_o
        
        mock_provider_h = Mock()
        mock_provider_h.profile.name = "hf-test"
        mock_hf.return_value = mock_provider_h

        factory = IntelligenceFactory(settings, registry)
        intelligence = factory.create()
        
        providers_list = list(intelligence.router.fabric._providers.values())
        assert mock_provider_n in providers_list
        assert mock_provider_o in providers_list
        assert mock_provider_h in providers_list

def test_factory_fails_without_primary_provider():
    """Factory raises error if primary provider fails (and no other available)"""
    settings = Settings(
        LLM_PROVIDER="nvidia",
        NVIDIA_API_KEY=None,  # Missing API key
        OLLAMA_ENABLED=False,
        HUGGINGFACE_ENABLED=False,
        LOCAL_MODEL_ENABLED=False
    )
    registry = ComponentRegistry()
    
    factory = IntelligenceFactory(settings, registry)
    
    with pytest.raises(RuntimeError, match="No LLM providers registered"):
        factory.create()

def test_factory_with_mock_providers():
    """Can test factory with mock providers"""
    settings = Settings(LLM_PROVIDER="nvidia", NVIDIA_API_KEY="test-key")
    registry = ComponentRegistry()
    
    with patch('providers.nvidia_provider.NVIDIAProvider') as mock_nvidia:
        mock_provider = Mock()
        mock_provider.validate = Mock(return_value=None)
        mock_provider.model_name = "test-model"
        mock_nvidia.return_value = mock_provider
        
        factory = IntelligenceFactory(settings, registry)
        intelligence = factory.create()
        
        assert intelligence is not None
        mock_nvidia.assert_called()
        mock_provider.validate.assert_called()
