from typing import Optional
from core.registry import ComponentRegistry
from core.config import Settings
from intelligence.core import IntelligenceCore
from intelligence.fabric import ProviderFabric
from intelligence.router import ModelRouter
from intelligence.contracts import ModelCapability
import structlog

log = structlog.get_logger()

class IntelligenceFactory:
    """Factory for creating IntelligenceCore instances.
    
    Encapsulates all provider logic, configuration, and error handling.
    Configuration-driven, not container-driven.
    """
    
    def __init__(self, settings: Settings, registry: ComponentRegistry):
        self.settings = settings
        self.registry = registry
    
    def create(self) -> IntelligenceCore:
        """Create IntelligenceCore using strictly configured providers (no fallback)."""
        log.info("creating_intelligence_core", provider=self.settings.LLM_PROVIDER)
        
        fabric = ProviderFabric()
        self._register_providers(fabric)
        
        if not fabric.all:
            raise RuntimeError("No LLM providers registered. Check configuration.")
        
        router = ModelRouter(fabric=fabric)
        return IntelligenceCore(router=router)

    def _register_providers(self, fabric: ProviderFabric) -> None:
        """Strictly register the requested provider."""
        provider_name = self.settings.LLM_PROVIDER
        
        if provider_name == "nvidia":
            self._register_nvidia_providers(fabric)
        elif provider_name == "ollama":
            self._register_ollama_provider(fabric)
        elif provider_name == "huggingface":
            self._register_huggingface_provider(fabric)
        elif provider_name == "local":
            self._register_local_provider(fabric)
        elif provider_name == "openai-compatible":
            self._register_openai_compatible_provider(fabric)
        else:
            raise ValueError(f"Unknown LLM_PROVIDER: {provider_name}")
    
    def _register_nvidia_providers(self, fabric: ProviderFabric) -> None:
        """Register NVIDIA Nemotron providers with error handling."""
        from providers.nvidia_provider import NVIDIAProvider
        
        if not self.settings.NVIDIA_API_KEY:
            log.warning("nvidia_api_key_missing")
            raise ValueError("NVIDIA_API_KEY is missing")
        
        try:
            for model in self.settings.NVIDIA_MODELS:
                provider = NVIDIAProvider(
                    model_name=model,
                    api_key=self.settings.NVIDIA_API_KEY,
                    base_url=self.settings.NVIDIA_API_URL,
                    capabilities=[ModelCapability.TEXT_GENERATION, ModelCapability.STRUCTURED_OUTPUT]
                )
                
                fabric.register(provider)
                
            log.info("nvidia_provider_registered", models=len(self.settings.NVIDIA_MODELS))
            
        except Exception as e:
            raise
    
    def _register_ollama_provider(self, fabric: ProviderFabric) -> None:
        """Register Ollama local provider."""
        from providers.ollama_provider import OllamaProvider
        
        try:
            for model in self.settings.OLLAMA_MODELS:
                provider = OllamaProvider(
                    model=model,
                    base_url=self.settings.OLLAMA_BASE_URL,
                )
                
                fabric.register(provider)
                
            log.info("ollama_provider_registered", models=len(self.settings.OLLAMA_MODELS))
            
        except Exception as e:
            raise
    
    def _register_huggingface_provider(self, fabric: ProviderFabric) -> None:
        """Register HuggingFace provider."""
        from providers.hf_provider import HuggingFaceProvider
        
        try:
            for model in self.settings.HUGGINGFACE_MODELS:
                provider = HuggingFaceProvider(
                    model_name=model,
                )
                
                fabric.register(provider)
                
            log.info("huggingface_provider_registered", models=len(self.settings.HUGGINGFACE_MODELS))
            
        except Exception as e:
            raise
    
    def _register_local_provider(self, fabric: ProviderFabric) -> None:
        """Register local model provider (fallback)."""
        try:
            from providers.local_provider import LocalProvider
            provider = LocalProvider(
                model_path=self.settings.LOCAL_MODEL_PATH,
                device=self.settings.LOCAL_MODEL_DEVICE,
            )
            
            fabric.register(provider)
            log.info("local_provider_registered", model_path=self.settings.LOCAL_MODEL_PATH)
        except ImportError:
            raise RuntimeError(f"LocalProvider module not found for model path {self.settings.LOCAL_MODEL_PATH}")
        except Exception as e:
            raise

    def _register_openai_compatible_provider(self, fabric: ProviderFabric) -> None:
        """Register any OpenAI-compatible provider (Moonshot/Kimi, OpenRouter, Together, etc.)."""
        from providers.openai_compatible_provider import OpenAICompatibleProvider

        if not self.settings.OPENAI_COMPATIBLE_API_KEY:
            log.warning("openai_compatible_api_key_missing")
            raise ValueError("OPENAI_COMPATIBLE_API_KEY is missing")

        try:
            provider = OpenAICompatibleProvider(
                model_name=self.settings.OPENAI_COMPATIBLE_MODEL,
                api_key=self.settings.OPENAI_COMPATIBLE_API_KEY,
                base_url=self.settings.OPENAI_COMPATIBLE_BASE_URL,
                capabilities=[
                    ModelCapability.TEXT_GENERATION,
                    ModelCapability.STRUCTURED_OUTPUT,
                    ModelCapability.REASONING,
                ],
            )

            fabric.register(provider)
            log.info(
                "openai_compatible_provider_registered",
                model=self.settings.OPENAI_COMPATIBLE_MODEL,
                base_url=self.settings.OPENAI_COMPATIBLE_BASE_URL,
            )
        except Exception as e:
            raise
