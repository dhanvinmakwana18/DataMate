"""
Syntera Intelligence — Model Router

Deterministic model routing policy across the ProviderFabric.
Routes requests based on capability, resources, context length, and task type.
"""
from typing import Dict, List, Optional
import time
from intelligence.contracts import (
    BaseIntelligenceProvider,
    IntelligenceRequest,
    IntelligenceResponse,
    StructuredGenerationRequest,
    StructuredGenerationResult,
    ModelProfile,
    TaskComplexity,
)
from intelligence.fabric import ProviderFabric

class ModelRouter:
    """
    Routes intelligence requests to the best available provider in the Fabric.
    """

    def __init__(self, fabric: Optional[ProviderFabric] = None, default_provider_name: Optional[str] = None, default_provider: Optional[BaseIntelligenceProvider] = None):
        if not fabric:
            fabric = ProviderFabric()
        self.fabric = fabric
        self._default_name = default_provider_name
        
        if default_provider:
            self.fabric.register(default_provider)
            self._default_name = default_provider.profile.name

    def set_default(self, provider_name: str) -> None:
        if not self.fabric.get(provider_name):
            raise ValueError(f"Provider '{provider_name}' not in fabric.")
        self._default_name = provider_name
        
    def register_provider(self, provider: BaseIntelligenceProvider) -> None:
        self.fabric.register(provider)
        if not self._default_name:
            self._default_name = provider.profile.name

    @property
    def available_providers(self) -> List[ModelProfile]:
        return [p.profile for p in self.fabric.all]

    def _estimate_vram_gb(self) -> float:
        if hasattr(self, '_cached_vram') and (time.time() - getattr(self, '_vram_cache_time', 0) < 60):
            return self._cached_vram
            
        try:
            import torch
            if torch.cuda.is_available():
                vram = torch.cuda.mem_get_info(0)[0] / (1024 ** 3)
                self._cached_vram = vram
                self._vram_cache_time = time.time()
                return vram
        except Exception:
            pass
            
        self._cached_vram = 6.0
        self._vram_cache_time = time.time()
        return 6.0

    def route(self, request: IntelligenceRequest) -> BaseIntelligenceProvider:
        # 1. Explicit provider override
        requested = request.metadata.get("provider")
        if requested:
            prov = self.fabric.get(requested)
            if prov:
                return prov

        all_providers = self.fabric.all
        if not all_providers:
            raise RuntimeError("No intelligence providers available in fabric")

        vram = self._estimate_vram_gb()

        # Estimate tokens needed (roughly 4 chars per token)
        prompt_len = len(request.prompt or "")
        estimated_tokens = prompt_len / 4

        local_providers = [p for p in all_providers if p.profile.local]
        remote_providers = [p for p in all_providers if not p.profile.local]

        # 2. If context is too large for any local model → remote
        if local_providers:
            max_local_context = max((p.profile.context_window or 4096) for p in local_providers)
            if estimated_tokens > max_local_context * 0.8:
                remote = self._pick_best_remote(remote_providers, request)
                if remote:
                    return remote

        # 3. If VRAM is too low for local models → remote
        if local_providers and vram < 2.0:
            remote = self._pick_best_remote(remote_providers, request)
            if remote:
                return remote

        # 4. For SIMPLE tasks with adequate VRAM → prefer local
        complexity = getattr(request, 'complexity', None)
        task = getattr(request, 'task', None) or ""
        if complexity == TaskComplexity.SIMPLE and local_providers and vram >= 2.0:
            return local_providers[0]

        # 5. For agentic/multimodal tasks → prefer omni/multimodal remote
        if complexity == TaskComplexity.COMPLEX or "multimodal" in task.lower():
            omni = next(
                (p for p in remote_providers if any(k in p.profile.name.lower() for k in ("omni", "multimodal", "vl"))),
                None,
            )
            if omni:
                return omni

        # 6. Default → prefer a capable Nemotron remote model
        nemotron = next(
            (p for p in remote_providers if any(k in p.profile.name.lower() for k in ("nemotron", "super", "ultra"))),
            None,
        )
        if nemotron:
            return nemotron

        # 7. Fall back to default or first available
        if self._default_name:
            return self.fabric.get(self._default_name)

        return all_providers[0]

    def _pick_best_remote(self, remote_providers: List, request: IntelligenceRequest):
        """Pick the best remote provider for a given request."""
        if not remote_providers:
            return None
        # Prefer Nemotron models, then omni/multimodal, then first available
        for keyword_group in (("nemotron", "super", "ultra"), ("omni", "multimodal", "vl")):
            match = next(
                (p for p in remote_providers if any(k in p.profile.name.lower() for k in keyword_group)),
                None,
            )
            if match:
                return match
        return remote_providers[0]

    def generate(self, request: IntelligenceRequest) -> IntelligenceResponse:
        provider = self.route(request)
        return provider.generate(request)

    def structured_generate(self, request: StructuredGenerationRequest) -> StructuredGenerationResult:
        provider = self.route(request)
        return provider.structured_generate(request)
