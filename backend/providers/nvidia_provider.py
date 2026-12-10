import os
import time
import json
from typing import Any, Dict, Optional, List, Set
from dotenv import load_dotenv
from openai import OpenAI

try:
    from core.env_sync import _clean_secret_value
except Exception:
    def _clean_secret_value(raw_val: str) -> str:
        return raw_val.strip()

from intelligence.contracts import (
    BaseIntelligenceProvider,
    IntelligenceRequest,
    IntelligenceResponse,
    StructuredGenerationRequest,
    StructuredGenerationResult,
    ModelProfile,
    ModelCapability
)
from core.contracts import BaseEmbeddingProvider, BaseReranker
from core.domain import Query, RetrievalResult

load_dotenv()

_CURATED_2026_NIM_MODELS = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3.5-bolt-e4b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "mistralai/mistral-large-4-1t-a52b",
    "stepfun-ai/step-5-preview",
]

_NON_CHAT_KEYWORDS = (
    "embed",
    "rerank",
    "reward",
    "guard",
    "shield",
    "safety",
    "moderation",
    "parse",
    "ocr",
    "deplot",
    "cached",
    "cosmos",
    "stable-diffusion",
    "sdxl",
    "flux",
    "edify",
    "parakeet",
    "canary",
    "whisper",
    "riva",
    "tts",
    "asr",
    "nvclip",
    "clip",
    "dino",
    "vila",
    "neva",
    "fuyu",
    "paligemma",
    "bge-",
    "e5-",
    "arctic-embed",
    "streampetr",
    "vista",
    "alphafold",
    "esm2",
    "molmim",
    "diffdock",
    "genmol",
)

_WORKING_MODEL_CACHE: Optional[str] = None
_DISCOVERED_MODELS_CACHE: Optional[List[str]] = None
_DEAD_MODELS: Set[str] = {
    "meta/llama-3.1-8b-instruct",
    "meta/llama-3.1-70b-instruct",
    "meta/llama-3.1-405b-instruct",
    "meta/llama-3.3-70b-instruct",
    "nvidia/llama-3.3-nemotron-super-49b-v1.5",
    "nvidia/llama-3.3-nemotron-super-49b-v1",
    "nvidia/llama-3.1-nemotron-nano-8b-v1",
    "nvidia/llama-3.1-nemotron-nano-4b-v1.1",
    "nvidia/nemotron-mini-4b-instruct",
    "nvidia/nemotron-3-8b-instruct",
}


def _score_chat_model(model_id: str) -> int:
    m = model_id.lower()
    if any(lang in m for lang in ("hindi", "japanese", "taiwan", "thai")):
        return 10
    if m.startswith("nvidia/") and "nemotron" in m:
        if "3.5-super" in m or "super" in m or "ultra" in m:
            return 100
        if "nano" in m or "instruct" in m:
            return 95
        return 85
    if m.startswith("nvidia/") and ("instruct" in m or "chat" in m):
        return 80
    if m.startswith("meta/llama-4") or m.startswith("meta/llama-3.3"):
        return 78
    if any(m.startswith(p) for p in ("deepseek-ai/", "qwen/", "mistralai/", "google/", "microsoft/")):
        if "instruct" in m or "it" in m or "chat" in m or "r1" in m or "phi-4" in m:
            return 70
    if "instruct" in m or "chat" in m:
        return 50
    return 20


def _discover_live_nim_models(client: OpenAI) -> List[str]:
    global _DISCOVERED_MODELS_CACHE
    if _DISCOVERED_MODELS_CACHE is not None:
        return [m for m in _DISCOVERED_MODELS_CACHE if m not in _DEAD_MODELS]

    discovered: List[str] = []
    try:
        resp = client.models.list()
        raw_ids = [getattr(item, "id", "") for item in getattr(resp, "data", [])]
        for mid in raw_ids:
            if not mid or mid in _DEAD_MODELS:
                continue
            m_lower = mid.lower()
            if any(kw in m_lower for kw in _NON_CHAT_KEYWORDS):
                continue
            discovered.append(mid)
        discovered.sort(key=_score_chat_model, reverse=True)
    except Exception:
        pass

    for fallback in _CURATED_2026_NIM_MODELS:
        if fallback not in discovered and fallback not in _DEAD_MODELS:
            discovered.append(fallback)

    if discovered:
        _DISCOVERED_MODELS_CACHE = discovered
    return [m for m in (discovered or _CURATED_2026_NIM_MODELS) if m not in _DEAD_MODELS]


def _get_candidate_keys(explicit_key: Optional[str] = None) -> List[str]:
    keys: List[str] = []
    env_k = os.environ.get("NVIDIA_API_KEY", "").strip()
    if explicit_key:
        cleaned = _clean_secret_value(explicit_key)
        if cleaned and cleaned not in keys:
            keys.insert(0, cleaned)
    if env_k and env_k not in keys:
        keys.append(env_k)
    return keys


def _save_working_key(key: str) -> None:
    try:
        from core.env_sync import persist_working_nvidia_key
        persist_working_nvidia_key(key)
    except Exception:
        os.environ["NVIDIA_API_KEY"] = key


class NVIDIAProvider(BaseIntelligenceProvider):
    def __init__(
        self,
        model_name: str = "nvidia/nemotron-3.5-super-vl-120b-a12b",
        api_key: Optional[str] = None,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        local: bool = False,
        cost_tier: str = "frontier",
        capabilities: List[ModelCapability] = None,
        context_window: int = 16384,
        timeout: float = 120.0,
    ):
        self.model_name = model_name
        self.base_url = base_url
        env_timeout = os.environ.get("DATAMATATE_TIMEOUT")
        self.timeout = float(env_timeout) if env_timeout else timeout
        candidate_keys = _get_candidate_keys(api_key)
        self._api_key = candidate_keys[0] if candidate_keys else (api_key or os.environ.get("NVIDIA_API_KEY"))

        if not self._api_key and not local:
            raise ValueError("NVIDIA_API_KEY not found in environment.")

        self._client = OpenAI(
            base_url=base_url,
            api_key=self._api_key or "dummy",
            timeout=self.timeout,
        )

        if capabilities is None:
            capabilities = [
                ModelCapability.TEXT_GENERATION,
                ModelCapability.STRUCTURED_OUTPUT,
                ModelCapability.REASONING,
            ]

        self._profile = ModelProfile(
            name=self.model_name,
            provider="nvidia",
            capabilities=capabilities,
            context_window=context_window,
            cost_tier=cost_tier,
            local=local,
        )

    @property
    def profile(self) -> ModelProfile:
        return self._profile

    def _build_model_candidates(self, client: OpenAI) -> List[str]:
        global _WORKING_MODEL_CACHE
        if self._profile.local:
            return [self.model_name]

        models: List[str] = []
        if _WORKING_MODEL_CACHE and _WORKING_MODEL_CACHE not in _DEAD_MODELS:
            models.append(_WORKING_MODEL_CACHE)

        if self.model_name not in _DEAD_MODELS and self.model_name not in models:
            models.append(self.model_name)

        for m in _discover_live_nim_models(client):
            if m not in models and m not in _DEAD_MODELS:
                models.append(m)

        return models

    def generate(self, request: IntelligenceRequest) -> IntelligenceResponse:
        global _WORKING_MODEL_CACHE
        start_time = time.time()

        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        candidate_keys = _get_candidate_keys(self._api_key)
        if not candidate_keys and self._api_key:
            candidate_keys = [self._api_key]
        if self._profile.local and not candidate_keys:
            candidate_keys = ["dummy"]

        last_error = "No candidate keys or models configured."

        for key_idx, key in enumerate(candidate_keys):
            client = (
                self._client
                if (key == self._api_key and key_idx == 0)
                else OpenAI(base_url=self.base_url, api_key=key, timeout=self.timeout)
            )

            candidate_models = self._build_model_candidates(client)
            req_model = request.metadata.get("model") if hasattr(request, "metadata") and isinstance(request.metadata, dict) else None
            if req_model and req_model not in _DEAD_MODELS:
                if req_model in candidate_models:
                    candidate_models.remove(req_model)
                candidate_models.insert(0, req_model)

            for model in candidate_models:
                last_model_error = None
                for attempt in range(3):
                    try:
                        kwargs: Dict[str, Any] = {
                            "model": model,
                            "messages": messages,
                            "temperature": request.temperature,
                            "max_tokens": request.max_tokens,
                        }
                        if not self._profile.local:
                            kwargs["top_p"] = 0.95
                            kwargs["extra_body"] = {
                                "chat_template_kwargs": {"enable_thinking": True}
                            }

                        completion = client.chat.completions.create(**kwargs)
                        content = completion.choices[0].message.content or ""
                        latency = (time.time() - start_time) * 1000

                        _WORKING_MODEL_CACHE = model
                        if key != self._api_key:
                            self._api_key = key
                            self._client = client
                            _save_working_key(key)

                        return IntelligenceResponse(
                            content=content,
                            model=model,
                            provider="nvidia",
                            latency_ms=latency,
                            success=True,
                        )
                    except Exception as e:
                        last_model_error = str(e)
                        err_lower = last_model_error.lower()
                        if "401" in err_lower or "unauthenticated" in err_lower:
                            break
                        if any(code in err_lower for code in ("410", "404", "gone", "not found", "end of life", "does not exist")):
                            _DEAD_MODELS.add(model)
                            break
                        # Retryable rate-limit / queue errors: max_wait_ms, 429, 503
                        if any(code in err_lower for code in ("max_wait_ms", "queue", "429", "503", "rate limit", "rate_limit")):
                            if attempt < 2:
                                time.sleep(min(2 ** attempt, 5))
                                continue
                        break
                last_error = last_model_error or last_error
                continue

        return IntelligenceResponse(
            content="",
            model=self.model_name,
            provider="nvidia",
            latency_ms=(time.time() - start_time) * 1000,
            success=False,
            error=f"{last_error} (if you see 'max_wait_ms' or 'queue', this is NVIDIA NIM server-side rate limiting — retry shortly)",
        )

    def structured_generate(self, request: StructuredGenerationRequest) -> StructuredGenerationResult:
        global _WORKING_MODEL_CACHE
        start_time = time.time()
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})

        user_prompt = request.prompt
        if request.output_schema:
            try:
                schema_json = json.dumps(request.output_schema.model_json_schema(), indent=2)
            except Exception:
                try:
                    schema_json = json.dumps(request.output_schema.schema(), indent=2)
                except Exception:
                    schema_json = str(request.output_schema)
            user_prompt += f"\n\nReturn ONLY a valid JSON object matching the following JSON Schema:\n{schema_json}"
        elif "json" not in user_prompt.lower():
            user_prompt += "\n\nPlease respond with ONLY valid JSON."

        messages.append({"role": "user", "content": user_prompt})
        attempts = 0
        last_error = None
        max_retries = min(request.max_retries, 2)

        candidate_keys = _get_candidate_keys(self._api_key) or [self._api_key or "dummy"]
        active_model = self.model_name

        for key_idx, key in enumerate(candidate_keys):
            client = (
                self._client
                if (key == self._api_key and key_idx == 0)
                else OpenAI(base_url=self.base_url, api_key=key, timeout=self.timeout)
            )
            models_for_key = self._build_model_candidates(client)
            active_model = models_for_key[0] if models_for_key else self.model_name
            attempts = 0

            while attempts < max_retries and models_for_key:
                attempts += 1
                try:
                    kwargs: Dict[str, Any] = {
                        "model": active_model,
                        "messages": messages,
                        "temperature": request.temperature,
                    }
                    if not self._profile.local:
                        kwargs["response_format"] = {"type": "json_object"}
                    completion = client.chat.completions.create(**kwargs)
                    content = completion.choices[0].message.content or "{}"
                    parsed_data = None
                    validation_errors = []
                    if request.output_schema:
                        try:
                            parsed_dict = json.loads(content)
                            parsed_data = request.output_schema(**parsed_dict)
                        except Exception as ve:
                            validation_errors.append(str(ve))
                    if not validation_errors and request.output_schema:
                        _WORKING_MODEL_CACHE = active_model
                        if key != self._api_key:
                            self._api_key = key
                            self._client = client
                            _save_working_key(key)
                        latency = (time.time() - start_time) * 1000
                        return StructuredGenerationResult(
                            data=parsed_data,
                            raw_response=content,
                            model=active_model,
                            provider="nvidia",
                            attempts=attempts,
                            success=True,
                            latency_ms=latency,
                        )
                    else:
                        last_error = "Validation failed: " + str(validation_errors)
                        messages.append({"role": "assistant", "content": content})
                        messages.append({
                            "role": "user",
                            "content": f"The response was invalid or failed schema validation: {validation_errors}. Return ONLY valid JSON adhering strictly to the schema.",
                        })
                except Exception as e:
                    last_error = str(e)
                    err_str = last_error.lower()
                    if "401" in err_str:
                        break
                    if any(code in err_str for code in ("410", "404", "gone", "not found", "end of life", "does not exist")):
                        _DEAD_MODELS.add(active_model)
                    # Retryable rate-limit / queue errors
                    if any(code in err_str for code in ("max_wait_ms", "queue", "429", "503", "rate limit", "rate_limit")):
                        if attempts < max_retries:
                            time.sleep(min(2 ** attempts, 5))
                            continue
                    if len(models_for_key) > 1:
                        models_for_key.pop(0)
                        active_model = models_for_key[0]

        return StructuredGenerationResult(
            data=None,
            raw_response="",
            model=active_model,
            provider="nvidia",
            attempts=attempts,
            success=False,
            error=last_error,
            validation_errors=[last_error] if last_error else [],
        )


class NVIDIAEmbeddingProvider(BaseEmbeddingProvider):
    def __init__(self, model_name: str = "nvidia/nv-embedqa-e5-v5", api_key: Optional[str] = None):
        self.model_name = model_name
        candidate_keys = _get_candidate_keys(api_key)
        self._api_key = candidate_keys[0] if candidate_keys else (api_key or os.environ.get("NVIDIA_API_KEY"))
        if not self._api_key:
            raise ValueError("NVIDIA_API_KEY not found.")
        self._client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=self._api_key)

    def embed_text(self, text: str) -> List[float]:
        res = self._client.embeddings.create(model=self.model_name, input=[text])
        return res.data[0].embedding

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        res = self._client.embeddings.create(model=self.model_name, input=texts)
        return [d.embedding for d in res.data]

    @property
    def vector_size(self) -> int:
        return 1024


class NVIDIAReranker(BaseReranker):
    def __init__(self, model_name: str = "nvidia/llama-3.2-nv-rerankqa-1b-v2", api_key: Optional[str] = None):
        self.model_name = model_name
        candidate_keys = _get_candidate_keys(api_key)
        self._api_key = candidate_keys[0] if candidate_keys else (api_key or os.environ.get("NVIDIA_API_KEY"))
        if not self._api_key:
            raise ValueError("NVIDIA_API_KEY not found.")
        self._client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=self._api_key)

    def rerank(self, query: Query, results: List[RetrievalResult], top_k: int = 5) -> List[RetrievalResult]:
        return results[:top_k]
