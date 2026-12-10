"""Generic OpenAI-compatible provider for any OpenAI-compatible API.

Use this for Kimi K3.1 Pro (Moonshot), OpenRouter, Together, or any other
OpenAI-compatible endpoint — bypassing NVIDIA NIM's rate-limited router entirely.

Set:
  DATAMATE_LLM_PROVIDER=openai-compatible
  DATAMATE_OPENAI_COMPATIBLE_API_KEY=your-key
  DATAMATE_OPENAI_COMPATIBLE_BASE_URL=https://api.moonshot.ai/v1
  DATAMATE_OPENAI_COMPATIBLE_MODEL=moonshot-v1-8k  (or kimi-k3-1-pro when available)
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Set

import urllib3
from openai import OpenAI

from intelligence.contracts import (
    BaseIntelligenceProvider,
    IntelligenceRequest,
    IntelligenceResponse,
    StructuredGenerationRequest,
    StructuredGenerationResult,
    ModelProfile,
    ModelCapability,
)


def _get_candidate_keys(explicit_key: Optional[str] = None) -> List[str]:
    keys: List[str] = []
    env_key = os.environ.get("OPENAI_COMPATIBLE_API_KEY", "").strip()
    if explicit_key:
        keys.append(explicit_key)
    if env_key and env_key not in keys:
        keys.append(env_key)
    return keys


class OpenAICompatibleProvider(BaseIntelligenceProvider):
    """Generic OpenAI-compatible chat/completions provider.

    Works with Moonshot (Kimi), OpenRouter, Together, Fireworks, or any
    provider exposing an OpenAI-compatible /v1/chat/completions endpoint.
    """

    def __init__(
        self,
        model_name: str = "moonshot-v1-8k",
        api_key: Optional[str] = None,
        base_url: str = "https://api.moonshot.ai/v1",
        local: bool = False,
        cost_tier: str = "frontier",
        capabilities: List[ModelCapability] = None,
        context_window: int = 8192,
        timeout: float = 120.0,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        env_timeout = os.environ.get("DATAMATATE_TIMEOUT")
        self.timeout = float(env_timeout) if env_timeout else timeout
        candidate_keys = _get_candidate_keys(api_key)
        self._api_key = candidate_keys[0] if candidate_keys else (api_key or os.environ.get("OPENAI_COMPATIBLE_API_KEY"))

        if not self._api_key:
            raise ValueError("OPENAI_COMPATIBLE_API_KEY not found in environment.")

        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self._api_key,
            timeout=self.timeout,
            max_retries=0,  # we handle retries ourselves
        )

        if capabilities is None:
            capabilities = [
                ModelCapability.TEXT_GENERATION,
                ModelCapability.STRUCTURED_OUTPUT,
                ModelCapability.REASONING,
            ]

        self._profile = ModelProfile(
            name=self.model_name,
            provider=self.base_url.split("//")[1].split("/")[0] if "//" in self.base_url else "openai-compatible",
            capabilities=capabilities,
            context_window=context_window,
            cost_tier=cost_tier,
            local=local,
        )

    @property
    def profile(self) -> ModelProfile:
        return self._profile

    def _is_retryable(self, err_str: str) -> bool:
        return any(code in err_str for code in ("max_wait_ms", "queue", "429", "503", "rate limit", "rate_limit", "overloaded"))

    def generate(self, request: IntelligenceRequest) -> IntelligenceResponse:
        start_time = time.time()
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        candidate_keys = _get_candidate_keys(self._api_key)
        if not candidate_keys:
            candidate_keys = [self._api_key or "dummy"]

        last_error = "No API key configured."

        for key_idx, key in enumerate(candidate_keys):
            client = (
                self._client
                if (key == self._api_key and key_idx == 0)
                else OpenAI(base_url=self.base_url, api_key=key, timeout=self.timeout, max_retries=0)
            )

            candidate_models = [self.model_name]
            req_model = request.metadata.get("model") if hasattr(request, "metadata") and isinstance(request.metadata, dict) else None
            if req_model and req_model != self.model_name:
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
                        kwargs["top_p"] = 0.95

                        completion = client.chat.completions.create(**kwargs)
                        content = completion.choices[0].message.content or ""
                        latency = (time.time() - start_time) * 1000

                        return IntelligenceResponse(
                            content=content,
                            model=model,
                            provider=self._profile.provider,
                            latency_ms=latency,
                            success=True,
                        )
                    except Exception as e:
                        last_model_error = str(e)
                        err_str = last_model_error.lower()
                        if "401" in err_str or "unauthenticated" in err_str:
                            break
                        if any(code in err_str for code in ("410", "404", "gone", "not found", "end of life", "does not exist")):
                            break
                        if self._is_retryable(err_str):
                            if attempt < 2:
                                time.sleep(min(2 ** attempt, 5))
                                continue
                        break
                last_error = last_model_error or last_error
                continue

        return IntelligenceResponse(
            content="",
            model=self.model_name,
            provider=self._profile.provider,
            latency_ms=(time.time() - start_time) * 1000,
            success=False,
            error=f"{last_error} (if you see 'max_wait_ms' or 'queue', this is server-side rate limiting — retry shortly)",
        )

    def structured_generate(self, request: StructuredGenerationRequest) -> StructuredGenerationResult:
        start_time = time.time()
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        candidate_keys = _get_candidate_keys(self._api_key)
        if not candidate_keys:
            candidate_keys = [self._api_key or "dummy"]

        last_error = "No API key configured."
        active_model = self.model_name

        for key_idx, key in enumerate(candidate_keys):
            client = (
                self._client
                if (key == self._api_key and key_idx == 0)
                else OpenAI(base_url=self.base_url, api_key=key, timeout=self.timeout, max_retries=0)
            )

            models_for_key = [self.model_name]
            attempts = 0
            max_retries = min(request.max_retries, 2)

            while attempts < max_retries and models_for_key:
                attempts += 1
                try:
                    kwargs: Dict[str, Any] = {
                        "model": active_model,
                        "messages": messages,
                        "temperature": request.temperature,
                    }
                    kwargs["response_format"] = {"type": "json_object"}
                    completion = client.chat.completions.create(**kwargs)
                    content = completion.choices[0].message.content or "{}"
                    parsed_data = None
                    validation_errors = []
                    if request.output_schema:
                        try:
                            import json
                            parsed_dict = json.loads(content)
                            parsed_data = request.output_schema(**parsed_dict)
                        except Exception as ve:
                            validation_errors.append(str(ve))
                    if not validation_errors and request.output_schema:
                        latency = (time.time() - start_time) * 1000
                        return StructuredGenerationResult(
                            data=parsed_data,
                            raw_response=content,
                            model=active_model,
                            provider=self._profile.provider,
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
                        break
                    if self._is_retryable(err_str):
                        if attempts < max_retries:
                            time.sleep(min(2 ** attempts, 5))
                            continue
                    break

        return StructuredGenerationResult(
            data=None,
            raw_response="",
            model=active_model,
            provider=self._profile.provider,
            attempts=attempts,
            success=False,
            error=f"{last_error} (if you see 'max_wait_ms' or 'queue', this is server-side rate limiting — retry shortly)",
            validation_errors=[last_error] if last_error else [],
        )
