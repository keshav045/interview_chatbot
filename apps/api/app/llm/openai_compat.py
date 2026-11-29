"""OpenAI-compatible /v1/chat/completions LLM provider."""

import time
from typing import Any

import httpx

from app.llm.base import LLMProviderError, LLMResult, LLMRetryableError


class OpenAICompatProvider:
    """Single HTTP provider covering Groq, OpenRouter, Gemini OpenAI-compat, LM Studio, vLLM."""

    provider_name = "openai_compat"

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "llama-3.1-8b-instant",
        *,
        default_timeout_s: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.default_timeout_s = default_timeout_s
        self._client = client

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float | None = None,
    ) -> LLMResult:
        """Call /chat/completions and return LLMResult with real token usage."""
        effective_timeout = self.default_timeout_s if timeout_s is None else timeout_s
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_schema is not None:
            payload["response_format"] = {"type": "json_object"}

        endpoint = f"{self.base_url}/chat/completions"
        t0 = time.perf_counter()
        try:
            if self._client is not None:
                resp = self._client.post(
                    endpoint, headers=headers, json=payload, timeout=effective_timeout
                )
            else:
                with httpx.Client(timeout=effective_timeout) as client:
                    resp = client.post(endpoint, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMRetryableError(f"OpenAI-compat request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LLMRetryableError(f"OpenAI-compat transport error: {exc}") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        if resp.status_code == 429 or resp.status_code >= 500:
            raise LLMRetryableError(f"OpenAI-compat transient HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise LLMProviderError(
                f"OpenAI-compat rejected request with HTTP {resp.status_code}"
            )

        data = resp.json()
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise LLMProviderError("OpenAI-compat response missing choices")
        content = choices[0].get("message", {}).get("content", "")
        if not isinstance(content, str) or not content:
            raise LLMProviderError("OpenAI-compat response returned empty content")

        raw_usage = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(raw_usage.get("prompt_tokens", 0)),
            "completion_tokens": int(raw_usage.get("completion_tokens", 0)),
            "total_tokens": int(raw_usage.get("total_tokens", 0)),
        }
        return LLMResult(
            text=content,
            model=data.get("model", self.model),
            provider="openai_compat",
            usage=usage,
            latency_ms=latency_ms,
        )
