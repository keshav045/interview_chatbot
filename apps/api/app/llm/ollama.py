"""Ollama local LLM provider over HTTP /api/chat."""

import time
from typing import Any

import httpx

from app.llm.base import LLMProviderError, LLMResult, LLMRetryableError


class OllamaProvider:
    """HTTP client calling a local or self-hosted Ollama server."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:1.5b-instruct",
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model or "qwen2.5:1.5b-instruct"
        self._client = client

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float = 30.0,
    ) -> LLMResult:
        """Send chat request to Ollama and normalize into LLMResult."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema

        t0 = time.perf_counter()
        try:
            if self._client is not None:
                resp = self._client.post(
                    f"{self.base_url}/api/chat", json=payload, timeout=timeout_s
                )
            else:
                with httpx.Client(timeout=timeout_s) as client:
                    resp = client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMRetryableError(f"Ollama request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LLMRetryableError(f"Ollama transport error: {exc}") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        if resp.status_code == 429 or resp.status_code >= 500:
            raise LLMRetryableError(f"Ollama transient HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise LLMProviderError(f"Ollama rejected request with HTTP {resp.status_code}")

        data = resp.json()
        text = data.get("message", {}).get("content", "")
        if not isinstance(text, str) or not text:
            raise LLMProviderError("Ollama returned empty message content")

        prompt_tokens = int(data.get("prompt_eval_count", 0))
        completion_tokens = int(data.get("eval_count", 0))
        return LLMResult(
            text=text,
            model=data.get("model", self.model),
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            latency_ms=latency_ms,
        )
