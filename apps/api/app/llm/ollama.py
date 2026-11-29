"""Ollama local LLM provider over HTTP /api/chat and readiness tag verification."""

import time
from typing import Any

import httpx

from app.llm.base import LLMProviderError, LLMResult, LLMRetryableError


def _model_matches(requested: str, available_tags: set[str]) -> bool:
    clean = requested.strip()
    if not clean:
        return False
    if clean in available_tags:
        return True
    if ":" not in clean and f"{clean}:latest" in available_tags:
        return True
    return False


def check_ollama_models(
    base_url: str,
    required_models: list[str],
    *,
    client: httpx.Client | None = None,
    timeout_s: float = 3.0,
) -> list[str]:
    """Verify Ollama /api/tags is reachable and every required model is pulled locally."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        if client is not None:
            resp = client.get(url, timeout=timeout_s)
        else:
            with httpx.Client(timeout=timeout_s) as http_client:
                resp = http_client.get(url)
    except httpx.HTTPError as exc:
        raise LLMRetryableError(
            f"Ollama server at {base_url} is not reachable: {exc}"
        ) from exc

    if resp.status_code >= 400:
        raise LLMProviderError(
            f"Ollama /api/tags at {base_url} returned HTTP {resp.status_code}"
        )

    data = resp.json()
    raw_models = data.get("models") or []
    available = [
        str(m.get("name", "")).strip()
        for m in raw_models
        if isinstance(m, dict) and m.get("name")
    ]
    available_set = set(available)

    missing = [
        model for model in dict.fromkeys(required_models)
        if model and not _model_matches(model, available_set)
    ]
    if missing:
        avail_display = ", ".join(available) if available else "none"
        raise ValueError(
            f"Missing Ollama model(s): {', '.join(missing)}. "
            f"Pulled models at {base_url}: {avail_display}. "
            f"Run: ollama pull {missing[0]}"
        )
    return available


class OllamaProvider:
    """HTTP client calling a local or self-hosted Ollama server."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:1.5b",
        *,
        num_ctx: int = 4096,
        keep_alive: str | int = "30m",
        default_timeout_s: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model or "qwen2.5:1.5b"
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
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
        """Send chat request to Ollama with num_ctx, keep_alive, and JSON schema format."""
        effective_timeout = self.default_timeout_s if timeout_s is None else timeout_s
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema

        t0 = time.perf_counter()
        try:
            if self._client is not None:
                resp = self._client.post(
                    f"{self.base_url}/api/chat", json=payload, timeout=effective_timeout
                )
            else:
                with httpx.Client(timeout=effective_timeout) as client:
                    resp = client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMRetryableError(f"Ollama request timed out after {effective_timeout}s: {exc}") from exc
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
            provider="ollama",
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            latency_ms=latency_ms,
        )
