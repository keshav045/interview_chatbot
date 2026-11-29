"""LLM router with tenacity backoff, circuit breaker, fallback, and local privacy gate."""

import time
from collections.abc import Callable
from typing import Any

from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import Settings, get_settings, is_localhost_url
from app.core.logging import get_logger
from app.core.observability import emit_llm_observability_span
from app.llm.base import (
    LLMError,
    LLMProvider,
    LLMResult,
    LLMRetryableError,
    PrivacyViolationError,
)
from app.llm.mock import MockProvider
from app.llm.ollama import OllamaProvider
from app.llm.openai_compat import OpenAICompatProvider

logger = get_logger("app.llm.router")


class CircuitBreaker:
    """Opens after N consecutive failures and allows a half-open retry after cooldown."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 60.0,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._time_fn = time_fn
        self.consecutive_failures = 0
        self.opened_at: float | None = None

    def allow_request(self) -> bool:
        """Return True if primary provider may be called."""
        if self.opened_at is None:
            return True
        if (self._time_fn() - self.opened_at) >= self.recovery_timeout_s:
            return True
        return False

    def record_success(self) -> None:
        """Reset failure count and close the circuit."""
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        """Increment consecutive failures and open circuit once threshold is reached."""
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.opened_at = self._time_fn()


class LLMRouter:
    """Routes LLM requests with retries, circuit breaker, fallback, and privacy checks."""

    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider | None = None,
        *,
        privacy_mode: str = "local",
        primary_base_url: str | None = None,
        fallback_base_url: str | None = None,
        retry_attempts: int = 3,
        wait_min_s: float = 0.1,
        wait_max_s: float = 1.0,
        circuit_breaker: CircuitBreaker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.privacy_mode = privacy_mode
        self.primary_base_url = primary_base_url
        self.fallback_base_url = fallback_base_url
        self.retry_attempts = retry_attempts
        self.wait_min_s = wait_min_s
        self.wait_max_s = wait_max_s
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.settings = settings

    def _enforce_privacy(self, provider: LLMProvider, base_url: str | None) -> None:
        if self.privacy_mode != "local":
            return
        if isinstance(provider, MockProvider):
            return
        url = str(base_url or getattr(provider, "base_url", "") or "")
        if not is_localhost_url(url):
            raise PrivacyViolationError(
                "PRIVACY_MODE=local blocks non-localhost LLM calls"
            )

    def _call_with_retry(
        self,
        provider: LLMProvider,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
    ) -> LLMResult:
        for attempt in Retrying(
            retry=retry_if_exception_type(LLMRetryableError),
            stop=stop_after_attempt(self.retry_attempts),
            wait=wait_exponential(multiplier=self.wait_min_s, max=self.wait_max_s),
            reraise=True,
        ):
            with attempt:
                return provider.generate(
                    messages,
                    json_schema=json_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                )
        raise LLMRetryableError("Retry loop terminated unexpectedly")

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float = 30.0,
    ) -> LLMResult:
        """Execute LLM request on primary with circuit breaker and fallback."""
        self._enforce_privacy(self.primary, self.primary_base_url)
        prompt_chars = sum(len(m.get("content", "")) for m in messages)

        if self.circuit_breaker.allow_request():
            try:
                result = self._call_with_retry(
                    self.primary,
                    messages,
                    json_schema=json_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                )
                self.circuit_breaker.record_success()
                logger.info(
                    "llm_call",
                    model=result.model,
                    prompt_chars=prompt_chars,
                    response_chars=len(result.text),
                    latency_ms=result.latency_ms,
                    used_fallback=False,
                )
                if self.settings is not None:
                    emit_llm_observability_span(
                        self.settings,
                        name="llm_router_primary",
                        model=result.model,
                        prompt_version="router",
                        latency_ms=result.latency_ms,
                        usage=result.usage,
                    )
                return result
            except LLMError as exc:
                self.circuit_breaker.record_failure()
                logger.warning(
                    "llm_primary_failed",
                    error_type=type(exc).__name__,
                    failures=self.circuit_breaker.consecutive_failures,
                )
                if self.fallback is None:
                    raise
        else:
            logger.warning("llm_circuit_open", used_fallback=self.fallback is not None)
            if self.fallback is None:
                raise LLMRetryableError("LLM primary circuit breaker is open")

        assert self.fallback is not None
        self._enforce_privacy(self.fallback, self.fallback_base_url)
        fb_result = self._call_with_retry(
            self.fallback,
            messages,
            json_schema=json_schema,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        logger.info(
            "llm_call",
            model=fb_result.model,
            prompt_chars=prompt_chars,
            response_chars=len(fb_result.text),
            latency_ms=fb_result.latency_ms,
            used_fallback=True,
        )
        if self.settings is not None:
            emit_llm_observability_span(
                self.settings,
                name="llm_router_fallback",
                model=fb_result.model,
                prompt_version="router",
                latency_ms=fb_result.latency_ms,
                usage=fb_result.usage,
            )
        return fb_result


def _instantiate_provider(
    name: str,
    settings: Settings,
    *,
    role: str = "interviewer",
) -> tuple[LLMProvider, str | None]:
    model_name = (
        settings.llm_model_judge if role == "judge" else settings.llm_model_interviewer
    )
    if name == "mock":
        return MockProvider(), None
    if name == "ollama":
        url = settings.llm_base_url or "http://localhost:11434"
        return OllamaProvider(base_url=url, model=model_name or "qwen2.5:1.5b-instruct"), url
    if name == "openai_compat":
        url = settings.llm_base_url
        return (
            OpenAICompatProvider(
                base_url=url,
                api_key=settings.llm_api_key,
                model=model_name or "llama-3.1-8b-instant",
            ),
            url,
        )
    raise ValueError(f"Unsupported LLM provider: {name}")


def build_llm_router(
    settings: Settings | None = None,
    *,
    role: str = "interviewer",
) -> LLMRouter:
    """Create configured LLMRouter from application Settings."""
    cfg = settings or get_settings()
    primary, primary_url = _instantiate_provider(cfg.llm_provider, cfg, role=role)
    fallback: LLMProvider | None = None
    fallback_url: str | None = None
    if cfg.llm_fallback_provider:
        fallback, fallback_url = _instantiate_provider(
            cfg.llm_fallback_provider, cfg, role=role
        )
    return LLMRouter(
        primary=primary,
        fallback=fallback,
        privacy_mode=cfg.privacy_mode,
        primary_base_url=primary_url,
        fallback_base_url=fallback_url,
        settings=cfg,
    )
