"""Contract and unit tests for Phase 2 LLM providers, router, circuit breaker, and repair."""

import httpx
import pytest
import respx
from pydantic import BaseModel

from app.config import Settings
from app.llm.base import (
    LLMOutputError,
    LLMProviderError,
    LLMResult,
    PrivacyViolationError,
    generate_model,
)
from app.llm.mock import MockProvider
from app.llm.ollama import OllamaProvider
from app.llm.openai_compat import OpenAICompatProvider
from app.llm.router import CircuitBreaker, LLMRouter, build_llm_router
from app.prompts import load_prompt


class _SampleModel(BaseModel):
    answer: str
    score: int


def test_mock_provider_is_deterministic() -> None:
    """Identical prompts produce identical MockProvider output."""
    provider = MockProvider()
    msgs = [
        {
            "role": "user",
            "content": "<question>Why pgvector?</question><answer>We needed tenant filtering and low p95 latency because FAISS lacked metadata indexes.</answer>",
        }
    ]
    res1 = provider.generate(msgs)
    res2 = provider.generate(msgs)
    assert res1.text == res2.text
    assert res1.model == "mock-deterministic-v1"


def test_prompts_load_with_versions() -> None:
    """All five versioned prompt templates exist and parse cleanly."""
    for name in ("judge", "extract_resume", "plan_questions", "followup", "coach"):
        version, sys_text, user_tpl = load_prompt(name)
        assert version.startswith(name)
        assert sys_text
        assert user_tpl


def test_generate_model_repairs_invalid_json_once() -> None:
    """Invalid first JSON triggers one repair prompt and succeeds on valid second response."""

    class _FlakyJSONProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, **kwargs) -> LLMResult:
            self.calls += 1
            if self.calls == 1:
                return LLMResult(text="not-json {{{", model="flaky")
            return LLMResult(text='```json\n{"answer": "ok", "score": 4}\n```', model="flaky")

    provider = _FlakyJSONProvider()
    parsed, result = generate_model(_SampleModel, provider, [{"role": "user", "content": "hi"}])
    assert provider.calls == 2
    assert parsed.answer == "ok"
    assert parsed.score == 4
    assert result.model == "flaky"


def test_generate_model_raises_after_failed_repair() -> None:
    """Repeated invalid JSON raises LLMOutputError after repair retry."""

    class _BrokenJSONProvider:
        def generate(self, messages, **kwargs) -> LLMResult:
            return LLMResult(text="still broken", model="broken")

    with pytest.raises(LLMOutputError):
        generate_model(_SampleModel, _BrokenJSONProvider(), [{"role": "user", "content": "hi"}])


@respx.mock
def test_openai_compat_handles_429_retry_and_real_usage() -> None:
    """OpenAICompatProvider retries HTTP 429 via LLMRouter and returns real token counts."""
    route = respx.post("http://localhost:8080/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(429, json={"error": "rate limit"}),
            httpx.Response(
                200,
                json={
                    "model": "llama-3.1-8b",
                    "choices": [{"message": {"content": '{"answer": "good", "score": 5}'}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                },
            ),
        ]
    )
    provider = OpenAICompatProvider(base_url="http://localhost:8080/v1", api_key="k", model="m")
    router = LLMRouter(primary=provider, fallback=MockProvider(), privacy_mode="local", wait_min_s=0.01, wait_max_s=0.02)

    parsed, res = generate_model(_SampleModel, router, [{"role": "user", "content": "test"}])
    assert route.call_count == 2
    assert parsed.score == 5
    assert res.usage == {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}


@respx.mock
def test_ollama_timeout_falls_back_to_fallback_provider() -> None:
    """Timeouts exhaust retries on primary OllamaProvider and fall back cleanly."""
    respx.post("http://localhost:11434/api/chat").mock(side_effect=httpx.ReadTimeout("timed out"))

    primary = OllamaProvider(base_url="http://localhost:11434", model="qwen2.5:1.5b")
    fallback = MockProvider()
    router = LLMRouter(
        primary=primary,
        fallback=fallback,
        privacy_mode="local",
        retry_attempts=2,
        wait_min_s=0.01,
        wait_max_s=0.02,
    )

    res = router.generate([{"role": "user", "content": "hello"}])
    assert res.model == "mock-deterministic-v1"


def test_circuit_breaker_opens_after_5_failures_and_recovers_after_60s() -> None:
    """Circuit breaker opens on 5 consecutive failures, skips primary, and retries after 60s."""
    clock = [0.0]

    class _CountingFailProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.should_fail = True

        def generate(self, messages, **kwargs) -> LLMResult:
            self.calls += 1
            if self.should_fail:
                raise LLMProviderError("down")
            return LLMResult(text="recovered", model="primary-ok")

    primary = _CountingFailProvider()
    cb = CircuitBreaker(failure_threshold=5, recovery_timeout_s=60.0, time_fn=lambda: clock[0])
    router = LLMRouter(
        primary=primary,
        fallback=MockProvider(),
        privacy_mode="local",
        primary_base_url="http://localhost:11434",
        retry_attempts=1,
        circuit_breaker=cb,
    )

    for _ in range(5):
        res = router.generate([{"role": "user", "content": "hi"}])
        assert res.model == "mock-deterministic-v1"
    assert primary.calls == 5

    # While open (<60s), primary is skipped completely
    clock[0] = 30.0
    router.generate([{"role": "user", "content": "hi"}])
    assert primary.calls == 5

    # After 60s, half-open probe succeeds and closes circuit
    clock[0] = 61.0
    primary.should_fail = False
    res_recovered = router.generate([{"role": "user", "content": "hi"}])
    assert res_recovered.model == "primary-ok"
    assert primary.calls == 6
    assert cb.consecutive_failures == 0


def test_local_privacy_mode_blocks_remote_provider() -> None:
    """Router refuses non-localhost providers when PRIVACY_MODE=local."""
    cfg = Settings(
        _env_file=None,
        privacy_mode="local",
        llm_provider="openai_compat",
        llm_base_url="https://api.groq.com/openai/v1",
        llm_fallback_provider="mock",
    )
    router = build_llm_router(cfg)
    with pytest.raises(PrivacyViolationError, match="PRIVACY_MODE=local"):
        router.generate([{"role": "user", "content": "hi"}])
