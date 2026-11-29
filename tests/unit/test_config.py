"""Unit tests for Phase 1 Settings validation and production guardrails."""

import pytest

from app.config import Settings, is_localhost_url


def test_dev_defaults_are_safe_for_local_development(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dev defaults allow localhost Vite CORS and ephemeral dev JWT secret."""
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    monkeypatch.delenv("JWT_SECRET", raising=False)

    cfg = Settings(_env_file=None)
    assert cfg.env == "dev"
    assert not cfg.is_prod
    assert cfg.cors_origins_list == ["http://localhost:5173"]
    assert len(cfg.resolve_jwt_secret()) >= 32
    cfg.validate_runtime()


def test_prod_refuses_missing_default_or_short_jwt_secret() -> None:
    """Prod mode rejects missing, placeholder, and short JWT_SECRET values."""
    base_kwargs = {"_env_file": None, "env": "prod", "cors_origins": "https://interviewx.app"}

    for bad_secret in ("", "change-me-with-at-least-32-random-characters", "short-secret"):
        cfg = Settings(**base_kwargs, jwt_secret=bad_secret)
        with pytest.raises(ValueError, match="JWT_SECRET"):
            cfg.validate_runtime()


def test_prod_refuses_empty_or_wildcard_cors() -> None:
    """Prod mode rejects empty or wildcard CORS_ORIGINS."""
    valid_secret = "x" * 32
    for bad_cors in ("", "*"):
        cfg = Settings(_env_file=None, env="prod", jwt_secret=valid_secret, cors_origins=bad_cors)
        with pytest.raises(ValueError, match="CORS_ORIGINS"):
            cfg.validate_runtime()


def test_prod_refuses_code_executor_without_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prod mode refuses ENABLE_CODE_EXECUTOR=true when Docker is unavailable."""
    monkeypatch.setattr("app.services.code_executor.is_docker_available", lambda: False)
    cfg = Settings(
        _env_file=None,
        env="prod",
        jwt_secret="x" * 32,
        cors_origins="https://interviewx.app",
        enable_code_executor=True,
    )
    with pytest.raises(ValueError, match="ENABLE_CODE_EXECUTOR"):
        cfg.validate_runtime()


def test_local_privacy_mode_refuses_remote_llm_url() -> None:
    """PRIVACY_MODE=local forbids remote non-loopback LLM endpoints."""
    assert is_localhost_url("http://localhost:11434")
    assert is_localhost_url("http://127.0.0.1:8000/v1")
    assert not is_localhost_url("https://api.groq.com/openai/v1")

    cfg = Settings(
        _env_file=None,
        privacy_mode="local",
        llm_provider="openai_compat",
        llm_base_url="https://api.groq.com/openai/v1",
    )
    with pytest.raises(ValueError, match="PRIVACY_MODE=local"):
        cfg.validate_runtime()


def test_prod_accepts_hardened_configuration() -> None:
    """Valid prod configuration passes validate_runtime without error."""
    cfg = Settings(
        _env_file=None,
        env="prod",
        jwt_secret="a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6",
        cors_origins="https://interviewx.example.com",
        privacy_mode="cloud",
        llm_provider="openai_compat",
        llm_base_url="https://api.groq.com/openai/v1",
    )
    cfg.validate_runtime()
