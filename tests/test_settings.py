"""Unit tests for Phase 0 configuration, production safety checks, and env loading."""

from pathlib import Path

import pytest

from backend.settings import Settings


def test_dev_defaults_allow_vite_origin_and_livekit_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dev mode defaults CORS to Vite origin and allows local LiveKit fallback."""
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)

    cfg = Settings(_env_file=None)
    assert not cfg.is_prod
    assert cfg.cors_origins_list == ["http://localhost:5173"]
    key, secret, url = cfg.resolve_livekit_credentials()
    assert key == "devkey"
    assert secret == "secret"
    assert url == "ws://127.0.0.1:7880"
    cfg.validate_runtime()


def test_settings_reads_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings loads variables from .env via pydantic-settings without manual os.getenv."""
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    monkeypatch.delenv("API_PORT", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "ENV=dev\nAPI_PORT=9100\nCORS_ORIGINS=http://localhost:5173,http://localhost:8501\n",
        encoding="utf-8",
    )
    cfg = Settings(_env_file=env_file)
    assert cfg.api_port == 9100
    assert cfg.cors_origins_list == ["http://localhost:5173", "http://localhost:8501"]


def test_prod_rejects_missing_or_wildcard_cors() -> None:
    """Production mode refuses empty or wildcard CORS origins."""
    cfg_empty = Settings(_env_file=None, env="prod", cors_origins="")
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        cfg_empty.validate_runtime()

    cfg_star = Settings(_env_file=None, env="prod", cors_origins="*")
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        cfg_star.validate_runtime()


def test_prod_rejects_default_or_short_livekit_secrets() -> None:
    """Production mode refuses default devkey/secret and secrets shorter than 32 chars."""
    base_kwargs = {"_env_file": None, "env": "prod", "cors_origins": "https://app.example.com"}

    with pytest.raises(ValueError, match="LIVEKIT_API_KEY"):
        Settings(**base_kwargs, livekit_api_key=None, livekit_api_secret="a" * 32).validate_runtime()

    with pytest.raises(ValueError, match="LIVEKIT_API_KEY"):
        Settings(
            **base_kwargs, livekit_api_key="devkey", livekit_api_secret="a" * 32
        ).validate_runtime()

    with pytest.raises(ValueError, match="LIVEKIT_API_SECRET"):
        Settings(
            **base_kwargs, livekit_api_key="prod-key", livekit_api_secret="short-secret"
        ).validate_runtime()

    with pytest.raises(ValueError, match="LIVEKIT_API_SECRET"):
        Settings(
            **base_kwargs, livekit_api_key="prod-key", livekit_api_secret="secret"
        ).validate_runtime()


def test_prod_accepts_valid_config() -> None:
    """Production mode succeeds with explicit CORS allow-list and 32+ char LiveKit secret."""
    cfg = Settings(
        _env_file=None,
        env="prod",
        cors_origins="https://interviewx.example.com",
        livekit_api_key="prod-livekit-key",
        livekit_api_secret="x" * 32,
    )
    cfg.validate_runtime()
    key, secret, _ = cfg.resolve_livekit_credentials()
    assert key == "prod-livekit-key"
    assert len(secret) == 32


def test_frontend_separates_internal_and_public_api_urls() -> None:
    """Browser JS inside frontend/app.py must use PUBLIC_API_URL rather than internal API_URL."""
    app_text = Path("frontend/app.py").read_text(encoding="utf-8")
    assert 'API_URL = os.getenv("API_URL"' in app_text
    assert 'PUBLIC_API_URL = os.getenv("PUBLIC_API_URL"' in app_text
    assert "fetch('{PUBLIC_API_URL}/chat'" in app_text
