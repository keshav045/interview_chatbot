"""Typed InterviewX runtime configuration and production safety checks."""

from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_PLACEHOLDER_SECRETS = {
    "",
    "none",
    "secret",
    "change-me",
    "change-me-with-at-least-32-random-characters",
}


def is_localhost_url(url: str) -> bool:
    """Return True if the URL host points to local loopback only."""
    if not url:
        return False
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "prod"] = "dev"
    database_url: str = "sqlite:///./interviewx.db"

    llm_provider: Literal["mock", "ollama", "openai_compat"] = "mock"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model_interviewer: str = ""
    llm_model_judge: str = ""
    llm_fallback_provider: Literal["mock", "ollama", "openai_compat"] = "mock"

    privacy_mode: Literal["local", "cloud"] = "local"
    judge_runs: int = 2
    judge_temperature: float = 0.0
    show_live_feedback: bool = False

    cors_origins: str = ""
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    rate_limit_default: str = "60/minute"
    rate_limit_upload: str = "10/minute"
    rate_limit_llm: str = "20/minute"
    rate_limit_auth: str = "20/minute"
    guest_daily_interview_cap: int = 5
    max_upload_mb: int = 5
    max_pdf_pages: int = 6
    retention_days: int = 30

    stt_model: str = "base"
    stt_compute: str = "int8"
    tts_engine: Literal["browser", "piper"] = "browser"
    enable_code_executor: bool = False

    sentry_dsn: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    storage_dir: str = "./storage"

    @field_validator("env", mode="before")
    @classmethod
    def _normalize_env(cls, value: str) -> str:
        return str(value).strip().lower()

    @field_validator("privacy_mode", mode="before")
    @classmethod
    def _normalize_privacy(cls, value: str) -> str:
        return str(value).strip().lower()

    @property
    def is_prod(self) -> bool:
        """Return True when running in production environment."""
        return self.env == "prod"

    @property
    def cors_origins_list(self) -> list[str]:
        """Return configured CORS origins; default to Vite dev origin in dev only."""
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        if not origins and not self.is_prod:
            return ["http://localhost:5173"]
        return origins

    def resolve_jwt_secret(self) -> str:
        """Return JWT secret; allow ephemeral dev fallback only when ENV=dev."""
        if self.is_prod:
            self._validate_jwt_prod()
            return self.jwt_secret
        return self.jwt_secret or "dev-only-insecure-jwt-secret-key-32ch"

    def _validate_jwt_prod(self) -> None:
        """Enforce non-default JWT secret of at least 32 characters in prod."""
        secret = self.jwt_secret.strip()
        if secret.lower() in _DEFAULT_PLACEHOLDER_SECRETS or len(secret) < 32:
            raise ValueError(
                "JWT_SECRET must be set to a non-default value of at least 32 characters in prod"
            )

    def validate_llm_privacy(self) -> None:
        """Ensure PRIVACY_MODE=local refuses any non-localhost LLM base URL."""
        if self.privacy_mode != "local":
            return
        if self.llm_provider != "mock":
            target_url = self.llm_base_url or (
                "http://localhost:11434" if self.llm_provider == "ollama" else ""
            )
            if not is_localhost_url(target_url):
                raise ValueError(
                    "PRIVACY_MODE=local forbids non-localhost LLM endpoints"
                )

    def validate_runtime(self) -> None:
        """Enforce strict production safety checks at application startup."""
        self.validate_llm_privacy()
        if not self.is_prod:
            return
        self._validate_jwt_prod()
        origins = self.cors_origins_list
        if not origins or "*" in origins:
            raise ValueError(
                "CORS_ORIGINS must be an explicit non-wildcard allow-list in prod"
            )
        if self.enable_code_executor:
            from app.services.code_executor import is_docker_available

            if not is_docker_available():
                raise ValueError(
                    "ENABLE_CODE_EXECUTOR=true requires Docker in prod (host fallback forbidden)"
                )


@lru_cache
def get_settings() -> Settings:
    """Load .env and return a cached Settings instance."""
    load_dotenv()
    return Settings()
