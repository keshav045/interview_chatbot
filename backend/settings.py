"""Application settings loaded from environment and .env via pydantic-settings."""

from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration with strict production validation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "dev"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = ""

    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    lora_adapter_path: str = "models/lora_s42"
    qlora_adapter_path: str = "models/qlora_s42"
    full_ft_model_path: str = "models/full_ft"
    device: str = "cpu"

    livekit_url: str = "ws://127.0.0.1:7880"
    livekit_api_key: str | None = None
    livekit_api_secret: str | None = None

    @property
    def is_prod(self) -> bool:
        """Return True when running in production mode."""
        return self.env.strip().lower() == "prod"

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins; default to Vite dev URL in dev only."""
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        if not origins and not self.is_prod:
            return ["http://localhost:5173"]
        return origins

    def resolve_livekit_credentials(self) -> tuple[str, str, str]:
        """Return LiveKit credentials; enforce explicit strong secrets in prod."""
        if self.is_prod:
            self.validate_livekit_prod()
            assert self.livekit_api_key is not None
            assert self.livekit_api_secret is not None
            return self.livekit_api_key, self.livekit_api_secret, self.livekit_url
        key = self.livekit_api_key or "devkey"
        secret = self.livekit_api_secret or "secret"
        return key, secret, self.livekit_url

    def validate_livekit_prod(self) -> None:
        """Fail if LiveKit key or secret are missing, default, or shorter than 32 chars."""
        if not self.livekit_api_key or self.livekit_api_key == "devkey":
            raise ValueError("LIVEKIT_API_KEY must be explicitly set and non-default in prod")
        if (
            not self.livekit_api_secret
            or self.livekit_api_secret == "secret"
            or len(self.livekit_api_secret) < 32
        ):
            raise ValueError(
                "LIVEKIT_API_SECRET must be set and at least 32 characters long in prod"
            )

    def validate_runtime(self) -> None:
        """Enforce production-only safety constraints at application startup."""
        if not self.is_prod:
            return
        origins = self.cors_origins_list
        if not origins or "*" in origins:
            raise ValueError(
                "CORS_ORIGINS must be an explicit non-wildcard allow-list in prod"
            )
        self.validate_livekit_prod()


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance after loading .env into process environment."""
    load_dotenv()
    return Settings()
