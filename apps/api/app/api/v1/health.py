"""Health and readiness probes (/healthz, /readyz)."""

from fastapi import APIRouter, Depends

from app.config import Settings
from app.core.errors import AppError
from app.db.session import check_database_ready
from app.deps import get_app_settings
from app.schemas.common import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


def _check_llm_provider_ready(settings: Settings) -> str:
    """Verify configured LLM provider has valid local/remote configuration."""
    if settings.llm_provider == "mock":
        return "mock"
    if settings.llm_provider == "ollama":
        settings.validate_llm_privacy()
        return "ollama"
    if settings.llm_provider == "openai_compat":
        if not settings.llm_base_url:
            raise ValueError("LLM_BASE_URL is required for openai_compat provider")
        settings.validate_llm_privacy()
        return "openai_compat"
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")


@router.get("/healthz", response_model=HealthResponse)
def healthz(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Return service liveness status."""
    return HealthResponse(status="ok", env=settings.env, version="1.0.0")


@router.get("/readyz", response_model=ReadyResponse)
def readyz(settings: Settings = Depends(get_app_settings)) -> ReadyResponse:
    """Verify database connectivity and LLM provider configuration."""
    try:
        check_database_ready(settings)
    except Exception as exc:
        raise AppError(503, "DB_NOT_READY", "Database connection failed") from exc

    try:
        provider_status = _check_llm_provider_ready(settings)
    except ValueError as exc:
        raise AppError(503, "LLM_NOT_READY", str(exc)) from exc

    return ReadyResponse(
        status="ready",
        database="ok",
        llm_provider=provider_status,
    )
