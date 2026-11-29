"""Common API schemas shared across endpoints."""

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    """Standard error payload returned for all failed API requests."""

    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    """Top-level error envelope matching the v1 API contract."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Response payload for /healthz liveness probe."""

    status: str
    env: str
    version: str


class ReadyResponse(BaseModel):
    """Response payload for /readyz readiness probe."""

    status: str
    database: str
    llm_provider: str
