"""Per-IP and per-user rate limiting built on slowapi (Section 15)."""

from contextvars import ContextVar

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from app.config import Settings, get_settings
from app.core.errors import AppError, build_error_response
from app.security import decode_access_token

active_settings_ctx: ContextVar[Settings | None] = ContextVar("active_settings", default=None)


def _current_settings() -> Settings:
    return active_settings_ctx.get() or get_settings()


def rate_limit_key(request: Request) -> str:
    """Identify request by authenticated user_id when present, else client IP address."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header.split(" ", 1)[1].strip()
        if token:
            try:
                payload = decode_access_token(token, settings=_current_settings())
                sub = str(payload.get("sub") or "").strip()
                if sub:
                    return f"user:{sub}"
            except AppError:
                pass
    return f"ip:{get_remote_address(request)}"


def get_rate_limit_default() -> str:
    """Return configured default route rate limit."""
    return _current_settings().rate_limit_default


def get_upload_limit() -> str:
    """Return stricter rate limit for resume/audio upload routes."""
    return _current_settings().rate_limit_upload


def get_llm_limit() -> str:
    """Return stricter rate limit for LLM-backed routes."""
    return _current_settings().rate_limit_llm


def get_auth_limit() -> str:
    """Return per-IP rate limit for login, register, and guest token creation."""
    return _current_settings().rate_limit_auth


limiter = Limiter(
    key_func=rate_limit_key,
    default_limits=[get_rate_limit_default],
    headers_enabled=False,
)


async def _handle_rate_limit_exceeded(
    request: Request, exc: Exception
) -> JSONResponse:
    """Return unified InterviewX error envelope with HTTP 429 on RateLimitExceeded."""
    rid = getattr(request.state, "request_id", "-")
    detail = getattr(exc, "detail", "Too many requests")
    return build_error_response(
        429,
        "RATE_LIMITED",
        f"Rate limit exceeded ({detail}). Please wait before retrying.",
        str(rid),
    )


def register_rate_limiter(app: FastAPI, settings: Settings) -> None:
    """Attach Limiter, SlowAPIMiddleware, and custom 429 error handler to FastAPI."""
    active_settings_ctx.set(settings)
    limiter.reset()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _handle_rate_limit_exceeded)
    app.add_middleware(SlowAPIMiddleware)
