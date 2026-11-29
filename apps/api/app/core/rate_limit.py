"""Rate-limiting configuration helper (extended with slowapi in Phase 9)."""

from app.config import get_settings


def get_rate_limit_default() -> str:
    """Return configured default rate limit string."""
    return get_settings().rate_limit_default
