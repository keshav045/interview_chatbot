"""Authentication and password security helpers (implemented in Phase 4)."""

from app.config import get_settings


def get_jwt_secret() -> str:
    """Return validated JWT signing secret from settings."""
    return get_settings().resolve_jwt_secret()
