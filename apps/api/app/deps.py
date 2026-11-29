"""FastAPI dependency providers for settings, DB sessions, and authenticated users."""

from collections.abc import Generator

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.errors import AppError
from app.db.models import User
from app.db.session import get_db
from app.security import decode_access_token

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    """Return active application Settings from app.state or cached env."""
    state_cfg = getattr(request.app.state, "settings", None)
    if isinstance(state_cfg, Settings):
        return state_cfg
    return get_settings()


def get_db_session(
    settings: Settings = Depends(get_app_settings),
) -> Generator[Session, None, None]:
    """Dependency yielding a SQLAlchemy session for the active app settings."""
    yield from get_db(settings)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> User:
    """Authenticate Bearer JWT and load User from the database."""
    if credentials is None or not credentials.credentials:
        raise AppError(401, "UNAUTHORIZED", "Authentication credentials required.")
    payload = decode_access_token(credentials.credentials, settings=settings)
    user_id = str(payload["sub"])
    user = db.get(User, user_id)
    if user is None:
        raise AppError(401, "UNAUTHORIZED", "Authenticated account not found.")
    return user
