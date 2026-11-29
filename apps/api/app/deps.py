"""FastAPI dependency providers for settings and database sessions."""

from collections.abc import Generator

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.session import get_db


def get_app_settings() -> Settings:
    """Dependency wrapper around cached application Settings."""
    return get_settings()


def get_db_session() -> Generator[Session, None, None]:
    """Dependency yielding a SQLAlchemy session."""
    yield from get_db()
