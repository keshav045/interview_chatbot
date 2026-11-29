"""Database engine creation and session lifecycle helpers."""

from collections.abc import Generator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings


def create_db_engine(settings: Settings | None = None) -> Engine:
    """Create a SQLAlchemy engine compatible with both SQLite and Postgres."""
    cfg = settings or get_settings()
    connect_args: dict[str, object] = {}
    if cfg.database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(cfg.database_url, connect_args=connect_args, future=True)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return configured Session factory bound to the given engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def check_database_ready(settings: Settings | None = None) -> bool:
    """Execute a lightweight SELECT 1 query to verify DB connectivity."""
    engine = create_db_engine(settings)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    finally:
        engine.dispose()


def get_db(settings: Settings | None = None) -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session."""
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    db = factory()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()
