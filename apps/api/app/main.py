"""InterviewX FastAPI application factory and entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import auth, dev, health, interviews, meta, reports, resumes
from app.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.core.middleware import RequestIdAndSecurityMiddleware
from app.core.observability import init_observability
from app.core.rate_limit import register_rate_limiter
from app.db.session import init_db

logger = get_logger("app.main")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the InterviewX FastAPI application."""
    cfg = settings or get_settings()
    configure_logging()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        cfg.validate_runtime()
        init_db(cfg)
        init_observability(cfg)
        logger.info("api_startup", env=cfg.env, llm_provider=cfg.llm_provider)
        yield
        logger.info("api_shutdown", env=cfg.env)

    application = FastAPI(
        title="InterviewX API",
        description="Resume-based AI Interview and Evaluation Platform",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.state.settings = cfg

    register_rate_limiter(application, cfg)
    application.add_middleware(RequestIdAndSecurityMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)

    api_v1 = APIRouter(prefix="/api/v1")
    api_v1.include_router(health.router)
    api_v1.include_router(auth.router)
    api_v1.include_router(resumes.router)
    api_v1.include_router(interviews.router)
    api_v1.include_router(reports.router)
    api_v1.include_router(meta.router)
    api_v1.include_router(dev.router)

    application.include_router(api_v1)
    application.include_router(health.router)

    return application


app = create_app()
