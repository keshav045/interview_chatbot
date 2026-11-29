"""Development-only observability endpoints (disabled when ENV=prod)."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.config import Settings
from app.core.errors import AppError
from app.core.timing import stage_metrics
from app.deps import get_app_settings

router = APIRouter(prefix="/dev", tags=["dev"])


class StageLatencySummary(BaseModel):
    """Summary percentiles for one measured pipeline stage."""

    count: int
    p50_ms: float
    p95_ms: float
    max_ms: float


class DevMetricsResponse(BaseModel):
    """Per-stage P50/P95 latency metrics across upload, convert, stt, judge, and report."""

    stages: dict[str, StageLatencySummary]


@router.get("/metrics", response_model=DevMetricsResponse)
def get_dev_stage_metrics(
    settings: Settings = Depends(get_app_settings),
) -> DevMetricsResponse:
    """Return P50 and P95 timings per stage in dev; returns 404 when ENV=prod."""
    if settings.is_prod:
        raise AppError(404, "NOT_FOUND", "Endpoint is disabled in production mode.")
    raw = stage_metrics.summary()
    return DevMetricsResponse(
        stages={
            stage: StageLatencySummary(
                count=int(stats["count"]),
                p50_ms=float(stats["p50_ms"]),
                p95_ms=float(stats["p95_ms"]),
                max_ms=float(stats["max_ms"]),
            )
            for stage, stats in raw.items()
        }
    )
