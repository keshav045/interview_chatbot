"""Per-stage latency instrumentation and metadata-only telemetry (Addendum Package E)."""

import math
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager

from app.core.logging import get_logger

_logger = get_logger("app.timing")

STAGES: tuple[str, ...] = ("upload", "convert", "stt", "judge", "report")


class StageMetricsStore:
    """Thread-safe bounded sample store computing P50, P95, and max duration per stage."""

    def __init__(self, maxlen: int = 2000) -> None:
        self._lock = threading.Lock()
        self._samples: dict[str, deque[float]] = {
            stage: deque(maxlen=maxlen) for stage in STAGES
        }

    def record(self, stage: str, duration_ms: float) -> None:
        """Append a single millisecond timing sample for a named pipeline stage."""
        clean_ms = round(max(0.0, float(duration_ms)), 2)
        with self._lock:
            if stage not in self._samples:
                self._samples[stage] = deque(maxlen=2000)
            self._samples[stage].append(clean_ms)

    def reset(self) -> None:
        """Clear all accumulated stage samples cleanly."""
        with self._lock:
            for buf in self._samples.values():
                buf.clear()

    @staticmethod
    def _percentile(sorted_vals: list[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = max(0, min(len(sorted_vals) - 1, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
        return round(sorted_vals[idx], 2)

    def summary(self) -> dict[str, dict[str, float | int]]:
        """Return count, p50_ms, p95_ms, and max_ms for every tracked stage."""
        with self._lock:
            snapshot = {k: list(v) for k, v in self._samples.items()}

        out: dict[str, dict[str, float | int]] = {}
        for stage in STAGES:
            vals = sorted(snapshot.get(stage, []))
            out[stage] = {
                "count": len(vals),
                "p50_ms": self._percentile(vals, 50.0),
                "p95_ms": self._percentile(vals, 95.0),
                "max_ms": round(max(vals), 2) if vals else 0.0,
            }
        return out


stage_metrics = StageMetricsStore()


@contextmanager
def stage_timer(
    stage: str,
    *,
    interview_id: str | None = None,
    question_idx: int | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> Iterator[None]:
    """Measure execution duration of a pipeline stage and log metadata only (never text)."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stage_metrics.record(stage, duration_ms)
        _logger.info(
            "stage_timing",
            stage=stage,
            duration_ms=duration_ms,
            interview_id=interview_id,
            question_idx=question_idx,
            provider=provider,
            model=model,
        )
