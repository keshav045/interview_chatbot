"""Deterministic delivery and confidence proxy metrics (Section 11.2 & Appendix D)."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.schemas.scoring import DeliveryMetrics

_SCORING_CONFIG_PATH = Path(__file__).resolve().parents[1] / "data" / "scoring_config.yaml"


@lru_cache
def load_scoring_config() -> dict[str, Any]:
    """Load delivery thresholds and aggregation weights from scoring_config.yaml."""
    raw = yaml.safe_load(_SCORING_CONFIG_PATH.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def count_phrases(text: str, phrases: list[str]) -> int:
    """Count whole-word/phrase matches in case-insensitive normalized text."""
    normalized = " " + re.sub(r"[^a-z0-9' ]", " ", text.lower()) + " "
    return sum(
        len(re.findall(rf"(?<![a-z]){re.escape(phrase.lower())}(?![a-z])", normalized))
        for phrase in phrases
    )


def compute_delivery_metrics(
    text: str,
    duration_s: float,
    long_pauses: int = 0,
    latency_s: float | None = None,
    *,
    speaking_duration_s: float | None = None,
    include_confidence: bool = True,
) -> DeliveryMetrics:
    """Compute speech rate, filler/hedge rates, pauses, and confidence proxy score (1..5)."""
    cfg = load_scoring_config().get("delivery", {})
    fillers: list[str] = list(cfg.get("fillers", []))
    hedges: list[str] = list(cfg.get("hedges", []))
    thresh = cfg.get("thresholds", {})

    words = max(len(text.split()), 1)
    effective_dur = speaking_duration_s if speaking_duration_s is not None else duration_s
    speaking_min = max(effective_dur, 1.0) / 60.0

    wpm = round(words / speaking_min, 2)
    filler_rate = round(count_phrases(text, fillers) / words * 100.0, 2)
    hedge_rate = round(count_phrases(text, hedges) / words * 100.0, 2)

    confidence_score: int | None = None
    if include_confidence:
        score = 5
        if filler_rate > float(thresh.get("filler_rate_high", 10.0)):
            score -= 2
        elif filler_rate > float(thresh.get("filler_rate_warn", 6.0)):
            score -= 1

        if wpm < float(thresh.get("wpm_min", 90.0)) or wpm > float(thresh.get("wpm_max", 180.0)):
            score -= 1
        if long_pauses >= int(thresh.get("pause_count_long_max", 3)):
            score -= 1
        if hedge_rate > float(thresh.get("hedge_rate_max", 3.0)):
            score -= 1
        if (latency_s or 0.0) > float(thresh.get("response_latency_s_max", 8.0)):
            score -= 1
        confidence_score = max(score, 1)

    return DeliveryMetrics(
        words=words,
        duration_s=round(float(duration_s), 2),
        words_per_minute=wpm,
        filler_rate=filler_rate,
        hedge_rate=hedge_rate,
        pause_count_long=int(long_pauses),
        response_latency_s=round(float(latency_s), 2) if latency_s is not None else None,
        confidence_score=confidence_score,
    )
