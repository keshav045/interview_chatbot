"""Pydantic schemas for rubric scoring and deterministic delivery metrics (Appendix A)."""

from typing import Optional

from pydantic import BaseModel, Field


class DimScore(BaseModel):
    """Single rubric dimension score with verbatim quote evidence."""

    score: int = Field(ge=1, le=5)
    evidence: str = Field(max_length=300)
    reason: str = Field(max_length=300)


class JudgeResult(BaseModel):
    """Structured rubric judgment returned by the LLM judge."""

    clarity: DimScore
    depth: DimScore
    relevance: DimScore
    strengths: list[str] = Field(max_length=3)
    weaknesses: list[str] = Field(max_length=3)
    followup: Optional[str] = None


class DeliveryMetrics(BaseModel):
    """Deterministic voice delivery proxy metrics (Appendix A & D)."""

    words: int
    duration_s: float
    words_per_minute: float
    filler_rate: float
    hedge_rate: float
    pause_count_long: int
    response_latency_s: Optional[float] = None
    confidence_score: Optional[int] = Field(None, ge=1, le=5)
