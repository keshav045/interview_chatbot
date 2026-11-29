"""Unit tests for Phase 5 judge protocol, delivery metrics, aggregation, and eval suite."""

from app.config import Settings
from app.llm.base import LLMResult
from app.schemas.resume import ResumeProfile
from app.services.aggregator import aggregate_interview_scores, compute_answer_score
from app.services.delivery_metrics import compute_delivery_metrics
from app.services.judge import judge_answer_full, run_answer_gate_checks
from app.services.role_loader import load_role_profile
from evals.judge_eval.run_eval import run_judge_evaluation


def test_gate_checks_catch_short_gibberish_and_echo() -> None:
    """Gate checks catch <15 words, gibberish, and question echo without calling LLM."""
    assert run_answer_gate_checks("What is RAG?", "Short answer.") == "too_short"
    assert (
        run_answer_gate_checks(
            "What is RAG?",
            "xkcd qwrty plmnb zxcvb asdfg qwert yuiop zxcvb nmklp qazwsx edcrfv tgb yhn ujm ikolp",
        )
        == "gibberish"
    )
    q = "Why did you choose pgvector over FAISS in your multi tenant RAG system?"
    assert run_answer_gate_checks(q, q) == "echo"


def test_evidence_unverified_retries_once_and_caps_dimension_at_3() -> None:
    """If LLM invents evidence not in answer after retry, cap that dimension at 3."""
    import json

    class _HallucinatedEvidenceProvider:
        def generate(self, messages, **kwargs) -> LLMResult:
            return LLMResult(
                text=json.dumps(
                    {
                        "clarity": {"score": 5, "evidence": "never said this sentence", "reason": "good"},
                        "depth": {"score": 5, "evidence": "We used pgvector", "reason": "deep"},
                        "relevance": {"score": 5, "evidence": "tenant filtering", "reason": "on topic"},
                        "strengths": ["Clear"],
                        "weaknesses": [],
                        "followup": None,
                    }
                ),
                model="hallucinator",
            )

    cfg = Settings(_env_file=None, judge_runs=1)
    c, d, r, ev, _, _, _, _, _, flags = judge_answer_full(
        question_text="Why pgvector?",
        answer_text="We used pgvector because we needed tenant filtering and SQL transactions across fifteen words minimum here.",
        expected_topics=["pgvector"],
        resume_excerpt="",
        provider=_HallucinatedEvidenceProvider(),
        settings=cfg,
    )
    assert c == 3
    assert d == 5
    assert r == 5
    assert ev["clarity"] == ""
    assert "evidence_unverified" in flags


def test_multi_run_judge_triggers_third_tiebreaker_when_runs_differ_by_more_than_1() -> None:
    """When run 1 and run 2 differ by >1 point, judge runs a 3rd time and returns median."""
    import json

    class _DisagreeProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, **kwargs) -> LLMResult:
            self.calls += 1
            scores = {1: 2, 2: 5, 3: 4}[self.calls]
            return LLMResult(
                text=json.dumps(
                    {
                        "clarity": {"score": scores, "evidence": "We used pgvector", "reason": "ok"},
                        "depth": {"score": scores, "evidence": "We used pgvector", "reason": "ok"},
                        "relevance": {"score": scores, "evidence": "We used pgvector", "reason": "ok"},
                        "strengths": ["Good"],
                        "weaknesses": [],
                        "followup": None,
                    }
                ),
                model="disagree",
            )

    cfg = Settings(_env_file=None, judge_runs=2)
    c, d, r, _, _, _, _, _, run_count, _ = judge_answer_full(
        question_text="Why pgvector?",
        answer_text="We used pgvector because relational tenant filters and HNSW index bounds kept p95 latency low.",
        expected_topics=["pgvector"],
        resume_excerpt="",
        provider=_DisagreeProvider(),
        settings=cfg,
    )
    assert run_count == 3
    assert (c, d, r) == (4, 4, 4)


def test_delivery_metrics_and_aggregation_formulas() -> None:
    """Verify Appendix D delivery penalties and Section 11.4 null/non-null weights."""
    m = compute_delivery_metrics(
        text="Um actually maybe I think we used pgvector because it supports SQL filtering",
        duration_s=30.0,
        long_pauses=3,
        latency_s=9.0,
    )
    assert m.words == 13
    assert m.filler_rate > 10.0
    assert m.hedge_rate > 3.0
    assert m.confidence_score == 1

    # Text-only (confidence=None) weight redistribution: 0.4375*4 + 0.3125*4 + 0.25*4 = 4.0 -> 75.0
    s15, s100 = compute_answer_score(4, 4, 4, confidence=None)
    assert s15 == 4.0
    assert s100 == 75.0

    # Full weights: 0.35*5 + 0.25*4 + 0.20*4 + 0.20*3 = 4.15 -> 78.75
    s15_v, s100_v = compute_answer_score(4, 5, 4, confidence=3)
    assert s15_v == 4.15
    assert s100_v == 78.75

    profile = ResumeProfile(skills=["Python", "FastAPI", "SQL", "Docker", "Git"])
    role = load_role_profile("genai_engineer")
    agg = aggregate_interview_scores(
        [
            {"clarity": 4, "depth": 4, "relevance": 4, "confidence": None, "type": "resume", "competency": "rag_systems"},
            {"clarity": 5, "depth": 5, "relevance": 5, "confidence": None, "type": "technical", "competency": "rag_systems"},
        ],
        profile,
        role,
    )
    assert agg["skills"]["matched"] == ["Python", "FastAPI", "SQL", "Docker", "Git"]
    assert agg["skills"]["missing"] == ["LLM APIs", "Vector databases"]
    assert agg["overall"]["role_fit_score"] > 70


def test_judge_eval_pipeline_passes_targets_with_mock_provider() -> None:
    """Pipeline smoke test on synthetic rows (excluded from headline quality metrics)."""
    summary = run_judge_evaluation(limit=None, write_report=False, include_synthetic=True)
    assert int(summary["pair_count"]) >= 40  # type: ignore[arg-type]
    sp = summary["judge_spearman"]
    assert float(sp["clarity"]) >= 0.6  # type: ignore[index]
    assert float(sp["depth"]) >= 0.6  # type: ignore[index]
    assert float(sp["relevance"]) >= 0.6  # type: ignore[index]
    assert float(summary["within_1_point_pct"]) >= 85.0  # type: ignore[arg-type]
    assert float(summary["repeat_run_sd"]) <= 0.5  # type: ignore[arg-type]
    assert int(summary["adversarial_failures"]) == 0  # type: ignore[arg-type]
