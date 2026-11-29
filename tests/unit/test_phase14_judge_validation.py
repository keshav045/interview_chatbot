"""Unit tests for Addendum Phase 14 (Packages G & H: ablations, topic coverage, bench_models)."""

import json

import httpx
import respx

from app.config import Settings
from app.llm.base import LLMResult
from app.services.judge import judge_answer_full_detailed
from app.services.topic_coverage import compute_topic_coverage, cosine_similarity
from evals.judge_eval.bench_models import (
    build_anchor_train_test_split,
    check_decision_rule,
    select_stratified_subset,
)
from evals.judge_eval.run_eval import DATASET_PATH


class _RepairThenPassProvider:
    provider_name = "mock-probe"

    def __init__(self, *, fail_first: bool = True, per_dim: bool = False) -> None:
        self.fail_first = fail_first
        self.per_dim = per_dim
        self.calls: list[dict[str, object]] = []

    def generate(self, messages, *, json_schema=None, temperature=0.0, max_tokens=800, timeout_s=None):
        self.calls.append({"messages": messages, "json_schema": json_schema})
        if self.per_dim:
            return LLMResult(
                text=json.dumps(
                    {
                        "score": 4,
                        "evidence": "We used pgvector with HNSW indexes",
                        "reason": "Concrete latency and tenant filtering explanation.",
                    }
                ),
                model="test-judge",
                provider="ollama",
            )
        if self.fail_first and len(self.calls) == 1:
            return LLMResult(text="not valid json", model="test-judge", provider="ollama")
        return LLMResult(
            text=json.dumps(
                {
                    "clarity": {"score": 4, "evidence": "We used pgvector with HNSW indexes", "reason": "Clear"},
                    "depth": {"score": 4, "evidence": "We used pgvector with HNSW indexes", "reason": "Deep"},
                    "relevance": {"score": 4, "evidence": "We used pgvector with HNSW indexes", "reason": "Relevant"},
                    "strengths": ["Clear HNSW trade-off"],
                    "weaknesses": [],
                    "followup": None,
                }
            ),
            model="test-judge",
            provider="ollama",
        )


def test_first_try_valid_tracks_repair_and_supports_per_dimension_and_schema_toggle() -> None:
    """Judge tracks schema_valid failures and honors per-dimension + json_schema ablation flags."""
    ans = (
        "We used pgvector with HNSW indexes so relational tenant filters stayed ACID transactional "
        "while keeping p95 latency below 40 ms under benchmark load."
    )
    prov_repaired = _RepairThenPassProvider(fail_first=True)
    res_repaired = judge_answer_full_detailed(
        question_text="Why pgvector?",
        answer_text=ans,
        expected_topics=["pgvector"],
        resume_excerpt="Backend",
        provider=prov_repaired,
        settings=Settings(_env_file=None, judge_runs=1, judge_use_json_schema=False),
        anchor_examples_text="Anchor example 1",
    )
    assert res_repaired.first_try_valid is False
    assert prov_repaired.calls[0]["json_schema"] is None
    assert "Anchor example 1" in str(prov_repaired.calls[0]["messages"][-1]["content"])

    prov_per_dim = _RepairThenPassProvider(fail_first=False, per_dim=True)
    res_per_dim = judge_answer_full_detailed(
        question_text="Why pgvector?",
        answer_text=ans,
        expected_topics=["pgvector"],
        resume_excerpt="Backend",
        provider=prov_per_dim,
        settings=Settings(_env_file=None, judge_runs=1, judge_per_dimension=True),
    )
    assert res_per_dim.first_try_valid is True
    assert len(prov_per_dim.calls) == 3
    assert (res_per_dim.clarity, res_per_dim.depth, res_per_dim.relevance) == (4, 4, 4)


@respx.mock
def test_topic_coverage_embedding_math_and_depth_sanity_cap() -> None:
    """Package H computes cosine coverage via Ollama /api/embed and caps depth <= 3 when < 0.2."""
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0

    # Mock /api/embed returning orthogonal vectors so coverage == 0.0 (< 0.2 -> cap depth at 3)
    respx.post("http://localhost:11434/api/embed").mock(
        return_value=httpx.Response(
            200,
            json={
                "embeddings": [
                    [1.0, 0.0],  # topic 1: HNSW indexing
                    [1.0, 0.0],  # topic 2: latency benchmarks
                    [0.0, 1.0],  # answer sentence 1 (orthogonal)
                ]
            },
        )
    )
    cov_res = compute_topic_coverage(
        ["HNSW indexing", "latency benchmarks"],
        "We discussed general project scheduling without database indexing or latency benchmarks.",
        base_url="http://localhost:11434",
        threshold=0.45,
    )
    assert cov_res.coverage == 0.0
    assert cov_res.missing_topics == ["HNSW indexing", "latency benchmarks"]

    respx.post("http://localhost:11434/api/embed").mock(
        return_value=httpx.Response(
            200,
            json={"embeddings": [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]},
        )
    )
    prov = _RepairThenPassProvider(fail_first=False, per_dim=True)
    cfg = Settings(
        _env_file=None,
        llm_provider="ollama",
        llm_base_url="http://localhost:11434",
        judge_runs=1,
        judge_per_dimension=True,
        enable_topic_coverage=True,
        topic_coverage_threshold=0.45,
    )
    ev = judge_answer_full_detailed(
        question_text="How did you tune vector search?",
        answer_text=(
            "We used pgvector with HNSW indexes across multiple unrelated microservices in production "
            "clusters under concurrent distributed traffic workloads."
        ),
        expected_topics=["HNSW indexing", "latency benchmarks"],
        resume_excerpt="Backend",
        provider=prov,
        settings=cfg,
    )
    assert ev.topic_coverage == 0.0
    assert ev.depth == 3
    assert "low_topic_coverage_cap" in ev.flags


def test_bench_models_stratified_split_and_human_only_decision_rule() -> None:
    """Train anchors never overlap test slice; synthetic runs never report targets met."""
    rows = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    anchors_text, test_rows = build_anchor_train_test_split(rows, anchor_count=10)
    assert len(test_rows) == 35
    for rec in test_rows:
        assert f"Anchor({rec['id']})" not in anchors_text

    subset = select_stratified_subset(rows, 9)
    assert len(subset) == 9
    assert len({r["category"] for r in subset}) == 9

    passing_numbers = {
        "spearman_clarity": 0.8,
        "spearman_depth": 0.75,
        "spearman_relevance": 0.72,
        "within1": 90.0,
        "repeat_sd": 0.2,
        "schema_valid": 99.0,
        "injection_fail": 0,
        "p95_s": 25.0,
    }
    ok_human, _ = check_decision_rule(passing_numbers, is_human_dataset=True)
    ok_synth, reasons_synth = check_decision_rule(passing_numbers, is_human_dataset=False)
    assert ok_human is True
    assert ok_synth is False
    assert "synthetic" in reasons_synth[0].lower()
