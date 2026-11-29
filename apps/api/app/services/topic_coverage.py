"""Optional embedding-based topic coverage check for Addendum Package H."""

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import httpx

from app.llm.base import LLMProviderError, LLMRetryableError

_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n;]+")


@dataclass
class TopicCoverageResult:
    """Share of expected rubric topics matched semantically inside the candidate answer."""

    coverage: float
    matched_topics: list[str]
    missing_topics: list[str]
    model: str


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two embedding vectors cleanly."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def ollama_embed_texts(
    texts: list[str],
    *,
    base_url: str = "http://localhost:11434",
    model: str = "nomic-embed-text",
    timeout_s: float = 15.0,
    client: httpx.Client | None = None,
) -> list[list[float]]:
    """Compute dense embeddings via local Ollama /api/embed (or /api/embeddings fallback)."""
    if not texts:
        return []
    root = base_url.rstrip("/")

    def _post(path: str, payload: dict[str, object]) -> httpx.Response:
        if client is not None:
            return client.post(f"{root}{path}", json=payload, timeout=timeout_s)
        with httpx.Client(timeout=timeout_s) as http_client:
            return http_client.post(f"{root}{path}", json=payload)

    try:
        resp = _post("/api/embed", {"model": model, "input": texts})
        if resp.status_code == 404:
            # Older Ollama fallback: single-prompt /api/embeddings
            vectors: list[list[float]] = []
            for item in texts:
                sub = _post("/api/embeddings", {"model": model, "prompt": item})
                if sub.status_code >= 400:
                    raise LLMProviderError(f"Ollama /api/embeddings HTTP {sub.status_code}")
                vectors.append([float(x) for x in sub.json().get("embedding", [])])
            return vectors
        if resp.status_code >= 500 or resp.status_code == 429:
            raise LLMRetryableError(f"Ollama embed transient HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise LLMProviderError(f"Ollama /api/embed HTTP {resp.status_code}")
        raw_vecs = resp.json().get("embeddings", [])
        return [[float(x) for x in vec] for vec in raw_vecs]
    except httpx.HTTPError as exc:
        raise LLMRetryableError(f"Ollama embedding request failed: {exc}") from exc


def compute_topic_coverage(
    expected_topics: Sequence[str],
    answer_text: str,
    *,
    base_url: str = "http://localhost:11434",
    embed_model: str = "nomic-embed-text",
    threshold: float = 0.45,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    client: httpx.Client | None = None,
) -> TopicCoverageResult:
    """Measure semantic coverage of expected topics across answer sentences."""
    clean_topics = [t.strip() for t in expected_topics if t and t.strip()]
    if not clean_topics:
        return TopicCoverageResult(coverage=1.0, matched_topics=[], missing_topics=[], model=embed_model)

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer_text) if len(s.strip()) >= 8]
    if not sentences and answer_text.strip():
        sentences = [answer_text.strip()]
    if not sentences:
        return TopicCoverageResult(
            coverage=0.0,
            matched_topics=[],
            missing_topics=clean_topics,
            model=embed_model,
        )

    batch = [*clean_topics, *sentences]
    if embed_fn is not None:
        vectors = embed_fn(batch)
    else:
        vectors = ollama_embed_texts(batch, base_url=base_url, model=embed_model, client=client)

    if len(vectors) != len(batch):
        raise LLMProviderError("Embedding count mismatch while computing topic coverage.")

    topic_vecs = vectors[: len(clean_topics)]
    sent_vecs = vectors[len(clean_topics) :]

    matched: list[str] = []
    missing: list[str] = []
    for topic, t_vec in zip(clean_topics, topic_vecs, strict=True):
        best_sim = max((cosine_similarity(t_vec, s_vec) for s_vec in sent_vecs), default=0.0)
        if best_sim >= threshold:
            matched.append(topic)
        else:
            missing.append(topic)

    cov = round(len(matched) / len(clean_topics), 4)
    return TopicCoverageResult(
        coverage=cov,
        matched_topics=matched,
        missing_topics=missing,
        model=embed_model,
    )
