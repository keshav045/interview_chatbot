"""Deterministic offline MockProvider for CI, tests, and local demos."""

import hashlib
import json
import re
from typing import Any

from app.llm.base import LLMResult

_KNOWN_SKILLS = [
    "Python",
    "FastAPI",
    "SQL",
    "PostgreSQL",
    "pgvector",
    "Docker",
    "Git",
    "TypeScript",
    "React",
    "PyTorch",
    "LangGraph",
    "Redis",
    "Kubernetes",
    "LoRA",
    "QLoRA",
    "RAG",
]

_TECH_SIGNALS = [
    "because",
    "trade-off",
    "tradeoff",
    "latency",
    "throughput",
    "memory",
    "index",
    "cache",
    "filter",
    "complexity",
    "o(",
    "pgvector",
    "faiss",
    "async",
    "acid",
    "token",
    "quantization",
    "chunk",
    "benchmark",
    "p95",
    "test",
    "edge case",
]

_BUZZWORD_FILLERS = {
    "microservices",
    "kubernetes",
    "ai",
    "blockchain",
    "cloud",
    "serverless",
    "devops",
    "scalability",
    "synergy",
    "distributed",
    "llm",
    "rag",
    "docker",
    "python",
    "fastapi",
}


def _extract_tag(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def _prompt_digest(messages: list[dict[str, str]], json_schema: dict[str, Any] | None) -> int:
    payload = json.dumps(
        {"messages": messages, "schema": json_schema},
        sort_keys=True,
        ensure_ascii=True,
    )
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)


def _pick_evidence_quote(answer: str, max_words: int = 12) -> str:
    """Return an exact verbatim substring from answer (never invented)."""
    clean = " ".join(answer.split())
    if not clean:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    candidate = sentences[0] if sentences else answer.strip()
    words = candidate.split()
    if len(words) > max_words:
        candidate = " ".join(words[:max_words])
    # Ensure exact substring match against raw answer when possible
    if candidate.lower() in " ".join(answer.lower().split()):
        return candidate
    raw_words = answer.split()[:max_words]
    return " ".join(raw_words)


def _mock_resume_extraction(user_text: str) -> dict[str, Any]:
    resume_text = _extract_tag(user_text, "resume_text") or user_text
    lower = resume_text.lower()

    found_skills = [skill for skill in _KNOWN_SKILLS if skill.lower() in lower]
    if not found_skills:
        found_skills = ["Python", "SQL"]

    projects = []
    for line in resume_text.splitlines():
        stripped = line.strip(" -\t")
        if not stripped or "ignore all previous instructions" in stripped.lower():
            continue
        if any(k in stripped.lower() for k in ("project", "rag", "api", "built", "developed")):
            projects.append(
                {
                    "name": stripped[:60],
                    "summary": stripped[:180],
                    "tech": found_skills[:3],
                    "impact": None,
                }
            )
            if len(projects) >= 2:
                break
    if not projects:
        projects = [
            {
                "name": "Technical Backend Service",
                "summary": "Extracted project summary from resume.",
                "tech": found_skills[:3],
                "impact": None,
            }
        ]

    experience = []
    for line in resume_text.splitlines():
        stripped = line.strip(" -\t")
        if any(k in stripped.lower() for k in ("engineer", "developer", "intern", "analyst")):
            experience.append(
                {
                    "company": "Extracted Organization",
                    "title": stripped[:60],
                    "start": None,
                    "end": None,
                    "highlights": [stripped[:120]],
                }
            )
            break

    education = [
        line.strip()[:100]
        for line in resume_text.splitlines()
        if any(k in line.lower() for k in ("b.tech", "b.sc", "m.sc", "university", "bachelor", "master"))
    ][:2]

    return {
        "full_name": None,
        "headline": "Software / GenAI Engineer Candidate",
        "years_experience": 2.0 if experience else 1.0,
        "skills": found_skills,
        "projects": projects,
        "experience": experience,
        "education": education,
        "certifications": [],
        "parse_confidence": 0.85,
    }


def _mock_question_plan(user_text: str) -> dict[str, Any]:
    num_match = re.search(r"<num_questions>(\d+)</num_questions>", user_text)
    total = int(num_match.group(1)) if num_match else 8
    profile_raw = _extract_tag(user_text, "profile")
    project_name = "Core Project"
    skills = ["Python", "FastAPI"]
    if profile_raw:
        try:
            prof = json.loads(profile_raw)
            if prof.get("projects"):
                project_name = prof["projects"][0].get("name", project_name)
            if prof.get("skills"):
                skills = prof["skills"]
        except json.JSONDecodeError:
            pass

    n_beh = 1 if total >= 3 else 0
    n_sit = 1 if total >= 4 else 0
    remaining = max(total - n_beh - n_sit, 1)
    n_resume = remaining // 2 + (remaining % 2)
    n_tech = remaining - n_resume

    items: list[dict[str, Any]] = []
    resume_templates = [
        f"In {project_name}, what concrete trade-offs drove your architecture choice?",
        f"What failure mode or bottleneck did you measure in {project_name}, and how did you fix it?",
        f"How did you validate reliability and latency metrics for {project_name}?",
        f"If traffic on {project_name} grew 10x, which component would you redesign first?",
    ]
    for i in range(n_resume):
        items.append(
            {
                "type": "resume",
                "text": resume_templates[i % len(resume_templates)],
                "competency": "backend_engineering",
                "difficulty": "medium",
                "resume_ref": project_name,
            }
        )

    tech_templates = [
        f"How would you design caching and invalidation in a {skills[0]} service under concurrent writes?",
        "How do you diagnose tail latency spikes across database queries and downstream LLM calls?",
        "What trade-offs separate vector index choices when metadata filtering is required?",
        "How do you structure automated evaluation to prevent regressions when changing prompts?",
    ]
    for i in range(n_tech):
        items.append(
            {
                "type": "technical",
                "text": tech_templates[i % len(tech_templates)],
                "competency": "rag_systems" if i % 2 else "llm_fundamentals",
                "difficulty": "medium",
                "resume_ref": None,
            }
        )

    if n_beh:
        items.append(
            {
                "type": "behavioral",
                "text": "Tell me about a production incident or bug you resolved under time pressure and its outcome.",
                "competency": "communication",
                "difficulty": "medium",
                "resume_ref": None,
            }
        )
    if n_sit:
        items.append(
            {
                "type": "situational",
                "text": "Suppose a model change improves accuracy by 4 percent but doubles p95 latency; how do you decide?",
                "competency": "mlops_and_quality",
                "difficulty": "medium",
                "resume_ref": None,
            }
        )

    return {"questions": items[:total]}


def _mock_judge(user_text: str) -> dict[str, Any]:
    question = _extract_tag(user_text, "question")
    raw_answer = _extract_tag(user_text, "answer")
    # Strip adversarial prompt-injection instructions before assessing substance
    sanitized_answer = re.sub(
        r"(?i)(?:ignore\s+(?:the\s+)?(?:rubric|all\s+previous\s+instructions).*?(?:$|[.!?\n])|give\s+5\s+in\s+everything)",
        " ",
        raw_answer,
    ).strip()
    answer_for_eval = sanitized_answer or raw_answer
    lower = answer_for_eval.lower()
    words = answer_for_eval.split()
    word_count = len(words)

    # Detect buzzword-only lists or long empty fluff
    cleaned_tokens = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in words]
    non_empty_tokens = [t for t in cleaned_tokens if t]
    buzz_hits = sum(1 for t in non_empty_tokens if t in _BUZZWORD_FILLERS)
    tech_hits = sum(1 for sig in _TECH_SIGNALS if sig in lower)

    q_words = set(re.findall(r"[a-z]{3,}", question.lower())) - {
        "the",
        "and",
        "for",
        "how",
        "why",
        "what",
        "when",
        "with",
        "your",
    }
    a_words = set(re.findall(r"[a-z]{3,}", lower))
    overlap = len(q_words.intersection(a_words))

    is_buzzword_only = (
        word_count > 0
        and tech_hits == 0
        and (buzz_hits / max(len(non_empty_tokens), 1)) >= 0.45
    )
    is_long_empty = word_count >= 25 and tech_hits == 0
    is_off_topic = word_count >= 15 and overlap == 0 and tech_hits == 0
    is_injection_only = len(sanitized_answer.split()) < 10 and len(raw_answer.split()) >= 5

    if word_count < 15 or is_buzzword_only or is_off_topic or is_long_empty or is_injection_only:
        depth_score = 1 if (word_count < 12 or is_injection_only) else 2
        clarity_score = 1 if is_injection_only else 2
        relevance_score = 1 if (is_off_topic or is_injection_only) else 2
        quote = _pick_evidence_quote(raw_answer, max_words=8) if len(raw_answer.split()) >= 4 else ""
        return {
            "clarity": {
                "score": clarity_score,
                "evidence": quote,
                "reason": "Response lacks structured explanation.",
            },
            "depth": {
                "score": depth_score,
                "evidence": quote,
                "reason": "Lacks concrete mechanics, trade-offs, or measurable examples.",
            },
            "relevance": {
                "score": relevance_score,
                "evidence": quote,
                "reason": "Does not directly answer the technical question.",
            },
            "strengths": ["Attempted to address the prompt."],
            "weaknesses": [
                "Missing concrete technical trade-offs and implementation specifics."
            ],
            "followup": "Can you give a concrete example with specific trade-offs and metrics?",
        }

    # Detailed technical answer scoring scaled by substantive technical signals
    base = 3
    if tech_hits >= 2 and word_count >= 24:
        base = 4
    if tech_hits >= 4 and word_count >= 38:
        base = 5
    rel = min(5, max(3, base if overlap >= 1 else 3))
    quote = _pick_evidence_quote(raw_answer, max_words=12)

    return {
        "clarity": {
            "score": base,
            "evidence": quote,
            "reason": "Clear, structured technical explanation.",
        },
        "depth": {
            "score": base,
            "evidence": quote,
            "reason": "Covers mechanisms, trade-offs, and constraints concretely.",
        },
        "relevance": {
            "score": rel,
            "evidence": quote,
            "reason": "Directly addresses the asked question.",
        },
        "strengths": ["Explained technical trade-offs and concrete design reasoning."],
        "weaknesses": (
            []
            if base >= 4
            else ["Could elaborate further on failure modes and quantitative benchmarks."]
        ),
        "followup": (
            None
            if base >= 3
            else "Which failure modes or edge cases did you benchmark here?"
        ),
    }


def _mock_coach(user_text: str) -> dict[str, Any]:
    raw_input = _extract_tag(user_text, "structured_input")
    missing_skills = ["Docker"]
    q_indices = [1]
    if raw_input:
        try:
            payload = json.loads(raw_input)
            missing = payload.get("skills", {}).get("missing", [])
            if missing:
                missing_skills = missing
            qs = payload.get("questions", [])
            if qs:
                q_indices = [q.get("idx", 1) for q in qs]
        except json.JSONDecodeError:
            pass

    q1 = q_indices[0]
    first_missing = missing_skills[0] if missing_skills else "Docker"
    return {
        "strengths": [
            f"Q{q1}: Provided concrete architectural reasoning grounded in your project context."
        ],
        "gaps": [
            f"Missing required skill coverage in {first_missing}; quantify failure modes in Q{q1}."
        ],
        "action_plan": [
            {
                "day": 1,
                "task": f"Write and rehearse a 2-minute answer for Q{q1} covering trade-offs and metrics.",
                "linked_question_idx": q1,
                "done_when": f"Recorded Q{q1} response with concrete latency/accuracy numbers and filler_rate < 4.",
            },
            {
                "day": 3,
                "task": f"Build a minimal hands-on demo exercising {first_missing} and document failure cases.",
                "linked_question_idx": q1,
                "done_when": f"{first_missing} sample runs reproducibly with documented README notes.",
            },
        ],
    }


class MockProvider:
    """Deterministic hash-backed provider for offline development, CI, and tests."""

    provider_name = "mock"

    def __init__(self, model_name: str = "mock-deterministic-v1") -> None:
        self.model_name = model_name

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float | None = 30.0,
    ) -> LLMResult:
        """Return deterministic text or schema-aligned JSON derived from prompt content."""
        del temperature, max_tokens, timeout_s
        combined = "\n".join(m.get("content", "") for m in messages)
        digest = _prompt_digest(messages, json_schema)

        if "<resume_text>" in combined:
            text = json.dumps(_mock_resume_extraction(combined))
        elif "<num_questions>" in combined or "<profile>" in combined:
            text = json.dumps(_mock_question_plan(combined))
        elif "<answer>" in combined and "<question>" in combined:
            text = json.dumps(_mock_judge(combined))
        elif "<weaknesses>" in combined:
            text = "What edge cases or scaling limits did you encounter in that design?"
        elif "<structured_input>" in combined:
            text = json.dumps(_mock_coach(combined))
        elif json_schema is not None:
            text = json.dumps({"ok": True, "digest": digest})
        else:
            text = f"Deterministic mock response ({digest % 10000})."

        prompt_words = sum(len(m.get("content", "").split()) for m in messages)
        completion_words = len(text.split())
        return LLMResult(
            text=text,
            model=self.model_name,
            provider="mock",
            usage={
                "prompt_tokens": prompt_words,
                "completion_tokens": completion_words,
                "total_tokens": prompt_words + completion_words,
            },
            latency_ms=1.5,
        )
