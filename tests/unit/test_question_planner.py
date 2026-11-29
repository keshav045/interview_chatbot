"""Unit tests for role loading, question bank fallback, and Jaccard anti-repeat."""

from app.llm.base import LLMProviderError, LLMResult
from app.schemas.resume import Project, ResumeProfile
from app.services.question_planner import plan_interview_questions, token_jaccard
from app.services.role_loader import list_role_profiles, load_role_profile


def test_all_five_role_profiles_load() -> None:
    """All 5 YAML role profiles validate cleanly."""
    roles = list_role_profiles()
    ids = {r.id for r in roles}
    assert {
        "genai_engineer",
        "backend_engineer",
        "ml_engineer",
        "data_scientist",
        "fullstack_engineer",
    }.issubset(ids)


def test_planner_falls_back_to_question_bank_after_two_llm_failures() -> None:
    """Two consecutive LLM errors trigger fallback to curated question_bank.yaml."""

    class _FailProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, **kwargs) -> LLMResult:
            self.calls += 1
            raise LLMProviderError("upstream down")

    failing = _FailProvider()
    profile = ResumeProfile(
        skills=["Python", "FastAPI", "PostgreSQL"],
        projects=[Project(name="Multi-tenant RAG API", tech=["FastAPI", "pgvector"])],
        parse_confidence=0.9,
    )
    role = load_role_profile("genai_engineer")
    questions = plan_interview_questions(profile, role, "junior", 8, failing)
    assert failing.calls == 2
    assert len(questions) == 8
    assert sum(1 for q in questions if q.type == "resume") == 3
    assert sum(1 for q in questions if q.type == "technical") == 3
    assert sum(1 for q in questions if q.type == "behavioral") == 1
    assert sum(1 for q in questions if q.type == "situational") == 1


def test_planner_rejects_high_jaccard_duplicates() -> None:
    """Questions with token Jaccard >= 0.6 to an earlier question are deduplicated."""

    class _DupProvider:
        def generate(self, messages, **kwargs) -> LLMResult:
            import json

            items = [
                {
                    "type": "resume",
                    "text": "In your RAG API project why did you choose pgvector over FAISS?",
                    "competency": "rag_systems",
                    "difficulty": "medium",
                    "resume_ref": "RAG API",
                },
                {
                    "type": "resume",
                    "text": "In your RAG API project why did you pick pgvector over FAISS?",
                    "competency": "rag_systems",
                    "difficulty": "medium",
                    "resume_ref": "RAG API",
                },
            ]
            return LLMResult(text=json.dumps({"questions": items}), model="dup")

    profile = ResumeProfile(
        skills=["Python", "FastAPI"],
        projects=[Project(name="RAG API")],
        parse_confidence=0.9,
    )
    role = load_role_profile("genai_engineer")
    questions = plan_interview_questions(profile, role, "junior", 5, _DupProvider())
    assert len(questions) == 5
    for i in range(len(questions)):
        for j in range(i + 1, len(questions)):
            assert token_jaccard(questions[i].text, questions[j].text) < 0.6
