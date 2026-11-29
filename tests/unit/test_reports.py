"""Unit and endpoint tests for Phase 7 evaluation reports, coach validation, and PDF export."""

import io
import json
import time
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy import func, select

from app.config import Settings
from app.db.models import Interview, Report
from app.db.session import create_db_engine, create_session_factory
from app.llm.base import LLMResult
from app.main import create_app
from app.schemas.report import ActionItem, CoachOutput, ReportPayload
from app.services.report_builder import build_and_store_report, validate_coach_output


def _build_resume_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    lines = [
        "Jordan Patel",
        "GenAI Engineer",
        "Skills: Python, FastAPI, SQL, pgvector, Git, LLM APIs",
        "Projects:",
        "Support RAG Copilot: Built hybrid retrieval with pgvector and FastAPI with p95 < 180ms.",
        "Experience:",
        "Software Engineer at DataCraft (2023 - 2025): Built async APIs and PostgreSQL pipelines.",
    ]
    y = 750
    for ln in lines:
        c.drawString(50, y, ln)
        y -= 18
    c.showPage()
    c.save()
    return buf.getvalue()


def _make_client(tmp_path: Path) -> tuple[TestClient, Settings]:
    cfg = Settings(
        _env_file=None,
        env="dev",
        database_url=f"sqlite:///{tmp_path / 'report_test.db'}",
        storage_dir=str(tmp_path / "storage"),
        llm_provider="mock",
    )
    return TestClient(create_app(cfg)), cfg


class _BadThenGoodCoachProvider:
    """Stub LLM returning generic unlinked advice on call 1 and linked advice on call 2."""

    model_name = "stub-coach"

    def __init__(self) -> None:
        self.calls = 0

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, object] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout_s: float = 30.0,
    ) -> LLMResult:
        del messages, json_schema, temperature, max_tokens, timeout_s
        self.calls += 1
        if self.calls == 1:
            bad = {
                "strengths": ["Good effort overall."],
                "gaps": ["You should practice more."],
                "action_plan": [
                    {
                        "day": 1,
                        "task": "Practice more coding.",
                        "linked_question_idx": None,
                        "done_when": "Feel better about interviews.",
                    }
                ],
            }
            return LLMResult(text=json.dumps(bad), model="stub-coach", usage={}, latency_ms=1.0)
        good = {
            "strengths": ["Q1: Explained pgvector filtering trade-offs clearly."],
            "gaps": ["Missing Docker knowledge across Q2 architecture answers."],
            "action_plan": [
                {
                    "day": 1,
                    "task": "Write a 2-minute walkthrough of Docker multi-stage builds for Q2.",
                    "linked_question_idx": 2,
                    "done_when": "Dockerfile builds cleanly with non-root user check passing.",
                }
            ],
        }
        return LLMResult(text=json.dumps(good), model="stub-coach", usage={}, latency_ms=1.0)


def test_coach_validation_rejects_generic_and_unlinked_items() -> None:
    """validate_coach_output flags generic advice ('practice more') and missing Q/skill links."""
    bad = CoachOutput(
        strengths=["Communicated clearly overall."],
        gaps=["Needs to practice more every day."],
        action_plan=[
            ActionItem(
                day=1,
                task="Do general studying this weekend.",
                linked_question_idx=None,
                done_when="Feel confident before monday.",
            )
        ],
    )
    errors = validate_coach_output(
        bad,
        valid_q_indices=[1, 2, 3],
        missing_skills=["Docker"],
        matched_skills=["Python", "FastAPI"],
    )
    assert len(errors) == 3

    good = CoachOutput(
        strengths=["Q1: Clearly justified pgvector indexing trade-offs using FastAPI."],
        gaps=["Missing required skill Docker in deployment architecture."],
        action_plan=[
            ActionItem(
                day=1,
                task="Containerize sample FastAPI service with Docker.",
                linked_question_idx=None,
                done_when="docker build succeeds and healthcheck passes.",
            )
        ],
    )
    assert (
        validate_coach_output(
            good,
            valid_q_indices=[1, 2, 3],
            missing_skills=["Docker"],
            matched_skills=["Python", "FastAPI"],
        )
        == []
    )


def test_coach_repairs_generic_output_via_retry_or_fallback(tmp_path: Path) -> None:
    """Report builder rejects generic initial coach output and verifies linked final advice."""
    client, cfg = _make_client(tmp_path)
    with client:
        token = client.post("/api/v1/auth/guest").json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        resume_id = client.post(
            "/api/v1/resumes",
            headers=headers,
            files={"file": ("jordan.pdf", _build_resume_pdf(), "application/pdf")},
        ).json()["resume_id"]
        iv = client.post(
            "/api/v1/interviews",
            headers=headers,
            json={"resume_id": resume_id, "role": "genai_engineer", "level": "junior", "num_questions": 3},
        ).json()
        iv_id = iv["interview_id"]
        q = iv["question"]
        # Submit 1 answer, finish early
        client.post(
            f"/api/v1/interviews/{iv_id}/answers",
            headers=headers,
            json={
                "question_id": q["id"],
                "text": (
                    "We used pgvector instead of standalone vector databases because ACID metadata "
                    "filtering lowered p95 query latency under concurrent load."
                ),
                "duration_s": 30,
            },
        )

    engine = create_db_engine(cfg)
    factory = create_session_factory(engine)
    db = factory()
    try:
        # Delete any prebuilt report row so we can exercise _BadThenGoodCoachProvider directly
        old_rep = db.scalar(select(Report).where(Report.interview_id == iv_id))
        if old_rep is not None:
            db.delete(old_rep)
            db.commit()

        stub = _BadThenGoodCoachProvider()
        payload, pdf_path = build_and_store_report(db, interview_id=iv_id, settings=cfg, provider=stub)
        assert stub.calls == 2
        assert payload.action_plan[0].linked_question_idx == 2
        assert pdf_path.exists()
    finally:
        db.close()
        engine.dispose()


def test_report_generation_json_pdf_idempotency_and_status_codes(tmp_path: Path) -> None:
    """Completed interview yields valid ReportPayload + multi-page PDF <=30s, idempotent, with 202/403/409."""
    client, cfg = _make_client(tmp_path)

    with client:
        headers_a = {"Authorization": f"Bearer {client.post('/api/v1/auth/guest').json()['access_token']}"}
        headers_b = {"Authorization": f"Bearer {client.post('/api/v1/auth/guest').json()['access_token']}"}

        resume_id = client.post(
            "/api/v1/resumes",
            headers=headers_a,
            files={"file": ("jordan.pdf", _build_resume_pdf(), "application/pdf")},
        ).json()["resume_id"]

        create_res = client.post(
            "/api/v1/interviews",
            headers=headers_a,
            json={
                "resume_id": resume_id,
                "role": "genai_engineer",
                "level": "junior",
                "mode": "text",
                "num_questions": 3,
            },
        )
        assert create_res.status_code == 201
        iv_id = create_res.json()["interview_id"]
        current_q = create_res.json()["question"]

        # Unfinished interview report -> 409
        assert client.get(f"/api/v1/interviews/{iv_id}/report", headers=headers_a).status_code == 409
        assert client.get(f"/api/v1/interviews/{iv_id}/report.pdf", headers=headers_a).status_code == 409

        start_t = time.perf_counter()
        while current_q is not None:
            ans = client.post(
                f"/api/v1/interviews/{iv_id}/answers",
                headers=headers_a,
                json={
                    "question_id": current_q["id"],
                    "text": (
                        "We chose pgvector over separate vector stores because relational tenant filters "
                        "and index benchmarks showed lower p95 latency and simpler ACID transactions."
                    ),
                    "duration_s": 40,
                },
            )
            assert ans.status_code == 200
            current_q = None if ans.json()["done"] else ans.json()["next_question"]

        elapsed = time.perf_counter() - start_t
        assert elapsed < 30.0

        # Owner fetch JSON report
        rep_resp = client.get(f"/api/v1/interviews/{iv_id}/report", headers=headers_a)
        assert rep_resp.status_code == 200
        payload = ReportPayload.model_validate(rep_resp.json())
        assert payload.disclaimer == "Practice feedback only. Not a hiring decision."
        assert payload.dimensions.confidence is None  # Text-only mode
        assert len(payload.questions) >= 3
        assert validate_coach_output(
            CoachOutput(
                strengths=payload.strengths,
                gaps=payload.gaps,
                action_plan=payload.action_plan,
            ),
            valid_q_indices=[q.idx for q in payload.questions],
            missing_skills=payload.skills.missing,
            matched_skills=payload.skills.matched,
        ) == []

        # IDOR check on JSON & PDF endpoints
        assert client.get(f"/api/v1/interviews/{iv_id}/report", headers=headers_b).status_code == 403
        assert client.get(f"/api/v1/interviews/{iv_id}/report.pdf", headers=headers_b).status_code == 403

        # PDF download check
        pdf_resp = client.get(f"/api/v1/interviews/{iv_id}/report.pdf", headers=headers_a)
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"].startswith("application/pdf")
        assert pdf_resp.content.startswith(b"%PDF-")

        with pymupdf.open(stream=pdf_resp.content, filetype="pdf") as doc:
            assert len(doc) >= 4
            full_pdf_text = "\n".join(page.get_text() for page in doc)
        assert "InterviewX Evaluation Report" in full_pdf_text
        assert "Practice feedback only. Not a hiring decision." in full_pdf_text
        assert "7-Day Action Plan" in full_pdf_text

        # Test HTTP 202 when interview is in 'scoring' without Report row yet, and idempotency
        engine = create_db_engine(cfg)
        factory = create_session_factory(engine)
        db = factory()
        try:
            row_count = int(db.scalar(select(func.count()).select_from(Report)) or 0)
            assert row_count == 1
            # Calling build_and_store_report again is idempotent
            payload2, pdf_path2 = build_and_store_report(db, interview_id=iv_id, settings=cfg)
            assert payload2.generated_at == payload.generated_at
            assert pdf_path2.exists()
            assert int(db.scalar(select(func.count()).select_from(Report)) or 0) == 1

            # Create a second scoring-state check by clearing report row temporarily
            rep_row = db.scalar(select(Report).where(Report.interview_id == iv_id))
            assert rep_row is not None
            iv_row = db.get(Interview, iv_id)
            assert iv_row is not None
            db.delete(rep_row)
            iv_row.status = "scoring"
            db.commit()

            pending_json = client.get(f"/api/v1/interviews/{iv_id}/report", headers=headers_a)
            assert pending_json.status_code == 202
            assert pending_json.json()["status"] == "scoring"

            pending_pdf = client.get(f"/api/v1/interviews/{iv_id}/report.pdf", headers=headers_a)
            assert pending_pdf.status_code == 202
        finally:
            db.close()
            engine.dispose()
