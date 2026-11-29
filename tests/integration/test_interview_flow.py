"""Integration tests for auth, resume, interview engine, restart survival, and IDOR checks."""

import io
from pathlib import Path

from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.config import Settings
from app.main import create_app


def _build_pdf_bytes() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    lines = [
        "Alex Rivera",
        "GenAI Engineer",
        "Skills: Python, FastAPI, SQL, Docker, pgvector, Git, LLM APIs",
        "Projects:",
        "RAG Assistant: Built multi-tenant retrieval service with pgvector and FastAPI.",
        "Experience:",
        "Backend Engineer at FlowTech (2023 - 2025): Lowered p95 latency by 35 percent.",
        "Education: B.Tech Computer Science",
    ]
    y = 750
    for ln in lines:
        c.drawString(50, y, ln)
        y -= 18
    c.showPage()
    c.save()
    return buf.getvalue()


def _make_client(tmp_path: Path) -> tuple[TestClient, Settings]:
    db_file = tmp_path / "interviewx_int.db"
    cfg = Settings(
        _env_file=None,
        env="dev",
        database_url=f"sqlite:///{db_file}",
        storage_dir=str(tmp_path / "storage"),
        llm_provider="mock",
    )
    app = create_app(cfg)
    return TestClient(app), cfg


def test_full_text_interview_survives_restart_and_blocks_idor(tmp_path: Path) -> None:
    """End-to-end interview survives app restart and enforces strict owner-only access."""
    client, cfg = _make_client(tmp_path)

    with client:
        # 1. Register user A and log in, plus register user B for IDOR checks
        reg_a = client.post(
            "/api/v1/auth/register",
            json={"email": "alice@example.com", "password": "strongpassword123"},
        )
        assert reg_a.status_code == 201
        login_a = client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "strongpassword123"},
        )
        assert login_a.status_code == 200
        headers_a = {"Authorization": f"Bearer {login_a.json()['access_token']}"}

        guest_b = client.post("/api/v1/auth/guest")
        assert guest_b.status_code == 201
        assert guest_b.json()["is_guest"] is True
        headers_b = {"Authorization": f"Bearer {guest_b.json()['access_token']}"}

        # 2. Upload resume and review/update profile
        pdf_bytes = _build_pdf_bytes()
        up_res = client.post(
            "/api/v1/resumes",
            headers=headers_a,
            files={"file": ("alex_resume.pdf", pdf_bytes, "application/pdf")},
        )
        assert up_res.status_code == 201
        resume_id = up_res.json()["resume_id"]
        profile = up_res.json()["profile"]
        profile["skills"].append("Redis")
        put_res = client.put(
            f"/api/v1/resumes/{resume_id}/profile",
            headers=headers_a,
            json=profile,
        )
        assert put_res.status_code == 200
        assert "Redis" in put_res.json()["profile"]["skills"]

        # IDOR check on resume
        assert client.get(f"/api/v1/resumes/{resume_id}", headers=headers_b).status_code == 403
        assert (
            client.delete(f"/api/v1/resumes/{resume_id}", headers=headers_b).status_code == 403
        )

        # 3. Create 4-question interview and answer Q1 with a short/shallow answer -> follow-up
        create_iv = client.post(
            "/api/v1/interviews",
            headers=headers_a,
            json={
                "resume_id": resume_id,
                "role": "genai_engineer",
                "level": "junior",
                "mode": "text",
                "num_questions": 4,
            },
        )
        assert create_iv.status_code == 201
        iv_id = create_iv.json()["interview_id"]
        q1 = create_iv.json()["question"]

        ans1 = client.post(
            f"/api/v1/interviews/{iv_id}/answers",
            headers=headers_a,
            json={"question_id": q1["id"], "text": "We used pgvector.", "duration_s": 12},
        )
        assert ans1.status_code == 200
        assert ans1.json()["done"] is False
        assert ans1.json()["feedback"] is None  # SHOW_LIVE_FEEDBACK=false by default
        next_q = ans1.json()["next_question"]
        assert next_q["type"] == "followup"

        # IDOR check on interview
        assert client.get(f"/api/v1/interviews/{iv_id}", headers=headers_b).status_code == 403
        assert (
            client.post(
                f"/api/v1/interviews/{iv_id}/answers",
                headers=headers_b,
                json={"question_id": next_q["id"], "text": "hijack attempt"},
            ).status_code
            == 403
        )

    # 4. Simulate server restart with a brand-new FastAPI app pointing at the same SQLite DB
    restarted_app = create_app(cfg)
    with TestClient(restarted_app) as client2:
        status_res = client2.get(f"/api/v1/interviews/{iv_id}", headers=headers_a)
        assert status_res.status_code == 200
        assert status_res.json()["status"] == "active"
        current_q = status_res.json()["current_question"]
        assert current_q is not None
        assert current_q["id"] == next_q["id"]

        # Finish remaining questions with substantive technical answers
        while current_q is not None:
            ans = client2.post(
                f"/api/v1/interviews/{iv_id}/answers",
                headers=headers_a,
                json={
                    "question_id": current_q["id"],
                    "text": (
                        "We evaluated pgvector vs FAISS because we needed relational tenant "
                        "filtering with low p95 latency, ACID indexing, and benchmarked memory "
                        "trade-offs under concurrent traffic and edge cases."
                    ),
                    "duration_s": 45,
                },
            )
            assert ans.status_code == 200
            if ans.json()["done"]:
                current_q = None
            else:
                current_q = ans.json()["next_question"]

        # Verify history & final status
        hist = client2.get("/api/v1/interviews?page=1&page_size=10", headers=headers_a)
        assert hist.status_code == 200
        assert hist.json()["total"] == 1
        assert hist.json()["items"][0]["status"] == "done"

        # Delete resume with cascade
        del_res = client2.delete(
            f"/api/v1/resumes/{resume_id}?cascade=true", headers=headers_a
        )
        assert del_res.status_code == 200
        assert del_res.json()["deleted_interviews"] == 1
