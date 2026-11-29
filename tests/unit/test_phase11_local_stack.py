"""Unit and integration tests for Addendum Phase 11 (Packages A, B, and E)."""

import io
import json
from pathlib import Path

import httpx
import pymupdf
import pytest
import respx
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.config import Settings, is_allowed_local_llm_url
from app.core.timing import stage_metrics, stage_timer
from app.llm.base import LLMUnavailableError
from app.llm.ollama import OllamaProvider
from app.llm.router import build_llm_router
from app.main import create_app


def _make_resume_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for idx, line in enumerate(
        [
            "Samira Khan",
            "Skills: Python, FastAPI, PostgreSQL, pgvector, Docker",
            "Projects:",
            "RAG Copilot: Built hybrid FastAPI + pgvector service reducing latency 40%.",
            "Experience:",
            "Software Engineer at CloudFlow (2023-2025): Designed async workers.",
        ]
    ):
        c.drawString(50, 750 - idx * 18, line)
    c.showPage()
    c.save()
    return buf.getvalue()


def test_local_llm_hosts_allowlist_and_public_host_rejection() -> None:
    """LOCAL_LLM_HOSTS allows Docker internal hostnames while blocking all public hosts."""
    assert is_allowed_local_llm_url("http://localhost:11434", "localhost,127.0.0.1,::1")
    assert not is_allowed_local_llm_url(
        "http://host.docker.internal:11434", "localhost,127.0.0.1,::1"
    )

    docker_hosts = "localhost,127.0.0.1,::1,host.docker.internal,ollama"
    assert is_allowed_local_llm_url("http://host.docker.internal:11434", docker_hosts)
    assert is_allowed_local_llm_url("http://ollama:11434", docker_hosts)

    for public_host in ("localhost,api.groq.com", "ollama,example.com", "localhost,8.8.8.8"):
        cfg = Settings(
            _env_file=None,
            privacy_mode="local",
            llm_provider="ollama",
            local_llm_hosts=public_host,
        )
        with pytest.raises(ValueError, match="LOCAL_LLM_HOSTS"):
            cfg.validate_llm_privacy()


@respx.mock
def test_ollama_payload_options_and_role_split_timeouts() -> None:
    """OllamaProvider sends format json_schema, num_ctx, keep_alive and obeys role splits/timeouts."""
    route = respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen2.5:1.5b",
                "message": {"content": '{"answer": "ok"}'},
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
        )
    )
    provider = OllamaProvider(
        base_url="http://localhost:11434",
        model="qwen2.5:1.5b",
        num_ctx=4096,
        keep_alive="30m",
        default_timeout_s=45.0,
    )
    res = provider.generate(
        [{"role": "user", "content": "hi"}],
        json_schema={"type": "object", "properties": {"answer": {"type": "string"}}},
    )
    assert res.provider == "ollama"
    sent = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent["options"]["num_ctx"] == 4096
    assert sent["keep_alive"] == "30m"
    assert sent["format"]["type"] == "object"

    cfg = Settings(
        _env_file=None,
        llm_provider="ollama",
        llm_model_interviewer="qwen2.5:1.5b",
        llm_timeout_interviewer_s=30.0,
        llm_provider_judge="ollama",
        llm_model_judge="llama3.2:3b",
        llm_timeout_judge_s=90.0,
    )
    iv_router = build_llm_router(cfg, role="interviewer")
    jd_router = build_llm_router(cfg, role="judge")
    assert iv_router.default_timeout_s == 30.0
    assert jd_router.default_timeout_s == 90.0
    assert isinstance(iv_router.primary, OllamaProvider)
    assert isinstance(jd_router.primary, OllamaProvider)
    assert iv_router.primary.model == "qwen2.5:1.5b"
    assert jd_router.primary.model == "llama3.2:3b"
    assert iv_router.fallback is None
    assert jd_router.fallback is None


@respx.mock
def test_readyz_verifies_ollama_reachability_and_missing_models(tmp_path: Path) -> None:
    """/readyz checks Ollama /api/tags and names any missing interviewer or judge model."""
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'readyz.db'}",
        llm_provider="ollama",
        llm_model_interviewer="qwen2.5:1.5b",
        llm_model_judge="qwen2.5:3b",
    )
    app = create_app(cfg)

    route = respx.get("http://localhost:11434/api/tags").mock(
        side_effect=[
            httpx.Response(200, json={"models": [{"name": "qwen2.5:1.5b"}]}),
            httpx.ConnectError("connection refused"),
            httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5:1.5b"}, {"name": "qwen2.5:3b"}]},
            ),
        ]
    )

    with TestClient(app) as client:
        r_missing = client.get("/readyz")
        assert r_missing.status_code == 503
        assert r_missing.json()["error"]["code"] == "LLM_MODEL_MISSING"
        assert "qwen2.5:3b" in r_missing.json()["error"]["message"]

        r_down = client.get("/readyz")
        assert r_down.status_code == 503
        assert r_down.json()["error"]["code"] == "LLM_UNAVAILABLE"

        r_ok = client.get("/readyz")
        assert r_ok.status_code == 200
        assert r_ok.json() == {"status": "ready", "database": "ok", "llm_provider": "ollama"}
    assert route.call_count == 3


@respx.mock
def test_failing_ollama_returns_503_llm_unavailable_without_mock_fallback(tmp_path: Path) -> None:
    """When ALLOW_MOCK_FALLBACK=false (default), failing Ollama yields 503 LLM_UNAVAILABLE."""
    respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(500, json={"error": "server crashed"})
    )

    cfg = Settings(
        _env_file=None,
        env="dev",
        database_url=f"sqlite:///{tmp_path / 'nomock.db'}",
        storage_dir=str(tmp_path / "storage"),
        llm_provider="ollama",
        llm_model_interviewer="qwen2.5:1.5b",
        llm_fallback_provider="mock",  # ignored unless allow_mock_fallback=True
        allow_mock_fallback=False,
    )
    router = build_llm_router(cfg, role="interviewer")
    assert router.fallback is None
    with pytest.raises(LLMUnavailableError):
        router.generate([{"role": "user", "content": "hi"}])

    with TestClient(create_app(cfg)) as client:
        tok = client.post("/api/v1/auth/guest").json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}
        up = client.post(
            "/api/v1/resumes",
            headers=headers,
            files={"file": ("samira.pdf", _make_resume_pdf(), "application/pdf")},
        )
        assert up.status_code == 503
        assert up.json()["error"]["code"] == "LLM_UNAVAILABLE"


def test_real_fallback_model_allowed_and_prod_rejects_mock_fallback() -> None:
    """Optional second real local model attaches cleanly; prod rejects allow_mock_fallback=true."""
    cfg_real_fb = Settings(
        _env_file=None,
        llm_provider="ollama",
        llm_model_interviewer="qwen2.5:1.5b",
        llm_fallback_model="llama3.2:3b",
    )
    router = build_llm_router(cfg_real_fb, role="interviewer")
    assert router.fallback is not None
    assert getattr(router.fallback, "provider_name", None) == "ollama"
    assert getattr(router.fallback, "model", None) == "llama3.2:3b"

    bad_prod = Settings(
        _env_file=None,
        env="prod",
        jwt_secret="a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6",
        cors_origins="https://interviewx.example.com",
        allow_mock_fallback=True,
    )
    with pytest.raises(ValueError, match="ALLOW_MOCK_FALLBACK"):
        bad_prod.validate_runtime()


def test_mock_report_banner_and_dev_stage_metrics_end_to_end(tmp_path: Path) -> None:
    """Mock-generated report shows banner in JSON & PDF; /dev/metrics records P50/P95 & 404s in prod."""
    stage_metrics.reset()
    cfg = Settings(
        _env_file=None,
        env="dev",
        database_url=f"sqlite:///{tmp_path / 'metrics.db'}",
        storage_dir=str(tmp_path / "storage"),
        llm_provider="mock",
    )
    with TestClient(create_app(cfg)) as client:
        tok = client.post("/api/v1/auth/guest").json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}
        rid = client.post(
            "/api/v1/resumes",
            headers=headers,
            files={"file": ("samira.pdf", _make_resume_pdf(), "application/pdf")},
        ).json()["resume_id"]

        iv = client.post(
            "/api/v1/interviews",
            headers=headers,
            json={"resume_id": rid, "role": "genai_engineer", "level": "junior", "num_questions": 5},
        ).json()
        iv_id = iv["interview_id"]
        q = iv["question"]

        answered = 0
        while q is not None:
            res = client.post(
                f"/api/v1/interviews/{iv_id}/answers",
                headers=headers,
                json={
                    "question_id": q["id"],
                    "text": (
                        "We used pgvector with HNSW indexing because SQL metadata filtering stayed inside "
                        "ACID transactions, lowering p95 latency to 35ms under production benchmarks."
                    ),
                    "duration_s": 30,
                },
            ).json()
            answered += 1
            q = None if res["done"] else res["next_question"]
        assert answered >= 5

        rep = client.get(f"/api/v1/interviews/{iv_id}/report", headers=headers)
        assert rep.status_code == 200
        body = rep.json()
        assert body["meta"]["used_mock"] is True
        assert body["meta"]["judge_provider"] == "mock"
        assert body["mock_warning"] == "Generated with the mock provider - not a real evaluation"

        pdf = client.get(f"/api/v1/interviews/{iv_id}/report.pdf", headers=headers)
        assert pdf.status_code == 200
        with pymupdf.open(stream=pdf.content, filetype="pdf") as doc:
            pdf_text = "\n".join(p.get_text() for p in doc)
        assert "Generated with the mock provider - not a real evaluation" in pdf_text

        with stage_timer("convert", interview_id=iv_id):
            pass
        with stage_timer("stt", interview_id=iv_id):
            pass

        dev_m = client.get("/api/v1/dev/metrics")
        assert dev_m.status_code == 200
        stages = dev_m.json()["stages"]
        assert stages["upload"]["count"] >= 1
        assert stages["judge"]["count"] >= 5
        assert stages["report"]["count"] >= 1
        assert stages["convert"]["count"] >= 1
        assert stages["stt"]["count"] >= 1
        assert stages["judge"]["p95_ms"] >= stages["judge"]["p50_ms"] >= 0.0

    prod_cfg = Settings(
        _env_file=None,
        env="prod",
        database_url=f"sqlite:///{tmp_path / 'prod.db'}",
        jwt_secret="a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6",
        cors_origins="https://interviewx.example.com",
    )
    with TestClient(create_app(prod_cfg)) as prod_client:
        assert prod_client.get("/api/v1/dev/metrics").status_code == 404


def test_init_db_adds_missing_judge_provider_on_legacy_scores_table(tmp_path: Path) -> None:
    """Existing pre-Phase-11 SQLite DBs without scores.judge_provider auto-upgrade safely."""
    import sqlite3

    from sqlalchemy import inspect

    from app.db.session import init_db

    legacy_db = tmp_path / "legacy_pre_p11.db"
    conn = sqlite3.connect(legacy_db)
    try:
        conn.execute(
            "CREATE TABLE scores ("
            "id VARCHAR(32) PRIMARY KEY, "
            "answer_id VARCHAR(32) UNIQUE NOT NULL, "
            "clarity INTEGER NOT NULL, "
            "depth INTEGER NOT NULL, "
            "relevance INTEGER NOT NULL, "
            "judge_model VARCHAR(120) NOT NULL)"
        )
        conn.commit()
    finally:
        conn.close()

    cfg = Settings(_env_file=None, database_url=f"sqlite:///{legacy_db}")
    engine = init_db(cfg)
    cols = {col["name"] for col in inspect(engine).get_columns("scores")}
    assert "judge_provider" in cols
