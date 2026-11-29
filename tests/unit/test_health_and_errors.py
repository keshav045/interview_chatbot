"""Unit tests for healthz/readyz endpoints, error format, middleware, and redaction."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.core.errors import AppError
from app.core.logging import redact_sensitive
from app.main import create_app


def _make_test_client(db_url: str = "sqlite:///:memory:") -> TestClient:
    cfg = Settings(_env_file=None, env="dev", database_url=db_url)
    app = create_app(cfg)

    @app.get("/_test/boom")
    def boom() -> None:
        raise RuntimeError("Contact user@example.com or +1 555-234-5678 Bearer tok123")

    @app.get("/_test/app-error")
    def app_err() -> None:
        raise AppError(400, "CUSTOM_BAD_INPUT", "Invalid custom field")

    return TestClient(app, raise_server_exceptions=False)


def test_healthz_and_v1_healthz_return_200(tmp_path) -> None:
    """Both /healthz and /api/v1/healthz return 200 with X-Request-ID and security headers."""
    client = _make_test_client(f"sqlite:///{tmp_path / 'test.db'}")
    for path in ("/healthz", "/api/v1/healthz"):
        res = client.get(path, headers={"X-Request-ID": "req-abc-123"})
        assert res.status_code == 200
        assert res.json() == {"status": "ok", "env": "dev", "version": "1.0.0"}
        assert res.headers["X-Request-ID"] == "req-abc-123"
        assert res.headers["X-Content-Type-Options"] == "nosniff"
        assert res.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"


def test_readyz_succeeds_with_sqlite_and_mock_provider(tmp_path) -> None:
    """Readiness probe checks DB SELECT 1 and mock LLM provider."""
    client = _make_test_client(f"sqlite:///{tmp_path / 'ready.db'}")
    for path in ("/readyz", "/api/v1/readyz"):
        res = client.get(path)
        assert res.status_code == 200
        assert res.json() == {"status": "ready", "database": "ok", "llm_provider": "mock"}


def test_error_envelope_format_across_404_400_and_500(tmp_path) -> None:
    """All HTTP, domain, and unhandled errors return standard v1 JSON envelope."""
    client = _make_test_client(f"sqlite:///{tmp_path / 'err.db'}")

    res_404 = client.get("/api/v1/does-not-exist")
    assert res_404.status_code == 404
    body_404 = res_404.json()["error"]
    assert body_404["code"] == "NOT_FOUND"
    assert body_404["request_id"]

    res_400 = client.get("/_test/app-error")
    assert res_400.status_code == 400
    assert res_400.json()["error"]["code"] == "CUSTOM_BAD_INPUT"

    res_500 = client.get("/_test/boom")
    assert res_500.status_code == 500
    body_500 = res_500.json()["error"]
    assert body_500["code"] == "INTERNAL_ERROR"
    assert "user@example.com" not in body_500["message"]


def test_redact_sensitive_masks_emails_phones_and_tokens() -> None:
    """PII redactor strips emails, phone numbers, and Bearer tokens."""
    raw = "Failed for jane.doe@company.org tel +91 98765-43210 with Bearer secret.jwt.token"
    cleaned = redact_sensitive(raw)
    assert "jane.doe@company.org" not in cleaned
    assert "98765-43210" not in cleaned
    assert "secret.jwt.token" not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "Bearer [REDACTED]" in cleaned
