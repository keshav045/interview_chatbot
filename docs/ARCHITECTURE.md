# InterviewX Architecture (Phase 1 Restructure)

**InterviewX** is a resume-based AI technical interview and evaluation platform built on top of the legacy CodeMentor AI codebase.

## Repository Layout

```
interview_chatbot/
  apps/
    api/app/
      main.py              # FastAPI app factory, lifespan runtime checks, middleware
      config.py            # pydantic-settings BaseSettings & prod guardrails
      deps.py              # FastAPI dependencies (settings, SQLAlchemy session)
      security.py          # JWT / password security helpers
      api/v1/              # Versioned routers: health, auth, resumes, interviews, reports
      core/                # JSON logging (structlog), error envelope, request_id middleware, rate limits
      db/                  # SQLAlchemy 2 base, engine/session, ORM models
      services/            # Business services (code_executor sandbox, parsers/judges in Phases 3-7)
      llm/                 # LLM provider protocol & router (Phase 2)
      prompts/             # Versioned prompt markdown templates (Phase 2)
      data/roles/          # YAML role competency profiles & fallback question bank (Phase 4)
      schemas/             # Domain Pydantic schemas (Appendix A)
    web/                   # React + TypeScript frontend (Phase 8)
    demo/                  # Frozen legacy Streamlit demo (apps/demo/app.py)
  evals/
    judge_eval/            # Rubric calibration dataset and evaluator runner (Phase 5)
    resume_eval/           # Resume extraction evaluation corpus (Phase 3)
  research/                # Archived CodeMentor AI research, configs, datasets, legacy backend & LiveKit
  tests/
    unit/                  # Fast unit tests
    integration/           # API + SQLite integration tests
    e2e/                   # Playwright E2E tests
  docs/
    ARCHITECTURE.md        # Current system design
    LEGACY_CODEMENTOR.md   # Line-by-line documentation of legacy CodeMentor AI
```

## Runtime Architecture (Phase 1)

1. **Configuration & Safety Gate (`apps/api/app/config.py`)**:
   - Reads `.env` automatically via `pydantic-settings`.
   - Enforces production invariants at startup (`lifespan`): non-default 32+ char `JWT_SECRET`, explicit non-wildcard `CORS_ORIGINS`, local-only LLM endpoint check when `PRIVACY_MODE=local`, and Docker-only enforcement for optional `ENABLE_CODE_EXECUTOR`.
2. **Request Pipeline (`apps/api/app/core/`)**:
   - `RequestIdAndSecurityMiddleware` assigns/propagates `X-Request-ID`, attaches `X-Content-Type-Options: nosniff` and `Referrer-Policy`, and emits structured JSON access logs without bodies or secrets.
   - `register_exception_handlers` formats all `AppError`, `HTTPException`, `422` validation errors, and `500` errors into `{"error": {"code", "message", "request_id"}}` with PII redaction on internal error logs.
3. **Probes (`apps/api/app/api/v1/health.py`)**:
   - `GET /healthz` and `GET /api/v1/healthz`: liveness status (`200`).
   - `GET /readyz` and `GET /api/v1/readyz`: verifies SQLAlchemy `SELECT 1` connectivity and LLM provider config readiness (`200` or `503`).
