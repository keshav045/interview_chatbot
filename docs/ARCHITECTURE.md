# InterviewX Architecture (Phase 2 LLM Layer)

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
      llm/                 # LLMProvider protocol, Mock/Ollama/OpenAICompat, LLMRouter, CircuitBreaker
      prompts/             # Versioned prompt markdown templates (judge-v1, extract_resume-v1, etc.)
      data/roles/          # YAML role competency profiles & fallback question bank (Phase 4)
      schemas/             # Domain Pydantic schemas (Appendix A)
    web/                   # React + TypeScript frontend (Phase 8)
    demo/                  # Frozen legacy Streamlit demo (apps/demo/app.py)
  evals/                   # Judge & resume extraction evaluation datasets and runners
  research/                # Archived CodeMentor AI research, configs, datasets, legacy backend & LiveKit
  tests/                   # unit/, integration/, e2e/
  docs/                    # ARCHITECTURE.md and LEGACY_CODEMENTOR.md
```

## Runtime Architecture (Phases 1-2)

1. **Configuration & Safety Gate (`apps/api/app/config.py`)**:
   - Reads `.env` via `pydantic-settings` and enforces production invariants (`JWT_SECRET`, `CORS_ORIGINS`, `PRIVACY_MODE=local`, Docker-only `ENABLE_CODE_EXECUTOR`).
2. **Request Pipeline (`apps/api/app/core/`)**:
   - `RequestIdAndSecurityMiddleware` attaches `X-Request-ID`, security headers, and emits body-free JSON access logs.
   - Unified error format `{"error": {"code", "message", "request_id"}}` with PII redaction on internal error traces.
3. **LLM Provider Layer (`apps/api/app/llm/` & `apps/api/app/prompts/`)**:
   - `LLMProvider` protocol implemented by `MockProvider` (deterministic SHA-256 outputs for offline dev/CI), `OllamaProvider` (`/api/chat`), and `OpenAICompatProvider` (`/chat/completions`).
   - `generate_model(PydanticModel, ...)` validates structured JSON output and retries once with a schema validation repair prompt before raising `LLMOutputError`.
   - `LLMRouter` adds `tenacity` exponential backoff on timeouts/HTTP 429, a 5-failure/60s `CircuitBreaker`, automatic fallback provider routing, metadata-only INFO logging (never prompt/response text), and strict localhost enforcement under `PRIVACY_MODE=local`.
   - Versioned prompt templates live under `apps/api/app/prompts/*.md`.
