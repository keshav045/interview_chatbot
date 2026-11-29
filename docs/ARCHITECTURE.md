# InterviewX Architecture (Phase 3 Resume Pipeline)

**InterviewX** is a resume-based AI technical interview and evaluation platform built on top of the legacy CodeMentor AI codebase.

## Repository Layout

```
interview_chatbot/
  apps/
    api/app/
      main.py              # FastAPI app factory, lifespan runtime checks, middleware
      config.py              # pydantic-settings BaseSettings & prod guardrails
      deps.py              # FastAPI dependencies (settings, SQLAlchemy session)
      security.py          # JWT / password security helpers
      api/v1/              # Versioned routers: health, auth, resumes, interviews, reports
      core/                # JSON logging (structlog), error envelope, request_id middleware, rate limits
      db/                  # SQLAlchemy 2 base, engine/session, ORM models
      services/            # code_executor, resume_parser (+ subprocess worker), resume_extractor
      llm/                 # LLMProvider protocol, Mock/Ollama/OpenAICompat, LLMRouter, CircuitBreaker
      prompts/             # Versioned prompt markdown templates (judge-v1, extract_resume-v1, etc.)
      data/roles/          # YAML role competency profiles & fallback question bank (Phase 4)
      schemas/             # Domain Pydantic schemas (common, resume)
    web/                   # React + TypeScript frontend (Phase 8)
    demo/                  # Frozen legacy Streamlit demo (apps/demo/app.py)
  evals/
    resume_eval/           # 10-sample resume eval corpus (PDF, DOCX, two-col, Hinglish, injection, scanned)
    judge_eval/            # Rubric calibration dataset and evaluator runner (Phase 5)
  research/                # Archived CodeMentor AI research, configs, datasets, legacy backend & LiveKit
  tests/                   # unit/, integration/, e2e/
  docs/                    # ARCHITECTURE.md and LEGACY_CODEMENTOR.md
```

## Runtime Architecture (Phases 1-3)

1. **Configuration & Safety Gate (`apps/api/app/config.py`)**:
   - Reads `.env` via `pydantic-settings` and enforces production invariants (`JWT_SECRET`, `CORS_ORIGINS`, `PRIVACY_MODE=local`, Docker-only `ENABLE_CODE_EXECUTOR`).
2. **Request Pipeline (`apps/api/app/core/`)**:
   - `RequestIdAndSecurityMiddleware` attaches `X-Request-ID`, security headers, and body-free JSON access logs.
   - Unified error format `{"error": {"code", "message", "request_id"}}` with PII redaction on internal error traces.
3. **LLM Provider Layer (`apps/api/app/llm/` & `apps/api/app/prompts/`)**:
   - `LLMProvider` implemented by `MockProvider`, `OllamaProvider`, and `OpenAICompatProvider`, orchestrated by `LLMRouter` (`tenacity` backoff, 5-failure/60s `CircuitBreaker`, `PRIVACY_MODE=local` guard).
   - `generate_model(PydanticModel, ...)` handles schema validation and one-shot repair retries.
4. **Resume Pipeline (`apps/api/app/services/resume_parser.py`, `resume_extractor.py`)**:
   - Validates uploads by magic bytes (`%PDF-` / DOCX ZIP with `word/document.xml`), rejects macros/nested archives, caps size (`MAX_UPLOAD_MB`) and pages (`MAX_PDF_PAGES`), and stores files with random UUID names outside the web root.
   - Extracts text inside an isolated 10s-timeout subprocess (`_resume_extract_worker.py`) via PyMuPDF (with two-column block sorting), `pdfplumber` fallback, optional Tesseract OCR, and `python-docx` (paragraphs + tables).
   - Cleans repeated headers/footers and hyphenated breaks, redacts PII before remote cloud calls (`PRIVACY_MODE=cloud`), extracts `ResumeProfile` inside `<resume_text>` delimiters with rule-based fallback, normalizes canonical skill aliases, and scores `parse_confidence`.
