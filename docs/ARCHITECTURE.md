# InterviewX Architecture (Phase 10 Final Architecture)

**InterviewX** is a resume-based AI technical interview and evaluation platform.

## Repository Layout

```
interview_chatbot/
  docker/                  # Multi-stage non-root api.Dockerfile, web.Dockerfile, nginx.conf (CSP)
  docker-compose.yml       # api + web + optional ollama & postgres profiles
  scripts/                 # One-command start_local.ps1 and start_local.sh launchers
  .github/
    dependabot.yml         # Automated pip, npm, and GitHub Actions updates
    workflows/ci.yml       # ruff, mypy, pytest (>=75% cov), bandit, pip-audit, OpenAPI, E2E, Docker
  apps/api/
    alembic.ini            # Alembic migration config
    migrations/            # SQLAlchemy migrations
    app/
      main.py              # FastAPI app factory, rate-limit middleware & startup checks
      config.py              # pydantic-settings BaseSettings & prod guardrails
      deps.py              # Settings, DB session, and JWT Bearer dependencies
      security.py          # Argon2 + PyJWT helpers
      api/v1/              # auth, resumes, interviews, reports, meta, health
      core/                # structlog JSON logging, error envelope, request_id & security headers,
                           # slowapi rate limiting, optional Sentry & Langfuse hooks
      db/                  # SQLAlchemy 2 base, session/engine, 8 ORM tables
      services/            # code_executor, resume_parser/extractor, role_loader,
                           # question_planner, interview_engine, judge, delivery_metrics,
                           # aggregator, stt, tts, report_builder, pdf_report, retention
      llm/                 # LLMProvider protocol, Mock/Ollama/OpenAICompat, LLMRouter
      prompts/             # Versioned prompt markdown templates
      data/                # scoring_config.yaml + roles/*.yaml + question_bank.yaml
      schemas/             # common, resume, interview, scoring, audio, report Pydantic contracts
  apps/web/                # React + TypeScript Vite SPA (OpenAPI generated types, Recharts, Playwright config)
    src/api/               # openapi-typescript schema.d.ts + openapi-fetch client
    src/pages/             # Landing, NewInterview, InterviewRoom, Processing, Report, History, Settings
    src/components/        # Layout, ErrorBanner
    src/styles/            # Responsive CSS with accessibility focus & mobile rules
  apps/demo/               # Frozen legacy Streamlit demo
  docs/
    openapi.json           # Exported FastAPI OpenAPI schema driving TS client generation
    SECURITY_CHECKLIST.md  # Section 15 security, privacy, ethics, and audit log
    DEMO_SCRIPT.md         # 5-minute guided live demo script
    screenshots/           # Playwright UI screenshots rendered in README.md
  evals/
    resume_eval/           # 10-resume extraction corpus and recall runner
    judge_eval/            # 45-pair dual-human calibration dataset, run_eval.py, report.md
    voice_eval/            # 5-recording speech benchmark measuring CPU RTF
  research/                # Archived CodeMentor AI research artifacts
  tests/                   # unit/, integration/, security/, e2e/ (Playwright)
```

## Security & Operations (Phase 9)

- **Rate Limiting (`core/rate_limit.py`)**: Enforced per authenticated `user_id` or fallback client `ip` via `slowapi` (`60/minute` default, `10/minute` uploads, `20/minute` LLM and auth endpoints), returning HTTP `429 RATE_LIMITED`. Guest accounts additionally enforce a `GUEST_DAILY_INTERVIEW_CAP=5` daily ceiling in `services/interview_engine.py`.
- **Security Headers (`core/middleware.py`)**: Stamps `X-Request-ID`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `X-Frame-Options: DENY`, `Permissions-Policy`, API `Content-Security-Policy`, and `Strict-Transport-Security` (when `ENV=prod`).
- **Retention & Deletion (`services/retention.py`, `DELETE /api/v1/auth/account`)**: Nightly purge (`python -m app.services.retention`) removes expired resumes (`delete_after <= now`), expired interviews/PDFs/audio artifacts, and expired guest rows. Production Postgres backups use daily `pg_dump` or provider snapshots.
- **Optional Observability (`core/observability.py`)**: Activates Sentry (with PII/header scrubber) when `SENTRY_DSN` is set, and metadata-only Langfuse LLM telemetry when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured.

## Runtime Architecture (Phases 1-7)

1. **Voice Upload & Transcoding (`services/stt.py`, `POST /api/v1/interviews/{id}/audio`)**:
   - Enforces 10 MB size cap, validates audio magic bytes, converts uploads to 16 kHz mono PCM WAV via `ffmpeg` (`imageio-ffmpeg` fallback), and enforces the 3-minute (`180s`) cap.
   - Decodes 16 kHz PCM frames directly into `numpy.float32` and runs `faster-whisper` (`base`, `int8`, Silero VAD, `word_timestamps=True`, language auto-detect English/Hinglish).
   - Computes WPM (excluding pauses `> 0.7s`), `filler_rate`, `hedge_rate`, `pause_count_long` (`> 2.0s`), `response_latency_s`, and proxy `confidence_score` (`1..5`).
   - Deletes audio immediately by default (`keep_audio=false`), preserves pending delivery metrics across transcript review/edits so the corrected text is scored while metrics stay tied to the original audio, and falls back gracefully (`fallback_to_text=true`) when STT is unavailable.
2. **Question Audio (`services/tts.py`)**:
   - Uses browser `SpeechSynthesis` by default (`TTS_ENGINE=browser`), with optional `piper` CLI synthesis (`TTS_ENGINE=piper`).
3. **Evaluation Report Builder & PDF Export (`services/report_builder.py`, `services/pdf_report.py`, `api/v1/reports.py`)**:
   - Completion (`done=true` or `POST /finish`) transitions interview status to `"scoring"` and triggers idempotent background scoring refinement + report persistence into the `reports` table before flipping status to `"done"`.
   - Generates structured `CoachOutput` from scores, verbatim evidence, delivery metrics, and matched/missing skills; enforces strict link validation requiring every strength, gap, and action item to reference a question index or skill while rejecting generic advice (`"practice more"`).
   - Renders multi-page ReportLab PDF reports with an embedded Matplotlib `Agg` 4-dimension radar chart, skill coverage table, voice delivery metrics (voice mode), per-question evidence blocks, 7-day measurable action plan, disclaimer (`"Practice feedback only. Not a hiring decision."`), and model/prompt provenance.
   - `GET /api/v1/interviews/{id}/report` and `GET /api/v1/interviews/{id}/report.pdf` enforce owner checks, return HTTP `202` while `status == "scoring"`, and return `200` idempotently once built.
