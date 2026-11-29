# InterviewX Complete Codebase & Change-Impact Guide (`gemini.md`)

This guide explains every module in **InterviewX**, why it exists, how key functions and settings work internally, and what downstream code or tests are impacted when you change them. For chronological phase-by-phase modifications, see `history.txt`.

---

## 1. Configuration, Security, and App Entry (`apps/api/app/`)

### `apps/api/app/config.py` (`Settings`, `is_localhost_url`, `get_settings`)
- **Why used:** Centralizes all environment variables via `pydantic-settings` (`BaseSettings`) and refuses insecure defaults at startup in production.
- **How it works:**
  - `is_prod`: returns `True` when `ENV=prod` (normalized lowercase).
  - `validate_llm_privacy()`: when `PRIVACY_MODE=local`, rejects any `ollama` or `openai_compat` URL whose host is not in `{localhost, 127.0.0.1, ::1}` via `is_localhost_url(...)` (`MockProvider` is always permitted offline).
  - `resolve_jwt_secret()`: allows dev fallback secret only when `ENV=dev`; in `prod`, `_validate_jwt_prod()` requires non-placeholder secrets of at least 32 characters.
  - `validate_runtime()`: runs privacy checks, JWT checks, non-empty/non-wildcard `CORS_ORIGINS` in prod, and verifies Docker availability if `ENABLE_CODE_EXECUTOR=true` in prod.
- **Effect if changed:** Altering `rate_limit_*` or `guest_daily_interview_cap` immediately changes `slowapi` limits and guest caps; altering `retention_days` shifts `Resume.delete_after` defaults and `services/retention.py` cutoffs; loosening `validate_runtime()` triggers failures in `tests/unit/test_config.py`.

### `apps/api/app/main.py` (`create_app`)
- **Why used:** Application factory wiring lifespan checks, middlewares, error handlers, rate limits, and `/api/v1` routers.
- **How it works:**
  - Middleware ordering matters because Starlette applies the last registered middleware outermost: `register_rate_limiter` adds `SlowAPIMiddleware` inside `RequestIdAndSecurityMiddleware`, and `CORSMiddleware` wraps outermost so even `429` errors carry `X-Request-ID`, security headers, and CORS headers.
  - Registers `health`, `auth`, `resumes`, `interviews`, `reports`, and `meta` under `/api/v1`, plus root `/healthz` and `/readyz`.
- **Effect if changed:** Changing API response models or routes requires re-exporting `docs/openapi.json` and regenerating `apps/web/src/api/schema.d.ts` (`npm run gen:api`) or CI's OpenAPI check will fail.

### `apps/api/app/core/rate_limit.py`, `middleware.py`, `errors.py`, `logging.py`, `observability.py`
- **`rate_limit.py`:** `rate_limit_key` limits per authenticated `user:{sub}` (decoded from Bearer JWT) and falls back to `ip:{remote_addr}` for login/register/guest routes. `SlowAPIMiddleware` enforces `rate_limit_default` (`60/minute`), while decorators enforce `get_upload_limit` (`10/minute`), `get_llm_limit` (`20/minute`), and `get_auth_limit` (`20/minute`). `_handle_rate_limit_exceeded` emits `{"error": {"code": "RATE_LIMITED", ...}}`.
- **`middleware.py`:** Sets `request_id_ctx` and `active_settings_ctx` per request; stamps `X-Request-ID`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `X-Frame-Options: DENY`, `Permissions-Policy`, `/api/` `Content-Security-Policy`, and prod HSTS. Logs request timing without request bodies or tokens.
- **`errors.py` & `logging.py`:** `AppError`, HTTP errors, validation errors, and unhandled 500s return the standard `{"error": {"code", "message", "request_id"}}` envelope. `redact_sensitive` masks Bearer tokens, emails, and phone numbers in logs and unhandled exception traces.
- **`observability.py`:** Lazily hooks Sentry (with `_scrub_sentry_event`) when `SENTRY_DSN` is non-empty, and metadata-only Langfuse spans when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set.
- **Effect if changed:** Removing middleware ordering breaks `request_id` on `429` responses; altering the error JSON shape breaks `apps/web/src/api/client.ts` (`parseError`) and `ErrorBanner.tsx`.

### `apps/api/app/security.py` & `deps.py` & `api/v1/auth.py`
- **`security.py`:** hashes passwords with Argon2 (`argon2.PasswordHasher`) and mints/verifies short-lived HS256 JWTs (`create_access_token`, `decode_access_token`).
- **`api/v1/auth.py`:** `/register`, `/login`, `/guest`, and `DELETE /account` (deletes uploaded resume files, retained audio recordings, generated PDF reports on disk, and cascades DB rows).
- **Effect if changed:** Changing token claims (`sub`, `is_guest`) breaks `deps.py` (`get_current_user`) and `rate_limit_key`; changing auth payload fields breaks `LandingPage.tsx` and `SettingsPage.tsx`.

---

## 2. Database & Retention (`apps/api/app/db/` & `services/retention.py`)

### `apps/api/app/db/models.py` & `session.py`
- **Why used:** Stores persistent candidate sessions across server restarts using SQLAlchemy 2 ORM + Alembic migrations (`apps/api/migrations/`).
- **Models (8 tables):** `User`, `Resume`, `Interview`, `Question`, `Answer`, `Score`, `Report`, `AuditEvent`.
- **SQLite vs Postgres:** `session.py` sets `check_same_thread=False` and `PRAGMA foreign_keys=ON` for SQLite, while supporting Postgres via `psycopg2-binary`.
- **Effect if changed:** Any ORM column change requires a new Alembic revision in `apps/api/migrations/versions/` and matching Docker startup compatibility.

### `apps/api/app/services/retention.py` (`purge_expired_data`, `run_retention_job`)
- **Why used:** Enforces `RETENTION_DAYS` automatically for uploaded resumes (`delete_after <= now`), old interviews, audio files, PDFs, and expired guest users.
- **Effect if changed:** Changing cascade deletion order risks leaving orphaned files in `STORAGE_DIR`; verified by `tests/security/test_security.py`.

---

## 3. LLM Abstraction & Prompt Templates (`apps/api/app/llm/`, `apps/api/app/prompts/`)

### `llm/base.py`, `llm/mock.py`, `llm/ollama.py`, `llm/openai_compat.py`, `llm/router.py`
- **`generate_model`:** Forces JSON schema adherence with 1 automatic schema-repair retry before failing cleanly.
- **`LLMRouter`:** Wraps primary provider calls with `tenacity` backoff retries, a 5-failure/60s cooldown `CircuitBreaker`, automatic fallback provider routing, and `_enforce_privacy` blocking remote endpoints when `PRIVACY_MODE=local`.
- **`MockProvider`:** Deterministic hash-backed provider returning schema-valid JSON for `<resume_text>`, `<profile>`, `<question>+<answer>`, `<weaknesses>`, and `<structured_input>` prompts — keeping anti-gaming defenses (short, injection, buzzword stuffing) active offline for CI and local demos.
- **Effect if changed:** Changing prompt XML delimiters in `prompts/*.md` (`judge.md`, `extract_resume.md`, `plan_questions.md`, `followup.md`, `coach.md`) requires updating `MockProvider` tag matching and LLM call sites in services.

---

## 4. Resume, Question Planning, Engine, Evaluator & Voice (`apps/api/app/services/`)

### Resume Pipeline (`resume_parser.py`, `_resume_extract_worker.py`, `resume_extractor.py`)
- Magic-byte checks reject spoofed extensions, macro/nested archives, `>5 MB` files, and `>6` PDF pages.
- `_resume_extract_worker.py` runs text extraction inside a fresh subprocess (`timeout=10s`, using `import pymupdf` cleanly to avoid `fitz` stdout warnings).
- `resume_extractor.py` strips PII before cloud extraction (`PRIVACY_MODE=cloud`), wraps text inside `<resume_text>`, normalizes skill aliases, and computes `parse_confidence` (`< 0.50` triggers review warnings in `/resumes` and `NewInterviewPage.tsx`).

### Interview Engine & Question Planner (`role_loader.py`, `question_planner.py`, `interview_engine.py`)
- Loads 5 YAML role profiles + fallback `question_bank.yaml` (`data/roles/`).
- `question_planner.py` rejects near-duplicate questions (`Jaccard >= 0.6`) and falls back deterministically to the question bank after 2 LLM failures.
- `interview_engine.py` enforces guest daily caps, persists `current_idx` & follow-up counters in DB, triggers at most 1 follow-up per question and 3 total when `depth < 3`, adapts upcoming question difficulty dynamically, enforces a 45-minute timeout, and moves finished sessions to `"scoring"` so background scoring + reporting finishes without blocking the HTTP response.

### Judge, Delivery Metrics & Aggregator (`judge.py`, `delivery_metrics.py`, `aggregator.py`)
- **`judge.py`:** Runs zero-LLM gate checks (`<15` words `too_short`, `gibberish`, `echo`), calls `judge-v1` at `temperature=0`, verifies that every evidence quote is an exact whitespace-normalized substring of the candidate's answer (retrying once, otherwise flagging `evidence_unverified` and capping that dimension at `3`), and runs `JUDGE_RUNS` median with a 3rd tie-breaker when runs differ by `> 1`.
- **`delivery_metrics.py` & `aggregator.py`:** Computes `words_per_minute`, `filler_rate`, `hedge_rate`, `pause_count_long`, and deterministic proxy `confidence_score` (`1..5`); in text-only mode `confidence` is `None` and `aggregator.py` redistributes its 20% weight cleanly (`depth 0.4375`, `clarity 0.3125`, `relevance 0.25`). Maps `role_fit_score = 0.70 * interview_score + 0.30 * (100 * skill_coverage)` into bands (`Strong`, `Good, minor gaps`, `Needs work`, `Not ready yet`).
- **Effect if changed:** Modifying weights in `data/scoring_config.yaml` shifts scores across all future reports and requires re-running `evals/judge_eval/run_eval.py`.

### Voice Pipeline (`stt.py`, `tts.py`, `POST /api/v1/interviews/{id}/audio`)
- Validates audio magic bytes, `10 MB` size, and `180s` duration; transcodes via `ffmpeg` (`imageio-ffmpeg` fallback) to 16 kHz mono PCM WAV and decodes directly into `numpy.float32` (bypassing PyAV 19 `metadata_errors` incompatibilities with `faster_whisper.audio.decode_audio`).
- Runs `faster-whisper` (`base`, `int8`, Silero VAD, `word_timestamps=True`), stores metrics under `pending_audio`, deletes raw audio by default unless `keep_audio=true`, and preserves original audio delivery metrics even when the candidate edits their transcript text before submitting `/answers`. Falls back gracefully (`fallback_to_text=true`) when STT is unavailable.

### Report Builder & Multi-Page PDF (`schemas/report.py`, `report_builder.py`, `pdf_report.py`, `api/v1/reports.py`)
- `validate_coach_output` verifies every strength, gap, and action item explicitly cites a question (`Q<idx>` / `linked_question_idx`) or skill and rejects generic advice (`"practice more"`); retries once and falls back deterministically if needed.
- `pdf_report.py` uses headless `matplotlib.use("Agg")` (`PolarAxes`) + ReportLab multi-page tables with `xml.sax.saxutils.escape` preventing XML/HTML breaks inside `Paragraph` elements.
- `build_and_store_report` is idempotent on `Report.interview_id` and transitions `status` from `"scoring"` to `"done"`. `GET /report` & `/report.pdf` return `202` while scoring and `200` when ready.

---

## 5. React + TypeScript Web Frontend (`apps/web/`)

- **`src/api/schema.d.ts` & `src/api/client.ts`:** Auto-generated from `docs/openapi.json` via `openapi-typescript` and typed with `openapi-fetch`. Never edit `schema.d.ts` manually — run `npm run gen:api`.
- **`src/pages/`:**
  - `LandingPage.tsx`: login, registration, and guest session flow.
  - `NewInterviewPage.tsx`: drag-and-drop upload with XHR progress, editable `ResumeProfile`, low-confidence banner, role/level/mode/JD setup.
  - `InterviewRoomPage.tsx`: question timer, progress bar, `SpeechSynthesis` read-aloud + captions, `MediaRecorder` upload + transcript confirmation + fallback message, optional live feedback.
  - `ProcessingPage.tsx`: polls `202 -> 200` every 1s until report is ready.
  - `ReportPage.tsx`: KPI strip, Recharts `RadarChart`, skills gap, voice delivery metrics, accessible evidence accordions, 7-day plan, authenticated PDF blob download, and delete button. All text renders as React text nodes only (zero `dangerouslySetInnerHTML`).
  - `HistoryPage.tsx` & `SettingsPage.tsx`: score trend `AreaChart`, past interviews table, retention/cloud disclosure, and `DELETE /api/v1/auth/account`.

---

## 6. Deployment, CI, and Archived Assets

- **`docker/api.Dockerfile`, `docker/web.Dockerfile`, `docker/nginx.conf`, `docker-compose.yml`:** Multi-stage non-root builds with healthchecks, web CSP headers on Nginx (`8080` -> host `5173`), and optional `ollama` & `postgres` profiles.
- **`.github/workflows/ci.yml`:** Enforces `ruff`, `mypy`, `pytest --cov-fail-under=75`, `bandit`, `pip-audit`, `docs/openapi.json` sync check + upload artifact, Vite build + `npm audit`, Playwright desktop/mobile E2E, and Docker image builds.
- **`research/` & `apps/demo/`:** Archived legacy CodeMentor AI Qwen2.5-0.5B LoRA/QLoRA training notebooks, evaluation outputs, LiveKit prototype, and frozen Streamlit demo (`docs/LEGACY_CODEMENTOR.md`).
