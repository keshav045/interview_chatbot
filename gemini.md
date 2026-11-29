# InterviewX Complete Line-by-Line Code & Change-Impact Reference (`gemini.md`)

> **Purpose:** Explains every module, file, line range, threshold, schema, frontend component, container config, and CI job in **InterviewX** — covering *why it is used*, *how it works internally*, and *what downstream code/tests break or change if you modify it*.
> For chronological change logs across Phases 0–11, see [`history.txt`](history.txt).

---

## Table of Contents
1. [Core Entry, Configuration & Dependencies (`apps/api/app/`)](#1-core-entry-configuration--dependencies)
2. [Middleware, Rate Limiting, Errors, Logging & Observability (`apps/api/app/core/`)](#2-middleware-rate-limiting-errors-logging--observability)
3. [Database ORM, Session Lifecycle & Migrations (`apps/api/app/db/`, `migrations/`)](#3-database-orm-session-lifecycle--migrations)
4. [Authentication & API Routers (`apps/api/app/security.py`, `api/v1/`)](#4-authentication--api-routers)
5. [LLM Providers, Router & Prompts (`apps/api/app/llm/`, `prompts/`)](#5-llm-providers-router--prompts)
6. [Resume Validation, Subprocess Parser & PII Redaction (`services/resume_*`)](#6-resume-validation-subprocess-parser--pii-redaction)
7. [Roles, Question Planner & Interview Engine (`services/role_loader.py`, `question_planner.py`, `interview_engine.py`)](#7-roles-question-planner--interview-engine)
8. [Rubric Judge, Delivery Metrics & Score Aggregation (`services/judge.py`, `delivery_metrics.py`, `aggregator.py`)](#8-rubric-judge-delivery-metrics--score-aggregation)
9. [Voice STT & TTS Pipeline (`services/stt.py`, `tts.py`)](#9-voice-stt--tts-pipeline)
10. [Evaluation Report Builder & Multi-Page PDF (`services/report_builder.py`, `pdf_report.py`)](#10-evaluation-report-builder--multi-page-pdf)
11. [Retention Cleanup & Code Sandbox (`services/retention.py`, `code_executor.py`)](#11-retention-cleanup--code-sandbox)
12. [Pydantic API & Internal Schemas (`apps/api/app/schemas/`)](#12-pydantic-api--internal-schemas)
13. [React + TypeScript Frontend & OpenAPI Codegen (`apps/web/`)](#13-react--typescript-frontend--openapi-codegen)
14. [Containers, CI, Local Launchers, Evals & Tests](#14-containers-ci-local-launchers-evals--tests)

---

## 1. Core Entry, Configuration & Dependencies

### `apps/api/app/config.py` (Phase 11 Role-Split & Allowlist Configuration)
- **Local/Internal Host Guard (`_DEFAULT_PLACEHOLDER_SECRETS`, `is_safe_local_or_private_host`, `parse_local_llm_hosts`, `is_allowed_local_llm_url`, `is_localhost_url`, lines 13–76)**: Allows loopback (`localhost`, `127.0.0.1`, `::1`), private IPv4/IPv6 ranges, `.local`/`.internal`/`.localhost`, and single-label Docker service hostnames (`ollama`, `host.docker.internal`), while explicitly rejecting any public internet FQDN in `LOCAL_LLM_HOSTS`.
  - *Why:* Supports host/Docker Ollama deployments without opening SSRF/exfiltration paths under `PRIVACY_MODE=local`.
  - *Change impact:* Tested directly by `test_local_llm_hosts_allowlist_and_public_host_rejection` and `test_local_privacy_mode_refuses_remote_llm_url`.
- **`Settings` & Role Helpers**: Configures role-split LLM defaults (`llm_provider="mock"`, `llm_base_url`, `llm_model_interviewer`, `llm_timeout_interviewer_s=30.0`, `llm_provider_judge=""`, `llm_base_url_judge=""`, `llm_model_judge=""`, `llm_timeout_judge_s=90.0`), Ollama runtime options (`ollama_num_ctx=4096`, `ollama_keep_alive="30m"`), mock safety (`allow_mock_fallback=False`, `llm_fallback_model=""`, `local_llm_hosts="localhost,127.0.0.1,::1"`), and `resolve_role_*` accessors.
  - *Prod/Privacy Guardrails (`validate_llm_privacy`, `validate_runtime`):* `ENV=prod` rejects placeholder/`<32`-char `jwt_secret`, empty/wildcard CORS, `enable_code_executor=true` without Docker, `allow_mock_fallback=true`, and remote hosts in `local` privacy mode.

### `apps/api/app/deps.py` (Lines 1–46)
- **Lines 18–30 (`get_app_settings`, `get_db_session`)**: Resolves `request.app.state.settings` (crucial so tests overriding `create_app(cfg)` do not collide with the global `lru_cache` in `get_settings()`) and yields a scoped SQLAlchemy `Session`.
- **Lines 33–46 (`get_current_user`)**: Parses Bearer JWT using `HTTPBearer(auto_error=False)`, validates signature/expiration via `decode_access_token()`, and loads the `User` row by `sub` (raising `401 UNAUTHORIZED` if missing or deleted).
  - *Change impact:* Returning `401` when `user is None` guarantees deleted accounts (`DELETE /api/v1/auth/account`) immediately lose access even before JWT expiry.

### `apps/api/app/main.py` (Lines 1–70)
- **Lines 26–35 (`lifespan`)**: Calls `cfg.validate_runtime()`, initializes DB schema (`init_db(cfg)`), and initializes optional Sentry (`init_observability(cfg)`).
- **Lines 44–54 (Middleware registration order)**: Registers in inner-to-outer LIFO order:
  1. `register_rate_limiter(application, cfg)` (`SlowAPIMiddleware` + custom `RateLimitExceeded` handler)
  2. `RequestIdAndSecurityMiddleware`
  3. `CORSMiddleware`
  - *Why this exact order:* Because Starlette executes the last-added middleware first, even `429 RateLimitExceeded` responses emitted by `SlowAPIMiddleware` still receive `X-Request-ID`, `X-Content-Type-Options`, `Content-Security-Policy`, and CORS headers.
- **Router wiring (`main.py`)**: Mounts `health`, `auth`, `resumes`, `interviews`, `reports`, `meta`, and dev-only `dev` (`/api/v1/dev/metrics`) under `/api/v1`, plus root `/healthz` and `/readyz` probes.
  - *Change impact:* Any route path or response model edit changes `app.openapi()`, which must be re-exported to `docs/openapi.json` (`ci.yml` fails on OpenAPI drift; frontend runs `npm run gen:api`).

---

## 2. Middleware, Rate Limiting, Errors, Logging & Observability

### `apps/api/app/core/rate_limit.py` (Lines 1–86)
- **Lines 22–36 (`rate_limit_key`)**: Inspects Bearer JWT (`decode_access_token`) and keys authenticated requests as `user:{sub}` while falling back to `ip:{get_remote_address(request)}` for anonymous/auth endpoints.
- **Lines 39–62 (`get_*_limit`, `limiter`)**: Exposes callable dynamic limits (`get_rate_limit_default`, `get_upload_limit`, `get_llm_limit`, `get_auth_limit`) read at request time via `active_settings_ctx` (`ContextVar`), allowing tests with different `Settings` objects to override thresholds cleanly.
- **Lines 65–86 (`_handle_rate_limit_exceeded`, `register_rate_limiter`)**: Converts `slowapi.errors.RateLimitExceeded` into HTTP `429` using `build_error_response` (`{"error": {"code": "RATE_LIMITED", ...}}`), and resets storage per `create_app()` call.

### `apps/api/app/core/middleware.py` (Lines 1–58)
- **Lines 19–50 (`dispatch`)**: Assigns/propagates `X-Request-ID`, binds `request_id_ctx` and `active_settings_ctx`, measures millisecond latency, and stamps security headers on every response: `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, `X-Frame-Options: DENY`, `Permissions-Policy: camera=(), geolocation=(), microphone=(self)`, `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'` on `/api/*`, and `Strict-Transport-Security` when `ENV=prod`.
- **Lines 51–58**: Emits structured `http_request` log containing only method, path, status code, latency, and `request_id` (never bodies, resume text, transcripts, or auth headers).

### `apps/api/app/core/errors.py` (Lines 1–105)
- **Lines 15–63 (`AppError`, `build_error_response`, `_http_status_to_code`)**: Standardizes every API error onto `{"error": {"code": ..., "message": ..., "request_id": ...}}` with HTTP `X-Request-ID` header.
- **Lines 66–105 (`register_exception_handlers`)**: Maps `AppError`, `StarletteHTTPException`, `RequestValidationError` (`422 VALIDATION_ERROR`), and unexpected exceptions (`500 INTERNAL_ERROR`). Line 101 runs `redact_sensitive(str(exc))` before logging unhandled errors.

### `apps/api/app/core/logging.py` (Lines 1–56)
- **Lines 13–23 (`redact_sensitive`)**: Applies regex masks (`_BEARER_RE`, `_EMAIL_RE`, `_PHONE_RE`) replacing secrets/PII with `[REDACTED]`, `[REDACTED_EMAIL]`, `[REDACTED_PHONE]`.
- **Lines 26–51 (`_inject_request_id`, `configure_logging`)**: Configures `structlog` JSON output with ISO UTC timestamps and automatic `request_id` injection via `ContextVar`.

### `apps/api/app/core/timing.py` (Lines 1–91)
- **Lines 14–64 (`STAGES`, `StageMetricsStore`, `stage_metrics`)**: Thread-safe bounded sample deque (`maxlen=2000`) recording per-stage timings (`upload`, `convert`, `stt`, `judge`, `report`) and computing `count`, `p50_ms`, `p95_ms`, and `max_ms`.
- **Lines 67–91 (`stage_timer`)**: Context manager measuring millisecond duration in a `finally` block and emitting metadata-only `stage_timing` logs (`stage`, `duration_ms`, `interview_id`, `question_idx`, `provider`, `model` — never prompt or answer text).

### `apps/api/app/core/observability.py` (Lines 1–90)
- **Lines 11–53 (`_scrub_sentry_event`, `init_observability`)**: Activates Sentry only when `SENTRY_DSN` is non-empty, strips `Authorization` and `Cookie` headers, sets `send_default_pii=False`, and scrubs exception values via `redact_sensitive`.
- **Lines 56–90 (`emit_llm_observability_span`)**: Emits metadata-only Langfuse telemetry (`model`, `prompt_version`, `latency_ms`, token `usage`) when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured — zero prompt/answer content transmitted.

---

## 3. Database ORM, Session Lifecycle & Migrations

### `apps/api/app/db/models.py` (Lines 1–203)
- Defines 8 SQLAlchemy 2 ORM tables using UUID-hex string PKs and UTC timestamps:
  1. `User` (lines 20–46): `id`, `email` (unique indexed), `password_hash`, `is_guest`, `created_at`.
  2. `Resume` (lines 49–69): `user_id` (`CASCADE`), `filename`, `file_path`, `raw_text_hash`, `cleaned_text`, `profile_json`, `parse_confidence`, `delete_after`.
  3. `Interview` (lines 71–102): `user_id` (`CASCADE`), `resume_id` (`SET NULL`), `role`, `level`, `jd_text`, `mode`, `status` (`planned|active|scoring|done`), `settings_json` (tracks `current_idx`, `total_followups`, `pending_audio`), `started_at`, `ended_at`.
  4. `Question` (lines 104–127): `interview_id` (`CASCADE`), `idx`, `text`, `type`, `resume_ref`, `competency`, `difficulty`, `parent_question_id` (`SET NULL`).
  5. `Answer` (lines 129–149): `question_id` (`CASCADE`), `text`, `audio_path`, `duration_s`, `word_count`, `delivery_json`.
  6. `Score` (lines 151–173): `answer_id` (unique `CASCADE`), `clarity`, `depth`, `relevance`, `confidence`, `evidence_json`, `strengths`, `weaknesses`, `judge_model`, `prompt_version`, `run_count`, `flags_json`.
  7. `Report` (lines 175–190): `interview_id` (unique `CASCADE`), `report_json`, `pdf_path`, `overall_score`, `created_at`.
  8. `AuditEvent` (lines 192–203): metadata-only log (`user_id`, `event`, `meta_json`).
- *Change impact:* Editing columns requires generating a matching Alembic revision in `apps/api/migrations/versions/`.

### `apps/api/app/db/session.py` (Lines 1–68) & `migrations/versions/0001_initial_schema.py` (Lines 1–159)
- **`session.py` lines 15–37**: Caches engines per URL (excluding `:memory:`), passes `check_same_thread=False` and runs `PRAGMA foreign_keys=ON` on SQLite connections, ensuring cascade deletes behave identically on SQLite and Postgres.
- **`0001_initial_schema.py`**: Creates all 8 initial tables cleanly; executed at container start via `alembic upgrade head`.

---

## 4. Authentication & API Routers

### `apps/api/app/security.py` (Lines 1–58)
- `hash_password` / `verify_password`: uses `argon2.PasswordHasher()` (returns `False` cleanly on `VerifyMismatchError`).
- `create_access_token` / `decode_access_token`: signs HS256 JWTs with `sub`, `is_guest`, `iat`, `exp` (capping guest TTL at `min(jwt_expire_minutes, 180)`).

### `apps/api/app/api/v1/auth.py` (Lines 1–151)
- `POST /register` (lines 47–73) & `POST /login` (lines 78–94) & `POST /guest` (lines 99–118): Rate-limited by `@limiter.limit(get_auth_limit)`. Guests cannot log in with passwords (`user.is_guest` check in `login`).
- `DELETE /account` (lines 122–151): Loops over `current_user.resumes`, `answers.audio_path`, and `report.pdf_path` to delete physical files on disk before `db.delete(current_user)` cascades DB rows.

### `apps/api/app/api/v1/resumes.py` (Lines 1–178)
- `POST /resumes` (`@limiter.limit(get_upload_limit)`, lines 46–98): validates upload bytes, runs 10s subprocess extraction, checks `len(cleaned.strip()) >= 20` (`422 UNREADABLE_RESUME` on image-only scans), extracts `ResumeProfile`, sets `delete_after = now + timedelta(days=settings.retention_days)`.
- `GET /{resume_id}` (lines 102–113), `PUT /{resume_id}/profile` (lines 117–144), `DELETE /{resume_id}` (lines 148–178): enforce `resume.user_id == current_user.id` (`403 FORBIDDEN` otherwise); `PUT` recomputes `parse_confidence`.
- `_build_detail_response` (lines 28–41): sets `low_confidence_warning` whenever `parse_confidence < 0.5`.

### `apps/api/app/api/v1/interviews.py` (Lines 1–387)
- `POST /interviews` (`@limiter.limit(get_llm_limit)`, lines 150–166): plans interview questions and returns question 1.
- `POST /{interview_id}/answers` (`@limiter.limit(get_llm_limit)`, lines 171–194): calls `submit_answer` synchronously for fast next-question/follow-up navigation, then queues `_run_background_post_answer` (lines 56–145) to refine provisional scores with `judge_answer_full` and, when `done=True`, invoke `build_and_store_report`.
- `POST /{interview_id}/audio` (`@limiter.limit(get_upload_limit)`, lines 199–290): validates/stores audio, converts to 16 kHz WAV, runs `faster-whisper` (`compute_metrics_from_transcription`), deletes audio unless `keep_audio=True`, saves metrics inside `interview.settings_json["pending_audio"][question_id]`, and gracefully returns `fallback_to_text=True` when local STT throws non-`AppError` failures.
- `POST /{interview_id}/finish` (lines 294–304), `GET /{interview_id}` (lines 308–314), `GET ""` (lines 318–355), `DELETE /{interview_id}` (lines 359–387): handle early completion, state recovery across server restarts, paginated history with report scores, and cascade deletion + file unlinking.

### `apps/api/app/api/v1/reports.py` (Lines 1–117) & `meta.py` (Lines 1–86) & `health.py` (Lines 1–52)
- **`reports.py`:** `_load_authorized_interview` (lines 22–30) enforces `404` / `403`. `GET /report` (lines 41–65) and `GET /report.pdf` (lines 75–117) return `409 INTERVIEW_NOT_FINISHED` for `planned`/`active`, `202 ReportPendingResponse` when `status == "scoring"` without a stored report, and `200` `ReportPayload` or `FileResponse(..., media_type="application/pdf")` once built (regenerating missing PDF files idempotently).
- **`meta.py`:** Serves `GET /meta/roles` (from `list_role_profiles()`) and `GET /meta/privacy` (exposing non-secret privacy/retention policy details to `SettingsPage.tsx`).
- **`health.py`:** `/healthz` (process liveness) and `/readyz` (executes `SELECT 1` + `settings.validate_llm_privacy()`, returning `503` if DB or privacy check fails).

---

## 5. LLM Providers, Router & Prompts

### `apps/api/app/llm/base.py` (Lines 1–157)
- Defines `LLMProvider` Protocol, error hierarchy (`LLMRetryableError`, `LLMProviderError`, `LLMOutputError`, `PrivacyViolationError`), markdown-fence stripper `extract_json_payload`, and `generate_model()` (lines 76–157), which appends schema-validation errors for 1 automatic repair attempt before raising `LLMOutputError`.

### `apps/api/app/llm/ollama.py` (Lines 1–82) & `openai_compat.py` (Lines 1–91)
- Both map timeouts, transport errors, `429`, and `>= 500` HTTP codes to `LLMRetryableError` (eligible for Tenacity retries + fallback) and non-retryable `4xx` codes to `LLMProviderError`.
- `OllamaProvider` posts to `/api/chat` with `stream=False` and native `format: json_schema`.
- `OpenAICompatProvider` posts to `/chat/completions` with `response_format={"type": "json_object"}` and real usage counters.

### `apps/api/app/llm/router.py` (Lines 1–260)
- `CircuitBreaker` (lines 26–58): tracks `consecutive_failures`, opens at `failure_threshold=5`, and transitions to half-open probe after `recovery_timeout_s=60.0`.
- `LLMRouter.generate` (lines 126–209): calls `_enforce_privacy` (`PRIVACY_MODE=local` blocks remote endpoints), retries primary (`stop_after_attempt(3)` via Tenacity), records failures, switches to fallback provider (`MockProvider` default in dev) when primary exhausts or circuit is open, and emits safe telemetry via `emit_llm_observability_span`.

### `apps/api/app/llm/mock.py` (Lines 1–451) & `apps/api/app/prompts/`
- `prompts/__init__.py` parses YAML frontmatter (`version: ...`) + `SYSTEM:` / `USER:` sections from `extract_resume.md`, `plan_questions.md`, `judge.md`, `followup.md`, and `coach.md`.
- `MockProvider` inspects prompt XML tags (`<resume_text>`, `<num_questions>`/`<profile>`, `<question>+<answer>`, `<weaknesses>`, `<structured_input>`) to emit deterministic, rubric-calibrated JSON, reproducing injection detection, buzzword penalties (`<= 2`), length-fluff resistance, and verbatim substring quotes offline.

---

## 6. Resume Validation, Subprocess Parser & PII Redaction

### `apps/api/app/services/resume_parser.py` (Lines 1–190) & `_resume_extract_worker.py` (Lines 1–122)
- `validate_and_store_upload` (lines 68–112): checks non-empty bytes, size `<= max_upload_mb * 1024 * 1024` (`413`), rejects `.docm` (`415`), validates magic header `%PDF-` + page count `1..max_pdf_pages` (`pymupdf`) OR `PK\x03\x04` DOCX archive containing `word/document.xml` without `vbaproject.bin` or forbidden inner extensions (`.zip`, `.exe`, `.ps1`, `.docm`, etc.). Saves using UUID filename under `STORAGE_DIR/uploads/`.
- `extract_text_in_subprocess` (lines 115–157): executes `python -m app.services._resume_extract_worker <path> <type>` with `timeout=10s`. `_resume_extract_worker.py` uses `import pymupdf` (avoiding `fitz` stdout deprecation banner that corrupts JSON stdout), detects two-column PDF layouts (`_extract_pdf_page_text`, lines 8–28), and cascades `PyMuPDF -> pdfplumber -> pytesseract OCR (when binary installed)`.
- `clean_resume_text` (lines 160–190): rejoins hyphenated line wraps and removes headers/footers repeated across pages.

### `apps/api/app/services/resume_extractor.py` (Lines 1–272)
- `redact_resume_pii` (lines 87–105): masks emails, URLs, phones, street/PIN addresses, and the leading 2–4 word capitalized candidate name line (`CANDIDATE`) before cloud extraction calls (`cfg.privacy_mode == "cloud"`).
- `SKILL_ALIASES` & `normalize_skills` (lines 17–121): maps aliases (`py`->`Python`, `k8s`->`Kubernetes`, `rag`->`Retrieval-Augmented Generation`, `llm`->`LLM APIs`, etc.) deduplicating case-insensitively.
- `extract_resume_profile` (lines 226–272): calls `generate_model(ResumeProfile, ...)` with fallback to `extract_resume_rule_based`, merges canonical text skills, and computes `parse_confidence` from section coverage (`skills`, `experience/projects`, `education`) and text length.

---

## 7. Roles, Question Planner & Interview Engine

### `apps/api/app/services/role_loader.py` (Lines 1–62)
- Loads YAML profiles (`genai_engineer`, `backend_engineer`, `ml_engineer`, `data_scientist`, `fullstack_engineer`) and `question_bank.yaml` from `apps/api/app/data/roles/`.

### `apps/api/app/services/question_planner.py` (Lines 1–239)
- `_compute_type_counts` (lines 29–38): distributes `num_questions` across resume, technical, behavioral, and situational (`8 -> 3, 3, 1, 1`).
- `plan_interview_questions` (lines 157–239): makes up to 2 LLM attempts (`temperature=0.2`), filters duplicate questions with token Jaccard similarity `>= 0.6` (`_is_duplicate`), ensures `resume_ref` is populated on `"resume"` questions, and backfills or falls back cleanly to `build_fallback_plan` (`question_bank.yaml`) on LLM failure.

### `apps/api/app/services/interview_engine.py` (Lines 1–570)
- **Lines 48–143 (`create_interview_session`)**: enforces `guest_daily_interview_cap` over the past 24 hours (`429 GUEST_DAILY_LIMIT`), checks resume ownership, plans questions, persists `Interview` (`status="active"`) and `Question` rows.
- **Lines 311–517 (`submit_answer`)**: checks active status & 45-minute timeout (`_MAX_INTERVIEW_SECONDS = 2700`), verifies `target_q.idx == current_idx`, attaches any consumed `pending_audio` delivery metrics so transcript edits keep original audio confidence scores, runs fast single-pass judge (`_score_answer_provisional`), checks follow-up rule (`type != "followup" and depth < 3 and followups_for_q < 1 and total_followups < 3`), shifts later `Question.idx` if inserting a follow-up or adapts next question difficulty (`depth >= 4` steps up, `<= 2` steps down), sets `status="scoring"` when done, and returns `LiveFeedback` ONLY when `settings.show_live_feedback` is True.
- **Lines 520–570 (`get_interview_status`, `finish_interview`)**: reconstructs active question index/progress cleanly after server restarts and flips active sessions to `"scoring"` on early finish.

---

## 8. Rubric Judge, Delivery Metrics & Score Aggregation

### `apps/api/app/data/scoring_config.yaml` (Lines 1–47) & `services/delivery_metrics.py` (Lines 1–81)
- Defines Hinglish/English fillers (`um`, `uh`, `like`, `matlab`, `toh`, `yaani`, etc.), hedges (`maybe`, `i think`, etc.), delivery penalty thresholds (`filler_rate_warn=6.0`, `filler_rate_high=10.0`, `wpm_min=90`, `wpm_max=180`, `pause_count_long_max=3`, `hedge_rate_max=3.0`, `response_latency_s_max=8.0`), rubric weights, and readiness bands (`>=80` Strong, `>=65` Good minor gaps, `>=50` Needs work, `<50` Not ready yet).
- `compute_delivery_metrics` starts confidence at `5`, subtracts penalties per threshold, and floors at `1` (`None` when `include_confidence=False`).

### `apps/api/app/services/judge.py` & `topic_coverage.py` (Phase 14 Validation & Package H)
- `run_answer_gate_checks`: no-LLM rejection for `"echo"` (Jaccard `>= 0.85` to question), `"too_short"` (`< 15` tokens), and `"gibberish"`.
- `_verify_evidence_and_cap`, `_apply_evidence_caps`, & `_judge_once`: normalizes whitespace/case to check every evidence quote is an exact substring of the answer; triggers 1 repair retry if any quote fails; otherwise flags `"evidence_unverified"` and caps affected dimensions at `3`. Supports optional train-only `<anchor_examples>`, single-dimension prompts (`judge_per_dimension`), JSON-schema toggle (`judge_use_json_schema`), and `first_try_valid` tracking (`LLMResult.repaired`).
- `topic_coverage.py` (`compute_topic_coverage`, `ollama_embed_texts`, `cosine_similarity`): optional Package H embedding feature (`ENABLE_TOPIC_COVERAGE=false` by default, `OLLAMA_EMBED_MODEL=nomic-embed-text`, threshold `0.45`) passing `<topic_coverage>` / `<missing_topics>` and applying the `coverage < 0.2 -> depth <= 3` sanity cap.
- `judge_answer_full_detailed`: runs `JUDGE_RUNS` evaluations, triggers a 3rd tie-breaker if run 1 and run 2 differ by `> 1` point, and returns medians, representative evidence, and provider provenance (`JudgeEvaluation`).

### `apps/api/app/services/aggregator.py` (Lines 1–139)
- `compute_answer_score` (lines 11–38): applies `0.35*depth + 0.25*clarity + 0.20*relevance + 0.20*confidence`, redistributing to `0.4375*depth + 0.3125*clarity + 0.25*relevance` when `confidence is None`, then scales `(score_1_5 - 1) / 4 * 100`.
- `aggregate_interview_scores` (lines 70–139): computes competency-weighted mean `interview_score` (resume questions use mean competency weight), computes `skill_coverage`, and combines `0.70*interview_score + 0.30*(100*skill_coverage)` into `role_fit_score` and band.

---

## 9. Voice STT & TTS Pipeline

### `apps/api/app/services/stt.py` (Phase 12 Domain-Vocab & Env-Driven STT)
- `build_stt_domain_prompt` (strips emails, phones, URLs, and address/PII markers while keeping `< 200` tokens): builds `initial_prompt` and `hotwords` dynamically from `ResumeProfile.skills` and role competency topics without ever transmitting personal info.
- `_load_16khz_mono_float32` & `transcribe_with_faster_whisper`: decodes WAV PCM frames directly into `numpy.float32` (bypassing PyAV `metadata_errors`), caches `WhisperModel` per `(stt_model, stt_device, stt_compute)`, passes `language=stt_language or None`, `beam_size=stt_beam_size`, `condition_on_previous_text=False` (prevents pause loop hallucinations), `initial_prompt`, `hotwords`, Silero VAD (`min_silence_duration_ms=400`), and `word_timestamps=True`.
- `compute_metrics_from_transcription`: sums pauses `> 0.7s` out of speaking duration, counts long pauses `> 2.0s`, extracts first-word latency, and delegates to `compute_delivery_metrics`.

### `apps/api/app/services/tts.py` & Question Audio Route
- `resolve_piper_binary`, `is_piper_available`, and `get_tts_cache_path` store Piper WAVs under `STORAGE_DIR/tts_cache/{sha256(text)}.wav`.
- `synthesize_question_audio` returns cached audio or runs `PIPER_BIN --model PIPER_MODEL --output_file ...`; `synthesize_with_edge_tts` raises `PrivacyViolationError` whenever `PRIVACY_MODE=local`.
- `GET /api/v1/interviews/{id}/questions/{question_id}/audio` (`interviews.py`) returns `audio/wav` with `X-TTS-Cache` (`hit`/`miss`) or HTTP `503 TTS_UNAVAILABLE`, handled gracefully in `InterviewRoomPage.tsx` with fallback to `window.speechSynthesis` and visible status notice.

---

## 10. Evaluation Report Builder & Multi-Page PDF

### `apps/api/app/services/report_builder.py` (Lines 1–559)
- `validate_coach_output` (lines 75–113): verifies every item in `strengths`, `gaps`, and `action_plan` cites a valid question (`Q\d+` or `linked_question_idx`) or matched/missing skill and rejects banned generic phrases (`_GENERIC_ADVICE_PATTERNS`: `"practice more"`, `"work harder"`, etc.).
- `_generate_coach_feedback` & `_build_fallback_coach` (lines 116–191, 271–335): runs `coach-v1`, triggers 1 corrective LLM retry if `validate_coach_output` fails, and builds deterministic question/skill-linked coaching items if the retry still fails.
- `build_and_store_report` (lines 348–559): idempotently checks `reports` table first (regenerating PDF if missing on disk), aggregates question blocks with `_build_better_answer_outline`, invokes `render_report_pdf`, inserts `Report`, sets `interview.status = "done"`, and recovers cleanly from unique-constraint `IntegrityError` races.

### `apps/api/app/services/pdf_report.py` (Lines 1–406)
- `_build_radar_chart_png` (lines 36–77): renders a 4-axis polar radar chart in headless Matplotlib `Agg` mode (`PolarAxes` cast for strict `mypy` compliance), marking `Confidence (N/A)` in text mode.
- `render_report_pdf` (lines 80–406): builds a multi-page ReportLab PDF (Page 1: role metadata, score table, radar PNG, top 3 strengths/gaps; Page 2: skill coverage & voice delivery table; Pages 3+: `KeepTogether` per-question scores, evidence quotes, strengths/weaknesses, better-answer outlines; Last page: 7-day action plan table, `"Practice feedback only. Not a hiring decision."` disclaimer, model/prompt provenance), escaping all dynamic strings via `_esc()` (`xml.sax.saxutils.escape`).

---

## 11. Retention Cleanup & Code Sandbox

### `apps/api/app/services/retention.py` (Lines 1–122)
- `purge_expired_data` (lines 30–102): removes resumes with `delete_after <= now`, old interviews (`started_at <= now - retention_days`), unlinks resume/audio/PDF files from `STORAGE_DIR`, removes orphan expired guest `User` rows, and logs only aggregate counts. Supports CLI execution (`python -m app.services.retention`).

### `apps/api/app/services/code_executor.py` (Lines 1–110)
- `ENABLE_CODE_EXECUTOR=false` by default (`run_tests` raises `RuntimeError` if disabled).
- In `prod`, requires Docker (`--network none --memory 256m --cpus 0.5 --pids-limit 64 --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m` `# nosec B108`). Host subprocess execution is allowed strictly when `ENV=dev`.

---

## 12. Pydantic API & Internal Schemas (`apps/api/app/schemas/`)

- `common.py`: `HealthResponse`, `ReadyResponse`, `ErrorDetail`, `ErrorResponse`.
- `resume.py`: `Project`, `Experience`, `ResumeProfile` (`parse_confidence: 0..1`), `ResumeDetailResponse` (`low_confidence_warning`).
- `interview.py`: `QuestionPlanItem`, `QuestionPlanBatch`, `InterviewCreateRequest` (`num_questions: 3..12`), `InterviewCreateResponse`, `LiveFeedback`, `AnswerSubmitRequest` (`max_length=2000`), `AnswerSubmitResponse`, `InterviewFinishResponse`, `InterviewStatusResponse`, `InterviewHistoryResponse`.
- `scoring.py`: `DimScore` (`score: 1..5`), `JudgeResult`, `DeliveryMetrics`.
- `audio.py`: `AudioTranscriptResponse` (returns transcript, `delivery_metrics`, `real_time_factor`, `audio_retained`, `fallback_to_text`).
- `report.py`: `ReportOverall`, `ReportDimensions`, `ReportQuestionScores`, `ReportQuestionBlock`, `ReportDelivery`, `ReportSkills`, `ActionItem` (`day: 1..7`, `linked_question_idx`, `done_when`), `CoachOutput`, `ReportMeta`, `ReportPayload`, `ReportPendingResponse` (`202` payload).

---

## 13. React + TypeScript Frontend & OpenAPI Codegen (`apps/web/`)

- **`package.json` / `tsconfig.json` / `vite.config.ts`**: React 18, TypeScript (`strict`, `noUnusedLocals`), Vite proxy forwarding `/api`, `/healthz`, `/readyz` to `VITE_API_PROXY_TARGET` (default `http://127.0.0.1:8000`), Playwright config pointing at `../../tests/e2e`.
- **`src/api/schema.d.ts` & `src/api/client.ts`**: Types generated from `../../docs/openapi.json` via `npm run gen:api`. Uses `openapi-fetch`, `XMLHttpRequest` for upload progress events (`uploadResume`), authenticated Blob fetching for PDF downloads (`downloadReportPdf`), `202` detection in `getReport`, and automatic session clearing on `401`.
- **`src/lib/auth.ts` & `src/components/{Layout,ErrorBanner}.tsx`**: Stores Bearer session in `localStorage`; `ErrorBanner` renders explicit user guidance for `401`, `429`, and `5xx` (with `request_id`).
- **`src/pages/`**:
  - `LandingPage.tsx`: sign in, create account, and `"Continue as Guest"`.
  - `NewInterviewPage.tsx`: drag-and-drop upload, progress bar, editable skills/projects/experience, `parse_confidence` warning, role/level/mode/count/JD config.
  - `InterviewRoomPage.tsx`: progress bar, timer, `SpeechSynthesis` read-aloud + visible **Audio Captions**, `MediaRecorder` WebM upload with opt-in `keep_audio` (default off) + editable transcript confirmation + graceful STT fallback notice, live feedback rendered only when returned by API.
  - `ProcessingPage.tsx`: polls `/report` every 1s across `202 -> 200` and navigates on completion.
  - `ReportPage.tsx`: KPI cards, Recharts `RadarChart`, matched/missing skills, voice delivery stats, accessible `<button aria-expanded>` question accordions with verbatim quote blockquotes, 7-day plan table, PDF Blob download, Delete Data button.
  - `HistoryPage.tsx`: Recharts `AreaChart` score trend and paginated session table.
  - `SettingsPage.tsx`: `/meta/privacy` disclosure cards + `"Delete My Account and Data"` flow.
- **XSS Rule:** Every string returned by backend/LLM renders as a React text node (no `dangerouslySetInnerHTML`).

---

## 14. Containers, CI, Local Launchers, Evals & Tests

- **Containers (`docker/`, `docker-compose.yml`, `.dockerignore`)**: Multi-stage builds with non-root users (`appuser` UID 10001 on API, unprivileged `nginx` port 8080 -> host `5173` on Web), explicit `HEALTHCHECK`s, web CSP headers in `docker/nginx.conf`, `extra_hosts: ["host.docker.internal:host-gateway"]` + `LOCAL_LLM_HOSTS` including `host.docker.internal,ollama`, `ALLOW_MOCK_FALLBACK=false` default, and optional `ollama` and `postgres` compose profiles (`research/` and tests excluded via `.dockerignore`).
- **CI & Automation (`.github/workflows/ci.yml`, `.github/dependabot.yml`, `scripts/start_local.*`)**: Runs `ruff`, `mypy`, `pytest --cov=apps/api/app --cov-fail-under=75`, `bandit -r apps/api/app -ll`, `pip-audit`, OpenAPI sync assertion + artifact upload, `npm run typecheck`/`build`/`npm audit` + Playwright E2E, and multi-stage Docker builds. Local scripts (`start_local.ps1` / `start_local.sh`) run Alembic migrations + backend + Vite frontend in one command.
- **Evals & Tests (`evals/`, `tests/`)**:
  - `evals/resume_eval/`: 10 multi-format/adversarial resumes (`skills_recall = 1.0`).
  - `evals/judge_eval/`: 45 existing Q&A pairs marked `"label_source": "synthetic"` in `dataset.jsonl` (excluded from headline metrics), `make_label_sheet.py` (`label_sheet.csv` blind 10-column template), `import_labels.py` (strict 1..5 validation requiring both raters, preserving raw ratings + mean `reference_score`), `agreement.py` (human-human Spearman and within-1%), `bench_models.py` (3-repeat multi-model evaluation + ablations + VRAM telemetry), `run_eval.py`, `smoke_report.md`, and honest `report.md`.
  - `evals/voice_eval/`: `bench_stt.py` (WER, domain-term accuracy, RTF, P50/P95 across `tiny`/`base`/`small`), `clips/README.md`, `report.md`.
  - **`apps/api/app/core/errors.py` & `Score` / `Session` (`db/` & `migrations/`):**
  - `errors.py` maps uncaught `LLMUnavailableError` / `LLMError` to HTTP `503 LLM_UNAVAILABLE` inside the unified JSON error envelope.
  - `Score` stores `judge_provider` alongside `judge_model`, migrated forward cleanly by `migrations/versions/0002_add_score_judge_provider.py` (Lines 1–32).
  - `apps/api/app/db/session.py` adds `_ensure_additive_columns` inside `init_db` to idempotently add `scores.judge_provider` on pre-Phase-11 SQLite dev databases without requiring a DB wipe.
- **`api/v1/health.py`, `api/v1/dev.py` & `llm/ollama.py` (Lines 1–154):**
  - `check_ollama_models` (`ollama.py` lines 22–67) queries `/api/tags` (`timeout_s=3.0`) and checks pulled tags for every configured interviewer, judge, and fallback model; `/readyz` returns HTTP `503` (`LLM_UNAVAILABLE` or `LLM_MODEL_MISSING`) if Ollama is unreachable or a model is not pulled.
  - `OllamaProvider.generate` (`ollama.py` lines 92–154) passes `format: json_schema`, `keep_alive`, `options.num_ctx`, and per-role timeouts (`30s` interviewer, `90s` judge), tagging `LLMResult.provider = "ollama"`.
  - `api/v1/dev.py` (Lines 1–47) exposes `GET /api/v1/dev/metrics` returning `DevMetricsResponse` in dev and HTTP `404 NOT_FOUND` when `ENV=prod`.
- **Mock Safety & Banner (`llm/router.py`, `interview_engine.py`, `report_builder.py`, `pdf_report.py`, `ReportPage.tsx`):**
  - `LLMRouter` never silently falls back to `MockProvider` unless `ENV=dev` with `ALLOW_MOCK_FALLBACK=true`; secondary resilience uses optional `LLM_FALLBACK_MODEL` on the real provider or raises `LLMUnavailableError` (`503`).
  - `interviews.py` passes both `judge` and `interviewer` routers into `submit_answer` so follow-up generation honors `LLM_MODEL_INTERVIEWER` and tracks `used_mock_interviewer`. Background `LLMError` failures transition `interview.status = "failed"`.
  - `ReportMeta` persists `judge_provider`, `judge_model`, `interviewer_provider`, `interviewer_model`, and `used_mock`; when `used_mock=true`, `ReportPayload.mock_warning`, the PDF cover header, and `ReportPage.tsx` render `"Generated with the mock provider - not a real evaluation"`.

- `tests/{unit,integration,security,e2e}/`: Python unit/integration/security tests (`>=75%` app coverage, including Phases 11-14 test suites) + 2 Playwright browser tests (desktop + mobile viewport).
