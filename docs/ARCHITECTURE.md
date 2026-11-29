# InterviewX Architecture (Phase 4 Database & Interview Engine)

**InterviewX** is a resume-based AI technical interview and evaluation platform.

## Repository Layout

```
interview_chatbot/
  apps/api/
    alembic.ini            # Alembic migration config reading DATABASE_URL from Settings
    migrations/            # Versioned SQLAlchemy migrations (0001_initial_schema)
    app/
      main.py              # FastAPI app factory, lifespan runtime & DB initialization
      config.py            # pydantic-settings BaseSettings & prod guardrails
      deps.py              # Settings, DB session, and JWT Bearer current_user dependencies
      security.py          # Argon2 password hashing and PyJWT token helpers
      api/v1/              # auth, resumes, interviews, reports, health routers
      core/                # structlog JSON logging, error envelope, request_id middleware
      db/                  # SQLAlchemy 2 base, session/engine, 8 ORM tables
      services/            # code_executor, resume_parser, resume_extractor, role_loader,
                           # question_planner, interview_engine
      llm/                 # LLMProvider protocol, Mock/Ollama/OpenAICompat, LLMRouter
      prompts/             # Versioned prompt markdown templates
      data/roles/          # 5 YAML role profiles + question_bank.yaml
      schemas/             # common, resume, interview, scoring Pydantic contracts
  apps/web/                # React + TypeScript frontend (Phase 8)
  apps/demo/               # Frozen legacy Streamlit demo
  evals/                   # resume_eval/ and judge_eval/
  research/                # Archived CodeMentor AI research artifacts
  tests/                   # unit/, integration/, e2e/
```

## Runtime Architecture (Phases 1-4)

1. **Persistence & Migrations (`apps/api/app/db/`, `migrations/`)**:
   - 8 relational tables (`users`, `resumes`, `interviews`, `questions`, `answers`, `scores`, `reports`, `audit_events`) via SQLAlchemy 2 + Alembic.
   - `audit_events` stores event metadata only (no resume text or candidate answers).
2. **Authentication & Authorization (`security.py`, `deps.py`, `api/v1/auth.py`)**:
   - Argon2 password hashing + short-lived JWT access tokens (`register`, `login`, `guest`).
   - Every resume and interview route enforces owner checks (`resource.user_id == current_user.id`) to prevent IDOR.
3. **Question Planning (`services/question_planner.py`, `data/roles/`)**:
   - Loads competency-weighted role profiles (`genai_engineer`, `backend_engineer`, `ml_engineer`, `data_scientist`, `fullstack_engineer`).
   - Plans `3 resume`, `3 technical`, `1 behavioral`, `1 situational` questions (default 8), deduplicates via token Jaccard similarity `< 0.6`, and falls back to `question_bank.yaml` after two LLM failures.
4. **Interview State Machine (`services/interview_engine.py`)**:
   - Persists active question index, follow-up count, and answers in SQLite/Postgres so sessions survive server restarts.
   - Triggers at most 1 follow-up per question (max 3 per interview) when `depth < 3`, adapts upcoming technical difficulty from the last two depths, and enforces the 45-minute session timeout.
