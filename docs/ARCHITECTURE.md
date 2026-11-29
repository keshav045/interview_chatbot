# InterviewX Architecture (Phase 0 Baseline)

This document tracks the evolving architecture of **InterviewX**, transitioning from the legacy **CodeMentor AI** baseline (`legacy-codementor-v1`) into the target modular platform.

## Current Runtime Architecture (Phase 0)

```
Browser (Streamlit Legacy UI :8501)
  |  Python requests -> API_URL (http://localhost:8000 or http://backend:8000 in Compose)
  |  Browser JS voice fetch -> PUBLIC_API_URL (http://localhost:8000)
  v
FastAPI Backend (:8000) [backend/main.py]
  |-- Settings (pydantic-settings BaseSettings in backend/settings.py, reads .env)
  |     |-- Dev mode: CORS defaults to http://localhost:5173; LiveKit dev fallback allowed
  |     |-- Prod mode: refuses missing/wildcard CORS_ORIGINS and missing/<32-char LiveKit secrets
  |-- Concurrency guard: threading.Lock (gen_lock)
  |-- ModelManager [backend/model_loader.py -> backend/inference.py]
  |     |-- Loads Qwen2.5-0.5B-Instruct + LoRA/QLoRA adapters if present on disk
  |     |-- Falls back cleanly to cpu-simulation when models/ weights are absent
  |-- Endpoints:
        |-- GET  /health, /models, /metrics, /livekit/token
        |-- POST /chat, /compare, /interview, /v1/chat/completions
```

## Phase 0 Tooling & Repository Structure

- **Python Target:** `3.11` pinned in `.python-version`, `Dockerfile`, and `.github/workflows/ci.yml` (local developer host currently uses Python `3.13.7` in `venv/`).
- **Dependencies Split:**
  - `requirements/base.txt`: Core FastAPI, Pydantic v2, pydantic-settings, Streamlit, LiveKit API, YAML/CSV utilities.
  - `requirements/dev.txt`: `pytest`, `httpx`, `ruff`, `pre-commit`.
  - `requirements/research.txt`: Legacy fine-tuning and evaluation ML stack (`torch`, `transformers`, `peft`, `trl`, `evaluate`, etc.).
  - `requirements.txt`: Includes `base.txt` and `research.txt` for Phase 0 container compatibility.
- **Quality & CI:** `ruff` (`pyproject.toml`), `.pre-commit-config.yaml`, and `.github/workflows/ci.yml`.
- **Legacy Reference:** Detailed line-by-line documentation of the legacy codebase is stored in `gemini.md` (scheduled to move to `docs/LEGACY_CODEMENTOR.md` in Phase 1).

## Planned Next Architecture (Phase 1+)

Phase 1 will restructure the codebase into `apps/api/app/` (FastAPI routers, services, LLM router, SQLAlchemy + Alembic), `apps/web/` (React + TypeScript), `apps/demo/` (frozen Streamlit legacy app), `research/` (archived CodeMentor training/eval assets), and `evals/` (judge and resume evaluation suites).
