# InterviewX

**A Free-Stack, Resume-Grounded AI Mock Interview & Evaluation Platform**

InterviewX conducts structured text and voice mock interviews grounded in a candidate's uploaded resume, scores answers against transparent competency rubrics with verbatim quote evidence verification, and delivers an interactive web report plus a multi-page PDF coaching plan.

---

## Architecture Overview

```
+-------------------------------------------------------------------+
| React + TypeScript Frontend (apps/web, port 5173)                 |
| - OpenAPI-generated types (openapi-typescript + openapi-fetch)    |
| - Recharts Radar & Trend charts, MediaRecorder, SpeechSynthesis   |
| - Nginx reverse proxy + strict web CSP (docker/nginx.conf)        |
+--------------------------------+----------------------------------+
                                 | HTTPS / REST JSON + FormData
                                 v
+-------------------------------------------------------------------+
| FastAPI Backend (apps/api, port 8000)                             |
| - Security: Argon2 + PyJWT, IDOR ownership, slowapi rate limits   |
| - Resume Pipeline: magic-byte/page validation, 10s subprocess     |
|   PyMuPDF/pdfplumber/DOCX extraction, PII redaction, normalization|
| - Engine: YAML role profiles, Jaccard anti-repeat planner, depth  |
|   follow-up cap, difficulty adaptation, 45-min cap                |
| - Voice Pipeline: ffmpeg 16kHz mono WAV, Silero VAD +             |
|   faster-whisper timestamps, deterministic delivery confidence     |
| - Evaluator: Gate checks, verbatim quote check, multi-run median  |
| - Reports: Linked coach-v1 plan, Matplotlib radar + ReportLab PDF |
+----------------+-------------------------------+------------------+
                 |                               |
                 v                               v
+--------------------------------+  +-------------------------------+
| SQLite / Postgres + Alembic    |  | LLMRouter (privacy_mode guard)|
| - 8 normalized tables          |  | - MockProvider (offline demo) |
| - Storage volume + 30d purge   |  | - Ollama (localhost)          |
+--------------------------------+  | - OpenAI-compatible free tier |
                                    +-------------------------------+
```

---

## Quickstart (Fresh Clone to Running Demo in < 10 Minutes)

### Option A: One-Command Local Start (Recommended on Windows / Dev Hosts)

Requires Python 3.11+ and Node.js 20+.

1. **Create virtual environment & install API dependencies:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\pip.exe install -r requirements/base.txt -r requirements/dev.txt
   ```
2. **Install frontend packages:**
   ```powershell
   cd apps/web
   npm install
   cd ..\..
   ```
3. **Run API migrations + backend + web UI in one command:**
   - Windows PowerShell:
     ```powershell
     ./scripts/start_local.ps1
     ```
   - macOS / Linux Bash:
     ```bash
     ./scripts/start_local.sh
     ```
4. Open `http://127.0.0.1:5173`, click **Continue as Guest**, and upload a sample resume from `evals/resume_eval/samples/01_genai_standard.pdf`.

### Option B: Docker Compose (Multi-Stage Containers)

Starts the non-root FastAPI (`8000`) and Nginx+React (`5173`) services using `MockProvider` by default:

```bash
cp .env.example .env
docker compose up --build
```

Optional profiles:
- **Local Ollama LLM container:** `docker compose --profile ollama up`
- **Postgres 16 database container:** `DATABASE_URL=postgresql://interviewx:interviewx@postgres:5432/interviewx docker compose --profile postgres up`

---

## Switching to a Real LLM Provider (3 Environment Variables)

InterviewX runs cleanly in zero-cost `MockProvider` mode by default (`LLM_PROVIDER=mock`). Switch providers using environment variables:

1. **Local Ollama (privacy-first, stays on `localhost`):**
   ```env
   LLM_PROVIDER=ollama
   LLM_MODEL_INTERVIEWER=qwen2.5:1.5b-instruct
   LLM_MODEL_JUDGE=qwen2.5:1.5b-instruct
   ```
2. **OpenAI-compatible Free Tier (e.g., Groq, OpenRouter, Together):**
   ```env
   LLM_PROVIDER=openai_compat
   PRIVACY_MODE=cloud
   LLM_BASE_URL=https://api.groq.com/openai/v1
   LLM_API_KEY=your-api-key
   LLM_MODEL_INTERVIEWER=llama-3.1-8b-instant
   LLM_MODEL_JUDGE=llama-3.1-8b-instant
   ```
   When `PRIVACY_MODE=local`, the router refuses all non-localhost URLs. When `PRIVACY_MODE=cloud`, contact details (email, phone, candidate name) are stripped from resume text before outbound extraction calls.

---

## Evaluation Benchmarks

### 1. Judge Calibration & Anti-Gaming (`evals/judge_eval/run_eval.py`)

Evaluated across **45 labeled Q&A pairs** spanning `genai_engineer`, `backend_engineer`, and `ml_engineer` (`evals/judge_eval/report.md`, `MockProvider`, `judge_runs=2`, `temperature=0.0`):

| Dimension | Human-Human Spearman | Judge vs Human Spearman (Target >= 0.6) | MAE |
| :--- | :---: | :---: | :---: |
| Clarity | 0.9732 | 0.9241 | 0.311 |
| Depth | 0.926 | 0.9406 | 0.356 |
| Relevance | 0.9461 | 0.8983 | 0.444 |

- **Within 1.0 point of human mean:** `94.07%` (target `>= 85%`)
- **Repeat-run standard deviation (3 runs):** `0.0` (target `<= 0.5`)
- **Length vs Depth correlation:** Human `0.8553`, Judge `0.8244`
- **Adversarial failures (prompt injection, buzzword stuffing, long empty answers):** `0`

### 2. Resume Extraction Eval (`evals/resume_eval/run_eval.py`)

Evaluated on **10 adversarial & multi-format resumes** (standard PDF, two-column PDF, Hinglish PDF, prompt-injection PDF, DOCX tables, hyphenated PDF, alias-heavy DOCX, minimal low-confidence PDF, PII-heavy PDF, image-only scanned PDF):

- **Normalized Skills Recall:** `1.0` (`57 / 57` expected skills across 9 text-extractable resumes)
- **Scanned image-only PDF (`10_scanned_image_only.pdf`):** Rejected cleanly with actionable `UNREADABLE_RESUME` error

### 3. Voice STT CPU Benchmark (`evals/voice_eval/run_voice_eval.py`)

Measured on Windows 11 CPU with `faster-whisper` (`base`, `int8`, Silero VAD, `word_timestamps=True`) across 5 spoken recordings:

- **Average Real-Time Factor (RTF):** `0.6613` (`0.9288` cold start; `0.4661`–`0.7931` warm), faster than real-time on CPU.

---

## UI Screenshots & Walkthrough

Captured during Playwright E2E execution against live FastAPI (`MockProvider`) and Vite servers:

| Desktop Landing | Desktop Report | Mobile Room/Report |
| :---: | :---: | :---: |
| ![Desktop Landing](docs/screenshots/desktop_landing.png) | ![Desktop Report](docs/screenshots/desktop_report.png) | ![Mobile Viewport](docs/screenshots/mobile_report.png) |

See [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for a step-by-step **5-Minute Demo Script**.

---

## Privacy, Security, and Known Limitations

- **Security & Ethics Verification:** Every row of the Section 15 security checklist is tracked in [docs/SECURITY_CHECKLIST.md](docs/SECURITY_CHECKLIST.md) (Argon2 + JWT, IDOR owner guards, 10s isolated upload parser subprocess, XML prompt delimiter isolation, `slowapi` rate limiting + daily guest cap, CSP/security headers, 30-day retention purge runner `python -m app.services.retention`, `bandit` clean, `pip-audit` clean, `npm audit` clean).
- **Known Limitations:**
  1. **Delivery confidence is a proxy:** Voice confidence (`1..5`) is derived deterministically from speaking pace, long pauses, filler words, hedge phrases, and latency — it is not a psychological measure. In text-only mode, Confidence is `N/A` and its rubric weight is redistributed across Depth, Clarity, and Relevance.
  2. **Small local models vs larger models:** Lightweight local models (`1.5B–3B`) judge technical nuance less reliably than larger models; always re-run `evals/judge_eval/run_eval.py` before switching production providers.
  3. **Practice feedback only:** Scores and reports carry the disclaimer `"Practice feedback only. Not a hiring decision."`
  4. **Local host verification note:** Docker CLI is not installed on the local Windows development host used for authoring, so multi-stage image builds are verified in GitHub Actions (`.github/workflows/ci.yml`) and validated structurally via `docker/api.Dockerfile`, `docker/web.Dockerfile`, and `docker-compose.yml`.

---

## Testing & Verification Commands

```powershell
# Lint & static types
.\venv\Scripts\ruff.exe check .
.\venv\Scripts\mypy.exe apps/api/app

# Unit, integration, and security tests with coverage gate (>= 75%)
.\venv\Scripts\pytest.exe tests/ -v --cov=apps/api/app --cov-fail-under=75

# Security scans
.\venv\Scripts\bandit.exe -r apps/api/app -ll
.\venv\Scripts\pip-audit.exe --progress-spinner=off

# Frontend build & Playwright desktop + mobile E2E
cd apps\web
npm run typecheck
npm run build
npm audit
npx playwright test
```

## Archived Research Code

The original **CodeMentor AI** Qwen2.5-0.5B LoRA / QLoRA fine-tuning notebooks, datasets, LiveKit agent prototype, and Streamlit comparison demo are archived under `research/` and `apps/demo/`, documented in [docs/LEGACY_CODEMENTOR.md](docs/LEGACY_CODEMENTOR.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
