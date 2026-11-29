# InterviewX 5-Minute Live Demo Script

Goal: Show a fresh-clone start, resume upload with PII protection, resume-grounded interview + follow-up, evidence-backed report + PDF export, privacy controls, and switching to a real local or free-tier LLM.

## 0:00 - 0:45 | Start the App in Offline Mock Mode

Run one command from the repository root:

- **Docker Compose (Linux/macOS/Docker Desktop):**
  ```bash
  cp .env.example .env
  docker compose up --build
  ```
- **Local Script (Windows PowerShell):**
  ```powershell
  ./scripts/start_local.ps1
  ```

Open `http://localhost:5173`. Explain that zero paid API keys or external cloud calls are required (`LLM_PROVIDER=mock`, `PRIVACY_MODE=local`).

## 0:45 - 1:45 | Auth, Resume Upload & Editable Profile

1. Click **Continue as Guest** on the Landing page.
2. Drag and drop `evals/resume_eval/samples/01_genai_standard.pdf` on the **New Interview** page.
3. Highlight the uploaded filename, parse confidence badge, and editable `skills`, `projects`, and `experience` fields; explain the `< 0.50` confidence warning banner (`08_junior_minimal.pdf` triggers it automatically).
4. Add a skill (e.g., `Redis`), click **Save Profile Edits**, pick Role = `GenAI Engineer`, Level = `Junior`, Question Count = `3`, Mode = `Text` (or `Voice`), and click **Start Interview**.

## 1:45 - 3:15 | Interview Room, Follow-up Probing & Reporting

1. Notice Question 1 references a concrete project from the uploaded resume (`resume_ref` badge).
2. Mention that **Read Question Aloud** uses browser `SpeechSynthesis` and renders explicit **Audio Captions** below the prompt.
3. Submit a short first answer (`"We used pgvector."`) to show an automatic dynamic follow-up question triggered when `depth < 3` (capped at 1 per question, max 3 per interview). Notice rubric scores are hidden mid-interview (`SHOW_LIVE_FEEDBACK=false`).
4. Submit substantive technical answers for the remaining questions citing trade-offs, latency metrics, and exact design decisions.
5. Watch the **Processing** page poll `GET /api/v1/interviews/{id}/report` (`202` -> `200`).

## 3:15 - 4:20 | Evidence-Grounded Report & Multi-Page PDF

1. On the **Report** page, review Role-Fit Score (`/100`), Readiness Band, Interview Score, Skill Coverage %, and the 4-dimension Recharts radar chart (`Confidence N/A` note in text mode).
2. Expand the **Per-Question Evidence and Breakdown** accordion to inspect exact verbatim **Evidence Quotes** pulled word-for-word from your answer, alongside strengths, weaknesses, and the **Better-Answer Outline**.
3. Review the **7-Day Action Plan** where every task and `"Done When"` target links explicitly to a question index or missing skill.
4. Click **Download PDF** to verify multi-page ReportLab PDF generation (cover + Matplotlib radar chart, skills + delivery, per-question blocks, 7-day plan, disclaimer `"Practice feedback only. Not a hiring decision."`, and model/prompt provenance).

## 4:20 - 5:00 | History, Privacy Controls & Real Provider Switch

1. Visit **History** to inspect session persistence and the chronological score trend chart.
2. Visit **Settings & Privacy** to show retention window disclosure (`RETENTION_DAYS=30`), cloud PII redaction rules, immediate raw audio deletion, and click **Delete My Account and Data** (deleting DB rows + disk artifacts cleanly).
3. Close by showing how switching to a real provider takes only three environment variables:
   - **Local Ollama:** `LLM_PROVIDER=ollama`, `LLM_MODEL_INTERVIEWER=qwen2.5:1.5b`, `LLM_MODEL_JUDGE=llama3.2:3b`, `ALLOW_MOCK_FALLBACK=false` (inside Docker Compose, set `LLM_BASE_URL=http://host.docker.internal:11434` and include `host.docker.internal` in `LOCAL_LLM_HOSTS`, or run `docker compose --profile ollama up`)
   - **Hosted Free Tier (OpenAI-compatible):** `LLM_PROVIDER=openai_compat`, `PRIVACY_MODE=cloud`, `LLM_BASE_URL=https://api.groq.com/openai/v1`, `LLM_API_KEY=...`, `LLM_MODEL_INTERVIEWER=llama-3.1-8b-instant`, `ALLOW_MOCK_FALLBACK=false`
   - Note: In `MockProvider` smoke runs, both the Report page and exported PDF render `"Generated with the mock provider - not a real evaluation"`.
