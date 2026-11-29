# InterviewX Architecture (Phase 6 Voice Pipeline)

**InterviewX** is a resume-based AI technical interview and evaluation platform.

## Repository Layout

```
interview_chatbot/
  apps/api/
    alembic.ini            # Alembic migration config
    migrations/            # SQLAlchemy migrations
    app/
      main.py              # FastAPI app factory & startup checks
      config.py              # pydantic-settings BaseSettings & prod guardrails
      deps.py              # Settings, DB session, and JWT Bearer dependencies
      security.py          # Argon2 + PyJWT helpers
      api/v1/              # auth, resumes, interviews (incl. /audio), reports, health
      core/                # structlog JSON logging, error envelope, request_id middleware
      db/                  # SQLAlchemy 2 base, session/engine, 8 ORM tables
      services/            # code_executor, resume_parser/extractor, role_loader,
                           # question_planner, interview_engine, judge, delivery_metrics,
                           # aggregator, stt, tts
      llm/                 # LLMProvider protocol, Mock/Ollama/OpenAICompat, LLMRouter
      prompts/             # Versioned prompt markdown templates
      data/                # scoring_config.yaml + roles/*.yaml + question_bank.yaml
      schemas/             # common, resume, interview, scoring, audio Pydantic contracts
  apps/web/                # React + TypeScript frontend (Phase 8)
  apps/demo/               # Frozen legacy Streamlit demo
  evals/
    resume_eval/           # 10-resume extraction corpus and recall runner
    judge_eval/            # 45-pair dual-human calibration dataset, run_eval.py, report.md
    voice_eval/            # 5-recording speech benchmark measuring CPU RTF
  research/                # Archived CodeMentor AI research artifacts
  tests/                   # unit/, integration/, e2e/
```

## Runtime Architecture (Phases 1-6)

1. **Voice Upload & Transcoding (`services/stt.py`, `POST /api/v1/interviews/{id}/audio`)**:
   - Enforces 10 MB size cap, validates audio magic bytes, converts uploads to 16 kHz mono PCM WAV via `ffmpeg` (`imageio-ffmpeg` fallback), and enforces the 3-minute (`180s`) cap.
   - Decodes 16 kHz PCM frames directly into `numpy.float32` and runs `faster-whisper` (`base`, `int8`, Silero VAD, `word_timestamps=True`, language auto-detect English/Hinglish).
   - Computes WPM (excluding pauses `> 0.7s`), `filler_rate`, `hedge_rate`, `pause_count_long` (`> 2.0s`), `response_latency_s`, and proxy `confidence_score` (`1..5`).
   - Deletes audio immediately by default (`keep_audio=false`), preserves pending delivery metrics across transcript review/edits so the corrected text is scored while metrics stay tied to the original audio, and falls back gracefully (`fallback_to_text=true`) when STT is unavailable.
2. **Question Audio (`services/tts.py`)**:
   - Uses browser `SpeechSynthesis` by default (`TTS_ENGINE=browser`), with optional `piper` CLI synthesis (`TTS_ENGINE=piper`).
