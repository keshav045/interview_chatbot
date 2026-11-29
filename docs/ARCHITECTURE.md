# InterviewX Architecture (Phase 5 Scoring & Judge Evaluation)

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
      api/v1/              # auth, resumes, interviews, reports, health
      core/                # structlog JSON logging, error envelope, request_id middleware
      db/                  # SQLAlchemy 2 base, session/engine, 8 ORM tables
      services/            # code_executor, resume_parser/extractor, role_loader,
                           # question_planner, interview_engine, judge, delivery_metrics, aggregator
      llm/                 # LLMProvider protocol, Mock/Ollama/OpenAICompat, LLMRouter
      prompts/             # Versioned prompt markdown templates (judge-v1 frozen)
      data/                # scoring_config.yaml + roles/*.yaml + question_bank.yaml
      schemas/             # common, resume, interview, scoring Pydantic contracts
  apps/web/                # React + TypeScript frontend (Phase 8)
  apps/demo/               # Frozen legacy Streamlit demo
  evals/
    resume_eval/           # 10-resume extraction corpus and recall runner
    judge_eval/            # 45-pair dual-human calibration dataset, run_eval.py, report.md
  research/                # Archived CodeMentor AI research artifacts
  tests/                   # unit/, integration/, e2e/
```

## Runtime Architecture (Phases 1-5)

1. **Deterministic Gate & Delivery Metrics (`services/judge.py`, `services/delivery_metrics.py`)**:
   - Answers `< 15` words, gibberish, or question echoes receive deterministic floor scores without invoking any LLM.
   - `delivery_metrics.py` computes `words_per_minute`, `filler_rate`, `hedge_rate`, `pause_count_long`, `response_latency_s`, and a `1..5` proxy `confidence_score` configured via `data/scoring_config.yaml`.
2. **Evidence-Grounded Multi-Run Judge (`services/judge.py`)**:
   - Prompt `judge-v1` wraps untrusted inputs in delimiter tags and runs at temperature `0`.
   - Every non-empty evidence quote is checked as an exact substring (case-insensitive, whitespace-normalized); unverified quotes trigger one repair retry and otherwise cap the dimension at `3` with `evidence_unverified`.
   - `JUDGE_RUNS` (default `2`) runs are aggregated via median, triggering a 3rd tie-breaker run if two runs disagree by `> 1` point.
3. **Aggregation (`services/aggregator.py`)**:
   - Computes `answer_score_1_5` (redistributing confidence weight `0.20` when text-only), `answer_score_100`, competency-weighted `interview_score`, `skill_coverage`, `role_fit_score`, and bands (`Strong`, `Good, minor gaps`, `Needs work`, `Not ready yet`).
