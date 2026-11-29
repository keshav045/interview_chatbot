# Legacy Research Assets (CodeMentor AI)

This directory preserves the original **CodeMentor AI** (`legacy-codementor-v1`) empirical LLM fine-tuning study and legacy runtime components for portfolio reference. These files are excluded from the InterviewX production runtime and Docker images.

## Contents

- `configs/` — YAML training and ablation specs for `Qwen2.5-0.5B-Instruct` and `Qwen2.5-1.5B-Instruct` (Full FT, LoRA, QLoRA, ranks 8/16/64, all-linear).
- `dataset/` — Curriculum generator (`build_dataset.py`), deduplication & `GroupShuffleSplit` pipeline (`prepare_data.py`), raw JSONL (830 items), and splits (`train.jsonl`, `val.jsonl`, `test.jsonl`).
- `evaluation/` — Legacy pass-rate / ROUGE evaluation runner, human rubric (`rubric.md`), general capability prompts, and reference Docker sandbox (`code_executor.py`).
- `notebooks/` — Six Google Colab notebooks (`01` through `06`) and `generate_notebooks.py`.
- `results/` — Benchmark CSV (`metrics.csv`), scientific report (`report.md`), plot script (`plot_metrics.py`), and generated PNG charts.
- `legacy_backend/` — Original CodeMentor AI FastAPI server (`/chat`, `/compare`, `/metrics`, `/interview`, `/livekit/token`, `/v1/chat/completions`) and PyTorch/PEFT simulation loader.
- `livekit/` — Original experimental LiveKit WebRTC voice worker (`voice_agent.py`, out of scope for InterviewX v1).
- `CodeMentor_AI_Revised_Build_Plan.pdf` — Original CodeMentor AI build specification.
