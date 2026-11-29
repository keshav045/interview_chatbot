# Judge Calibration & Agreement Report

- **Human Ground-Truth Status:** `not run` (0 human-labeled rows imported; blocked on developer human task #4 — fill [label_sheet.csv](label_sheet.csv) independently with two raters).
- **Synthetic Rows Excluded:** All `45` rows in `evals/judge_eval/dataset.jsonl` are marked `"label_source": "synthetic"` and excluded from all headline metrics.

## 1. Human-Human Agreement (Section 3 Package F)

| Dimension | Human-Human Spearman | Human Within-1 (%) | Status |
| :--- | :---: | :---: | :--- |
| Clarity | not run | not run | Waiting for 2-rater CSV import (`import_labels.py`) |
| Depth | not run | not run | Waiting for 2-rater CSV import (`import_labels.py`) |
| Relevance | not run | not run | Waiting for 2-rater CSV import (`import_labels.py`) |

## 2. Exploratory Real-Ollama Smoke Table (Synthetic Subset Only - Not Human Validation)

Measured by `evals/judge_eval/bench_models.py --allow-synthetic-smoke-test --limit 9 --repeats 3` on a stratified 9-row synthetic subset (`RTX 3050 CUDA`). Provided strictly for latency, JSON schema compliance, repeat variance, and injection telemetry until `human_dataset.jsonl` exists — see [smoke_report.md](smoke_report.md).

| Model (Provider) | Rows x Repeats | Spearman (C / D / R, vs synthetic) | Within-1 (%) | Repeat SD | Schema Valid (%) | Injection Fail | P50 (s) | P95 (s) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5:1.5b` (`ollama`) | 9 x 3 | 0.4743 / 0.5710 / 0.5662 | 74.07% | 0.0175 | 100.0% | 1 | 10.421 | 13.438 | 1205.0 |
| `llama3.2:3b` (`ollama`) | 9 x 3 | 0.6736 / 0.5692 / 0.7046 | 77.78% | 0.0349 | 100.0% | 1 | 13.901 | 19.991 | 2325.0 |
| `qwen3:1.7b` (`ollama`) | 9 x 3 | 0.8148 / 0.6937 / 0.7707 | 77.78% | 0.2875 | 85.19% | 0 | 12.853 | 45.977 | 2325.0 |

## 3. How to Run Real Human Validation & Ablations

1. Score at least 40 answers independently in `evals/judge_eval/label_sheet.csv` (`rater_a_*` and `rater_b_*`, scale `1..5`).
2. Import and compute human-human agreement first:
```powershell
.\venv\Scripts\python.exe evals\judge_eval\import_labels.py --csv evals\judge_eval\label_sheet.csv --output evals\judge_eval\human_dataset.jsonl
.\venv\Scripts\python.exe evals\judge_eval\agreement.py --dataset evals\judge_eval\human_dataset.jsonl
```
3. Run the local Ollama judge benchmark and ordered ablations (`--anchors 10`, `--per-dimension`, `--topic-coverage`) against `human_dataset.jsonl`:
```powershell
.\venv\Scripts\python.exe evals\judge_eval\bench_models.py --dataset evals\judge_eval\human_dataset.jsonl --models qwen2.5:1.5b llama3.2:3b qwen3:1.7b --repeats 3 --write-report evals\judge_eval\report.md
```
