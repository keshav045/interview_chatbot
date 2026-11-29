# Judge Calibration & Agreement Report

- **Human Ground-Truth Status:** `not run` (0 human-labeled rows imported; blocked on developer human task #4 — fill [label_sheet.csv](label_sheet.csv) independently with two raters).
- **Synthetic Rows Excluded:** All `45` rows in `evals/judge_eval/dataset.jsonl` are marked `"label_source": "synthetic"` and excluded from all headline metrics.

## 1. Human-Human Agreement (Section 3 Package F)

| Dimension | Human-Human Spearman | Human Within-1 (%) | Status |
| :--- | :---: | :---: | :--- |
| Clarity | not run | not run | Waiting for 2-rater CSV import (`import_labels.py`) |
| Depth | not run | not run | Waiting for 2-rater CSV import (`import_labels.py`) |
| Relevance | not run | not run | Waiting for 2-rater CSV import (`import_labels.py`) |

## 2. How to Import Real Human Labels & Compute Agreement

1. Score at least 40 answers independently in `evals/judge_eval/label_sheet.csv` (`rater_a_*` and `rater_b_*`, scale `1..5`).
2. Import and compute human-human agreement first:
```powershell
.\venv\Scripts\python.exe evals\judge_eval\import_labels.py --csv evals\judge_eval\label_sheet.csv --output evals\judge_eval\human_dataset.jsonl
.\venv\Scripts\python.exe evals\judge_eval\agreement.py --dataset evals\judge_eval\human_dataset.jsonl
```
3. Run the local Ollama judge benchmark (`evals\judge_eval\bench_models.py`) against `human_dataset.jsonl`.
