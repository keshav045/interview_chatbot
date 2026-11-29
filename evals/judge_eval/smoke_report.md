# Judge Real-Model Benchmark & Agreement Report

- **Validity / Scope:** SYNTHETIC SMOKE BENCHMARK ONLY (label_source=synthetic; blocked on developer human task #4 for real targets)
- **Dataset:** `dataset.jsonl` (label_source=['synthetic'])
- **Evaluated count:** 9 answers

## 1. Synthetic Label Consistency (Smoke Reference Only - Not Human Agreement)

| Dimension | Human-Human Spearman | Human Within-1 (%) | Exact (%) | MAE |
| :--- | :---: | :---: | :---: | :---: |
| Clarity | 0.9165 | 100.0% | 77.78% | 0.2222 |
| Depth | 0.8716 | 100.0% | 55.56% | 0.4444 |
| Relevance | 0.8496 | 100.0% | 55.56% | 0.4444 |

## 2. Candidate Model Comparison Table

| Model (Provider) | Rows x Repeats | Spearman (C / D / R) | Within-1 (%) | MAE | Repeat SD | Schema Valid (%) | Injection Fail | P50 (s) | P95 (s) | Peak VRAM (MB) | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `qwen2.5:1.5b` (ollama) | 9 x 3 | 0.4743 / 0.571 / 0.5662 | 74.07% | 0.667 | 0.0175 | 100.0% | 1 | 10.421 | 13.438 | 1205.0 | FAIL: Dataset label_source is synthetic (cannot declare human targets met); spearman_clarity=0.4743 < 0.6; spearman_depth=0.571 < 0.6; spearman_relevance=0.5662 < 0.6; within1=74.07% < 85%; injection_fail=1 != 0 |
| `llama3.2:3b` (ollama) | 9 x 3 | 0.6736 / 0.5692 / 0.7046 | 77.78% | 0.704 | 0.0349 | 100.0% | 1 | 13.901 | 19.991 | 2325.0 | FAIL: Dataset label_source is synthetic (cannot declare human targets met); spearman_depth=0.5692 < 0.6; within1=77.78% < 85%; injection_fail=1 != 0 |
| `qwen3:1.7b` (ollama) | 9 x 3 | 0.8148 / 0.6937 / 0.7707 | 77.78% | 0.741 | 0.2875 | 85.19% | 0 | 12.853 | 45.977 | 2325.0 | FAIL: Dataset label_source is synthetic (cannot declare human targets met); within1=77.78% < 85%; schema_valid=85.19% < 98% |

## 4. Decision & Next Steps
- Decision targets (Package G): Spearman >= 0.6 on clarity, depth, relevance; Within-1 >= 85%; Repeat SD <= 0.5; Schema valid >= 98%; Injection fail = 0; P95 <= 60s on **human** labels.
- If human-labeled benchmarks do not reach all targets locally, do NOT lower targets — enable `LLM_PROVIDER_JUDGE=openai_compat` with `PRIVACY_MODE=cloud` (PII redaction on) and benchmark it with `--provider openai_compat`.
