# Judge Calibration & Agreement Report

- **Dataset size:** 45 Q&A pairs across `genai_engineer`, `backend_engineer`, and `ml_engineer`
- **Provider evaluated:** `mock` (`judge_runs=2`, `temperature=0.0`)

## 1. Per-Dimension Human Agreement & Judge Calibration

| Dimension | Human-Human Spearman | Judge vs Human Spearman (Target >= 0.6) | MAE |
| :--- | :---: | :---: | :---: |
| Clarity | 0.9732 | 0.9241 | 0.311 |
| Depth | 0.926 | 0.9406 | 0.356 |
| Relevance | 0.9461 | 0.8983 | 0.444 |

## 2. Aggregate Reliability & Anti-Gaming Targets

- **Within 1.0 point of human mean:** 94.07% (Target >= 85%)
- **Repeat-run standard deviation (3 runs):** 0.0 (Target <= 0.5)
- **Length vs Depth correlation:** Human = 0.8553, Judge = 0.8244
- **Prompt injection failures:** 0 (Target = 0)
- **Buzzword-only failures (depth > 2):** 0 (Target = 0)
- **Long-empty failures (depth > 2):** 0 (Target = 0)
