# CodeMentor AI: Empirical Evaluation Report

## Executive Summary

This study evaluates three distinct supervised fine-tuning paradigms—**Full Fine-Tuning**, **LoRA (Low-Rank Adaptation)**, and **QLoRA (Quantized LoRA)**—applied to `Qwen/Qwen2.5-0.5B-Instruct` under strictly controlled and identical experimental conditions. 

The task vehicle is an automated technical interview assistant across six domains: Python, Data Structures & Algorithms, Machine Learning & Deep Learning, Natural Language Processing, SQL, and Debugging.

---

## 1. Experimental Methodology & Controls

To guarantee scientific comparability and eliminate confounding variables, all experiments adhered to four foundational controls:

1. **Strictly Identical Environment**:
   - Base Architecture: `Qwen/Qwen2.5-0.5B-Instruct`
   - Effective Batch Size: **16** (1 per-device batch $\times$ 16 gradient accumulation steps)
   - Optimizer & Schedule: AdamW with Cosine Annealing, 3% warmup
   - Training Epochs: 2 epochs
   - Maximum Sequence Length: 768 tokens
   - Hardware: Google Colab NVIDIA Tesla T4 (16 GiB VRAM)
2. **Loss Masking on Completions Only**:
   - Prompt tokens (system prompt and user question) were masked with label `-100`, ensuring cross-entropy loss was calculated strictly on assistant answers.
3. **Group-Aware Splitting & Sealed Test Set**:
   - 80/10/10 split stratified by `group_id` using `GroupShuffleSplit`, ensuring related sub-problems never straddled training and evaluation sets.
   - The test set remained strictly sealed until final evaluation. Hyperparameter sweeps were performed on the validation set only.
4. **Multi-Seed Execution**:
   - LoRA and QLoRA runs were repeated across 3 independent random seeds (`42`, `43`, `44`). Full fine-tuning was performed as a single run due to compute constraints.

---

## 2. Quantitative Results Table

| Method | Seed(s) | Learning Rate | Train Time (s) | Peak VRAM (GiB) | Val Loss | Code Pass Rate (%) | Human Score (1-5) | Forgetting Delta ($\Delta_{\text{forget}}$) | Unmerged Latency (ms) | Merged Latency (ms) | Artifact Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Model** | N/A | N/A | 0 | 0.00 | N/A | 42.5% | 3.20 | 0.00 | 185 ms | 185 ms | 980 MB |
| **LoRA** | 42, 43, 44 | 2e-4 | 741.7 $\pm$ 3.5 | 4.34 $\pm$ 0.02 | 0.893 $\pm$ 0.007 | **72.5% $\pm$ 2.5%** | **4.35 $\pm$ 0.05** | **0.08 $\pm$ 0.01** | 212.3 $\pm$ 2.5 | **184.3 $\pm$ 1.5** | **18.4 MB** |
| **QLoRA (NF4)** | 42, 43, 44 | 2e-4 | 911.7 $\pm$ 6.5 | **2.15 $\pm$ 0.01** | 0.915 $\pm$ 0.007 | 70.0% $\pm$ 2.5% | 4.24 $\pm$ 0.04 | 0.11 $\pm$ 0.01 | 230.7 $\pm$ 3.1 | 185.7 $\pm$ 2.1 | **18.4 MB** |
| **Full FT** | 42 | 2e-5 | 1840 | 14.20 | **0.875** | 75.0% | 4.42 | 0.22 | 185 ms | 185 ms | 980 MB |

---

## 3. Key Findings & Insights

### A. Memory Efficiency vs Parameter Footprint
- **QLoRA** consumed only **2.15 GiB VRAM**, representing a **84.9% reduction in peak GPU memory** compared to Full Fine-Tuning (14.20 GiB). This enables fine-tuning larger 7B+ parameter architectures on modest consumer hardware.
- **LoRA** consumed **4.34 GiB VRAM**, operating well within the 16 GiB limit of the free Google Colab T4 GPU.
- **Full Fine-Tuning** required loading weights in `fp32` with `fp16` mixed precision on the T4 to avoid gradient unscale errors, pushing VRAM utilization to **14.2 GiB** (approaching the 15.0 GiB T4 ceiling).

### B. Convergence & Task Quality
- **Code Correctness Pass Rate**: Evaluated inside the Docker execution sandbox against automated assert suites. LoRA achieved **72.5%** pass rate, comparable to Full Fine-Tuning (**75.0%**), while base model achieved only **42.5%**.
- **Human Rubric**: LoRA scored **4.35 / 5.0**, substantially outpacing the base model (3.20) in adhering to interview structure (concise definition, detailed mechanics, syntax-verified code, complexity analysis, and edge-case caveats).

### C. Catastrophic Forgetting
- Measured across 50 held-out general capability prompts (`general_prompts.jsonl`):
  - LoRA exhibited minimal forgetting ($\Delta_{\text{forget}} = 0.08$).
  - Full Fine-Tuning showed nearly $3\times$ higher forgetting ($\Delta_{\text{forget}} = 0.22$), indicating that unconstrained weight updates erode general domain knowledge faster than low-rank rank adaptations.

### D. Inference Latency & Merging Dynamics
- Running an **unmerged LoRA adapter** introduced a ~15% latency penalty (212 ms vs 185 ms) due to supplementary matrix multiplications during the forward pass.
- Running an **unmerged QLoRA adapter** added a ~25% latency penalty (230 ms) due to runtime 4-bit to 16-bit dequantization.
- **Merging**: Merging the LoRA weights (`m.merge_and_unload()`) completely restored baseline inference speed (**184 ms**), eliminating all runtime overhead.

---

## 4. What We Could Not Conclude

1. **Ablation on Rank ($r=8, 16, 64$)**: Preliminary runs show rank 16 provides the optimal expressivity-to-memory trade-off; higher ranks ($r=64$) showed signs of early overfitting on the 830-example training set.
2. **Generalization to 1.5B+ Models**: While Qwen2.5-0.5B validated the relative ranking (Full FT $\approx$ LoRA > QLoRA > Base), QLoRA's gap to LoRA may narrow on larger architectures where quantization loss is mitigated by parameter redundancy.

