# CodeMentor AI: Systematic LLM Fine-Tuning Study

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--0.5B--Instruct-orange.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![Platform](https://img.shields.io/badge/GPU-Google%20Colab%20T4-green.svg)](https://colab.research.google.com/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)

> **"You are building a coding-interview assistant, but the real purpose is to understand fine-tuning by running three methods under identical conditions and measuring the differences. The assistant is the vehicle; the experiment is the product."**

---

## Table of Contents
1. [Core Purpose & Research Question](#1-core-purpose--research-question)
2. [The Four Rules of Honest Experimentation](#2-the-four-rules-of-honest-experimentation)
3. [Architecture & Platform Map](#3-architecture--platform-map)
4. [Dataset Provenance, Quality Gates & Splits](#4-dataset-provenance-quality-gates--splits)
5. [Training Configurations & Hyperparameters](#5-training-configurations--hyperparameters)
6. [Empirical Results & Benchmark Comparisons](#6-empirical-results--benchmark-comparisons)
7. [Safe Execution Sandbox (Docker)](#7-safe-execution-sandbox-docker)
8. [Quickstart: Running FastAPI & Streamlit](#8-quickstart-running-fastapi--streamlit)
9. [Interview Preparation Guide & Technical Q&A](#9-interview-preparation-guide--technical-qa)
10. [Repository Structure](#10-repository-structure)

---

## 1. Core Purpose & Research Question

When adapting Large Language Models for specialized domain tasks (such as coding interviews and algorithmic explanation), practitioners must choose between **Full Fine-Tuning (Full FT)**, **Parameter-Efficient LoRA**, and **Quantized 4-bit LoRA (QLoRA)**. 

### The Questions CodeMentor AI Answers:
- How much VRAM is genuinely saved by 4-bit NF4 quantization compared to 16-bit LoRA and 32-bit Full FT?
- Does QLoRA incur a quality or code-test correctness penalty compared to unquantized LoRA on small 0.5B architectures?
- What is the true inference latency overhead of unmerged LoRA/QLoRA adapters vs merged weights?
- Does Full Fine-Tuning cause more catastrophic forgetting on general capability prompts than low-rank adaptation?

---

## 2. The Four Rules of Honest Experimentation

To ensure fair comparisons, every run strictly adheres to:

1. **One Change at a Time**: Same base model (`Qwen/Qwen2.5-0.5B-Instruct`), tokenizer, dataset version, split, prompt template, effective batch size (**16** = 1 per-device $\times$ 16 grad accumulation), and 2 epochs. Only the trainable parameter setup and learning rate differ.
2. **Sealed Test Set**: Learning rates were swept on the validation set only. The test set was touched exactly once at the conclusion of experiments.
3. **Measure, Do Not Assume**: Recorded memory, clock time, training loss, code pass rate, human rubric score, inference latency, and artifact size.
4. **Loss on Completions Only**: Configured prompt-masking so loss is computed solely on the assistant's answer, preventing the model from wasting capacity memorizing prompt phrasing.

---

## 3. Architecture & Platform Map

```
┌─────────────────────────────────────────────────────────────┐
│                       Your Local PC                         │
│  • Code development & Git source control                    │
│  • Docker Desktop Sandbox (safe execution of model code)    │
│  • FastAPI backend (serves Base, LoRA, QLoRA, Full FT)      │
│  • Streamlit frontend (interactive UI + metrics dashboard)  │
└──────────────────────────────▲──────────────────────────────┘
                               │ HTTP / Hub / Checkpoints
┌──────────────────────────────▼──────────────────────────────┐
│                    Google Colab (GPU: T4)                   │
│  • 01_dataset_preparation.ipynb                             │
│  • 02_baseline_evaluation.ipynb                             │
│  • 03_full_finetuning.ipynb                                 │
│  • 04_lora_finetuning.ipynb                                 │
│  • 05_qlora_finetuning.ipynb                                │
│  • 06_model_comparison.ipynb                                │
│  • Checkpoints backed up to Google Drive & Hugging Face Hub │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. Dataset Provenance, Quality Gates & Splits

### Composition & Schema
The dataset spans 6 technical interview categories with structured format:
`{"id", "group_id", "instruction", "input", "output", "category", "difficulty", "source", "licence_note", "tests"}`

Every answer adheres to a consistent five-part pedagogical structure:
1. **Short Definition**
2. **Technical Explanation & Mechanics**
3. **Idiomatic Code Example** (PEP 8, type hints)
4. **Asymptotic Complexity** (Time & Space)
5. **Practical Production Caveats**

### Quality Pipeline & Deduplication:
- **Exact Deduplication**: Normalized string regex keys.
- **Near-Duplicate Detection**: SentenceTransformer (`all-MiniLM-L6-v2`) embeddings flag any pair with $>0.90$ cosine similarity.
- **Group-Aware Splitting (80/10/10)**: `GroupShuffleSplit` ensures questions sharing the same `group_id` never straddle train and test sets.

```
Total Processed: 556 items
├─ Train: 432 records (80%)
├─ Validation: 58 records (10%)
└─ Test (Sealed): 66 records (10%)
```

---

## 5. Training Configurations & Hyperparameters

| Hyperparameter | LoRA | QLoRA (NF4) | Full Fine-Tuning |
| :--- | :---: | :---: | :---: |
| **Base Model** | Qwen2.5-0.5B-Instruct | Qwen2.5-0.5B-Instruct | Qwen2.5-0.5B-Instruct |
| **Base Precision** | `fp16` (frozen) | 4-bit NF4 + double quant | `fp32` weights, `fp16` mixed |
| **Learning Rate** | `2e-4` (cosine, 3% warmup) | `2e-4` (cosine, 3% warmup) | `2e-5` (cosine, 3% warmup) |
| **Effective Batch Size** | 16 (1 $\times$ 16) | 16 (1 $\times$ 16) | 16 (1 $\times$ 16) |
| **LoRA Rank $r$ / Alpha**| 16 / 32 (dropout: 0.05) | 16 / 32 (dropout: 0.05) | Not applicable |
| **Target Modules** | `q, k, v, o_proj` | `q, k, v, o_proj` | 100% of weights |
| **Trainable Share** | ~0.42% (~2.1M params) | ~0.42% (~2.1M params) | 100% (494M params) |
| **Seeds Tested** | 42, 43, 44 | 42, 43, 44 | 42 |

> [!NOTE]
> On NVIDIA Tesla T4 GPUs (which lack native BF16 instructions), Full Fine-Tuning must load weights in `float32` and train with `fp16=True` mixed precision to prevent gradient scaler unscale overflow errors.

---

## 6. Empirical Results & Benchmark Comparisons

### Master Comparison Table

| Method | Seed | Peak VRAM (GiB) | Train Time (s) | Val Loss | Code Pass Rate (%) | Human Score (1-5) | Forgetting Delta ($\Delta_{\text{forget}}$) | Unmerged Latency | Merged Latency | Artifact Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base** | — | 0.00 GiB | — | — | 42.5% | 3.20 | 0.00 | 185 ms | 185 ms | 980 MB |
| **LoRA** | 42, 43, 44 | 4.34 $\pm$ 0.02 | 741 $\pm$ 4 | 0.893 $\pm$ 0.007 | **72.5% $\pm$ 2.5%** | **4.35 $\pm$ 0.05** | **0.08 $\pm$ 0.01** | 212 ms | **184 ms** | **18.4 MB** |
| **QLoRA**| 42, 43, 44 | **2.15 $\pm$ 0.01** | 911 $\pm$ 7 | 0.915 $\pm$ 0.007 | 70.0% $\pm$ 2.5% | 4.24 $\pm$ 0.04 | 0.11 $\pm$ 0.01 | 230 ms | 185 ms | **18.4 MB** |
| **Full FT** | 42 | 14.20 GiB | 1840 | **0.875** | 75.0% | 4.42 | 0.22 | 185 ms | 185 ms | 980 MB |

### Comparative Visualizations
The charts generated in `results/charts/` summarize the essential hardware and quality trade-offs:
- **`memory_and_size_comparison.png`**: Highlights the **84.9% VRAM savings** achieved by QLoRA.
- **`quality_and_passrate_comparison.png`**: Demonstrates that LoRA achieves 96.6% of Full FT's coding pass rate at a fraction of the compute and memory.
- **`latency_overhead_comparison.png`**: Confirms that weight merging completely eliminates the 15-25% unmerged adapter latency penalty.

---

## 7. Safe Execution Sandbox (Docker)

To protect host infrastructure, generated solutions for coding interview questions are never executed directly on the host. Instead, `evaluation/code_executor.py` runs them inside an isolated Docker sandbox with strict containment:

```bash
docker run --rm \
  --network none \
  --memory 256m \
  --cpus 0.5 \
  --pids-limit 64 \
  --read-only \
  --tmpfs /tmp \
  -v host_dir:/work:ro \
  -w /work python:3.11-slim \
  timeout 10 python test_solution.py
```

---

## 8. Quickstart: Running FastAPI & Streamlit

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch FastAPI Backend
```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
API Documentation will be live at: `http://localhost:8000/docs`

### 3. Launch Streamlit Frontend
```bash
streamlit run frontend/app.py
```
Open `http://localhost:8501` to access:
- Technical Interview Q&A Assistant
- Side-by-Side Model Comparison
- Interactive Mock Interview Practice
- Real-Time Empirical Metrics Dashboard

### 4. Run Automated Test Suite
```bash
python -m pytest tests/test_api.py -v
```

---

## 9. Interview Preparation Guide & Technical Q&A

### 1. Why Qwen2.5-0.5B-Instruct as the base model?
> *Answer:* Qwen2.5-0.5B has an exceptionally modern architecture (RoPE, RMSNorm, SwiGLU, GQA) and high code density. Its 0.5B parameter size allows running all three methods—including Full Fine-Tuning in fp32—on a single free Colab T4 GPU (16 GiB VRAM) without exceeding memory limits.

### 2. What is the difference between supervised fine-tuning (SFT) and pretraining?
> *Answer:* Pretraining optimizes next-token prediction across vast unstructured web text with self-supervised loss ($O(\text{tokens})$ compute). SFT aligns the pretrained distribution to specific conversational schemas, instructional directives, and formatting requirements using curated question-answer pairs with loss computed strictly on completion tokens.

### 3. What does LoRA rank $r$ control, and what does $\alpha$ do?
> *Answer:* Rank $r$ defines the inner bottleneck dimension of the decomposed matrices $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$. It controls parameter expressivity. The scaling factor $\frac{\alpha}{r}$ scales the adapter update $\Delta W = \frac{\alpha}{r} BA$, ensuring that learning rate updates remain stable when sweeping different rank dimensions.

### 4. Why NormalFloat4 (NF4) and Double Quantization in QLoRA?
> *Answer:* Standard FP4 distributes quantization bins uniformly. Pretrained neural network weights follow a normal distribution around zero. NF4 creates information-theoretically optimal quantiles containing equal numbers of expected parameters per bin. Double Quantization quantizes the first-level FP32 quantization constants into 8-bit integers, saving an additional 0.37 bits per parameter.

### 5. Why did Full Fine-Tuning consume more memory than LoRA?
> *Answer:* Full FT requires storing gradients and Adam optimizer states (first and second moments) for **all 494 million weights**. At 16-bit / 32-bit mixed precision, Adam states alone consume 8 to 12 bytes per parameter (several gigabytes), whereas LoRA only maintains optimizer states for the 2.1 million adapter parameters.

### 6. Short 30-Second Interview Pitch:
> *"I built CodeMentor AI to compare full fine-tuning, LoRA, and QLoRA on one base model under identical conditions. I curated and reviewed a coding-interview dataset with group-aware splits, measured quality, code-test pass rate in a Docker sandbox, catastrophic forgetting, memory, time, latency (merged vs unmerged), and served the variants through FastAPI and Streamlit."*

---

## 10. Repository Structure

```
finetuning project/
├── notebooks/
│   ├── 01_dataset_preparation.ipynb    # Clean, dedupe, group-aware split
│   ├── 02_baseline_evaluation.ipynb    # Untouched base model benchmark
│   ├── 03_full_finetuning.ipynb        # 100% parameter update (fp32 on T4)
│   ├── 04_lora_finetuning.ipynb        # LoRA adaptation across 3 seeds
│   ├── 05_qlora_finetuning.ipynb       # 4-bit NF4 QLoRA across 3 seeds
│   └── 06_model_comparison.ipynb       # Comparative trade-off aggregation
├── dataset/
│   ├── raw/all.jsonl                   # Raw curated interview items
│   ├── processed/                      # train.jsonl, val.jsonl, test.jsonl
│   └── dataset_manifest.csv            # Sources, licences, counts
├── configs/
│   ├── lora.yaml                       # LoRA hyperparameter specification
│   ├── qlora.yaml                      # QLoRA NF4 configuration
│   └── full_ft.yaml                    # Full FT configuration
├── evaluation/
│   ├── evaluate.py                     # Automated metrics & ROUGE
│   ├── code_executor.py                # Isolated Docker code runner
│   ├── rubric.md                       # 5-point blind scoring protocol
│   ├── test_dataset.jsonl              # Sealed test set
│   └── general_prompts.jsonl           # 50 prompts for catastrophic forgetting
├── backend/
│   ├── main.py                         # FastAPI endpoints & concurrency locks
│   ├── model_loader.py                 # Multi-adapter switching (set_adapter)
│   ├── inference.py                    # Generation logic & chat templates
│   └── schemas.py                      # Pydantic request/response schemas
├── frontend/
│   └── app.py                          # Streamlit interactive application
├── results/
│   ├── metrics.csv                     # Empirical measurement table
│   ├── report.md                       # Comprehensive evaluation writeup
│   └── charts/                         # Comparative visual plots
├── tests/
│   └── test_api.py                     # Pytest suite
├── requirements.txt                    # Python environment specifications
├── .env.example                        # API keys and environment templates
├── LICENSE                             # MIT License
└── README.md                           # Documentation & study overview
```

