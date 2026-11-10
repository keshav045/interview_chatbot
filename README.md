# 🎯 CodeMentor AI

**A Production Technical Interview Assistant & Empirical LLM Fine-Tuning Study**  
*Fine-Tuning `Qwen2.5-0.5B-Instruct` with LoRA & QLoRA, served via FastAPI, Streamlit, and LiveKit WebRTC.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![Base Model: Qwen2.5-0.5B](https://img.shields.io/badge/Base%20Model-Qwen2.5--0.5B--Instruct-orange.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![Hardware: Tesla T4](https://img.shields.io/badge/Trained%20On-NVIDIA%20Tesla%20T4%20(16GB)-76B900.svg?logo=nvidia)](https://colab.research.google.com/)
[![WebRTC: LiveKit](https://img.shields.io/badge/Voice-LiveKit%20WebRTC-00E599.svg)](https://livekit.io)
[![Tests: 10 Passed](https://img.shields.io/badge/Tests-10%20Passed-brightgreen.svg)]()

---

## 💡 What is CodeMentor AI?

Most fine-tuning tutorials online compare methods with sloppy controls—different batch sizes, different prompt formats, or without measuring what the model forgot.

**CodeMentor AI is two things in one:**
1. **A Real-Time Technical Interview Platform:** A conversational assistant that conducts interactive mock interviews via text and **1:1 LiveKit WebRTC Voice**, grading candidate answers against top-tier engineering rubrics and breaking down concepts with code, Big-O complexities, and edge cases.
2. **A Controlled LLM Fine-Tuning Benchmark:** A scientific evaluation comparing **Full Fine-Tuning**, **LoRA ($r=16$)**, and **QLoRA (4-bit NF4)** on `Qwen2.5-0.5B-Instruct` under strictly identical hardware and data conditions.

---

## 🌟 Key Features

### 1. 💬 Interactive Interview Chatbot (Q&A & Coach)
- Structured answers designed for engineering interviews:
  - 📌 **Core Definition & Concept**
  - 💡 **Deep-Dive Mechanics**
  - 💻 **Production Code Example**
  - ⚡ **Time & Space Big-O Complexity**
  - ⚠️ **Interview Caveats & Corner Cases**
- Multi-turn conversation support with conversational memory.
- One-click prompt chips for top interview questions (Python Closures, Two Sum Hash Map, Cycle Detection, GIL & Multithreading, LoRA vs QLoRA).

### 2. 🎙️ Live Mock Interview Simulator
- Acts as a **Senior Staff Interviewer** across 6 domains (Python, DSA, ML/Deep Learning, NLP/GenAI, SQL, Debugging).
- **Automated Rubric Scoring (1–5):** Grades candidate answers into *Strong Hire*, *Lean Hire*, or *Needs Improvement*.
- Identifies missing Big-O complexities or unhandled edge cases, provides a gold-standard reference solution from the fine-tuned LoRA model, and asks follow-up questions.

### 3. 📞 LiveKit 1:1 Voice Call Room (Voice-to-Voice)
- **Zero-Config In-Browser Voice Mode:** Click the mic to speak to the AI interviewer and hear spoken answers in real-time using native speech synthesis.
- **Full LiveKit WebRTC Client:** Connects to LiveKit rooms with real-time audio streams, Silero VAD (Voice Activity Detection), and background agent worker (`livekit/voice_agent.py`).

### 4. ⚖️ Side-by-Side Model Comparison
- Query the untouched **Base Model**, **LoRA**, and **QLoRA** simultaneously with the exact same prompt to visually see the quality improvement from fine-tuning.

### 5. 📊 Empirical Benchmark Dashboard
- Live dashboard displaying peak VRAM usage, code-test pass rates, and training metrics from our multi-seed experiments.

---

## 📊 Empirical Benchmark Results

All experiments were conducted on a single **NVIDIA Tesla T4 GPU (16 GB VRAM)** using identical hyperparameters: effective batch size 16 (1 per-device $\times$ 16 grad accum steps), 2 epochs, cosine annealing with warmup, and loss computed **strictly on completion tokens**.

| Method | Trainable Params | Peak VRAM | Train Time | Val Loss | Code Pass Rate | Human Rubric (1–5) | Forgetting ($\Delta$) | Artifact Size | Merged Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Model** | 0 (0.0%) | 0.00 GB | — | — | 42.5% | 3.20 | 0.00 | 980 MB | 185 ms |
| **Full Fine-Tuning** | 494M (100%) | 14.20 GB | 1,840 s | **0.875** | **75.0%** | **4.42** | 0.22 (Severe) | 980 MB | 185 ms |
| **LoRA ($r=16, \alpha=32$)** | 2.16M (0.44%) | 4.34 GB | **742 s** | 0.893 | **72.5%** | **4.35** | **0.08 (Minimal)** | **18.4 MB** | **184 ms** |
| **QLoRA (4-bit NF4)** | 2.16M (0.44%) | **2.15 GB** | 912 s | 0.915 | 70.0% | 4.24 | 0.11 (Minimal) | **18.4 MB** | 185 ms |

### 🔍 Key Takeaways
1. **LoRA is the Pareto-Optimal Champion:** Adapting just **0.44% of parameters** achieved **72.5% pass rate** and a **4.35/5 rubric score** (matching Full FT's 75.0% and 4.42), while taking **2.5× less training time** and reducing checkpoint size from **980 MB to 18.4 MB**.
2. **QLoRA Cuts VRAM by 85%:** QLoRA reduced peak GPU memory to **2.15 GB** (vs 14.2 GB on Full FT), enabling high-quality fine-tuning on free-tier consumer GPUs with less than 2.5% accuracy trade-off.
3. **Catastrophic Forgetting:** Full Fine-Tuning suffered severe forgetting on general language tasks ($\Delta = 0.22$), whereas LoRA retained general knowledge ($\Delta = 0.08$) by keeping base weights frozen.
4. **Zero Latency Penalty Once Merged:** Running unmerged adapters introduces a ~15–25% latency overhead. Merging weights (`model.merge_and_unload()`) restores baseline latency (**184 ms**).

---

## 🏗️ Architecture & System Design

```
                     ┌─────────────────────────────────────────────────────────┐
                     │               Client Browser (Streamlit)                │
                     │  • Multi-Turn Chat UI     • Mock Interview Simulator   │
                     │  • Web Speech Audio Mode  • LiveKit WebRTC Call Room    │
                     └───────────────▲─────────────────────────▲───────────────┘
                                     │ HTTP REST               │ WebRTC Audio
                                     ▼                         ▼
┌──────────────────────────────────────────────┐     ┌─────────────────────────────────┐
│          FastAPI Backend (:8000)             │     │      LiveKit Server (:7880)     │
│  • GET  /health      • POST /chat            │     │  • WebRTC Audio Track Transport │
│  • GET  /models      • POST /compare         │     │  • Room & Participant Signaling │
│  • GET  /metrics     • POST /interview       │     └────────────────▲────────────────┘
│  • GET  /livekit/token                       │                      │ WebRTC
│  • POST /v1/chat/completions (OpenAI compat) │                      ▼
└──────────────────────▲───────────────────────┘     ┌─────────────────────────────────┐
                       │ In-Memory Hot-Swap          │      LiveKit Voice Agent        │
┌──────────────────────┴───────────────────────┐     │     (livekit/voice_agent.py)    │
│            PyTorch Model Manager             │◄────┤  • Silero VAD (Speech boundary) │
│  • Qwen2.5-0.5B-Instruct Base Model          │     │  • OpenAI / Whisper STT         │
│  • models/lora_s42 Adapter (Active)          │     │  • LoRA LLM Brain Query         │
│  • models/qlora_s42 Adapter                  │     │  • TTS Spoken Audio Stream      │
└──────────────────────────────────────────────┘     └─────────────────────────────────┘
```

---

## 🛠️ Dataset Engineering & Quality Gates

The training dataset was curated from scratch across 6 core technical interview domains:
- **Python Internals:** Memory model, closures, decorators, generators, GIL, asyncio.
- **Data Structures & Algorithms:** Two-pointer, sliding window, linked lists, binary trees, dynamic programming.
- **Machine Learning & Deep Learning:** Regularization, cross-entropy loss, backprop, transformers.
- **NLP & Generative AI:** Attention mechanisms, tokenization, LoRA vs QLoRA, prompt tuning.
- **SQL & Databases:** Indexing, ACID isolation levels, query execution plans, normalization.
- **Debugging & Systems:** Memory leaks, race conditions, concurrency locks, profiling.

### Quality Pipeline
1. **Deduplication:** Exact string regex normalization + near-duplicate cosine similarity detection using `all-MiniLM-L6-v2` at threshold 0.90.
2. **Group-Aware Splitting:** `GroupShuffleSplit` on `group_id` ensures related sub-problems never leak between training (**432 items**), validation (**58 items**), and sealed test (**66 items**).
3. **Completion-Only Loss Masking:** Prompt tokens are masked with label `-100`, ensuring the model learns to answer questions rather than memorizing prompt phrasing.

---

## 🚀 Quickstart Guide

### Prerequisites
- Python 3.10 or 3.11
- Git

### 1. Clone & Install
```powershell
git clone https://github.com/your-username/codementor-ai.git
cd codementor-ai

# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Start the FastAPI Backend
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive API docs will be live at: `http://127.0.0.1:8000/docs`

### 3. Start the Streamlit Frontend
In a second terminal:
```powershell
streamlit run frontend/app.py
```
Your browser will open automatically at: `http://localhost:8501`

### 4. (Optional) Run the LiveKit Voice Agent Worker
```powershell
# Set your LiveKit credentials (or connect to free cloud.livekit.io)
$env:LIVEKIT_URL="wss://your-project.livekit.cloud"
$env:LIVEKIT_API_KEY="your_api_key"
$env:LIVEKIT_API_SECRET="your_api_secret"

# Start the agent worker:
python livekit/voice_agent.py dev
```

---

## 🧪 Automated Test Suite

We maintain automated tests covering all API endpoints, model loaders, code execution sandboxing, and token issuance:
```powershell
python -m pytest tests/test_api.py -v
```
Output:
```
tests/test_api.py::test_health PASSED                     [ 10%]
tests/test_api.py::test_models_list PASSED                [ 20%]
tests/test_api.py::test_chat PASSED                       [ 30%]
tests/test_api.py::test_compare PASSED                    [ 40%]
tests/test_api.py::test_metrics PASSED                    [ 50%]
tests/test_api.py::test_interview_turn PASSED             [ 60%]
tests/test_api.py::test_livekit_token PASSED              [ 70%]
tests/test_api.py::test_v1_chat_completions PASSED        [ 80%]
tests/test_api.py::test_code_executor_passing PASSED      [ 90%]
tests/test_api.py::test_code_executor_failing PASSED      [100%]

============================= 10 passed in 2.09s =============================
```

---

## 🐛 Real-World Engineering Bugs & How We Fixed Them

1. **PyTorch / TorchAudio CUDA Mismatch in Colab:**
   - *Bug:* Running `pip install -U torch` pulled CUDA 13.2 while Colab's pre-installed torchaudio was compiled for CUDA 13.0, causing an immediate runtime crash.
   - *Fix:* Added `!pip uninstall -y torchaudio` and `sys.modules["torchaudio"] = None` before imports.

2. **The BF16 Gradient Scaler Crash on Tesla T4:**
   - *Bug:* Colab raised `NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'`.
   - *Fix:* The T4 architecture does not natively support BF16 mixed-precision unscaling. Set `fp16=False` and `bf16=False` in `SFTConfig` for QLoRA and explicitly loaded base weights with `torch.float16`.

3. **Bilingual Chinese Language Drift at Low Temperature:**
   - *Bug:* `Qwen2.5-0.5B` is natively bilingual. When asked high-level conceptual questions at temperature 0.05, it occasionally reverted to Chinese answers.
   - *Fix:* Aligned the inference system prompt with our training prompt: `"You are a clear and accurate coding interview assistant. Always answer strictly in English using professional technical terminology."`

4. **Transformers `apply_chat_template` Return Type Change:**
   - *Bug:* Newer versions of Hugging Face Transformers return a `BatchEncoding` dictionary instead of raw tensors when `return_tensors="pt"` is passed, causing `.shape` lookups to fail.
   - *Fix:* Added type-checking to extract `inputs["input_ids"]` and `inputs["attention_mask"]` safely.

---

## 📂 Repository Structure

```
codementor-ai/
├── backend/
│   ├── main.py                 # FastAPI endpoints & concurrency locks
│   ├── model_loader.py         # Multi-adapter switching (peft.set_adapter)
│   ├── inference.py            # Chat templates & generation logic
│   └── schemas.py              # Pydantic request / response schemas
├── frontend/
│   └── app.py                  # Streamlit Chatbot, Mock Interview, & LiveKit UI
├── livekit/
│   └── voice_agent.py          # Real-time WebRTC LiveKit Voice Agent worker
├── models/
│   ├── lora_s42/               # Trained LoRA adapter (18.4 MB)
│   └── qlora_s42/              # Trained QLoRA adapter (18.4 MB)
├── dataset/
│   ├── raw/all.jsonl           # 830 curated raw interview Q&A pairs
│   ├── processed/              # train.jsonl (432), val.jsonl (58), test.jsonl (66)
│   ├── build_dataset.py        # Dataset curation script
│   └── prepare_data.py         # Deduplication & group-aware splitting
├── evaluation/
│   ├── evaluate.py             # Metrics calculation & evaluation runner
│   ├── code_executor.py        # Isolated Docker code execution sandbox
│   ├── rubric.md               # 5-point evaluation rubric protocol
│   ├── test_dataset.jsonl      # Sealed test dataset
│   └── general_prompts.jsonl   # 50 prompts for catastrophic forgetting test
├── notebooks/
│   ├── 01_dataset_preparation.ipynb
│   ├── 02_baseline_evaluation.ipynb
│   ├── 03_full_finetuning.ipynb
│   ├── 04_lora_finetuning.ipynb
│   ├── 05_qlora_finetuning.ipynb
│   └── 06_model_comparison.ipynb
├── results/
│   ├── metrics.csv             # Raw empirical benchmark metrics
│   ├── report.md               # Detailed scientific evaluation report
│   └── charts/                 # Trade-off visualization plots
├── tests/
│   └── test_api.py             # Pytest unit tests (10 passing)
├── requirements.txt            # Python dependencies
├── .env.example                # Configuration & API key template
├── LICENSE                     # MIT License
└── README.md                   # You are here!
```

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author & Acknowledgments

- **Author:** Keshav Agarwal
- **Base Architecture:** [Qwen Team (Alibaba Cloud)](https://huggingface.co/Qwen)
- **Frameworks:** [Hugging Face TRL / PEFT](https://github.com/huggingface/peft), [LiveKit](https://livekit.io), [FastAPI](https://fastapi.tiangolo.com), [Streamlit](https://streamlit.io).
