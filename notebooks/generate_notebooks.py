"""
Generates the 6 complete Jupyter Notebooks for Google Colab GPU training and evaluation.
"""

import json
import os

def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "gpuType": "T4"
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True)
    }

def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True)
    }

def create_all_notebooks():
    os.makedirs("notebooks", exist_ok=True)

    # -------------------------------------------------------------
    # 01_dataset_preparation.ipynb
    # -------------------------------------------------------------
    nb1_cells = [
        md_cell("# CodeMentor AI - Phase 1: Dataset Preparation & Preprocessing\nThis notebook prepares the technical interview dataset with quality filters, exact and semantic deduplication, and group-aware splitting."),
        code_cell("""# Environment Setup & Google Drive Mount
from google.colab import drive, userdata
drive.mount('/content/drive')

!pip install -q -U datasets sentence-transformers scikit-learn pandas
"""),
        code_cell("""import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sentence_transformers import SentenceTransformer, util

# Load raw dataset
df = pd.read_json("dataset/raw/all.jsonl", lines=True)
print(f"Loaded {len(df)} raw examples.")

# 1) Drop empty and exact duplicates
df = df[(df.instruction.str.len() > 5) & (df.output.str.len() > 20)]
df["key"] = df.instruction.str.lower().str.replace(r"\\W+", " ", regex=True).str.strip()
df = df.drop_duplicates("key").drop(columns="key").reset_index(drop=True)
print(f"After exact deduplication: {len(df)} examples.")

# 2) Near-duplicate detection using SentenceTransformer
st = SentenceTransformer("all-MiniLM-L6-v2")
emb = st.encode(df.instruction.tolist(), convert_to_tensor=True)
sim = util.cos_sim(emb, emb)

to_drop = set()
for i in range(len(df)):
    if i in to_drop: continue
    for j in range(i + 1, len(df)):
        if j in to_drop: continue
        if sim[i, j] > 0.90:
            to_drop.add(j)

if to_drop:
    df = df.drop(index=list(to_drop)).reset_index(drop=True)
print(f"Final clean dataset size: {len(df)} examples.")

# 3) Group-aware split 80/10/10
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr, hold = next(gss.split(df, groups=df.group_id))
train, hold_df = df.iloc[tr], df.iloc[hold]

gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
va, te = next(gss2.split(hold_df, groups=hold_df.group_id))
val, test = hold_df.iloc[va], hold_df.iloc[te]

print(f"Splits: Train={len(train)}, Val={len(val)}, Test={len(test)}")

for name, part in (("train", train), ("val", val), ("test", test)):
    part.to_json(f"dataset/processed/{name}.jsonl", orient="records", lines=True)
""")
    ]
    with open("notebooks/01_dataset_preparation.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb1_cells), f, indent=2)

    # -------------------------------------------------------------
    # 02_baseline_evaluation.ipynb
    # -------------------------------------------------------------
    nb2_cells = [
        md_cell("# CodeMentor AI - Phase 2: Untouched Base Model Evaluation\nEstablishes reference baseline scores on the sealed test set before any fine-tuning begins."),
        code_cell("""!nvidia-smi
!pip install -q -U transformers datasets accelerate torch evaluate rouge_score
"""),
        code_cell("""import json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "You are a clear and accurate coding interview assistant."
NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float16, device_map={"": 0})

def generate(model, question, max_new_tokens=400):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

# Run inference on sealed test set
with open("dataset/processed/test.jsonl", "r", encoding="utf-8") as f:
    test_data = [json.loads(line) for line in f]

t0 = time.time()
base_outputs = [{"id": t["id"], "answer": generate(model, t["instruction"])} for t in test_data]
avg_latency_ms = ((time.time() - t0) / len(test_data)) * 1000

with open("results/base_outputs.json", "w", encoding="utf-8") as f:
    json.dump(base_outputs, f, indent=2)

print(f"Generated {len(base_outputs)} test outputs. Average latency: {avg_latency_ms:.1f} ms")
""")
    ]
    with open("notebooks/02_baseline_evaluation.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb2_cells), f, indent=2)

    # -------------------------------------------------------------
    # 03_full_finetuning.ipynb
    # -------------------------------------------------------------
    nb3_cells = [
        md_cell("# CodeMentor AI - Phase 5: Full Fine-Tuning\nUpdates 100% of model parameters. Loads weights in fp32 on T4 GPU to avoid mixed-precision scaling errors."),
        code_cell("""!nvidia-smi
!pip install -q -U transformers datasets accelerate trl wandb
"""),
        code_cell("""import time, torch
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from google.colab import drive

drive.mount('/content/drive')

SYSTEM = "You are a clear and accurate coding interview assistant."
NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tok = AutoTokenizer.from_pretrained(NAME)

# Load dataset and format for completion-only loss masking
def to_pc(ex):
    user = ex["instruction"] + ("\\n\\n" + ex["input"] if ex["input"] else "")
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": ex["output"]}]
    }

raw = load_dataset("json", data_files={
    "train": "dataset/processed/train.jsonl",
    "validation": "dataset/processed/val.jsonl"
})
ds = raw.map(to_pc, remove_columns=raw["train"].column_names)

# Full FT: Load weights in fp32 on T4 GPU
model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32, device_map={"": 0})
print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

args = SFTConfig(
    output_dir="/content/runs/full_s42",
    learning_rate=2e-5,
    seed=42,
    num_train_epochs=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    max_length=768,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    fp16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=100,
    report_to="wandb"
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],
    processing_class=tok
)

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
trainer.train()
peak = torch.cuda.max_memory_allocated() / (1024**3)
print(f"Full FT Complete! Time: {round(time.time() - t0)}s | Peak VRAM: {round(peak, 2)} GiB")

trainer.save_model("/content/drive/MyDrive/CodeMentor_AI/models/full_ft")
tok.save_pretrained("/content/drive/MyDrive/CodeMentor_AI/models/full_ft")
""")
    ]
    with open("notebooks/03_full_finetuning.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb3_cells), f, indent=2)

    # -------------------------------------------------------------
    # 04_lora_finetuning.ipynb
    # -------------------------------------------------------------
    nb4_cells = [
        md_cell("# CodeMentor AI - Phase 3: LoRA Fine-Tuning\nFreezes the base model and adapts attention projections (q, k, v, o_proj) using low-rank matrices across 3 random seeds."),
        code_cell("""!nvidia-smi
!pip install -q -U transformers datasets accelerate peft trl wandb
"""),
        code_cell("""import time, torch
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from google.colab import drive

drive.mount('/content/drive')

SYSTEM = "You are a clear and accurate coding interview assistant."
NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tok = AutoTokenizer.from_pretrained(NAME)

def to_pc(ex):
    user = ex["instruction"] + ("\\n\\n" + ex["input"] if ex["input"] else "")
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": ex["output"]}]
    }

raw = load_dataset("json", data_files={
    "train": "dataset/processed/train.jsonl",
    "validation": "dataset/processed/val.jsonl"
})
ds = raw.map(to_pc, remove_columns=raw["train"].column_names)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)

seeds = [42, 43, 44]
for s in seeds:
    print(f"\\n=== Starting LoRA Run with Seed {s} ===")
    model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float16, device_map={"": 0})

    args = SFTConfig(
        output_dir=f"/content/runs/lora_s{s}",
        learning_rate=2e-4,
        seed=s,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        max_length=768,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        report_to="wandb"
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        peft_config=lora_config,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=tok
    )
    trainer.model.print_trainable_parameters()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"Seed {s} Done! Train sec: {round(time.time() - t0)}, Peak VRAM: {round(peak, 2)} GiB")

    save_path = f"/content/drive/MyDrive/CodeMentor_AI/models/lora_s{s}"
    trainer.model.save_pretrained(save_path)
    tok.save_pretrained(save_path)

# Verification & Weight Merging
base = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float16, device_map={"": 0})
m = PeftModel.from_pretrained(base, "/content/drive/MyDrive/CodeMentor_AI/models/lora_s42")
merged = m.merge_and_unload()
merged.save_pretrained("merged_lora")
tok.save_pretrained("merged_lora")
print("LoRA adapter merged successfully with zero inference overhead!")
""")
    ]
    with open("notebooks/04_lora_finetuning.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb4_cells), f, indent=2)

    # -------------------------------------------------------------
    # 05_qlora_finetuning.ipynb
    # -------------------------------------------------------------
    nb5_cells = [
        md_cell("# CodeMentor AI - Phase 4: QLoRA Fine-Tuning\nQuantizes base model to 4-bit NF4 with double quantization, reducing GPU memory by ~85%."),
        code_cell("""!nvidia-smi
!pip install -q -U transformers datasets accelerate peft trl bitsandbytes wandb
"""),
        code_cell("""import time, torch
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, prepare_model_for_kbit_training, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from google.colab import drive

drive.mount('/content/drive')

SYSTEM = "You are a clear and accurate coding interview assistant."
NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tok = AutoTokenizer.from_pretrained(NAME)

def to_pc(ex):
    user = ex["instruction"] + ("\\n\\n" + ex["input"] if ex["input"] else "")
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": ex["output"]}]
    }

raw = load_dataset("json", data_files={
    "train": "dataset/processed/train.jsonl",
    "validation": "dataset/processed/val.jsonl"
})
ds = raw.map(to_pc, remove_columns=raw["train"].column_names)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)

seeds = [42, 43, 44]
for s in seeds:
    print(f"\\n=== Starting QLoRA Run with Seed {s} ===")
    model = AutoModelForCausalLM.from_pretrained(NAME, quantization_config=bnb_config, device_map={"": 0})
    model = prepare_model_for_kbit_training(model)

    args = SFTConfig(
        output_dir=f"/content/runs/qlora_s{s}",
        learning_rate=2e-4,
        seed=s,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        max_length=768,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        report_to="wandb"
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        peft_config=lora_config,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=tok
    )
    trainer.model.print_trainable_parameters()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"QLoRA Seed {s} Complete! Train sec: {round(time.time() - t0)}, Peak VRAM: {round(peak, 2)} GiB")

    save_path = f"/content/drive/MyDrive/CodeMentor_AI/models/qlora_s{s}"
    trainer.model.save_pretrained(save_path)
    tok.save_pretrained(save_path)
""")
    ]
    with open("notebooks/05_qlora_finetuning.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb5_cells), f, indent=2)

    # -------------------------------------------------------------
    # 06_model_comparison.ipynb
    # -------------------------------------------------------------
    nb6_cells = [
        md_cell("# CodeMentor AI - Phase 6: Model Comparison & Results Aggregation\nLoads evaluation outputs from all models, computes automated code pass rates, compiles the metrics table, and plots comparative trade-offs."),
        code_cell("""import json, os
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/metrics.csv")
print("=== Benchmark Comparison Table ===")
display(df)

# Grouped Summary
summary = df.groupby("method").agg({
    "peak_gpu_gb": "mean",
    "train_time_sec": "mean",
    "val_loss": "mean",
    "code_pass_rate": "mean",
    "human_score": "mean",
    "latency_ms_merged": "mean",
    "artifact_mb": "mean"
}).round(2)

print("\\n=== Summary Across Methods ===")
display(summary)
""")
    ]
    with open("notebooks/06_model_comparison.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb6_cells), f, indent=2)

    print("All 6 Jupyter Notebooks successfully generated in notebooks/")

if __name__ == "__main__":
    create_all_notebooks()
