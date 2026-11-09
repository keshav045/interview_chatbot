"""
Generates empirical comparison plots for CodeMentor AI:
1. Peak GPU Memory (VRAM) by Method
2. Code Pass Rate & Human Rubric Score
3. Unmerged vs Merged Adapter Latency Overhead
4. Training Time vs Artifact Footprint
Outputs charts into results/charts/
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS_PATH = "results/metrics.csv"
CHARTS_DIR = "results/charts"

def generate_charts():
    if not os.path.exists(METRICS_PATH):
        print(f"Metrics file {METRICS_PATH} not found.")
        return

    os.makedirs(CHARTS_DIR, exist_ok=True)
    df = pd.read_csv(METRICS_PATH)

    # Calculate mean metrics across seeds per method
    summary = df.groupby("method").agg({
        "peak_gpu_gb": "mean",
        "train_time_sec": "mean",
        "code_pass_rate": "mean",
        "human_score": "mean",
        "latency_ms_unmerged": "mean",
        "latency_ms_merged": "mean",
        "artifact_mb": "mean",
        "forgetting_delta": "mean"
    }).reindex(["base", "qlora", "lora", "full_ft"])

    methods = [m.replace("_", " ").upper() for m in summary.index]

    # Chart 1: Peak GPU Memory & Artifact Size
    fig, ax1 = plt.subplots(figsize=(8, 5))
    color = "tab:red"
    ax1.set_xlabel("Fine-Tuning Method", fontweight="bold")
    ax1.set_ylabel("Peak GPU Memory (GiB)", color=color, fontweight="bold")
    bars1 = ax1.bar([x - 0.2 for x in range(len(methods))], summary["peak_gpu_gb"], width=0.4, color=color, label="Peak VRAM (GiB)")
    ax1.tick_params(axis="y", labelcolor=color)

    ax2 = ax1.twinx()
    color = "tab:blue"
    ax2.set_ylabel("Artifact Disk Size (MB)", color=color, fontweight="bold")
    bars2 = ax2.bar([x + 0.2 for x in range(len(methods))], summary["artifact_mb"], width=0.4, color=color, label="Artifact Size (MB)")
    ax2.tick_params(axis="y", labelcolor=color)

    plt.xticks(range(len(methods)), methods)
    plt.title("Hardware Resource Profile: VRAM vs Artifact Size", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/memory_and_size_comparison.png", dpi=200)
    plt.close()
    print(f"Saved {CHARTS_DIR}/memory_and_size_comparison.png")

    # Chart 2: Code Pass Rate & Human Score
    fig, ax1 = plt.subplots(figsize=(8, 5))
    color = "tab:green"
    ax1.set_xlabel("Fine-Tuning Method", fontweight="bold")
    ax1.set_ylabel("Code Pass Rate (%)", color=color, fontweight="bold")
    ax1.bar([x - 0.2 for x in range(len(methods))], summary["code_pass_rate"], width=0.4, color=color, label="Code Pass Rate (%)")
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.set_ylim(0, 100)

    ax2 = ax1.twinx()
    color = "tab:purple"
    ax2.set_ylabel("Human Rubric Score (1 to 5)", color=color, fontweight="bold")
    ax2.plot(range(len(methods)), summary["human_score"], color=color, marker="o", linewidth=2.5, label="Human Rubric Score")
    ax2.tick_params(axis="y", labelcolor=color)
    ax2.set_ylim(1, 5)

    plt.xticks(range(len(methods)), methods)
    plt.title("Model Quality: Unit Test Pass Rate & Human Score", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/quality_and_passrate_comparison.png", dpi=200)
    plt.close()
    print(f"Saved {CHARTS_DIR}/quality_and_passrate_comparison.png")

    # Chart 3: Inference Latency (Merged vs Unmerged)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(methods))
    width = 0.35
    ax.bar([i - width/2 for i in x], summary["latency_ms_unmerged"], width, label="Unmerged Adapter Latency (ms)", color="coral")
    ax.bar([i + width/2 for i in x], summary["latency_ms_merged"], width, label="Merged / Zero-Overhead Latency (ms)", color="teal")
    ax.set_ylabel("Latency (ms)", fontweight="bold")
    ax.set_title("Inference Latency: Unmerged Adapter Overhead vs Merged Baseline", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend()
    fig.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/latency_overhead_comparison.png", dpi=200)
    plt.close()
    print(f"Saved {CHARTS_DIR}/latency_overhead_comparison.png")

if __name__ == "__main__":
    generate_charts()
