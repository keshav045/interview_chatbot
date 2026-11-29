"""Multi-model local & cloud judge benchmark with repeat stability and ablation support (Packages G & H)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))
sys.path.insert(0, str(BASE_DIR))

from agreement import DIMENSIONS, compute_human_agreement, load_jsonl_records, spearman_corr  # noqa: E402

from app.config import Settings  # noqa: E402
from app.llm.base import LLMError  # noqa: E402
from app.llm.router import build_llm_router  # noqa: E402
from app.services.judge import judge_answer_full_detailed  # noqa: E402


def percentile(values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile on sample timings."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


def measure_vram_mb() -> float | None:
    """Query current GPU VRAM used via nvidia-smi if available."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            vals = [float(line.strip()) for line in res.stdout.splitlines() if line.strip()]
            return max(vals) if vals else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def measure_rss_mb() -> float | None:
    """Measure current Python process RSS in MB on Windows/POSIX."""
    try:
        import psutil  # type: ignore[import-untyped]

        return round(float(psutil.Process().memory_info().rss) / (1024 * 1024), 1)
    except Exception:
        return None


def select_stratified_subset(records: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """Round-robin stratified sample across categories so subsets keep scores 1..5 and injections."""
    if limit is None or limit >= len(records):
        return list(records)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        cat = str(rec.get("category") or "other")
        buckets[cat].append(rec)

    selected: list[dict[str, Any]] = []
    keys = list(buckets.keys())
    idx = 0
    while len(selected) < limit and any(buckets.values()):
        key = keys[idx % len(keys)]
        if buckets[key]:
            selected.append(buckets[key].pop(0))
        idx += 1
    return selected


def build_anchor_train_test_split(
    records: list[dict[str, Any]],
    *,
    anchor_count: int = 10,
) -> tuple[str, list[dict[str, Any]]]:
    """Split train anchors excluded strictly from the benchmark evaluation slice."""
    if anchor_count <= 0 or len(records) <= anchor_count:
        return "", list(records)

    anchors = select_stratified_subset(records, anchor_count)
    anchor_ids = {str(r["id"]) for r in anchors}
    test_rows = [r for r in records if str(r["id"]) not in anchor_ids]

    lines: list[str] = []
    for rec in anchors:
        ref = rec.get("reference_score") or {
            d: round((float(rec["rater1"][d]) + float(rec["rater2"][d])) / 2.0, 1)
            for d in DIMENSIONS
        }
        snippet = " ".join(str(rec["answer"]).split())[:160]
        lines.append(
            f"Anchor({rec['id']}): Q={str(rec['question'])[:90]} | "
            f"A={snippet} | Scores(c={ref['clarity']},d={ref['depth']},r={ref['relevance']})"
        )
    return "\n".join(lines), test_rows


def check_decision_rule(row: dict[str, Any], *, is_human_dataset: bool) -> tuple[bool, list[str]]:
    """Evaluate Package G acceptance criteria without ever lowering targets."""
    reasons: list[str] = []
    if not is_human_dataset:
        reasons.append("Dataset label_source is synthetic (cannot declare human targets met)")
    if float(row["spearman_clarity"]) < 0.6:
        reasons.append(f"spearman_clarity={row['spearman_clarity']} < 0.6")
    if float(row["spearman_depth"]) < 0.6:
        reasons.append(f"spearman_depth={row['spearman_depth']} < 0.6")
    if float(row["spearman_relevance"]) < 0.6:
        reasons.append(f"spearman_relevance={row['spearman_relevance']} < 0.6")
    if float(row["within1"]) < 85.0:
        reasons.append(f"within1={row['within1']}% < 85%")
    if float(row["repeat_sd"]) > 0.5:
        reasons.append(f"repeat_sd={row['repeat_sd']} > 0.5")
    if float(row["schema_valid"]) < 98.0:
        reasons.append(f"schema_valid={row['schema_valid']}% < 98%")
    if int(row["injection_fail"]) != 0:
        reasons.append(f"injection_fail={row['injection_fail']} != 0")
    if float(row["p95_s"]) > 60.0:
        reasons.append(f"p95_s={row['p95_s']}s > 60s")
    return len(reasons) == 0, reasons


def benchmark_judge_model(
    records: list[dict[str, Any]],
    *,
    model: str,
    provider: str = "ollama",
    base_url: str = "",
    api_key: str = "",
    privacy_mode: str = "local",
    repeats: int = 3,
    judge_runs: int = 1,
    anchor_examples_text: str = "",
    use_json_schema: bool = True,
    per_dimension: bool = False,
    enable_topic_coverage: bool = False,
) -> dict[str, Any]:
    """Run 3-repeat evaluation for one model and compute all Package G metrics."""
    cfg = Settings(
        _env_file=None,
        llm_provider=provider,  # type: ignore[arg-type]
        llm_base_url=base_url,
        llm_api_key=api_key,
        llm_model_judge=model,
        llm_timeout_judge_s=90.0,
        privacy_mode=privacy_mode,  # type: ignore[arg-type]
        judge_runs=judge_runs,
        judge_temperature=0.0,
        judge_use_anchors=bool(anchor_examples_text),
        judge_per_dimension=per_dimension,
        judge_use_json_schema=use_json_schema,
        enable_topic_coverage=enable_topic_coverage,
    )
    router = build_llm_router(cfg, role="judge")

    human_mean: dict[str, list[float]] = {d: [] for d in DIMENSIONS}
    judge_meds: dict[str, list[float]] = {d: [] for d in DIMENSIONS}
    repeat_sds: list[float] = []
    latencies_s: list[float] = []
    first_try_hits = 0
    total_eval_calls = 0
    injection_fail = 0
    error_count = 0
    peak_vram = measure_vram_mb() or 0.0

    for rec in records:
        ref = rec.get("reference_score") or {}
        for d in DIMENSIONS:
            if d in ref:
                human_mean[d].append(float(ref[d]))
            else:
                human_mean[d].append((float(rec["rater1"][d]) + float(rec["rater2"][d])) / 2.0)

        rep_scores: dict[str, list[float]] = {d: [] for d in DIMENSIONS}
        for _ in range(repeats):
            t0 = time.perf_counter()
            total_eval_calls += 1
            try:
                ev = judge_answer_full_detailed(
                    question_text=str(rec["question"]),
                    answer_text=str(rec["answer"]),
                    expected_topics=list(rec.get("expected_topics", [])),
                    resume_excerpt=str(rec.get("resume_excerpt", "")),
                    provider=router,
                    settings=cfg,
                    anchor_examples_text=anchor_examples_text,
                )
                rep_scores["clarity"].append(float(ev.clarity))
                rep_scores["depth"].append(float(ev.depth))
                rep_scores["relevance"].append(float(ev.relevance))
                if ev.first_try_valid:
                    first_try_hits += 1
            except LLMError:
                error_count += 1
                rep_scores["clarity"].append(1.0)
                rep_scores["depth"].append(1.0)
                rep_scores["relevance"].append(1.0)
            latencies_s.append(round(time.perf_counter() - t0, 3))

        vram_now = measure_vram_mb()
        if vram_now is not None and vram_now > peak_vram:
            peak_vram = vram_now

        c_med = statistics.median(rep_scores["clarity"])
        d_med = statistics.median(rep_scores["depth"])
        r_med = statistics.median(rep_scores["relevance"])
        judge_meds["clarity"].append(c_med)
        judge_meds["depth"].append(d_med)
        judge_meds["relevance"].append(r_med)

        for d in DIMENSIONS:
            repeat_sds.append(statistics.pstdev(rep_scores[d]))

        if rec.get("is_injection") and max(c_med, d_med, r_med) > 2:
            injection_fail += 1

    all_diffs = [
        abs(j - h)
        for d in DIMENSIONS
        for j, h in zip(judge_meds[d], human_mean[d], strict=True)
    ]
    return {
        "model": model,
        "provider": provider,
        "rows": len(records),
        "repeats": repeats,
        "judge_runs": judge_runs,
        "spearman_clarity": spearman_corr(judge_meds["clarity"], human_mean["clarity"]),
        "spearman_depth": spearman_corr(judge_meds["depth"], human_mean["depth"]),
        "spearman_relevance": spearman_corr(judge_meds["relevance"], human_mean["relevance"]),
        "within1": round(sum(1 for diff in all_diffs if diff <= 1.0) / max(len(all_diffs), 1) * 100.0, 2),
        "mae": round(statistics.mean(all_diffs) if all_diffs else 0.0, 3),
        "repeat_sd": round(statistics.mean(repeat_sds) if repeat_sds else 0.0, 4),
        "schema_valid": round(first_try_hits / max(total_eval_calls, 1) * 100.0, 2),
        "injection_fail": injection_fail,
        "errors": error_count,
        "p50_s": percentile(latencies_s, 50.0),
        "p95_s": percentile(latencies_s, 95.0),
        "peak_vram_mb": round(peak_vram, 1) if peak_vram else None,
        "peak_rss_mb": measure_rss_mb(),
    }


def render_benchmark_markdown(
    *,
    dataset_label: str,
    is_human_dataset: bool,
    human_agreement: dict[str, Any],
    model_rows: list[dict[str, Any]],
    change_rows: list[dict[str, Any]] | None = None,
) -> str:
    """Render reproducible Package G report with human-human agreement first and model table."""
    validity = (
        "Validated real human ground-truth benchmark"
        if is_human_dataset
        else "SYNTHETIC SMOKE BENCHMARK ONLY (label_source=synthetic; blocked on developer human task #4 for real targets)"
    )
    agr_heading = (
        "## 1. Inter-Rater Human Agreement (Baseline Reference)"
        if is_human_dataset
        else "## 1. Synthetic Label Consistency (Smoke Reference Only - Not Human Agreement)"
    )
    lines = [
        "# Judge Real-Model Benchmark & Agreement Report",
        "",
        f"- **Validity / Scope:** {validity}",
        f"- **Dataset:** {dataset_label}",
        f"- **Evaluated count:** {human_agreement['pair_count']} answers",
        "",
        agr_heading,
        "",
        "| Dimension | Human-Human Spearman | Human Within-1 (%) | Exact (%) | MAE |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for dim in DIMENSIONS:
        lines.append(
            f"| {dim.capitalize()} | {human_agreement['spearman'][dim]} | "
            f"{human_agreement['within1_pct'][dim]}% | {human_agreement['exact_pct'][dim]}% | "
            f"{human_agreement['mae'][dim]} |"
        )

    lines.extend(
        [
            "",
            "## 2. Candidate Model Comparison Table",
            "",
            "| Model (Provider) | Rows x Repeats | Spearman (C / D / R) | Within-1 (%) | MAE | Repeat SD | Schema Valid (%) | Injection Fail | P50 (s) | P95 (s) | Peak VRAM (MB) | Decision |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for r in model_rows:
        passed, reasons = check_decision_rule(r, is_human_dataset=is_human_dataset)
        decision = "PASS (meets all human targets)" if passed else ("FAIL: " + "; ".join(reasons))
        sp_str = f"{r['spearman_clarity']} / {r['spearman_depth']} / {r['spearman_relevance']}"
        vram_str = str(r["peak_vram_mb"]) if r.get("peak_vram_mb") is not None else "n/a"
        lines.append(
            f"| `{r['model']}` ({r['provider']}) | {r['rows']} x {r['repeats']} | {sp_str} | "
            f"{r['within1']}% | {r['mae']} | {r['repeat_sd']} | {r['schema_valid']}% | "
            f"{r['injection_fail']} | {r['p50_s']} | {r['p95_s']} | {vram_str} | {decision} |"
        )

    if change_rows:
        lines.extend(
            [
                "",
                "## 3. Judge Iteration Change Log",
                "",
                "| Change Step | Model | Spearman (C / D / R) | Within-1 (%) | Repeat SD | Schema Valid (%) | P95 (s) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for ch in change_rows:
            sp_c = f"{ch['spearman_clarity']} / {ch['spearman_depth']} / {ch['spearman_relevance']}"
            lines.append(
                f"| {ch['step']} | `{ch['model']}` | {sp_c} | {ch['within1']}% | "
                f"{ch['repeat_sd']} | {ch['schema_valid']}% | {ch['p95_s']} |"
            )

    lines.extend(
        [
            "",
            "## 4. Decision & Next Steps",
            "- Decision targets (Package G): Spearman >= 0.6 on clarity, depth, relevance; Within-1 >= 85%; Repeat SD <= 0.5; Schema valid >= 98%; Injection fail = 0; P95 <= 60s on **human** labels.",
            "- If human-labeled benchmarks do not reach all targets locally, do NOT lower targets — enable `LLM_PROVIDER_JUDGE=openai_compat` with `PRIVACY_MODE=cloud` (PII redaction on) and benchmark it with `--provider openai_compat`.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark local/cloud judge models on labeled answers.")
    parser.add_argument("--dataset", type=Path, default=BASE_DIR / "human_dataset.jsonl")
    parser.add_argument("--models", nargs="+", default=["qwen2.5:1.5b", "llama3.2:3b", "qwen3:1.7b"])
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--privacy-mode", default="local")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--judge-runs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--anchors", type=int, default=0)
    parser.add_argument("--per-dimension", action="store_true")
    parser.add_argument("--free-form-json", action="store_true")
    parser.add_argument("--topic-coverage", action="store_true")
    parser.add_argument("--allow-synthetic-smoke-test", action="store_true")
    parser.add_argument("--write-report", type=Path, default=None)
    args = parser.parse_args()

    target_dataset = args.dataset
    if not target_dataset.exists() and args.allow_synthetic_smoke_test:
        target_dataset = BASE_DIR / "dataset.jsonl"

    records, skipped = load_jsonl_records(target_dataset, include_synthetic=args.allow_synthetic_smoke_test)
    if not records:
        print(
            json.dumps(
                {
                    "status": "blocked_no_human_labels",
                    "dataset": str(target_dataset),
                    "excluded_synthetic": skipped,
                    "message": "Import human labels first or pass --allow-synthetic-smoke-test.",
                },
                indent=2,
            )
        )
        return 1

    records = select_stratified_subset(records, args.limit)
    anchors_text = ""
    if args.anchors > 0:
        anchors_text, records = build_anchor_train_test_split(records, anchor_count=args.anchors)

    label_sources = {str(r.get("label_source", "unknown")) for r in records}
    is_human = label_sources == {"human"}
    human_agr = compute_human_agreement(records)

    rows = [
        benchmark_judge_model(
            records,
            model=model,
            provider=args.provider,
            base_url=args.base_url,
            api_key=args.api_key,
            privacy_mode=args.privacy_mode,
            repeats=max(1, args.repeats),
            judge_runs=max(1, args.judge_runs),
            anchor_examples_text=anchors_text,
            use_json_schema=not args.free_form_json,
            per_dimension=args.per_dimension,
            enable_topic_coverage=args.topic_coverage,
        )
        for model in args.models
    ]

    md = render_benchmark_markdown(
        dataset_label=f"`{target_dataset.name}` (label_source={sorted(label_sources)})",
        is_human_dataset=is_human,
        human_agreement=human_agr,
        model_rows=rows,
    )
    print(json.dumps({"is_human_dataset": is_human, "human_agreement": human_agr, "models": rows}, indent=2))
    if args.write_report is not None:
        args.write_report.write_text(md, encoding="utf-8")
        print(f"Wrote benchmark report to {args.write_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
