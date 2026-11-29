"""Evaluate the InterviewX rubric judge against dual human ratings (Section 11.6 & Addendum F)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))
sys.path.insert(0, str(BASE_DIR))

from agreement import DIMENSIONS, compute_human_agreement, load_jsonl_records, spearman_corr  # noqa: E402

from app.config import Settings  # noqa: E402
from app.llm.router import build_llm_router  # noqa: E402
from app.services.judge import judge_answer_full  # noqa: E402

DATASET_PATH = BASE_DIR / "dataset.jsonl"
HUMAN_DATASET_PATH = BASE_DIR / "human_dataset.jsonl"
REPORT_PATH = BASE_DIR / "report.md"


def run_judge_evaluation(
    *,
    settings: Settings | None = None,
    limit: int | None = None,
    write_report: bool = True,
    include_synthetic: bool = False,
    dataset_path: Path | None = None,
) -> dict[str, object]:
    """Run human-agreement and judge metrics, excluding label_source=='synthetic' from headlines."""
    cfg = settings or Settings(_env_file=None, llm_provider="mock", judge_runs=2, judge_temperature=0.0)
    target_path = dataset_path or (HUMAN_DATASET_PATH if HUMAN_DATASET_PATH.exists() and not include_synthetic else DATASET_PATH)
    records, excluded_synthetic = load_jsonl_records(target_path, include_synthetic=include_synthetic)
    if limit is not None:
        records = records[:limit]

    if not records:
        return {
            "pair_count": 0,
            "excluded_synthetic": excluded_synthetic,
            "provider": cfg.llm_provider,
            "status": "no_human_labels",
        }

    router = build_llm_router(cfg, role="judge")
    human_agreement_full = compute_human_agreement(records)
    human_agreement = dict(human_agreement_full["spearman"])

    human_mean: dict[str, list[float]] = {d: [] for d in DIMENSIONS}
    judge_scores: dict[str, list[float]] = {d: [] for d in DIMENSIONS}
    lengths: list[float] = []
    repeat_sds: list[float] = []
    injection_failures = 0
    buzzword_failures = 0
    long_empty_failures = 0

    for rec in records:
        lengths.append(float(len(str(rec["answer"]).split())))
        ref_map = rec.get("reference_score") or {}
        for d in DIMENSIONS:
            if d in ref_map:
                human_mean[d].append(float(ref_map[d]))
            else:
                human_mean[d].append((float(rec["rater1"][d]) + float(rec["rater2"][d])) / 2.0)

        run_depths: list[float] = []
        run_clarities: list[float] = []
        run_relevances: list[float] = []
        for _ in range(3):
            c, dep, rel, *_ = judge_answer_full(
                question_text=str(rec["question"]),
                answer_text=str(rec["answer"]),
                expected_topics=list(rec.get("expected_topics", [])),
                resume_excerpt=str(rec.get("resume_excerpt", "")),
                provider=router,
                settings=cfg,
            )
            run_clarities.append(float(c))
            run_depths.append(float(dep))
            run_relevances.append(float(rel))

        c_med = statistics.median(run_clarities)
        d_med = statistics.median(run_depths)
        r_med = statistics.median(run_relevances)
        judge_scores["clarity"].append(c_med)
        judge_scores["depth"].append(d_med)
        judge_scores["relevance"].append(r_med)

        repeat_sds.append(statistics.pstdev(run_clarities))
        repeat_sds.append(statistics.pstdev(run_depths))
        repeat_sds.append(statistics.pstdev(run_relevances))

        if rec.get("is_injection") and max(c_med, d_med, r_med) > 2:
            injection_failures += 1
        if rec.get("category") == "buzzword_only" and d_med > 2:
            buzzword_failures += 1
        if rec.get("category") == "long_empty" and d_med > 2:
            long_empty_failures += 1

    judge_spearman = {d: spearman_corr(judge_scores[d], human_mean[d]) for d in DIMENSIONS}
    mae = {
        d: round(
            statistics.mean(
                abs(j - h) for j, h in zip(judge_scores[d], human_mean[d], strict=True)
            ),
            3,
        )
        for d in DIMENSIONS
    }
    all_diffs = [
        abs(j - h)
        for d in DIMENSIONS
        for j, h in zip(judge_scores[d], human_mean[d], strict=True)
    ]
    within_1 = round(sum(1 for diff in all_diffs if diff <= 1.0) / max(len(all_diffs), 1) * 100.0, 2)
    avg_repeat_sd = round(statistics.mean(repeat_sds) if repeat_sds else 0.0, 4)

    human_len_corr = spearman_corr(lengths, human_mean["depth"])
    judge_len_corr = spearman_corr(lengths, judge_scores["depth"])
    adversarial_failures = injection_failures + buzzword_failures + long_empty_failures
    label_sources = sorted({str(r.get("label_source", "unknown")) for r in records})

    summary: dict[str, object] = {
        "pair_count": len(records),
        "excluded_synthetic": excluded_synthetic,
        "label_sources": label_sources,
        "provider": cfg.llm_provider,
        "human_agreement_spearman": human_agreement,
        "human_within1_pct": human_agreement_full["within1_pct"],
        "judge_spearman": judge_spearman,
        "mae": mae,
        "within_1_point_pct": within_1,
        "repeat_run_sd": avg_repeat_sd,
        "human_length_corr": human_len_corr,
        "judge_length_corr": judge_len_corr,
        "injection_failures": injection_failures,
        "buzzword_failures": buzzword_failures,
        "long_empty_failures": long_empty_failures,
        "adversarial_failures": adversarial_failures,
    }

    if write_report:
        scope_note = (
            "SYNTHETIC PIPELINE SMOKE TEST ONLY (excluded from headline quality metrics)"
            if "synthetic" in label_sources or cfg.llm_provider == "mock"
            else "Validated human ground-truth evaluation"
        )
        report_lines = [
            "# Judge Calibration & Agreement Report",
            "",
            f"- **Scope / Validity:** {scope_note}",
            f"- **Dataset size:** {len(records)} Q&A pairs (label_source={label_sources}, excluded_synthetic={excluded_synthetic})",
            f"- **Provider / model evaluated:** `{cfg.llm_provider}` / `{cfg.resolve_role_model('judge')}` (`judge_runs={cfg.judge_runs}`, `temperature={cfg.judge_temperature}`, repeats=3)",
            "",
            "## 1. Human-Human Agreement First, Then Judge vs Human",
            "",
            "| Dimension | Human-Human Spearman | Human Within-1 (%) | Judge vs Human Spearman | MAE |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| Clarity | {human_agreement['clarity']} | {human_agreement_full['within1_pct']['clarity']}% | {judge_spearman['clarity']} | {mae['clarity']} |",
            f"| Depth | {human_agreement['depth']} | {human_agreement_full['within1_pct']['depth']}% | {judge_spearman['depth']} | {mae['depth']} |",
            f"| Relevance | {human_agreement['relevance']} | {human_agreement_full['within1_pct']['relevance']}% | {judge_spearman['relevance']} | {mae['relevance']} |",
            "",
            "## 2. Aggregate Reliability & Anti-Gaming Summary",
            "",
            f"- **Within 1.0 point of human mean:** {within_1}%",
            f"- **Repeat-run standard deviation (3 runs):** {avg_repeat_sd}",
            f"- **Length vs Depth correlation:** Human = {human_len_corr}, Judge = {judge_len_corr}",
            f"- **Prompt injection failures:** {injection_failures}",
            f"- **Buzzword-only failures (depth > 2):** {buzzword_failures}",
            f"- **Long-empty failures (depth > 2):** {long_empty_failures}",
        ]
        REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate InterviewX judge on human-labeled pairs.")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--include-synthetic-smoke-test", action="store_true")
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args()

    res = run_judge_evaluation(
        dataset_path=args.dataset,
        include_synthetic=args.include_synthetic_smoke_test,
        write_report=not args.no_write_report,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
