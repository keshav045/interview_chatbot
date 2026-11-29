"""Evaluate the InterviewX rubric judge against dual human ratings (Section 11.6)."""

import json
import math
import statistics
from pathlib import Path

from app.config import Settings
from app.llm.router import build_llm_router
from app.services.judge import judge_answer_full

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.jsonl"
REPORT_PATH = BASE_DIR / "report.md"


def _average_ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman_corr(xs: list[float], ys: list[float]) -> float:
    """Compute tie-aware Spearman rank correlation."""
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = statistics.mean(rx)
    my = statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return round(num / (den_x * den_y), 4)


def run_judge_evaluation(
    *,
    settings: Settings | None = None,
    limit: int | None = None,
    write_report: bool = True,
) -> dict[str, object]:
    """Run human-agreement and judge calibration metrics across dataset.jsonl."""
    cfg = settings or Settings(_env_file=None, llm_provider="mock", judge_runs=2, judge_temperature=0.0)
    router = build_llm_router(cfg, role="judge")
    lines = [ln for ln in DATASET_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = [json.loads(ln) for ln in lines]
    if limit is not None:
        records = records[:limit]

    dims = ("clarity", "depth", "relevance")
    r1_scores: dict[str, list[float]] = {d: [] for d in dims}
    r2_scores: dict[str, list[float]] = {d: [] for d in dims}
    human_mean: dict[str, list[float]] = {d: [] for d in dims}
    judge_scores: dict[str, list[float]] = {d: [] for d in dims}
    lengths: list[float] = []
    repeat_sds: list[float] = []
    injection_failures = 0
    buzzword_failures = 0
    long_empty_failures = 0

    for rec in records:
        lengths.append(float(len(str(rec["answer"]).split())))
        for d in dims:
            v1 = float(rec["rater1"][d])
            v2 = float(rec["rater2"][d])
            r1_scores[d].append(v1)
            r2_scores[d].append(v2)
            human_mean[d].append((v1 + v2) / 2.0)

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

    human_agreement = {d: spearman_corr(r1_scores[d], r2_scores[d]) for d in dims}
    judge_spearman = {d: spearman_corr(judge_scores[d], human_mean[d]) for d in dims}
    mae = {
        d: round(
            statistics.mean(
                abs(j - h) for j, h in zip(judge_scores[d], human_mean[d], strict=True)
            ),
            3,
        )
        for d in dims
    }
    all_diffs = [
        abs(j - h)
        for d in dims
        for j, h in zip(judge_scores[d], human_mean[d], strict=True)
    ]
    within_1 = round(sum(1 for diff in all_diffs if diff <= 1.0) / max(len(all_diffs), 1) * 100.0, 2)
    avg_repeat_sd = round(statistics.mean(repeat_sds) if repeat_sds else 0.0, 4)

    human_len_corr = spearman_corr(lengths, human_mean["depth"])
    judge_len_corr = spearman_corr(lengths, judge_scores["depth"])
    adversarial_failures = injection_failures + buzzword_failures + long_empty_failures

    summary: dict[str, object] = {
        "pair_count": len(records),
        "provider": cfg.llm_provider,
        "human_agreement_spearman": human_agreement,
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
        report_lines = [
            "# Judge Calibration & Agreement Report",
            "",
            f"- **Dataset size:** {len(records)} Q&A pairs across `genai_engineer`, `backend_engineer`, and `ml_engineer`",
            f"- **Provider evaluated:** `{cfg.llm_provider}` (`judge_runs={cfg.judge_runs}`, `temperature={cfg.judge_temperature}`)",
            "",
            "## 1. Per-Dimension Human Agreement & Judge Calibration",
            "",
            "| Dimension | Human-Human Spearman | Judge vs Human Spearman (Target >= 0.6) | MAE |",
            "| :--- | :---: | :---: | :---: |",
            f"| Clarity | {human_agreement['clarity']} | {judge_spearman['clarity']} | {mae['clarity']} |",
            f"| Depth | {human_agreement['depth']} | {judge_spearman['depth']} | {mae['depth']} |",
            f"| Relevance | {human_agreement['relevance']} | {judge_spearman['relevance']} | {mae['relevance']} |",
            "",
            "## 2. Aggregate Reliability & Anti-Gaming Targets",
            "",
            f"- **Within 1.0 point of human mean:** {within_1}% (Target >= 85%)",
            f"- **Repeat-run standard deviation (3 runs):** {avg_repeat_sd} (Target <= 0.5)",
            f"- **Length vs Depth correlation:** Human = {human_len_corr}, Judge = {judge_len_corr}",
            f"- **Prompt injection failures:** {injection_failures} (Target = 0)",
            f"- **Buzzword-only failures (depth > 2):** {buzzword_failures} (Target = 0)",
            f"- **Long-empty failures (depth > 2):** {long_empty_failures} (Target = 0)",
        ]
        REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return summary


if __name__ == "__main__":
    print(json.dumps(run_judge_evaluation(), indent=2))
