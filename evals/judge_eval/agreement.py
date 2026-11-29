"""Compute inter-rater agreement (Spearman rho and within-1 share) between two human raters."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

DIMENSIONS: tuple[str, ...] = ("clarity", "depth", "relevance")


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


def compute_human_agreement(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-dimension and overall Rater A vs Rater B agreement on labeled records."""
    if not records:
        return {
            "pair_count": 0,
            "spearman": {d: 0.0 for d in DIMENSIONS},
            "within1_pct": {d: 0.0 for d in DIMENSIONS},
            "exact_pct": {d: 0.0 for d in DIMENSIONS},
            "mae": {d: 0.0 for d in DIMENSIONS},
            "overall_within1_pct": 0.0,
        }

    spearman_out: dict[str, float] = {}
    within1_out: dict[str, float] = {}
    exact_out: dict[str, float] = {}
    mae_out: dict[str, float] = {}
    all_diffs: list[float] = []

    for dim in DIMENSIONS:
        xs = [float(rec["rater1"][dim]) for rec in records]
        ys = [float(rec["rater2"][dim]) for rec in records]
        diffs = [abs(a - b) for a, b in zip(xs, ys, strict=True)]
        all_diffs.extend(diffs)
        spearman_out[dim] = spearman_corr(xs, ys)
        within1_out[dim] = round(
            sum(1 for diff in diffs if diff <= 1.0) / len(diffs) * 100.0,
            2,
        )
        exact_out[dim] = round(
            sum(1 for diff in diffs if diff == 0.0) / len(diffs) * 100.0,
            2,
        )
        mae_out[dim] = round(statistics.mean(diffs), 4)

    overall_within1 = round(
        sum(1 for diff in all_diffs if diff <= 1.0) / max(len(all_diffs), 1) * 100.0,
        2,
    )
    return {
        "pair_count": len(records),
        "spearman": spearman_out,
        "within1_pct": within1_out,
        "exact_pct": exact_out,
        "mae": mae_out,
        "overall_within1_pct": overall_within1,
    }


def load_jsonl_records(dataset_path: Path, *, include_synthetic: bool = False) -> tuple[list[dict[str, Any]], int]:
    """Load dataset records, excluding label_source=='synthetic' unless explicitly requested."""
    if not dataset_path.exists():
        return [], 0
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    synthetic_count = sum(1 for row in rows if row.get("label_source") == "synthetic")
    if not include_synthetic:
        rows = [row for row in rows if row.get("label_source") != "synthetic"]
    return rows, synthetic_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute human-human agreement metrics from JSONL.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent / "human_dataset.jsonl",
    )
    parser.add_argument("--include-synthetic", action="store_true")
    args = parser.parse_args()

    rows, skipped = load_jsonl_records(args.dataset, include_synthetic=args.include_synthetic)
    report = compute_human_agreement(rows)
    report["excluded_synthetic"] = skipped if not args.include_synthetic else 0
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
