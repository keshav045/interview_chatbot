"""Export a blank dual-rater CSV labeling sheet for independent human annotation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = BASE_DIR / "dataset.jsonl"
DEFAULT_OUTPUT = BASE_DIR / "label_sheet.csv"

CSV_COLUMNS: list[str] = [
    "id",
    "role",
    "question",
    "answer",
    "rater_a_clarity",
    "rater_a_depth",
    "rater_a_relevance",
    "rater_b_clarity",
    "rater_b_depth",
    "rater_b_relevance",
]


def export_label_sheet(
    *,
    source_path: Path = DEFAULT_SOURCE,
    output_path: Path = DEFAULT_OUTPUT,
    extra_blank_rows: int = 0,
) -> int:
    """Write blind labeling CSV (empty rater_a/rater_b columns) and return exported row count."""
    records = []
    if source_path.exists():
        records = [
            json.loads(line)
            for line in source_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "id": str(rec["id"]),
                    "role": str(rec["role"]),
                    "question": str(rec["question"]),
                    "answer": str(rec["answer"]),
                    "rater_a_clarity": "",
                    "rater_a_depth": "",
                    "rater_a_relevance": "",
                    "rater_b_clarity": "",
                    "rater_b_depth": "",
                    "rater_b_relevance": "",
                }
            )
            written += 1

        for idx in range(1, extra_blank_rows + 1):
            writer.writerow(
                {
                    "id": f"human-{written + idx:03d}",
                    "role": "",
                    "question": "",
                    "answer": "",
                    "rater_a_clarity": "",
                    "rater_a_depth": "",
                    "rater_a_relevance": "",
                    "rater_b_clarity": "",
                    "rater_b_depth": "",
                    "rater_b_relevance": "",
                }
            )
            written += 1
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Export blank CSV sheet for dual-human rubric scoring.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--extra-rows", type=int, default=0)
    args = parser.parse_args()

    count = export_label_sheet(
        source_path=args.source,
        output_path=args.output,
        extra_blank_rows=max(0, args.extra_rows),
    )
    print(f"Exported {count} blank annotation rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
