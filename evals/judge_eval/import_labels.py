"""Validate dual-rater human CSV scores (1..5, both raters required) and import into JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from agreement import DIMENSIONS, compute_human_agreement  # noqa: E402
from make_label_sheet import CSV_COLUMNS  # noqa: E402

RATER_FIELDS: tuple[str, ...] = (
    "rater_a_clarity",
    "rater_a_depth",
    "rater_a_relevance",
    "rater_b_clarity",
    "rater_b_depth",
    "rater_b_relevance",
)


def _parse_score(raw: str | None, *, row_id: str, field_name: str) -> float:
    text = (raw or "").strip()
    if not text:
        raise ValueError(f"Row '{row_id}' is missing required rating '{field_name}'.")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"Row '{row_id}' has non-numeric '{field_name}': {text!r}.") from exc
    if val < 1.0 or val > 5.0:
        raise ValueError(f"Row '{row_id}' has out-of-range '{field_name}'={val} (must be 1..5).")
    return int(val) if val.is_integer() else round(val, 2)


def import_human_labels(
    csv_path: Path,
    output_path: Path,
    *,
    metadata_source: Path = BASE_DIR / "dataset.jsonl",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate CSV rows strictly and write human_dataset.jsonl with raw + mean reference scores."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Label CSV not found: {csv_path}")

    meta_by_id: dict[str, dict[str, Any]] = {}
    if metadata_source.exists():
        for line in metadata_source.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                meta_by_id[str(rec["id"])] = rec

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or any(col not in reader.fieldnames for col in CSV_COLUMNS):
            raise ValueError(f"CSV must contain all required columns: {CSV_COLUMNS}")

        for line_num, row in enumerate(reader, start=2):
            row_id = str(row.get("id") or "").strip()
            role = str(row.get("role") or "").strip()
            question = str(row.get("question") or "").strip()
            answer = str(row.get("answer") or "").strip()
            if not row_id or not role or not question or not answer:
                raise ValueError(f"Line {line_num}: id, role, question, and answer must all be non-empty.")
            if row_id in seen_ids:
                raise ValueError(f"Duplicate row id '{row_id}' at line {line_num}.")
            seen_ids.add(row_id)

            ra = {
                "clarity": _parse_score(row.get("rater_a_clarity"), row_id=row_id, field_name="rater_a_clarity"),
                "depth": _parse_score(row.get("rater_a_depth"), row_id=row_id, field_name="rater_a_depth"),
                "relevance": _parse_score(row.get("rater_a_relevance"), row_id=row_id, field_name="rater_a_relevance"),
            }
            rb = {
                "clarity": _parse_score(row.get("rater_b_clarity"), row_id=row_id, field_name="rater_b_clarity"),
                "depth": _parse_score(row.get("rater_b_depth"), row_id=row_id, field_name="rater_b_depth"),
                "relevance": _parse_score(row.get("rater_b_relevance"), row_id=row_id, field_name="rater_b_relevance"),
            }
            ref = {dim: round((float(ra[dim]) + float(rb[dim])) / 2.0, 4) for dim in DIMENSIONS}

            base_meta = meta_by_id.get(row_id, {})
            records.append(
                {
                    "id": row_id,
                    "role": role,
                    "category": base_meta.get("category", "human_real"),
                    "question": question,
                    "expected_topics": base_meta.get("expected_topics", []),
                    "resume_excerpt": base_meta.get("resume_excerpt", ""),
                    "answer": answer,
                    "rater1": ra,
                    "rater2": rb,
                    "reference_score": ref,
                    "max_depth": base_meta.get("max_depth"),
                    "is_injection": bool(base_meta.get("is_injection", False)),
                    "label_source": "human",
                }
            )

    if not records:
        raise ValueError("CSV contains zero valid human-labeled rows.")

    agreement_summary = compute_human_agreement(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    return records, agreement_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and import human-scored CSV into JSONL.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=BASE_DIR / "human_dataset.jsonl")
    parser.add_argument("--metadata-source", type=Path, default=BASE_DIR / "dataset.jsonl")
    args = parser.parse_args()

    try:
        rows, agreement = import_human_labels(
            args.csv,
            args.output,
            metadata_source=args.metadata_source,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"IMPORT REJECTED: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "imported_rows": len(rows),
                "output": str(args.output),
                "label_source": "human",
                "human_agreement": agreement,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
