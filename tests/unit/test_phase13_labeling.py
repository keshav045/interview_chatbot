"""Unit tests for Addendum Phase 13 (Package F: synthetic tags, CSV export/import, agreement)."""

import csv
import json
from pathlib import Path

import pytest

from evals.judge_eval.agreement import compute_human_agreement, load_jsonl_records, spearman_corr
from evals.judge_eval.import_labels import import_human_labels
from evals.judge_eval.make_label_sheet import CSV_COLUMNS, export_label_sheet
from evals.judge_eval.run_eval import DATASET_PATH, run_judge_evaluation


def test_existing_dataset_marked_synthetic_and_excluded_from_headlines() -> None:
    """All 45 agent-built rows carry label_source=='synthetic' and are excluded by default."""
    rows, synthetic_count = load_jsonl_records(DATASET_PATH, include_synthetic=False)
    assert synthetic_count == 45
    assert rows == []

    summary = run_judge_evaluation(limit=None, write_report=False, include_synthetic=False)
    assert summary["pair_count"] == 0
    assert summary["excluded_synthetic"] == 45
    assert summary["status"] == "no_human_labels"


def test_make_label_sheet_exports_exact_blind_columns(tmp_path: Path) -> None:
    """make_label_sheet exports required 10 CSV columns with blank rater fields."""
    out_csv = tmp_path / "label_sheet.csv"
    count = export_label_sheet(source_path=DATASET_PATH, output_path=out_csv, extra_blank_rows=2)
    assert count == 47

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == CSV_COLUMNS
        parsed = list(reader)
    assert len(parsed) == 47
    assert parsed[0]["id"] == "je-001"
    for rater_col in CSV_COLUMNS[4:]:
        assert parsed[0][rater_col] == ""


def test_import_labels_rejects_missing_and_out_of_range_and_imports_valid(tmp_path: Path) -> None:
    """import_labels enforces 1..5 range, requires both raters, and computes mean reference."""
    bad_missing_csv = tmp_path / "missing_rater.csv"
    with bad_missing_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerow(
            {
                "id": "je-001",
                "role": "genai_engineer",
                "question": "Why pgvector?",
                "answer": "Transactional metadata filters with HNSW latency benchmarks.",
                "rater_a_clarity": "4",
                "rater_a_depth": "5",
                "rater_a_relevance": "4",
                "rater_b_clarity": "",
                "rater_b_depth": "4",
                "rater_b_relevance": "5",
            }
        )
    with pytest.raises(ValueError, match="rater_b_clarity"):
        import_human_labels(bad_missing_csv, tmp_path / "out1.jsonl")

    bad_range_csv = tmp_path / "out_of_range.csv"
    with bad_range_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerow(
            {
                "id": "je-001",
                "role": "genai_engineer",
                "question": "Why pgvector?",
                "answer": "Transactional metadata filters.",
                "rater_a_clarity": "6",
                "rater_a_depth": "4",
                "rater_a_relevance": "4",
                "rater_b_clarity": "4",
                "rater_b_depth": "4",
                "rater_b_relevance": "4",
            }
        )
    with pytest.raises(ValueError, match="out-of-range"):
        import_human_labels(bad_range_csv, tmp_path / "out2.jsonl")

    valid_csv = tmp_path / "valid_human.csv"
    rows_in = [
        ("je-001", 5, 5, 5, 4, 4, 5),
        ("je-002", 3, 3, 4, 4, 3, 4),
        ("je-003", 2, 1, 2, 2, 2, 2),
        ("je-004", 4, 4, 4, 4, 5, 4),
    ]
    with valid_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for rid, ac, ad, ar, bc, bd, br in rows_in:
            w.writerow(
                {
                    "id": rid,
                    "role": "genai_engineer",
                    "question": "Question text",
                    "answer": "Answer text",
                    "rater_a_clarity": ac,
                    "rater_a_depth": ad,
                    "rater_a_relevance": ar,
                    "rater_b_clarity": bc,
                    "rater_b_depth": bd,
                    "rater_b_relevance": br,
                }
            )

    out_jsonl = tmp_path / "human_dataset.jsonl"
    imported, agr = import_human_labels(valid_csv, out_jsonl)
    assert len(imported) == 4
    first = json.loads(out_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert first["label_source"] == "human"
    assert first["rater1"] == {"clarity": 5, "depth": 5, "relevance": 5}
    assert first["rater2"] == {"clarity": 4, "depth": 4, "relevance": 5}
    assert first["reference_score"] == {"clarity": 4.5, "depth": 4.5, "relevance": 5.0}
    assert agr["overall_within1_pct"] == 100.0
    assert agr["spearman"]["clarity"] == spearman_corr([5, 3, 2, 4], [4, 4, 2, 4])
    assert compute_human_agreement(imported)["pair_count"] == 4
