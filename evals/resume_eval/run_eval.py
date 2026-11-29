"""Evaluate resume parsing and extraction recall across evals/resume_eval/samples."""

import json
import tempfile
from pathlib import Path

from app.config import Settings
from app.core.errors import AppError
from app.llm.mock import MockProvider
from app.services.resume_extractor import extract_resume_profile
from app.services.resume_parser import (
    clean_resume_text,
    extract_text_in_subprocess,
    validate_and_store_upload,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "samples"
LABELS_PATH = BASE_DIR / "labels.json"


def run_resume_eval() -> dict[str, object]:
    """Run extraction across all 10 sample resumes and compute skill recall."""
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    provider = MockProvider()

    with tempfile.TemporaryDirectory() as tmpdir:
        settings = Settings(_env_file=None, storage_dir=tmpdir, privacy_mode="cloud")
        total_expected = 0
        total_recalled = 0
        results: list[dict[str, object]] = []

        for entry in labels:
            sample_path = SAMPLES_DIR / entry["file"]
            content = sample_path.read_bytes()
            stored_path, file_type = validate_and_store_upload(
                sample_path.name, content, settings=settings
            )
            pages, raw_text = extract_text_in_subprocess(stored_path, file_type)
            cleaned = clean_resume_text(raw_text, pages=pages)

            if len(cleaned.strip()) < 20:
                if entry.get("expect_error"):
                    results.append({"file": entry["file"], "status": "expected_error_ok"})
                    continue
                raise AppError(422, "UNREADABLE_RESUME", f"No text in {entry['file']}")

            profile = extract_resume_profile(cleaned, provider, settings=settings)
            extracted_lower = {s.lower() for s in profile.skills}
            expected = entry.get("expected_skills", [])
            hits = sum(1 for sk in expected if sk.lower() in extracted_lower)
            total_expected += len(expected)
            total_recalled += hits

            results.append(
                {
                    "file": entry["file"],
                    "status": "ok",
                    "confidence": profile.parse_confidence,
                    "skills_hits": hits,
                    "skills_expected": len(expected),
                }
            )

        recall = round(total_recalled / max(total_expected, 1), 4)
        return {
            "sample_count": len(labels),
            "skills_recall": recall,
            "results": results,
        }


if __name__ == "__main__":
    summary = run_resume_eval()
    print(json.dumps(summary, indent=2))
