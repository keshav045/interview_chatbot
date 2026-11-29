"""Resume upload validation, subprocess text extraction, and text cleanup."""

import io
import json
import os
import re
import subprocess
import sys
import uuid
import zipfile
from collections import Counter
from pathlib import Path

from app.config import Settings, get_settings
from app.core.errors import AppError

_FORBIDDEN_INNER_EXTS = (".zip", ".rar", ".7z", ".tar", ".gz", ".exe", ".bat", ".ps1", ".docm")
_API_ROOT = Path(__file__).resolve().parents[2]


def _validate_pdf_bytes(content: bytes, max_pages: int) -> None:
    import pymupdf

    try:
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            if doc.page_count < 1:
                raise AppError(422, "INVALID_PDF", "Uploaded PDF contains no pages.")
            if doc.page_count > max_pages:
                raise AppError(
                    422,
                    "PDF_TOO_MANY_PAGES",
                    f"PDF has {doc.page_count} pages; maximum allowed is {max_pages}.",
                )
    except AppError:
        raise
    except Exception as exc:
        raise AppError(422, "INVALID_PDF", "Uploaded file is not a readable PDF.") from exc


def _validate_docx_bytes(content: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = [n.lower() for n in zf.namelist()]
            if "word/document.xml" not in names:
                raise AppError(
                    415,
                    "UNSUPPORTED_MEDIA_TYPE",
                    "ZIP file is not a valid DOCX document.",
                )
            if any("vbaproject.bin" in n for n in names):
                raise AppError(
                    415,
                    "MACROS_NOT_ALLOWED",
                    "Macro-enabled Word documents are rejected for security.",
                )
            if any(n.endswith(_FORBIDDEN_INNER_EXTS) for n in names):
                raise AppError(
                    415,
                    "NESTED_ARCHIVE_NOT_ALLOWED",
                    "Nested archives or executable files are not allowed.",
                )
    except AppError:
        raise
    except zipfile.BadZipFile as exc:
        raise AppError(422, "INVALID_DOCX", "Uploaded file is not a valid DOCX archive.") from exc


def validate_and_store_upload(
    filename: str,
    content: bytes,
    *,
    settings: Settings | None = None,
) -> tuple[Path, str]:
    """Validate upload by magic bytes, size, and page count; save outside web root."""
    cfg = settings or get_settings()
    if not content:
        raise AppError(400, "EMPTY_FILE", "Uploaded resume file is empty.")

    max_bytes = cfg.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise AppError(
            413,
            "FILE_TOO_LARGE",
            f"Resume exceeds {cfg.max_upload_mb} MB limit.",
        )

    lower_name = (filename or "").lower()
    if lower_name.endswith(".docm"):
        raise AppError(
            415,
            "MACROS_NOT_ALLOWED",
            "Macro-enabled Word documents (.docm) are not allowed.",
        )

    if content.startswith(b"%PDF-"):
        file_type = "pdf"
        _validate_pdf_bytes(content, cfg.max_pdf_pages)
    elif content.startswith(b"PK\x03\x04"):
        file_type = "docx"
        _validate_docx_bytes(content)
    else:
        raise AppError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "Only valid PDF and DOCX files are accepted (checked by file signature).",
        )

    uploads_dir = Path(cfg.storage_dir).resolve() / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    stored_path = uploads_dir / f"{uuid.uuid4().hex}.{file_type}"
    stored_path.write_bytes(content)
    return stored_path, file_type


def extract_text_in_subprocess(
    file_path: Path,
    file_type: str,
    *,
    timeout_s: int = 10,
) -> tuple[list[str], str]:
    """Extract text in an isolated subprocess bounded by a strict timeout."""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_API_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(_API_ROOT)

    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.services._resume_extract_worker",
                str(file_path),
                file_type,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise AppError(
            422,
            "EXTRACTION_TIMEOUT",
            f"Resume text extraction exceeded {timeout_s}s timeout.",
        ) from exc

    if result.returncode != 0:
        raise AppError(422, "EXTRACTION_FAILED", "Failed to extract text from resume file.")

    try:
        payload = json.loads(result.stdout)
        pages = [str(p) for p in payload.get("pages", [])]
        text = str(payload.get("text", ""))
    except json.JSONDecodeError as exc:
        raise AppError(422, "EXTRACTION_FAILED", "Corrupt extractor output.") from exc

    return pages, text


def clean_resume_text(raw_text: str, pages: list[str] | None = None) -> str:
    """Normalize whitespace, join hyphenated line breaks, and strip repeated headers/footers."""
    if pages and len(pages) >= 2:
        first_lines: list[str] = []
        last_lines: list[str] = []
        for p in pages:
            lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
            if lines:
                first_lines.append(lines[0])
                last_lines.append(lines[-1])
        repeated = {
            line
            for line, cnt in Counter(first_lines + last_lines).items()
            if cnt >= 2 and len(line) <= 80
        }
        cleaned_pages: list[str] = []
        for p in pages:
            kept = [ln for ln in p.splitlines() if ln.strip() not in repeated]
            cleaned_pages.append("\n".join(kept))
        text = "\n\n".join(cleaned_pages)
    else:
        text = raw_text

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words broken across line-end hyphens
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)
    # Collapse horizontal spaces and 3+ blank lines while preserving section order
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()
