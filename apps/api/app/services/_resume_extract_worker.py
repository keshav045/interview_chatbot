"""Subprocess worker for timeout-isolated PDF and DOCX text extraction."""

import json
import sys
from pathlib import Path


def _extract_pdf_page_text(page: object) -> str:
    """Extract PDF page text preserving two-column reading order when detected."""
    blocks = page.get_text("blocks")  # type: ignore[attr-defined]
    text_blocks = [b for b in blocks if len(b) >= 5 and isinstance(b[4], str) and b[4].strip()]
    if not text_blocks:
        return ""

    page_width = float(page.rect.width) if hasattr(page, "rect") else 612.0
    midpoint = page_width * 0.48
    left = [b for b in text_blocks if b[2] <= midpoint + 25]
    right = [b for b in text_blocks if b[0] >= midpoint - 25]

    # Treat as two-column only if both columns carry substantial distinct blocks
    if len(left) >= 2 and len(right) >= 2 and (len(left) + len(right)) >= len(text_blocks) * 0.8:
        left_sorted = sorted(left, key=lambda b: (round(b[1], 1), b[0]))
        right_sorted = sorted(right, key=lambda b: (round(b[1], 1), b[0]))
        ordered = left_sorted + right_sorted
    else:
        ordered = sorted(text_blocks, key=lambda b: (round(b[1], 1), b[0]))

    return "\n".join(str(b[4]).strip() for b in ordered)


def extract_pdf(path: Path) -> tuple[list[str], str]:
    """Extract text from PDF via PyMuPDF, falling back to pdfplumber and optional OCR."""
    import pymupdf

    pages: list[str] = []
    with pymupdf.open(path) as doc:
        for page in doc:
            pages.append(_extract_pdf_page_text(page))

    combined = "\n\n".join(p for p in pages if p).strip()
    if len(combined) >= 200:
        return pages, combined

    # Fallback 1: pdfplumber
    try:
        import pdfplumber

        plumber_pages: list[str] = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                plumber_pages.append((page.extract_text() or "").strip())
        plumber_combined = "\n\n".join(p for p in plumber_pages if p).strip()
        if len(plumber_combined) > len(combined):
            pages = plumber_pages
            combined = plumber_combined
    except Exception:
        pass

    if len(combined) >= 200:
        return pages, combined

    # Fallback 2: OCR only if tesseract binary & pytesseract are installed
    try:
        import io
        import shutil

        if shutil.which("tesseract"):
            import pytesseract
            from PIL import Image

            ocr_pages: list[str] = []
            with pymupdf.open(path) as doc:
                for page in doc:
                    pix = page.get_pixmap(dpi=200)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_pages.append(pytesseract.image_to_string(img).strip())
            ocr_combined = "\n\n".join(p for p in ocr_pages if p).strip()
            if len(ocr_combined) > len(combined):
                return ocr_pages, ocr_combined
    except Exception:
        pass

    return pages, combined


def extract_docx(path: Path) -> tuple[list[str], str]:
    """Extract paragraphs and table cells from a DOCX document."""
    from docx import Document

    doc = Document(str(path))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = "\n".join(parts)
    return ([text] if text else []), text


def main() -> None:
    """CLI entrypoint called inside timeout-bounded subprocess."""
    if len(sys.argv) != 3:
        raise SystemExit("Usage: _resume_extract_worker <file_path> <pdf|docx>")
    file_path = Path(sys.argv[1])
    file_type = sys.argv[2].lower()

    if file_type == "pdf":
        pages, text = extract_pdf(file_path)
    elif file_type == "docx":
        pages, text = extract_docx(file_path)
    else:
        raise SystemExit(f"Unsupported file_type: {file_type}")

    print(json.dumps({"pages": pages, "text": text}, ensure_ascii=True))


if __name__ == "__main__":
    main()
