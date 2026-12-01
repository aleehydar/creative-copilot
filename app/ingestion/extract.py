"""Turn an uploaded file into text, keeping the structure we need for citations (pages / lines)."""
from __future__ import annotations

from dataclasses import dataclass


class ExtractionError(Exception):
    """User-facing problem with the file (shown in the upload status)."""


@dataclass
class Extracted:
    kind: str                     # 'pdf' | 'text'
    pages: list[str] | None = None   # one string per PDF page (index 0 = page 1)
    text: str | None = None


def extract(path: str, kind: str) -> Extracted:
    if kind == "pdf":
        return _extract_pdf(path)
    return _extract_text(path)


def _extract_pdf(path: str) -> Extracted:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ExtractionError("The PDF is password-protected.")
        pages = [(p.extract_text() or "") for p in reader.pages]
    except ExtractionError:
        raise
    except (PdfReadError, ValueError, OSError) as e:
        raise ExtractionError(f"Could not read the PDF: {e}") from e
    if sum(len(p.strip()) for p in pages) < 20:
        raise ExtractionError("No extractable text in this PDF (scanned images?). OCR is not implemented.")
    return Extracted(kind="pdf", pages=pages)


def _extract_text(path: str) -> Extracted:
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeError:
            continue
    else:  # pragma: no cover - latin-1 never fails
        raise ExtractionError("Could not decode the text file.")
    if len(text.strip()) < 5:
        raise ExtractionError("The file is empty.")
    return Extracted(kind="text", text=text)
