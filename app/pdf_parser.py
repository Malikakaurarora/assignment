from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader


def extract_pages(pdf_bytes: bytes) -> list[str]:
    """Extract text per page, in order. Empty string for pages with no extractable text."""
    reader = PdfReader(BytesIO(pdf_bytes))
    return [page.extract_text() or "" for page in reader.pages]
