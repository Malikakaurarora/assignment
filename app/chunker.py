from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RawChunk:
    page: int
    text: str


def chunk_pages(pages: list[str], chunk_size_words: int = 180, overlap_words: int = 40) -> list[RawChunk]:
    """Word-count sliding window per page, so every chunk stays attributable to one page."""
    chunks: list[RawChunk] = []
    step = max(chunk_size_words - overlap_words, 1)

    for page_num, page_text in enumerate(pages, start=1):
        words = page_text.split()
        if not words:
            continue

        start = 0
        while start < len(words):
            piece = words[start : start + chunk_size_words]
            if piece:
                chunks.append(RawChunk(page=page_num, text=" ".join(piece)))
            if start + chunk_size_words >= len(words):
                break
            start += step

    return chunks
