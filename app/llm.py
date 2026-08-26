from __future__ import annotations

import re
from dataclasses import dataclass

from app.store import Chunk

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "and", "or", "but", "with",
    "what", "when", "where", "who", "which", "how", "why", "does", "do",
    "did", "this", "that", "these", "those", "it", "its", "as", "by",
    "from", "about", "into", "can", "will", "would", "should", "could",
}


def _tokenize(text: str) -> set[str]:
    return {w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1}


@dataclass
class Citation:
    page: int
    chunk_id: str


@dataclass
class GeneratedAnswer:
    text: str
    citations: list[Citation]
    grounded: bool


class AnswerGenerator:
    """LLM sits behind this interface. Swap MockAnswerGenerator for a real model call
    (OpenAI/Anthropic/local) without touching the retrieval or API layer."""

    def generate(self, question: str, chunks: list[Chunk]) -> GeneratedAnswer:
        raise NotImplementedError


class MockAnswerGenerator(AnswerGenerator):
    """No paid API key needed. Purely extractive: it only ever recombines sentences
    that already exist in the retrieved chunks, so it cannot invent facts. Every
    sentence it picks keeps the chunk_id/page it came from for citation."""

    def generate(self, question: str, chunks: list[Chunk], max_sentences: int = 3) -> GeneratedAnswer:
        q_terms = _tokenize(question)
        scored: list[tuple[float, Chunk, str]] = []

        for chunk in chunks:
            for sentence in _SENT_SPLIT_RE.split(chunk.text):
                sentence = sentence.strip()
                if not sentence:
                    continue
                overlap = q_terms & _tokenize(sentence)
                if not overlap:
                    continue
                score = len(overlap) / max(len(q_terms), 1)
                scored.append((score, chunk, sentence))

        if not scored:
            return GeneratedAnswer(text="", citations=[], grounded=False)

        scored.sort(key=lambda t: t[0], reverse=True)

        picked: list[tuple[Chunk, str]] = []
        seen_sentences: set[str] = set()
        for _score, chunk, sentence in scored:
            if sentence in seen_sentences:
                continue
            seen_sentences.add(sentence)
            picked.append((chunk, sentence))
            if len(picked) >= max_sentences:
                break

        answer_text = " ".join(sentence for _chunk, sentence in picked)

        citations: list[Citation] = []
        seen_cites: set[tuple[int, str]] = set()
        for chunk, _sentence in picked:
            key = (chunk.page, chunk.chunk_id)
            if key not in seen_cites:
                seen_cites.add(key)
                citations.append(Citation(page=chunk.page, chunk_id=chunk.chunk_id))

        return GeneratedAnswer(text=answer_text, citations=citations, grounded=True)
