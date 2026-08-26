from __future__ import annotations

from pydantic import BaseModel


class IngestResponse(BaseModel):
    doc_id: str
    pages: int
    chunks: int


class AnswerRequest(BaseModel):
    doc_id: str
    question: str


class Citation(BaseModel):
    page: int
    chunk_id: str


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    abstained: bool
