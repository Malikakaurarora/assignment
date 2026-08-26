from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    text: str


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    pages: int
    chunks: list[Chunk]
    embeddings: np.ndarray
    embedder_name: str


class DocumentStore:
    """In-memory doc_id -> vectors + chunks. Process-lifetime only, by design (no
    pre-baked index; everything is built live on /ingest)."""

    def __init__(self) -> None:
        self._docs: dict[str, DocumentRecord] = {}
        self._lock = threading.Lock()

    def put(self, record: DocumentRecord) -> None:
        with self._lock:
            self._docs[record.doc_id] = record

    def get(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            return self._docs.get(doc_id)
