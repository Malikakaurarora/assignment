from __future__ import annotations

import logging

import numpy as np

from app import config

logger = logging.getLogger(__name__)


class Embedder:
    name: str
    min_similarity: float

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    """Dense semantic embeddings. Needs the model available locally or downloadable once."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.name = f"sentence-transformers/{model_name}"
        self.min_similarity = config.MIN_SIMILARITY_SEMANTIC

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


class HashingEmbedder(Embedder):
    """Stateless sparse term-frequency embeddings. No download, no fitting, fully offline."""

    def __init__(self, n_features: int = 16384):
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
        )
        self.name = f"hashing-tf/{n_features}"
        self.min_similarity = config.MIN_SIMILARITY_HASHED

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = self._vectorizer.transform(list(texts))
        return np.asarray(matrix.todense(), dtype=np.float32)


def build_default_embedder() -> Embedder:
    """Prefer real semantic embeddings; fall back to the offline hashing embedder if the
    sentence-transformers model can't be loaded (not installed, or no network to fetch it)."""
    try:
        return SentenceTransformerEmbedder()
    except Exception as exc:  # noqa: BLE001 - deliberately broad, this is a runtime fallback
        logger.warning("sentence-transformers unavailable (%s); falling back to hashing embedder.", exc)
        return HashingEmbedder()
