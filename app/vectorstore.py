from __future__ import annotations

import numpy as np


def top_k(embeddings: np.ndarray, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Cosine-similarity search over an in-memory matrix. Embeddings are already
    L2-normalized by the embedder, so a plain dot product is cosine similarity."""
    if embeddings.shape[0] == 0:
        return []
    scores = embeddings @ query_vec
    k = min(k, scores.shape[0])
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]
