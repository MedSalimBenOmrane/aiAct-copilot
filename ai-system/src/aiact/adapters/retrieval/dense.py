"""Recherche dense exacte en mémoire (cosinus sur vecteurs normalisés).

En phase 1, la recherche se fait en mémoire pour comparer les 12 couples
découpage × embeddings sans réindexer pgvector ; le trio gagnant est ensuite
indexé dans pgvector (même mesure : produit scalaire de vecteurs normalisés).
"""

import numpy as np

from aiact.domain.models import Chunk, ScoredChunk
from aiact.domain.ports import Embedder


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1.0, norms)


class DenseRetriever:
    def __init__(self, embedder: Embedder, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(f"{vectors.shape} vecteurs pour {len(chunks)} passages")
        self._embedder = embedder
        self._chunks = chunks
        self._matrix = _normalize(np.asarray(vectors, dtype=np.float32))

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        q = _normalize(np.asarray(self._embedder.embed_query(query), dtype=np.float32))
        scores = self._matrix @ q
        order = sorted(range(len(self._chunks)), key=lambda i: (-scores[i], self._chunks[i].id))
        return [ScoredChunk(self._chunks[i], float(scores[i])) for i in order[:k]]
