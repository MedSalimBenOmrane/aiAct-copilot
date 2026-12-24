"""Hybride par Reciprocal Rank Fusion, repris de `HybridRRFRetriever` du dépôt de référence.

Seul le rang compte : score = somme sur les classements de 1 / (rrf_k + rang).
Chaque retriever renvoie k passages (comme la référence) ; égalités départagées
par identifiant pour que le résultat soit reproductible.
"""

from aiact.domain.models import Chunk, ScoredChunk
from aiact.domain.ports import Retriever


class HybridRRFRetriever:
    def __init__(self, dense: Retriever, sparse: Retriever, rrf_k: int = 60) -> None:
        self._dense = dense
        self._sparse = sparse
        self._rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        scores: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        for results in (self._dense.retrieve(query, k), self._sparse.retrieve(query, k)):
            for rank, scored in enumerate(results, start=1):
                cid = scored.chunk.id
                chunks.setdefault(cid, scored.chunk)
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self._rrf_k + rank)
        ranked = sorted(scores, key=lambda cid: (-scores[cid], cid))
        return [ScoredChunk(chunks[cid], scores[cid]) for cid in ranked[:k]]
