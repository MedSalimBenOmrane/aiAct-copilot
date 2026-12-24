"""Hybride par Reciprocal Rank Fusion, repris de `HybridRRFRetriever` du dépôt de référence.

Seul le rang compte : score = somme sur les classements de 1 / (rrf_k + rang).
Chaque retriever renvoie `depth` passages avant la fusion (k par défaut, comme
la référence) ; égalités départagées par identifiant (résultat reproductible).
"""

from aiact.domain.models import Chunk, ScoredChunk
from aiact.domain.ports import Retriever


class HybridRRFRetriever:
    def __init__(
        self, dense: Retriever, sparse: Retriever, rrf_k: int = 60, depth: int | None = None
    ) -> None:
        self._depth = depth
        self._dense = dense
        self._sparse = sparse
        self._rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        scores: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        depth = max(k, self._depth or k)
        for results in (self._dense.retrieve(query, depth), self._sparse.retrieve(query, depth)):
            for rank, scored in enumerate(results, start=1):
                cid = scored.chunk.id
                chunks.setdefault(cid, scored.chunk)
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self._rrf_k + rank)
        ranked = sorted(scores, key=lambda cid: (-scores[cid], cid))
        return [ScoredChunk(chunks[cid], scores[cid]) for cid in ranked[:k]]
