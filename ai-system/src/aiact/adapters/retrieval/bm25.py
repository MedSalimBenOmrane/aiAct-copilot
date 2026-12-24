"""Recherche lexicale BM25 (rank_bm25), reprise de `BM25Retriever` du dépôt de référence.

Index en mémoire sur les passages ; tokenisation simple (mots en minuscules,
accents conservés), sans racinisation : c'est la variante de référence.
"""

import re

from rank_bm25 import BM25Okapi

from aiact.domain.models import Chunk, ScoredChunk

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = chunks
        corpus = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(corpus, k1=k1, b=b) if corpus else None

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        if self._bm25 is None or k <= 0:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(self._chunks)), key=lambda i: (-scores[i], self._chunks[i].id))
        return [ScoredChunk(self._chunks[i], float(scores[i])) for i in order[:k]]
