"""Reranker neutre : le candidat « sans reranker » de la phase 2.

Il conserve l'ordre de la recherche et coupe à `top_n`, ce qui permet de
mesurer ce qu'un vrai reranker apporte par rapport à la recherche seule.
"""

from aiact.domain.models import ScoredChunk


class NoOpReranker:
    """Ne réordonne rien : renvoie les `top_n` premiers candidats, ordre conservé."""

    def rerank(self, query: str, chunks: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        return chunks[:top_n]
