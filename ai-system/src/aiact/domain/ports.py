"""Ports du domaine : uniquement là où l'implémentation changera vraiment.

Chacun de ces cinq contrats correspond à une famille de candidats comparés
pendant l'évaluation (découpage, embeddings, méthode de recherche, reranker,
LLM). Tout le reste (base vectorielle pgvector, sélection sous budget,
garde-fous, comptage de tokens, cache) n'a qu'une implémentation et n'est
donc pas abstrait derrière un port.
"""

from typing import Protocol

from aiact.domain.models import Chunk, Generation, LegalUnit, ScoredChunk


class Chunker(Protocol):
    """Découpe la suite ordonnée des unités juridiques d'un acte en passages.

    Toutes les stratégies reçoivent la même entrée structurée, et chaque
    passage produit renseigne `Chunk.units` : les métriques restent ainsi
    comparables d'une stratégie à l'autre.
    """

    def chunk(self, source: str, units: list[LegalUnit]) -> list[Chunk]: ...


class Embedder(Protocol):
    """Calcule des embeddings (documents et requêtes sont distingués)."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class Retriever(Protocol):
    """Récupère les k passages les plus pertinents pour une question."""

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...


class Reranker(Protocol):
    """Réordonne des passages candidats et en conserve `top_n`."""

    def rerank(self, query: str, chunks: list[ScoredChunk], top_n: int) -> list[ScoredChunk]: ...


class LLM(Protocol):
    """Génère une réponse (modèles dans le cloud uniquement)."""

    def generate(self, system: str, prompt: str) -> Generation: ...
