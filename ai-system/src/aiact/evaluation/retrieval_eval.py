"""Évaluateur de la phase 1 : la recherche SEULE (ni reranker, ni sélecteur, ni LLM).

`build(candidate)` construit le retriever d'un trio découpage × embeddings ×
méthode ; il est appelé une fois par candidat. Les résultats de recherche
sont mis en cache (clé : config du candidat, question, k), latence d'origine
comprise : relancer ne recalcule rien et ne fausse pas les latences.
"""

import time
from collections.abc import Callable, Sequence

from aiact.cache import JsonCache
from aiact.domain.models import Chunk
from aiact.domain.ports import Retriever
from aiact.evaluation.gold import GoldQuestion
from aiact.evaluation.metrics import retrieval_scores
from aiact.evaluation.protocol import Candidate
from aiact.evaluation.runner import Evaluate, QuestionResult


def _to_dict(chunk: Chunk) -> dict:
    return {
        "id": chunk.id,
        "source": chunk.source,
        "n_tokens": chunk.n_tokens,
        "units": list(chunk.units),
    }


def _from_dict(raw: dict) -> Chunk:
    return Chunk(
        id=raw["id"],
        text="",
        source=raw["source"],
        n_tokens=raw["n_tokens"],
        units=tuple(raw["units"]),
    )


def make_retrieval_evaluator(
    build: Callable[[Candidate], Retriever],
    *,
    retrieve_k: int,
    ks: Sequence[int],
    ndcg_k: int,
    token_budgets: Sequence[int] = (),
    cache: JsonCache | None = None,
) -> Evaluate:
    if any(k > retrieve_k for k in (*ks, ndcg_k)):
        raise ValueError("chaque k doit être <= retrieve_k")
    retrievers: dict[str, Retriever] = {}

    def retrieve(candidate: Candidate, question: GoldQuestion) -> dict:
        if candidate.name not in retrievers:
            retrievers[candidate.name] = build(candidate)
        start = time.perf_counter()
        results = retrievers[candidate.name].retrieve(question.question, retrieve_k)
        latency = time.perf_counter() - start
        return {"chunks": [_to_dict(r.chunk) for r in results], "latency": latency}

    def evaluate(candidate: Candidate, question: GoldQuestion, rep: int) -> QuestionResult:
        key = {
            "stage": "retrieve",
            "config_hash": candidate.config_hash,
            "question": question.question,
            "k": retrieve_k,
        }
        if cache is None:
            value = retrieve(candidate, question)
        else:
            value = cache.get_or_compute(key, lambda: retrieve(candidate, question))
        chunks = [_from_dict(c) for c in value["chunks"]]
        metrics = retrieval_scores(
            chunks, question.units, ks=ks, ndcg_k=ndcg_k, token_budgets=token_budgets
        )
        return QuestionResult(
            metrics=metrics,
            cost=0.0,
            latency=value["latency"],
            extra={"retrieved_ids": [c.id for c in chunks]},
        )

    return evaluate
