"""Opérations de recherche pures : fenêtre de tokens, fusion RRF, budget partagé.

Sans I/O ; utilisées par l'agent et par l'évaluation.
"""

from collections.abc import Mapping, Sequence

from aiact.domain.models import Chunk


def token_window(chunks: Sequence[Chunk], tokens: int, max_n: int) -> list[Chunk]:
    """Premiers passages entiers dont le total reste <= `tokens`, au plus `max_n`."""
    out: list[Chunk] = []
    total = 0
    for c in chunks[:max_n]:
        if total + c.n_tokens > tokens:
            break
        out.append(c)
        total += c.n_tokens
    return out


def rrf_fuse(rankings: Sequence[Sequence[str]], *, rrf_k: int = 60, depth: int = 200) -> list[str]:
    """Reciprocal Rank Fusion (rang seul) ; égalités départagées par identifiant."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking[:depth], start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


def fill(ids: Sequence[str], cmap: Mapping[str, Chunk], tokens: int, max_n: int) -> list[str]:
    return [c.id for c in token_window([cmap[i] for i in ids], tokens, max_n)]


def split_budget(
    ranked: Mapping[str, Sequence[tuple[str, float]]], cmap: Mapping[str, Chunk], *, budget: int
) -> list[str]:
    """Budget partagé à parts égales entre les règlements visés ; la part non utilisée va
    aux passages restants par score du reranker. Contexte trié par score décroissant."""
    share = budget // max(1, len(ranked))
    scores = {i: s for pairs in ranked.values() for i, s in pairs}
    chosen: set[str] = set()
    for pairs in ranked.values():
        chosen |= set(fill([i for i, _ in pairs], cmap, share, 10**6))
    used = sum(cmap[i].n_tokens for i in chosen)
    rest = sorted((i for i in scores if i not in chosen), key=lambda i: (-scores[i], i))
    chosen |= set(fill(rest, cmap, budget - used, 10**6))
    return sorted(chosen, key=lambda i: (-scores[i], i))


def compose_ranked(
    ranked: Mapping[str, Sequence[tuple[str, float]]], cmap: Mapping[str, Chunk], budget: int
) -> list[str]:
    if len(ranked) == 1:
        return fill([i for i, _ in next(iter(ranked.values()))], cmap, budget, 10**6)
    return split_budget(ranked, cmap, budget=budget)
