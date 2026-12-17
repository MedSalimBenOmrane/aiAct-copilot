"""Métriques par question, calculées aux niveaux article (primaire) et paragraphe.

Recherche (phase 1, sur la liste ordonnée des passages renvoyés) :
- `recall@k`     : part des unités attendues couvertes par les k premiers passages ;
- `recall@Ntok`  : idem, mais dans un budget de N tokens (passages pris dans
                   l'ordre tant que le budget n'est pas dépassé). Corrige
                   l'avantage des gros passages : à budget égal, on compare
                   vraiment des découpages différents ;
- `mrr`          : 1 / rang du premier passage qui couvre une unité attendue ;
- `ndcg@k`       : moyenne, sur les unités attendues, de 1/log2(1 + rang du
                   premier passage qui la couvre) (0 au-delà de k). Le
                   maximum (1) est atteint quand toutes sont au rang 1, ce qui
                   est possible car un passage peut couvrir plusieurs unités.

Contexte (phases 2-3, sur les passages sélectionnés) : `context_recall`,
`context_precision` (reprises du dépôt de référence, au niveau unités).

Refus : une question hors corpus doit être refusée ; une question du corpus
ne doit pas l'être.

Citations : le texte cite des unités sous la forme `[AIA:art5(1)]` ou
`[AIA:art5(1); RGPD:art22(1)]`.

Une métrique sans objet vaut None (ex. recherche sur une question hors
corpus) et n'entre pas dans les moyennes.
"""

import math
import re
from collections.abc import Sequence

from aiact.domain.legal import (
    InvalidLegalUnitError,
    LegalUnitId,
    project_units,
)
from aiact.domain.models import Chunk

LEVELS = ("article", "paragraph")
Score = float | None


def _project(units: Sequence[str], level: str) -> set[str]:
    return set(project_units(units, level))


def _first_ranks(chunks: Sequence[Chunk], gold: set[str], level: str) -> dict[str, int]:
    """Rang (1-indexé) du premier passage couvrant chaque unité attendue."""
    ranks: dict[str, int] = {}
    for rank, chunk in enumerate(chunks, start=1):
        for unit in _project(chunk.units, level) & gold:
            ranks.setdefault(unit, rank)
    return ranks


def recall_at_k(chunks: Sequence[Chunk], gold_units: Sequence[str], k: int, level: str) -> Score:
    gold = _project(gold_units, level)
    if not gold:
        return None
    covered: set[str] = set()
    for chunk in chunks[:k]:
        covered |= _project(chunk.units, level)
    return len(covered & gold) / len(gold)


def recall_within_tokens(
    chunks: Sequence[Chunk], gold_units: Sequence[str], budget: int, level: str
) -> Score:
    gold = _project(gold_units, level)
    if not gold:
        return None
    covered: set[str] = set()
    used = 0
    for chunk in chunks:
        if used + chunk.n_tokens > budget:
            break
        used += chunk.n_tokens
        covered |= _project(chunk.units, level)
    return len(covered & gold) / len(gold)


def mrr(chunks: Sequence[Chunk], gold_units: Sequence[str], level: str) -> Score:
    gold = _project(gold_units, level)
    if not gold:
        return None
    ranks = _first_ranks(chunks, gold, level)
    return 1.0 / min(ranks.values()) if ranks else 0.0


def ndcg_at_k(chunks: Sequence[Chunk], gold_units: Sequence[str], k: int, level: str) -> Score:
    gold = _project(gold_units, level)
    if not gold:
        return None
    ranks = _first_ranks(chunks[:k], gold, level)
    return sum(1.0 / math.log2(1 + r) for r in ranks.values()) / len(gold)


def retrieval_scores(
    chunks: Sequence[Chunk],
    gold_units: Sequence[str],
    *,
    ks: Sequence[int],
    ndcg_k: int,
    token_budgets: Sequence[int] = (),
) -> dict[str, Score]:
    """Toutes les métriques de recherche, préfixées par le niveau."""
    scores: dict[str, Score] = {}
    for level in LEVELS:
        for k in ks:
            scores[f"{level}_recall@{k}"] = recall_at_k(chunks, gold_units, k, level)
        for budget in token_budgets:
            scores[f"{level}_recall@{budget}tok"] = recall_within_tokens(
                chunks, gold_units, budget, level
            )
        scores[f"{level}_mrr"] = mrr(chunks, gold_units, level)
        scores[f"{level}_ndcg@{ndcg_k}"] = ndcg_at_k(chunks, gold_units, ndcg_k, level)
    return scores


def context_scores(
    selected_units: Sequence[str], gold_units: Sequence[str], level: str
) -> dict[str, Score]:
    """Rappel et précision du contexte sélectionné (unités projetées au niveau)."""
    gold = _project(gold_units, level)
    selected = _project(selected_units, level)
    recall = len(selected & gold) / len(gold) if gold else None
    precision = len(selected & gold) / len(selected) if gold and selected else None
    if gold and not selected:
        precision = 0.0
    return {f"{level}_context_recall": recall, f"{level}_context_precision": precision}


def refusal_scores(abstained: bool, expects_refusal: bool) -> dict[str, Score]:
    """`correct_refusal` (hors corpus) ou `false_refusal` (dans le corpus)."""
    if expects_refusal:
        return {"correct_refusal": 1.0 if abstained else 0.0, "false_refusal": None}
    return {"correct_refusal": None, "false_refusal": 1.0 if abstained else 0.0}


_CITATION_BLOCK = re.compile(r"\[([A-Z]+:[^\]]+)\]")


def extract_citations(text: str) -> list[str]:
    """Citations brutes trouvées dans le texte, dans l'ordre, sans doublon."""
    found: list[str] = []
    for block in _CITATION_BLOCK.findall(text):
        for part in re.split(r"[;,]", block):
            ref = part.strip()
            if ref and ref not in found:
                found.append(ref)
    return found


def citation_scores(
    text: str,
    context_units: Sequence[str],
    gold_units: Sequence[str],
    level: str = "article",
) -> dict[str, Score]:
    """Vérification des citations d'une réponse.

    - `citation_validity`  : part des citations qui sont des identifiants valides ;
    - `citation_precision` : part des citations valides présentes dans le contexte
                             fourni au LLM (une citation hors contexte est inventée) ;
    - `citation_recall`    : part des unités attendues effectivement citées.
    """
    cited = extract_citations(text)
    valid: list[str] = []
    for ref in cited:
        try:
            valid.append(str(LegalUnitId.parse(ref)))
        except InvalidLegalUnitError:
            continue
    cited_level = _project(valid, level)
    context = _project(context_units, level)
    gold = _project(gold_units, level)
    return {
        "citation_validity": len(valid) / len(cited) if cited else None,
        "citation_precision": len(cited_level & context) / len(cited_level)
        if cited_level
        else None,
        "citation_recall": len(cited_level & gold) / len(gold) if gold else None,
    }
