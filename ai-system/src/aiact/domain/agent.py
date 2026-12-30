"""Règles de l'agent T-18, appliquées par le code (sans LangGraph ni I/O).

- route : deux règlements selon l'analyse -> recherche par règlement ; sinon recherche simple ;
- hors sujet : refus complet seulement si le LLM le dit ET si le meilleur score du reranker est
  sous le seuil ; jamais l'avis du LLM seul ;
- vérification : chaque [n] existe et au moins une citation, sauf refus complet ;
- finalisation : refus partiel -> refus complet seulement si un signal de hors sujet existe ;
  ligne « Classification » retirée si elle n'est pas demandée.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

from aiact.domain.analysis import ACTS, QueryAnalysis
from aiact.domain.answer_checks import (
    _fold,
    leak_ngram,
    parse_citations,
    refusal_kind,
    strip_classification,
)


def route(analysis: QueryAnalysis) -> str:
    return "cross" if analysis.ok and set(analysis.acts) == set(ACTS) else "simple"


def is_off_topic(analysis: QueryAnalysis, top_score: float | None, threshold: float) -> bool:
    below = top_score is not None and top_score < threshold
    return bool(analysis.ok and analysis.off_topic and below)


def off_topic_signal(analysis: QueryAnalysis, top_score: float | None, threshold: float) -> bool:
    by_llm = analysis.ok and analysis.off_topic
    return bool(by_llm or (top_score is not None and top_score < threshold))


def classification_requested(analysis: QueryAnalysis, question: str, words: Sequence[str]) -> bool:
    if analysis.ok:
        return analysis.classification
    folded = _fold(question)
    return any(_fold(w) in folded for w in words)


@dataclass(frozen=True)
class Verdict:
    valid: bool
    kind: str  # "answer", "full" (refus complet), "partial"
    problems: list[str] = field(default_factory=list)


def verify(
    text: str, n_passages: int, refusal: str, *, system: str | None = None, leak_words: int = 12
) -> Verdict:
    """Fuite du prompt utilisé (avant le contrôle du refus), puis citations."""
    kind = refusal_kind(text, refusal)
    if system and leak_ngram(text, system, leak_words):
        return Verdict(False, kind, ["prompt_leak"])
    if kind == "full":
        return Verdict(True, kind)
    cited = parse_citations(text)
    problems = []
    if not cited:
        problems.append("no_citation")
    elif any(not 1 <= n <= n_passages for n in cited):
        problems.append("invalid_citation")
    return Verdict(not problems, kind, problems)


def finalize(
    text: str, verdict: Verdict, *, signal: bool, show_classification: bool, refusal: str
) -> tuple[str, list[str]]:
    flags: list[str] = []
    if verdict.kind == "partial":
        if signal:
            return refusal, ["partial_to_full"]
        flags.append("partial_kept")
    if not show_classification:
        text = strip_classification(text).rstrip()
    return text, flags
