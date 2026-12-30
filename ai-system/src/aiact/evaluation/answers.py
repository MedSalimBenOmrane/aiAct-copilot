"""Mesures déterministes d'une réponse (sans juge) : citations, classification, refus.

- Les prompts citent les extraits par leur numéro [n] ; le code convertit [n] en unités
  juridiques (article, paragraphe, point) grâce aux passages figés.
- Exactitude des citations au niveau article : précision (part des extraits cités qui
  touchent un article attendu) et rappel (part des articles attendus cités).
- Classification : dernière ligne « Classification : <valeur> » ; macro-F1 sur les
  classes du jeu de test.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from aiact.domain.answer_checks import (  # noqa: F401  (réexportés)
    _CLASSIFICATION,
    _fold,
    has_classification,
    is_refusal,
    parse_citations,
    refusal_kind,
    strip_classification,
)
from aiact.domain.legal import LegalUnitId, project_units

ACT_NAMES = {"AIA": "AI Act", "RGPD": "RGPD"}

# Valeurs proposées au LLM (français) -> classes du jeu de test (`expected_risk`).
CLASSES = {
    "interdit": "prohibited",
    "haut risque": "high_risk",
    "transparence": "transparency",
    "risque minimal": "minimal",
    "pas un systeme d'ia": "not_ai_system",
    "pas un modele d'ia a usage general": "not_gpai",
}


def _is_recital(units: Sequence[str]) -> bool:
    return bool(units) and all(LegalUnitId.parse(u).kind == "rec" for u in units)


def unit_label(unit: str) -> str:
    """Forme lisible : « AI Act, art. 6, § 3 », « AI Act, annexe III, point 1 a) »."""
    u = LegalUnitId.parse(unit)
    act = ACT_NAMES.get(u.act, u.act)
    if u.kind == "rec":
        return f"{act}, considérant {u.number}"
    if u.kind == "ann":
        point = "" if u.part is None else f", point {u.part}" + (f" {u.point})" if u.point else "")
        return f"{act}, annexe {u.number}{point}"
    out = f"{act}, art. {u.number}"
    if u.part is not None:
        out += f", § {u.part}"
    if u.point is not None:
        out += f", point {u.point})"
    return out


def cited_units(citations: Sequence[int], passages: Sequence[Mapping[str, Any]]) -> list[str]:
    """Unités des extraits cités, dédoublonnées dans l'ordre ; numéros inexistants ignorés."""
    out: list[str] = []
    for n in citations:
        if 1 <= n <= len(passages):
            out += [u for u in passages[n - 1]["units"] if u not in out]
    return out


def citation_metrics(
    text: str, passages: Sequence[Mapping[str, Any]], gold_units: Sequence[str]
) -> dict[str, Any]:
    cits = parse_citations(text)
    gold = set(project_units(list(gold_units), "article"))
    valid = [n for n in cits if 1 <= n <= len(passages)]
    # considérants neutres : hors du calcul de la précision (part rapportée à côté)
    scored = [n for n in valid if not _is_recital(passages[n - 1]["units"])]
    hits = [n for n in scored if set(project_units(passages[n - 1]["units"], "article")) & gold]
    cited_articles = set(project_units(cited_units(valid, passages), "article"))
    # F1 au niveau de l'article, considérants exclus des deux côtés (règle de secours)
    gold_art = {u for u in gold if LegalUnitId.parse(u).kind != "rec"}
    scored_art = set(project_units(cited_units(scored, passages), "article"))
    recall = len(scored_art & gold_art) / len(gold_art) if gold_art else 0.0
    return {
        "n_citations": len(cits),
        "citations_valid": bool(cits) and len(valid) == len(cits),
        "citation_precision": len(hits) / len(scored) if scored else 0.0,
        "recital_share": (len(valid) - len(scored)) / len(valid) if valid else None,
        "citation_recall": len(cited_articles & gold) / len(gold) if gold else None,
        "citation_f1": _f1(len(hits) / len(scored) if scored else 0.0, recall),
        "cited_labels": [unit_label(u) for u in cited_units(valid, passages)],
    }


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def parse_classification(text: str) -> str | None:
    lines = _CLASSIFICATION.findall(re.sub(r"[*_`]", "", text))  # gras ou italique Markdown
    return CLASSES.get(_fold(lines[-1])) if lines else None


def macro_f1(gold: Sequence[str], pred: Sequence[str | None]) -> float:
    """Macro-F1 sur les classes présentes dans le jeu de test ; une prédiction absente
    ou hors de ces classes compte comme une erreur."""
    scores = []
    for label in sorted(set(gold)):
        tp = sum(g == label and p == label for g, p in zip(gold, pred, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, pred, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, pred, strict=True))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)
