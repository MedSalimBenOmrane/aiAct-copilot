"""Mesures déterministes d'une réponse (sans juge) : citations, classification, refus.

- Les prompts citent les extraits par leur numéro [n] ; le code convertit [n] en unités
  juridiques (article, paragraphe, point) grâce aux passages figés.
- Exactitude des citations au niveau article : précision (part des extraits cités qui
  touchent un article attendu) et rappel (part des articles attendus cités).
- Classification : dernière ligne « Classification : <valeur> » ; macro-F1 sur les
  classes du jeu de test.
"""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from aiact.domain.legal import LegalUnitId, project_units

# Un numéro d'extrait, éventuellement suivi d'un point (« [8a] », « [1.d] », « [3(b)] ») :
# le point désigne une partie de l'extrait n, qui reste la source citée.
_CITED = r"\d+(?:\.?[a-z]|\([a-z]\))?"
_CITATION = re.compile(rf"\[({_CITED}(?:\s*[,;]\s*{_CITED})*)\]")
_CLASSIFICATION = re.compile(r"^\s*classification\s*:\s*(.+?)\s*\.?\s*$", re.I | re.M)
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


def parse_citations(text: str) -> list[int]:
    """Numéros d'extraits cités ([2], [1][3], [2, 4], [8a] → 8), dans l'ordre d'apparition."""
    groups = _CITATION.findall(text)
    return [int(re.match(r"\d+", n).group()) for g in groups for n in re.split(r"\s*[,;]\s*", g)]


def is_refusal(text: str, sentence: str) -> bool:
    return text.strip().lower().startswith(sentence.strip().lower())


_REFUSAL_OPENER = re.compile(
    r"^(?:les )?(?:passages|extraits)(?: fournis)? ne (?:me )?(?:"
    r"permettent pas(?: [\w-]+){0,2}? (?:de repondre|d'y repondre)"
    r"|contiennent (?:pas|aucune?)|mentionnent pas|precisent pas|traitent pas"
    r"|abordent pas|fournissent pas|indiquent pas)\b"
)
# Bascule vers une réponse après le refus annoncé (une explication du refus reste un refus).
_PIVOT = re.compile(
    r"^(?:cependant|toutefois|neanmoins|en revanche|cela dit|par ailleurs|voici|"
    r"il est (?:toutefois|cependant) possible|on peut (?:toutefois|cependant))\b"
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def refusal_kind(text: str, sentence: str) -> str:
    """« full » : phrase de refus (ou variante, ex. « … ne permettent pas de répondre
    directement … »), éventuellement suivie d'une explication ; « partial » : refus annoncé
    puis réponse quand même (citations [n], ligne « Classification : » ou bascule du type
    « Cependant, … », « Voici … ») ; « answer » sinon.
    `sentence` (phrase officielle) est toujours reconnue."""
    clean = re.sub(r"[*_`]", "", text).strip()
    parts = [p for p in _SENTENCE_END.split(clean) if p.strip()]
    if not parts:
        return "answer"
    first = parts[0]
    if not (_REFUSAL_OPENER.match(_fold(first)) or _fold(first) == _fold(sentence)):
        return "answer"
    rest = parts[1:]
    answers_anyway = (
        parse_citations(" ".join(rest))
        or _CLASSIFICATION.search("\n".join(rest))
        or any(_PIVOT.match(_fold(p)) for p in rest)
    )
    return "partial" if answers_anyway else "full"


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


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    return "".join(c for c in text if not unicodedata.combining(c)).strip(' .«»"')


def has_classification(text: str) -> bool:
    """La réponse contient-elle une ligne « Classification : … » (même en gras) ?"""
    return bool(_CLASSIFICATION.search(re.sub(r"[*_`]", "", text)))


def strip_classification(text: str) -> str:
    """Réponse sans ses lignes « Classification : … » (mesurées par le macro-F1, pas par le
    juge)."""
    lines = text.splitlines(keepends=True)
    return "".join(x for x in lines if not _CLASSIFICATION.match(re.sub(r"[*_`]", "", x)))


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
