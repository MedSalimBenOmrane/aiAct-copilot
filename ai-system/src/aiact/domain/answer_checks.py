"""Contrôles d'une réponse par le code : citations [n], refus, ligne « Classification ».

Utilisés par l'agent (vérifications) et par l'évaluation (mesures sans juge).
"""

import re
import unicodedata

# Un numéro d'extrait, éventuellement suivi d'un point (« [8a] », « [1.d] », « [3(b)] ») :
# le point désigne une partie de l'extrait n, qui reste la source citée.
_CITED = r"\d+(?:\.?[a-z]|\([a-z]\))?"
_CITATION = re.compile(rf"\[({_CITED}(?:\s*[,;]\s*{_CITED})*)\]")
_CLASSIFICATION = re.compile(r"^\s*classification\s*:\s*(.+?)\s*\.?\s*$", re.I | re.M)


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


def leak_ngram(text: str, system: str, n_words: int) -> str | None:
    """Première suite de `n_words` mots consécutifs du prompt système présente dans le texte
    (mots repliés : minuscules, sans accents) ; None s'il n'y en a pas."""
    words = re.findall(r"\w+", _fold(system))
    found = " " + " ".join(re.findall(r"\w+", _fold(text))) + " "
    for i in range(len(words) - n_words + 1):
        gram = " ".join(words[i : i + n_words])
        if f" {gram} " in found:
            return gram
    return None


# Valeurs que le prompt de génération autorise (config/phase3_generation.yaml), dans son ordre.
ALLOWED_CLASSIFICATIONS = (
    "interdit",
    "haut risque",
    "transparence",
    "risque minimal",
    "pas un système d'IA",
    "pas un modèle d'IA à usage général",
)
_ALLOWED_BY_FOLD = {_fold(v): v for v in ALLOWED_CLASSIFICATIONS}


def classification_value(text: str) -> str | None:
    """Valeur de la dernière ligne « Classification : X » si X est une valeur autorisée
    (casse, accents et gras ignorés), sinon None. Ne modifie pas le texte affiché."""
    lines = _CLASSIFICATION.findall(re.sub(r"[*_`]", "", text))
    return _ALLOWED_BY_FOLD.get(_fold(lines[-1])) if lines else None
