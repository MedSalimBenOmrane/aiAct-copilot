"""Nettoyage des unités juridiques (chantier A).

- Unicode NFC ;
- espaces insécables et fines (U+00A0, U+202F…) -> espace simple ; caractères
  invisibles (trait d'union conditionnel, espace sans chasse) supprimés ;
- apostrophes typographiques -> ``'`` ; guillemets anglais -> « » collés au
  texte (``«déployeur»``, forme dominante d'EUR-Lex) ;
- pas d'espace avant ``; : ! ?`` (EUR-Lex mélange les deux usages) ;
- refus des unités vides, des identifiants en double ou mal formés, des
  types inconnus et des parents absents.

La normalisation est idempotente : ``normalize_text(normalize_text(x)) == normalize_text(x)``.
"""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import replace

from aiact.domain.legal import InvalidLegalUnitError, LegalUnitId
from aiact.ingestion.parse import UNIT_TYPES, Unit

_SPACES = dict.fromkeys(map(ord, "\u00a0\u202f\u2007\u2009\u200a\u2002\u2003\u2005"), " ")
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"), None)
_QUOTES = dict(zip(map(ord, "’‘ʼ‛“”„‟"), ["'", "'", "'", "'", "«", "»", "«", "»"], strict=True))
_TABLE = {**_SPACES, **_INVISIBLE, **_QUOTES}
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_GUILLEMET_OPEN_RE = re.compile(r"« +")
_GUILLEMET_CLOSE_RE = re.compile(r" +»")
_SPACE_BEFORE_PUNCT_RE = re.compile(r" +([;:!?])")


class CleaningError(ValueError):
    """Unité refusée par le nettoyage (vide, doublon, identifiant invalide…)."""


def normalize_text(text: str) -> str:
    """Normalise un texte (cf. docstring du module), ligne par ligne."""
    text = unicodedata.normalize("NFC", text).translate(_TABLE)
    lines = []
    for line in text.splitlines():
        line = _MULTI_SPACE_RE.sub(" ", line).strip()
        line = _GUILLEMET_OPEN_RE.sub("«", line)
        line = _GUILLEMET_CLOSE_RE.sub("»", line)
        line = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)
        if line:
            lines.append(line)
    return "\n".join(lines)


def clean_units(units: Iterable[Unit]) -> list[Unit]:
    """Nettoie et contrôle des unités ; renvoie de nouvelles instances.

    Raises:
        CleaningError: Unité vide, identifiant en double ou invalide, type
            inconnu, parent absent ou placé après l'enfant.
    """
    seen: set[str] = set()
    out: list[Unit] = []
    for unit in units:
        try:
            LegalUnitId.parse(unit.id)
        except InvalidLegalUnitError as exc:
            raise CleaningError(f"identifiant invalide : {unit.id!r}") from exc
        if unit.type not in UNIT_TYPES:
            raise CleaningError(f"{unit.id} : type inconnu {unit.type!r}")
        if unit.id in seen:
            raise CleaningError(f"identifiant en double : {unit.id}")
        if unit.parent is not None and unit.parent not in seen:
            raise CleaningError(f"{unit.id} : parent absent ou placé après : {unit.parent}")
        cleaned = replace(
            unit,
            text=normalize_text(unit.text),
            title=normalize_text(unit.title),
            path=normalize_text(unit.path),
            modified_by=sorted(set(unit.modified_by)),
        )
        if not cleaned.text:
            raise CleaningError(f"unité vide : {unit.id}")
        seen.add(unit.id)
        out.append(cleaned)
    return out
