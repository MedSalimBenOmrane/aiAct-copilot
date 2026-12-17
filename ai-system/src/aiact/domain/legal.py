"""Identifiants canoniques des unités juridiques (AI Act, RGPD).

Le jeu de test est annoté au niveau du paragraphe, et les métriques de
recherche se calculent à deux niveaux : article (principal) et paragraphe
(secondaire). Ce module fournit l'identifiant commun aux deux, sans aucune
dépendance externe.

Forme canonique : ``<ACTE>:<type><numéro>[(<partie>)]``

    AIA:art6        article 6 de l'AI Act
    AIA:art6(1)     article 6, paragraphe 1
    AIA:rec26       considérant 26 (pas de partie)
    AIA:annIII      annexe III
    AIA:annIII(1)   annexe III, point 1
    RGPD:art4(11)   RGPD, article 4, point/paragraphe 11

Les sous-points (a), (b)… ne sont pas représentés : l'annotation la plus fine
est le paragraphe (ou le point d'annexe), conformément au cahier des charges.
"""

import re
from dataclasses import dataclass
from typing import Literal

Level = Literal["article", "paragraph"]

ACTS: dict[str, str] = {
    "AIA": "32024R1689",  # règlement (UE) 2024/1689 sur l'intelligence artificielle
    "RGPD": "32016R0679",  # règlement (UE) 2016/679 (RGPD)
}

_KINDS = ("art", "rec", "ann")
_ROMAN_RE = re.compile(r"^[IVXLC]+$")
_DIGITS_RE = re.compile(r"^[0-9]+$")
_PART_RE = re.compile(r"^[0-9]+[a-z]?$|^[a-z]$")
_UNIT_RE = re.compile(
    r"^(?P<act>[A-Z]+):(?P<kind>art|rec|ann)(?P<number>[0-9]+|[IVXLC]+)"
    r"(?:\((?P<part>[0-9a-z]+)\))?$"
)


class InvalidLegalUnitError(ValueError):
    """Identifiant d'unité juridique mal formé ou incohérent."""


@dataclass(frozen=True, order=True)
class LegalUnitId:
    """Identifiant d'une unité juridique, comparable et hachable.

    Attributes:
        act: Code de l'acte (clé de `ACTS`, ex. "AIA", "RGPD").
        kind: "art" (article), "rec" (considérant) ou "ann" (annexe).
        number: Numéro de l'article ou du considérant (chiffres), ou numéro
            romain de l'annexe.
        part: Paragraphe de l'article ou point de l'annexe ; toujours None
            pour un considérant.
    """

    act: str
    kind: str
    number: str
    part: str | None = None

    def __post_init__(self) -> None:
        if self.act not in ACTS:
            raise InvalidLegalUnitError(f"acte inconnu : {self.act!r} (attendu {sorted(ACTS)})")
        if self.kind not in _KINDS:
            raise InvalidLegalUnitError(f"type d'unité inconnu : {self.kind!r}")
        if self.kind == "ann":
            if not _ROMAN_RE.match(self.number):
                raise InvalidLegalUnitError(
                    f"annexe en chiffres romains attendue : {self.number!r}"
                )
        elif not _DIGITS_RE.match(self.number):
            raise InvalidLegalUnitError(f"numéro d'{self.kind} invalide : {self.number!r}")
        if self.kind == "rec" and self.part is not None:
            raise InvalidLegalUnitError("un considérant n'a pas de paragraphe")
        if self.part is not None and not _PART_RE.match(self.part):
            raise InvalidLegalUnitError(f"partie invalide : {self.part!r}")

    @classmethod
    def parse(cls, text: str) -> "LegalUnitId":
        """Analyse la forme canonique (cf. docstring du module).

        Raises:
            InvalidLegalUnitError: Si `text` n'est pas une forme canonique valide.
        """
        match = _UNIT_RE.match(text.strip())
        if not match:
            raise InvalidLegalUnitError(f"identifiant d'unité juridique invalide : {text!r}")
        return cls(act=match["act"], kind=match["kind"], number=match["number"], part=match["part"])

    def at_level(self, level: Level) -> "LegalUnitId":
        """Projette l'unité au niveau demandé.

        - "article" : supprime le paragraphe ou le point (art6(1) -> art6,
          annIII(1) -> annIII ; un considérant reste lui-même).
        - "paragraph" : renvoie l'unité telle quelle (niveau d'annotation).
        """
        if level == "paragraph":
            return self
        if level == "article":
            return LegalUnitId(self.act, self.kind, self.number, None)
        raise ValueError(f"niveau inconnu : {level!r} (attendu 'article' ou 'paragraph')")

    @property
    def celex(self) -> str:
        """Numéro CELEX de l'acte (EUR-Lex)."""
        return ACTS[self.act]

    def __str__(self) -> str:
        suffix = f"({self.part})" if self.part is not None else ""
        return f"{self.act}:{self.kind}{self.number}{suffix}"


def project_units(units: list[str] | tuple[str, ...], level: Level) -> list[str]:
    """Projette des identifiants canoniques à un niveau, dédoublonnés, ordre conservé.

    C'est l'équivalent juridique de `to_sources` du dépôt de référence : la
    projection rend comparables des découpages différents (un passage qui
    couvre trois paragraphes de l'article 6 compte une seule fois au niveau
    article).

    Raises:
        InvalidLegalUnitError: Si un identifiant est mal formé.
    """
    seen: set[str] = set()
    out: list[str] = []
    for unit in units:
        projected = str(LegalUnitId.parse(unit).at_level(level))
        if projected not in seen:
            seen.add(projected)
            out.append(projected)
    return out
