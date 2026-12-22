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
    AIA:art4a       article 4 bis (inséré par un acte modificatif)
    AIA:art6(1a)    article 6, paragraphe 1 bis
    AIA:annVIII(A.1) annexe VIII, section A, point 1 (numérotation reprise
                    à chaque section)

Les numéros insérés (bis, ter, quater…) deviennent une lettre : bis -> a,
ter -> b, etc. (`normalize_number`).

Points : ``AIA:art5(1)(f)`` désigne le point f) de l'unité ``AIA:art5(1)``. Le
corpus s'arrête au paragraphe (ou au point d'annexe) ; un point est une
sous-référence découpée dans le texte de son unité (`split_points`). Le jeu de
test cite le point quand la réponse repose sur lui. Au niveau « paragraph »,
un point se projette sur son unité : les métriques de recherche ne changent pas.
Point inséré : « b bis) » -> ``(ba)``.
"""

import re
from collections.abc import Mapping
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
_ARTICLE_NUMBER_RE = re.compile(r"^[0-9]+[a-z]?$")
_PART_RE = re.compile(r"^[0-9]+[a-z]?$|^[a-z]$")
_ANNEX_SECTION_PART_RE = re.compile(r"^[A-Z0-9]+\.[0-9]+[a-z]?$")
_POINT_RE = re.compile(r"^[a-z][a-z]?$")
_UNIT_RE = re.compile(
    r"^(?P<act>[A-Z]+):(?P<kind>art|rec|ann)(?P<number>[0-9]+[a-z]?|[IVXLC]+)"
    r"(?:\((?P<part>[0-9A-Za-z.]+)\))?(?:\((?P<point>[^()]+)\))?$"
)

# Adverbes latins des numéros insérés, dans l'ordre (bis = 2e, ter = 3e...).
_LATIN_SUFFIXES = (
    "bis",
    "ter",
    "quater",
    "quinquies",
    "sexies",
    "septies",
    "octies",
    "novies",
    "decies",
)
_LABEL_RE = re.compile(r"^(?P<digits>[0-9]+)(?:\s+(?P<suffix>[a-z]+))?$")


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
    point: str | None = None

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
        elif self.kind == "rec" and not _DIGITS_RE.match(self.number):
            raise InvalidLegalUnitError(f"numéro de considérant invalide : {self.number!r}")
        elif not _ARTICLE_NUMBER_RE.match(self.number):
            raise InvalidLegalUnitError(f"numéro d'{self.kind} invalide : {self.number!r}")
        if self.kind == "rec" and self.part is not None:
            raise InvalidLegalUnitError("un considérant n'a pas de paragraphe")
        if self.part is not None and not (
            _PART_RE.match(self.part)
            or (self.kind == "ann" and _ANNEX_SECTION_PART_RE.match(self.part))
        ):
            raise InvalidLegalUnitError(f"partie invalide : {self.part!r}")
        if self.point is not None:
            if self.part is None or self.kind == "rec":
                raise InvalidLegalUnitError("un point suppose un paragraphe ou un point d'annexe")
            if not _POINT_RE.match(self.point):
                raise InvalidLegalUnitError(f"point invalide : {self.point!r}")

    @classmethod
    def parse(cls, text: str) -> "LegalUnitId":
        """Analyse la forme canonique (cf. docstring du module).

        Raises:
            InvalidLegalUnitError: Si `text` n'est pas une forme canonique valide.
        """
        match = _UNIT_RE.match(text.strip())
        if not match:
            raise InvalidLegalUnitError(f"identifiant d'unité juridique invalide : {text!r}")
        return cls(
            act=match["act"],
            kind=match["kind"],
            number=match["number"],
            part=match["part"],
            point=match["point"],
        )

    def at_level(self, level: Level) -> "LegalUnitId":
        """Projette l'unité au niveau demandé.

        - "article" : supprime le paragraphe ou le point (art6(1) -> art6,
          annIII(1) -> annIII ; un considérant reste lui-même).
        - "paragraph" : unité du corpus (un point se projette sur son unité).
        """
        if level == "paragraph":
            return self.parent
        if level == "article":
            return LegalUnitId(self.act, self.kind, self.number, None)
        raise ValueError(f"niveau inconnu : {level!r} (attendu 'article' ou 'paragraph')")

    @property
    def parent(self) -> "LegalUnitId":
        """Unité du corpus qui contient ce point (elle-même si ce n'est pas un point)."""
        return LegalUnitId(self.act, self.kind, self.number, self.part)

    @property
    def celex(self) -> str:
        """Numéro CELEX de l'acte (EUR-Lex)."""
        return ACTS[self.act]

    def __str__(self) -> str:
        suffix = f"({self.part})" if self.part is not None else ""
        if self.point is not None:
            suffix += f"({self.point})"
        return f"{self.act}:{self.kind}{self.number}{suffix}"


def normalize_number(label: str) -> str:
    """Convertit un numéro d'article ou de paragraphe en forme canonique.

    ``"4"`` -> ``"4"``, ``"4 bis"`` -> ``"4a"``, ``"75 quinquies"`` -> ``"75d"``,
    ``"premier"`` -> ``"1"`` (« Article premier »).

    Raises:
        InvalidLegalUnitError: Si le libellé n'est pas un numéro reconnu.
    """
    text = " ".join(label.split()).lower()
    if text == "premier":
        return "1"
    match = _LABEL_RE.match(text)
    if not match:
        raise InvalidLegalUnitError(f"numéro invalide : {label!r}")
    suffix = match["suffix"]
    if suffix is None:
        return match["digits"]
    if suffix not in _LATIN_SUFFIXES:
        raise InvalidLegalUnitError(f"suffixe d'insertion inconnu : {suffix!r}")
    return match["digits"] + chr(ord("a") + _LATIN_SUFFIXES.index(suffix))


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


# --------------------------------------------------------------------- points

_MARKER_RE = re.compile(r"^(?P<label>[a-z]{1,4})(?:\s+(?P<suffix>[a-z]+))?\)\s")
_ROMANS = ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii")


def _marker(line: str) -> tuple[str, str | None] | None:
    match = _MARKER_RE.match(line + " ")
    return (match["label"], match["suffix"]) if match else None


def split_points(text: str) -> dict[str, str]:
    """Découpe le texte d'une unité en points a), b), b bis)…, dans l'ordre.

    Un point comprend sa ligne et les sous-points romains i), ii)… qui la
    suivent ; toute autre ligne (alinéa suivant) le termine. « i) » n'est pris
    pour le point i que s'il suit le point h et n'est pas suivi de « ii) »
    (même logique pour v et x). Un paragraphe où une seconde liste recommence
    à « a) » est ambigu : aucun point n'en est tiré (citer le paragraphe).

    Returns:
        Libellé canonique (``"f"``, ``"ba"`` pour « b bis ») -> texte du point.
    """
    lines = text.splitlines()
    points: dict[str, list[str]] = {}
    current: str | None = None
    last_letter: str | None = None
    for k, line in enumerate(lines):
        marker = _marker(line)
        nxt = _marker(lines[k + 1]) if k + 1 < len(lines) else None
        prev = _marker(lines[k - 1]) if k > 0 else None
        expected = "a" if last_letter is None else chr(ord(last_letter) + 1)
        label, suffix = marker if marker else (None, None)
        roman_context = (
            (label == "i" and nxt is not None and nxt[0] == "ii")
            or (label == "v" and prev is not None and prev[0] == "iv")
            or (label == "x" and prev is not None and prev[0] == "ix")
        )
        is_letter = label is not None and len(label) == 1 and suffix is None
        if is_letter and label == expected and not roman_context:
            current = last_letter = label
            points[current] = [line]
            continue
        if label is not None and suffix in _LATIN_SUFFIXES and label == last_letter:
            current = label + chr(ord("a") + _LATIN_SUFFIXES.index(suffix))
            points[current] = [line]
            continue
        if current is not None and label in _ROMANS:
            points[current].append(line)
            continue
        if label == "a" and suffix is None and last_letter is not None:
            return {}  # seconde liste : libellés ambigus
        current = None
    return {label: "\n".join(body) for label, body in points.items()}


def expand_points(texts: Mapping[str, str]) -> dict[str, str]:
    """Ajoute aux unités du corpus leurs points (``AIA:art5(1)(f)`` -> texte du point).

    Seules les unités qui ont un paragraphe ou un point d'annexe sont découpées
    (pas les articles entiers ni les considérants).
    """
    out = dict(texts)
    for unit_id, text in texts.items():
        unit = LegalUnitId.parse(unit_id)
        if unit.part is None or unit.kind == "rec":
            continue
        for label, body in split_points(text).items():
            out[f"{unit_id}({label})"] = body
    return out
