"""Analyse du HTML EUR-Lex en unités juridiques (chantier A).

Deux formes de documents :

- version consolidée (``0AAAARNNNN-AAAAMMJJ``) : chapitres, sections,
  articles, paragraphes, points, annexes et points d'annexe ;
- texte d'origine du JO (``3AAAARNNNN``) : seule source des considérants.

Les marqueurs de consolidation (``▼M1``, ``▼B``, ``►C1 … ◄``) sont retirés du
texte ; le CELEX de l'acte modificatif est gardé dans ``modified_by``. Un
marqueur de bloc (``▼M1``) vaut jusqu'au marqueur suivant (``▼B`` = texte
d'origine) ; une unité est marquée si l'un de ces blocs la touche (insertion,
remplacement ou suppression à l'intérieur).

Le texte sort ici avec ses espaces typographiques ; ``clean`` normalise.
"""

import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from aiact.domain.legal import LegalUnitId, normalize_number
from aiact.ingestion.download import parse_html

UNIT_TYPES = ("article", "paragraphe", "point", "considerant", "annexe", "point_annexe")
PATH_SEP = " › "

_BLOCK_TAGS = frozenset(
    {"p", "div", "table", "tbody", "thead", "tr", "ul", "ol", "li", "h1", "h2", "h3", "h4"}
)
_CELL_TAGS = frozenset({"td", "th"})
_ASCII_SPACES_RE = re.compile(r"[ \t\r\n\f]+")
_EMPTY_PARENS_RE = re.compile(r"\s*\(\s*\)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r" +([;,.])")
_PARAGRAPH_LABEL_RE = re.compile(r"^(?P<num>\d+(?: [a-z]+)?)\s*[.)]$")
_POINT_LABEL_RE = re.compile(r"^(?P<num>\d+(?: [a-z]+)?)\)$")
_LETTER_LABEL_RE = re.compile(r"^(?P<letter>[a-z])\)$")
_ANNEX_NUMBER_LABEL_RE = re.compile(r"^(?P<num>\d+)\.$")
_ANNEX_NUMBER_TEXT_RE = re.compile(r"^(?P<num>\d+)\.\s")
_SECTION_RE = re.compile(r"^Section\s+(?P<key>[A-Z0-9]+)\b")
_ARTICLE_ID_RE = re.compile(r"^art_(?P<num>\d+[a-z]?)$")
_ANNEX_ID_RE = re.compile(r"^anx_(?P<num>[IVXLC]+)$")
_RECITAL_ID_RE = re.compile(r"^rct_(?P<num>\d+)$")
_ARTICLE_LABEL_RE = re.compile(r"^Article\s+(?P<num>.+)$")
_RECITAL_LABEL_RE = re.compile(r"^\((?P<num>\d+)\)$")


class ParseError(ValueError):
    """Structure EUR-Lex inattendue : on s'arrête plutôt que d'inventer."""


@dataclass
class Unit:
    """Unité juridique extraite (avant nettoyage et ``corpus_version``)."""

    id: str
    act: str
    type: str
    parent: str | None
    path: str
    title: str
    text: str
    modified_by: list[str] = field(default_factory=list)
    anchor: str = ""  # ancre HTML EUR-Lex (art_5, anx_III, rct_1) pour l'URL


# --------------------------------------------------------------------------- texte


def _classes(element: Any) -> set[str]:
    return set((element.get("class") or "").split())


def _is_marker_anchor(element: Any) -> bool:
    if element.tag != "a":
        return False
    text = element.text_content().strip()
    return text.startswith(("►", "▼"))


def _is_skipped(element: Any) -> bool:
    """Éléments jamais rendus : marqueurs de consolidation, renvois de notes."""
    if not isinstance(element.tag, str):
        return True  # commentaires, instructions de traitement
    if "modref" in _classes(element) or _is_marker_anchor(element):
        return True
    if element.tag == "a" and (element.get("href") or "").startswith("#"):
        return True  # renvoi vers une note de bas de page
    return element.tag == "span" and element.text_content().strip() == "◄"


def _walk(element: Any, out: list[str]) -> None:
    """Rend un élément en texte : un saut de ligne par bloc, `` | `` entre cellules."""
    if _is_skipped(element):
        if element.tail:
            out.append(element.tail)
        return
    label_element = _label_element(element)
    if label_element is not None:
        # « 1. » / « a) » sur la même ligne que le début du texte
        out.append("\n")
        inner: list[str] = []
        for child in element:
            if child is not label_element:
                _walk(child, inner)
            elif child.tail:
                inner.append(child.tail)
        out.append(_inline(label_element) + " " + _finish("".join(inner)).lstrip())
        out.append("\n")
    elif element.tag == "tr":
        cells = [_inline(c) for c in element if c.tag in _CELL_TAGS]
        out.append("\n" + " | ".join(c for c in cells if c) + "\n")
    else:
        block = element.tag in _BLOCK_TAGS
        if block:
            out.append("\n")
        if element.text:
            out.append(element.text)
        for child in element:
            _walk(child, out)
        if block:
            out.append("\n")
    if element.tail:
        out.append(element.tail)


def _label_element(element: Any) -> Any | None:
    """Libellé d'un paragraphe (``span.no-parag``) ou d'une ligne de liste."""
    classes = _classes(element)
    if "grid-container" in classes and "grid-list" in classes and len(element) >= 2:
        return element[0]
    if element.tag == "div" and classes == {"norm"} and len(element):
        first = element[0]
        if first.tag == "span" and "no-parag" in _classes(first):
            return first
    return None


def _finish(raw: str) -> str:
    lines = []
    for line in raw.split("\n"):
        line = _ASCII_SPACES_RE.sub(" ", line).strip()
        line = _EMPTY_PARENS_RE.sub("", line)
        line = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)
        if line:
            lines.append(line)
    return "\n".join(lines)


def render(elements: Iterable[Any]) -> str:
    """Texte d'une suite d'éléments, sans marqueurs ni renvois de notes."""
    out: list[str] = []
    for element in elements:
        _walk(element, out)
        out.append("\n")
    return _finish("".join(out))


def _inline(element: Any) -> str:
    return " ".join(render([element]).split())


# ------------------------------------------------------------ marqueurs (modified_by)


class _Markers:
    """Position de chaque élément et marqueurs de consolidation, dans l'ordre du document."""

    def __init__(self, root: Any) -> None:
        self.index: dict[Any, int] = {}
        self.block_pos: list[int] = []
        self.block_celex: list[str | None] = []
        self.inline: list[tuple[int, str]] = []
        for i, element in enumerate(root.iter()):
            self.index[element] = i
            if not isinstance(element.tag, str):
                continue
            if "modref" in _classes(element):
                anchor = element.find(".//a")
                text = element.text_content().strip()
                if anchor is None:
                    raise ParseError(f"marqueur de consolidation sans lien : {text!r}")
                celex = None if text.startswith("▼B") else _celex(anchor)
                self.block_pos.append(i)
                self.block_celex.append(celex)
            elif _is_marker_anchor(element) and element.text_content().strip().startswith("►"):
                self.inline.append((i, _celex(element)))

    def _last_index(self, element: Any) -> int:
        last = element
        for last in element.iter():  # noqa: B007 - dernier descendant
            pass
        return self.index[last]

    def modified_by(self, elements: list[Any]) -> list[str]:
        if not elements:
            return []
        start = self.index[elements[0]]
        end = max(self._last_index(e) for e in elements)
        found: set[str] = set()
        k = bisect_right(self.block_pos, start) - 1
        if k >= 0 and self.block_celex[k]:
            found.add(self.block_celex[k])  # type: ignore[arg-type]
        lo = bisect_right(self.block_pos, start)
        hi = bisect_right(self.block_pos, end)
        found.update(c for c in self.block_celex[lo:hi] if c)
        found.update(c for pos, c in self.inline if start <= pos <= end)
        return sorted(found)


def _celex(anchor: Any) -> str:
    title = (anchor.get("title") or "").split(":")[0].strip()
    if not title:
        raise ParseError("marqueur de consolidation sans CELEX")
    return title


# ----------------------------------------------------------------------- articles


def _division_label(division: Any) -> str:
    for child in division:
        if "title-division-1" in _classes(child):
            first, _, rest = _inline(child).partition(" ")
            return _join_words(first.capitalize(), rest)
    raise ParseError(f"division sans titre : {division.get('id')}")


def _join_words(*words: str) -> str:
    return " ".join(w for w in words if w)


def _article_path(article: Any) -> str:
    labels = []
    for ancestor in article.iterancestors():
        if (ancestor.get("id") or "").startswith("cpt_"):
            labels.append(_division_label(ancestor))
    return PATH_SEP.join(reversed(labels))


def _join(*parts: str) -> str:
    return PATH_SEP.join(p for p in parts if p)


@dataclass
class _Group:
    part: str
    type: str
    elements: list[Any]


def _article_children(article: Any) -> tuple[str, str, list[Any]]:
    label = title = ""
    body: list[Any] = []
    for child in article:
        if not isinstance(child.tag, str):
            continue
        classes = _classes(child)
        if "title-article-norm" in classes:
            label = _inline(child)
        elif "eli-title" in classes:
            title = _inline(child)
        else:
            body.append(child)
    if not label:
        raise ParseError(f"article sans intitulé : {article.get('id')}")
    return label, title, body


def _paragraph_label(element: Any) -> str | None:
    if element.tag != "div" or _classes(element) != {"norm"}:
        return None
    span = element.find("span")
    if span is None or "no-parag" not in _classes(span):
        return None
    return " ".join(span.text_content().split())


def _grid_label(element: Any) -> str | None:
    classes = _classes(element)
    if "grid-container" in classes and "grid-list" in classes and len(element):
        return _inline(element[0])
    return None


def _article_groups(article_id: str, body: list[Any]) -> list[_Group]:
    """Paragraphes numérotés ; à défaut, points numérotés (définitions)."""
    groups: list[_Group] = []
    has_paragraphs = any(_paragraph_label(e) for e in body)
    current: _Group | None = None
    for element in body:
        if "modref" in _classes(element):
            continue  # un marqueur de bloc vaut pour ce qui SUIT (cf. _Markers)
        if has_paragraphs:
            label = _paragraph_label(element)
            match = _PARAGRAPH_LABEL_RE.match(label) if label else None
            if match:
                current = _Group(normalize_number(match["num"]), "paragraphe", [element])
                groups.append(current)
                continue
        else:
            label = _grid_label(element)
            match = None
            if label:
                match = _POINT_LABEL_RE.match(label) or _LETTER_LABEL_RE.match(label)
            if match:
                num = match.groupdict().get("num")
                part = normalize_number(num) if num else match["letter"]
                current = _Group(part, "point", [element])
                groups.append(current)
                continue
        if current is not None:
            current.elements.append(element)
    parts = [g.part for g in groups]
    if len(parts) != len(set(parts)):
        raise ParseError(f"{article_id} : numéros en double {parts}")
    return groups


def _parse_article(article: Any, act: str, markers: _Markers) -> list[Unit]:
    match = _ARTICLE_ID_RE.match(article.get("id"))
    if not match:
        raise ParseError(f"identifiant d'article inattendu : {article.get('id')}")
    number = match["num"]
    label, subtitle, body = _article_children(article)
    label_match = _ARTICLE_LABEL_RE.match(label)
    if not label_match or normalize_number(label_match["num"]) != number:
        raise ParseError(f"{article.get('id')} : intitulé incohérent {label!r}")
    unit_id = str(LegalUnitId(act, "art", number))
    title = f"{label} — {subtitle}" if subtitle else label
    path = _article_path(article)
    anchor = article.get("id")
    units = [
        Unit(
            id=unit_id,
            act=act,
            type="article",
            parent=None,
            path=path,
            title=title,
            text=render(body),
            modified_by=markers.modified_by(list(article)),
            anchor=anchor,
        )
    ]
    for group in _article_groups(anchor, body):
        units.append(
            Unit(
                id=str(LegalUnitId(act, "art", number, group.part)),
                act=act,
                type=group.type,
                parent=unit_id,
                path=_join(path, label),
                title=title,
                text=render(group.elements),
                modified_by=markers.modified_by(group.elements),
                anchor=anchor,
            )
        )
    return units


# ------------------------------------------------------------------------ annexes


def _annex_groups(annex_id: str, body: list[Any]) -> list[tuple[str | None, str, list[Any]]]:
    """Points d'annexe : (clé de section, numéro, éléments)."""
    groups: list[tuple[str | None, str, list[Any]]] = []
    section: str | None = None
    current: list[Any] | None = None
    current_is_letter = False
    sections: dict[str | None, str] = {}

    def start(number: str, element: Any, letter: bool = False) -> None:
        nonlocal current, current_is_letter
        current = [element]
        current_is_letter = letter
        groups.append((section, number, current))

    for element in body:
        classes = _classes(element)
        if "modref" in classes:
            continue  # un marqueur de bloc vaut pour ce qui SUIT (cf. _Markers)
        text = _inline(element)
        if "title-gr-seq-level-1" in classes:
            section_match = _SECTION_RE.match(text)
            number_match = _ANNEX_NUMBER_TEXT_RE.match(text)
            if section_match:
                section = section_match["key"]
                sections[section] = text
                current = None
                continue
            if number_match:
                start(number_match["num"], element)
                continue
        label = _grid_label(element)
        if label is not None:
            number_match = _ANNEX_NUMBER_LABEL_RE.match(label)
            if number_match:
                start(number_match["num"], element)
                continue
            if _LETTER_LABEL_RE.match(label) and (current is None or current_is_letter):
                start(label[0], element, letter=True)
                continue
        elif element.tag == "div" and not classes:
            number_match = _ANNEX_NUMBER_TEXT_RE.match(text)
            if number_match:
                start(number_match["num"], element)
                continue
        if current is not None:
            current.append(element)

    # Numérotation reprise à chaque section : on préfixe par la section.
    keys = [number for _, number, _ in groups]
    prefixed = len(keys) != len(set(keys))
    out = []
    for sec, number, elements in groups:
        part = f"{sec}.{number}" if prefixed and sec else number
        out.append((sections.get(sec) if sec else None, part, elements))
    parts = [p for _, p, _ in out]
    if len(parts) != len(set(parts)):
        raise ParseError(f"{annex_id} : points en double {parts}")
    return out


def _parse_annex(annex: Any, act: str, markers: _Markers) -> list[Unit]:
    anchor = annex.get("id")
    match = _ANNEX_ID_RE.match(anchor)
    if not match:
        raise ParseError(f"identifiant d'annexe inattendu : {anchor}")
    number = match["num"]
    titles: list[str] = []
    body: list[Any] = []
    for child in annex:
        if not isinstance(child.tag, str) or child.tag == "hr":
            continue
        classes = _classes(child)
        if classes & {"title-annex-1", "title-annex-2"} and len(titles) < 2 and not body:
            titles.append(_inline(child))
        elif render([child]) or "modref" in classes:
            body.append(child)
    if not titles or titles[0].upper() != f"ANNEXE {number}":
        raise ParseError(f"{anchor} : intitulé incohérent {titles!r}")
    label = f"Annexe {number}"
    title = _join(label, *titles[1:]).replace(PATH_SEP, " — ")
    unit_id = str(LegalUnitId(act, "ann", number))
    units = [
        Unit(
            id=unit_id,
            act=act,
            type="annexe",
            parent=None,
            path="Annexes",
            title=title,
            text=render(body),
            modified_by=markers.modified_by(list(annex)),
            anchor=anchor,
        )
    ]
    for section_title, part, elements in _annex_groups(anchor, body):
        units.append(
            Unit(
                id=str(LegalUnitId(act, "ann", number, part)),
                act=act,
                type="point_annexe",
                parent=unit_id,
                path=_join("Annexes", label, section_title or ""),
                title=title,
                text=render(elements),
                modified_by=markers.modified_by(elements),
                anchor=anchor,
            )
        )
    return units


# ---------------------------------------------------------------------- documents


def _articles(root: Any) -> Iterator[Any]:
    for element in root.iter("div"):
        if _ARTICLE_ID_RE.match(element.get("id") or ""):
            yield element


def _annexes(root: Any) -> Iterator[Any]:
    for element in root.iter("div"):
        if _ANNEX_ID_RE.match(element.get("id") or ""):
            yield element


def parse_consolidated(data: bytes, *, act: str) -> list[Unit]:
    """Articles (avec paragraphes ou points) et annexes (avec points), dans l'ordre."""
    root = parse_html(data)
    markers = _Markers(root)
    units: list[Unit] = []
    for article in _articles(root):
        units.extend(_parse_article(article, act, markers))
    for annex in _annexes(root):
        units.extend(_parse_annex(annex, act, markers))
    return units


def parse_recitals(data: bytes, *, act: str) -> list[Unit]:
    """Considérants du texte d'origine (JO)."""
    root = parse_html(data)
    units: list[Unit] = []
    for element in root.iter("div"):
        anchor = element.get("id") or ""
        match = _RECITAL_ID_RE.match(anchor)
        if not match:
            continue
        cells = element.xpath(".//tr[1]/td")
        if len(cells) != 2:
            raise ParseError(f"{anchor} : tableau à deux colonnes attendu")
        label = _RECITAL_LABEL_RE.match(_inline(cells[0]))
        if not label or label["num"] != match["num"]:
            raise ParseError(f"{anchor} : numéro incohérent {_inline(cells[0])!r}")
        number = match["num"]
        units.append(
            Unit(
                id=str(LegalUnitId(act, "rec", number)),
                act=act,
                type="considerant",
                parent=None,
                path="Considérants",
                title=f"Considérant {number}",
                text=render(list(cells[1])),
                modified_by=[],
                anchor=anchor,
            )
        )
    return units


def toc_counts(data: bytes) -> dict[str, int]:
    """Nombre d'articles, d'annexes et de considérants d'après la structure du document.

    C'est la « table des matières » du document : chaque article, annexe ou
    considérant y a sa subdivision ELI (``art_N``, ``anx_N``, ``rct_N``).
    """
    root = parse_html(data)
    counts = {"article": 0, "annexe": 0, "considerant": 0}
    for element in root.iter("div"):
        anchor = element.get("id") or ""
        if _ARTICLE_ID_RE.match(anchor):
            counts["article"] += 1
        elif _ANNEX_ID_RE.match(anchor):
            counts["annexe"] += 1
        elif _RECITAL_ID_RE.match(anchor):
            counts["considerant"] += 1
    return {k: v for k, v in counts.items() if v}
