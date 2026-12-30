"""Article, paragraphe ou annexe cité dans la question, repéré par le code (jamais par le LLM).

Le règlement doit être nommé (AI Act, RGPD…) ; sinon aucune lecture directe. Une disposition
qui n'existe pas donne un avis écrit par le code, et la recherche normale continue.
"""

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from aiact.domain.models import Chunk

_ACT_RE = {
    "AIA": re.compile(
        r"\bai\s*act\b|\baia\b|règlement (?:européen )?sur l['’](?:ia|intelligence artificielle)"
        r"|\b2024/1689\b|artificial intelligence act|\bloi (?:européenne )?sur l['’]ia\b",
        re.I,
    ),
    "RGPD": re.compile(
        r"\brgpd\b|\bgdpr\b|\b2016/679\b|règlement général sur la protection des données"
        r"|general data protection regulation",
        re.I,
    ),
}
_PROVISION = re.compile(
    r"\b(?:articles?|art\.)\s*(?P<art>\d+)\s*(?P<bis>bis\b|[a-z]\b)?(?:\s*\((?P<p1>\d+)\))?"
    r"(?:\s*,?\s*(?:paragraphe|paragraph|§)\s*(?P<p2>\d+))?"
    r"|\b(?:annexe|annex)\s+(?P<annex>[IVXL]+)\b",
    re.I,
)
ACT_LABEL = {"AIA": "l'AI Act", "RGPD": "le RGPD"}


@dataclass(frozen=True)
class CitedProvision:
    act: str
    article: str | None  # "6", "4a" ; None pour une annexe
    paragraph: str | None = None
    annex: str | None = None

    @property
    def unit(self) -> str:
        if self.annex:
            return f"{self.act}:ann{self.annex}"
        base = f"{self.act}:art{self.article}"
        return f"{base}({self.paragraph})" if self.paragraph else base


def _act_for(question: str, end: int) -> str | None:
    after = question[end : end + 45]
    near = {a: m.start() for a, rx in _ACT_RE.items() if (m := rx.search(after))}
    if near:
        return min(near, key=near.__getitem__)  # le règlement nommé juste après l'article
    named = [a for a, rx in _ACT_RE.items() if rx.search(question)]
    return named[0] if len(named) == 1 else None


def find_cited(question: str) -> list[CitedProvision]:
    out: list[CitedProvision] = []
    for m in _PROVISION.finditer(question):
        act = _act_for(question, m.end())
        if act is None:
            continue
        if m.group("annex"):
            cited = CitedProvision(act, None, annex=m.group("annex").upper())
        else:
            suffix = (m.group("bis") or "").lower()
            letter = "a" if suffix == "bis" else suffix
            cited = CitedProvision(act, m.group("art") + letter, m.group("p1") or m.group("p2"))
        if cited not in out:
            out.append(cited)
    return out


def _covers(unit: str, target: str) -> bool:
    return unit == target or unit.startswith(target + "(")


def resolve_cited(cited: CitedProvision, units: Collection[str]) -> tuple[str | None, str | None]:
    """(unité à lire, avis) : unité None si la disposition n'existe pas ; avis None sinon."""
    label = ACT_LABEL[cited.act]
    if cited.annex:
        target = cited.unit
        if any(_covers(u, target) for u in units):
            return target, None
        return None, f"L'annexe {cited.annex} n'existe pas dans {label}."
    article = f"{cited.act}:art{cited.article}"
    if not any(_covers(u, article) for u in units):
        return None, f"L'article {cited.article} n'existe pas dans {label}."
    if cited.paragraph and not any(_covers(u, cited.unit) for u in units):
        where = f"de l'article {cited.article}"
        notice = f"Le paragraphe {cited.paragraph} {where} n'existe pas dans {label}."
        return article, notice
    return cited.unit, None


def passages_for(unit: str, chunks: Sequence[Chunk], *, budget: int) -> list[str]:
    """Passages qui couvrent l'unité, dans l'ordre du texte, entiers et dans le budget."""
    out, used = [], 0
    for c in chunks:
        if any(_covers(u, unit) for u in c.units):
            if used + c.n_tokens > budget:
                continue
            out.append(c.id)
            used += c.n_tokens
    return out
