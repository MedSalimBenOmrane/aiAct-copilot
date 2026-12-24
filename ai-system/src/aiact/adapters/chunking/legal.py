"""Découpages candidats de la phase 1 (port `Chunker`), sur les unités de `units.jsonl`.

- ``paragraph`` : une unité feuille (paragraphe, point d'article, point
  d'annexe, considérant, article ou annexe sans subdivision) par passage ;
- ``paragraph_header`` : idem, précédé de l'en-tête « acte › chapitre › article, titre » ;
- ``article`` : une unité de premier niveau (article, annexe, considérant) entière ;
- ``fixed`` : fenêtres de `size` tokens (384), chevauchement 1/8, sur le texte
  continu de l'acte (repris de ``FixedSizeChunker`` du dépôt de référence, en
  temps linéaire : tokens comptés mot par mot puis cumulés).

Pour les deux premiers, une unité plus longue que `size` est coupée aux
points (fins de phrase), puis aux mots si une phrase dépasse seule : chaque
morceau garde l'identifiant de l'unité. Chaque passage renseigne `units`
(niveau paragraphe), ce qui rend les métriques comparables entre découpages.
Les tokens sont comptés avec le compteur commun du projet (tiktoken).
"""

import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from aiact.domain.models import Chunk, LegalUnit

CountTokens = Callable[[str], int]

ACT_LABELS = {
    "AIA": "Règlement (UE) 2024/1689 (AI Act)",
    "RGPD": "Règlement (UE) 2016/679 (RGPD)",
}
TOP_LEVEL = frozenset({"article", "annexe", "considerant"})
_SENTENCE_END = re.compile(r"(?<=\.)\s+")


def load_corpus(path: Path) -> dict[str, list[LegalUnit]]:
    """Unités de `units.jsonl` par acte, dans l'ordre du fichier (ordre du texte)."""
    corpus: dict[str, list[LegalUnit]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            corpus.setdefault(raw["act"], []).append(
                LegalUnit(
                    id=raw["id"],
                    text=raw["text"],
                    heading=raw.get("title") or "",
                    kind=raw["type"],
                    parent=raw.get("parent"),
                    path=raw.get("path") or "",
                )
            )
    return corpus


def leaves(units: list[LegalUnit]) -> list[LegalUnit]:
    """Unités sans subdivision, dans l'ordre du texte."""
    parents = {u.parent for u in units if u.parent}
    return [u for u in units if u.id not in parents]


def header(source: str, unit: LegalUnit) -> str:
    """« acte › chapitre › … › article, titre » : le titre remplace le libellé court."""
    parts = [p.strip() for p in unit.path.split("›") if p.strip()]
    title = unit.heading
    replaced = False
    out = []
    for part in parts:
        if title and not replaced and title.startswith(part):
            out.append(title)
            replaced = True
        else:
            out.append(part)
    if title and not replaced:
        out.append(title)
    return " › ".join([ACT_LABELS.get(source, source), *out])


def _split(text: str, budget: int, count: CountTokens) -> list[str]:
    """Morceaux de `text` d'au plus `budget` tokens : aux fins de phrase, puis aux mots."""
    if count(text) <= budget:
        return [text]
    pieces: list[str] = []
    current: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        candidate = " ".join([*current, sentence])
        if current and count(candidate) > budget:
            pieces.append(" ".join(current))
            current = []
        if count(sentence) > budget:
            if current:
                pieces.append(" ".join(current))
                current = []
            pieces.extend(_split_words(sentence, budget, count))
        else:
            current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _split_words(text: str, budget: int, count: CountTokens) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    for word in text.split():
        if current and count(" ".join([*current, word])) > budget:
            pieces.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


class ParagraphChunker:
    """Paragraphe juridique (avec ou sans en-tête), coupé aux points au-delà du budget."""

    def __init__(self, count: CountTokens, max_tokens: int = 512, header: bool = False) -> None:
        self.count = count
        self.max_tokens = max_tokens
        self.header = header

    def chunk(self, source: str, units: list[LegalUnit]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for unit in leaves(units):
            prefix = f"{header(source, unit)}\n" if self.header else ""
            budget = self.max_tokens - self.count(prefix) if prefix else self.max_tokens
            pieces = _split(unit.text, budget, self.count)
            for i, piece in enumerate(pieces):
                text = prefix + piece
                chunks.append(
                    Chunk(
                        id=unit.id if len(pieces) == 1 else f"{unit.id}#{i}",
                        text=text,
                        source=source,
                        n_tokens=self.count(text),
                        units=(unit.id,),
                        metadata={"piece": i, "pieces": len(pieces)},
                    )
                )
        return chunks


class ArticleChunker:
    """Article, annexe ou considérant entier ; `units` liste ses subdivisions."""

    def __init__(self, count: CountTokens) -> None:
        self.count = count

    def chunk(self, source: str, units: list[LegalUnit]) -> list[Chunk]:
        children: dict[str, list[str]] = {}
        for u in units:
            if u.parent:
                children.setdefault(u.parent, []).append(u.id)
        return [
            Chunk(
                id=u.id,
                text=u.text,
                source=source,
                n_tokens=self.count(u.text),
                units=tuple(children.get(u.id, [u.id])),
            )
            for u in units
            if u.kind in TOP_LEVEL and u.parent is None
        ]


class FixedWindowChunker:
    """Fenêtres fixes de `size` tokens, chevauchement `overlap`, sur le texte continu de l'acte."""

    def __init__(self, count: CountTokens, size: int = 512, overlap: int = 64) -> None:
        if size <= 0 or not 0 <= overlap < size:
            raise ValueError("size > 0 et 0 <= overlap < size")
        self.count = count
        self.size = size
        self.overlap = overlap

    def _words(self, units: list[LegalUnit]) -> Iterator[tuple[str, str, int]]:
        first = True
        for unit in leaves(units):
            for word in unit.text.split():
                yield word, unit.id, self.count(word if first else f" {word}")
                first = False

    def chunk(self, source: str, units: list[LegalUnit]) -> list[Chunk]:
        words = list(self._words(units))
        chunks: list[Chunk] = []
        start = 0
        while start < len(words):
            end, used = start, 0
            while end < len(words) and (end == start or used + words[end][2] <= self.size):
                used += words[end][2]
                end += 1
            text = " ".join(w for w, _, _ in words[start:end])
            # Les comptes par mot ne s'additionnent pas exactement : on retire des mots si besoin.
            while end - start > 1 and self.count(text) > self.size:
                end -= 1
                text = " ".join(w for w, _, _ in words[start:end])
            ids = list(dict.fromkeys(u for _, u, _ in words[start:end]))
            chunks.append(
                Chunk(
                    id=f"{source}#w{len(chunks)}",
                    text=text,
                    source=source,
                    n_tokens=self.count(text),
                    units=tuple(ids),
                )
            )
            if end >= len(words):
                break
            back, kept = end, 0
            while back > start + 1 and kept + words[back - 1][2] <= self.overlap:
                back -= 1
                kept += words[back][2]
            start = back
        return chunks


CHUNKERS = ("paragraph", "paragraph_header", "article", "fixed")
# Taille retenue (ticket T-12) : la plus grande parmi 448 / 384 / 320 tokens qui laisse
# au plus 1 % de passages tronqués pour e5 (512 tokens XLM-R) ; choisie sur les
# troncatures seulement : 448 -> 4,8 % de fenêtres tronquées, 384 -> 0 %.
CHUNK_TOKENS = 384


def make_chunker(
    name: str, count: CountTokens, size: int = CHUNK_TOKENS
) -> ParagraphChunker | ArticleChunker | FixedWindowChunker:
    """`size` : seuil de coupe des paragraphes et taille de la fenêtre (chevauchement 1/8)."""
    if name == "paragraph":
        return ParagraphChunker(count, max_tokens=size)
    if name == "paragraph_header":
        return ParagraphChunker(count, max_tokens=size, header=True)
    if name == "article":
        return ArticleChunker(count)
    if name == "fixed":
        return FixedWindowChunker(count, size=size, overlap=size // 8)
    raise ValueError(f"découpage inconnu : {name!r} ({list(CHUNKERS)})")
