"""Découpages de la phase 1 : paragraphe, paragraphe + en-tête, article, fenêtre fixe."""

import itertools
import json
from pathlib import Path

import pytest

from aiact.adapters.chunking.legal import (
    ArticleChunker,
    FixedWindowChunker,
    ParagraphChunker,
    load_corpus,
    make_chunker,
)
from aiact.domain.models import LegalUnit


def words(text: str) -> int:
    return len(text.split())


def U(id_: str, kind: str, text: str, parent=None, path="", heading="") -> LegalUnit:
    return LegalUnit(id=id_, text=text, heading=heading, kind=kind, parent=parent, path=path)


LONG = " ".join(f"Phrase numéro {i} du paragraphe très long." for i in range(30))  # 210 mots

ACT = [
    U("AIA:rec1", "considerant", "Le considérant un.", path="Considérants",
      heading="Considérant 1"),
    U("AIA:art1", "article", "1. Objet un.\n2. Objet deux.", path="Chapitre I",
      heading="Article premier — Objet"),
    U("AIA:art1(1)", "paragraphe", "1. Objet un.", "AIA:art1", "Chapitre I › Article premier",
      "Article premier — Objet"),
    U("AIA:art1(2)", "paragraphe", "2. Objet deux.", "AIA:art1", "Chapitre I › Article premier",
      "Article premier — Objet"),
    U("AIA:art2", "article", "Article sans paragraphe numéroté.", path="Chapitre I",
      heading="Article 2 — Champ"),
    U("AIA:art3", "article", LONG, path="Chapitre I", heading="Article 3 — Long"),
    U("AIA:art3(1)", "paragraphe", LONG, "AIA:art3", "Chapitre I › Article 3", "Article 3 — Long"),
    U("AIA:annI", "annexe", "1. Point un.", path="Annexes", heading="Annexe I — Liste"),
    U("AIA:annI(1)", "point_annexe", "1. Point un.", "AIA:annI", "Annexes › Annexe I",
      "Annexe I — Liste"),
]  # fmt: skip


class TestParagraph:
    def test_one_chunk_per_leaf(self) -> None:
        chunks = ParagraphChunker(words, max_tokens=512).chunk("AIA", ACT)
        assert [c.units for c in chunks] == [
            ("AIA:rec1",), ("AIA:art1(1)",), ("AIA:art1(2)",), ("AIA:art2",),
            ("AIA:art3(1)",), ("AIA:annI(1)",),
        ]  # fmt: skip
        assert chunks[1].text == "1. Objet un." and chunks[1].source == "AIA"
        assert chunks[1].n_tokens == 3

    def test_long_paragraph_is_cut_at_full_stops_keeping_its_id(self) -> None:
        chunks = ParagraphChunker(words, max_tokens=50).chunk("AIA", ACT)
        pieces = [c for c in chunks if c.units == ("AIA:art3(1)",)]
        assert len(pieces) == 5  # 30 phrases de 7 mots, 7 phrases (49 mots) par morceau
        assert all(c.n_tokens <= 50 for c in pieces)
        assert all(c.text.endswith(".") for c in pieces)
        assert " ".join(c.text for c in pieces) == LONG
        assert len({c.id for c in chunks}) == len(chunks)

    def test_sentence_longer_than_budget_falls_back_to_words(self) -> None:
        unit = U("AIA:art9", "article", "mot " * 30, path="Chapitre I", heading="Article 9")
        chunks = ParagraphChunker(words, max_tokens=8).chunk("AIA", [unit])
        assert all(c.n_tokens <= 8 for c in chunks) and len(chunks) == 4

    def test_header(self) -> None:
        chunks = ParagraphChunker(words, max_tokens=512, header=True).chunk("AIA", ACT)
        by_unit = {c.units[0]: c for c in chunks}
        head = "Règlement (UE) 2024/1689 (AI Act) › Chapitre I › Article premier — Objet"
        assert by_unit["AIA:art1(1)"].text == f"{head}\n1. Objet un."
        assert by_unit["AIA:rec1"].text.startswith(
            "Règlement (UE) 2024/1689 (AI Act) › Considérants › Considérant 1\n"
        )
        assert by_unit["AIA:annI(1)"].text.startswith(
            "Règlement (UE) 2024/1689 (AI Act) › Annexes › Annexe I — Liste\n"
        )

    def test_header_counts_in_the_budget(self) -> None:
        chunks = ParagraphChunker(words, max_tokens=50, header=True).chunk("AIA", ACT)
        pieces = [c for c in chunks if c.units == ("AIA:art3(1)",)]
        assert all(c.n_tokens <= 50 for c in pieces)
        assert all(c.text.startswith("Règlement (UE) 2024/1689 (AI Act) ›") for c in pieces)


class TestArticle:
    def test_one_chunk_per_top_level_unit_with_its_paragraphs(self) -> None:
        chunks = ArticleChunker(words).chunk("AIA", ACT)
        assert [c.id for c in chunks] == [
            "AIA:rec1",
            "AIA:art1",
            "AIA:art2",
            "AIA:art3",
            "AIA:annI",
        ]
        assert chunks[1].units == ("AIA:art1(1)", "AIA:art1(2)")
        assert chunks[2].units == ("AIA:art2",)
        assert chunks[1].text == "1. Objet un.\n2. Objet deux."


class TestFixedWindow:
    def test_windows_respect_size_and_overlap(self) -> None:
        chunks = FixedWindowChunker(words, size=40, overlap=8).chunk("AIA", ACT)
        assert all(c.n_tokens <= 40 for c in chunks)
        for a, b in itertools.pairwise(chunks):
            assert b.text.split()[:8] == a.text.split()[-8:]

    def test_every_leaf_is_covered_and_units_follow_the_words(self) -> None:
        chunks = FixedWindowChunker(words, size=40, overlap=8).chunk("AIA", ACT)
        covered = {u for c in chunks for u in c.units}
        leaves = {
            "AIA:rec1",
            "AIA:art1(1)",
            "AIA:art1(2)",
            "AIA:art2",
            "AIA:art3(1)",
            "AIA:annI(1)",
        }
        assert covered == leaves
        assert chunks[0].units[:3] == ("AIA:rec1", "AIA:art1(1)", "AIA:art1(2)")

    def test_overlap_must_be_smaller_than_size(self) -> None:
        with pytest.raises(ValueError):
            FixedWindowChunker(words, size=10, overlap=10)


def test_factory_names_and_size() -> None:
    names = ("paragraph", "paragraph_header", "article", "fixed")
    assert [type(make_chunker(n, words, size=384)).__name__ for n in names] == [
        "ParagraphChunker", "ParagraphChunker", "ArticleChunker", "FixedWindowChunker",
    ]  # fmt: skip
    fixed = make_chunker("fixed", words, size=384)
    assert (fixed.size, fixed.overlap) == (384, 48)  # chevauchement 1/8
    assert make_chunker("paragraph_header", words, size=384).max_tokens == 384
    with pytest.raises(ValueError):
        make_chunker("inconnu", words, size=384)


def test_load_corpus(tmp_path: Path) -> None:
    rows = [
        {"id": "AIA:art1", "act": "AIA", "type": "article", "parent": None, "path": "Chapitre I",
         "title": "Article premier — Objet", "text": "1. a"},
        {"id": "AIA:art1(1)", "act": "AIA", "type": "paragraphe", "parent": "AIA:art1",
         "path": "Chapitre I › Article premier", "title": "Article premier — Objet",
         "text": "1. a"},
        {"id": "RGPD:art1", "act": "RGPD", "type": "article", "parent": None, "path": "Chapitre I",
         "title": "Article premier", "text": "b"},
    ]  # fmt: skip
    path = tmp_path / "units.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    corpus = load_corpus(path)
    assert list(corpus) == ["AIA", "RGPD"]
    assert corpus["AIA"][1] == LegalUnit(
        id="AIA:art1(1)", text="1. a", heading="Article premier — Objet", kind="paragraphe",
        parent="AIA:art1", path="Chapitre I › Article premier",
    )  # fmt: skip


def test_fixed_window_never_exceeds_size_with_a_non_additive_counter() -> None:
    def chars(text: str) -> int:  # le texte entier compte plus que la somme de ses mots
        return len(text) + len(text) // 20

    chunks = FixedWindowChunker(chars, size=60, overlap=10).chunk("AIA", ACT)
    assert all(c.n_tokens <= 60 for c in chunks)
