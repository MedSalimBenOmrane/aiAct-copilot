"""Tests de l'analyse du HTML EUR-Lex en unités juridiques (fixtures réduites)."""

from pathlib import Path

import pytest

from aiact.ingestion.parse import (
    ParseError,
    Unit,
    parse_consolidated,
    parse_recitals,
    toc_counts,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "eurlex"
OMNIBUS = "32026R1744"
CORRIGENDUM = "32024R1689R(01)"


@pytest.fixture(scope="module")
def units() -> dict[str, Unit]:
    parsed = parse_consolidated((FIXTURES / "mini_consolidated.html").read_bytes(), act="AIA")
    ids = [u.id for u in parsed]
    assert len(ids) == len(set(ids)), "identifiants en double"
    return {u.id: u for u in parsed}


@pytest.fixture(scope="module")
def recitals() -> dict[str, Unit]:
    parsed = parse_recitals((FIXTURES / "mini_original.html").read_bytes(), act="AIA")
    return {u.id: u for u in parsed}


class TestArticles:
    def test_ids_in_document_order(self, units: dict[str, Unit]) -> None:
        assert list(units)[:8] == [
            "AIA:art1",
            "AIA:art3",
            "AIA:art3(1)",
            "AIA:art3(2)",
            "AIA:art4a",
            "AIA:art4a(1)",
            "AIA:art4a(2)",
            "AIA:art6",
        ]

    def test_article_premier(self, units: dict[str, Unit]) -> None:
        art = units["AIA:art1"]
        assert art.type == "article"
        assert art.title == "Article premier — Objet"
        assert art.text == "Le présent règlement établit des règles."
        assert art.path == "Chapitre I"
        assert art.parent is None
        assert art.modified_by == []

    def test_definitions_are_points(self, units: dict[str, Unit]) -> None:
        point = units["AIA:art3(2)"]
        assert point.type == "point"
        assert point.parent == "AIA:art3"
        assert point.path == "Chapitre I › Article 3"
        assert point.title == "Article 3 — Définitions"
        # les sous-points restent dans le texte du point
        assert point.text.splitlines() == [
            "2) «risque», la combinaison de la probabilité d’un préjudice et de sa sévérité\xa0;",
            "a) sous-point",
        ]

    def test_article_text_contains_everything(self, units: dict[str, Unit]) -> None:
        assert units["AIA:art3"].text.splitlines()[:2] == [
            "Aux fins du présent règlement, on entend par:",
            "1) «système d’IA», un système automatisé;",
        ]

    def test_inserted_article(self, units: dict[str, Unit]) -> None:
        art = units["AIA:art4a"]
        assert art.title == "Article 4 bis — Traitement des biais"
        assert art.modified_by == [OMNIBUS]
        assert units["AIA:art4a(1)"].modified_by == [OMNIBUS]
        assert units["AIA:art4a(2)"].text == "2. Le Comité adopte des recommandations."

    def test_section_path(self, units: dict[str, Unit]) -> None:
        assert units["AIA:art6"].path == "Chapitre III › Section 1"
        assert units["AIA:art6(1)"].path == "Chapitre III › Section 1 › Article 6"

    def test_paragraph_keeps_following_points(self, units: dict[str, Unit]) -> None:
        assert units["AIA:art6(1)"].text.splitlines() == [
            "1. Un système est à haut risque si:",  # renvoi de note retiré
            "a) il est un composant de sécurité;",
        ]
        assert units["AIA:art6(1)"].modified_by == []

    def test_inserted_paragraph_and_deletion(self, units: dict[str, Unit]) -> None:
        inserted = units["AIA:art6(1a)"]
        assert inserted.text == "1 bis. Paragraphe inséré."
        assert inserted.modified_by == [OMNIBUS]
        # l'article entier porte la trace de l'insertion et de la suppression
        assert units["AIA:art6"].modified_by == [CORRIGENDUM, OMNIBUS]  # CELEX triés
        assert "—" not in units["AIA:art6"].text

    def test_inline_corrigendum_markers_are_stripped(self, units: dict[str, Unit]) -> None:
        para = units["AIA:art6(2)"]
        assert para.text.startswith("2. Texte rectifié. Suite d’origine.")
        assert para.modified_by == [CORRIGENDUM]

    def test_quoted_amendment_is_not_a_paragraph(self, units: dict[str, Unit]) -> None:
        assert "AIA:art6(5)" not in units
        assert units["AIA:art6(2)"].text.endswith("«5. Texte cité d’un autre acte.")

    def test_markers_never_leak_into_text(self, units: dict[str, Unit]) -> None:
        for unit in units.values():
            assert not any(m in unit.text for m in "►◄▼"), unit.id

    def test_final_formula_and_footnotes_are_ignored(self, units: dict[str, Unit]) -> None:
        texts = " ".join(u.text for u in units.values())
        assert "obligatoire" not in texts
        assert "Note de bas de page" not in texts


class TestAnnexes:
    def test_annex_and_points(self, units: dict[str, Unit]) -> None:
        annex = units["AIA:annIII"]
        assert annex.type == "annexe"
        assert annex.title == "Annexe III — Systèmes d'IA à haut risque"
        assert annex.path == "Annexes"
        point = units["AIA:annIII(1)"]
        assert point.type == "point_annexe"
        assert point.parent == "AIA:annIII"
        assert point.path == "Annexes › Annexe III"
        assert point.text.splitlines() == ["1. Biométrie:", "a) identification à distance."]
        assert "AIA:annIII(2)" in units

    def test_section_numbering_restarts(self, units: dict[str, Unit]) -> None:
        assert units["AIA:annVIII(A.1)"].text == "1. le nom du fournisseur;"
        assert units["AIA:annVIII(B.1)"].text == "1. le nom du fournisseur (B);"
        assert (
            units["AIA:annVIII(B.1)"].path
            == "Annexes › Annexe VIII › Section B - Autres fournisseurs"
        )
        assert units["AIA:annVIII(B.3)"].modified_by == []
        assert units["AIA:annVIII"].modified_by == [OMNIBUS]

    def test_letter_points(self, units: dict[str, Unit]) -> None:
        assert units["AIA:annXIII(a)"].text == "a) du nombre de paramètres;"
        assert units["AIA:annXIII(b)"].text == "b) de la taille du jeu de données."

    def test_heading_points_and_tables(self, units: dict[str, Unit]) -> None:
        assert units["AIA:annXIV"].modified_by == [OMNIBUS]
        assert units["AIA:annXIV"].title == "Annexe XIV"
        assert units["AIA:annXIV(1)"].text == "1. Introduction\nTexte d'introduction."
        assert units["AIA:annXIV(2)"].text == "2. Codes\nCode | Systèmes\nAIA 0102 | Annexe I"


class TestRecitals:
    def test_recitals(self, recitals: dict[str, Unit]) -> None:
        assert list(recitals) == ["AIA:rec1", "AIA:rec2"]
        rec = recitals["AIA:rec1"]
        assert rec.type == "considerant"
        assert rec.title == "Considérant 1"
        assert rec.path == "Considérants"
        assert rec.parent is None
        assert rec.text == "L’objectif du présent règlement est d’améliorer le marché."
        assert recitals["AIA:rec2"].text == "Deuxième considérant.\nSecond alinéa."

    def test_numbering_mismatch_is_an_error(self) -> None:
        bad = (FIXTURES / "mini_original.html").read_text(encoding="utf-8").replace("(2)", "(3)")
        with pytest.raises(ParseError, match="rct_2"):
            parse_recitals(bad.encode(), act="AIA")


class TestTocCounts:
    def test_counts_from_document_structure(self) -> None:
        assert toc_counts((FIXTURES / "mini_consolidated.html").read_bytes()) == {
            "article": 4,
            "annexe": 4,
        }
        assert toc_counts((FIXTURES / "mini_original.html").read_bytes()) == {
            "article": 1,
            "considerant": 2,
        }
