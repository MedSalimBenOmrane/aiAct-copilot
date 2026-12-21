"""Tests du nettoyage des unités (NFC, espaces, guillemets, contrôles)."""

import unicodedata

import pytest

from aiact.ingestion.clean import CleaningError, clean_units, normalize_text
from aiact.ingestion.parse import Unit


def _unit(uid: str = "AIA:art1", text: str = "Texte.", **kwargs) -> Unit:
    fields = {
        "id": uid,
        "act": "AIA",
        "type": "article",
        "parent": None,
        "path": "Chapitre I",
        "title": "Article premier — Objet",
        "text": text,
    }
    fields.update(kwargs)
    return Unit(**fields)


class TestNormalizeText:
    def test_nfc(self) -> None:
        decomposed = unicodedata.normalize("NFD", "déployeur")
        assert normalize_text(decomposed) == "déployeur"
        assert unicodedata.is_normalized("NFC", normalize_text(decomposed))

    @pytest.mark.parametrize("space", ["\u00a0", "\u202f", "\u2009", "\u2007", "\u200a"])
    def test_non_breaking_and_thin_spaces(self, space: str) -> None:
        assert normalize_text(f"article{space}5") == "article 5"

    def test_invisible_characters_are_removed(self) -> None:
        assert (
            normalize_text("intelli\u00adgence\u200b artificielle") == "intelligence artificielle"
        )

    def test_apostrophes(self) -> None:
        assert normalize_text("l’IA, l‘IA, lʼIA") == "l'IA, l'IA, l'IA"

    def test_double_quotes_become_guillemets(self) -> None:
        assert normalize_text("le terme “système d’IA”") == "le terme «système d'IA»"
        assert normalize_text("«\u00a0déployeur\u00a0»") == "«déployeur»"

    def test_space_before_punctuation(self) -> None:
        assert normalize_text("sévérité\u00a0; voir ci-après\u202f: a) ou b) ?") == (
            "sévérité; voir ci-après: a) ou b)?"
        )

    def test_spaces_and_lines(self) -> None:
        assert normalize_text("  a   b \n\n  c  ") == "a b\nc"

    def test_idempotent(self) -> None:
        text = "«\u00a0l’IA\u00a0» ; “x”\u202f:"
        once = normalize_text(text)
        assert normalize_text(once) == once


class TestCleanUnits:
    def test_cleans_text_title_and_path(self) -> None:
        [unit] = clean_units([_unit(text="l’IA\u00a0;", title="Article 1 — L’objet", path="A")])
        assert (unit.text, unit.title) == ("l'IA;", "Article 1 — L'objet")

    def test_does_not_mutate_input(self) -> None:
        original = _unit(text="l’IA")
        clean_units([original])
        assert original.text == "l’IA"

    def test_empty_unit_is_refused(self) -> None:
        with pytest.raises(CleaningError, match="AIA:art2"):
            clean_units([_unit(), _unit("AIA:art2", text=" \u00a0\u200b ")])

    def test_duplicate_id_is_refused(self) -> None:
        with pytest.raises(CleaningError, match="AIA:art1"):
            clean_units([_unit(), _unit()])

    def test_unknown_type_is_refused(self) -> None:
        with pytest.raises(CleaningError, match="type"):
            clean_units([_unit(type="chapitre")])

    def test_parent_must_exist_and_come_first(self) -> None:
        child = _unit("AIA:art1(1)", type="paragraphe", parent="AIA:art1")
        assert len(clean_units([_unit(), child])) == 2
        with pytest.raises(CleaningError, match="parent"):
            clean_units([child])

    def test_invalid_id_is_refused(self) -> None:
        with pytest.raises(CleaningError, match="identifiant"):
            clean_units([_unit("AIA:chap1")])
