"""Tests des identifiants canoniques d'unités juridiques (nouveau module)."""

import pytest

from aiact.domain.legal import (
    InvalidLegalUnitError,
    LegalUnitId,
    expand_points,
    normalize_number,
    project_units,
    split_points,
)


class TestParseAndFormat:
    @pytest.mark.parametrize(
        "text",
        ["AIA:art6", "AIA:art6(1)", "AIA:rec26", "AIA:annIII", "AIA:annIII(1)", "RGPD:art4(11)"],
    )
    def test_round_trip(self, text: str) -> None:
        assert str(LegalUnitId.parse(text)) == text

    def test_fields(self) -> None:
        unit = LegalUnitId.parse("AIA:art6(2)")
        assert (unit.act, unit.kind, unit.number, unit.part) == ("AIA", "art", "6", "2")
        assert unit.celex == "32024R1689"
        assert LegalUnitId.parse("RGPD:art9").celex == "32016R0679"

    def test_surrounding_whitespace_is_ignored(self) -> None:
        assert str(LegalUnitId.parse("  AIA:art5(1) ")) == "AIA:art5(1)"

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "art6(1)",  # acte manquant
            "XYZ:art6",  # acte inconnu
            "AIA:article6",  # type inconnu
            "AIA:artVI",  # article en chiffres romains
            "AIA:ann3",  # annexe en chiffres arabes
            "AIA:rec26(1)",  # un considérant n'a pas de paragraphe
        ],
    )
    def test_rejects_invalid(self, text: str) -> None:
        with pytest.raises(InvalidLegalUnitError):
            LegalUnitId.parse(text)

    def test_constructor_validates_too(self) -> None:
        with pytest.raises(InvalidLegalUnitError):
            LegalUnitId("AIA", "rec", "26", "1")


class TestLevels:
    def test_article_level_drops_paragraph(self) -> None:
        assert str(LegalUnitId.parse("AIA:art6(1)").at_level("article")) == "AIA:art6"

    def test_article_level_of_annex_point_is_annex(self) -> None:
        assert str(LegalUnitId.parse("AIA:annIII(4)").at_level("article")) == "AIA:annIII"

    def test_recital_is_its_own_article_level(self) -> None:
        assert str(LegalUnitId.parse("AIA:rec26").at_level("article")) == "AIA:rec26"

    def test_paragraph_level_is_identity(self) -> None:
        unit = LegalUnitId.parse("RGPD:art6(1)")
        assert unit.at_level("paragraph") == unit

    def test_unknown_level_raises(self) -> None:
        with pytest.raises(ValueError):
            LegalUnitId.parse("AIA:art6").at_level("chapter")  # type: ignore[arg-type]

    def test_same_number_in_two_acts_stays_distinct(self) -> None:
        assert LegalUnitId.parse("AIA:art6") != LegalUnitId.parse("RGPD:art6")


class TestProjectUnits:
    def test_dedup_at_article_level_keeps_first_rank(self) -> None:
        units = ["AIA:art6(2)", "AIA:annIII(1)", "AIA:art6(1)", "RGPD:art22(1)"]
        assert project_units(units, "article") == ["AIA:art6", "AIA:annIII", "RGPD:art22"]

    def test_paragraph_level_only_dedups(self) -> None:
        units = ["AIA:art6(1)", "AIA:art6(1)", "AIA:art6(2)"]
        assert project_units(units, "paragraph") == ["AIA:art6(1)", "AIA:art6(2)"]

    def test_invalid_unit_raises(self) -> None:
        with pytest.raises(InvalidLegalUnitError):
            project_units(["AIA:art6", "nonsense"], "article")


class TestInsertedNumbers:
    """Articles et paragraphes insérés par un acte modificatif (« 4 bis » -> 4a)."""

    @pytest.mark.parametrize(
        ("label", "expected"),
        [
            ("4", "4"),
            ("4 bis", "4a"),
            ("75 ter", "75b"),
            ("75 quater", "75c"),
            ("75 quinquies", "75d"),
            ("1 sexies", "1e"),
            ("premier", "1"),
            ("  6  bis ", "6a"),
        ],
    )
    def test_normalize_number(self, label: str, expected: str) -> None:
        assert normalize_number(label) == expected

    @pytest.mark.parametrize("label", ["", "bis", "4 zeta", "IV"])
    def test_normalize_number_rejects(self, label: str) -> None:
        with pytest.raises(InvalidLegalUnitError):
            normalize_number(label)

    @pytest.mark.parametrize("text", ["AIA:art4a", "AIA:art75d", "AIA:art6(1c)", "AIA:art4a(2)"])
    def test_inserted_units_round_trip(self, text: str) -> None:
        assert str(LegalUnitId.parse(text)) == text

    def test_inserted_article_projects_to_itself(self) -> None:
        assert str(LegalUnitId.parse("AIA:art4a(1)").at_level("article")) == "AIA:art4a"


class TestAnnexSectionPoints:
    """Points d'annexe dont la numérotation recommence à chaque section."""

    @pytest.mark.parametrize("text", ["AIA:annVIII(A.1)", "AIA:annXI(2.3)", "AIA:annXIII(a)"])
    def test_round_trip(self, text: str) -> None:
        assert str(LegalUnitId.parse(text)) == text

    def test_projects_to_annex(self) -> None:
        assert str(LegalUnitId.parse("AIA:annVIII(B.6)").at_level("article")) == "AIA:annVIII"

    @pytest.mark.parametrize("text", ["AIA:art6(A.1)", "AIA:annVIII(A.)", "AIA:annVIII(.1)"])
    def test_section_point_only_in_annexes(self, text: str) -> None:
        with pytest.raises(InvalidLegalUnitError):
            LegalUnitId.parse(text)


class TestPoints:
    """Sous-références à un point : AIA:art5(1)(f) = point f) de l'unité AIA:art5(1)."""

    @pytest.mark.parametrize(
        "text", ["AIA:art5(1)(f)", "RGPD:art35(3)(a)", "AIA:annIII(5)(b)", "AIA:art5(1)(ba)"]
    )
    def test_round_trip(self, text: str) -> None:
        assert str(LegalUnitId.parse(text)) == text

    def test_fields_and_parent(self) -> None:
        unit = LegalUnitId.parse("AIA:art5(1)(f)")
        assert (unit.part, unit.point) == ("1", "f")
        assert str(unit.parent) == "AIA:art5(1)"

    @pytest.mark.parametrize(
        "text", ["AIA:art5(1)(f)(g)", "AIA:rec26(a)", "AIA:art5(1)(F)", "AIA:art5(1)(2)"]
    )
    def test_rejects_invalid(self, text: str) -> None:
        with pytest.raises(InvalidLegalUnitError):
            LegalUnitId.parse(text)

    def test_levels(self) -> None:
        unit = LegalUnitId.parse("AIA:art5(1)(f)")
        assert str(unit.at_level("paragraph")) == "AIA:art5(1)"
        assert str(unit.at_level("article")) == "AIA:art5"
        assert project_units(["AIA:art5(1)(f)", "AIA:art5(1)(c)"], "paragraph") == ["AIA:art5(1)"]


class TestSplitPoints:
    TEXT = (
        "1. Les pratiques suivantes sont interdites:\n"
        "a) premier point;\n"
        "b) deuxième point;\n"
        "b bis) point inséré;\n"
        "c) la notation sociale:\n"
        "i) premier cas;\n"
        "ii) second cas;\n"
        "d) identification, sauf:\n"
        "i) victimes;\n"
        "ii) menace;\n"
        "Le premier alinéa, point d), est sans préjudice de l'article 9."
    )

    def test_points_with_their_sub_items(self) -> None:
        points = split_points(self.TEXT)
        assert list(points) == ["a", "b", "ba", "c", "d"]
        assert points["c"] == "c) la notation sociale:\ni) premier cas;\nii) second cas;"
        assert points["d"] == "d) identification, sauf:\ni) victimes;\nii) menace;"
        assert points["a"] == "a) premier point;"

    LETTERS = "".join(f"{c}) point {c};\n" for c in "abcdefg")

    def test_roman_i_after_h_is_not_point_i(self) -> None:
        text = "1. Liste:\n" + self.LETTERS + "h) sauf:\ni) un;\nii) deux;\nFin."
        points = split_points(text)
        assert list(points)[-1] == "h" and points["h"].endswith("ii) deux;")

    def test_real_point_i(self) -> None:
        text = "1. Liste:\n" + self.LETTERS + "h) huit;\ni) neuf;\nj) dix."
        assert list(split_points(text))[-3:] == ["h", "i", "j"]

    def test_two_lists_in_one_paragraph_are_ambiguous(self) -> None:
        text = "1. Soit:\na) un;\nb) deux.\nPar ailleurs:\na) autre;\nb) encore."
        assert split_points(text) == {}

    def test_no_points(self) -> None:
        assert split_points("2. Un paragraphe sans points.") == {}

    def test_expand_points(self) -> None:
        texts = expand_points({"AIA:art5(1)": self.TEXT, "AIA:art6(2)": "2. Rien."})
        assert texts["AIA:art5(1)(c)"].startswith("c) la notation sociale")
        assert "AIA:art6(2)" in texts and "AIA:art5(1)" in texts
        assert not any(k.startswith("AIA:art6(2)(") for k in texts)
