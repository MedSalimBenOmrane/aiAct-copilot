"""Tests du jeu de test : chargement, validation, empreinte, split figé."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from aiact.evaluation.gold import (
    GoldQuestion,
    GoldValidationError,
    assign_split,
    check_gold,
    dump_gold,
    gold_hash,
    load_gold,
    main,
    select_split,
    validate_gold,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.fixture
def mini() -> list[GoldQuestion]:
    return load_gold(FIXTURES / "mini_gold.yaml")


def _q(**kw: object) -> GoldQuestion:
    base = {
        "id": "x",
        "question": "Question ?",
        "lang": "fr",
        "type": "factual",
        "units": ("AIA:art5(1)",),
        "key_points": ("k",),
    }
    base.update(kw)
    return GoldQuestion(**base)  # type: ignore[arg-type]


class TestLoadAndValidate:
    def test_mini_set_is_valid(self, mini: list[GoldQuestion]) -> None:
        assert len(mini) == 12
        assert validate_gold(mini, require_split=True) == []
        assert sum(q.expects_refusal for q in mini) == 2

    @pytest.mark.parametrize(
        ("kw", "fragment"),
        [
            ({"lang": "de"}, "lang"),
            ({"type": "opinion"}, "type"),
            ({"units": ("AIA:article5",)}, "unité invalide"),
            ({"units": ()}, "sans unité"),
            ({"key_points": ()}, "sans key_points"),
            ({"type": "out_of_corpus"}, "hors corpus avec des unités"),
            ({"type": "cross_act"}, "cross_act"),
            ({"type": "multi_article", "units": ("AIA:art5(1)", "AIA:art5(2)")}, "2 articles"),
            ({"split": "train"}, "split"),
            ({"units": ("AIA:art5(1)", "AIA:art5(1)")}, "en double"),
        ],
    )
    def test_each_rule(self, kw: dict, fragment: str) -> None:
        errors = validate_gold([_q(**kw)])
        assert any(fragment in e for e in errors), errors

    def test_duplicates(self) -> None:
        errors = validate_gold([_q(), _q(question="  question ? ")])
        assert any("id en double" in e for e in errors)
        assert any("même question" in e for e in errors)

    def test_require_split(self) -> None:
        assert any("split manquant" in e for e in validate_gold([_q()], require_split=True))

    def test_check_gold_raises(self) -> None:
        with pytest.raises(GoldValidationError):
            check_gold([_q(lang="de")])

    def test_cli(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main([str(FIXTURES / "mini_gold.yaml")]) == 0
        assert "0 erreur(s)" in capsys.readouterr().out


class TestHash:
    def test_hash_ignores_order_but_not_content(self, mini: list[GoldQuestion]) -> None:
        assert gold_hash(mini) == gold_hash(list(reversed(mini)))
        changed = [replace(mini[0], key_points=("autre",)), *mini[1:]]
        assert gold_hash(changed) != gold_hash(mini)

    def test_dump_round_trip(self, mini: list[GoldQuestion], tmp_path: Path) -> None:
        dump_gold(mini, tmp_path / "g.yaml")
        assert load_gold(tmp_path / "g.yaml") == mini


class TestSplit:
    def _unsplit(self, n: int) -> list[GoldQuestion]:
        types = ["factual", "multi_article", "classification", "cross_act", "out_of_corpus"]
        out = []
        for i in range(n):
            t = types[i % len(types)]
            units = {
                "out_of_corpus": (),
                "cross_act": ("AIA:art5(1)", "RGPD:art4(11)"),
                "multi_article": ("AIA:art5(1)", "AIA:art6(1)"),
            }.get(t, ("AIA:art5(1)",))
            out.append(
                GoldQuestion(
                    id=f"q{i:03d}",
                    question=f"question {i}",
                    lang="en" if i % 5 == 0 else "fr",
                    type=t,
                    units=units,
                    key_points=() if t == "out_of_corpus" else ("k",),
                )
            )
        return out

    def test_120_questions_give_80_40(self) -> None:
        split = assign_split(self._unsplit(120), test_fraction=1 / 3, seed=7)
        counts = Counter(q.split for q in split)
        assert counts == {"dev": 80, "test": 40}
        assert validate_gold(split, require_split=True) == []

    def test_stratified_by_type(self) -> None:
        split = assign_split(self._unsplit(120), test_fraction=1 / 3, seed=7)
        for t in ("factual", "out_of_corpus"):
            share = [q.split for q in split if q.type == t].count("test") / 24
            assert 0.25 <= share <= 0.42

    def test_deterministic(self) -> None:
        qs = self._unsplit(30)
        a = assign_split(qs, test_fraction=1 / 3, seed=1)
        b = assign_split(list(reversed(qs)), test_fraction=1 / 3, seed=1)
        assert {q.id: q.split for q in a} == {q.id: q.split for q in b}

    def test_frozen_split_is_never_recomputed(self, mini: list[GoldQuestion]) -> None:
        with pytest.raises(ValueError, match="figé"):
            assign_split(mini, test_fraction=0.5, seed=0)

    def test_select(self, mini: list[GoldQuestion]) -> None:
        assert len(select_split(mini, "dev")) == 8
        assert len(select_split(mini, "test")) == 4
        with pytest.raises(ValueError):
            select_split(mini, "train")
