"""Tests du jeu de test : chargement, validation, empreinte, split figé."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from aiact.evaluation.gold import (
    CrossCheck,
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
        "status": "validated",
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
                    status="validated",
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

    def test_select(self, mini: list[GoldQuestion], tmp_path: Path) -> None:
        assert len(select_split(mini, "dev")) == 8
        log = tmp_path / "usage.jsonl"
        assert len(select_split(mini, "test", allow_test=True, purpose="t", usage_log=log)) == 4
        with pytest.raises(ValueError):
            select_split(mini, "train")


# --------------------------------------------------------------------------- gold-v1


def _strict(**kw: object) -> GoldQuestion:
    base = {
        "units": ("AIA:art5(1)",),
        "key_points": ("a", "b", "c"),
        "reference_answer": "Réponse (AIA:art5(1)).",
        "difficulty": "easy",
    }
    base.update(kw)
    return _q(**base)


class TestStatus:
    def test_default_status_is_draft(self) -> None:
        assert GoldQuestion(id="x", question="q", lang="fr", type="factual").status == "draft"

    @pytest.mark.parametrize(
        ("kw", "fragment"),
        [
            ({"status": "done"}, "status"),
            ({"difficulty": "trivial"}, "difficulty"),
            ({"type": "definition", "units": ()}, "sans unité"),
        ],
    )
    def test_invalid_values(self, kw: dict, fragment: str) -> None:
        errors = validate_gold([_q(**kw)])
        assert any(fragment in e for e in errors), errors

    def test_only_validated_questions_are_split(self) -> None:
        qs = [_q(id=f"v{i}", question=f"v {i}") for i in range(6)]
        qs += [_q(id="d1", question="d", status="draft")]
        qs += [_q(id="r1", question="r", status="rejected")]
        split = {q.id: q.split for q in assign_split(qs, test_fraction=1 / 3, seed=0)}
        assert split["d1"] is None and split["r1"] is None
        validated = sorted(s for k, s in split.items() if k.startswith("v"))
        assert validated == ["dev"] * 4 + ["test"] * 2

    def test_select_split_ignores_unvalidated(self) -> None:
        qs = [_q(id="a", split="dev"), _q(id="b", question="b", split="dev", status="draft")]
        assert [q.id for q in select_split(qs, "dev")] == ["a"]

    def test_new_fields_round_trip(self, tmp_path: Path) -> None:
        q = _strict(notes="à revoir", reviewed_at="2026-12-21T10:00:00Z", source="doc, p. 3")
        dump_gold([q], tmp_path / "g.yaml")
        assert load_gold(tmp_path / "g.yaml") == [q]


class TestStrictRules:
    KNOWN = frozenset({"AIA:art5(1)", "AIA:art6(1)", "AIA:rec26", "RGPD:art4(11)"})

    def _errors(self, **kw: object) -> list[str]:
        return validate_gold([_strict(**kw)], strict=True, known_units=self.KNOWN)

    def test_complete_question_passes(self) -> None:
        assert self._errors() == []

    @pytest.mark.parametrize(
        ("kw", "fragment"),
        [
            ({"key_points": ("a", "b")}, "3 à 5 key_points"),
            ({"key_points": ("a", "b", "c", "d", "e", "f")}, "3 à 5 key_points"),
            ({"reference_answer": ""}, "réponse de référence"),
            ({"difficulty": None}, "difficulty"),
            ({"units": ("AIA:art99(1)",)}, "absente de units.jsonl"),
            ({"units": ("AIA:rec26",)}, "considérant seul"),
            ({"type": "classification", "units": ("AIA:rec26",)}, "considérant seul"),
        ],
    )
    def test_rules(self, kw: dict, fragment: str) -> None:
        errors = self._errors(**kw)
        assert any(fragment in e for e in errors), errors

    def test_recital_with_article_is_fine(self) -> None:
        answer = "Réponse (AIA:art6(1), AIA:rec26)."
        assert self._errors(units=("AIA:art6(1)", "AIA:rec26"), reference_answer=answer) == []

    def test_out_of_corpus_needs_no_key_points(self) -> None:
        q = _q(
            type="out_of_corpus",
            units=(),
            key_points=(),
            reference_answer="Refus motivé.",
            difficulty="easy",
            refusal_reason="not_in_corpus",
        )
        assert validate_gold([q], strict=True, known_units=self.KNOWN) == []

    def test_empty_templates_are_skipped(self) -> None:
        template = _q(id="oc01", question="", type="out_of_corpus", units=(), key_points=())
        assert validate_gold([_strict(), template], strict=True, known_units=self.KNOWN) == []


class TestCopyOverlap:
    def test_content_words(self) -> None:
        from aiact.evaluation.gold import content_words

        assert content_words("L'article 5 des systèmes d'IA, et le déployeur.") == {
            "article",
            "systèmes",
            "ia",
            "déployeur",
        }

    def test_overlap(self) -> None:
        from aiact.evaluation.gold import copy_overlap

        text = "Les pratiques de notation sociale par les autorités publiques sont interdites."
        # pluriels ramenés au singulier : publique ~ publiques, interdite ~ interdites
        assert copy_overlap("Notation sociale publique interdite ?", [text]) == 1.0
        assert copy_overlap("Notation sociale d'une mairie ?", [text]) == pytest.approx(2 / 3)
        assert copy_overlap("Une mairie classe ses habitants selon leur civisme", [text]) == 0
        assert copy_overlap("", [text]) == 0


class TestStatusReport:
    def test_report(self, tmp_path: Path) -> None:
        from aiact.evaluation.gold import load_quotas, status_report

        drafts = tmp_path / "drafts"
        drafts.mkdir()
        dump_gold(
            [
                _strict(id="g1", question="Une mairie classe ses habitants ?", status="draft"),
                _strict(id="g2", question="Un chatbot ?", lang="en", type="definition"),
                _q(id="oc01", question="", type="out_of_corpus", units=(), key_points=()),
            ],
            drafts / "batch.yaml",
        )
        quotas_file = tmp_path / "quotas.yaml"
        quotas_file.write_text(
            "total: 3\nfiles: [drafts/*.yaml]\ncopy_threshold: 0.35\n"
            "quotas:\n  factual: {fr: 2, en: 0}\n  definition: {fr: 0, en: 1}\n",
            encoding="utf-8",
        )
        quotas = load_quotas(quotas_file)
        text = status_report(quotas, root=tmp_path, unit_texts={"AIA:art5(1)": "x"})
        assert "factual" in text and "definition" in text
        # quota, draft, cross_checked, disputed, validated, rejected, écart
        assert "| factual | fr | 2 | 1 | 0 | 0 | 0 | 0 | -2 |" in text
        assert "| definition | en | 1 | 0 | 0 | 0 | 1 | 0 | 0 |" in text
        assert "Modèles vides : 1" in text

    def test_project_quotas(self) -> None:
        from aiact.evaluation.gold import QUOTAS_PATH, load_quotas

        quotas = load_quotas(QUOTAS_PATH)
        assert quotas.total == 120
        per_type = {t: sum(v.values()) for t, v in quotas.quotas.items()}
        assert per_type == {
            "factual": 25,
            "definition": 10,
            "multi_article": 20,
            "classification": 25,
            "cross_act": 20,
            "out_of_corpus": 20,
        }
        en = sum(v["en"] for v in quotas.quotas.values())
        assert en == 24  # 20 %


class TestPointRule:
    """Réponse fondée sur un point précis : l'unité attendue est le point."""

    KNOWN = frozenset({"AIA:art5(1)", "AIA:art5(1)(f)", "RGPD:art35(3)", "RGPD:art35(3)(a)"})

    def _errors(self, **kw: object) -> list[str]:
        return validate_gold([_strict(**kw)], strict=True, known_units=self.KNOWN)

    def test_point_unit_is_accepted(self) -> None:
        kw = {"units": ("AIA:art5(1)(f)",), "reference_answer": "Interdit (AIA:art5(1)(f))."}
        assert self._errors(**kw) == []

    @pytest.mark.parametrize(
        "answer",
        [
            "Interdit (AIA:art5(1), point f)).",
            "Requise (RGPD:art35(3), points a) et b)).",
        ],
    )
    def test_citing_a_point_of_a_paragraph_is_refused(self, answer: str) -> None:
        units = ("AIA:art5(1)", "RGPD:art35(3)")
        errors = self._errors(units=units, reference_answer=answer)
        assert any("citer le point" in e for e in errors), errors

    def test_cited_unit_must_be_expected(self) -> None:
        errors = self._errors(reference_answer="Voir (AIA:art5(1)) et (RGPD:art35(3)(a)).")
        assert any("RGPD:art35(3)(a) citée" in e for e in errors), errors

    def test_unknown_point(self) -> None:
        errors = self._errors(units=("AIA:art5(1)(z)",), reference_answer="(AIA:art5(1)(z))")
        assert any("absente de units.jsonl" in e for e in errors), errors

    def test_unit_texts_include_points(self, tmp_path: Path) -> None:
        from aiact.evaluation.gold import load_unit_texts

        path = tmp_path / "units.jsonl"
        path.write_text(
            '{"id": "AIA:art5(1)", "text": "1. Interdits:\\na) un;\\nb) deux."}\n',
            encoding="utf-8",
        )
        texts = load_unit_texts(path)
        assert texts["AIA:art5(1)(b)"] == "b) deux."


class TestClassificationFields:
    def _errors(self, **kw: object) -> list[str]:
        known = frozenset({"AIA:art5(1)"})
        return validate_gold([_strict(**kw)], strict=True, known_units=known)

    def _cls(self, **kw: object) -> list[str]:
        base: dict[str, object] = {
            "type": "classification",
            "regime_tested": "prohibited",
            "expected_risk": ("prohibited",),
        }
        base.update(kw)
        return self._errors(**base)

    def test_valid_classification(self) -> None:
        assert self._cls() == []

    def test_regime_tested_required(self) -> None:
        assert any("regime_tested manquant" in e for e in self._cls(regime_tested=None))

    def test_expected_risk_required(self) -> None:
        assert any("expected_risk manquant" in e for e in self._cls(expected_risk=()))

    def test_unknown_regime(self) -> None:
        errors = self._cls(regime_tested="high_risk")
        assert any("regime_tested 'high_risk'" in e for e in errors), errors

    def test_unknown_expected_risk(self) -> None:
        errors = self._cls(expected_risk=("high_risk_annex_iii",))
        assert any("expected_risk 'high_risk_annex_iii'" in e for e in errors), errors

    def test_negative_answer_is_allowed(self) -> None:
        assert self._cls(regime_tested="high_risk_annex_iii", expected_risk=("minimal",)) == []

    def test_cumulated_regimes(self) -> None:
        assert self._cls(expected_risk=("high_risk", "transparency")) == []

    def test_duplicate_expected_risk(self) -> None:
        errors = self._cls(expected_risk=("high_risk", "high_risk"))
        assert any("en double" in e for e in errors), errors

    @pytest.mark.parametrize("alone", ["minimal", "not_ai_system"])
    def test_exclusive_values(self, alone: str) -> None:
        errors = self._cls(expected_risk=(alone, "transparency"))
        assert any(f"{alone} exclut" in e for e in errors), errors

    def test_refused_outside_classification(self) -> None:
        assert any("regime_tested" in e for e in self._errors(regime_tested="prohibited"))
        assert any("expected_risk" in e for e in self._errors(expected_risk=("minimal",)))

    def test_round_trip(self, tmp_path: Path) -> None:
        q = _strict(type="classification", regime_tested="gpai", expected_risk=("gpai", "minimal"))
        dump_gold([q], tmp_path / "g.yaml")
        back = load_gold(tmp_path / "g.yaml")[0]
        assert (back.regime_tested, back.expected_risk) == ("gpai", ("gpai", "minimal"))

    def test_fields_omitted_outside_classification(self, tmp_path: Path) -> None:
        dump_gold([_strict()], tmp_path / "g.yaml")
        text = (tmp_path / "g.yaml").read_text(encoding="utf-8")
        assert "regime_tested" not in text and "expected_risk" not in text

    def test_legacy_risk_level_is_rejected(self, tmp_path: Path) -> None:
        (tmp_path / "g.yaml").write_text(
            "version: 1\nquestions:\n- {id: g1, question: q, lang: fr, type: factual,"
            " risk_level: prohibited}\n",
            encoding="utf-8",
        )
        with pytest.raises(GoldValidationError, match="risk_level"):
            load_gold(tmp_path / "g.yaml")

    def test_project_regime_quotas(self) -> None:
        from aiact.evaluation.gold import QUOTAS_PATH, load_quotas

        assert load_quotas(QUOTAS_PATH).regime_tested == {
            "prohibited": 5,
            "high_risk_annex_iii": 6,
            "high_risk_annex_i": 3,
            "art6_3_exception": 4,
            "transparency": 4,
            "gpai": 2,
            "minimal": 1,
        }

    def test_regime_quotas_must_sum_to_classification(self, tmp_path: Path) -> None:
        from aiact.evaluation.gold import load_quotas

        path = tmp_path / "quotas.yaml"
        path.write_text(
            "total: 2\nfiles: []\ncopy_threshold: 0.35\n"
            "quotas:\n  classification: {fr: 2, en: 0}\n"
            "regime_tested: {prohibited: 1}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="regime_tested"):
            load_quotas(path)


class TestStatusRiskAndLanguage:
    def _report(self, tmp_path: Path, questions: list[GoldQuestion]) -> str:
        from aiact.evaluation.gold import load_quotas, status_report

        (tmp_path / "drafts").mkdir()
        dump_gold(questions, tmp_path / "drafts" / "b.yaml")
        (tmp_path / "quotas.yaml").write_text(
            "total: 2\nfiles: [drafts/*.yaml]\ncopy_threshold: 0.35\n"
            "quotas:\n  classification: {fr: 1, en: 1}\n"
            "regime_tested: {prohibited: 1, gpai: 1}\n",
            encoding="utf-8",
        )
        quotas = load_quotas(tmp_path / "quotas.yaml")
        return status_report(quotas, root=tmp_path, unit_texts={"AIA:art5(1)": "notation sociale"})

    def test_regime_and_expected_tables(self, tmp_path: Path) -> None:
        text = self._report(
            tmp_path,
            [
                _strict(id="c1", type="classification", regime_tested="prohibited",
                        expected_risk=("high_risk", "transparency"), status="draft"),
                _strict(id="c2", question="Autre ?", type="classification",
                        regime_tested="prohibited", expected_risk=("minimal",), status="draft"),
            ],
        )  # fmt: skip
        assert "## Classification par régime testé" in text
        assert "| prohibited | 1 | 2 | 0 | 0 | 0 | 0 | -1 |" in text
        assert "| gpai | 1 | 0 | 0 | 0 | 0 | 0 | -1 |" in text
        assert "## Réponse attendue (expected_risk)" in text
        assert "| high_risk | 1 | 0 | 0 | 0 | 0 |" in text
        assert "| transparency | 1 | 0 | 0 | 0 | 0 |" in text
        assert "| minimal | 1 | 0 | 0 | 0 | 0 |" in text
        assert "| not_ai_system | 0 | 0 | 0 | 0 | 0 |" in text

    def test_english_questions_are_not_copy_checked(self, tmp_path: Path) -> None:
        text = self._report(
            tmp_path,
            [
                _strict(id="f1", question="Notation sociale ?", type="classification",
                        regime_tested="prohibited", expected_risk=("prohibited",)),
                _strict(id="e1", question="Notation sociale publique ?", lang="en",
                        type="classification", regime_tested="gpai", expected_risk=("gpai",)),
            ],
        )  # fmt: skip
        assert "[f1] 1.00" in text and "[e1]" not in text
        assert "relecture manuelle" in text

    def test_more_than_five_units_is_flagged(self, tmp_path: Path) -> None:
        six = tuple(f"AIA:art5(1)({c})" for c in "abcdef")
        text = self._report(
            tmp_path,
            [
                _strict(id="c1", type="classification", regime_tested="prohibited",
                        expected_risk=("prohibited",), units=six),
                _strict(id="c2", question="Autre ?", type="classification",
                        regime_tested="prohibited", expected_risk=("minimal",), units=six[:5]),
            ],
        )  # fmt: skip
        assert "## Plus de 5 unités attendues, R5 (1)" in text
        assert "- [c1] 6 unités" in text and "[c2] 5" not in text


class TestNotGpai:
    def _errors(self, **kw: object) -> list[str]:
        base: dict[str, object] = {"type": "classification", "regime_tested": "gpai"}
        base.update(kw)
        return validate_gold([_strict(**base)], strict=True, known_units=frozenset({"AIA:art5(1)"}))

    def test_allowed_for_gpai_regime(self) -> None:
        assert self._errors(expected_risk=("not_gpai",)) == []

    def test_alone(self) -> None:
        errors = self._errors(expected_risk=("not_gpai", "minimal"))
        assert any("not_gpai exclut" in e for e in errors), errors

    def test_only_with_gpai_regime(self) -> None:
        errors = self._errors(regime_tested="transparency", expected_risk=("not_gpai",))
        assert any("not_gpai réservé" in e for e in errors), errors


def _check(**kw: object) -> CrossCheck:
    base: dict[str, object] = {
        "checked_at": "2026-12-23T10:00:00Z",
        "checker": "sous-agent IA neuf",
        "blind_answer": "Non, interdit (AIA:art5(1)).",
        "blind_units": ("AIA:art5(1)",),
        "answer_correct": True,
        "units_minimal_sufficient": True,
        "key_points_grounded": True,
        "agreement": True,
    }
    base.update(kw)
    return CrossCheck(**base)  # type: ignore[arg-type]


class TestCrossCheck:
    KNOWN = frozenset({"AIA:art5(1)"})

    def _errors(self, **kw: object) -> list[str]:
        return validate_gold([_strict(**kw)], strict=True, known_units=self.KNOWN)

    def test_new_statuses_are_valid(self) -> None:
        assert self._errors(status="cross_checked", cross_checks=(_check(),)) == []
        disputed = _check(answer_correct=False, agreement=False, disagreement="Réponse inverse.")
        assert self._errors(status="disputed", cross_checks=(disputed,)) == []

    def test_cross_checked_needs_a_record(self) -> None:
        assert any("cross_check" in e for e in self._errors(status="cross_checked"))

    def test_cross_checked_needs_full_agreement(self) -> None:
        check = _check(units_minimal_sufficient=False, agreement=False, disagreement="x")
        errors = self._errors(status="cross_checked", cross_checks=(check,))
        assert any("accord complet" in e for e in errors), errors

    def test_disputed_needs_a_reason(self) -> None:
        check = _check(answer_correct=False, agreement=False)
        errors = self._errors(status="disputed", cross_checks=(check,))
        assert any("désaccord" in e for e in errors), errors

    def test_agreement_must_match_the_checks(self) -> None:
        check = _check(key_points_grounded=False, agreement=True)
        errors = self._errors(status="disputed", cross_checks=(check,), notes="")
        assert any("agreement incohérent" in e for e in errors), errors

    def test_classification_blind_risk_must_match(self) -> None:
        check = _check(blind_expected_risk=("minimal",), agreement=True)
        errors = self._errors(
            type="classification", regime_tested="prohibited", expected_risk=("prohibited",),
            status="cross_checked", cross_checks=(check,),
        )  # fmt: skip
        assert any("agreement incohérent" in e for e in errors), errors

    def test_classification_needs_blind_risk(self) -> None:
        errors = self._errors(
            type="classification", regime_tested="prohibited", expected_risk=("prohibited",),
            status="cross_checked", cross_checks=(_check(),),
        )  # fmt: skip
        assert any("blind_expected_risk" in e for e in errors), errors

    def test_classification_from_a_case_needs_pdf_check(self) -> None:
        check = _check(blind_expected_risk=("prohibited",))
        kw = {
            "type": "classification",
            "regime_tested": "prohibited",
            "expected_risk": ("prohibited",),
            "status": "cross_checked",
            "source": "doc#3",
        }
        errors = self._errors(**kw, cross_checks=(check,))
        assert any("pdf_consistent" in e for e in errors), errors
        ok = replace(check, pdf_consistent=True)
        assert self._errors(**kw, cross_checks=(ok,)) == []  # fmt: skip

    def test_round_trip(self, tmp_path: Path) -> None:
        q = _strict(status="disputed", cross_checks=(_check(
            answer_correct=False, agreement=False, disagreement="Réponse inverse.",
            blind_expected_risk=("minimal",), pdf_consistent=None,
        ),))  # fmt: skip
        dump_gold([q], tmp_path / "g.yaml")
        assert load_gold(tmp_path / "g.yaml") == [q]

    def test_no_record_no_key(self, tmp_path: Path) -> None:
        dump_gold([_strict()], tmp_path / "g.yaml")
        assert "cross_checks" not in (tmp_path / "g.yaml").read_text(encoding="utf-8")

    def test_cross_checked_questions_enter_the_split(self) -> None:
        qs = [_q(id=f"c{i}", question=f"c {i}", status="cross_checked") for i in range(3)]
        qs += [_q(id="v1", question="v", status="validated")]
        qs += [_q(id="p1", question="p", status="disputed")]
        split = {q.id: q.split for q in assign_split(qs, test_fraction=0.25, seed=0)}
        assert split["p1"] is None
        assert all(split[k] is not None for k in ("c0", "c1", "c2", "v1"))
        tagged = [replace(q, split="dev") for q in qs]
        assert {q.id for q in select_split(tagged, "dev")} == {"c0", "c1", "c2", "v1"}


class TestStatusCrossCheck:
    def _report(self, tmp_path: Path, questions: list[GoldQuestion]) -> str:
        from aiact.evaluation.gold import load_quotas, status_report

        (tmp_path / "drafts").mkdir()
        dump_gold(questions, tmp_path / "drafts" / "b.yaml")
        (tmp_path / "quotas.yaml").write_text(
            "total: 4\nfiles: [drafts/*.yaml]\ncopy_threshold: 0.35\n"
            "quotas:\n  factual: {fr: 4, en: 0}\n",
            encoding="utf-8",
        )
        return status_report(load_quotas(tmp_path / "quotas.yaml"), root=tmp_path,
                             unit_texts={"AIA:art5(1)": "x"})  # fmt: skip

    def test_counts_and_agreement_rate(self, tmp_path: Path) -> None:
        bad = _check(answer_correct=False, agreement=False, disagreement="Réponse inverse.")
        text = self._report(tmp_path, [
            _strict(id="a", question="A ?", status="cross_checked", cross_checks=(_check(),)),
            _strict(id="b", question="B ?", status="cross_checked", cross_checks=(_check(),)),
            # tranchée ensuite par l'utilisateur : l'accord initial reste un désaccord
            _strict(id="c", question="C ?", status="validated", cross_checks=(bad,)),
            _strict(id="d", question="D ?", status="draft"),
        ])  # fmt: skip
        assert "| cross_checked | 2 |" in text
        assert "| validated | 1 |" in text
        assert "| draft | 1 |" in text
        assert "Taux d'accord avant toute correction : 2/3 (67 %)" in text
        assert "générées et contre-vérifiées par IA" in text
        assert "| factual | fr | 4 | 1 | 2 | 0 | 1 | 0 | -1 |" in text  # acceptées = 3


class TestCrossCheckHistory:
    """Plusieurs passages : le statut suit le dernier, les précédents sont conservés."""

    KNOWN = frozenset({"AIA:art5(1)"})
    FIRST = _check(units_minimal_sufficient=False, agreement=False, disagreement="Unité manquante.")

    def _errors(self, **kw: object) -> list[str]:
        return validate_gold([_strict(**kw)], strict=True, known_units=self.KNOWN)

    def test_status_follows_the_last_pass(self) -> None:
        assert self._errors(status="cross_checked", cross_checks=(self.FIRST, _check())) == []
        errors = self._errors(status="cross_checked", cross_checks=(_check(), self.FIRST))
        assert any("accord complet" in e for e in errors), errors

    def test_every_pass_must_be_consistent(self) -> None:
        silent = _check(answer_correct=False, agreement=False)
        errors = self._errors(status="cross_checked", cross_checks=(silent, _check()))
        assert any("désaccord manquant" in e for e in errors), errors

    def test_last_pass_shortcut(self) -> None:
        q = _strict(cross_checks=(self.FIRST, _check()))
        assert q.cross_check == _check()
        assert _strict().cross_check is None

    def test_round_trip_keeps_both_passes(self, tmp_path: Path) -> None:
        q = _strict(status="cross_checked", cross_checks=(self.FIRST, _check()))
        dump_gold([q], tmp_path / "g.yaml")
        assert load_gold(tmp_path / "g.yaml") == [q]

    def test_legacy_single_key_is_rejected(self, tmp_path: Path) -> None:
        (tmp_path / "g.yaml").write_text(
            "version: 1\nquestions:\n- id: g1\n  question: Q ?\n  lang: fr\n  type: factual\n"
            "  cross_check: {checked_at: x, checker: y, blind_answer: z}\n",
            encoding="utf-8",
        )
        with pytest.raises(GoldValidationError, match="cross_checks"):
            load_gold(tmp_path / "g.yaml")


class TestStatusPasses:
    def test_rate_per_pass_and_current(self, tmp_path: Path) -> None:
        first_bad = _check(answer_correct=False, agreement=False, disagreement="Réponse inverse.")
        text = TestStatusCrossCheck()._report(tmp_path, [
            _strict(id="a", question="A ?", status="cross_checked", cross_checks=(_check(),)),
            _strict(id="b", question="B ?", status="cross_checked",
                    cross_checks=(first_bad, _check())),
            _strict(id="c", question="C ?", status="disputed",
                    cross_checks=(first_bad, first_bad)),
        ])  # fmt: skip
        assert "Taux d'accord avant toute correction : 1/3 (33 %)" in text
        assert "Passage 2 (questions recontrôlées après correction) : 1/2 (50 %)" in text
        assert "Accord actuel (dernier passage de chaque question) : 2/3 (67 %)" in text


class TestMainUtf8:
    def test_status_survives_a_cp1252_console(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import io
        import sys

        import aiact.evaluation.gold as gold

        raw = io.BytesIO()
        console = io.TextIOWrapper(raw, encoding="cp1252")
        monkeypatch.setattr(sys, "stdout", console)
        monkeypatch.setattr(gold, "load_quotas", lambda: None)
        monkeypatch.setattr(gold, "load_unit_texts", lambda: {})
        monkeypatch.setattr(gold, "status_report", lambda *a, **k: "écart (acceptées − quota)\n")
        assert gold.main(["--status"]) == 0
        sys.stdout.flush()
        written = raw.getvalue().decode("utf-8").replace("\r\n", "\n")  # console Windows
        assert written == "écart (acceptées − quota)\n"


class TestRefusalReason:
    """Question hors corpus : refus motivé, avec la raison du refus (refusal_reason)."""

    KNOWN = frozenset({"AIA:art5(1)"})

    def _oc(self, **kw: object) -> GoldQuestion:
        base = {
            "type": "out_of_corpus",
            "units": (),
            "key_points": (),
            "reference_answer": "Refus motivé.",
            "difficulty": "easy",
            "refusal_reason": "other_law",
        }
        base.update(kw)
        return _q(**base)

    def _errors(self, q: GoldQuestion) -> list[str]:
        return validate_gold([q], strict=True, known_units=self.KNOWN)

    @pytest.mark.parametrize("reason", ["other_law", "nonexistent_provision", "not_in_corpus"])
    def test_known_reasons_are_valid(self, reason: str) -> None:
        assert self._errors(self._oc(refusal_reason=reason)) == []

    def test_unknown_reason_is_rejected(self) -> None:
        errors = validate_gold([self._oc(refusal_reason="opinion")])
        assert any("refusal_reason" in e for e in errors), errors

    def test_strict_requires_a_reason(self) -> None:
        errors = self._errors(self._oc(refusal_reason=None))
        assert any("refusal_reason manquant" in e for e in errors), errors

    def test_reserved_to_out_of_corpus(self) -> None:
        errors = validate_gold([_q(refusal_reason="other_law")])
        assert any("refusal_reason réservé" in e for e in errors), errors

    def test_cross_checked_needs_no_unit_found(self) -> None:
        found = _check(blind_units=("AIA:art5(1)",))
        errors = self._errors(self._oc(status="cross_checked", cross_checks=(found,)))
        assert any("unité trouvée" in e for e in errors), errors
        none = _check(blind_units=())
        assert self._errors(self._oc(status="cross_checked", cross_checks=(none,))) == []

    def test_round_trip(self, tmp_path: Path) -> None:
        q = self._oc(refusal_reason="nonexistent_provision")
        dump_gold([q], tmp_path / "g.yaml")
        assert load_gold(tmp_path / "g.yaml") == [q]
        dump_gold([_q()], tmp_path / "h.yaml")
        assert "refusal_reason" not in (tmp_path / "h.yaml").read_text(encoding="utf-8")
