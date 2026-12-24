"""Gel de gold-v1 : sous-groupes des deux côtés, protection du test, gel et empreinte."""

import json
from collections import Counter
from pathlib import Path

import pytest

from aiact.evaluation.gold import (
    GoldQuestion,
    TestSplitLockedError,
    TestSplitUsedError,
    assign_split,
    coverage_gaps,
    dump_gold,
    freeze_gold,
    load_gold,
    select_split,
    verify_frozen,
)


def _cls(i: int, regime: str, lang: str = "fr") -> GoldQuestion:
    return GoldQuestion(
        id=f"c{i:03d}", question=f"classification {i}", lang=lang, type="classification",
        units=("AIA:art5(1)",), key_points=("k",), status="validated",
        regime_tested=regime, expected_risk=("prohibited",),
    )  # fmt: skip


def _oc(i: int, reason: str, lang: str = "fr") -> GoldQuestion:
    return GoldQuestion(
        id=f"o{i:03d}", question=f"hors corpus {i}", lang=lang, type="out_of_corpus",
        status="validated", refusal_reason=reason,
    )  # fmt: skip


def _real_like() -> list[GoldQuestion]:
    """Même structure de sous-groupes que gold-v1 (classification et hors corpus)."""
    spec = [
        ("prohibited", "fr", 4), ("high_risk_annex_iii", "fr", 4), ("transparency", "fr", 4),
        ("art6_3_exception", "fr", 3), ("gpai", "fr", 2), ("high_risk_annex_i", "fr", 2),
        ("minimal", "fr", 1), ("high_risk_annex_iii", "en", 2), ("prohibited", "en", 1),
        ("high_risk_annex_i", "en", 1), ("art6_3_exception", "en", 1),
    ]  # fmt: skip
    out, i = [], 0
    for regime, lang, n in spec:
        for _ in range(n):
            out.append(_cls(i, regime, lang))
            i += 1
    for reason, lang, n in [
        ("other_law", "fr", 8), ("nonexistent_provision", "fr", 4), ("not_in_corpus", "fr", 4),
        ("other_law", "en", 3), ("nonexistent_provision", "en", 1),
    ]:  # fmt: skip
        for _ in range(n):
            out.append(_oc(i, reason, lang))
            i += 1
    return out


class TestSubgroups:
    @pytest.mark.parametrize("seed", range(20))
    def test_every_subgroup_of_two_or_more_on_both_sides(self, seed: int) -> None:
        split = assign_split(_real_like(), test_fraction=1 / 3, seed=seed)
        assert coverage_gaps(split) == [
            "classification/minimal (1 question(s)) absent de : test"
        ] or (coverage_gaps(split) == ["classification/minimal (1 question(s)) absent de : dev"])

    def test_strata_stay_proportional(self) -> None:
        split = assign_split(_real_like(), test_fraction=1 / 3, seed=2026)
        counts = Counter((q.type, q.lang, q.split) for q in split)
        assert counts[("classification", "fr", "test")] in (6, 7)
        assert counts[("out_of_corpus", "fr", "test")] in (5, 6)
        assert sum(q.split == "test" for q in split) == round(len(split) / 3)

    def test_gap_report(self) -> None:
        qs = [_cls(1, "gpai"), _cls(2, "gpai")]
        qs = [GoldQuestion(**{**q.__dict__, "split": "dev"}) for q in qs]
        assert coverage_gaps(qs) == ["classification/gpai (2 question(s)) absent de : test"]


class TestTestSplitGuard:
    @pytest.fixture
    def tagged(self) -> list[GoldQuestion]:
        return [
            GoldQuestion(**{**_cls(i, "gpai").__dict__, "split": "test" if i < 2 else "dev"})
            for i in range(5)
        ]

    def test_dev_is_free(self, tagged: list[GoldQuestion], tmp_path: Path) -> None:
        log = tmp_path / "usage.jsonl"
        assert len(select_split(tagged, "dev", usage_log=log)) == 3
        assert not log.exists()

    def test_test_needs_explicit_option(self, tagged: list[GoldQuestion], tmp_path: Path) -> None:
        with pytest.raises(TestSplitLockedError, match="allow_test"):
            select_split(tagged, "test", usage_log=tmp_path / "usage.jsonl")

    def test_use_is_logged_and_happens_once(
        self, tagged: list[GoldQuestion], tmp_path: Path
    ) -> None:
        log = tmp_path / "usage.jsonl"
        got = select_split(tagged, "test", allow_test=True, purpose="rapport final", usage_log=log)
        assert [q.id for q in got] == ["c000", "c001"]
        entry = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
        assert entry["purpose"] == "rapport final"
        assert entry["n_questions"] == 2
        assert {"at", "gold_hash", "git_commit"} <= set(entry)
        with pytest.raises(TestSplitUsedError, match="une seule fois"):
            select_split(tagged, "test", allow_test=True, purpose="encore", usage_log=log)

    def test_purpose_is_required(self, tagged: list[GoldQuestion], tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="purpose"):
            select_split(tagged, "test", allow_test=True, usage_log=tmp_path / "u.jsonl")


class TestFreeze:
    def test_freeze_writes_file_and_manifest(self, tmp_path: Path) -> None:
        drafts = tmp_path / "drafts"
        drafts.mkdir()
        dump_gold(_real_like(), drafts / "a.yaml")
        manifest = freeze_gold(
            [drafts / "a.yaml"], tmp_path / "gold_v1.yaml", test_fraction=1 / 3, seed=2026
        )
        frozen = load_gold(tmp_path / "gold_v1.yaml")
        assert len(frozen) == 45 and all(q.split for q in frozen)
        assert manifest["n_dev"] + manifest["n_test"] == 45
        assert manifest["seed"] == 2026 and len(manifest["file_sha256"]) == 64
        saved = json.loads((tmp_path / "gold_v1.manifest.json").read_text(encoding="utf-8"))
        assert saved == manifest
        verify_frozen(tmp_path / "gold_v1.yaml")  # ne lève rien

    def test_freeze_refuses_to_overwrite(self, tmp_path: Path) -> None:
        dump_gold(_real_like(), tmp_path / "a.yaml")
        freeze_gold([tmp_path / "a.yaml"], tmp_path / "g.yaml", test_fraction=1 / 3, seed=1)
        with pytest.raises(FileExistsError):
            freeze_gold([tmp_path / "a.yaml"], tmp_path / "g.yaml", test_fraction=1 / 3, seed=1)

    def test_tampering_is_detected(self, tmp_path: Path) -> None:
        dump_gold(_real_like(), tmp_path / "a.yaml")
        freeze_gold([tmp_path / "a.yaml"], tmp_path / "g.yaml", test_fraction=1 / 3, seed=1)
        path = tmp_path / "g.yaml"
        path.write_text(path.read_text(encoding="utf-8").replace("split: test", "split: dev", 1),
                        encoding="utf-8")  # fmt: skip
        with pytest.raises(ValueError, match="empreinte"):
            verify_frozen(path)

    def test_freeze_refuses_unaccepted_questions(self, tmp_path: Path) -> None:
        qs = [*_real_like(), GoldQuestion(id="d1", question="d", lang="fr", type="factual")]
        dump_gold(qs, tmp_path / "a.yaml")
        with pytest.raises(ValueError, match="d1"):
            freeze_gold([tmp_path / "a.yaml"], tmp_path / "g.yaml", test_fraction=1 / 3, seed=1)


class TestReport:
    def _report(self, tmp_path: Path, questions: list[GoldQuestion]) -> str:
        from aiact.evaluation.gold import load_quotas, status_report

        dump_gold(questions, tmp_path / "g.yaml")
        (tmp_path / "quotas.yaml").write_text(
            "total: 45\nfiles: [g.yaml]\ncopy_threshold: 0.35\n"
            "quotas:\n  classification: {fr: 20, en: 5}\n  out_of_corpus: {fr: 16, en: 4}\n",
            encoding="utf-8",
        )
        return status_report(load_quotas(tmp_path / "quotas.yaml"), root=tmp_path,
                             unit_texts={"AIA:art5(1)": "x"})  # fmt: skip

    def test_rates_split_corpus_and_out_of_corpus(self, tmp_path: Path) -> None:
        from dataclasses import replace

        from aiact.evaluation.gold import CrossCheck

        ok = CrossCheck(checked_at="2026-12-24T00:00:00Z", checker="t", blind_answer="a",
                        blind_units=("AIA:art5(1)",), answer_correct=True,
                        units_minimal_sufficient=True, key_points_grounded=True,
                        pdf_consistent=None, agreement=True)  # fmt: skip
        bad = replace(ok, answer_correct=False, agreement=False, disagreement="non")
        refusal = replace(ok, blind_units=())
        qs = [
            replace(q, cross_checks=(bad if i < 5 else ok,))
            for i, q in enumerate(q for q in _real_like() if q.type == "classification")
        ]
        qs += [
            replace(q, cross_checks=(refusal,)) for q in _real_like() if q.type != "classification"
        ]
        text = self._report(tmp_path, qs)  # fmt: skip
        assert "Taux brut, questions du corpus : 20/25 (80 %)" in text
        assert "Taux brut, questions hors corpus : 20/20 (100 %)" in text
        assert "même famille" in text and "sans validation humaine complète" in text

    def test_split_section(self, tmp_path: Path) -> None:
        split = assign_split(_real_like(), test_fraction=1 / 3, seed=2026)
        text = self._report(tmp_path, split)
        assert "## Séparation dev / test" in text
        assert "| classification | fr |" in text
        assert "| refusal_reason | other_law |" in text
        assert "Sous-groupes absents d'un côté (1)" in text


class TestRunnerGuard:
    def test_runner_refuses_test_split_by_default(self, tmp_path: Path) -> None:
        from aiact.evaluation.protocol import load_phase
        from aiact.evaluation.runner import PhaseRunner

        from .conftest import FIXTURES

        spec = load_phase(FIXTURES / "mini_phase1.yaml")
        spec = type(spec)(**{**spec.__dict__, "split": "test"})
        questions = load_gold(FIXTURES / "mini_gold.yaml")
        runner = PhaseRunner(spec, questions, lambda *a: None, run_dir=tmp_path)  # type: ignore[arg-type]
        with pytest.raises(TestSplitLockedError):
            runner.run()


def test_split_keeps_cross_check_objects() -> None:
    from dataclasses import replace

    from aiact.evaluation.gold import CrossCheck

    check = CrossCheck(checked_at="t", checker="c", blind_answer="a", blind_units=(),
                       answer_correct=True, units_minimal_sufficient=True,
                       key_points_grounded=True, pdf_consistent=None, agreement=True)  # fmt: skip
    qs = [replace(q, cross_checks=(check,)) for q in _real_like()]
    split = assign_split(qs, test_fraction=1 / 3, seed=0)
    assert all(q.cross_checks == (check,) for q in split)
