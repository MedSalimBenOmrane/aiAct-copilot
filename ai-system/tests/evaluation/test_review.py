"""Tests de l'outil de relecture des brouillons (python -m aiact.evaluation.review)."""

import io
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from aiact.evaluation.gold import GoldQuestion, dump_gold, load_gold
from aiact.evaluation.review import render_question, review_file, units_with_points
from aiact.ingestion.guidelines import Guideline

UNITS = {
    "AIA:art5(1)": {
        "id": "AIA:art5(1)",
        "title": "Article 5 — Pratiques interdites",
        "text": "1. Les pratiques suivantes sont interdites:\na) la notation sociale.",
    },
    "AIA:art6(1)": {
        "id": "AIA:art6(1)",
        "title": "Article 6 — Classification",
        "text": "1. Un système est à haut risque si…",
    },
}
MANIFEST = {
    "sources": [
        {"celex": "02024R1689-20260727", "act": "AIA", "role": "consolidated"},
        {"celex": "32024R1689", "act": "AIA", "role": "original"},
    ]
}


def _q(qid: str, **kw: object) -> GoldQuestion:
    base = {
        "id": qid,
        "question": f"Une mairie note ses habitants ({qid}) : est-ce permis ?",
        "lang": "fr",
        "type": "factual",
        "units": ("AIA:art5(1)",),
        "key_points": ("a", "b", "c"),
        "reference_answer": "Non (AIA:art5(1)).",
        "difficulty": "easy",
        "status": "draft",
    }
    base.update(kw)
    return GoldQuestion(**base)  # type: ignore[arg-type]


@pytest.fixture
def batch(tmp_path: Path) -> Path:
    path = tmp_path / "batch.yaml"
    dump_gold(
        [_q("g1"), _q("g2"), _q("g3", key_points=("a", "b")), _q("g4", status="validated")],
        path,
        header="Lot de test",
    )
    return path


def _answers(*values: str) -> tuple[list[str], object]:
    prompts: list[str] = []
    it: Iterator[str] = iter(values)

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return next(it)

    return prompts, ask


def _edit_question(text: str) -> str:
    data = yaml.safe_load(text)
    data["question"] = "Une commune classe ses administrés selon leur civisme : est-ce permis ?"
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False)


def _review(path: Path, *answers: str, edit=_edit_question) -> tuple[str, object]:
    out = io.StringIO()
    _, ask = _answers(*answers)
    counts = review_file(
        path,
        units=UNITS,
        corpus_manifest=MANIFEST,
        ask=ask,
        edit=edit,
        out=out,
        now=lambda: "2026-12-21T12:00:00Z",
    )
    return out.getvalue(), counts


def test_render_shows_full_units_with_links() -> None:
    text = render_question(_q("g1"), units=UNITS, corpus_manifest=MANIFEST)
    assert "Une mairie note ses habitants (g1)" in text
    assert "a) la notation sociale." in text  # texte complet de l'unité
    assert "CELEX:02024R1689-20260727#art_5" in text
    assert "Non (AIA:art5(1))." in text
    assert "1. a" in text and "3. c" in text  # key_points numérotés


def test_validate_modify_reject_and_invalid(batch: Path) -> None:
    output, counts = _review(
        batch,
        "v", "relu, ok",              # g1 : validée avec une note
        "m", "r", "doublon de g1",    # g2 : modifiée puis rejetée
        "v", "s",                     # g3 : validation refusée (2 key_points), on passe
    )  # fmt: skip
    questions = {q.id: q for q in load_gold(batch)}
    g1, g2, g3, g4 = (questions[k] for k in ("g1", "g2", "g3", "g4"))
    assert (g1.status, g1.notes) == ("validated", "relu, ok")
    assert g1.reviewed_at == "2026-12-21T12:00:00Z"
    assert g2.status == "rejected" and g2.notes == "doublon de g1"
    assert g2.question.startswith("Une commune classe ses administrés")
    assert g3.status == "draft" and "3 à 5 key_points" in output
    assert g4.status == "validated" and "(g4)" not in output  # déjà relue : non proposée
    assert counts == {"validated": 1, "rejected": 1, "skipped": 1}
    assert batch.read_text(encoding="utf-8").startswith("# Lot de test\n")


def test_each_decision_is_saved_immediately(batch: Path) -> None:
    _review(batch, "v", "", "q")  # on quitte après la première décision
    questions = {q.id: q for q in load_gold(batch)}
    assert questions["g1"].status == "validated"
    assert questions["g2"].status == "draft"


def test_rejection_requires_a_reason(batch: Path) -> None:
    _review(batch, "r", "", "motif", "q")
    assert {q.id: q for q in load_gold(batch)}["g1"].notes == "motif"


def test_edit_cannot_change_the_id(batch: Path) -> None:
    def change_id(text: str) -> str:
        data = yaml.safe_load(text)
        data["id"] = "autre"
        return yaml.safe_dump(data, allow_unicode=True)

    output, _ = _review(batch, "m", "q", edit=change_id)
    assert "id" in output and "inchangé" in output
    assert [q.id for q in load_gold(batch)] == ["g1", "g2", "g3", "g4"]


def test_point_units_show_only_the_point() -> None:
    units = units_with_points(UNITS)
    q = _q("g1", units=("AIA:art5(1)(a)",), reference_answer="Non (AIA:art5(1)(a)).")
    text = render_question(q, units=units, corpus_manifest=MANIFEST)
    assert "■ AIA:art5(1)(a) — Article 5 — Pratiques interdites, point a)" in text
    assert "  a) la notation sociale." in text
    assert "sont interdites" not in text  # pas le paragraphe entier
    assert "CELEX:02024R1689-20260727#art_5" in text


def test_english_questions_have_no_copy_score() -> None:
    q = _q("g1", lang="en", question="Is social scoring banned?")
    text = render_question(q, units=UNITS, corpus_manifest=MANIFEST)
    assert "Recopie : non mesurée (EN, relecture manuelle)" in text


class TestSourceWarnings:
    DOCS = (
        Guideline(key="prohibited-practices", title="t", topic="t", language="fra",
                  page_url="u", url="u"),
        Guideline(key="draft-high-risk-annex-iii", title="t", topic="t", language="eng",
                  page_url="u", url="u", status="draft", cases=("headings", "sections")),
    )  # fmt: skip

    def _render(self, source: str) -> str:
        return render_question(
            _q("g1", source=source), units=UNITS, corpus_manifest=MANIFEST, guidelines=self.DOCS
        )

    def test_final_guideline_has_no_warning(self) -> None:
        assert "⚠" not in self._render("Lignes directrices art. 5, cas prohibited-practices#5")

    def test_no_source_no_warning(self) -> None:
        assert "⚠" not in self._render("")

    def test_draft_guideline_warning(self) -> None:
        text = self._render(
            "Draft (draft-high-risk-annex-iii), p. 7, case draft-high-risk-annex-iii#2"
        )
        assert "⚠ projet de lignes directrices" in text
        assert "extrait automatiquement" not in text

    def test_automatic_case_warning(self) -> None:
        text = self._render("Draft, p. 12, cas draft-high-risk-annex-iii#s14")
        assert "⚠ cas extrait automatiquement" in text
        assert "⚠ projet de lignes directrices" in text

    def test_source_warnings_function(self) -> None:
        from aiact.evaluation.review import source_warnings

        assert source_warnings("cas prohibited-practices#s3", self.DOCS) == [
            "cas extrait automatiquement (prohibited-practices#s3) : "
            "vérifier le passage dans le PDF"
        ]


class TestClassificationHeader:
    def test_header_shows_regime_and_expected(self) -> None:
        q = _q("g1", type="classification", regime_tested="high_risk_annex_iii",
               expected_risk=("minimal",))  # fmt: skip
        text = render_question(q, units=UNITS, corpus_manifest=MANIFEST)
        assert "régime testé high_risk_annex_iii" in text
        assert "réponse attendue minimal" in text


class TestCrossCheckDisplay:
    def test_review_shows_both_answers(self) -> None:
        from aiact.evaluation.gold import CrossCheck

        check = CrossCheck(
            checked_at="2026-12-23T10:00:00Z", checker="sous-agent IA neuf",
            blind_answer="Oui, c'est permis.", blind_units=("AIA:art6(1)",),
            answer_correct=False, units_minimal_sufficient=True, key_points_grounded=True,
            agreement=False, disagreement="Le vérificateur conclut à l'inverse.",
        )  # fmt: skip
        q = _q("g1", status="disputed", cross_checks=(check,))
        text = render_question(q, units=UNITS, corpus_manifest=MANIFEST)
        assert "CONTRE-VÉRIFICATION" in text
        assert "Oui, c'est permis." in text
        assert "Le vérificateur conclut à l'inverse." in text

    def test_review_shows_every_pass(self) -> None:
        from dataclasses import replace

        from aiact.evaluation.gold import CrossCheck

        first = CrossCheck(
            checked_at="2026-12-23T10:00:00Z", checker="sous-agent IA neuf",
            blind_answer="Première réponse.", answer_correct=True,
            units_minimal_sufficient=False, key_points_grounded=True,
            agreement=False, disagreement="Unité manquante.",
        )  # fmt: skip
        second = replace(first, blind_answer="Seconde réponse.", units_minimal_sufficient=True,
                         agreement=True, disagreement="")  # fmt: skip
        q = _q("g1", status="cross_checked", cross_checks=(first, second))
        text = render_question(q, units=UNITS, corpus_manifest=MANIFEST)
        assert "CONTRE-VÉRIFICATION n° 1" in text and "CONTRE-VÉRIFICATION n° 2" in text
        assert "Première réponse." in text and "Seconde réponse." in text

    def test_disputed_questions_are_proposed_by_default(self, tmp_path: Path) -> None:
        from aiact.evaluation.review import DEFAULT_STATUSES

        assert DEFAULT_STATUSES == ("draft", "disputed")
