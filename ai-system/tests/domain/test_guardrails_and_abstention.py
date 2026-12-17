"""Tests du garde-fou (repris du dépôt de référence) et de l'abstention bilingue."""

import pytest

from aiact.domain.abstention import ABSTENTION_TEXTS, abstention_text, is_abstention
from aiact.domain.guardrails import BasicGuardrail, create_guardrail


class TestBasicGuardrail:
    def test_accepts_normal_text(self) -> None:
        assert BasicGuardrail(max_length=100).check("Qu'est-ce qu'un système d'IA ?") == (True, "")

    def test_rejects_empty_text(self) -> None:
        ok, reason = BasicGuardrail(max_length=100).check("")
        assert ok is False
        assert reason != ""

    def test_rejects_whitespace_only_text(self) -> None:
        ok, _ = BasicGuardrail(max_length=100).check("   \n\t  ")
        assert ok is False

    def test_rejects_text_over_max_length(self) -> None:
        ok, reason = BasicGuardrail(max_length=10).check("a" * 11)
        assert ok is False
        assert "10" in reason

    def test_accepts_text_at_exactly_max_length(self) -> None:
        ok, _ = BasicGuardrail(max_length=10).check("a" * 10)
        assert ok is True


class TestCreateGuardrail:
    def test_creates_from_config(self) -> None:
        guardrail = create_guardrail({"max_length": 50})
        assert guardrail.check("a" * 51)[0] is False

    def test_missing_max_length_raises(self) -> None:
        with pytest.raises(KeyError):
            create_guardrail({})


class TestAbstention:
    def test_texts_by_language(self) -> None:
        assert abstention_text("fr") == ABSTENTION_TEXTS["fr"]
        assert abstention_text("en") == ABSTENTION_TEXTS["en"]

    def test_unknown_language_falls_back_to_french(self) -> None:
        assert abstention_text("de") == ABSTENTION_TEXTS["fr"]

    @pytest.mark.parametrize("language", ["fr", "en"])
    def test_detected_in_both_languages_even_inside_text(self, language: str) -> None:
        assert is_abstention(f"Désolé. {ABSTENTION_TEXTS[language].upper()}")

    def test_normal_answer_is_not_abstention(self) -> None:
        assert not is_abstention("L'article 5 interdit certaines pratiques [AIA:art5(1)].")
