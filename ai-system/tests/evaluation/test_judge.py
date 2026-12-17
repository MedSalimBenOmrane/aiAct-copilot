"""Tests du juge LLM, du cache LLM et de la calibration (kappa de Cohen)."""

import json
from pathlib import Path

import pytest

from aiact.adapters.llm.cached import CachedLLM
from aiact.cache import JsonCache
from aiact.domain.models import Generation
from aiact.evaluation.judge import (
    Judge,
    JudgeParseError,
    calibrate,
    cohen_kappa,
    model_family,
    same_family_warnings,
)


class RuleLLM:
    """Double du port LLM : répond selon des règles simples, compte les appels."""

    def __init__(self, claims: list[str]) -> None:
        self.claims = claims
        self.calls = 0

    def generate(self, system: str, prompt: str) -> Generation:
        self.calls += 1
        if "affirmations" in system:
            text = json.dumps({"claims": self.claims})
        else:
            # « soutenu » si l'affirmation/élément contient « interdit ».
            target = prompt.rsplit(":", 1)[-1]
            text = '```json\n{"verdict": "%s"}\n```' % ("yes" if "interdit" in target else "no")
        return Generation(text=text, model="judge-x", input_tokens=10, output_tokens=2)


class TestJudge:
    def test_faithfulness(self) -> None:
        judge = Judge(RuleLLM(["La notation sociale est interdite.", "Elle date de 1990."]))
        assert judge.faithfulness("...", ["contexte"]) == 0.5

    def test_no_claims_gives_none(self) -> None:
        assert Judge(RuleLLM([])).faithfulness("Information non trouvée.", ["c"]) is None

    def test_answer_correctness(self) -> None:
        judge = Judge(RuleLLM([]))
        assert judge.answer_correctness("...", ["c'est interdit", "autre point"]) == 0.5
        assert judge.answer_correctness("...", []) is None

    @pytest.mark.parametrize(
        "bad", ["pas de json", '{"verdict": "maybe"}', "{invalide}", '{"claims": "x"}']
    )
    def test_strict_parsing(self, bad: str) -> None:
        class BadLLM:
            def generate(self, system: str, prompt: str) -> Generation:
                return Generation(text=bad, model="m")

        judge = Judge(BadLLM())
        with pytest.raises(JudgeParseError):
            judge.key_point_covered("a", "b") if "claims" not in bad else judge.extract_claims("a")


class TestCachedLLM:
    def test_second_call_is_free_and_salt_separates(self, tmp_path: Path) -> None:
        inner = RuleLLM(["x"])
        cached = CachedLLM(inner, JsonCache(tmp_path, "llm"), model_id="judge-x")
        first = cached.generate("sys", "p")
        second = cached.generate("sys", "p")
        assert first == second
        assert inner.calls == 1
        assert (cached.hits, cached.misses) == (1, 1)
        assert second.input_tokens == 10  # le coût d'origine reste connu

        cached.with_salt("rep1").generate("sys", "p")
        assert inner.calls == 2


class TestCalibration:
    def test_kappa_known_value(self) -> None:
        # po = 0.75, pe = 0.5 → kappa = 0.5
        assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)

    def test_kappa_perfect_and_chance(self) -> None:
        assert cohen_kappa(["y", "n", "y"], ["y", "n", "y"]) == 1.0
        assert cohen_kappa(["y", "y"], ["y", "y"]) == 1.0
        assert cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]) == pytest.approx(0.0)

    def test_calibrate_threshold_and_min_n(self) -> None:
        human = [1, 0] * 15
        good = calibrate(human, human)
        assert good.passed and good.n == 30 and good.agreement == 1.0
        noisy = [1 - h if i % 3 == 0 else h for i, h in enumerate(human)]
        assert not calibrate(human, noisy).passed
        with pytest.raises(ValueError, match="30"):
            calibrate(human[:10], human[:10])


class TestFamily:
    @pytest.mark.parametrize(
        ("model", "family"),
        [
            ("claude-sonnet-5-5", "claude"),
            ("eu.anthropic.claude-haiku-5-5", "claude"),
            ("mistral/mistral-large-latest", "mistral"),
            ("gpt-5-mini", "gpt"),
        ],
    )
    def test_family(self, model: str, family: str) -> None:
        assert model_family(model) == family

    def test_warnings(self) -> None:
        warnings = same_family_warnings("claude-opus-5-5", ["claude-haiku-5-5", "gpt-5"])
        assert len(warnings) == 1 and "claude-haiku-5-5" in warnings[0]
