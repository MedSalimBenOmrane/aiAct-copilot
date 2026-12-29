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


# --- Juge groupé (phase 3) ------------------------------------------------------


class _OneShot:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, prompt: str):
        from aiact.domain.models import Generation

        self.calls.append((system, prompt))
        return Generation(text=self.text, model="judge", input_tokens=1, output_tokens=1)


def test_grouped_judge_one_call_one_verdict_per_claim() -> None:
    from aiact.evaluation.judge import GroupedJudge

    llm = _OneShot(
        '{"claims": [{"text": "A", "supported": true}, '
        '{"text": "B", "supported": false}], "key_points": [true, false, true]}'
    )
    out = GroupedJudge(llm).evaluate("réponse", ["extrait 1", "extrait 2"], ["k1", "k2", "k3"])
    assert len(llm.calls) == 1
    assert "[2] extrait 2" in llm.calls[0][1] and "3. k3" in llm.calls[0][1]
    assert out["faithfulness"] == 0.5
    assert out["coverage"] == pytest.approx(2 / 3)
    assert [c["supported"] for c in out["claims"]] == [True, False]


def test_grouped_judge_no_claims_and_no_key_points() -> None:
    from aiact.evaluation.judge import GroupedJudge

    out = GroupedJudge(_OneShot('{"claims": [], "key_points": []}')).evaluate("refus", ["x"], [])
    assert out["faithfulness"] is None and out["coverage"] is None


def test_grouped_judge_rejects_wrong_key_point_count() -> None:
    from aiact.evaluation.judge import GroupedJudge, JudgeParseError

    with pytest.raises(JudgeParseError):
        GroupedJudge(_OneShot('{"claims": [], "key_points": [true]}')).evaluate(
            "r", ["x"], ["k1", "k2"]
        )


def test_cache_key_includes_generation_settings(tmp_path: Path) -> None:
    inner = _OneShot("x")
    cache = JsonCache(tmp_path, "llm")
    CachedLLM(inner, cache, model_id="m", params={"temperature": 0.0}).generate("s", "p")
    CachedLLM(inner, cache, model_id="m", params={"temperature": 0.0}).generate("s", "p")
    CachedLLM(inner, cache, model_id="m", params={"temperature": 1.0}).generate("s", "p")
    assert len(inner.calls) == 2


def test_cache_keeps_call_metadata(tmp_path: Path) -> None:
    inner = _OneShot("x")
    inner.last_cost, inner.last_latency, inner.last_reasoning_tokens = 0.01, 1.5, 7
    inner.last_stop_reason = "end_turn"
    cache = JsonCache(tmp_path, "llm")
    first = CachedLLM(inner, cache, model_id="m", params={})
    first.generate("s", "p")
    assert first.last_meta["cost"] == 0.01 and first.last_hit is False
    again = CachedLLM(inner, cache, model_id="m", params={})
    again.generate("s", "p")
    assert again.last_hit is True
    assert again.last_meta == {
        "cost": 0.01,
        "latency": 1.5,
        "reasoning_tokens": 7,
        "stop_reason": "end_turn",
    }


# --- Juge v2 : preuve citée pour chaque élément, une seule nouvelle demande ---------------


class _Script:
    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, prompt: str):
        from aiact.domain.models import Generation

        self.calls.append((system, prompt))
        return Generation(text=self.texts.pop(0), model="judge", input_tokens=1, output_tokens=1)


ANSWER = (
    "Le fournisseur doit notifier l'incident dans les meilleurs délais [2].\n"
    "Classification : haut risque"
)


def _v2(claims: list, kps: list) -> str:
    return json.dumps({"claims": claims, "key_points": kps}, ensure_ascii=False)


def test_v2_classification_line_is_not_sent_and_evidence_is_checked() -> None:
    from aiact.evaluation.judge import EvidenceJudge

    out = _v2(
        [{"text": "Le fournisseur notifie l'incident.", "supported": True}],
        [
            {"present": True, "evidence": "notifier l’incident dans les MEILLEURS délais"},
            {"present": True, "evidence": "sous 72 heures"},  # absent de la réponse
            {"present": True, "evidence": ""},  # sans passage
            {"present": False, "evidence": "Le fournisseur doit notifier"},
        ],
    )
    llm = _Script(out)
    v = EvidenceJudge(llm, "SYS").evaluate(ANSWER, ["a", "b"], ["k1", "k2", "k3", "k4"])
    assert "Classification" not in llm.calls[0][1] and llm.calls[0][0] == "SYS"
    assert v["key_points"] == [True, False, False, False]
    assert v["unproven"] == 2 and v["coverage"] == 0.25 and v["faithfulness"] == 1.0
    assert v["attempts"] == 1


def test_v2_evidence_with_ellipsis_and_markdown() -> None:
    from aiact.evaluation.judge import quoted_in

    text = "**Le fournisseur** doit notifier [2] l'incident, puis informer l'autorité."
    assert quoted_in("« Le fournisseur doit notifier l'incident … informer l'autorité »", text)
    assert not quoted_in("le déployeur doit notifier", text)
    assert not quoted_in("…", text)


def test_v2_one_retry_then_error() -> None:
    from aiact.evaluation.judge import EvidenceJudge, JudgeParseError

    good = _v2([], [{"present": False, "evidence": ""}])
    llm = _Script("pas du JSON", good)
    v = EvidenceJudge(llm, "SYS").evaluate("Réponse.", ["a"], ["k1"])
    assert v["attempts"] == 2 and v["faithfulness"] is None and v["coverage"] == 0.0
    assert llm.calls[1][1] != llm.calls[0][1]  # nouvelle demande, autre clé de cache
    with pytest.raises(JudgeParseError):
        EvidenceJudge(_Script("x", "y", good), "SYS").evaluate("Réponse.", ["a"], ["k1"])


def test_v2_evidence_tolerates_bracket_ellipsis_punctuation_and_cut_citation() -> None:
    from aiact.evaluation.judge import quoted_in

    text = (
        "« Sous-traitant » : la personne physique ou morale, l'autorité publique, qui traite.\n"
        "* Contexte : risques."
    )
    assert quoted_in(
        "« sous-traitant » : la personne physique ou morale [...] qui traite. [11", text
    )
    assert quoted_in("la personne physique ou morale […] qui traite", text)
    assert quoted_in("traite. Contexte risques", text)
    assert not quoted_in("la personne morale qui traite", text)
