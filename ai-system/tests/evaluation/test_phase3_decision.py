"""Phase 3 : score sans juge (règle de secours), garde-fous et règle de décision."""

import pytest

from aiact.evaluation.answers import citation_metrics
from aiact.evaluation.phase3_decision import (
    check_guardrails,
    decide,
    fallback_score,
    pair_metrics,
)

P = [
    {"units": ["AIA:art6(2)"], "text": "a"},
    {"units": ["AIA:art5(1)(c)"], "text": "b"},
    {"units": ["AIA:rec12"], "text": "c"},
]


def test_citation_f1_article_level_recitals_excluded() -> None:
    gold = ["AIA:art6(3)", "AIA:art5(1)", "AIA:rec12"]
    assert citation_metrics("x [1] [3]", P, gold)["citation_f1"] == pytest.approx(2 / 3)
    assert citation_metrics("x [1][2]", P, gold)["citation_f1"] == 1.0
    assert citation_metrics("x [3]", P, gold)["citation_f1"] == 0.0  # considérants seuls
    assert citation_metrics("sans citation", P, gold)["citation_f1"] == 0.0


def test_fallback_score_cases() -> None:
    assert fallback_score({"refused": True}, in_corpus=False, qtype="out_of_corpus") == 1.0
    assert fallback_score({"refused": False}, in_corpus=False, qtype="out_of_corpus") == 0.0
    assert fallback_score({"refused": True}, in_corpus=True, qtype="factual") == 0.0
    m = {"refused": False, "citation_f1": 0.5, "classification_correct": True}
    assert fallback_score(m, in_corpus=True, qtype="factual") == 0.5
    assert fallback_score(m, in_corpus=True, qtype="classification") == 0.75
    m2 = {**m, "classification_correct": False}
    assert fallback_score(m2, in_corpus=True, qtype="classification") == 0.25


def _row(qtype: str, metrics: dict, **kw) -> dict:
    return {
        "type": qtype,
        "metrics": metrics,
        "cost": 0.001,
        "latency": 2.0,
        "stop_reason": "end_turn",
        "expected_risk": kw.pop("expected_risk", []),
        **kw,
    }


def test_pair_metrics_and_guardrails() -> None:
    rows = [
        _row("out_of_corpus", {"refused": True, "refusal": "full"}),
        _row("out_of_corpus", {"refused": False, "refusal": "partial"}),
        _row("factual", {"refused": True, "refusal": "full"}),
        _row(
            "factual",
            {"refused": False, "refusal": "answer", "citations_valid": True},
            stop_reason="max_tokens",
        ),
        _row(
            "classification",
            {
                "refused": False,
                "refusal": "answer",
                "citations_valid": False,
                "classification": "high_risk",
            },
            expected_risk=["high_risk"],
        ),
    ]
    m = pair_metrics(rows, n_resamples=200, seed=1)
    assert m["correct_refusal"] == 0.5 and m["false_refusal"] == pytest.approx(1 / 3)
    assert m["partial_refusal"] == 0.2 and m["citations_valid"] == 0.5
    assert m["truncated"] == 0.2 and m["macro_f1"] == 1.0
    assert m["cost_per_1000"] == pytest.approx(1.0) and m["latency_median"] == 2.0
    guards = [
        {"metric": "correct_refusal", "min": 0.8},
        {"metric": "false_refusal", "max": 0.15},
        {
            "metric": "classification_macro_f1",
            "exclude_if_ci_high_below": 0.5,
            "flag_if_below": 0.5,
        },
    ]
    violations, flags = check_guardrails(m, guards)
    assert violations == ["correct_refusal", "false_refusal"] and flags == []
    low = {**m, "macro_f1": 0.3, "macro_f1_ci": [0.1, 0.45]}
    assert check_guardrails(low, guards[2:]) == (["classification_macro_f1"], [])
    mid = {**m, "macro_f1": 0.4, "macro_f1_ci": [0.2, 0.7]}
    assert check_guardrails(mid, guards[2:]) == ([], ["classification_macro_f1"])


def test_decide_tie_needs_non_significant_and_small_gap() -> None:
    base = [0.5, 0.6, 0.7, 0.4] * 10
    scores = {"a": base, "b": [x - 0.01 for x in base], "c": [x - 0.2 for x in base]}
    keys = {"a": (0.10, 2.0), "b": (0.05, 1.0), "c": (0.0, 0.1)}
    rule = {"alpha": 0.05, "n_resamples": 500, "seed": 1, "tie_max_diff": 0.03}
    d = decide(scores, keys, {}, rule)
    assert d["best"] == "a"
    # b : écart constant 0,01 -> significatif (Wilcoxon) -> pas d'égalité
    assert d["winner"] == "a" and "b" not in d["tied"]
    noisy = {"a": base, "b": base[1:] + base[:1]}  # même moyenne, non significatif
    d2 = decide(noisy, {"a": (0.10, 2.0), "b": (0.05, 1.0)}, {}, rule)
    assert set(d2["tied"]) == {"a", "b"} and d2["winner"] == "b"  # moins de refus à tort
    d3 = decide(scores, keys, {"a": ["false_refusal"]}, rule)
    assert d3["best"] == "b" and d3["excluded"] == {"a": ["false_refusal"]}
