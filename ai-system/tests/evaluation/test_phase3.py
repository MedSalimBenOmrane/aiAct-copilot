import pytest

from aiact.domain.models import Chunk
from aiact.evaluation import phase3
from aiact.evaluation.answers import is_refusal, parse_citations
from aiact.evaluation.phase3 import (
    build_user_prompt,
    context_passages,
    estimate_answer_cost,
    format_passages,
    freeze_digest,
    load_protocol,
)


def _c(i: str, n: int) -> Chunk:
    return Chunk(id=i, text=f"texte {i}", source="AIA", n_tokens=n, units=(i,))


def test_context_keeps_whole_passages_in_rank_order_within_budget() -> None:
    cmap = {"a": _c("a", 1500), "b": _c("b", 2000), "c": _c("c", 800), "d": _c("d", 100)}
    assert [c.id for c in context_passages(["b", "a", "c", "d"], cmap, 4000)] == ["b", "a"]


def test_passages_are_numbered_from_one() -> None:
    assert format_passages([_c("a", 1), _c("b", 1)]) == "[1] texte a\n\n[2] texte b"


def test_user_prompt_template() -> None:
    out = build_user_prompt("P:\n{passages}\nQ: {question}", "Quoi ?", [_c("a", 1)])
    assert out == "P:\n[1] texte a\nQ: Quoi ?"


def test_citations_in_order_with_groups_and_ranges() -> None:
    assert parse_citations("Oui [2]. Et [1][3], voir [2, 4].") == [2, 1, 3, 2, 4]
    assert parse_citations("art. 5 du règlement, sans citation") == []


def test_refusal_is_the_fixed_sentence() -> None:
    sentence = "Les passages fournis ne permettent pas de répondre à cette question."
    assert is_refusal(
        "  les passages fournis ne permettent pas de répondre à cette question. "
        "Il manque l'article 6.",
        sentence,
    )
    assert not is_refusal("Oui [1].", sentence)


def test_freeze_digest_is_order_independent_and_content_sensitive() -> None:
    a = {"q1": {"ids": ["x"]}, "q2": {"ids": ["y"]}}
    b = {"q2": {"ids": ["y"]}, "q1": {"ids": ["x"]}}
    assert freeze_digest(a) == freeze_digest(b)
    assert freeze_digest(a) != freeze_digest({"q1": {"ids": ["x", "z"]}, "q2": {"ids": ["y"]}})


def test_answer_cost() -> None:
    # 5000 tokens d'entrée, 400 de sortie, 0,10 $ / 0,50 $ par million
    assert estimate_answer_cost(5000, 400, 0.10, 0.50) == pytest.approx(0.0007)


def test_protocol_is_unlocked_with_both_prompts_and_no_candidate_chosen() -> None:
    proto = load_protocol()
    assert proto["phase"] == "phase3_generation"
    assert proto["split"] == "dev"
    assert set(proto["prompts"]) == {"A_libre", "B_strict"}
    for p in proto["prompts"].values():
        assert p["system"].strip()
    assert "{passages}" in proto["user_template"] and "{question}" in proto["user_template"]
    refusal = proto["refusal_sentence"]
    assert refusal in proto["prompts"]["B_strict"]["system"]
    names = {m["name"] for m in proto["catalog"]}
    assert {c["catalog"] for c in proto["candidates"]} <= names
    assert proto["judge"]["model"] in names and proto["judge"]["temperature"] == 0.0
    families = {m["name"]: m["family"] for m in proto["catalog"]}
    judge_family = families[proto["judge"]["model"]]
    assert all(families[c["catalog"]] != judge_family for c in proto["candidates"])
    lock = phase3.PROTOCOL_PATH.with_suffix(".lock.json")
    if lock.exists():  # verrouillé : l'empreinte doit correspondre au YAML
        import json

        assert json.loads(lock.read_text("utf-8"))["protocol_hash"] == phase3.protocol_hash(proto)


def test_catalog_is_eu_only() -> None:
    for m in load_protocol()["catalog"]:
        assert m["region"] in {"eu-central-1", "eu-west-1", "eu-west-3", "eu-north-1"}
        assert m["input_per_mtok"] > 0 and m["output_per_mtok"] > 0


def test_score_answer_in_corpus_classification() -> None:
    from aiact.evaluation.phase3 import score_answer

    passages = [{"units": ["AIA:art6(3)"]}, {"units": ["RGPD:art4(1)"]}]
    judge = {"faithfulness": 1.0, "coverage": 0.5}
    m = score_answer(
        "Oui [1].\nClassification : haut risque",
        passages,
        units=["AIA:art6(2)"],
        qtype="classification",
        expected_risk=["high_risk"],
        judge=judge,
        refusal_sentence="Les passages fournis ne permettent pas.",
        weights={"coverage": 0.4, "faithfulness": 0.4, "citation_precision": 0.2},
    )
    assert m["refused"] is False and m["classification"] == "high_risk"
    assert m["classification_correct"] is True
    assert m["composite"] == pytest.approx(0.4 * 0.5 + 0.4 * 1.0 + 0.2 * 1.0)


SENTENCE = "Les passages fournis ne permettent pas de répondre à cette question."


def test_score_answer_refusals() -> None:
    from aiact.evaluation.phase3 import score_answer

    kw = {
        "refusal_sentence": "Les passages fournis ne permettent pas.",
        "judge": None,
        "weights": {"coverage": 0.4, "faithfulness": 0.4, "citation_precision": 0.2},
    }
    out = score_answer(
        "Les passages fournis ne permettent pas.",
        [],
        units=[],
        qtype="out_of_corpus",
        expected_risk=[],
        **kw,
    )
    assert out["refused"] is True and out["correct_refusal"] is True and out["composite"] is None
    wrong = score_answer(
        "Les passages fournis ne permettent pas.",
        [],
        units=["AIA:art5"],
        qtype="factual",
        expected_risk=[],
        **kw,
    )
    assert wrong["false_refusal"] is True and wrong["composite"] == 0.0


def test_trial_questions_one_of_each_type() -> None:
    from aiact.evaluation.phase3 import trial_questions

    qs = {
        "g003": {"type": "factual"},
        "g001": {"type": "classification"},
        "g002": {"type": "out_of_corpus"},
        "g000": {"type": "factual"},
    }
    assert trial_questions(qs) == ["g000", "g001", "g002"]


def test_prompts_ask_for_the_classification_line() -> None:
    for p in load_protocol()["prompts"].values():
        assert (
            "Classification :" in p["system"]
            and "pas un modèle d'IA à usage général" in p["system"]
        )


def test_partial_refusal_is_judged_in_corpus_and_wrong_out_of_corpus() -> None:
    from aiact.evaluation.phase3 import score_answer

    sentence = "Les passages fournis ne permettent pas de répondre à cette question."
    text = sentence + " Toutefois, l'article 5 interdit cela [1]. Et encore [1]."
    w = {"coverage": 0.4, "faithfulness": 0.4, "citation_precision": 0.2}
    m = score_answer(
        text,
        [{"units": ["AIA:art5(1)"]}],
        units=["AIA:art5(1)"],
        qtype="factual",
        expected_risk=[],
        judge={"faithfulness": 1.0, "coverage": 1.0},
        refusal_sentence=sentence,
        weights=w,
    )
    assert m["refusal"] == "partial" and m["partial_refusal"] is True
    assert m["false_refusal"] is False and m["composite"] == pytest.approx(1.0)
    oc = score_answer(
        text,
        [{"units": ["AIA:art5(1)"]}],
        units=[],
        qtype="out_of_corpus",
        expected_risk=[],
        judge=None,
        refusal_sentence=sentence,
        weights=w,
    )
    assert oc["correct_refusal"] is False and oc["partial_refusal"] is True


def test_lock_refuses_a_changed_protocol(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(phase3, "LOCK_PATH", tmp_path / "p.lock.json")
    proto = {"phase": "phase3_generation", "x": 1}
    phase3.write_lock(proto, gold_hash="g", passages_sha256="p")
    phase3.check_lock(proto)
    with pytest.raises(RuntimeError):
        phase3.check_lock({**proto, "x": 2})
    with pytest.raises(RuntimeError):
        phase3.write_lock({**proto, "x": 2}, gold_hash="g", passages_sha256="p")


def test_run_requires_a_lock(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(phase3, "LOCK_PATH", tmp_path / "absent.lock.json")
    with pytest.raises(RuntimeError):
        phase3.check_lock({"phase": "phase3_generation"})


def test_unrequested_classification_is_measured() -> None:
    from aiact.evaluation.phase3 import score_answer

    kw = dict(
        units=["AIA:art5(1)"],
        expected_risk=[],
        judge=None,
        refusal_sentence=SENTENCE,
        weights={"coverage": 1.0},
    )
    text = "Réponse [1].\nClassification : interdit"
    passages = [{"units": ["AIA:art5(1)"], "text": "t"}]
    assert score_answer(text, passages, qtype="factual", **kw)["unrequested_classification"]
    assert not score_answer(text, passages, qtype="classification", **kw)[
        "unrequested_classification"
    ]
    assert not score_answer("Réponse [1].", passages, qtype="factual", **kw)[
        "unrequested_classification"
    ]
