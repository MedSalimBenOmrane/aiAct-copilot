import pytest

from aiact.domain.models import Chunk
from aiact.evaluation import phase3
from aiact.evaluation.phase3 import (
    build_user_prompt,
    context_passages,
    estimate_answer_cost,
    format_passages,
    freeze_digest,
    is_refusal,
    load_protocol,
    parse_citations,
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
    assert not (phase3.PROTOCOL_PATH.with_suffix(".lock.json")).exists()


def test_catalog_is_eu_only() -> None:
    for m in load_protocol()["catalog"]:
        assert m["region"] in {"eu-central-1", "eu-west-1", "eu-west-3", "eu-north-1"}
        assert m["input_per_mtok"] > 0 and m["output_per_mtok"] > 0
