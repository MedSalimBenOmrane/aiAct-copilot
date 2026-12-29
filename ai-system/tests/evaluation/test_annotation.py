import collections

import pytest

from aiact.evaluation.annotation import judge_labels, kappa_report, render_html, select_items

MODELS = ["ministral-3-14b", "nova-2-lite", "gemma-4-31b"]


def _answers():
    out = []
    for m in MODELS:
        for p in ("A_libre", "B_strict"):
            for i in range(8):
                out.append(
                    {
                        "model": m,
                        "prompt": p,
                        "question_id": f"g{i:03d}",
                        "question": f"Question {i}",
                        "answer": f"Réponse numéro {i}",
                        "passages": [{"text": "extrait"}],
                        "key_points": ["k"],
                        "judge": {
                            "faithfulness": 1.0 if i % 2 else 0.5,
                            "coverage": 1.0 if i % 3 else 0.0,
                        },
                    }
                )
    return out


def test_ten_per_model_split_between_prompts() -> None:
    items, key = select_items(_answers(), per_model=10, seed=1)
    assert len(items) == 30 and len(key) == 30
    by = collections.Counter((key[i["id"]]["model"], key[i["id"]]["prompt"]) for i in items)
    assert set(by.values()) == {5}


def test_page_is_blind() -> None:
    items, _ = select_items(_answers(), per_model=10, seed=1)
    html = render_html(items)
    for secret in [*MODELS, "A_libre", "B_strict", "faithfulness", "coverage", "judge"]:
        assert secret not in html
    assert "Question" in html and html.count('name="faithful-') == 60  # oui/non × 30


def test_judge_labels_are_binary() -> None:
    assert judge_labels({"faithfulness": 1.0, "coverage": 0.5}) == {
        "faithful": True,
        "complete": False,
    }
    # refus : aucune affirmation -> fidèle ; pas d'élément attendu -> non noté
    assert judge_labels({"faithfulness": None, "coverage": None}) == {
        "faithful": True,
        "complete": None,
    }


def test_kappa_report() -> None:
    key = {
        "r1": {"judge": {"faithful": True, "complete": True}},
        "r2": {"judge": {"faithful": False, "complete": False}},
        "r3": {"judge": {"faithful": True, "complete": None}},
        "r4": {"judge": {"faithful": False, "complete": True}},
    }
    human = {
        "r1": {"faithful": True, "complete": True},
        "r2": {"faithful": False, "complete": False},
        "r3": {"faithful": True, "complete": True},
        "r4": {"faithful": False, "complete": True},
    }
    rep = kappa_report(human, key, min_kappa=0.6)
    assert rep["faithful"]["kappa"] == pytest.approx(1.0) and rep["faithful"]["n"] == 4
    assert rep["complete"]["n"] == 3  # r3 sans élément attendu
    assert rep["passed"] is True


def test_half_good_half_bad_according_to_the_judge() -> None:
    _, key = select_items(_answers(), per_model=10, seed=3)
    good = sum(v["judge"]["faithful"] and v["judge"]["complete"] is not False for v in key.values())
    assert good == 15


def test_full_refusals_without_judge_are_not_sampled() -> None:
    answers = _answers()
    for a in answers[:2]:
        a["judge"] = {}
    _, key = select_items(answers, per_model=10, seed=3)
    assert all(v["judge"] is not None for v in key.values())
    assert not {(a["model"], a["prompt"], a["question_id"]) for a in answers[:2]} & {
        (v["model"], v["prompt"], v["question_id"]) for v in key.values()
    }


def test_cited_extracts_first_then_the_rest_folded() -> None:
    answers = _answers()
    for a in answers:
        a["answer"] = "Réponse [2]."
        a["passages"] = [{"text": "premier"}, {"text": "deuxième"}]
    items, _ = select_items(answers, per_model=10, seed=1)
    html = render_html(items)
    assert html.index("deuxième") < html.index("premier")
    assert "Importer" in html  # reprise : import d'un export précédent


def test_kappa_report_gives_raw_agreement_and_intervals() -> None:
    key = {f"r{i}": {"judge": {"faithful": i % 2 == 0, "complete": i % 3 == 0}} for i in range(30)}
    human = {
        f"r{i}": {"faithful": i % 2 == 0 if i != 1 else True, "complete": i % 3 == 0}
        for i in range(30)
    }
    rep = kappa_report(human, key, min_kappa=0.6)
    f = rep["faithful"]
    assert f["agreement"] == pytest.approx(29 / 30)
    assert f["agreement_ci"][0] < 29 / 30 < f["agreement_ci"][1]
    assert f["kappa_ci"][0] <= f["kappa"] <= f["kappa_ci"][1]


# --- Lot 2 : notes par affirmation et par élément attendu -------------------------------


def _detail_item(rid: str) -> dict:
    return {
        "id": rid,
        "question": "Q ?",
        "answer": "Réponse [1].",
        "passages": ["extrait un", "extrait deux"],
        "cited": [1],
        "key_points": ["élément A", "élément B"],
        "claims": ["Affirmation une.", "Affirmation deux."],
    }


def test_detail_page_shows_instructions_and_claims_without_verdict() -> None:
    from aiact.evaluation.annotation import render_detail_html

    page = render_detail_html([_detail_item("r01")], "CONSIGNE-X\n- point")
    assert page.index("CONSIGNE-X") < page.index('id="r01"')
    assert "Affirmation une." in page and 'name="claims-r01-1"' in page
    assert 'name="key_points-r01-0"' in page
    for word in ("supported", "present", "evidence", "judge", "unproven"):
        assert word not in page


def test_detail_kappa_pools_units_and_bootstraps_answers() -> None:
    from aiact.evaluation.annotation import detail_kappa_report

    key = {
        "r01": {"claims": [True, False], "key_points": [True, True]},
        "r02": {"claims": [True, True, False], "key_points": [False, True]},
        "r03": {"claims": [False], "key_points": [False]},
    }
    same = {
        r: {u: {str(i): v for i, v in enumerate(key[r][u])} for u in ("claims", "key_points")}
        for r in key
    }
    rep = detail_kappa_report(same, key, min_kappa=0.6, seed=1)
    assert rep["claims"]["n"] == 6 and rep["claims"]["kappa"] == 1.0
    assert rep["key_points"]["n"] == 5 and rep["passed"]
    assert rep["answer_level"]["faithful"]["n"] == 3 and rep["missing"] == []
    flipped = {r: {u: {i: not v for i, v in d.items()} for u, d in same[r].items()} for r in same}
    bad = detail_kappa_report(flipped, key, min_kappa=0.6, seed=1)
    assert bad["claims"]["kappa"] < 0 and not bad["passed"]
    partial = {"r01": same["r01"], "r02": {"claims": {"0": True}, "key_points": {}}}
    assert detail_kappa_report(partial, key, min_kappa=0.6)["missing"] == ["r02", "r03"]
