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
