"""T-21, vérification g : ordre des passages pgvector contre la matrice mesurée."""

from aiact.evaluation.t21_check import compare_orders


def test_identical_orders() -> None:
    out = compare_orders({"q1": ["a", "b", "c"]}, {"q1": ["a", "b", "c"]})
    assert out == {"n": 1, "identical": 1, "differences": []}


def test_first_difference_is_reported() -> None:
    out = compare_orders({"q1": ["a", "b", "c"], "q2": ["x"]}, {"q1": ["a", "c", "b"], "q2": ["x"]})
    assert out["identical"] == 1
    assert out["differences"] == [
        {
            "question_id": "q1",
            "position": 1,
            "matrix": ["b", "c"],
            "pgvector": ["c", "b"],
            "same_set": True,
        }
    ]
