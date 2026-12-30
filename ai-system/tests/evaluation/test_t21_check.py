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


# ------------------------------------------------------------------ G2 : fenêtres du reranker
def _chunks(n: int, source=lambda i: "AIA" if i % 2 else "RGPD"):
    from aiact.domain.models import Chunk

    return {f"c{i}": Chunk(f"c{i}", "t", source(i), 300, ()) for i in range(n)}


def test_g2_identical_windows_choose_pgvector() -> None:
    from aiact.evaluation.t21_check import decide_g2, g2_compare

    lists = {"q1": {"base": (["c0", "c1", "c2"], ["c0", "c1", "c2"])}}
    wins = {("q1", "simple"): (["c0", "c1"], ["c0", "c1"])}
    out = g2_compare(wins, lists, score=lambda qid, lst, cid: 0.0)
    assert out["identical"] == 1 and decide_g2(out) == "pgvector"


def test_g2_reordered_tie_is_accepted_and_noted() -> None:
    from aiact.evaluation.t21_check import decide_g2, g2_compare

    scores = {"c0": 0.9, "c1": 0.5, "c2": 0.5 + 5e-8}
    lists = {"q1": {"base": (["c0", "c2", "c1"], ["c0", "c1", "c2"])}}
    wins = {("q1", "simple"): (["c0", "c2", "c1"], ["c0", "c1", "c2"])}
    out = g2_compare(wins, lists, score=lambda qid, lst, cid: scores[cid])
    assert out["reordered_ties"] == [("q1", "simple")] and decide_g2(out) == "pgvector"


def test_g2_reordered_without_tie_or_changed_set_falls_back() -> None:
    from aiact.evaluation.t21_check import decide_g2, g2_compare

    scores = {"c0": 0.9, "c1": 0.5, "c2": 0.4}
    lists = {"q1": {"base": (["c0", "c2", "c1"], ["c0", "c1", "c2"])}}
    reordered = {("q1", "simple"): (["c0", "c2", "c1"], ["c0", "c1", "c2"])}
    out = g2_compare(reordered, lists, score=lambda qid, lst, cid: scores[cid])
    assert out["reordered_not_tie"] == [("q1", "simple")] and decide_g2(out) == "fallback"
    changed = {("q1", "simple"): (["c0", "c1"], ["c0", "c2"])}
    out = g2_compare(changed, lists, score=lambda qid, lst, cid: scores[cid])
    assert out["set_changed"] == [("q1", "simple")] and decide_g2(out) == "fallback"


def test_g2_windows_follow_the_agent_rules() -> None:
    """Vecteurs simulés : fenêtres simple et par règlement construites comme l'agent."""
    import numpy as np

    from aiact.evaluation.t21_check import cross_windows, simple_window

    cmap = _chunks(40)
    rng = np.random.default_rng(0)
    ids = list(cmap)
    m = rng.normal(size=(40, 8)).astype(np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)

    def rank(v):
        s = m @ v
        return [ids[i] for i in np.lexsort((np.asarray(ids), -s))]

    base, extra = rank(m[0]), [rank(m[1]), rank(m[2])]
    w = simple_window(base, cmap, tokens=3000, max_n=200)
    assert w == base[:10]  # 10 passages de 300 tokens
    wins = cross_windows(base, extra, ["AIA", "RGPD"], cmap, tokens=1500, max_n=200)
    assert set(wins) == {"AIA", "RGPD"}
    assert all(cmap[i].source == act for act, ws in wins.items() for i in ws)
    assert all(len(ws) == 5 for ws in wins.values())
