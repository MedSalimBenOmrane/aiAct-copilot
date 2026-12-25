"""Phase 2b : fenêtre interactive du reranker (règle écrite avant les scores)."""

import pytest

from aiact.domain.models import Chunk
from aiact.evaluation.phase2b import (
    choose_window,
    latency_summary,
    rank_window,
    significance_vs_none,
)


def _chunks(sizes: list[int]) -> dict[str, Chunk]:
    return {
        f"c{i}": Chunk(id=f"c{i}", text="", source="AIA", n_tokens=n, units=())
        for i, n in enumerate(sizes)
    }


def test_rank_window_is_a_prefix_reordered_by_cached_scores() -> None:
    cmap = _chunks([100, 100, 100, 100])
    retrieved = ["c0", "c1", "c2", "c3"]
    scores = {"c0": 0.1, "c1": 0.9, "c2": 0.5, "c3": 2.0}
    assert rank_window(retrieved, scores, cmap, tokens=300, max_n=200) == ["c1", "c2", "c0"]
    assert rank_window(retrieved, None, cmap, tokens=300, max_n=200) == ["c0", "c1", "c2"]


def test_rank_window_ties_keep_retrieval_order() -> None:
    cmap = _chunks([10, 10, 10])
    assert rank_window(
        ["c2", "c0", "c1"], {"c0": 1.0, "c1": 1.0, "c2": 1.0}, cmap, tokens=100, max_n=200
    ) == ["c2", "c0", "c1"]


def test_choose_window_largest_under_p95() -> None:
    p95 = {5000: 0.9, 6000: 1.2, 8000: 2.1, 10000: 3.0, 12000: 3.4, 19000: 6.0}
    assert choose_window(p95, max_s=3.0) == 10000  # <= 3 s inclus
    assert choose_window({5000: 3.2, 19000: 9.0}, max_s=3.0) is None


def test_latency_summary() -> None:
    out = latency_summary([0.1] * 19 + [1.0])
    assert out["median_s"] == pytest.approx(0.1)
    assert out["p95_s"] == pytest.approx(0.145)
    assert out["n"] == 20


def test_against_none_requires_positive_and_significant() -> None:
    base = [0.5, 0.6, 0.7, 0.4, 0.55] * 6
    better = [b + 0.1 for b in base]
    worse = [b - 0.1 for b in base]
    noisy = [b + d for b, d in zip(base, [0.02, -0.02, 0.01, -0.01, 0.0] * 6, strict=True)]
    assert significance_vs_none(better, base, alpha=0.05, n_resamples=500, seed=0)["significant"]
    assert not significance_vs_none(worse, base, alpha=0.05, n_resamples=500, seed=0)["significant"]
    r = significance_vs_none(noisy, base, alpha=0.05, n_resamples=500, seed=0)
    assert not r["significant"] and {"diff", "low", "high", "p_value"} <= set(r)
