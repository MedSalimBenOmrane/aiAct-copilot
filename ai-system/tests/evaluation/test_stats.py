"""Tests des statistiques (bootstrap, Wilcoxon, Holm, comparaison au meilleur)."""

import numpy as np
import pytest
from scipy.stats import wilcoxon

from aiact.evaluation.stats import (
    bootstrap_ci,
    compare_to_best,
    holm,
    paired_bootstrap_ci,
    wilcoxon_p,
)


class TestBootstrap:
    def test_ci_contains_mean_and_is_deterministic(self) -> None:
        x = np.random.default_rng(1).random(80)
        a = bootstrap_ci(x, n_resamples=2000, seed=3)
        b = bootstrap_ci(x, n_resamples=2000, seed=3)
        assert a == b
        assert a.low < a.mean < a.high
        assert a.mean == pytest.approx(x.mean())

    def test_ci_shrinks_with_more_questions(self) -> None:
        rng = np.random.default_rng(0)
        small = bootstrap_ci(rng.random(20), n_resamples=2000)
        large = bootstrap_ci(rng.random(500), n_resamples=2000)
        assert (large.high - large.low) < (small.high - small.low)

    def test_paired_identical_is_zero(self) -> None:
        x = np.linspace(0, 1, 30)
        ci = paired_bootstrap_ci(x, x, n_resamples=500)
        assert (ci.mean, ci.low, ci.high) == (0.0, 0.0, 0.0)

    def test_rejects_nan_and_mismatch(self) -> None:
        with pytest.raises(ValueError):
            bootstrap_ci([0.1, float("nan")])
        with pytest.raises(ValueError):
            paired_bootstrap_ci([1.0, 2.0], [1.0])
        with pytest.raises(ValueError):
            bootstrap_ci([])


class TestWilcoxonAndHolm:
    def test_matches_scipy(self) -> None:
        rng = np.random.default_rng(2)
        a, b = rng.random(40), rng.random(40)
        assert wilcoxon_p(a, b) == pytest.approx(wilcoxon(a, b, zero_method="zsplit").pvalue)

    def test_identical_gives_one(self) -> None:
        assert wilcoxon_p([1.0, 0.0, 1.0], [1.0, 0.0, 1.0]) == 1.0

    def test_holm_known_values(self) -> None:
        adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
        assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})

    def test_holm_bounded(self) -> None:
        assert holm({"a": 0.6, "b": 0.7}) == {"a": 1.0, "b": 1.0}


class TestCompareToBest:
    def test_clear_winner_and_tie(self) -> None:
        rng = np.random.default_rng(5)
        good = rng.uniform(0.7, 1.0, 60)
        tie = np.clip(good + rng.normal(0, 0.01, 60), 0, 1)
        bad = rng.uniform(0.0, 0.3, 60)
        best, comps = compare_to_best(
            {"good": good, "tie": tie, "bad": bad}, n_resamples=2000, seed=1
        )
        assert best in {"good", "tie"}
        assert comps["bad"].significant
        assert comps["bad"].diff_vs_best.high < 0
        other = "tie" if best == "good" else "good"
        assert not comps[other].significant
        assert comps[best].p_holm == 1.0 and not comps[best].significant

    def test_requires_aligned_questions(self) -> None:
        with pytest.raises(ValueError, match="mêmes questions"):
            compare_to_best({"a": [1.0, 0.0], "b": [1.0]})
