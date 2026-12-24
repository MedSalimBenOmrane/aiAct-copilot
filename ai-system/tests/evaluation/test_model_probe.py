"""Mesures des modèles d'embedding : troncature, VRAM, estimation de durée."""

import pytest

from aiact.evaluation.model_probe import choose_batch, estimate_seconds, truncation_counts


def test_truncation_counts_per_chunking() -> None:
    texts = {"paragraph": ["a b", "a b c d e"], "article": ["a " * 10, "a"]}
    counts = truncation_counts(texts, lambda t: len(t.split()) + 2, max_len=6)
    assert counts == {"paragraph": (1, 2), "article": (1, 2)}  # (tronqués, total)


class TestChooseBatch:
    def test_keeps_configured_batch_when_it_fits(self) -> None:
        assert choose_batch(lambda b: 0.1 * b, start=16, limit_gb=4.0) == (16, pytest.approx(1.6))

    def test_halves_until_it_fits(self) -> None:
        assert choose_batch(lambda b: 1.0 + 0.5 * b, start=16, limit_gb=4.0) == (4, 3.0)

    def test_refuses_when_batch_one_does_not_fit(self) -> None:
        assert choose_batch(lambda b: 5.0, start=16, limit_gb=4.0) == (None, 5.0)


def test_estimate_scales_samples_to_full_corpus() -> None:
    # 100 passages mesurés en 2 s, 1000 passages au total -> 20 s ; + coût fixe
    assert estimate_seconds({"paragraph": (2.0, 100, 1000)}, fixed=5.0) == pytest.approx(25.0)
