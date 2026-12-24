"""Tests du protocole de phase (verrou, composite, garde-fous) et de la règle de gel."""

from pathlib import Path

import numpy as np
import pytest

from aiact.evaluation.decision import CandidateOutcome, NoEligibleCandidateError, decide
from aiact.evaluation.protocol import (
    DecisionRule,
    Guardrail,
    ProtocolChangedError,
    ProtocolError,
    check_guardrails,
    composite_score,
    lock_protocol,
    parse_phase,
)

RAW = {
    "phase": "phase_test",
    "split": "dev",
    "composite": {"weights": {"article_recall@3": 0.6, "article_ndcg@10": 0.4}},
    "guardrails": [{"metric": "article_recall@5", "min": 0.5}],
    "decision": {"alpha": 0.05, "n_resamples": 500, "seed": 1, "max_finalists": 2},
    "candidates": [{"name": "a", "params": {"k": 1}}, {"name": "b"}],
}


class TestParse:
    def test_valid(self) -> None:
        spec = parse_phase(RAW)
        assert spec.decision.max_finalists == 2
        assert [c.name for c in spec.candidates] == ["a", "b"]
        assert spec.candidates[0].config_hash != spec.candidates[1].config_hash

    @pytest.mark.parametrize(
        "patch",
        [
            {"composite": {"weights": {"x": 0.5, "y": 0.4}}},
            {"composite": {"weights": {"x": 1.5, "y": -0.5}}},
            {"split": "train"},
            {"candidates": []},
            {"candidates": [{"name": "a"}, {"name": "a"}]},
            {"guardrails": [{"metric": "x"}]},
            {"decision": {"alpha": 2}},
            {"repetitions": 0},
        ],
    )
    def test_invalid(self, patch: dict) -> None:
        with pytest.raises(ProtocolError):
            parse_phase({**RAW, **patch})

    def test_missing_key(self) -> None:
        with pytest.raises(ProtocolError):
            parse_phase({k: v for k, v in RAW.items() if k != "composite"})


class TestLock:
    def test_lock_then_refuse_changes(self, tmp_path: Path) -> None:
        spec = parse_phase(RAW)
        lock_protocol(spec, tmp_path, gold_hash="g1")
        lock_protocol(spec, tmp_path, gold_hash="g1")  # identique : accepté

        # Ajouter un candidat n'est pas une modification du protocole.
        more = parse_phase({**RAW, "candidates": [*RAW["candidates"], {"name": "c"}]})
        lock_protocol(more, tmp_path, gold_hash="g1")

        changed = parse_phase({**RAW, "composite": {"weights": {"article_recall@3": 1.0}}})
        with pytest.raises(ProtocolChangedError, match="protocole"):
            lock_protocol(changed, tmp_path, gold_hash="g1")
        with pytest.raises(ProtocolChangedError, match="jeu de test"):
            lock_protocol(spec, tmp_path, gold_hash="g2")


class TestCompositeAndGuardrails:
    W = {"a": 0.5, "b": 0.3, "c": 0.2}

    def test_weighted(self) -> None:
        assert composite_score({"a": 1.0, "b": 0.0, "c": 0.5}, self.W) == pytest.approx(0.6)

    def test_renormalises_none(self) -> None:
        assert composite_score({"a": 1.0, "b": None, "c": 0.0}, self.W) == pytest.approx(0.5 / 0.7)
        assert composite_score({"a": None, "b": None, "c": None}, self.W) is None

    def test_missing_metric_is_an_error(self) -> None:
        with pytest.raises(ProtocolError):
            composite_score({"a": 1.0}, self.W)

    def test_guardrails(self) -> None:
        rails = (Guardrail("r", min=0.8), Guardrail("lat", max=2.0))
        assert check_guardrails({"r": 0.9, "lat": 1.0}, rails) == []
        assert len(check_guardrails({"r": 0.7, "lat": 3.0}, rails)) == 2
        assert check_guardrails({"lat": 1.0}, rails) == ["r indisponible"]


def _outcome(name: str, scores: np.ndarray, cost: float, **kw: object) -> CandidateOutcome:
    return CandidateOutcome(name=name, composite=list(scores), cost=cost, latency=1.0, **kw)


class TestDecide:
    rng = np.random.default_rng(0)
    strong = rng.uniform(0.7, 1.0, 60)
    tie = np.clip(strong + rng.normal(0, 0.05, 60), 0, 1)  # même niveau, bruit seul
    weak = rng.uniform(0.0, 0.3, 60)
    rule = DecisionRule(n_resamples=500, seed=1)

    def test_cheaper_wins_when_not_significant(self) -> None:
        d = decide([_outcome("strong", self.strong, 10), _outcome("cheap", self.tie, 1)], self.rule)
        assert set(d.tied) == {"strong", "cheap"}
        assert d.winner == "cheap"

    def test_reason_explains_cheaper_choice(self) -> None:
        # Scores 0/1 : `cheap` perd 6 questions et en gagne 5 → moyenne un peu plus basse,
        # écart non significatif.
        strong = np.array([1.0, 1.0, 1.0, 0.0] * 15)
        cheap = strong.copy()
        cheap[[0, 4, 8, 12, 16, 20]] = 0.0
        cheap[[3, 7, 11, 15, 19]] = 1.0
        d = decide([_outcome("strong", strong, 10), _outcome("cheap", cheap, 1)], self.rule)
        assert (d.best, d.winner) == ("strong", "cheap")
        assert "non significatif" in d.reason

    def test_best_wins_when_cheaper_is_significantly_worse(self) -> None:
        d = decide(
            [_outcome("strong", self.strong, 10), _outcome("cheap", self.weak, 1)], self.rule
        )
        assert d.winner == d.best == "strong"
        assert d.tied == ("strong",)

    def test_guardrail_excludes(self) -> None:
        d = decide(
            [
                _outcome("strong", self.strong, 10, violations=("recall trop bas",)),
                _outcome("weak", self.weak, 1),
            ],
            self.rule,
        )
        assert d.winner == "weak"
        assert d.excluded == {"strong": ("recall trop bas",)}

    def test_no_eligible(self) -> None:
        with pytest.raises(NoEligibleCandidateError):
            decide([_outcome("a", self.weak, 1, violations=("x",))], self.rule)

    def test_two_finalists_when_tied(self) -> None:
        rule = DecisionRule(n_resamples=500, seed=1, max_finalists=2)
        d = decide(
            [
                _outcome("strong", self.strong, 5),
                _outcome("tie", self.tie, 5),
                _outcome("weak", self.weak, 5),
            ],
            rule,
        )
        assert set(d.finalists) == {"strong", "tie"}
        assert d.finalists[0] == d.winner


class TestTiebreak:
    """Départage des ex aequo : VRAM au pic, puis dimension, puis latence (décision du 17/12)."""

    def test_footprint_keys_order_the_tied_candidates(self) -> None:
        from aiact.evaluation.protocol import DecisionRule

        rule = DecisionRule(n_resamples=200, seed=0, tiebreak=("peak_vram_gb", "dim", "latency"))
        same = [0.5, 0.6, 0.7, 0.4, 0.55] * 4
        outcomes = [
            CandidateOutcome("big", same, 0.0, 0.01, footprint={"peak_vram_gb": 3.2, "dim": 1024}),
            CandidateOutcome(
                "small", same, 0.0, 0.50, footprint={"peak_vram_gb": 1.3, "dim": 1024}
            ),
            CandidateOutcome("bm25", same, 0.0, 0.90, footprint={"peak_vram_gb": 0.0, "dim": 0}),
        ]
        assert decide(outcomes, rule).winner == "bm25"
        assert decide(outcomes[:2], rule).winner == "small"

    def test_missing_footprint_key_is_an_error(self) -> None:
        from aiact.evaluation.protocol import DecisionRule

        rule = DecisionRule(n_resamples=200, seed=0, tiebreak=("peak_vram_gb",))
        with pytest.raises(KeyError, match="peak_vram_gb"):
            decide([CandidateOutcome("a", [0.5] * 10, 0.0, 0.1)], rule)

    def test_tiebreak_is_part_of_the_locked_protocol(self) -> None:
        from aiact.evaluation.protocol import parse_phase

        raw = {"phase": "p", "split": "dev", "composite": {"weights": {"m": 1.0}},
               "candidates": [{"name": "a"}],
               "decision": {"tiebreak": ["peak_vram_gb", "dim", "latency"]}}  # fmt: skip
        spec = parse_phase(raw)
        assert spec.decision.tiebreak == ("peak_vram_gb", "dim", "latency")
        assert parse_phase({**raw, "decision": {}}).protocol_hash() != spec.protocol_hash()


class TestLatencyTolerance:
    """Phase 2 : VRAM, puis latence ; un écart de latence < 20 % est une égalité,
    tranchée par le composite."""

    @staticmethod
    def _tied_pair() -> tuple[list[float], list[float]]:
        base = [0.5, 0.6, 0.7, 0.4, 0.55] * 4
        bump = [0.02, -0.02, 0.01, -0.005] * 5
        return base, [b + d for b, d in zip(base, bump, strict=True)]  # b : un peu meilleur

    def _decide(self, lat_fast: float, lat_slow: float) -> str:
        from aiact.evaluation.protocol import DecisionRule

        rule = DecisionRule(n_resamples=200, seed=0, tiebreak=("peak_vram_gb", "latency"),
                            tiebreak_tolerance={"latency": 0.20})  # fmt: skip
        low, high = self._tied_pair()
        d = decide([CandidateOutcome("fast", low, 0.0, lat_fast, footprint={"peak_vram_gb": 1.0}),
                    CandidateOutcome("slow", high, 0.0, lat_slow, footprint={"peak_vram_gb": 1.0})],
                   rule)  # fmt: skip
        assert set(d.tied) == {"fast", "slow"}
        return d.winner

    def test_latency_gap_under_tolerance_goes_to_composite(self) -> None:
        assert self._decide(0.100, 0.115) == "slow"

    def test_latency_gap_over_tolerance_goes_to_faster(self) -> None:
        assert self._decide(0.100, 0.130) == "fast"

    def test_vram_stays_strict(self) -> None:
        from aiact.evaluation.protocol import DecisionRule

        rule = DecisionRule(n_resamples=200, seed=0, tiebreak=("peak_vram_gb", "latency"),
                            tiebreak_tolerance={"latency": 0.20})  # fmt: skip
        low, high = self._tied_pair()
        d = decide([CandidateOutcome("light", low, 0.0, 0.5, footprint={"peak_vram_gb": 1.0}),
                    CandidateOutcome("heavy", high, 0.0, 0.1, footprint={"peak_vram_gb": 1.1})],
                   rule)  # fmt: skip
        assert d.winner == "light"

    def test_tolerance_is_parsed_and_locked(self) -> None:
        from aiact.evaluation.protocol import parse_phase

        raw = {"phase": "p", "split": "dev", "composite": {"weights": {"m": 1.0}},
               "candidates": [{"name": "a"}],
               "decision": {"tiebreak": ["peak_vram_gb", "latency"],
                            "tiebreak_tolerance": {"latency": 0.2}}}  # fmt: skip
        spec = parse_phase(raw)
        assert spec.protocol()["decision"]["tiebreak_tolerance"] == {"latency": 0.2}
        other = parse_phase({**raw, "decision": {**raw["decision"], "tiebreak_tolerance": {}}})
        assert spec.protocol_hash() != other.protocol_hash()

    def test_phase1_lock_hash_unchanged(self) -> None:
        import json

        from aiact.config import AI_SYSTEM_ROOT
        from aiact.evaluation.protocol import load_phase

        lock = json.loads((AI_SYSTEM_ROOT / "config" / "phase1_indexation.lock.json").read_text())
        spec = load_phase(AI_SYSTEM_ROOT / "config" / "phase1_indexation.yaml")
        assert spec.protocol_hash() == lock["protocol_hash"]
