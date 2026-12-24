"""Bout en bout sur le mini jeu factice : phase 1 (recherche seule) → décision → MLflow.

Vérifie aussi la reprise après interruption, le verrou du protocole et le
fait qu'une phase close ne se relance pas.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from aiact.cache import JsonCache
from aiact.evaluation.protocol import (
    Candidate,
    ProtocolChangedError,
    load_phase,
    parse_phase,
)
from aiact.evaluation.retrieval_eval import make_retrieval_evaluator
from aiact.evaluation.runner import (
    CandidateChangedError,
    PhaseAlreadyDecidedError,
    PhaseRunner,
)
from aiact.evaluation.tracking import MlflowTracker

from .conftest import FIXTURES, FakeRetriever

PHASE = FIXTURES / "mini_phase1.yaml"


def _evaluator(corpus, cache=None, built=None):
    def build(candidate: Candidate) -> FakeRetriever:
        retriever = FakeRetriever(corpus, candidate.params["ranking"])
        if built is not None:
            built.append(retriever)
        return retriever

    base = make_retrieval_evaluator(build, retrieve_k=5, ks=(1, 3, 5), ndcg_k=5, cache=cache)

    def evaluate(candidate, question, rep):
        # Latence imposée par le candidat : le test reste déterministe.
        return replace(base(candidate, question, rep), latency=candidate.params["latency"])

    return evaluate


class TestEndToEnd:
    def test_full_phase_with_mlflow(self, tmp_path: Path, mini_corpus, mini_gold) -> None:
        tracker = MlflowTracker(tmp_path / "mlflow.db", tmp_path / "mlruns")
        runner = PhaseRunner(
            load_phase(PHASE),
            mini_gold,
            _evaluator(mini_corpus),
            run_dir=tmp_path / "runs",
            tracker=tracker,
        )
        report = runner.run()
        d = report.decision

        # overlap et overlap_fast sont identiques : ex aequo, le plus rapide gagne.
        assert d.winner == "overlap_fast"
        assert d.finalists == ("overlap_fast", "overlap")
        assert "reverse" not in d.tied
        # Question hors corpus (q08) exclue des métriques de recherche.
        assert "q08" not in report.question_ids
        assert len(report.question_ids) == 7
        assert report.candidates["overlap"].means["article_recall@5"] == pytest.approx(1.0)

        payload = json.loads(runner.decision_path.read_text(encoding="utf-8"))
        assert payload["winner"] == "overlap_fast"
        assert payload["manifest"]["n_questions"] == 8

        runs = tracker.client.search_runs(
            [tracker.experiment_id("mini_phase1_retrieval")], max_results=10
        )
        by_name = {r.info.run_name: r for r in runs}
        assert set(by_name) == {"overlap", "overlap_fast", "reverse", "_decision"}
        winner = by_name["overlap_fast"]
        assert winner.data.tags["role"].split(",")[:2] == ["winner", "finalist"]
        assert by_name["reverse"].data.tags["role"] in {"rejected", "excluded"}
        assert winner.data.params["ranking"] == "overlap"
        assert "article_recall_at_3" in winner.data.metrics
        assert "composite.ci_low" in winner.data.metrics
        assert len(winner.data.tags["gold_hash"]) == 64
        per_q = tracker.client.download_artifacts(winner.info.run_id, "per_question.json")
        assert "q01" in json.loads(Path(per_q).read_text(encoding="utf-8"))

    def test_closed_phase_is_never_rerun(self, tmp_path: Path, mini_corpus, mini_gold) -> None:
        spec = load_phase(PHASE)
        PhaseRunner(spec, mini_gold, _evaluator(mini_corpus), run_dir=tmp_path).run()
        with pytest.raises(PhaseAlreadyDecidedError):
            PhaseRunner(spec, mini_gold, _evaluator(mini_corpus), run_dir=tmp_path).run()

    def test_resume_after_interruption(self, tmp_path: Path, mini_corpus, mini_gold) -> None:
        spec = load_phase(PHASE)
        calls: list[tuple[str, str]] = []
        inner = _evaluator(mini_corpus)

        def flaky(candidate, question, rep):
            if len(calls) == 10:
                raise KeyboardInterrupt  # arrêt brutal au milieu de la phase
            calls.append((candidate.name, question.id))
            return inner(candidate, question, rep)

        with pytest.raises(KeyboardInterrupt):
            PhaseRunner(spec, mini_gold, flaky, run_dir=tmp_path).run()
        assert len(calls) == 10

        resumed: list[tuple[str, str]] = []

        def counting(candidate, question, rep):
            resumed.append((candidate.name, question.id))
            return inner(candidate, question, rep)

        PhaseRunner(spec, mini_gold, counting, run_dir=tmp_path).run()
        assert len(resumed) == 3 * 8 - 10
        assert not set(resumed) & set(calls)

    def test_protocol_and_candidates_are_frozen(
        self, tmp_path: Path, mini_corpus, mini_gold
    ) -> None:
        spec = load_phase(PHASE)
        inner = _evaluator(mini_corpus)

        def stop(candidate, question, rep):
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            PhaseRunner(spec, mini_gold, stop, run_dir=tmp_path).run()

        changed_weights = replace(spec, weights={"article_recall@3": 1.0})
        with pytest.raises(ProtocolChangedError):
            PhaseRunner(changed_weights, mini_gold, inner, run_dir=tmp_path).run()

        # Un candidat évalué ne peut pas changer de configuration sous le même nom.
        def one(candidate, question, rep):
            if candidate.name != "overlap":
                raise KeyboardInterrupt
            return inner(candidate, question, rep)

        with pytest.raises(KeyboardInterrupt):
            PhaseRunner(spec, mini_gold, one, run_dir=tmp_path).run()
        tweaked = replace(
            spec,
            candidates=(
                Candidate("overlap", {"ranking": "overlap", "latency": 0.5}),
                *spec.candidates[1:],
            ),
        )
        with pytest.raises(CandidateChangedError):
            PhaseRunner(tweaked, mini_gold, inner, run_dir=tmp_path).run()

    def test_retrieval_cache_avoids_recomputation(
        self, tmp_path: Path, mini_corpus, mini_gold
    ) -> None:
        cache = JsonCache(tmp_path / "cache", "retrieval")
        built: list[FakeRetriever] = []
        spec = parse_phase(
            {
                "phase": "cache_test",
                "split": "dev",
                "composite": {"weights": {"article_recall@3": 1.0}},
                "decision": {"n_resamples": 200},
                "candidates": [{"name": "overlap", "params": {"ranking": "overlap", "latency": 0}}],
            }
        )
        for run_dir in ("a", "b"):
            evaluate = _evaluator(mini_corpus, cache, built)
            PhaseRunner(spec, mini_gold, evaluate, run_dir=tmp_path / run_dir).run()
        assert built[0].calls == 8
        assert len(built) == 1  # second passage : tout vient du cache, aucun retriever construit


def test_footprint_breaks_ties(tmp_path: Path, mini_corpus, mini_gold) -> None:
    from aiact.evaluation.protocol import DecisionRule

    spec = load_phase(PHASE)
    spec = replace(spec, decision=replace(spec.decision, tiebreak=("peak_vram_gb", "latency")))
    footprint = {"overlap": {"peak_vram_gb": 0.0}, "overlap_fast": {"peak_vram_gb": 2.0},
                 "reverse": {"peak_vram_gb": 0.0}}  # fmt: skip
    report = PhaseRunner(spec, mini_gold, _evaluator(mini_corpus), run_dir=tmp_path,
                         footprint=footprint).run()  # fmt: skip
    assert isinstance(spec.decision, DecisionRule)
    assert report.decision.winner == "overlap"  # ex aequo, moins de VRAM malgré la latence
