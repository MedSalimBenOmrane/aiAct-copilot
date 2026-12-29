"""Lecture de MLflow (runs, décision). La présentation est testée dans `tests/dashboard/`."""

from pathlib import Path

import pytest

from aiact.evaluation.dashboard_data import decision, list_phases, per_question_table, runs_table
from aiact.evaluation.protocol import load_phase
from aiact.evaluation.runner import PhaseRunner
from aiact.evaluation.tracking import MlflowTracker

from .conftest import FIXTURES
from .test_runner_end_to_end import _evaluator


@pytest.fixture
def tracked(tmp_path: Path, mini_corpus, mini_gold) -> MlflowTracker:
    tracker = MlflowTracker(tmp_path / "mlflow.db", tmp_path / "mlruns")
    PhaseRunner(
        load_phase(FIXTURES / "mini_phase1.yaml"),
        mini_gold,
        _evaluator(mini_corpus),
        run_dir=tmp_path / "runs",
        tracker=tracker,
    ).run()
    return tracker


class TestDashboardData:
    def test_tables(self, tracked: MlflowTracker) -> None:
        assert list_phases(tracked) == ["mini_phase1_retrieval"]
        runs = runs_table(tracked, "mini_phase1_retrieval")
        assert set(runs["candidate"]) == {"overlap", "overlap_fast", "reverse"}
        assert runs["composite"].is_monotonic_decreasing
        assert (runs["composite_ci_low"] <= runs["composite"]).all()
        assert "article_recall_at_3" in runs.columns

        per_q = per_question_table(tracked, runs)
        assert len(per_q) == 3 * 8
        assert {"type", "lang", "composite", "article_recall@3"} <= set(per_q.columns)

        dec = decision(tracked, "mini_phase1_retrieval")
        assert dec is not None and dec["winner"] == "overlap_fast"

    def test_unknown_phase(self, tracked: MlflowTracker) -> None:
        assert runs_table(tracked, "nope").empty
        assert decision(tracked, "nope") is None


def _phase3_result() -> tuple[dict, list]:
    table = {
        n: {
            "score": s,
            "score_ci": [s - 0.1, s + 0.1],
            "citation_f1": s,
            "false_refusal": 0.0,
            "correct_refusal": 1.0,
            "latency_median": 1.0,
            "latency_p95": 2.0,
            "cost_per_1000": 0.5,
            "macro_f1": 0.7,
            "macro_f1_ci": [0.5, 0.9],
        }
        for n, s in (("m / A", 0.8), ("m / B", 0.6))
    }
    comps = {
        "m / A": {
            "mean": 0.8,
            "diff_vs_best": [0.0, 0.0, 0.0],
            "p": 1.0,
            "p_holm": 1.0,
            "significant": False,
        },
        "m / B": {
            "mean": 0.6,
            "diff_vs_best": [-0.2, -0.3, -0.1],
            "p": 0.01,
            "p_holm": 0.01,
            "significant": True,
        },
    }
    result = {
        "table": table,
        "violations": {"m / A": [], "m / B": []},
        "decision": {
            "best": "m / A",
            "winner": "m / A",
            "tied": ["m / A"],
            "excluded": {},
            "comparisons": comps,
        },
        "judge_v1_indicative": {
            "missing": [],
            "pairs": {"m / A": {"composite": 0.7, "coverage": 0.6, "faithfulness": 0.9, "n": 2}},
        },
    }
    rows = [
        {
            "model": "m",
            "prompt": p,
            "question_id": q,
            "type": "factual",
            "lang": "fr",
            "cost": 0.001,
            "latency": 1.0,
            "metrics": {"fallback": 0.5, "citation_f1": 0.5},
        }
        for p in ("A", "B")
        for q in ("g1", "g2")
    ]
    return result, rows


def test_phase3_logged_to_mlflow_with_notice(tmp_path: Path) -> None:
    from aiact.evaluation.phase3_decision import log_phase3

    tracker = MlflowTracker(tmp_path / "mlflow.db", tmp_path / "mlruns")
    result, rows = _phase3_result()
    log_phase3(tracker, result, rows, kappas=(0.30, 0.43))
    dec = decision(tracker, "phase3_generation")
    assert dec["winner"] == "m / A" and "pas été validé" in dec["notice"]
    assert set(runs_table(tracker, "phase3_generation")["candidate"]) == {"m / A", "m / B"}
