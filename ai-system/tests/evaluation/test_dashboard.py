"""Tests du tableau de bord : lecture de MLflow et rendu Streamlit sans erreur."""

from pathlib import Path

import pytest

from aiact.evaluation.dashboard_data import decision, list_phases, per_question_table, runs_table
from aiact.evaluation.protocol import load_phase
from aiact.evaluation.runner import PhaseRunner
from aiact.evaluation.tracking import MlflowTracker

from .conftest import FIXTURES
from .test_runner_end_to_end import _evaluator

DASHBOARD = Path(__file__).parents[2] / "eval" / "dashboard.py"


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


def test_streamlit_app_renders(
    tracked: MlflowTracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("AIACT_TRACKING_DIR", str(tmp_path))
    app = AppTest.from_file(str(DASHBOARD), default_timeout=60).run()
    assert not app.exception, app.exception
    assert app.metric[0].value == "overlap_fast"
    charts = [e for e in app.main if getattr(e, "type", "") == "vega_lite_chart"]
    assert len(charts) == 3
    assert len(app.dataframe) == 2
