"""Lecture de MLflow pour le tableau de bord (fonctions pures, testables sans Streamlit)."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from aiact.evaluation.tracking import MlflowTracker

DECISION_RUN = "_decision"


def list_phases(tracker: MlflowTracker) -> list[str]:
    experiments = tracker.client.search_experiments()
    return sorted(e.name for e in experiments if e.name != "Default")


def _runs(tracker: MlflowTracker, phase: str) -> list[Any]:
    experiment = tracker.client.get_experiment_by_name(phase)
    if experiment is None:
        return []
    return tracker.client.search_runs([experiment.experiment_id], max_results=1000)


def runs_table(tracker: MlflowTracker, phase: str) -> pd.DataFrame:
    """Une ligne par candidat : rôle, composite et IC, coût, latence, écart au meilleur."""
    rows = []
    for run in _runs(tracker, phase):
        if run.info.run_name == DECISION_RUN:
            continue
        metrics = run.data.metrics
        rows.append(
            {
                "candidate": run.info.run_name,
                "role": run.data.tags.get("role", ""),
                "composite": metrics.get("composite"),
                "composite_ci_low": metrics.get("composite.ci_low"),
                "composite_ci_high": metrics.get("composite.ci_high"),
                "diff_vs_best": metrics.get("diff_vs_best"),
                "diff_ci_low": metrics.get("diff_vs_best.ci_low"),
                "diff_ci_high": metrics.get("diff_vs_best.ci_high"),
                "p_holm": metrics.get("p_holm"),
                "cost_eur": metrics.get("cost_eur"),
                "latency_s": metrics.get("latency_s"),
                "violations": run.data.tags.get("violations", ""),
                "run_id": run.info.run_id,
                **{
                    k: v
                    for k, v in metrics.items()
                    if not k.startswith(("composite", "diff_vs_best"))
                    and k not in {"p_holm", "cost_eur", "latency_s"}
                    and not k.endswith((".ci_low", ".ci_high"))
                },
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("composite", ascending=False, ignore_index=True)


def _artifact_json(tracker: MlflowTracker, run_id: str, name: str) -> Any:
    local = tracker.client.download_artifacts(run_id, name)
    return json.loads(Path(local).read_text(encoding="utf-8"))


def per_question_table(tracker: MlflowTracker, runs: pd.DataFrame) -> pd.DataFrame:
    """Format long : une ligne par (candidat, question), avec type, langue et métriques."""
    rows = []
    for candidate, run_id in zip(runs["candidate"], runs["run_id"], strict=True):
        for qid, pq in _artifact_json(tracker, run_id, "per_question.json").items():
            rows.append(
                {
                    "candidate": candidate,
                    "question_id": qid,
                    "type": pq["type"],
                    "lang": pq["lang"],
                    "composite": pq["composite"],
                    "cost_eur": pq["cost"],
                    "latency_s": pq["latency"],
                    **pq["metrics"],
                }
            )
    return pd.DataFrame(rows)


def decision(tracker: MlflowTracker, phase: str) -> dict[str, Any] | None:
    for run in _runs(tracker, phase):
        if run.info.run_name == DECISION_RUN:
            return _artifact_json(tracker, run.info.run_id, "decision.json")
    return None
