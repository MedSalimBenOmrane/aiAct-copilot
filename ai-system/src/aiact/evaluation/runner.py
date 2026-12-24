"""Lanceur d'une phase : la logique 3 phases d'`optimize_*`, la rigueur de `run_ablation`.

Pour chaque candidat × question × répétition, appelle `evaluate` (injecté : il
construit le candidat et mesure SEULEMENT l'étape de la phase), puis :

1. vérifie le jeu de test et fige le protocole (`protocol.lock.json`) ;
2. reprend après interruption grâce au point de contrôle
   (`checkpoint.jsonl`, une ligne par évaluation, avec l'empreinte de la
   config du candidat : un candidat modifié en cours de route est refusé) ;
3. moyenne les répétitions par question, calcule le composite par question,
   les moyennes avec IC 95 %, les garde-fous ;
4. applique la règle de gel (`decision.decide`) sur les questions communes ;
5. écrit `decision.json` : la phase est alors close et ne se relance plus ;
6. enregistre chaque candidat et la décision dans MLflow (si un tracker est fourni).
"""

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from aiact.evaluation.decision import CandidateOutcome, Decision, decide
from aiact.evaluation.gold import GoldQuestion, check_gold, gold_hash, select_split
from aiact.evaluation.protocol import (
    Candidate,
    PhaseSpec,
    check_guardrails,
    composite_score,
    lock_protocol,
)
from aiact.evaluation.stats import bootstrap_ci
from aiact.evaluation.tracking import MlflowTracker, code_hash, git_commit, versions


@dataclass(frozen=True)
class QuestionResult:
    metrics: dict[str, float | None]
    cost: float = 0.0  # EUR (usage réel facturé par le fournisseur)
    latency: float = 0.0  # secondes
    extra: dict[str, Any] = field(default_factory=dict)


Evaluate = Callable[[Candidate, GoldQuestion, int], QuestionResult]


class PhaseAlreadyDecidedError(RuntimeError):
    """La phase est close (`decision.json` existe) : elle ne se refait pas."""


class CandidateChangedError(RuntimeError):
    """Un candidat déjà évalué a changé de configuration."""


@dataclass
class CandidateSummary:
    name: str
    config_hash: str
    params: dict[str, Any]
    means: dict[str, float | None]
    intervals: dict[str, tuple[float, float]]
    composite_mean: float | None
    cost: float
    latency: float
    violations: list[str]
    per_question: dict[str, dict[str, Any]]
    run_id: str | None = None


@dataclass
class PhaseReport:
    phase: str
    decision: Decision
    candidates: dict[str, CandidateSummary]
    manifest: dict[str, Any]
    question_ids: list[str]


class Checkpoint:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: dict[tuple[str, str, int], dict[str, Any]] = {}
        self.hashes: dict[str, str] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._index(json.loads(line))

    def _index(self, record: dict[str, Any]) -> None:
        self.records[(record["candidate"], record["question_id"], record["rep"])] = record
        self.hashes[record["candidate"]] = record["config_hash"]

    def check_candidate(self, candidate: Candidate) -> None:
        known = self.hashes.get(candidate.name)
        if known is not None and known != candidate.config_hash:
            raise CandidateChangedError(
                f"{candidate.name} a déjà été évalué avec une autre configuration ; "
                "donner un nouveau nom au candidat modifié"
            )

    def get(self, candidate: str, question_id: str, rep: int) -> dict[str, Any] | None:
        return self.records.get((candidate, question_id, rep))

    def append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._index(record)


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


class PhaseRunner:
    def __init__(
        self,
        spec: PhaseSpec,
        questions: Sequence[GoldQuestion],
        evaluate: Evaluate,
        *,
        run_dir: Path,
        tracker: MlflowTracker | None = None,
        allow_test: bool = False,
        footprint: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        self.footprint = dict(footprint or {})  # clés de départage par candidat (VRAM, dim…)
        self.spec = spec
        self.allow_test = allow_test  # le split test ne sert qu'une fois (rapport final)
        self.all_questions = list(questions)
        self.evaluate = evaluate
        self.run_dir = run_dir
        self.tracker = tracker

    @property
    def decision_path(self) -> Path:
        return self.run_dir / "decision.json"

    def run(self) -> PhaseReport:
        if self.decision_path.exists():
            raise PhaseAlreadyDecidedError(
                f"{self.spec.phase} est close ({self.decision_path}) : une phase ne se refait pas"
            )
        check_gold(self.all_questions, require_split=True)
        questions = select_split(
            self.all_questions,
            self.spec.split,
            allow_test=self.allow_test,
            purpose=f"phase {self.spec.phase}",
        )
        g_hash = gold_hash(questions)
        lock = lock_protocol(self.spec, self.run_dir, gold_hash=g_hash)
        checkpoint = Checkpoint(self.run_dir / "checkpoint.jsonl")

        for candidate in self.spec.candidates:
            checkpoint.check_candidate(candidate)
            for question in questions:
                for rep in range(self.spec.repetitions):
                    if checkpoint.get(candidate.name, question.id, rep) is not None:
                        continue
                    result = self.evaluate(candidate, question, rep)
                    checkpoint.append(
                        {
                            "candidate": candidate.name,
                            "config_hash": candidate.config_hash,
                            "question_id": question.id,
                            "rep": rep,
                            **asdict(result),
                        }
                    )

        summaries = {
            c.name: self._summarise(c, questions, checkpoint) for c in self.spec.candidates
        }
        common = [
            q.id
            for q in questions
            if all(s.per_question[q.id]["composite"] is not None for s in summaries.values())
        ]
        if not common:
            raise RuntimeError("aucune question avec un score composite pour tous les candidats")
        outcomes = [
            CandidateOutcome(
                name=s.name,
                composite=[s.per_question[qid]["composite"] for qid in common],
                cost=s.cost,
                latency=s.latency,
                violations=tuple(s.violations),
                footprint=self.footprint.get(s.name, {}),
            )
            for s in summaries.values()
        ]
        decision = decide(outcomes, self.spec.decision)
        manifest = {
            "phase": self.spec.phase,
            "split": self.spec.split,
            "protocol_hash": lock["protocol_hash"],
            "gold_hash": g_hash,
            "code_hash": code_hash(),
            "git_commit": git_commit(),
            "versions": versions(),
            "n_questions": len(questions),
            "n_common_questions": len(common),
            "repetitions": self.spec.repetitions,
            "footprint": self.footprint,
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        report = PhaseReport(self.spec.phase, decision, summaries, manifest, common)
        if self.tracker is not None:
            self._track(report)
        self._write_decision(report)
        return report

    def _summarise(
        self, candidate: Candidate, questions: Sequence[GoldQuestion], checkpoint: Checkpoint
    ) -> CandidateSummary:
        reps = range(self.spec.repetitions)
        per_question: dict[str, dict[str, Any]] = {}
        for q in questions:
            records = [checkpoint.get(candidate.name, q.id, r) for r in reps]
            assert all(r is not None for r in records)
            names = sorted({m for r in records for m in r["metrics"]})  # type: ignore[index]
            metrics = {m: _mean([r["metrics"].get(m) for r in records]) for m in names}  # type: ignore[index]
            per_question[q.id] = {
                "metrics": metrics,
                "composite": composite_score(metrics, self.spec.weights),
                "cost": float(np.mean([r["cost"] for r in records])),  # type: ignore[index]
                "latency": float(np.mean([r["latency"] for r in records])),  # type: ignore[index]
                "type": q.type,
                "lang": q.lang,
            }
        metric_names = sorted({m for pq in per_question.values() for m in pq["metrics"]})
        means: dict[str, float | None] = {}
        intervals: dict[str, tuple[float, float]] = {}
        rule = self.spec.decision
        for name in [*metric_names, "composite"]:
            values = [
                pq["composite"] if name == "composite" else pq["metrics"].get(name)
                for pq in per_question.values()
            ]
            present = [v for v in values if v is not None and not math.isnan(v)]
            means[name] = _mean(present)
            if present:
                ci = bootstrap_ci(present, n_resamples=rule.n_resamples, seed=rule.seed)
                intervals[name] = (ci.low, ci.high)
        return CandidateSummary(
            name=candidate.name,
            config_hash=candidate.config_hash,
            params=candidate.params,
            means=means,
            intervals=intervals,
            composite_mean=means["composite"],
            cost=float(np.mean([pq["cost"] for pq in per_question.values()])),
            latency=float(np.mean([pq["latency"] for pq in per_question.values()])),
            violations=check_guardrails(means, self.spec.guardrails),
            per_question=per_question,
        )

    def _roles(self, name: str, decision: Decision) -> str:
        roles = []
        if name == decision.winner:
            roles.append("winner")
        if name in decision.finalists:
            roles.append("finalist")
        if name == decision.best:
            roles.append("best")
        if name in decision.excluded:
            roles.append("excluded")
        return ",".join(roles) or "rejected"

    def _track(self, report: PhaseReport) -> None:
        assert self.tracker is not None
        m = report.manifest
        for summary in report.candidates.values():
            comparison = report.decision.comparisons.get(summary.name)
            metrics: dict[str, float | None] = dict(summary.means)
            for name, (low, high) in summary.intervals.items():
                metrics[f"{name}.ci_low"] = low
                metrics[f"{name}.ci_high"] = high
            metrics["cost_eur"] = summary.cost
            metrics["latency_s"] = summary.latency
            if comparison is not None:
                metrics["diff_vs_best"] = comparison.diff_vs_best.mean
                metrics["diff_vs_best.ci_low"] = comparison.diff_vs_best.low
                metrics["diff_vs_best.ci_high"] = comparison.diff_vs_best.high
                metrics["p_holm"] = comparison.p_holm
            summary.run_id = self.tracker.log_run(
                report.phase,
                summary.name,
                params=summary.params,
                tags={
                    "phase": report.phase,
                    "candidate": summary.name,
                    "config_hash": summary.config_hash,
                    "gold_hash": m["gold_hash"],
                    "code_hash": m["code_hash"],
                    "protocol_hash": m["protocol_hash"],
                    "git_commit": m["git_commit"],
                    "split": m["split"],
                    "role": self._roles(summary.name, report.decision),
                    "violations": "; ".join(summary.violations),
                },
                metrics=metrics,
                artifacts={
                    "per_question.json": summary.per_question,
                    "manifest.json": {**m, "config_hash": summary.config_hash},
                },
            )
        self.tracker.log_run(
            report.phase,
            "_decision",
            params={},
            tags={"phase": report.phase, "role": "decision", "winner": report.decision.winner},
            metrics={},
            artifacts={"decision.json": decision_payload(report)},
        )

    def _write_decision(self, report: PhaseReport) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.decision_path.write_text(
            json.dumps(decision_payload(report), indent=2, ensure_ascii=False), encoding="utf-8"
        )


def decision_payload(report: PhaseReport) -> dict[str, Any]:
    d = report.decision
    return {
        "phase": report.phase,
        "winner": d.winner,
        "best": d.best,
        "finalists": list(d.finalists),
        "tied": list(d.tied),
        "excluded": {k: list(v) for k, v in d.excluded.items()},
        "reason": d.reason,
        "comparisons": {name: asdict(c) for name, c in d.comparisons.items()},
        "candidates": {
            name: {
                "config_hash": s.config_hash,
                "params": s.params,
                "composite_mean": s.composite_mean,
                "means": s.means,
                "intervals": s.intervals,
                "cost_eur": s.cost,
                "latency_s": s.latency,
                "violations": s.violations,
                "mlflow_run_id": s.run_id,
            }
            for name, s in report.candidates.items()
        },
        "question_ids": report.question_ids,
        "manifest": report.manifest,
    }
