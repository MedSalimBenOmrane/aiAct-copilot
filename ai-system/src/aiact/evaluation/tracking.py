"""Suivi des essais dans MLflow (backend SQLite local, artefacts sur disque).

Une expérience MLflow par phase, un run par candidat :
- params    : paramètres du candidat, aplatis (`embedding.model`, …) ;
- tags      : empreintes (config, jeu de test, code, protocole), phase, split,
              rôle dans la décision (winner, finalist, best, excluded) ;
- métriques : moyenne et IC 95 % de chaque métrique, composite, coût, latence ;
- artefacts : `per_question.json` (scores par question) et `manifest.json`.
Un run `_decision` porte `decision.json`.

Les noms de métriques MLflow n'acceptent pas `@` : `recall@10` devient
`recall_at_10` (voir `mlflow_metric_name`).
"""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from aiact.config import AI_SYSTEM_ROOT

PACKAGES = ("aiact", "numpy", "scipy", "mlflow", "pyyaml", "tiktoken")


def mlflow_metric_name(name: str) -> str:
    return name.replace("@", "_at_")


def flatten(params: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = (
                json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
            )
    return flat


def code_hash(root: Path = AI_SYSTEM_ROOT / "src" / "aiact") -> str:
    """Empreinte du code source (chemins relatifs + contenu), identique sur toute machine."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def git_commit(cwd: Path = AI_SYSTEM_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 else "unknown"


def versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            found[package] = "absent"
    return found


class MlflowTracker:
    def __init__(self, db_path: Path, artifact_root: Path) -> None:
        import mlflow  # import tardif : MLflow n'est utile qu'à l'évaluation

        self._mlflow = mlflow
        self.tracking_uri = f"sqlite:///{db_path.resolve().as_posix()}"
        self.artifact_root = artifact_root.resolve()
        self.client = mlflow.MlflowClient(tracking_uri=self.tracking_uri)

    @classmethod
    def from_config(cls, config: Mapping[str, Any], base: Path = AI_SYSTEM_ROOT) -> "MlflowTracker":
        tracking = config["tracking"]
        return cls(base / tracking["db"], base / tracking["artifacts"])

    def experiment_id(self, phase: str) -> str:
        existing = self.client.get_experiment_by_name(phase)
        if existing is not None:
            return existing.experiment_id
        location = (self.artifact_root / phase).as_uri()
        return self.client.create_experiment(phase, artifact_location=location)

    def log_run(
        self,
        phase: str,
        run_name: str,
        *,
        params: Mapping[str, Any],
        tags: Mapping[str, str],
        metrics: Mapping[str, float | None],
        artifacts: Mapping[str, Any],
    ) -> str:
        run = self.client.create_run(self.experiment_id(phase), run_name=run_name, tags=dict(tags))
        run_id = run.info.run_id
        for key, value in flatten(params).items():
            self.client.log_param(run_id, key, value[:6000])
        for key, value in metrics.items():
            if value is not None:
                self.client.log_metric(run_id, mlflow_metric_name(key), float(value))
        for name, payload in artifacts.items():
            self.client.log_dict(run_id, payload, name)
        self.client.set_terminated(run_id)
        return run_id

    def set_tags(self, run_id: str, tags: Mapping[str, str]) -> None:
        for key, value in tags.items():
            self.client.set_tag(run_id, key, value)
