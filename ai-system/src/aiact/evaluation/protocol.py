"""Protocole d'une phase : un fichier YAML par phase, écrit AVANT les essais.

    phase: phase1_retrieval
    description: "..."
    split: dev
    repetitions: 1                    # > 1 seulement pour les étapes non déterministes
    composite:
      weights: {article_recall@10: 0.6, article_ndcg@10: 0.4}   # somme = 1
    guardrails:
      - {metric: article_recall@20, min: 0.80}
    decision:
      alpha: 0.05
      n_resamples: 10000
      seed: 2026
      max_finalists: 1                # 2 en phase 1 (les deux meilleurs trios si ex aequo)
    candidates:
      - {name: ..., params: {...}}

Le protocole (poids, garde-fous, règle de décision, split) est figé au premier
lancement dans `protocol.lock.json` : toute modification ultérieure est
refusée. Coût (EUR) et latence (s) viennent du résultat de chaque question
(`QuestionResult`) ; en phase 1, sans appel payant, le coût est nul et c'est
la latence qui départage. Les candidats ne font pas partie du verrou (ils peuvent être ajoutés
tant que la phase n'est pas décidée).
"""

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from aiact.cache import canonical_json

WEIGHT_TOLERANCE = 1e-9


class ProtocolError(ValueError):
    """Protocole mal formé."""


class ProtocolChangedError(RuntimeError):
    """Le protocole a été modifié après le premier lancement de la phase."""


@dataclass(frozen=True)
class Guardrail:
    metric: str
    min: float | None = None
    max: float | None = None

    def violation(self, value: float | None) -> str | None:
        if value is None or math.isnan(value):
            return f"{self.metric} indisponible"
        if self.min is not None and value < self.min:
            return f"{self.metric} = {value:.4f} < {self.min}"
        if self.max is not None and value > self.max:
            return f"{self.metric} = {value:.4f} > {self.max}"
        return None


@dataclass(frozen=True)
class DecisionRule:
    alpha: float = 0.05
    n_resamples: int = 10_000
    seed: int = 0
    max_finalists: int = 1
    # Départage des ex aequo : clés croissantes (« cost », « latency » ou une clé
    # d'empreinte fournie par candidat, ex. « peak_vram_gb », « dim »).
    tiebreak: tuple[str, ...] = ("cost", "latency")
    # Tolérance relative par clé (phase 2 : {"latency": 0.20}) : un écart inférieur
    # compte comme une égalité ; sans tolérance, la comparaison est stricte.
    tiebreak_tolerance: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Candidate:
    name: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(canonical_json(self.params).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PhaseSpec:
    phase: str
    split: str
    weights: dict[str, float]
    guardrails: tuple[Guardrail, ...]
    decision: DecisionRule
    candidates: tuple[Candidate, ...]
    repetitions: int = 1
    description: str = ""

    def protocol(self) -> dict[str, Any]:
        """Partie figée du protocole (sans les candidats)."""
        return {
            "phase": self.phase,
            "split": self.split,
            "repetitions": self.repetitions,
            "weights": self.weights,
            "guardrails": [g.__dict__ for g in self.guardrails],
            "decision": _decision_dict(self.decision),
        }

    def protocol_hash(self) -> str:
        return hashlib.sha256(canonical_json(self.protocol()).encode("utf-8")).hexdigest()


def parse_phase(raw: Mapping[str, Any]) -> PhaseSpec:
    try:
        weights = {str(k): float(v) for k, v in raw["composite"]["weights"].items()}
        candidates = tuple(
            Candidate(name=str(c["name"]), params=dict(c.get("params") or {}))
            for c in raw["candidates"]
        )
        spec = PhaseSpec(
            phase=str(raw["phase"]),
            split=str(raw["split"]),
            weights=weights,
            guardrails=tuple(Guardrail(**g) for g in raw.get("guardrails") or ()),
            decision=_decision_rule(raw.get("decision") or {}),
            candidates=candidates,
            repetitions=int(raw.get("repetitions", 1)),
            description=str(raw.get("description", "")),
        )
    except (KeyError, TypeError) as exc:
        raise ProtocolError(f"protocole mal formé : {exc}") from exc
    _validate(spec)
    return spec


def _decision_rule(raw: Mapping[str, Any]) -> DecisionRule:
    values = dict(raw)
    if "tiebreak" in values:
        values["tiebreak"] = tuple(str(k) for k in values["tiebreak"])
    if "tiebreak_tolerance" in values:
        values["tiebreak_tolerance"] = {
            str(k): float(v) for k, v in (values["tiebreak_tolerance"] or {}).items()
        }
    return DecisionRule(**values)


def _decision_dict(rule: DecisionRule) -> dict[str, Any]:
    """Sans tolérance, la clé est omise : les protocoles déjà verrouillés gardent leur hash."""
    out = dict(rule.__dict__)
    if out.get("tiebreak_tolerance"):
        out["tiebreak_tolerance"] = dict(out["tiebreak_tolerance"])
    else:
        out.pop("tiebreak_tolerance", None)
    return out


def _validate(spec: PhaseSpec) -> None:
    if not spec.weights or any(w < 0 for w in spec.weights.values()):
        raise ProtocolError("composite.weights : poids positifs requis")
    if abs(sum(spec.weights.values()) - 1.0) > WEIGHT_TOLERANCE:
        raise ProtocolError(f"composite.weights doit sommer à 1 ({sum(spec.weights.values())})")
    if spec.split not in {"dev", "test"}:
        raise ProtocolError(f"split inconnu : {spec.split!r}")
    if spec.repetitions < 1:
        raise ProtocolError("repetitions >= 1")
    if not spec.candidates:
        raise ProtocolError("aucun candidat")
    names = [c.name for c in spec.candidates]
    if len(set(names)) != len(names):
        raise ProtocolError("noms de candidats en double")
    if not 0 < spec.decision.alpha < 1:
        raise ProtocolError("decision.alpha dans ]0, 1[")
    if spec.decision.max_finalists < 1:
        raise ProtocolError("decision.max_finalists >= 1")
    for g in spec.guardrails:
        if g.min is None and g.max is None:
            raise ProtocolError(f"garde-fou sans borne : {g.metric}")


def load_phase(path: Path) -> PhaseSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ProtocolError(f"{path} : dictionnaire attendu")
    return parse_phase(raw)


def lock_protocol(spec: PhaseSpec, run_dir: Path, *, gold_hash: str) -> dict[str, Any]:
    """Fige le protocole au premier appel ; vérifie qu'il n'a pas changé ensuite."""
    lock_path = run_dir / "protocol.lock.json"
    current = {
        "protocol_hash": spec.protocol_hash(),
        "gold_hash": gold_hash,
        "protocol": spec.protocol(),
    }
    if lock_path.exists():
        locked = json.loads(lock_path.read_text(encoding="utf-8"))
        if locked["protocol_hash"] != current["protocol_hash"]:
            raise ProtocolChangedError(
                f"le protocole de {spec.phase} a changé depuis son verrouillage ; "
                "poids, garde-fous et règle de décision ne se modifient pas après les essais"
            )
        if locked["gold_hash"] != gold_hash:
            raise ProtocolChangedError(
                f"le jeu de test a changé depuis le verrouillage de {spec.phase}"
            )
        return locked
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
    return current


def composite_score(
    metrics: Mapping[str, float | None], weights: Mapping[str, float]
) -> float | None:
    """Score composite d'une question.

    Les métriques sans objet (None) sont retirées et les poids restants
    renormalisés ; None si aucune métrique pondérée n'est disponible.
    """
    missing = [m for m in weights if m not in metrics]
    if missing:
        raise ProtocolError(f"métriques absentes du résultat : {missing}")
    available = {m: w for m, w in weights.items() if metrics[m] is not None}
    total = sum(available.values())
    if total == 0:
        return None
    return sum(w * float(metrics[m]) for m, w in available.items()) / total  # type: ignore[arg-type]


def check_guardrails(
    aggregates: Mapping[str, float | None], guardrails: tuple[Guardrail, ...]
) -> list[str]:
    """Violations des garde-fous (liste vide = candidat valide)."""
    return [v for g in guardrails if (v := g.violation(aggregates.get(g.metric))) is not None]
