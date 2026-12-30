"""Phase 4 (T-28) : améliorer la recherche. Protocole `config/phase4_retrieval.yaml`.

Le protocole est verrouillé (empreinte) avant tout appel payant ; chaque run vérifie le
verrou et s'arrête si le protocole a changé.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from aiact.config import AI_SYSTEM_ROOT
from aiact.evaluation.phase3 import freeze_digest

PROTOCOL_PATH = AI_SYSTEM_ROOT / "config" / "phase4_retrieval.yaml"
LOCK_PATH = PROTOCOL_PATH.with_suffix(".lock.json")
RUN_DIR = AI_SYSTEM_ROOT / "eval" / "runs" / "phase4"


def load_protocol(path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_lock(
    proto: Mapping[str, Any], lock: Path, *, gold_hash: str, confirm_hash: str
) -> dict[str, Any]:
    """Verrouille le protocole ; refuse de réécrire un verrou pour un contenu différent."""
    current: dict[str, Any] = {
        "protocol_hash": freeze_digest(proto),
        "gold_hash": gold_hash,
        "confirm_gold_hash": confirm_hash,
    }
    if lock.exists():
        locked = json.loads(lock.read_text(encoding="utf-8"))
        if locked["protocol_hash"] != current["protocol_hash"]:
            raise RuntimeError("protocole déjà verrouillé avec un contenu différent")
        return locked
    current["locked_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    lock.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return current


def check_lock(proto: Mapping[str, Any], lock: Path = LOCK_PATH) -> dict[str, Any]:
    if not lock.exists():
        raise RuntimeError("protocole non verrouillé : verrouiller et commiter d'abord")
    locked = json.loads(lock.read_text(encoding="utf-8"))
    if locked["protocol_hash"] != freeze_digest(proto):
        raise RuntimeError("protocole modifié depuis le verrouillage : arrêt")
    return locked
