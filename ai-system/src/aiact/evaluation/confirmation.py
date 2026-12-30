"""Jeu de confirmation de la phase 4 (T-28) : figé avant les essais, utilisé une seule fois.

Les 40 questions s'écrivent avec le guide de gold-v1 et la même double vérification ;
elles ne portent pas de split. `freeze_confirmation` les fige avec un manifeste
(empreintes SHA-256) ; `load_confirmation` vérifie l'empreinte, exige un motif et
journalise l'usage : un second chargement est refusé (règle « une seule fois, à l'étape D »).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aiact.evaluation.gold import (
    GOLD_DIR,
    GoldQuestion,
    gold_hash,
    load_gold,
    manifest_path,
    validate_gold,
)

CONFIRM_V1_PATH = GOLD_DIR / "confirm_v1.yaml"
# T-18 : les 40 questions de confirm-v1 + 20 hors corpus ; même journal d usage (un seul usage)
CONFIRM_V2_PATH = GOLD_DIR / "confirm_v2.yaml"
CONFIRM_USAGE_LOG = GOLD_DIR / "confirm_usage.jsonl"


class ConfirmationUsedError(PermissionError):
    """Le jeu de confirmation a déjà servi : il ne sert qu'une fois."""


def _sha256(path: Path) -> str:
    """Empreinte du contenu en fins de ligne LF : identique dans une copie Windows (CRLF) et
    dans le dépôt Git (LF, `.gitattributes`)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def freeze_confirmation(source: Path, target: Path) -> dict[str, Any]:
    """Fige le jeu : toutes les questions acceptées et valides, puis fichier et manifeste."""
    if target.exists():
        raise FileExistsError(f"{target} existe déjà : le jeu de confirmation ne se refige pas")
    questions = load_gold(source)
    rejected = [q.id for q in questions if not q.accepted]
    if rejected:
        raise ValueError(f"questions non acceptées : {', '.join(rejected)}")
    errors = validate_gold(questions)
    if errors:
        raise ValueError("questions invalides : " + " ; ".join(errors))
    target.write_bytes(source.read_bytes())
    manifest = {
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source.name,
        "n_questions": len(questions),
        "by_type": dict(Counter(q.type for q in questions)),
        "by_lang": dict(Counter(q.lang for q in questions)),
        "gold_hash": gold_hash(questions),
        "file_sha256": _sha256(target),
    }
    manifest_path(target).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_confirmation(
    frozen: Path = CONFIRM_V1_PATH,
    *,
    purpose: str,
    usage_log: Path = CONFIRM_USAGE_LOG,
    run_id: str | None = None,
) -> list[GoldQuestion]:
    """Charge le jeu figé une seule fois (empreinte vérifiée, usage journalisé). Avec `run_id`,
    la même exécution peut le rouvrir pour reprendre après une panne (T-18, avenant n° 4) ;
    toute autre exécution est refusée."""
    if not purpose.strip():
        raise ValueError("purpose obligatoire pour utiliser le jeu de confirmation")
    manifest = json.loads(manifest_path(frozen).read_text(encoding="utf-8"))
    actual = _sha256(frozen)
    if actual != manifest["file_sha256"]:
        raise ValueError(f"empreinte de {frozen.name} modifiée : {actual}")
    resume = False
    if usage_log.exists() and usage_log.read_text(encoding="utf-8").strip():
        past = [json.loads(x) for x in usage_log.read_text(encoding="utf-8").splitlines() if x]
        if run_id is None or any(e.get("run_id") != run_id for e in past):
            raise ConfirmationUsedError(f"le jeu de confirmation a déjà servi ({usage_log})")
        resume = True
    questions = load_gold(frozen)
    entry: dict[str, Any] = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "purpose": purpose,
        "n_questions": len(questions),
        "gold_hash": gold_hash(questions),
    }
    if run_id is not None:
        entry |= {"run_id": run_id, "resume": resume}
    usage_log.parent.mkdir(parents=True, exist_ok=True)
    with usage_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return questions
