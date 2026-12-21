"""Rapport de contrôle du corpus (chantier A, étape 5).

Affiche les comptes, les unités connues, un tirage reproductible d'unités avec
leur URL EUR-Lex (pour relecture humaine) et les unités modifiées par un acte.

Usage : ``python -m aiact.ingestion.report [--n 10] [--seed 1689] [--celex 32026R1744]``
"""

import argparse
import json
import random
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from aiact.config import AI_SYSTEM_ROOT, load_config
from aiact.domain.legal import LegalUnitId
from aiact.ingestion.build import MANIFEST_FILE, UNITS_FILE, load_units
from aiact.ingestion.download import CORPUS_CONFIG_PATH

EURLEX_HTML_URL = "https://eur-lex.europa.eu/legal-content/FR/TXT/HTML/?uri=CELEX:"
KNOWN_UNITS = ("AIA:art5(1)", "AIA:art6(1)", "AIA:art4a", "RGPD:art4(11)", "RGPD:art33(1)")
OMNIBUS_CELEX = "32026R1744"


def eurlex_url(unit_id: str, corpus_manifest: Mapping[str, Any]) -> str:
    """URL EUR-Lex de l'unité, avec l'ancre de son article, annexe ou considérant."""
    unit = LegalUnitId.parse(unit_id)
    role = "original" if unit.kind == "rec" else "consolidated"
    celex = next(
        s["celex"] for s in corpus_manifest["sources"] if s["act"] == unit.act and s["role"] == role
    )
    prefix = {"art": "art", "ann": "anx", "rec": "rct"}[unit.kind]
    return f"{EURLEX_HTML_URL}{celex}#{prefix}_{unit.number}"


def sample(units: Sequence[Mapping[str, Any]], n: int, *, seed: int) -> list[Mapping[str, Any]]:
    """Tirage sans remise, reproductible (graine fixe)."""
    return random.Random(seed).sample(list(units), n)


def modified_by(units: Sequence[Mapping[str, Any]], celex: str) -> list[Mapping[str, Any]]:
    """Unités dont ``modified_by`` contient ``celex``, dans l'ordre du corpus."""
    return [u for u in units if celex in u["modified_by"]]


def _excerpt(text: str, width: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1689)
    parser.add_argument("--celex", default=OMNIBUS_CELEX)
    args = parser.parse_args(argv)

    config = load_config(CORPUS_CONFIG_PATH)
    processed = AI_SYSTEM_ROOT / config["processed_dir"]
    manifest = json.loads((processed / MANIFEST_FILE).read_text(encoding="utf-8"))
    units = load_units(processed / UNITS_FILE)
    by_id = {u["id"]: u for u in units}

    print(f"corpus_version {manifest['corpus_version']} ({manifest['total']} unités)")
    for act, counts in manifest["counts"].items():
        print(f"  {act:<5} " + ", ".join(f"{t} {n}" for t, n in counts.items()))

    print("\n## Unités connues")
    for unit_id in KNOWN_UNITS:
        unit = by_id.get(unit_id)
        status = _excerpt(unit["text"]) if unit else "ABSENTE"
        print(f"- {unit_id} : {status}")

    print(f"\n## {args.n} unités tirées au hasard (graine {args.seed})")
    for unit in sample(units, args.n, seed=args.seed):
        print(f"- {unit['id']} [{unit['type']}] {unit['title']}")
        print(f"  {eurlex_url(unit['id'], manifest)}")
        print(f"  {_excerpt(unit['text'])}")

    touched = modified_by(units, args.celex)
    print(f"\n## Unités modifiées par {args.celex} ({len(touched)})")
    for unit in touched:
        print(f"- {unit['id']} [{unit['type']}] {_excerpt(unit['title'], 90)}")
    return 0 if all(u in by_id for u in KNOWN_UNITS) else 1


if __name__ == "__main__":
    sys.exit(main())
