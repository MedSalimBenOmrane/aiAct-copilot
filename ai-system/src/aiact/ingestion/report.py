"""Rapport de contrôle du corpus (chantier A, étape 5).

Affiche les comptes, les unités connues, un tirage reproductible d'unités avec
leur URL EUR-Lex (pour relecture humaine) et les unités modifiées par un acte.

Écrit ``data/reports/corpus_v1_report.md`` (``report_file`` de ``config/corpus.yaml``).

Usage : ``python -m aiact.ingestion.report [--n 10] [--seed 1689] [--celex 32026R1744]``
"""

import argparse
import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from aiact.config import AI_SYSTEM_ROOT, load_config
from aiact.domain.legal import LegalUnitId
from aiact.ingestion.build import MANIFEST_FILE, UNITS_FILE, load_units
from aiact.ingestion.download import CORPUS_CONFIG_PATH
from aiact.ingestion.parse import UNIT_TYPES

EURLEX_HTML_URL = "https://eur-lex.europa.eu/legal-content/FR/TXT/HTML/?uri=CELEX:"
KNOWN_UNITS = ("AIA:art5(1)", "AIA:art6(1)", "AIA:art4a", "RGPD:art4(11)", "RGPD:art33(1)")
OMNIBUS_CELEX = "32026R1744"
DEFAULT_N = 10
DEFAULT_SEED = 1689
_CONFIG = load_config(CORPUS_CONFIG_PATH)
REPORT_PATH = AI_SYSTEM_ROOT / _CONFIG["report_file"]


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


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_report(
    units: Sequence[Mapping[str, Any]],
    corpus_manifest: Mapping[str, Any],
    *,
    n: int,
    seed: int,
    celex: str,
    known: Sequence[str] = KNOWN_UNITS,
) -> str:
    """Rapport Markdown, déterministe (aucun horodatage)."""
    by_id = {u["id"]: u for u in units}
    out = [
        "# Rapport de contrôle du corpus",
        "",
        "Généré par `python -m aiact.ingestion.report` ; ne pas modifier à la main.",
        "",
        f"- `corpus_version` : `{corpus_manifest['corpus_version']}`",
        f"- Unités : {corpus_manifest['total']}",
        "",
        "## Comptes",
        "",
        "| Acte | " + " | ".join(UNIT_TYPES) + " | total |",
        "|---|" + "---:|" * (len(UNIT_TYPES) + 1),
    ]
    for act, counts in corpus_manifest["counts"].items():
        cells = [str(counts.get(t, 0)) for t in UNIT_TYPES]
        out.append(f"| {act} | " + " | ".join(cells) + f" | {sum(counts.values())} |")

    out += ["", "## Unités connues", ""]
    for unit_id in known:
        unit = by_id.get(unit_id)
        if unit is None:
            out.append(f"- **{unit_id}** : ABSENTE")
        else:
            url = eurlex_url(unit_id, corpus_manifest)
            out.append(f"- **{unit_id}** ([EUR-Lex]({url})) : {_excerpt(unit['text'])}")

    out += ["", f"## {n} unités tirées au hasard (graine {seed})", ""]
    for i, unit in enumerate(sample(units, n, seed=seed), start=1):
        url = eurlex_url(unit["id"], corpus_manifest)
        out += [
            f"### {i}. `{unit['id']}` ({unit['type']})",
            "",
            f"{unit['title']} — [EUR-Lex]({url})",
            "",
            *(f"> {line}" for line in unit["text"].splitlines()),
            "",
        ]

    touched = modified_by(units, celex)
    out += [
        f"## Unités modifiées par {celex} ({len(touched)})",
        "",
        "| Unité | Type | Titre | Lien |",
        "|---|---|---|---|",
    ]
    for unit in touched:
        url = eurlex_url(unit["id"], corpus_manifest)
        title = _cell(_excerpt(unit["title"], 90))
        out.append(f"| `{unit['id']}` | {unit['type']} | {title} | [EUR-Lex]({url}) |")
    return "\n".join(out) + "\n"


def build_report(
    *, n: int = DEFAULT_N, seed: int = DEFAULT_SEED, celex: str = OMNIBUS_CELEX
) -> str:
    """Rapport du corpus versionné (``data/processed``)."""
    processed = AI_SYSTEM_ROOT / _CONFIG["processed_dir"]
    manifest = json.loads((processed / MANIFEST_FILE).read_text(encoding="utf-8"))
    units = load_units(processed / UNITS_FILE)
    return render_report(units, manifest, n=n, seed=seed, celex=celex)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--celex", default=OMNIBUS_CELEX)
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    args = parser.parse_args(argv)
    text = build_report(n=args.n, seed=args.seed, celex=args.celex)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8", newline="\n")
    print(f"rapport écrit : {args.output}")
    return 1 if "ABSENTE" in text else 0


if __name__ == "__main__":
    sys.exit(main())
