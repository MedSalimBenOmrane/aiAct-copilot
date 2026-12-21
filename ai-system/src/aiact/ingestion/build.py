"""Construction du corpus : ``data/processed/units.jsonl`` (chantier A).

Chaîne : fichiers de ``data/raw`` (vérifiés contre ``manifest.json``) ->
``parse`` -> ``clean`` -> contrôles des comptes -> écriture.

- ``units.jsonl`` : une unité par ligne, champs ``id, act, type, parent,
  path, title, text, modified_by, corpus_version``. Ordre : pour chaque
  acte, articles (et leurs paragraphes ou points), annexes (et leurs points),
  puis considérants.
- ``corpus_version`` : SHA-256 du fichier sans ce champ (JSON compact, clés
  dans l'ordre ci-dessus, UTF-8, une ligne par unité terminée par ``\\n``).
- ``corpus_manifest.json`` : version, sources (CELEX, SHA-256), comptes par
  acte et par type. Aucun horodatage : deux builds identiques donnent les
  mêmes octets.

Usage : ``python -m aiact.ingestion.build``
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiact.config import AI_SYSTEM_ROOT, load_config
from aiact.ingestion.clean import clean_units
from aiact.ingestion.download import CORPUS_CONFIG_PATH, Source, load_manifest, load_sources, sync
from aiact.ingestion.parse import UNIT_TYPES, Unit, parse_consolidated, parse_recitals, toc_counts

UNIT_FIELDS = ("id", "act", "type", "parent", "path", "title", "text", "modified_by")
UNITS_FILE = "units.jsonl"
MANIFEST_FILE = "corpus_manifest.json"


class BuildError(RuntimeError):
    """Le corpus produit ne correspond pas aux sources ou aux comptes attendus."""


@dataclass(frozen=True)
class BuildResult:
    corpus_version: str
    counts: dict[str, dict[str, int]]
    total: int


def _record(unit: Unit) -> dict[str, Any]:
    return {name: getattr(unit, name) for name in UNIT_FIELDS}


def _line(record: Mapping[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"


def compute_corpus_version(records: Iterable[Mapping[str, Any]]) -> str:
    """SHA-256 des enregistrements sans ``corpus_version`` (cf. docstring du module)."""
    digest = hashlib.sha256()
    for record in records:
        digest.update(_line(record).encode("utf-8"))
    return digest.hexdigest()


def load_units(path: Path) -> list[dict[str, Any]]:
    """Relit ``units.jsonl``."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _verify_raw(sources: Sequence[Source], raw_dir: Path) -> dict[str, Any]:
    report = sync(sources, raw_dir, offline=True)
    bad = {celex: status for celex, status in report.status.items() if status != "unchanged"}
    if bad:
        raise BuildError(
            f"sources absentes ou modifiées : {bad} (lancer `python -m aiact.ingestion.download`)"
        )
    return load_manifest(raw_dir)


def _counts(units: Sequence[Unit]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {}
    for unit in units:
        counts.setdefault(unit.act, Counter())[unit.type] += 1
    return {
        act: {t: counter[t] for t in UNIT_TYPES if counter[t]} for act, counter in counts.items()
    }


def _check_counts(
    counts: Mapping[str, Mapping[str, int]],
    toc: Mapping[str, Mapping[str, int]],
    expected: Mapping[str, Mapping[str, int]],
) -> None:
    errors = []
    for act in sorted(set(expected) | set(counts)):
        if act not in expected:
            errors.append(f"{act} : aucun compte attendu dans corpus.yaml")
            continue
        for unit_type, want in expected[act].items():
            got = counts.get(act, {}).get(unit_type, 0)
            in_toc = toc.get(act, {}).get(unit_type, 0)
            if got != want or in_toc != want:
                errors.append(
                    f"{act} {unit_type} : {got} produits, {in_toc} dans la table des matières, "
                    f"{want} attendus"
                )
    if errors:
        raise BuildError("comptes incorrects :\n  " + "\n  ".join(errors))


def build_corpus(
    sources: Sequence[Source],
    raw_dir: Path,
    processed_dir: Path,
    *,
    expected_counts: Mapping[str, Mapping[str, int]],
) -> BuildResult:
    """Construit ``units.jsonl`` et ``corpus_manifest.json``.

    Raises:
        BuildError: Source absente ou modifiée, ou comptes différents de la
            table des matières et de ``expected_counts``.
    """
    indexed = [s for s in sources if s.role != "control"]
    manifest = _verify_raw(indexed, raw_dir)

    units: list[Unit] = []
    toc: dict[str, dict[str, int]] = {}
    for act in dict.fromkeys(s.act for s in indexed):
        recitals: list[Unit] = []
        for source in (s for s in indexed if s.act == act):
            data = (raw_dir / source.filename).read_bytes()
            structure = toc_counts(data)
            if source.role == "consolidated":
                units.extend(parse_consolidated(data, act=act))
                toc.setdefault(act, {}).update(
                    {k: v for k, v in structure.items() if k != "considerant"}
                )
            else:
                recitals.extend(parse_recitals(data, act=act))
                toc.setdefault(act, {})["considerant"] = structure.get("considerant", 0)
        units.extend(recitals)

    units = clean_units(units)
    counts = _counts(units)
    _check_counts(counts, toc, expected_counts)

    records = [_record(u) for u in units]
    version = compute_corpus_version(records)
    processed_dir.mkdir(parents=True, exist_ok=True)
    with (processed_dir / UNITS_FILE).open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(_line({**record, "corpus_version": version}))
    corpus_manifest = {
        "corpus_version": version,
        "units_file": UNITS_FILE,
        "sources": [
            {
                "celex": s.celex,
                "act": s.act,
                "role": s.role,
                "sha256": manifest["sources"][s.celex]["sha256"],
            }
            for s in indexed
        ],
        "counts": counts,
        "total": len(records),
    }
    text = json.dumps(corpus_manifest, ensure_ascii=False, indent=2) + "\n"
    (processed_dir / MANIFEST_FILE).write_text(text, encoding="utf-8", newline="\n")
    return BuildResult(corpus_version=version, counts=counts, total=len(records))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    config = load_config(CORPUS_CONFIG_PATH)
    try:
        result = build_corpus(
            load_sources(),
            AI_SYSTEM_ROOT / config["raw_dir"],
            AI_SYSTEM_ROOT / config["processed_dir"],
            expected_counts=config["expected_counts"],
        )
    except BuildError as exc:
        print(f"ERREUR {exc}", file=sys.stderr)
        return 1
    print(f"corpus_version {result.corpus_version}")
    for act, counts in result.counts.items():
        print(f"  {act:<5} " + ", ".join(f"{t} {n}" for t, n in counts.items()))
    print(f"  total {result.total} unités")
    return 0


if __name__ == "__main__":
    sys.exit(main())
