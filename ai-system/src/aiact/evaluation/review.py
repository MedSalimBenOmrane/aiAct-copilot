"""Relecture des brouillons du jeu de test (chantier B, ticket T-11).

Pour chaque question au statut ``draft`` ou ``disputed`` : affiche la question, le texte
complet de chaque unité attendue avec son lien EUR-Lex, les key_points et la
réponse de référence, puis propose :

- ``v`` valider (refusé si la question ne respecte pas le guide d'annotation) ;
- ``m`` modifier dans l'éditeur (``$VISUAL`` / ``$EDITOR``, sinon Notepad ou vi) ;
- ``r`` rejeter (motif obligatoire) ;
- ``s`` passer, ``q`` quitter.

Chaque décision est écrite aussitôt dans le fichier (``status``, ``notes``,
``reviewed_at``).

Usage : ``python -m aiact.evaluation.review drafts/batch_01.yaml [--all]``
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import yaml

from aiact.domain.legal import LegalUnitId, expand_points
from aiact.evaluation.gold import (
    GOLD_DIR,
    STATUSES,
    UNITS_PATH,
    CrossCheck,
    GoldQuestion,
    GoldValidationError,
    _question_from_dict,
    copy_overlap,
    dump_gold,
    load_gold,
    question_to_dict,
    validate_gold,
)
from aiact.ingestion.guidelines import Guideline, load_guidelines
from aiact.ingestion.report import eurlex_url

CORPUS_MANIFEST_PATH = UNITS_PATH.parent / "corpus_manifest.json"
PROMPT = "[v]alider  [m]odifier  [r]ejeter  [s]uivante  [q]uitter > "
RULE = "─" * 78
# Questions proposées par défaut : brouillons et désaccords de la contre-vérification.
DEFAULT_STATUSES = ("draft", "disputed")
# Identifiant de cas de cases.md : ``clé#n``, ``clé#sN`` (sections), ``clé#cN`` (relus).
_CASE_ID_RE = re.compile(r"(?P<key>[a-z0-9]+(?:-[a-z0-9]+)*)#(?P<mode>[sc]?)\d+")


def source_warnings(source: str, guidelines: Sequence[Guideline]) -> list[str]:
    """Avertissements sur la source : cas extrait automatiquement, projet de lignes directrices."""
    warnings = []
    for match in _CASE_ID_RE.finditer(source):
        if match["mode"] == "s":
            warnings.append(
                f"cas extrait automatiquement ({match.group(0)}) : vérifier le passage dans le PDF"
            )
    for doc in guidelines:
        if doc.is_draft and re.search(rf"\b{re.escape(doc.key)}\b", source):
            warnings.append(
                f"projet de lignes directrices ({doc.key}), non adopté : "
                "la réponse doit reposer sur le texte du règlement"
            )
    return warnings


def render_question(
    q: GoldQuestion,
    *,
    units: Mapping[str, Mapping[str, Any]],
    corpus_manifest: Mapping[str, Any],
    guidelines: Sequence[Guideline] = (),
) -> str:
    """Fiche de relecture d'une question (texte brut)."""
    texts = [units[u]["text"] for u in q.units if u in units]
    copy = (
        f"{copy_overlap(q.question, texts):.2f}"
        if q.lang == "fr"
        else f"non mesurée ({q.lang.upper()}, relecture manuelle)"
    )
    lines = [
        RULE,
        f"[{q.id}] {q.type} · {q.lang} · difficulté {q.difficulty or '?'} · statut {q.status}",
    ]
    if q.type == "classification":
        expected = ", ".join(q.expected_risk) or "?"
        regime = q.regime_tested or "?"
        lines.append(f"Classification : régime testé {regime} · réponse attendue {expected}")
    lines += [
        f"Source : {q.source or '—'}",
        *(f"  ⚠ {w}" for w in source_warnings(q.source, guidelines)),
        f"Recopie : {copy}",
        "",
        "QUESTION",
        q.question,
        "",
        f"UNITÉS ATTENDUES ({len(q.units)})",
    ]
    for unit_id in q.units:
        unit = units.get(unit_id)
        if unit is None:
            lines += [f"■ {unit_id} : ABSENTE de units.jsonl", ""]
            continue
        lines += [
            f"■ {unit_id} — {unit['title']}",
            f"  {eurlex_url(unit_id, corpus_manifest)}",
            *(f"  {line}" for line in unit["text"].splitlines()),
            "",
        ]
    if not q.units:
        lines += ["(aucune : refus attendu)", ""]
    lines.append("KEY POINTS")
    lines += [f"  {i}. {kp}" for i, kp in enumerate(q.key_points, 1)] or ["  (aucun)"]
    lines += ["", "RÉPONSE DE RÉFÉRENCE", q.reference_answer or "(vide)"]
    if q.notes:
        lines += ["", f"NOTES : {q.notes}"]
    for n, check in enumerate(q.cross_checks, 1):
        lines += _render_cross_check(q, check, n)
    return "\n".join(lines) + "\n"


def _render_cross_check(q: GoldQuestion, c: CrossCheck, n: int) -> list[str]:

    def mark(ok: bool | None) -> str:
        return "—" if ok is None else ("oui" if ok else "NON")

    lines = [
        "",
        f"CONTRE-VÉRIFICATION n° {n} ({c.checker}, {c.checked_at}) : "
        f"{'accord' if c.agreement else 'DÉSACCORD'}",
        f"  Réponse à l'aveugle : {c.blind_answer}",
        f"  Unités à l'aveugle : {', '.join(c.blind_units) or '—'}",
    ]
    if q.type == "classification":
        lines.append(f"  expected_risk à l'aveugle : {', '.join(c.blind_expected_risk) or '—'}")
    lines += [
        f"  Réponse juste : {mark(c.answer_correct)} · unités minimales et suffisantes : "
        f"{mark(c.units_minimal_sufficient)} · key_points dans les unités : "
        f"{mark(c.key_points_grounded)} · PDF source : {mark(c.pdf_consistent)}",
    ]
    if c.disagreement:
        lines.append(f"  Désaccord : {c.disagreement}")
    return lines


def units_with_points(units: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Unités du corpus plus leurs points (``AIA:art5(1)(f)``), avec titre et texte."""
    texts = expand_points({k: str(v["text"]) for k, v in units.items()})
    out: dict[str, dict[str, Any]] = {k: dict(v) for k, v in units.items()}
    for unit_id, text in texts.items():
        if unit_id not in out:
            parent = LegalUnitId.parse(unit_id)
            title = units[str(parent.parent)]["title"]
            label = text.split(")", 1)[0]
            out[unit_id] = {"id": unit_id, "title": f"{title}, point {label})", "text": text}
    return out


def _read_header(path: Path) -> str:
    header = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        header.append(line[1:].removeprefix(" "))
    return "\n".join(header)


def review_file(
    path: Path,
    *,
    units: Mapping[str, Mapping[str, Any]],
    corpus_manifest: Mapping[str, Any],
    ask: Callable[[str], str],
    edit: Callable[[str], str],
    out: TextIO,
    now: Callable[[], str],
    statuses: Sequence[str] = DEFAULT_STATUSES,
    guidelines: Sequence[Guideline] = (),
) -> dict[str, int]:
    """Relit les questions de ``path`` dont le statut est dans ``statuses``.

    Returns:
        Nombre de décisions : ``validated``, ``rejected``, ``skipped``.
    """
    header = _read_header(path)
    questions = load_gold(path)
    known = frozenset(units)
    counts: Counter[str] = Counter()

    def save() -> None:
        dump_gold(questions, path, header=header)

    for index, q in enumerate(questions):
        if q.status not in statuses or q.is_template:
            continue
        out.write(
            render_question(q, units=units, corpus_manifest=corpus_manifest, guidelines=guidelines)
        )
        while True:
            choice = ask(PROMPT).strip().lower()[:1]
            if choice == "q":
                return dict(counts)
            if choice == "s":
                counts["skipped"] += 1
                break
            if choice == "v":
                errors = validate_gold([q], strict=True, known_units=known)
                if errors:
                    out.write("Validation refusée :\n" + "".join(f"  - {e}\n" for e in errors))
                    continue
                note = ask("Notes (facultatif) > ").strip()
                q = replace(q, status="validated", notes=note or q.notes, reviewed_at=now())
                questions[index] = q
                save()
                counts["validated"] += 1
                break
            if choice == "r":
                reason = ""
                while not reason:
                    reason = ask("Motif du rejet (obligatoire) > ").strip()
                q = replace(q, status="rejected", notes=reason, reviewed_at=now())
                questions[index] = q
                save()
                counts["rejected"] += 1
                break
            if choice == "m":
                text = yaml.safe_dump(question_to_dict(q), allow_unicode=True, sort_keys=False)
                try:
                    edited = _question_from_dict(yaml.safe_load(edit(text)))
                except (yaml.YAMLError, AttributeError, TypeError) as exc:
                    out.write(f"YAML illisible, modification ignorée : {exc}\n")
                    continue
                if edited.id != q.id:
                    out.write("L'id doit rester inchangé : modification ignorée.\n")
                    continue
                q = replace(edited, reviewed_at=now())
                questions[index] = q
                save()
                out.write(
                    render_question(
                        q, units=units, corpus_manifest=corpus_manifest, guidelines=guidelines
                    )
                )
                continue
            out.write("Choix inconnu.\n")
    return dict(counts)


def edit_in_editor(text: str) -> str:
    """Ouvre ``text`` dans l'éditeur de l'utilisateur et renvoie le texte enregistré."""
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR")
    command = shlex.split(editor, posix=os.name != "nt") if editor else None
    if not command:
        command = ["notepad"] if os.name == "nt" else ["vi"]
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as handle:
        handle.write(text)
        temp = Path(handle.name)
    try:
        subprocess.run([*command, str(temp)], check=True)
        return temp.read_text(encoding="utf-8")
    finally:
        temp.unlink(missing_ok=True)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve(path: str) -> Path:
    """Chemin tel quel s'il existe, sinon relatif à ``eval/gold``."""
    candidate = Path(path)
    return candidate if candidate.exists() else GOLD_DIR / path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", help="fichier YAML (ex. drafts/batch_01.yaml)")
    parser.add_argument("--all", action="store_true", help="relire aussi les décisions")
    args = parser.parse_args(argv)
    path = resolve(args.file)
    with UNITS_PATH.open(encoding="utf-8") as f:
        units = units_with_points({u["id"]: u for u in map(json.loads, f)})
    manifest = json.loads(CORPUS_MANIFEST_PATH.read_text(encoding="utf-8"))
    try:
        counts = review_file(
            path,
            units=units,
            corpus_manifest=manifest,
            ask=input,
            edit=edit_in_editor,
            out=sys.stdout,
            now=_utc_now,
            statuses=STATUSES if args.all else DEFAULT_STATUSES,
            guidelines=load_guidelines(),
        )
    except (GoldValidationError, KeyboardInterrupt, EOFError) as exc:
        print(f"\nArrêt : {exc}", file=sys.stderr)
        return 1
    print(f"\nDécisions : {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
