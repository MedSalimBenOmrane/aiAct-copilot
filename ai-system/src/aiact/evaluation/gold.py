"""Jeu de test (gold) : format, validation, empreinte et séparation dev/test figée.

Format YAML :

    version: 1
    questions:
      - id: q001
        question: "Quelles pratiques d'IA sont interdites ?"
        lang: fr                     # fr | en
        type: factual                # voir QUESTION_TYPES
        units: [AIA:art5(1)]         # niveau paragraphe ; vide si hors corpus
        key_points: ["..."]          # éléments attendus dans la réponse
        split: dev                   # dev | test (figé une fois pour toutes)
        source: "Lignes directrices de la Commission, cas 3"   # facultatif

Une question hors corpus (`out_of_corpus`) n'a pas d'unité : elle ne compte
que dans les métriques de refus.

Usage en ligne de commande : `uv run python -m aiact.evaluation.gold <fichier>`.
"""

import hashlib
import random
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from aiact.cache import canonical_json
from aiact.domain.legal import InvalidLegalUnitError, LegalUnitId

QUESTION_TYPES = frozenset(
    {"factual", "multi_article", "classification", "cross_act", "out_of_corpus"}
)
LANGS = frozenset({"fr", "en"})
SPLITS = frozenset({"dev", "test"})


@dataclass(frozen=True)
class GoldQuestion:
    id: str
    question: str
    lang: str
    type: str
    units: tuple[str, ...] = ()
    key_points: tuple[str, ...] = ()
    split: str | None = None
    source: str = ""

    @property
    def in_corpus(self) -> bool:
        return self.type != "out_of_corpus"

    @property
    def expects_refusal(self) -> bool:
        return not self.in_corpus


class GoldValidationError(ValueError):
    def __init__(self, errors: list[str]) -> None:
        super().__init__("jeu de test invalide :\n- " + "\n- ".join(errors))
        self.errors = errors


def _question_from_dict(raw: dict[str, Any]) -> GoldQuestion:
    return GoldQuestion(
        id=str(raw.get("id", "")),
        question=str(raw.get("question", "")),
        lang=str(raw.get("lang", "")),
        type=str(raw.get("type", "")),
        units=tuple(raw.get("units") or ()),
        key_points=tuple(raw.get("key_points") or ()),
        split=raw.get("split"),
        source=str(raw.get("source", "")),
    )


def load_gold(path: Path) -> list[GoldQuestion]:
    """Lit un fichier gold YAML (sans le valider : voir `validate_gold`)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("questions"), list):
        raise GoldValidationError([f"{path} : clé `questions` (liste) attendue"])
    return [_question_from_dict(q) for q in raw["questions"]]


def dump_gold(questions: Sequence[GoldQuestion], path: Path) -> None:
    """Écrit un fichier gold YAML (utilisé une seule fois pour figer le split)."""
    rows = []
    for q in questions:
        row = asdict(q)
        row["units"] = list(q.units)
        row["key_points"] = list(q.key_points)
        if not row["source"]:
            del row["source"]
        rows.append(row)
    text = yaml.safe_dump(
        {"version": 1, "questions": rows}, allow_unicode=True, sort_keys=False, width=100
    )
    path.write_text(text, encoding="utf-8")


def validate_gold(questions: Sequence[GoldQuestion], *, require_split: bool = False) -> list[str]:
    """Retourne la liste des erreurs (vide si le jeu est valide)."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_texts: dict[str, str] = {}
    if not questions:
        errors.append("aucune question")
    for q in questions:
        where = f"[{q.id or '?'}]"
        if not q.id:
            errors.append(f"{where} id manquant")
        elif q.id in seen_ids:
            errors.append(f"{where} id en double")
        seen_ids.add(q.id)
        text = " ".join(q.question.casefold().split())
        if not text:
            errors.append(f"{where} question vide")
        elif text in seen_texts:
            errors.append(f"{where} même question que [{seen_texts[text]}]")
        seen_texts.setdefault(text, q.id)
        if q.lang not in LANGS:
            errors.append(f"{where} lang {q.lang!r} hors de {sorted(LANGS)}")
        if q.type not in QUESTION_TYPES:
            errors.append(f"{where} type {q.type!r} hors de {sorted(QUESTION_TYPES)}")
        if q.split is not None and q.split not in SPLITS:
            errors.append(f"{where} split {q.split!r} hors de {sorted(SPLITS)}")
        if require_split and q.split is None:
            errors.append(f"{where} split manquant")
        for unit in q.units:
            try:
                LegalUnitId.parse(unit)
            except InvalidLegalUnitError as exc:
                errors.append(f"{where} unité invalide : {exc}")
        if len(set(q.units)) != len(q.units):
            errors.append(f"{where} unités en double")
        if q.in_corpus:
            if not q.units:
                errors.append(f"{where} question dans le corpus sans unité attendue")
            if not q.key_points:
                errors.append(f"{where} question dans le corpus sans key_points")
        elif q.units:
            errors.append(f"{where} question hors corpus avec des unités")
        if q.type == "cross_act" and len({u.split(":", 1)[0] for u in q.units}) < 2:
            errors.append(f"{where} cross_act doit citer l'AI Act ET le RGPD")
        if q.type == "multi_article":
            articles = {str(LegalUnitId.parse(u).at_level("article")) for u in q.units if _ok(u)}
            if len(articles) < 2:
                errors.append(f"{where} multi_article doit couvrir au moins 2 articles")
    return errors


def _ok(unit: str) -> bool:
    try:
        LegalUnitId.parse(unit)
    except InvalidLegalUnitError:
        return False
    return True


def check_gold(questions: Sequence[GoldQuestion], *, require_split: bool = False) -> None:
    """Lève `GoldValidationError` si le jeu est invalide."""
    errors = validate_gold(questions, require_split=require_split)
    if errors:
        raise GoldValidationError(errors)


def gold_hash(questions: Iterable[GoldQuestion]) -> str:
    """Empreinte du contenu (indépendante de la mise en forme du YAML)."""
    payload = canonical_json([asdict(q) for q in sorted(questions, key=lambda q: q.id)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assign_split(
    questions: Sequence[GoldQuestion], *, test_fraction: float, seed: int
) -> list[GoldQuestion]:
    """Attribue dev/test, stratifié par (type, langue), de façon déterministe.

    Refuse de re-séparer un jeu déjà séparé : le split est figé une fois pour toutes.
    """
    if any(q.split is not None for q in questions):
        raise ValueError("split déjà attribué : il est figé et ne se recalcule pas")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction doit être dans ]0, 1[")
    strata: dict[tuple[str, str], list[GoldQuestion]] = defaultdict(list)
    for q in sorted(questions, key=lambda q: q.id):
        strata[(q.type, q.lang)].append(q)
    rng = random.Random(seed)
    test_ids: set[str] = set()
    # Arrondi par strate avec report du reste pour atteindre la cible globale.
    target_total = round(len(questions) * test_fraction)
    carry = 0.0
    for key in sorted(strata):
        group = strata[key]
        rng.shuffle(group)
        exact = len(group) * test_fraction + carry
        n_test = min(len(group), round(exact))
        carry = exact - n_test
        test_ids.update(q.id for q in group[:n_test])
    # Ajustement final si l'arrondi a dévié de la cible globale.
    ordered = sorted(questions, key=lambda q: q.id)
    rng.shuffle(ordered)
    for q in ordered:
        if len(test_ids) == target_total:
            break
        if len(test_ids) < target_total and q.id not in test_ids:
            test_ids.add(q.id)
        elif len(test_ids) > target_total and q.id in test_ids:
            test_ids.discard(q.id)
    return [
        GoldQuestion(**{**asdict(q), "split": "test" if q.id in test_ids else "dev"})
        for q in questions
    ]


def select_split(questions: Sequence[GoldQuestion], split: str) -> list[GoldQuestion]:
    if split not in SPLITS:
        raise ValueError(f"split inconnu : {split!r}")
    return [q for q in questions if q.split == split]


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("usage : python -m aiact.evaluation.gold <gold.yaml>", file=sys.stderr)
        return 2
    questions = load_gold(Path(args[0]))
    errors = validate_gold(questions, require_split=True)
    for error in errors:
        print(error)
    counts: dict[str, int] = defaultdict(int)
    for q in questions:
        counts[f"{q.split}/{q.type}/{q.lang}"] += 1
    for key in sorted(counts):
        print(f"{key}: {counts[key]}")
    print(f"{len(questions)} questions, {len(errors)} erreur(s), empreinte {gold_hash(questions)}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
