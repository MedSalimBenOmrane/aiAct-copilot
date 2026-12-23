"""Jeu de test (gold) : format, validation, empreinte et séparation dev/test figée.

Format YAML :

    version: 1
    questions:
      - id: q001
        question: "Quelles pratiques d'IA sont interdites ?"
        lang: fr                     # fr | en
        type: factual                # voir QUESTION_TYPES
        units: [AIA:art5(1)]         # niveau paragraphe ; vide si hors corpus
        key_points: ["..."]          # 3 à 5 affirmations vérifiables
        reference_answer: "..."      # 2 à 4 phrases, avec citations
        difficulty: easy             # easy | medium | hard
        status: draft                # draft | validated | rejected
        notes: ""                    # remarques de relecture
        reviewed_at: null            # date de la dernière décision de relecture
        split: dev                   # dev | test (figé une fois pour toutes)
        source: "Lignes directrices de la Commission, p. 12"   # facultatif

Une question hors corpus (`out_of_corpus`) n'a pas d'unité : elle ne compte
que dans les métriques de refus. Seules les questions `validated` entrent dans
la séparation dev/test et dans les phases d'évaluation. Une question dont le
texte est vide est un modèle à remplir : elle est ignorée.

Règles d'annotation (``strict=True``, cf. ``eval/gold/ANNOTATION_GUIDE.md``) :
3 à 5 key_points, réponse de référence, difficulté, unités présentes dans
``units.jsonl``, jamais un considérant seul pour une question factuelle ou de
classification.

Usage :

- ``python -m aiact.evaluation.gold <fichier>`` : validation d'un fichier ;
- ``python -m aiact.evaluation.gold --status`` : bilan par type, langue et
  statut, écart aux quotas (``eval/gold/quotas.yaml``) et contrôle de recopie.
"""

import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from aiact.cache import canonical_json
from aiact.config import AI_SYSTEM_ROOT
from aiact.domain.legal import InvalidLegalUnitError, LegalUnitId, expand_points

QUESTION_TYPES = frozenset(
    {"factual", "definition", "multi_article", "classification", "cross_act", "out_of_corpus"}
)
LANGS = frozenset({"fr", "en"})
SPLITS = frozenset({"dev", "test"})
STATUSES = ("draft", "validated", "rejected")
DIFFICULTIES = frozenset({"easy", "medium", "hard"})
KEY_POINTS_RANGE = (3, 5)
# Question de classification : deux champs distincts.
# - regime_tested : le régime sur lequel la question porte (quotas dans quotas.yaml),
#   même si la réponse est négative ;
# - expected_risk : la bonne réponse, une ou plusieurs valeurs si les régimes se
#   cumulent ; pour une question à variante, le cas de base.
REGIMES_TESTED = (
    "prohibited",
    "high_risk_annex_iii",
    "high_risk_annex_i",
    "art6_3_exception",
    "transparency",
    "gpai",
    "minimal",
)
EXPECTED_RISKS = ("prohibited", "high_risk", "transparency", "gpai", "minimal", "not_ai_system")
_EXCLUSIVE_RISKS = ("minimal", "not_ai_system")  # ne se cumulent avec rien
# Citation d'un point par le paragraphe : « AIA:art5(1), point f) ».
_POINT_CITATION_RE = re.compile(
    r"(?P<unit>(?:AIA|RGPD):(?:art|ann)[0-9IVXLC]+[a-z]?\([0-9A-Za-z.]+\))\)?,\s+points?\s+"
    r"(?P<point>[a-z])(?:\s+(?:bis|ter))?\)"
)
_CITED_UNIT_RE = re.compile(r"(?:AIA|RGPD):(?:art|ann|rec)[0-9IVXLC]+[a-z]?(?:\([^()\s]+\))*")
# Types pour lesquels un considérant seul ne suffit jamais (obligations).
NO_RECITAL_ALONE = frozenset({"factual", "classification"})

GOLD_DIR = AI_SYSTEM_ROOT / "eval" / "gold"
QUOTAS_PATH = GOLD_DIR / "quotas.yaml"
UNITS_PATH = AI_SYSTEM_ROOT / "data" / "processed" / "units.jsonl"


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
    reference_answer: str = ""
    difficulty: str | None = None
    status: str = "draft"
    notes: str = ""
    reviewed_at: str | None = None
    regime_tested: str | None = None
    expected_risk: tuple[str, ...] = ()

    @property
    def is_template(self) -> bool:
        """Modèle vide à remplir (question sans texte) : ignoré partout."""
        return not self.question.strip()

    @property
    def validated(self) -> bool:
        return self.status == "validated"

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
        source=str(raw.get("source") or ""),
        reference_answer=str(raw.get("reference_answer") or ""),
        difficulty=raw.get("difficulty"),
        status=str(raw.get("status") or "draft"),
        notes=str(raw.get("notes") or ""),
        reviewed_at=raw.get("reviewed_at"),
        regime_tested=raw.get("regime_tested"),
        expected_risk=tuple(raw.get("expected_risk") or ()),
    )


def load_gold(path: Path) -> list[GoldQuestion]:
    """Lit un fichier gold YAML (sans le valider : voir `validate_gold`)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("questions"), list):
        raise GoldValidationError([f"{path} : clé `questions` (liste) attendue"])
    legacy = [str(q.get("id")) for q in raw["questions"] if "risk_level" in q]
    if legacy:
        raise GoldValidationError(
            [f"{path} : champ risk_level obsolète (regime_tested + expected_risk) : {legacy}"]
        )
    return [_question_from_dict(q) for q in raw["questions"]]


_FIELD_ORDER = (
    "id",
    "status",
    "type",
    "regime_tested",
    "expected_risk",
    "lang",
    "difficulty",
    "question",
    "units",
    "key_points",
    "reference_answer",
    "source",
    "notes",
    "reviewed_at",
    "split",
)


def question_to_dict(q: GoldQuestion) -> dict[str, Any]:
    """Représentation YAML d'une question (ordre de lecture humain)."""
    row = asdict(q)
    row["units"] = list(q.units)
    row["key_points"] = list(q.key_points)
    row["expected_risk"] = list(q.expected_risk)
    optional = {"regime_tested", "expected_risk"}  # classification seulement
    return {key: row[key] for key in _FIELD_ORDER if key not in optional or row[key]}


def dump_gold(questions: Sequence[GoldQuestion], path: Path, *, header: str = "") -> None:
    """Écrit un fichier gold YAML (brouillons, relecture, split figé)."""
    rows = [question_to_dict(q) for q in questions]
    text = yaml.safe_dump(
        {"version": 1, "questions": rows}, allow_unicode=True, sort_keys=False, width=100
    )
    prefix = "".join(f"# {line}\n".replace("# \n", "#\n") for line in header.splitlines())
    path.write_text(prefix + text, encoding="utf-8", newline="\n")


def validate_gold(
    questions: Sequence[GoldQuestion],
    *,
    require_split: bool = False,
    strict: bool = False,
    known_units: frozenset[str] | set[str] | None = None,
) -> list[str]:
    """Retourne la liste des erreurs (vide si le jeu est valide).

    Args:
        require_split: Exige un split pour chaque question validée.
        strict: Applique les règles d'annotation de gold-v1 (cf. docstring).
        known_units: Identifiants de ``units.jsonl`` ; si fourni, chaque unité
            attendue doit en faire partie.
    """
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_texts: dict[str, str] = {}
    if not questions:
        errors.append("aucune question")
    for q in questions:
        where = f"[{q.id or '?'}]"
        if q.is_template:
            if q.id in seen_ids:
                errors.append(f"{where} id en double")
            seen_ids.add(q.id)
            continue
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
        if require_split and q.validated and q.split is None:
            errors.append(f"{where} split manquant")
        if q.status not in STATUSES:
            errors.append(f"{where} status {q.status!r} hors de {list(STATUSES)}")
        if q.difficulty is not None and q.difficulty not in DIFFICULTIES:
            errors.append(f"{where} difficulty {q.difficulty!r} hors de {sorted(DIFFICULTIES)}")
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
        if known_units is not None:
            errors.extend(
                f"{where} unité {u} absente de units.jsonl" for u in q.units if u not in known_units
            )
        if strict:
            errors.extend(_strict_errors(q, where))
    return errors


def _classification_errors(q: GoldQuestion, where: str) -> list[str]:
    if q.type != "classification":
        return [
            f"{where} {name} réservé aux questions classification"
            for name, value in (
                ("regime_tested", q.regime_tested),
                ("expected_risk", q.expected_risk),
            )
            if value
        ]
    errors = []
    if q.regime_tested is None:
        errors.append(f"{where} regime_tested manquant (classification)")
    elif q.regime_tested not in REGIMES_TESTED:
        errors.append(f"{where} regime_tested {q.regime_tested!r} hors de {list(REGIMES_TESTED)}")
    if not q.expected_risk:
        errors.append(f"{where} expected_risk manquant (classification)")
    errors.extend(
        f"{where} expected_risk {r!r} hors de {list(EXPECTED_RISKS)}"
        for r in q.expected_risk
        if r not in EXPECTED_RISKS
    )
    if len(set(q.expected_risk)) != len(q.expected_risk):
        errors.append(f"{where} expected_risk contient une valeur en double")
    for alone in _EXCLUSIVE_RISKS:
        if alone in q.expected_risk and len(q.expected_risk) > 1:
            errors.append(f"{where} expected_risk : {alone} exclut toute autre valeur")
    return errors


def _strict_errors(q: GoldQuestion, where: str) -> list[str]:
    errors = []
    errors.extend(_classification_errors(q, where))
    for match in _POINT_CITATION_RE.finditer(q.reference_answer):
        unit, point = match["unit"], match["point"]
        errors.append(
            f"{where} la réponse cite {match.group(0)!r} : citer le point {unit}({point}) "
            "et l'attendre comme unité"
        )
    for cited in dict.fromkeys(_CITED_UNIT_RE.findall(q.reference_answer)):
        if cited not in q.units:
            errors.append(f"{where} unité {cited} citée par la réponse mais non attendue")
    lo, hi = KEY_POINTS_RANGE
    if q.in_corpus and not lo <= len(q.key_points) <= hi:
        errors.append(f"{where} {lo} à {hi} key_points attendus ({len(q.key_points)})")
    if not q.reference_answer.strip():
        errors.append(f"{where} réponse de référence manquante")
    if q.difficulty is None:
        errors.append(f"{where} difficulty manquante")
    if (
        q.type in NO_RECITAL_ALONE
        and q.units
        and all(u.split(":", 1)[-1].startswith("rec") for u in q.units)
    ):
        errors.append(f"{where} considérant seul pour une question {q.type}")
    return errors


def _ok(unit: str) -> bool:
    try:
        LegalUnitId.parse(unit)
    except InvalidLegalUnitError:
        return False
    return True


def check_gold(questions: Sequence[GoldQuestion], *, require_split: bool = False) -> None:
    """Lève `GoldValidationError` si le jeu est invalide (questions validées seulement)."""
    errors = validate_gold([q for q in questions if q.validated], require_split=require_split)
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

    Seules les questions ``validated`` sont séparées ; les autres gardent
    ``split = None``. Refuse de re-séparer un jeu déjà séparé : le split est
    figé une fois pour toutes.
    """
    original = list(questions)
    questions = [q for q in original if q.validated]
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
    decided = {
        q.id: GoldQuestion(**{**asdict(q), "split": "test" if q.id in test_ids else "dev"})
        for q in questions
    }
    return [decided.get(q.id, q) if q.validated else q for q in original]


def select_split(questions: Sequence[GoldQuestion], split: str) -> list[GoldQuestion]:
    """Questions validées du split demandé (les brouillons n'entrent jamais)."""
    if split not in SPLITS:
        raise ValueError(f"split inconnu : {split!r}")
    return [q for q in questions if q.validated and q.split == split]


# ------------------------------------------------------------- contrôle de recopie

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_STOPWORDS_TEXT = """
    le la les l un une des de du d et ou à au aux en dans par pour sur sous avec
    sans entre vers chez ce cet cette ces c se s sa son ses leur leurs lui y qui que
    qu quoi dont où est sont être été a ont avoir il elle ils elles on nous vous je
    j tu me m te t ne n pas plus moins très tout tous toute toutes quel quelle quels
    quelles lorsque quand si comme mais donc or ni car selon doit doivent peut
    peuvent faut fait même aussi alors
    the a an of to in on for and or is are was were be been being with by as at from
    that this these those it its what which who whom whose does do did must can
    could should would may might has have had how when where if any our we my i they
    their them not no there than then so such into about under over also
"""
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def content_words(text: str) -> set[str]:
    """Mots pleins d'un texte : minuscules, sans chiffres ni mots outils (FR et EN)."""
    words = _WORD_RE.findall(unicodedata.normalize("NFC", text).casefold())
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


def _stem(word: str) -> str:
    """Pluriel ramené au singulier (règle minimale, suffisante pour mesurer la recopie)."""
    return word[:-1] if len(word) > 3 and word[-1] in "sx" else word


def copy_overlap(question: str, unit_texts: Iterable[str]) -> float:
    """Part des mots pleins de la question qui figurent dans le texte de ses unités.

    0 = aucun mot repris, 1 = tous les mots pleins de la question viennent du
    texte. Au-dessus du seuil de ``quotas.yaml`` (0,35), la question recopie
    l'article et doit être réécrite.
    """
    asked = {_stem(w) for w in content_words(question)}
    if not asked:
        return 0.0
    source = {_stem(w) for text in unit_texts for w in content_words(text)}
    return len(asked & source) / len(asked)


# ------------------------------------------------------------------ quotas et bilan


@dataclass(frozen=True)
class Quotas:
    """Contenu de ``eval/gold/quotas.yaml``."""

    total: int
    copy_threshold: float
    files: tuple[str, ...]
    quotas: dict[str, dict[str, int]] = field(default_factory=dict)
    regime_tested: dict[str, int] = field(default_factory=dict)


def load_quotas(path: Path = QUOTAS_PATH) -> Quotas:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    quotas = {t: {lang: int(n) for lang, n in v.items()} for t, v in raw["quotas"].items()}
    unknown = set(quotas) - QUESTION_TYPES
    if unknown:
        raise ValueError(f"types inconnus dans {path} : {sorted(unknown)}")
    total = sum(sum(v.values()) for v in quotas.values())
    if total != raw["total"]:
        raise ValueError(f"{path} : la somme des quotas ({total}) diffère de total")
    regimes = {k: int(n) for k, n in (raw.get("regime_tested") or {}).items()}
    if regimes:
        unknown = set(regimes) - set(REGIMES_TESTED)
        if unknown:
            raise ValueError(f"{path} : regime_tested inconnus : {sorted(unknown)}")
        expected = sum(quotas.get("classification", {}).values())
        if sum(regimes.values()) != expected:
            raise ValueError(
                f"{path} : la somme des regime_tested ({sum(regimes.values())}) "
                f"diffère du quota classification ({expected})"
            )
    return Quotas(
        total=int(raw["total"]),
        copy_threshold=float(raw["copy_threshold"]),
        files=tuple(raw["files"]),
        quotas=quotas,
        regime_tested=regimes,
    )


def load_unit_texts(path: Path = UNITS_PATH) -> dict[str, str]:
    """Texte de chaque unité de ``units.jsonl`` et de chacun de ses points, par identifiant."""
    with path.open(encoding="utf-8") as f:
        return expand_points({u["id"]: u["text"] for u in map(json.loads, f) if u})


def gold_files(quotas: Quotas, root: Path = GOLD_DIR) -> list[Path]:
    paths: list[Path] = []
    for pattern in quotas.files:
        paths.extend(sorted(root.glob(pattern)))
    return paths


def status_report(quotas: Quotas, *, root: Path = GOLD_DIR, unit_texts: Mapping[str, str]) -> str:
    """Bilan Markdown : comptes par type, langue et statut, écart aux quotas, recopie."""
    questions: list[tuple[Path, GoldQuestion]] = []
    for path in gold_files(quotas, root):
        questions.extend((path, q) for q in load_gold(path))
    templates = sum(q.is_template for _, q in questions)
    filled = [(p, q) for p, q in questions if not q.is_template]

    counts: Counter[tuple[str, str, str]] = Counter((q.type, q.lang, q.status) for _, q in filled)
    types = list(quotas.quotas) + sorted({q.type for _, q in filled} - set(quotas.quotas))
    lines = [
        "# Bilan du jeu de test",
        "",
        f"Fichiers : {', '.join(p.relative_to(root).as_posix() for p in gold_files(quotas, root))}",
        f"Questions : {len(filled)} (objectif {quotas.total}) ; Modèles vides : {templates}",
        "",
        "| type | langue | quota | brouillons | validées | rejetées | écart (validées − quota) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    totals = Counter()
    for t in types:
        for lang in sorted(LANGS, key=lambda x: x != "fr"):
            quota = quotas.quotas.get(t, {}).get(lang, 0)
            row = [counts[(t, lang, st)] for st in STATUSES]
            gap = row[1] - quota
            totals.update(
                {"quota": quota, "draft": row[0], "validated": row[1], "rejected": row[2]}
            )
            lines.append(f"| {t} | {lang} | {quota} | {row[0]} | {row[1]} | {row[2]} | {gap} |")
    lines.append(
        f"| **total** | | {totals['quota']} | {totals['draft']} | {totals['validated']} | "
        f"{totals['rejected']} | {totals['validated'] - totals['quota']} |"
    )

    if quotas.regime_tested:
        lines += _classification_tables(quotas, [q for _, q in filled])

    errors = validate_gold(
        [q for _, q in questions], strict=True, known_units=frozenset(unit_texts)
    )
    lines += ["", f"## Erreurs d'annotation ({len(errors)})", ""]
    lines += [f"- {e}" for e in errors] or ["Aucune."]

    flagged = []
    for _, q in filled:
        if q.in_corpus and q.status != "rejected" and q.lang == "fr":
            score = copy_overlap(q.question, (unit_texts.get(u, "") for u in q.units))
            if score > quotas.copy_threshold:
                flagged.append(f"- [{q.id}] {score:.2f} : {q.question}")
    english = sum(q.lang == "en" for _, q in filled)
    lines += ["", f"## Recopie au-dessus de {quotas.copy_threshold} ({len(flagged)})", ""]
    lines += flagged or ["Aucune."]
    lines += ["", f"Questions EN non contrôlées ({english}) : relecture manuelle de la recopie."]
    return "\n".join(lines) + "\n"


def _classification_tables(quotas: Quotas, filled: Sequence[GoldQuestion]) -> list[str]:
    """Tableaux de --status : régime testé (avec quotas) et réponse attendue."""
    cls = [q for q in filled if q.type == "classification"]
    regime = Counter((q.regime_tested, q.status) for q in cls)
    lines = [
        "",
        "## Classification par régime testé",
        "",
        "| regime_tested | quota | brouillons | validées | rejetées | écart |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    regimes: list[str | None] = [*quotas.regime_tested]
    regimes += sorted({r for r, _ in regime if r not in quotas.regime_tested}, key=str)
    for name in regimes:
        quota = quotas.regime_tested.get(name, 0) if name else 0
        row = [regime[(name, st)] for st in STATUSES]
        lines.append(
            f"| {name or '(manquant)'} | {quota} | {row[0]} | {row[1]} | {row[2]} "
            f"| {row[1] - quota} |"
        )
    expected = Counter((r, q.status) for q in cls for r in q.expected_risk or (None,))
    lines += [
        "",
        "## Réponse attendue (expected_risk)",
        "",
        "Une question à régimes cumulés compte dans chacune de ses valeurs.",
        "",
        "| expected_risk | brouillons | validées | rejetées |",
        "|---|---:|---:|---:|",
    ]
    values: list[str | None] = [*EXPECTED_RISKS]
    values += sorted({r for r, _ in expected if r not in EXPECTED_RISKS}, key=str)
    for name in values:
        row = [expected[(name, st)] for st in STATUSES]
        lines.append(f"| {name or '(manquant)'} | {row[0]} | {row[1]} | {row[2]} |")
    return lines


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if args == ["--status"]:
        report = status_report(load_quotas(), unit_texts=load_unit_texts())
        print(report, end="")
        return 0
    if len(args) != 1:
        print("usage : python -m aiact.evaluation.gold <gold.yaml> | --status", file=sys.stderr)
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
