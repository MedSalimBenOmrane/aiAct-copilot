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
        status: draft                # voir STATUSES
        notes: ""                    # remarques de relecture
        reviewed_at: null            # date de la dernière décision de relecture
        split: dev                   # dev | test (figé une fois pour toutes)
        source: "Lignes directrices de la Commission, p. 12"   # facultatif

Une question hors corpus (`out_of_corpus`) n'a pas d'unité : elle ne compte
que dans les métriques de refus. Son champ ``refusal_reason`` dit pourquoi le
refus est attendu (voir REFUSAL_REASONS). Seules les questions acceptées entrent dans
la séparation dev/test et dans les phases d'évaluation : ``cross_checked``
(accord complet d'une contre-vérification indépendante par un sous-agent IA)
ou ``validated`` (décision de l'utilisateur, jamais attribuée automatiquement).
``disputed`` (désaccord) reste exclu tant que l'utilisateur n'a pas tranché. Une question dont le
texte est vide est un modèle à remplir : elle est ignorée.

Règles d'annotation (``strict=True``, cf. ``eval/gold/ANNOTATION_GUIDE.md``) :
3 à 5 key_points, réponse de référence, difficulté, unités présentes dans
``units.jsonl``, jamais un considérant seul pour une question factuelle ou de
classification.

Usage :

- ``python -m aiact.evaluation.gold <fichier>`` : validation d'un fichier ;
- ``python -m aiact.evaluation.gold --status`` : bilan par type, langue et
  statut, écart aux quotas (``eval/gold/quotas.yaml``) et contrôle de recopie ;
- ``python -m aiact.evaluation.gold --freeze`` : fige ``eval/gold/gold_v1.yaml``
  (split dev/test, une seule fois) et son manifeste d'empreintes SHA-256.

Le split ``test`` est protégé (``select_split(..., allow_test=True, purpose=...)``),
journalisé dans ``eval/gold/test_usage.jsonl`` et utilisable une seule fois.
"""

import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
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
STATUSES = ("draft", "cross_checked", "disputed", "validated", "rejected")
MAX_UNITS = 5  # règle R5 du guide : au-delà, resserrer la question
# Acceptées dans le jeu de test et la séparation dev/test. ``validated`` est
# réservé à une décision de l'utilisateur (outil de relecture).
ACCEPTED_STATUSES = frozenset({"cross_checked", "validated"})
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
EXPECTED_RISKS = (
    "prohibited",
    "high_risk",
    "transparency",
    "gpai",
    "minimal",
    "not_ai_system",
    "not_gpai",  # seulement si regime_tested = gpai
)
_EXCLUSIVE_RISKS = ("minimal", "not_ai_system", "not_gpai")  # ne se cumulent avec rien
# Raison du refus attendu pour une question hors corpus :
# - other_law : la question relève d'un autre texte que l'AI Act et le RGPD ;
# - nonexistent_provision : elle cite une disposition qui n'existe pas ;
# - not_in_corpus : elle demande un fait, un avis ou une donnée absents des textes.
REFUSAL_REASONS = ("other_law", "nonexistent_provision", "not_in_corpus")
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
GOLD_V1_PATH = GOLD_DIR / "gold_v1.yaml"
FREEZE_SEED = 2026  # graine du split gold-v1 (même graine que les bootstraps)
FREEZE_TEST_FRACTION = 1 / 3  # 120 questions : 80 dev / 40 test
TEST_USAGE_LOG = GOLD_DIR / "test_usage.jsonl"  # versionné : chaque usage du test reste visible


@dataclass(frozen=True)
class CrossCheck:
    """Contre-vérification indépendante d'une question par un sous-agent IA neuf.

    Phase à l'aveugle (question et units.jsonl seulement) : ``blind_*``. Phase de
    vérification (fiche visible) : les trois critères et, pour une classification
    tirée d'un cas, la comparaison avec la page du PDF. ``agreement`` est l'accord
    constaté avant toute correction : il ne change plus ensuite.
    """

    checked_at: str
    checker: str
    blind_answer: str
    blind_units: tuple[str, ...] = ()
    blind_expected_risk: tuple[str, ...] = ()
    answer_correct: bool = False
    units_minimal_sufficient: bool = False
    key_points_grounded: bool = False
    pdf_consistent: bool | None = None  # None : pas de cas source à comparer
    agreement: bool = False
    disagreement: str = ""  # une phrase, vide si accord

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CrossCheck":
        fields = dict(raw)
        for key in ("blind_units", "blind_expected_risk"):
            fields[key] = tuple(fields.get(key) or ())
        return cls(**fields)

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["blind_units"] = list(self.blind_units)
        row["blind_expected_risk"] = list(self.blind_expected_risk)
        return row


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
    refusal_reason: str | None = None  # out_of_corpus seulement
    cross_checks: tuple[CrossCheck, ...] = ()  # un par passage, dans l'ordre

    @property
    def cross_check(self) -> CrossCheck | None:
        """Dernier passage de contre-vérification (celui qui fixe le statut)."""
        return self.cross_checks[-1] if self.cross_checks else None

    @property
    def is_template(self) -> bool:
        """Modèle vide à remplir (question sans texte) : ignoré partout."""
        return not self.question.strip()

    @property
    def validated(self) -> bool:
        return self.status == "validated"

    @property
    def accepted(self) -> bool:
        """Entre dans le jeu de test : contre-vérifiée sans désaccord ou validée."""
        return self.status in ACCEPTED_STATUSES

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
        refusal_reason=raw.get("refusal_reason"),
        cross_checks=tuple(CrossCheck.from_dict(c) for c in raw.get("cross_checks") or ()),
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
    single = [str(q.get("id")) for q in raw["questions"] if "cross_check" in q]
    if single:
        raise GoldValidationError(
            [f"{path} : champ cross_check obsolète (liste cross_checks, un par passage) : {single}"]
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
    "refusal_reason",
    "units",
    "key_points",
    "reference_answer",
    "source",
    "notes",
    "reviewed_at",
    "split",
    "cross_checks",
)


def question_to_dict(q: GoldQuestion) -> dict[str, Any]:
    """Représentation YAML d'une question (ordre de lecture humain)."""
    row = asdict(q)
    row["units"] = list(q.units)
    row["key_points"] = list(q.key_points)
    row["expected_risk"] = list(q.expected_risk)
    row["cross_checks"] = [c.to_dict() for c in q.cross_checks]
    optional = {"regime_tested", "expected_risk", "refusal_reason", "cross_checks"}  # si vides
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
        if require_split and q.accepted and q.split is None:
            errors.append(f"{where} split manquant")
        if q.status not in STATUSES:
            errors.append(f"{where} status {q.status!r} hors de {list(STATUSES)}")
        errors.extend(_cross_check_errors(q, where))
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
        errors.extend(_refusal_errors(q, where, strict=strict))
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


def _refusal_errors(q: GoldQuestion, where: str, *, strict: bool) -> list[str]:
    """Raison du refus : réservée au hors corpus, exigée en mode strict."""
    if q.in_corpus:
        return (
            [f"{where} refusal_reason réservé aux questions hors corpus"]
            if q.refusal_reason
            else []
        )
    if q.refusal_reason is None:
        return [f"{where} refusal_reason manquant (hors corpus)"] if strict else []
    if q.refusal_reason not in REFUSAL_REASONS:
        return [f"{where} refusal_reason {q.refusal_reason!r} hors de {list(REFUSAL_REASONS)}"]
    return []


def _cross_check_errors(q: GoldQuestion, where: str) -> list[str]:
    """Chaque passage reste cohérent ; le dernier est jugé contre la fiche actuelle."""
    if not q.cross_checks:
        if q.status in ("cross_checked", "disputed"):
            return [f"{where} status {q.status} sans cross_checks"]
        return []
    errors = []
    last = len(q.cross_checks) - 1
    for n, check in enumerate(q.cross_checks):
        tag = f"{where} cross_checks[{n}]"
        criteria = [check.answer_correct, check.units_minimal_sufficient, check.key_points_grounded]
        if check.pdf_consistent is not None:
            criteria.append(check.pdf_consistent)
        if q.type == "classification":
            if not check.blind_expected_risk:
                errors.append(f"{tag}.blind_expected_risk manquant (classification)")
            if n == last:  # la fiche a pu changer depuis les passages précédents
                criteria.append(set(check.blind_expected_risk) == set(q.expected_risk))
            if q.source and check.pdf_consistent is None:
                errors.append(f"{tag}.pdf_consistent manquant (classification tirée d'un cas)")
        if check.agreement != all(criteria):
            errors.append(f"{tag}.agreement incohérent avec les critères")
        if not check.agreement and not check.disagreement.strip():
            errors.append(f"{tag} : point de désaccord manquant")
    if q.status == "cross_checked" and not q.cross_checks[-1].agreement:
        errors.append(f"{where} cross_checked exige un accord complet au dernier passage")
    if q.status == "cross_checked" and not q.in_corpus and q.cross_checks[-1].blind_units:
        errors.append(f"{where} hors corpus cross_checked alors qu'une unité trouvée y répond")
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
    if "not_gpai" in q.expected_risk and q.regime_tested != "gpai":
        errors.append(f"{where} expected_risk : not_gpai réservé à regime_tested gpai")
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
    errors = validate_gold([q for q in questions if q.accepted], require_split=require_split)
    if errors:
        raise GoldValidationError(errors)


def gold_hash(questions: Iterable[GoldQuestion]) -> str:
    """Empreinte du contenu (indépendante de la mise en forme du YAML)."""
    payload = canonical_json([asdict(q) for q in sorted(questions, key=lambda q: q.id)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def subgroup(q: GoldQuestion) -> str:
    """Sous-groupe représenté des deux côtés du split : régime testé ou raison du refus."""
    return q.regime_tested or q.refusal_reason or ""


def _allocate(
    groups: Mapping[str, Sequence[GoldQuestion]], n_test: int, rng: random.Random
) -> dict[str, int]:
    """Répartit `n_test` entre les sous-groupes d'une strate.

    Un sous-groupe d'au moins deux questions reçoit au moins une question de
    test et en garde au moins une en dev ; le reste suit la proportion (plus
    forts restes, départage au hasard reproductible). Si la strate ne permet
    pas cette garantie, répartition proportionnelle simple.
    """
    total = sum(len(g) for g in groups.values())
    names = sorted(groups)
    rng.shuffle(names)
    floor = {n: 1 if len(groups[n]) >= 2 else 0 for n in names}
    cap = {n: len(groups[n]) - 1 if len(groups[n]) >= 2 else len(groups[n]) for n in names}
    if not sum(floor.values()) <= n_test <= sum(cap.values()):
        floor = dict.fromkeys(names, 0)
        cap = {n: len(groups[n]) for n in names}
    alloc = dict(floor)
    while sum(alloc.values()) < n_test:
        open_ = [n for n in names if alloc[n] < cap[n]]
        best = max(open_, key=lambda n: len(groups[n]) * n_test / total - alloc[n])
        alloc[best] += 1
    return alloc


def assign_split(
    questions: Sequence[GoldQuestion], *, test_fraction: float, seed: int
) -> list[GoldQuestion]:
    """Attribue dev/test, stratifié par (type, langue), de façon déterministe.

    Dans chaque strate, les sous-groupes (`subgroup` : régime testé des
    classifications, raison du refus des questions hors corpus) d'au moins deux
    questions sont représentés des deux côtés. Seules les questions acceptées
    (``cross_checked``, ``validated``) sont séparées ; les autres gardent
    ``split = None``. Refuse de re-séparer un jeu déjà séparé : le split est
    figé une fois pour toutes.
    """
    original = list(questions)
    questions = [q for q in original if q.accepted]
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
        exact = len(group) * test_fraction + carry
        n_test = min(len(group), round(exact))
        carry = exact - n_test
        groups: dict[str, list[GoldQuestion]] = defaultdict(list)
        for q in group:
            groups[subgroup(q)].append(q)
        alloc = _allocate(groups, n_test, rng)
        for name in sorted(groups):
            members = groups[name]
            rng.shuffle(members)
            test_ids.update(q.id for q in members[: alloc[name]])
    # Ajustement final si l'arrondi a dévié de la cible globale (sans vider un sous-groupe).
    ordered = sorted(questions, key=lambda q: q.id)
    rng.shuffle(ordered)
    for q in ordered:
        if len(test_ids) == target_total:
            break
        if len(test_ids) < target_total and q.id not in test_ids:
            if _movable(q, questions, test_ids, to_test=True):
                test_ids.add(q.id)
        elif (
            len(test_ids) > target_total
            and q.id in test_ids
            and _movable(q, questions, test_ids, to_test=False)
        ):
            test_ids.discard(q.id)
    decided = {q.id: replace(q, split="test" if q.id in test_ids else "dev") for q in questions}
    return [decided.get(q.id, q) if q.accepted else q for q in original]


def _movable(
    q: GoldQuestion, questions: Sequence[GoldQuestion], test_ids: set[str], *, to_test: bool
) -> bool:
    """Vrai si déplacer `q` ne vide pas son sous-groupe du côté qu'il quitte."""
    if not subgroup(q):
        return True
    same = [o for o in questions if o.type == q.type and subgroup(o) == subgroup(q)]
    if len(same) < 2:
        return True
    leaving_side = [o for o in same if (o.id in test_ids) != to_test]
    return len(leaving_side) > 1


def coverage_gaps(questions: Sequence[GoldQuestion]) -> list[str]:
    """Sous-groupes (par type) absents d'un côté du split, avec leur effectif."""
    sides: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for q in questions:
        if q.accepted and subgroup(q):
            sides[(q.type, subgroup(q))][q.split or "none"] += 1
    gaps = []
    for (qtype, name), count in sorted(sides.items()):
        missing = [s for s in ("dev", "test") if not count[s]]
        if missing:
            n = sum(count.values())
            gaps.append(f"{qtype}/{name} ({n} question(s)) absent de : {', '.join(missing)}")
    return gaps


class TestSplitLockedError(PermissionError):
    """Le split de test ne se charge qu'avec une option explicite (`allow_test=True`)."""

    __test__ = False  # pas une classe de test pour pytest


class TestSplitUsedError(PermissionError):
    """Le split de test a déjà servi : il ne sert qu'une fois, pour le rapport final."""

    __test__ = False


def select_split(
    questions: Sequence[GoldQuestion],
    split: str,
    *,
    allow_test: bool = False,
    purpose: str = "",
    usage_log: Path | None = None,
) -> list[GoldQuestion]:
    """Questions acceptées du split demandé (brouillons et désaccords n'entrent jamais).

    Le split ``test`` est protégé : il faut ``allow_test=True`` et un
    ``purpose`` ; chaque utilisation est journalisée dans ``usage_log``
    (``eval/gold/test_usage.jsonl`` par défaut, versionné) et une seconde
    utilisation est refusée. Pour la rejouer après un incident, l'utilisateur
    retire lui-même la ligne du journal (la modification reste visible dans git).
    """
    if split not in SPLITS:
        raise ValueError(f"split inconnu : {split!r}")
    selected = [q for q in questions if q.accepted and q.split == split]
    if split == "test":
        _log_test_use(selected, allow_test=allow_test, purpose=purpose,
                      log=usage_log or TEST_USAGE_LOG)  # fmt: skip
    return selected


def _log_test_use(
    selected: Sequence[GoldQuestion], *, allow_test: bool, purpose: str, log: Path
) -> None:
    if not allow_test:
        raise TestSplitLockedError(
            "le split test est réservé au rapport final : passer allow_test=True et un purpose"
        )
    if not purpose.strip():
        raise ValueError("purpose obligatoire pour utiliser le split test")
    if log.exists() and log.read_text(encoding="utf-8").strip():
        raise TestSplitUsedError(
            f"le split test a déjà servi ({log}) : il ne s'utilise qu'une seule fois"
        )
    from aiact.evaluation.tracking import git_commit  # import tardif : MLflow est lourd

    entry = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "purpose": purpose,
        "n_questions": len(selected),
        "gold_hash": gold_hash(selected),
        "git_commit": git_commit(),
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------- gel de gold-v1
def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_path(frozen: Path) -> Path:
    return frozen.with_name(frozen.stem + ".manifest.json")


def freeze_gold(
    sources: Sequence[Path], target: Path, *, test_fraction: float, seed: int
) -> dict[str, Any]:
    """Fige le jeu : sépare dev/test, écrit ``target`` et son manifeste (empreintes SHA-256).

    Toutes les questions doivent être acceptées et valides (mode strict) ; la
    cible ne doit pas exister (un jeu figé ne se refige pas).
    """
    if target.exists():
        raise FileExistsError(f"{target} existe déjà : un jeu figé ne se refige pas")
    questions = [q for path in sources for q in load_gold(path) if not q.is_template]
    pending = [q.id for q in questions if not q.accepted]
    if pending:
        raise ValueError(f"questions non acceptées : {pending}")
    split = sorted(assign_split(questions, test_fraction=test_fraction, seed=seed),
                   key=lambda q: q.id)  # fmt: skip
    check_gold(split, require_split=True)
    counts = Counter(q.split for q in split)
    header = (
        f"Jeu de test gold-v1, figé : {len(split)} questions ({counts['dev']} dev / "
        f"{counts['test']} test), stratifié par type et langue, graine {seed}.\n"
        "Ne pas modifier : l'empreinte est dans le manifeste (verify_frozen)."
    )
    dump_gold(split, target, header=header)
    manifest = {
        "file": target.name,
        "file_sha256": _file_sha256(target),
        "gold_hash": gold_hash(split),
        "dev_hash": gold_hash([q for q in split if q.split == "dev"]),
        "test_hash": gold_hash([q for q in split if q.split == "test"]),
        "n_questions": len(split),
        "n_dev": counts["dev"],
        "n_test": counts["test"],
        "test_fraction": test_fraction,
        "seed": seed,
        "stratification": "type × langue, puis régime testé ou raison du refus",
        "coverage_gaps": coverage_gaps(split),
    }
    manifest_path(target).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def verify_frozen(frozen: Path) -> dict[str, Any]:
    """Vérifie que le fichier figé correspond à son manifeste ; renvoie le manifeste."""
    manifest = json.loads(manifest_path(frozen).read_text(encoding="utf-8"))
    actual = _file_sha256(frozen)
    if actual != manifest["file_sha256"]:
        raise ValueError(
            f"empreinte de {frozen.name} modifiée : {actual} au lieu de {manifest['file_sha256']}"
        )
    return manifest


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
        "Questions générées et contre-vérifiées par IA de la même famille (Claude : un sous-agent",
        "neuf par question, à l'aveugle puis sur la fiche), sans validation humaine complète ;",
        "`validated` est réservé aux décisions de l'utilisateur.",
        "",
        f"Fichiers : {', '.join(p.relative_to(root).as_posix() for p in gold_files(quotas, root))}",
        f"Questions : {len(filled)} (objectif {quotas.total}) ; Modèles vides : {templates}",
        "",
    ]
    lines += _status_summary([q for _, q in filled])
    status_cols = " | ".join(STATUSES)
    lines += [
        "",
        f"| type | langue | quota | {status_cols} | écart (acceptées − quota) |",
        "|---|---|---:|" + "---:|" * (len(STATUSES) + 1),
    ]
    totals: Counter[str] = Counter()
    for t in types:
        for lang in sorted(LANGS, key=lambda x: x != "fr"):
            quota = quotas.quotas.get(t, {}).get(lang, 0)
            row = {st: counts[(t, lang, st)] for st in STATUSES}
            totals.update({"quota": quota, **row})
            lines.append(f"| {t} | {lang} | {quota} | {_cells(row)} | {_accepted(row) - quota} |")
    total_row = {st: totals[st] for st in STATUSES}
    lines.append(
        f"| **total** | | {totals['quota']} | {_cells(total_row)} | "
        f"{_accepted(total_row) - totals['quota']} |"
    )

    if quotas.regime_tested:
        lines += _classification_tables(quotas, [q for _, q in filled])
    if any(q.split for _, q in filled):
        lines += _split_tables([q for _, q in filled])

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

    too_many = [
        f"- [{q.id}] {len(q.units)} unités : {q.question}"
        for _, q in filled
        if q.status != "rejected" and len(q.units) > MAX_UNITS
    ]
    lines += ["", f"## Plus de {MAX_UNITS} unités attendues, R5 ({len(too_many)})", ""]
    lines += too_many or ["Aucune."]
    return "\n".join(lines) + "\n"


def _cells(row: Mapping[str, int]) -> str:
    return " | ".join(str(row[st]) for st in STATUSES)


def _accepted(row: Mapping[str, int]) -> int:
    return sum(row[st] for st in ACCEPTED_STATUSES)


def _status_summary(filled: Sequence[GoldQuestion]) -> list[str]:
    """Nombre de questions par statut et taux d'accord de la contre-vérification."""
    by_status = Counter(q.status for q in filled)
    lines = ["## Statuts", "", "| statut | questions |", "|---|---:|"]
    lines += [f"| {st} | {by_status[st]} |" for st in STATUSES]
    checked = [q for q in filled if q.cross_checks]
    if not checked:
        return [*lines, "", "Taux d'accord avant toute correction : aucune contre-vérification."]
    first = _rate([q.cross_checks[0] for q in checked])
    lines += ["", f"Taux d'accord avant toute correction : {first}"]
    for label, group in (
        ("questions du corpus", [q for q in checked if q.in_corpus]),
        ("questions hors corpus", [q for q in checked if not q.in_corpus]),
    ):
        if group:
            lines.append(f"Taux brut, {label} : {_rate([q.cross_checks[0] for q in group])}")
    for n in range(1, max(len(q.cross_checks) for q in checked)):
        rechecked = [q.cross_checks[n] for q in checked if len(q.cross_checks) > n]
        lines.append(
            f"Passage {n + 1} (questions recontrôlées après correction) : {_rate(rechecked)}"
        )
    if any(len(q.cross_checks) > 1 for q in checked):
        current = _rate([q.cross_checks[-1] for q in checked])
        lines.append(f"Accord actuel (dernier passage de chaque question) : {current}")
    return lines


def _rate(checks: Sequence[CrossCheck]) -> str:
    agreed = sum(c.agreement for c in checks)
    return f"{agreed}/{len(checks)} ({round(100 * agreed / len(checks))} %)"


def _classification_tables(quotas: Quotas, filled: Sequence[GoldQuestion]) -> list[str]:
    """Tableaux de --status : régime testé (avec quotas) et réponse attendue."""
    cls = [q for q in filled if q.type == "classification"]
    regime = Counter((q.regime_tested, q.status) for q in cls)
    lines = [
        "",
        "## Classification par régime testé",
        "",
        f"| regime_tested | quota | {' | '.join(STATUSES)} | écart (acceptées − quota) |",
        "|---|---:|" + "---:|" * (len(STATUSES) + 1),
    ]
    regimes: list[str | None] = [*quotas.regime_tested]
    regimes += sorted({r for r, _ in regime if r not in quotas.regime_tested}, key=str)
    for name in regimes:
        quota = quotas.regime_tested.get(name, 0) if name else 0
        row = {st: regime[(name, st)] for st in STATUSES}
        lines.append(
            f"| {name or '(manquant)'} | {quota} | {_cells(row)} | {_accepted(row) - quota} |"
        )
    expected = Counter((r, q.status) for q in cls for r in q.expected_risk or (None,))
    lines += [
        "",
        "## Réponse attendue (expected_risk)",
        "",
        "Une question à régimes cumulés compte dans chacune de ses valeurs.",
        "",
        f"| expected_risk | {' | '.join(STATUSES)} |",
        "|---|" + "---:|" * len(STATUSES),
    ]
    values: list[str | None] = [*EXPECTED_RISKS]
    values += sorted({r for r, _ in expected if r not in EXPECTED_RISKS}, key=str)
    for name in values:
        row = {st: expected[(name, st)] for st in STATUSES}
        lines.append(f"| {name or '(manquant)'} | {_cells(row)} |")
    return lines


def _split_tables(filled: Sequence[GoldQuestion]) -> list[str]:
    """Tableaux de --status après le gel : dev/test par type et langue, puis par sous-groupe."""
    accepted = [q for q in filled if q.accepted]
    by_stratum = Counter((q.type, q.lang, q.split) for q in accepted)
    lines = [
        "",
        "## Séparation dev / test",
        "",
        "| type | langue | dev | test |",
        "|---|---|---:|---:|",
    ]
    for t, lang in sorted({(q.type, q.lang) for q in accepted}, key=lambda k: (k[0], k[1] != "fr")):
        lines.append(
            f"| {t} | {lang} | {by_stratum[(t, lang, 'dev')]} | {by_stratum[(t, lang, 'test')]} |"
        )
    totals = Counter(q.split for q in accepted)
    lines.append(f"| **total** | | {totals['dev']} | {totals['test']} |")
    sub = Counter(
        ("regime_tested" if q.regime_tested else "refusal_reason", subgroup(q), q.split)
        for q in accepted
        if subgroup(q)
    )
    lines += ["", "| champ | valeur | dev | test |", "|---|---|---:|---:|"]
    for field_, name in sorted({(f, n) for f, n, _ in sub}):
        lines.append(
            f"| {field_} | {name} | {sub[(field_, name, 'dev')]} | {sub[(field_, name, 'test')]} |"
        )
    gaps = coverage_gaps(accepted)
    lines += ["", f"Sous-groupes absents d'un côté ({len(gaps)}) :", ""]
    lines += [f"- {g}" for g in gaps] or ["Aucun."]
    return lines


def _force_utf8_stdout() -> None:
    """Le rapport contient « − », « é »… : une console cp1252 ne sait pas les écrire."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    _force_utf8_stdout()
    if args == ["--freeze"]:
        manifest = freeze_gold(
            sorted((GOLD_DIR / "drafts").glob("*.yaml")),
            GOLD_V1_PATH,
            test_fraction=FREEZE_TEST_FRACTION,
            seed=FREEZE_SEED,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0
    if args == ["--status"]:
        report = status_report(load_quotas(), unit_texts=load_unit_texts())
        print(report, end="")
        return 0
    if len(args) != 1:
        print(
            "usage : python -m aiact.evaluation.gold <gold.yaml> | --status | --freeze",
            file=sys.stderr,
        )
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
