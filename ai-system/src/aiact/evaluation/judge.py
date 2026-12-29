"""Juge LLM : fidélité et exactitude des réponses, et calibration du juge.

Repris du dépôt de référence, avec trois corrections :
- sorties JSON strictes et vérifiées (le dépôt de référence analysait du texte
  libre de façon fragile) : une sortie illisible lève `JudgeParseError` ;
- un seul modèle juge pour toute la campagne, appelé via le cache ;
- calibration obligatoire sur des annotations humaines (kappa de Cohen).

- fidélité (faithfulness) : extraction des affirmations de la réponse, puis un
  appel par affirmation (soutenue ou non par le contexte) ; None si aucune
  affirmation (ex. refus) ;
- exactitude (answer_correctness) : un appel par élément attendu (key_point).
"""

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

from aiact.domain.ports import LLM

CLAIMS_SYSTEM = (
    "Tu découpes une réponse en affirmations factuelles atomiques et autonomes. "
    'Réponds uniquement en JSON : {"claims": ["...", "..."]}. '
    "Ignore les formules de politesse et les refus. Liste vide si aucune affirmation."
)
SUPPORT_SYSTEM = (
    "Tu vérifies si une affirmation est entièrement soutenue par les extraits juridiques "
    'fournis, sans connaissance extérieure. Réponds uniquement en JSON : {"verdict": "yes"} '
    'ou {"verdict": "no"}.'
)
KEY_POINT_SYSTEM = (
    "Tu vérifies si une réponse contient un élément attendu (même formulé autrement). "
    'Réponds uniquement en JSON : {"verdict": "yes"} ou {"verdict": "no"}.'
)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class JudgeParseError(ValueError):
    """Sortie du juge non conforme au format JSON attendu."""


def _parse_json(text: str) -> dict:
    match = _JSON_OBJECT.search(text)
    if not match:
        raise JudgeParseError(f"aucun objet JSON dans la sortie du juge : {text[:200]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"JSON invalide : {text[:200]!r}") from exc
    if not isinstance(data, dict):
        raise JudgeParseError("objet JSON attendu")
    return data


def _verdict(text: str) -> bool:
    verdict = _parse_json(text).get("verdict")
    if verdict not in ("yes", "no"):
        raise JudgeParseError(f"verdict inattendu : {verdict!r}")
    return verdict == "yes"


class Judge:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def extract_claims(self, answer: str) -> list[str]:
        out = self._llm.generate(CLAIMS_SYSTEM, f"Réponse :\n{answer}")
        claims = _parse_json(out.text).get("claims")
        if not isinstance(claims, list) or not all(isinstance(c, str) for c in claims):
            raise JudgeParseError("`claims` doit être une liste de chaînes")
        return [c.strip() for c in claims if c.strip()]

    def claim_supported(self, claim: str, contexts: Sequence[str]) -> bool:
        joined = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        prompt = f"Extraits :\n{joined}\n\nAffirmation : {claim}"
        return _verdict(self._llm.generate(SUPPORT_SYSTEM, prompt).text)

    def faithfulness(self, answer: str, contexts: Sequence[str]) -> float | None:
        claims = self.extract_claims(answer)
        if not claims:
            return None
        supported = sum(self.claim_supported(c, contexts) for c in claims)
        return supported / len(claims)

    def key_point_covered(self, answer: str, key_point: str) -> bool:
        prompt = f"Réponse :\n{answer}\n\nÉlément attendu : {key_point}"
        return _verdict(self._llm.generate(KEY_POINT_SYSTEM, prompt).text)

    def answer_correctness(self, answer: str, key_points: Sequence[str]) -> float | None:
        if not key_points:
            return None
        return sum(self.key_point_covered(answer, k) for k in key_points) / len(key_points)


GROUPED_SYSTEM = (
    "Tu évalues une réponse juridique. On te donne des extraits numérotés, une réponse et "
    "une liste numérotée d'éléments attendus.\n"
    "1. Découpe la réponse en affirmations factuelles atomiques et autonomes. Ignore la "
    "phrase de refus et les formules de politesse.\n"
    "2. Pour chaque affirmation, indique si elle est entièrement soutenue par les extraits, "
    "sans aucune connaissance extérieure.\n"
    "3. Pour chaque élément attendu, dans l'ordre, indique si la réponse le contient, même "
    "formulé autrement.\n"
    'Réponds uniquement en JSON : {"claims": [{"text": "...", "supported": true}], '
    '"key_points": [true, false]}. Liste « claims » vide si la réponse n\'affirme rien.'
)


class GroupedJudge:
    """Juge groupé (phase 3) : un seul appel par réponse, les extraits envoyés une fois, un
    verdict par affirmation et un par élément attendu. Sortie JSON vérifiée."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def evaluate(self, answer: str, contexts: Sequence[str], key_points: Sequence[str]) -> dict:
        passages = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        expected = "\n".join(f"{i + 1}. {k}" for i, k in enumerate(key_points)) or "(aucun)"
        prompt = f"Extraits :\n{passages}\n\nRéponse :\n{answer}\n\nÉléments attendus :\n{expected}"
        data = _parse_json(self._llm.generate(GROUPED_SYSTEM, prompt).text)
        claims, kps = data.get("claims"), data.get("key_points")
        if not isinstance(claims, list) or not all(
            isinstance(c, dict)
            and isinstance(c.get("text"), str)
            and isinstance(c.get("supported"), bool)
            for c in claims
        ):
            raise JudgeParseError("`claims` : liste de {text, supported} attendue")
        if (
            not isinstance(kps, list)
            or len(kps) != len(key_points)
            or not all(isinstance(k, bool) for k in kps)
        ):
            raise JudgeParseError("`key_points` : un booléen par élément attendu")
        return {
            "faithfulness": sum(c["supported"] for c in claims) / len(claims) if claims else None,
            "coverage": sum(kps) / len(kps) if kps else None,
            "claims": claims,
            "key_points": kps,
        }


# --- Juge v2 (phase 3) : preuve citée pour chaque élément attendu -----------------------

_ELLIPSIS = re.compile(r"\[\s*(?:…|\.{3})\s*\]|…|\.{3}")
_NOISE = re.compile(r"\[[^\]\n]{0,12}\]|\[\d*\s*$")  # citations [n], citation coupée


def _norm(text: str) -> str:
    """Mots seuls : sans casse, accents, ponctuation, Markdown ni citations [n]."""
    text = unicodedata.normalize("NFKD", _NOISE.sub(" ", text).lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", text))


def quoted_in(evidence: str, text: str) -> bool:
    """Le passage cité par le juge figure-t-il dans la réponse ? Comparaison sans casse,
    accents, ponctuation, Markdown ni citations [n] ; « … » ou « [...] » sépare des
    fragments, tous exigés, chacun formé de mots entiers."""
    body = _norm(text)
    fragments = [_norm(f) for f in _ELLIPSIS.split(evidence)]
    fragments = [f for f in fragments if f]
    return bool(fragments) and all(f" {f} " in f" {body} " for f in fragments)


class EvidenceJudge:
    """Juge v2 : un appel par réponse (consignes dans `system`, fixées par le protocole v2).

    - La ligne « Classification : X » est retirée avant l'appel (le macro-F1 la mesure).
    - Pour chaque élément attendu, le juge cite le passage de la réponse qui le prouve ; un
      élément déclaré présent sans passage, ou dont le passage ne figure pas dans la réponse,
      est compté absent (`unproven`).
    - Sortie inutilisable : une seule nouvelle demande, qui rappelle l'erreur (autre clé de
      cache) ; au second échec, `JudgeParseError`.
    """

    def __init__(self, llm: LLM, system: str, *, retries: int = 1) -> None:
        self._llm, self._system, self._retries = llm, system, retries

    def evaluate(
        self,
        answer: str,
        contexts: Sequence[str],
        key_points: Sequence[str],
        *,
        question: str = "",
    ) -> dict:
        from aiact.evaluation.answers import strip_classification

        body = strip_classification(answer).strip()
        passages = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        expected = "\n".join(f"{i + 1}. {k}" for i, k in enumerate(key_points)) or "(aucun)"
        prompt = (
            f"Question :\n{question}\n\nExtraits :\n{passages}\n\nRéponse :\n{body}\n\n"
            f"Éléments attendus :\n{expected}"
        )
        error = ""
        for attempt in range(self._retries + 1):
            ask = (
                prompt
                if not error
                else (
                    f"{prompt}\n\nTa sortie précédente était inutilisable ({error}). "
                    "Réponds uniquement par l'objet JSON demandé."
                )
            )
            try:
                out = self._parse(self._llm.generate(self._system, ask).text, body, key_points)
            except JudgeParseError as e:
                error = str(e)
                continue
            return {**out, "attempts": attempt + 1}
        raise JudgeParseError(error)

    @staticmethod
    def _parse(text: str, body: str, key_points: Sequence[str]) -> dict:
        data = _parse_json(text)
        claims, kps = data.get("claims"), data.get("key_points")
        if not isinstance(claims, list) or not all(
            isinstance(c, dict)
            and isinstance(c.get("text"), str)
            and isinstance(c.get("supported"), bool)
            for c in claims
        ):
            raise JudgeParseError("`claims` : liste de {text, supported} attendue")
        if (
            not isinstance(kps, list)
            or len(kps) != len(key_points)
            or not all(
                isinstance(k, dict)
                and isinstance(k.get("present"), bool)
                and isinstance(k.get("evidence", ""), str)
                for k in kps
            )
        ):
            raise JudgeParseError("`key_points` : un {present, evidence} par élément attendu")
        proven = [k["present"] and quoted_in(k.get("evidence", ""), body) for k in kps]
        return {
            "faithfulness": sum(c["supported"] for c in claims) / len(claims) if claims else None,
            "coverage": sum(proven) / len(proven) if proven else None,
            "claims": claims,
            "key_points": proven,
            "evidence": [k.get("evidence", "") for k in kps],
            "unproven": sum(k["present"] for k in kps) - sum(proven),
        }


# --- Calibration --------------------------------------------------------------


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Kappa de Cohen entre deux annotateurs (étiquettes catégorielles)."""
    if len(a) != len(b) or not a:
        raise ValueError("deux séquences non vides de même longueur attendues")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] * cb[label] for label in set(ca) | set(cb)) / n**2
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


@dataclass(frozen=True)
class Calibration:
    n: int
    agreement: float
    kappa: float
    threshold: float

    @property
    def passed(self) -> bool:
        return self.kappa >= self.threshold


def calibrate(
    human: Sequence[Hashable],
    judge: Sequence[Hashable],
    *,
    threshold: float = 0.6,
    min_n: int = 30,
) -> Calibration:
    """Accord juge / annotations humaines. Le juge n'est utilisable que si `passed`."""
    if len(human) < min_n:
        raise ValueError(f"au moins {min_n} annotations humaines requises ({len(human)})")
    agreement = sum(h == j for h, j in zip(human, judge, strict=True)) / len(human)
    return Calibration(len(human), agreement, cohen_kappa(human, judge), threshold)


def model_family(model_id: str) -> str:
    """Famille d'un modèle : premier mot de l'identifiant, sans préfixe de fournisseur.

    `claude-sonnet-5-5` → `claude` ; `mistral/mistral-large` → `mistral` ;
    `eu.anthropic.claude-…` → `claude`.
    """
    name = model_id.lower().rsplit("/", 1)[-1]
    parts = [p for p in re.split(r"[.:]", name) if p]
    for part in parts:
        head = re.split(r"[-_]", part)[0]
        if head and head not in {"eu", "us", "apac", "global", "anthropic", "openai", "meta"}:
            return head
    return name


def same_family_warnings(judge_model: str, candidate_models: Sequence[str]) -> list[str]:
    """Candidats de la même famille que le juge (biais possible, à signaler au rapport)."""
    family = model_family(judge_model)
    return [
        f"juge {judge_model} et candidat {m} de la même famille ({family}) : biais possible"
        for m in candidate_models
        if model_family(m) == family
    ]
