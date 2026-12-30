"""Adaptateurs du mode simulé (`AIACT_MODE=simulated`) : même agent, mêmes prompts et mêmes
réglages que la mesure, mais la recherche, le reranking et les LLM sont remplacés par des
calculs locaux déterministes. Aucun appel réseau, aucun identifiant, aucune dépense.

Scénarios déclenchés par un mot-clé dans la question (pour le site et les tests) :
- `[[refus]]` : le LLM répond par la phrase de refus ;
- `[[remplace]]` : la 1re réponse cite un passage inexistant, la 2e tentative la remplace ;
- `[[panne]]` : Gemma tombe en panne, le repli (Nova simulé) répond ;
- `[[budget]]` : le registre de la question est dépassé (erreur de budget) ;
- `[[lent]]` : flux lent (déconnexion, durée maximale) ;
- `[[classe]]` : la réponse se termine par « Classification : haut risque » (valeur autorisée) ;
- `[[classe-libre]]` : elle se termine par une formulation libre, hors des valeurs autorisées.
Une question hors sujet (recette, météo…) est refusée par le vrai filtre de l'agent ; un
article inexistant (« article 120 de l'AI Act ») donne le vrai avis du code.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aiact.domain.models import Chunk
from aiact.domain.retrieval_ops import fill

CORPUS_PATH = Path(__file__).with_name("corpus.json")
DIM = 256
OFF_TOPIC_WORDS = ("recette", "météo", "football", "bourse", "horoscope")
# Coûts fictifs inscrits au registre de la question (pour exercer quotas et plafonds).
COSTS = {"analysis": 0.0002, "rerank": 0.002, "answer": 0.003, "fallback": 0.004, "embed": 0.0}
WORST_CASE_USD = COSTS["analysis"] + 3 * COSTS["rerank"] + 2 * (COSTS["answer"] + COSTS["fallback"])
_WORD = re.compile(r"\w+", re.UNICODE)
_PASSAGE = re.compile(r"^\[(\d+)\] (.+?)(?=\n\n\[\d+\] |\Z)", re.M | re.S)


def _body(passage: str) -> str:
    """Corps du passage, sans la ligne d'en-tête (« Règlement … › Article 5 — … »)."""
    lines = passage.strip().split("\n")
    return " ".join(lines[1:] if len(lines) > 1 and "›" in lines[0] else lines)


def load_corpus(path: Path = CORPUS_PATH) -> list[Chunk]:
    raw = json.loads(path.read_text(encoding="utf-8"))["chunks"]
    return [Chunk(c["id"], c["text"], c["source"], int(c["n_tokens"]), tuple(c["units"]),
                  dict(c.get("metadata") or {})) for c in raw]  # fmt: skip


STOPWORDS = frozenset(
    [
        "une",
        "des",
        "les",
        "est",
        "que",
        "qui",
        "pour",
        "par",
        "dans",
        "sur",
        "aux",
        "son",
        "ses",
        "sont",
        "quel",
        "quels",
        "quelle",
        "quelles",
        "avec",
        "cette",
        "ces",
        "leur",
        "leurs",
        "pas",
        "plus",
        "elle",
        "ils",
        "elles",
        "nous",
        "vous",
        "être",
        "été",
        "ont",
        "comme",
        "tout",
        "tous",
    ]
)


def words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in STOPWORDS]


def hash_vector(text: str) -> np.ndarray:
    """Sac de mots haché (déterministe, indépendant de la machine), normalisé."""
    v = np.zeros(DIM, dtype=np.float32)
    for w in words(text):
        v[int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "little") % DIM] += 1.0
    n = float(np.linalg.norm(v))
    return v / n if n else v


@dataclass
class SimulatedServices:
    """Dépendances de l'agent en mode simulé, avec un registre de coût fourni par l'API."""

    chunks: list[Chunk]
    ledger: Any  # check(usd) / record(model, usd, n) : registre de la question en cours
    chunk_delay_s: float = 0.0
    slow_delay_s: float = 0.5
    sleep: Callable[[float], None] = time.sleep
    mode: str = "simulated"

    def __post_init__(self) -> None:
        self.ids = [c.id for c in self.chunks]
        self.cmap = {c.id: c for c in self.chunks}
        self.matrix = np.stack([hash_vector(c.text) for c in self.chunks])

    def _spend(self, kind: str) -> None:
        self.ledger.check(COSTS[kind])
        self.ledger.record(f"simulated-{kind}", COSTS[kind], 1 if kind == "rerank" else 0)

    # -- recherche
    def embed_query(self, text: str) -> np.ndarray:
        return hash_vector(text)

    def dense(self, vec: np.ndarray) -> list[str]:
        scores = self.matrix @ vec
        order = np.lexsort((np.asarray(self.ids), -scores))
        return [self.ids[i] for i in order[:400]]

    def window(self, ids: Sequence[str]) -> list[str]:
        return fill(list(ids), self.cmap, 19000, 200)

    def rerank(self, question: str, ids: list[str]) -> list[tuple[str, float]]:
        self._spend("rerank")
        q = set(words(question))
        scored = [(i, len(q & set(words(self.cmap[i].text))) / (len(q) or 1)) for i in ids]
        return sorted(scored, key=lambda x: (-x[1], x[0]))

    # -- LLM
    def analyze(self, question: str) -> str:
        self._spend("analysis")
        low = question.lower()
        acts = []
        if any(k in low for k in ("ia", "ai act", "intelligence artificielle", "système")):
            acts.append("AIA")
        if any(k in low for k in ("rgpd", "données", "personnelle", "traitement")):
            acts.append("RGPD")
        return json.dumps({
            "acts": acts or ["AIA"],
            "classification": "haut risque" in low,
            "off_topic": any(k in low for k in OFF_TOPIC_WORDS),
            "queries": [question[:300]],
        }, ensure_ascii=False)  # fmt: skip

    def answer(self, system: str, user: str, on_text: Callable[[str], None]) -> str:
        if "[[budget]]" in user:
            from aiact.adapters.reranking.bedrock import BudgetExceededError

            raise BudgetExceededError("registre de la question dépassé (simulé)")
        if "[[panne]]" in user:
            raise ConnectionError("Gemma simulé indisponible")
        self._spend("answer")
        text = self._compose(system, user)
        delay = self.slow_delay_s if "[[lent]]" in user else self.chunk_delay_s
        for k, word in enumerate(text.split(" ")):
            if delay:
                self.sleep(delay)
            on_text(word if k == 0 else " " + word)
        return text

    def fallback_answer(self, system: str, user: str) -> str:
        self._spend("fallback")
        return self._compose("B", user)

    def _compose(self, system: str, user: str) -> str:
        from aiact.adapters.agent.setup import load_agent_protocol

        refusal = load_agent_protocol().prompts.refusal
        passages = _PASSAGE.findall(user)
        if "[[refus]]" in user or not passages:
            return refusal
        first_attempt = "Si les extraits ne contiennent pas la réponse" in system
        cite = "99" if "[[remplace]]" in user and first_attempt else passages[0][0]
        lead = " ".join(_body(passages[0][1]).split()[:25]).rstrip(".;:,")
        out = f"D'après le passage cité, {lead} [{cite}]."
        if len(passages) > 1:
            more = " ".join(_body(passages[1][1]).split()[:20]).rstrip(".;:,")
            out += f" Le texte précise aussi : {more} [{passages[1][0]}]."
        if "[[classe]]" in user:
            out += "\nClassification : haut risque"
        elif "[[classe-libre]]" in user:
            out += (
                "\nClassification : pas un système d'IA à haut risque"
                " (dans le domaine de la répression)"
            )
        return out
