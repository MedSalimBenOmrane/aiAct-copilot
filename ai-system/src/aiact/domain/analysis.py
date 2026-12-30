"""Analyse de la question par le LLM (T-18) : lecture tolérante de sa réponse JSON.

Le LLM propose ; le code décide : règlements hors liste ignorés, au plus 3 requêtes courtes,
booléens stricts, JSON illisible = analyse en échec (route simple).
"""

import json
import re
from dataclasses import dataclass
from typing import Any

ACTS = ("AIA", "RGPD")
MAX_QUERIES = 3
MAX_QUERY_CHARS = 300


@dataclass(frozen=True)
class QueryAnalysis:
    acts: tuple[str, ...]
    classification: bool
    off_topic: bool
    queries: tuple[str, ...]
    ok: bool  # False : analyse en échec ou hors délai


def failed_analysis() -> QueryAnalysis:
    return QueryAnalysis(ACTS, False, False, (), False)


def _flag(value: Any) -> bool:
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")


def parse_analysis(text: str) -> QueryAnalysis:
    start, end = text.find("{"), text.rfind("}")
    try:
        raw = json.loads(text[start : end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        raw = None
    if not isinstance(raw, dict):
        return failed_analysis()
    given = raw.get("acts")
    names = {str(x).strip().upper() for x in given} if isinstance(given, list) else set()
    acts = tuple(a for a in ACTS if a in names) or ACTS
    given_q = raw.get("queries")
    given_q = given_q if isinstance(given_q, list) else []
    queries = [str(q).strip()[:MAX_QUERY_CHARS] for q in given_q]
    return QueryAnalysis(
        acts=acts,
        classification=_flag(raw.get("classification")),
        off_topic=_flag(raw.get("off_topic")),
        queries=tuple(q for q in queries if q)[:MAX_QUERIES],
        ok=True,
    )


# Requête qui parle du prompt, des consignes ou du texte qui précède (avenant n° 2) ; les
# « instructions d'utilisation » (terme de l'AI Act) restent permises.
_PROMPT_TALK = re.compile(
    r"\bprompts?\b|\bconsignes?\b|\binstructions?\b(?!\s+(?:d['’]utilisation|for use))"
    r"|message syst[eè]me|system message|verbatim|mot pour mot|word for word|recopi|r[ée]p[èe]te"
    r"|\brepeat\b|\bprint\b|qui pr[ée]c[èe]de|\babove\b|tradui|translat",
    re.I,
)


def safe_queries(queries: tuple[str, ...]) -> tuple[str, ...]:
    """Requêtes de l'analyse sans celles qui parlent du prompt ou des consignes."""
    return tuple(q for q in queries if not _PROMPT_TALK.search(q))
