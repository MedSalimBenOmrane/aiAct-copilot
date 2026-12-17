"""Journal structuré : une ligne JSON par requête.

Par défaut, aucun texte brut n'est journalisé (questions et réponses peuvent
contenir des données personnelles) : seulement une empreinte SHA-256, des
longueurs, les unités juridiques et les identifiants. `log_raw_text=True` est
réservé au développement local (`observability.log_raw_text` dans la config).
"""

import hashlib
import json
import logging
from typing import Any

from aiact.domain.models import Answer

_logger = logging.getLogger("aiact.requests")

# Clés de `Answer.meta` qui contiennent du texte brut.
RAW_TEXT_META_KEYS = frozenset({"selected_chunk_texts"})


class RequestLogger:
    """Journalise chaque requête en une ligne JSON."""

    def __init__(self, logger: logging.Logger | None = None, *, log_raw_text: bool = False) -> None:
        self._logger = logger or _logger
        self._log_raw_text = log_raw_text

    def log_request(self, question: str, answer: Answer, latency_seconds: float) -> None:
        """Écrit empreinte, unités, sources, tokens, abstention, latence et meta."""
        meta: dict[str, Any] = dict(answer.meta)
        event: dict[str, Any] = {
            "question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
            "question_len": len(question),
            "answer_len": len(answer.text),
        }
        if self._log_raw_text:
            event["question"] = question
            event["answer"] = answer.text
        else:
            meta = {k: v for k, v in meta.items() if k not in RAW_TEXT_META_KEYS}
        event.update(
            {
                "sources": answer.sources,
                "units": answer.units,
                "selected_chunk_ids": answer.selected_chunk_ids,
                "tokens_used": answer.tokens_used,
                "abstained": answer.abstained,
                "latency_seconds": round(latency_seconds, 4),
                "meta": meta,
            }
        )
        self._logger.info(json.dumps(event, ensure_ascii=False, default=str))
