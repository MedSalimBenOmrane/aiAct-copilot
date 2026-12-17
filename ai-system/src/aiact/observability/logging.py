"""Journal structuré : une ligne JSON par requête (repris du dépôt de référence)."""

import json
import logging

from aiact.domain.models import Answer

_logger = logging.getLogger("aiact.requests")


class RequestLogger:
    """Journalise chaque requête en une ligne JSON."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or _logger

    def log_request(self, question: str, answer: Answer, latency_seconds: float) -> None:
        """Écrit question, réponse, sources, unités, tokens, abstention, latence et meta."""
        event = {
            "question": question,
            "answer": answer.text,
            "sources": answer.sources,
            "units": answer.units,
            "selected_chunk_ids": answer.selected_chunk_ids,
            "tokens_used": answer.tokens_used,
            "abstained": answer.abstained,
            "latency_seconds": round(latency_seconds, 4),
            "meta": answer.meta,
        }
        self._logger.info(json.dumps(event, ensure_ascii=False, default=str))
