"""Registre de coût de la question en cours (T-21).

Chaque question réserve son pire cas avant de commencer ; ses appels payants (embedding,
reranking, LLM) sont vérifiés contre cette réservation et comptés au coût réel. Les adaptateurs
partagés entre requêtes reçoivent un `ContextLedger`, qui renvoie à la question du thread
courant (`contextvars`, copié dans les threads de l'agent).
"""

from __future__ import annotations

import threading
from contextvars import ContextVar
from typing import Any

from aiact.adapters.reranking.bedrock import BudgetExceededError

CURRENT: ContextVar[RequestUsage | None] = ContextVar("aiact_request_usage", default=None)


class RequestUsage:
    """Dépense d'une question, plafonnée à sa réservation ; `parent` : registre JSONL
    facultatif (essais réels de T-21, plafond à part)."""

    def __init__(self, limit_usd: float, parent: Any = None) -> None:
        self.limit_usd = limit_usd
        self.parent = parent
        self.spent_usd = 0.0
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def check(self, usd: float) -> None:
        with self._lock:
            if self.spent_usd + usd > self.limit_usd + 1e-12:
                raise BudgetExceededError(
                    f"réservation de la question dépassée ({self.spent_usd + usd:.4f} $)"
                )
        if self.parent is not None:
            self.parent.check(usd)

    def record(self, model: str, usd: float, queries: int) -> None:
        with self._lock:
            self.spent_usd += usd
            self.calls.append({"model": model, "usd": round(usd, 8), "queries": queries})
        if self.parent is not None:
            self.parent.record(model, usd, queries)


class ContextLedger:
    """Registre des adaptateurs partagés : renvoie à la question en cours."""

    @staticmethod
    def _current() -> RequestUsage:
        usage = CURRENT.get()
        if usage is None:  # jamais d'appel payant hors d'une question réservée
            raise BudgetExceededError("aucune question réservée dans ce contexte")
        return usage

    def check(self, usd: float) -> None:
        self._current().check(usd)

    def record(self, model: str, usd: float, queries: int) -> None:
        self._current().record(model, usd, queries)


class LockedJsonlLedger:
    """Registre JSONL plafonné (essais réels), protégé par un verrou."""

    def __init__(self, path: Any, limit_usd: float) -> None:
        from aiact.adapters.reranking.bedrock import CostLedger

        self._inner = CostLedger(path, limit_usd=limit_usd)
        self._lock = threading.RLock()

    def check(self, usd: float) -> None:
        with self._lock:
            self._inner.check(usd)

    def record(self, model: str, usd: float, queries: int) -> None:
        with self._lock:
            self._inner.record(model, usd, queries)

    def total(self) -> float:
        with self._lock:
            return self._inner.total()
