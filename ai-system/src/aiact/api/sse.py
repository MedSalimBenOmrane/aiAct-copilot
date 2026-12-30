"""Flux SSE d'une question : l'agent (synchrone) tourne dans un thread et pousse ses événements
dans une file asyncio ; la réponse lit la file, envoie un ping toutes les 15 s et coupe à 60 s.

- Le client lit le flux avec `fetch` (POST), SANS reconnexion automatique : une reconnexion
  ferait payer la question deux fois (correction b).
- Page fermée : la tâche est annulée, le drapeau d'annulation est levé, l'agent s'arrête au
  prochain morceau ; la question est réglée au coût réel une fois le thread terminé.
- Jamais de texte de question ni de réponse dans les traces.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from aiact.adapters.agent.langgraph_graph import AgentResult, RunCancelled
from aiact.adapters.reranking.bedrock import BudgetExceededError
from aiact.api import corpus
from aiact.api.problems import problem
from aiact.api.usage import CURRENT, RequestUsage
from aiact.domain.answer_checks import classification_value, parse_citations


def sse(seq: int, kind: str, data: dict[str, Any]) -> str:
    return f"id: {seq}\nevent: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@dataclass
class Outcome:
    """Ce qui est réglé et tracé à la fin (jamais de texte)."""

    status: str = "cancelled"  # done | failed | cancelled
    error: str | None = None
    result: AgentResult | None = None
    events: dict[str, int] = field(default_factory=dict)


def build_sources(result: AgentResult, cmap: dict[str, Any], excerpt_chars: int) -> list[dict]:
    """Passages réellement cités ([n] de la réponse finale), dans l'ordre des numéros."""
    out = []
    for n in sorted(set(parse_citations(result.answer))):
        if not 1 <= n <= len(result.context):
            continue
        chunk = cmap[result.context[n - 1]]
        unit = chunk.units[0] if chunk.units else chunk.id
        text = chunk.text if len(chunk.text) <= excerpt_chars else chunk.text[:excerpt_chars] + "…"
        out.append({"n": n, "chunk_id": chunk.id, "act": chunk.source, "unit": unit,
                    "article": corpus.top_unit(unit), "title": corpus.title_for(unit),
                    "excerpt": text})  # fmt: skip
    return out


def done_payload(request_id: str, r: AgentResult, tier: str) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "route": r.route,
        "attempts": r.attempts,
        "model": r.model,
        "service_tier": tier if r.model == "gemma" else "default",
        "fallbacks": list(r.fallbacks),
        "replaced": r.replaced,
        "first_display_s": None if r.first_display_s is None else round(r.first_display_s, 3),
        "complete_s": round(r.complete_s, 3),
        # valeur autorisée du texte affiché, sinon null (le site n'affiche un badge que si valide)
        "classification": classification_value(r.display),
        "corpus": corpus.corpus_info(),
    }


async def question_stream(
    *,
    run: Callable[..., AgentResult],
    question: str,
    request_id: str,
    usage: RequestUsage,
    executor: Any,
    cmap: dict[str, Any],
    tier: str,
    max_duration_s: float,
    ping_s: float,
    excerpt_chars: int,
    finish: Callable[[Outcome, asyncio.Future], Awaitable[None]],
    spawn: Callable[[Awaitable[None]], Any],
) -> AsyncIterator[str]:
    """`finish` règle la question et libère les quotas une fois l'agent terminé : appelé AVANT
    l'événement final (le site peut enchaîner aussitôt une autre question) ; si le flux est
    coupé (page fermée, durée dépassée), il est lancé en tâche de fond par `spawn`."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()
    outcome = Outcome()
    finished = False

    def push(kind: str, data: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (kind, data))

    def work() -> AgentResult:
        CURRENT.set(usage)
        return run(question, on_event=push, cancelled=cancel.is_set)

    future = loop.run_in_executor(executor, contextvars.copy_context().run, work)
    future.add_done_callback(lambda f: queue.put_nowait(("_end", None)))
    future.add_done_callback(lambda f: f.cancelled() or f.exception())  # lue, même si abandonnée
    deadline = time.monotonic() + max_duration_s
    seq = 0

    def emit(kind: str, data: dict[str, Any]) -> str:
        nonlocal seq
        seq += 1
        outcome.events[kind] = outcome.events.get(kind, 0) + 1
        return sse(seq, kind, data)

    async def last(status: str, error: str | None, chunk: str | None) -> str | None:
        """Règle la question (agent terminé), puis renvoie l'événement final."""
        nonlocal finished
        outcome.status, outcome.error = status, error
        finished = True
        await finish(outcome, future)
        return chunk

    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                cancel.set()
                outcome.status, outcome.error = "cancelled", "timeout"
                detail = f"Durée maximale de {max_duration_s:.0f} s dépassée"
                yield emit("error", problem("timeout", detail, instance=request_id))
                return
            try:
                kind, data = await asyncio.wait_for(queue.get(), timeout=min(ping_s, left))
            except TimeoutError:
                if time.monotonic() < deadline:
                    yield ": ping\n\n"
                continue
            if kind == "_end":
                break
            yield emit(kind, data)
        try:
            result = future.result()
        except BudgetExceededError:
            detail = "Réservation de la question épuisée ; aucune réponse dégradée"
            chunk = emit("error", problem("budget-exhausted", detail, instance=request_id))
            yield await last("failed", "budget-exhausted", chunk)
            return
        except RunCancelled:
            await last("cancelled", None, None)
            return
        except Exception as exc:  # panne inattendue : type seulement, jamais de message
            chunk = emit("error", problem("internal", "Erreur pendant la génération",
                                          instance=request_id))  # fmt: skip
            yield await last("failed", f"internal:{type(exc).__name__}", chunk)
            return
        outcome.result = result
        sources = build_sources(result, cmap, excerpt_chars)
        if sources:
            yield emit("sources", {"sources": sources})
        yield await last("done", None, emit("done", done_payload(request_id, result, tier)))
    finally:
        if not finished:
            cancel.set()  # page fermée ou durée dépassée : l'agent s'arrête au prochain morceau
            spawn(finish(outcome, future))
