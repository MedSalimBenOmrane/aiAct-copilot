"""Application FastAPI du service IA (T-21).

Routes : `POST /v1/questions` (flux SSE), `GET /v1/articles/{act}/{number}`,
`GET /health/live`, `GET /health/ready`. Seul le backend web appelle ce service (réseau privé
+ clé de service dans l'en-tête `X-Service-Key`). Lancement :
`uv run uvicorn aiact.api.app:create_app --factory` (mode simulé par défaut, `AIACT_MODE`).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from aiact.api import corpus
from aiact.api.problems import problem_response
from aiact.api.quota import Limits, MemoryQuotaStore, QuotaRefused, QuotaStore, utcnow
from aiact.api.schemas import EVENT_MODELS, QUESTION_MAX_CHARS, ArticleOut, Health, QuestionIn
from aiact.api.services import Services, api_settings, build_services
from aiact.api.sse import Outcome, question_stream
from aiact.api.usage import RequestUsage
from aiact.config import load_config

log = logging.getLogger("aiact.api")
SIMULATED_KEY = "simulated-dev-key"  # mode simulé seulement, jamais en production
SIMULATED_SALT = "simulated-dev-salt"
QUOTA_PROBLEMS = {
    "duplicate": ("duplicate-request", 409, "Ce request_id a déjà été utilisé"),
    "total_budget": ("budget-exhausted", 503, "Plafond total atteint (relevé à la main)"),
    "daily_budget": ("budget-exhausted", 429, "Plafond du jour atteint"),
    "user_busy": ("rate-limited", 429, "Une question est déjà en cours pour cet utilisateur"),
    "user_daily": ("rate-limited", 429, "Nombre de questions du jour atteint"),
    "busy": ("rate-limited", 429, "Toutes les générations sont occupées"),
}


def _secret(settings: dict[str, Any], env_key: str, simulated_default: str) -> str:
    value = os.environ.get(settings[env_key], "")
    if value:
        return value
    if settings["mode"] == "simulated":
        return simulated_default
    raise RuntimeError(f"{settings[env_key]} manquant (gestionnaire de secrets) en mode aws")


def user_hash(salt: str, user_ref: str) -> str:
    return hmac.new(salt.encode(), user_ref.encode(), hashlib.sha256).hexdigest()[:32]


def _configure_logging() -> None:
    """Traces JSON sur la sortie standard (uvicorn ne configure que ses propres journaux)."""
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def trace(event: dict[str, Any]) -> None:
    """Une ligne JSON par question ; aucun texte (question, réponse, passage, user_ref)."""
    log.info(json.dumps(event, ensure_ascii=False, default=str))


def create_app(
    config: dict[str, Any] | None = None,
    *,
    services: Services | None = None,
    quota: QuotaStore | None = None,
    parent_ledger: Any = None,
) -> FastAPI:
    config = config or load_config()
    _configure_logging()
    settings = api_settings(config)
    if int(settings["question_max_chars"]) != QUESTION_MAX_CHARS:
        raise RuntimeError("api.question_max_chars doit rester égal au schéma (2000)")
    service_key = _secret(settings, "service_key_env", SIMULATED_KEY)
    salt = _secret(settings, "user_salt_env", SIMULATED_SALT)
    limits = Limits.from_settings(settings)
    state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = services or build_services(config, parent_ledger=parent_ledger)
        store = quota
        engine = None
        if store is None and svc.mode == "aws":
            from aiact.adapters.storage.quota_pg import PostgresQuotaStore, make_engine
            from aiact.config import database_url

            engine = make_engine(database_url(config))
            store = PostgresQuotaStore(engine, limits)
        state.update(
            services=svc,
            quota=store or MemoryQuotaStore(limits),
            executor=ThreadPoolExecutor(
                max_workers=int(settings["max_parallel_generations"]) + 2,
                thread_name_prefix="agent",
            ),
            semaphore=asyncio.Semaphore(int(settings["max_parallel_generations"])),
            finishing=set(),
        )
        try:
            yield
        finally:
            for task in list(state["finishing"]):
                await task
            state["executor"].shutdown(wait=True)
            svc.close()
            if engine is not None:
                await engine.dispose()

    app = FastAPI(
        title="AI Act Copilot — service IA",
        version="0.1.0",
        lifespan=lifespan,
        description="RAG et agent sur l'AI Act et le RGPD (ADR-005). Appelé uniquement par le "
        "backend web. Flux SSE à lire avec fetch, sans reconnexion automatique.",
    )

    app.state.aiact = state  # services, quotas, exécuteur (lecture seule pour les tests)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        fields = sorted({".".join(str(x) for x in e["loc"][1:]) or "body" for e in exc.errors()})
        # jamais la valeur reçue (la question peut contenir des données personnelles)
        return problem_response("invalid-question", f"Champs invalides : {', '.join(fields)}")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        slug = {401: "unauthorized", 404: "article-not-found"}.get(exc.status_code, "internal")
        return problem_response(slug, str(exc.detail), status=exc.status_code)

    async def require_key(x_service_key: str = Header(default="")) -> None:
        if not hmac.compare_digest(x_service_key.encode(), service_key.encode()):
            raise StarletteHTTPException(401, "Clé de service absente ou invalide")

    @app.get("/health/live", response_model=Health, tags=["santé"])
    async def live() -> dict:
        return {"status": "ok", "checks": {}}

    @app.get("/health/ready", response_model=Health, tags=["santé"],
             responses={503: {"model": Health}})  # fmt: skip
    async def ready():
        checks = dict(state["services"].ready())
        totals = await state["quota"].totals(utcnow())
        checks["daily_budget"] = totals["day_usd"] < limits.daily_budget_usd
        checks["total_budget"] = totals["total_usd"] < limits.total_budget_usd
        if all(checks.values()):
            return {"status": "ready", "checks": checks}
        from fastapi.responses import JSONResponse

        return JSONResponse({"status": "not-ready", "checks": checks}, status_code=503)

    @app.get("/v1/articles/{act}/{number}", response_model=ArticleOut, tags=["corpus"],
             dependencies=[Depends(require_key)])  # fmt: skip
    async def get_article(act: str, number: str):
        art = corpus.article(act, number)
        if art is None:
            return problem_response("article-not-found", "Aucun article ou annexe à ce numéro")
        return art

    sse_doc = {
        200: {
            "description": "Flux SSE (`text/event-stream`). Événements : "
            + ", ".join(EVENT_MODELS)
            + " ; commentaire `: ping` toutes les 15 s. Schéma de chaque événement : "
            "composants `<Nom>Event` et `Problem`.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        },
        401: {"description": "Clé de service invalide"},
        409: {"description": "request_id déjà utilisé"},
        422: {"description": "Requête invalide"},
        429: {"description": "Quota ou plafond du jour atteint (Retry-After)"},
        503: {"description": "Plafond total atteint"},
    }

    @app.post("/v1/questions", tags=["questions"], responses=sse_doc,
              response_class=StreamingResponse, dependencies=[Depends(require_key)])  # fmt: skip
    async def ask(body: QuestionIn):
        svc: Services = state["services"]
        sem: asyncio.Semaphore = state["semaphore"]
        uh = user_hash(salt, body.user_ref)
        reserved = float(svc.worst_case(body.question))  # pire cas de la question entière
        if sem.locked():
            return _refused("busy", body.request_id, 5, uh)
        await sem.acquire()
        try:
            await state["quota"].reserve(body.request_id, uh, reserved, utcnow())
        except QuotaRefused as e:
            sem.release()
            return _refused(e.kind, body.request_id, e.retry_after_s, uh)
        except Exception:
            sem.release()
            raise
        usage = RequestUsage(reserved, parent=parent_ledger)
        started = time.monotonic()

        async def finish(outcome: Outcome, future: asyncio.Future) -> None:
            await _finish(body.request_id, uh, outcome, future, usage, reserved, started)

        def spawn(coro) -> None:
            task = asyncio.get_running_loop().create_task(coro)
            state["finishing"].add(task)
            task.add_done_callback(state["finishing"].discard)

        stream = question_stream(
            run=svc.agent.run, question=body.question, request_id=body.request_id,
            usage=usage, executor=state["executor"], cmap=svc.cmap, tier=svc.service_tier,
            max_duration_s=float(settings["max_duration_s"]),
            ping_s=float(settings["ping_interval_s"]),
            excerpt_chars=int(settings["excerpt_max_chars"]), finish=finish, spawn=spawn,
        )  # fmt: skip
        headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
        return StreamingResponse(stream, media_type="text/event-stream", headers=headers)

    def _refused(kind: str, request_id: str, retry: int | None, uh: str):
        slug, status, detail = QUOTA_PROBLEMS[kind]
        trace({"event": "question_refused", "request_id": request_id, "user": uh, "kind": kind,
               "http_status": status})  # fmt: skip
        return problem_response(slug, detail, instance=request_id, status=status,
                                retry_after=retry)  # fmt: skip

    async def _finish(request_id: str, uh: str, outcome: Outcome, future: asyncio.Future,
                      usage: RequestUsage, reserved: float, started: float) -> None:  # fmt: skip
        try:
            await asyncio.wait({future})  # l'agent a vraiment fini (annulation comprise)
            if outcome.status == "cancelled" and outcome.error is None:
                outcome.error = "client_disconnected"
            await state["quota"].settle(request_id, usage.spent_usd, outcome.status)
        finally:
            state["semaphore"].release()
        r = outcome.result
        trace({
            "event": "question", "request_id": request_id, "user": uh,
            "status": outcome.status, "error": outcome.error,
            "duration_s": round(time.monotonic() - started, 3),
            "reserved_usd": round(reserved, 6), "spent_usd": round(usage.spent_usd, 6),
            "events": outcome.events, "calls": usage.calls,
            **({"route": r.route, "attempts": r.attempts, "model": r.model,
                "fallbacks": r.fallbacks, "flags": r.flags, "replaced": r.replaced,
                "first_display_s": r.first_display_s, "complete_s": r.complete_s,
                "first_token_s": r.first_token_s, "nodes": r.node_traces} if r else {}),
        })  # fmt: skip

    def openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        from fastapi.openapi.utils import get_openapi

        schema = get_openapi(title=app.title, version=app.version,
                             description=app.description, routes=app.routes)  # fmt: skip
        comps = schema.setdefault("components", {}).setdefault("schemas", {})
        for model in EVENT_MODELS.values():
            js = model.model_json_schema(ref_template="#/components/schemas/{model}")
            comps.update(js.pop("$defs", {}))
            comps[model.__name__] = js
        app.openapi_schema = schema
        return schema

    app.openapi = openapi  # type: ignore[method-assign]
    return app
