"""API en mode simulé : routes, flux SSE, erreurs RFC 9457, quotas, concurrence, traces."""

import asyncio
import logging

import pytest

from aiact.api.schemas import EVENT_MODELS
from tests.api.helpers import KEY, ask, body, client, config, parse, shown

Q = "Quelles pratiques d'IA sont interdites par l'AI Act ?"


async def test_full_stream_in_simulated_mode() -> None:
    async with client() as c:
        r, events = await ask(c, Q)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    kinds = [k for k, _ in events]
    assert kinds[-2:] == ["sources", "done"] and "text" in kinds and "error" not in kinds
    for kind, data in events:
        EVENT_MODELS[kind].model_validate(data)  # chaque événement respecte le contrat
    src = dict(events)["sources"]["sources"]
    assert src and all(s["excerpt"] and s["article"].startswith(s["act"]) for s in src)
    done = dict(events)["done"]
    assert done["corpus"]["version"] and done["model"] == "gemma" and done["attempts"] == 1
    assert any(s["date"] == "2026-07-27" for s in done["corpus"]["sources"])
    assert shown(events).startswith("D'après le passage cité")


async def test_scenarios_replaced_refusals_notice_and_fallback() -> None:
    async with client() as c:
        _, ev = await ask(c, "[[remplace]] Quelles pratiques d'IA sont interdites ?")
        kinds = [k for k, _ in ev]
        assert "replaced" in kinds and kinds.index("replaced") < kinds.index("done")
        assert dict(ev)["done"]["replaced"] is True and "[99]" not in shown(ev)

        _, ev = await ask(c, "Une recette de crêpes ?")
        assert ("refusal", {"reason": "off_topic"}) in ev and "sources" not in dict(ev)

        _, ev = await ask(c, "[[refus]] Quelles pratiques d'IA sont interdites ?")
        assert ("refusal", {"reason": "insufficient_passages"}) in ev

        _, ev = await ask(c, "Que dit l'article 120 de l'AI Act ?")
        assert ev[0] == ("notice", {"text": "L'article 120 n'existe pas dans l'AI Act."})

        _, ev = await ask(c, "[[panne]] Quelles pratiques d'IA sont interdites ?")
        done = dict(ev)["done"]
        assert done["model"] == "nova" and done["service_tier"] == "default"


async def test_budget_error_stops_the_question_without_degraded_answer() -> None:
    async with client() as c:
        _, ev = await ask(c, "[[budget]] Quelles pratiques d'IA sont interdites ?")
        await asyncio.sleep(0.05)
        rows = list(_rows(c))
    err = dict(ev)["error"]
    assert err["type"] == "urn:aiact:problem:budget-exhausted" and "done" not in dict(ev)
    assert not any(k == "text" for k, _ in ev)
    assert rows[-1].status == "failed"


def _rows(c):
    return c.app.state.aiact["quota"].rows.values()


async def test_auth_validation_and_problem_format() -> None:
    async with client() as c:
        r = await c.post("/v1/questions", json=body(Q))
        assert r.status_code == 401
        assert r.headers["content-type"] == "application/problem+json"
        assert r.json()["type"] == "urn:aiact:problem:unauthorized"
        r = await c.post("/v1/questions", json=body(Q), headers={"X-Service-Key": "mauvaise"})
        assert r.status_code == 401
        long_q = "CANARI-LONG " * 200
        r = await c.post("/v1/questions", json=body(long_q), headers=KEY)
        assert r.status_code == 422 and "CANARI" not in r.text
        assert r.json()["detail"] == "Champs invalides : question"
        r = await c.post("/v1/questions", json={"question": Q, "user_ref": "u"}, headers=KEY)
        assert r.status_code == 422 and "request_id" in r.json()["detail"]


async def test_duplicate_request_id_never_generates_twice() -> None:
    async with client() as c:
        b = body(Q, request_id="dup-0001-aaaa")
        r1 = await c.post("/v1/questions", json=b, headers=KEY)
        await asyncio.sleep(0.05)
        r2 = await c.post("/v1/questions", json=b, headers=KEY)
    assert r1.status_code == 200 and r2.status_code == 409
    assert r2.json()["type"] == "urn:aiact:problem:duplicate-request"


async def test_one_question_in_progress_per_user_and_daily_limits() -> None:
    async with client(config(user_daily_questions=2)) as c:
        slow = asyncio.create_task(ask(c, "[[lent]] Quelles pratiques d'IA sont interdites ?"))
        await asyncio.sleep(0.1)
        r, _ = await ask(c, Q)
        assert r.status_code == 429 and r.headers["retry-after"] == "5"
        await slow
        await asyncio.sleep(0.05)
        r, _ = await ask(c, Q)
        assert r.status_code == 200
        await asyncio.sleep(0.05)
        r, _ = await ask(c, Q)
        assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
        assert r.json()["detail"] == "Nombre de questions du jour atteint"


async def test_daily_budget_and_total_budget() -> None:
    from aiact.adapters.simulated.services import WORST_CASE_USD

    cfg = config(daily_budget_usd=WORST_CASE_USD * 1.5, total_budget_usd=100.0)
    async with client(cfg) as c:
        slow = asyncio.create_task(ask(c, "[[lent]] Quelles pratiques d'IA ?", user="a"))
        await asyncio.sleep(0.1)
        r, _ = await ask(c, Q, user="b")  # la réservation de « a » occupe le jour
        assert r.status_code == 429 and r.json()["title"] == "Budget épuisé"
        await slow
    async with client(config(total_budget_usd=WORST_CASE_USD / 2)) as c:
        r, _ = await ask(c, Q)
        assert r.status_code == 503 and r.json()["type"] == "urn:aiact:problem:budget-exhausted"


async def test_two_users_at_the_same_time_never_mix() -> None:
    q1 = "Quelles pratiques d'IA sont interdites ?"
    q2 = "Quand une décision automatisée du RGPD est-elle permise pour une personne concernée ?"
    async with client(config(simulated={"chunk_delay_s": 0.01, "slow_delay_s": 0.05})) as c:
        (r1, e1), (r2, e2) = await asyncio.gather(ask(c, q1, user="a"), ask(c, q2, user="b"))
        _, alone1 = await ask(c, q1, user="c")
        _, alone2 = await ask(c, q2, user="d")
    assert r1.status_code == r2.status_code == 200
    assert shown(e1) == shown(alone1) and shown(e2) == shown(alone2)
    assert shown(e1) != shown(e2)


async def test_parallel_generations_are_capped() -> None:
    async with client(config(max_parallel_generations=1)) as c:
        slow = asyncio.create_task(ask(c, "[[lent]] Quelles pratiques d'IA ?", user="a"))
        await asyncio.sleep(0.1)
        r, _ = await ask(c, Q, user="b")
        assert r.status_code == 429 and r.json()["detail"].startswith("Toutes les générations")
        await slow


async def test_max_duration_gives_an_error_event_and_stops_generation() -> None:
    async with client(config(max_duration_s=0.3)) as c:
        _, ev = await ask(c, "[[lent]] Quelles pratiques d'IA sont interdites ?")
        await asyncio.sleep(0.2)
        rows = list(_rows(c))
    assert ev[-1][0] == "error" and ev[-1][1]["type"] == "urn:aiact:problem:timeout"
    assert rows[-1].status == "cancelled"


async def test_closing_the_page_stops_generation() -> None:
    """Le client ferme la page après le premier texte : l'agent s'arrête au morceau suivant,
    la question est réglée « cancelled » au coût réel."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from aiact.api.services import build_simulated
    from aiact.api.sse import question_stream
    from aiact.api.usage import RequestUsage

    svc = build_simulated(config(simulated={"chunk_delay_s": 0.02, "slow_delay_s": 0.02}))
    sent = []
    real_answer = svc.extra["simulated"].answer

    def counting(system, user, on_text):
        return real_answer(system, user, lambda t: (sent.append(t), on_text(t)))

    svc.agent.deps.answer = counting
    finished = threading.Event()
    seen = {}

    async def finish(outcome, future):
        await asyncio.wait({future})
        seen["outcome"] = outcome
        finished.set()

    tasks = []

    usage = RequestUsage(1.0)
    stream = question_stream(
        run=svc.agent.run, question=Q, request_id="close-0001", usage=usage,
        executor=ThreadPoolExecutor(2), cmap=svc.cmap, tier="simulated", max_duration_s=30,
        ping_s=15, excerpt_chars=100, finish=finish,
        spawn=lambda coro: tasks.append(asyncio.get_running_loop().create_task(coro)),
    )  # fmt: skip
    async for chunk in stream:
        if "event: text" in chunk:
            break
    await stream.aclose()  # page fermée
    await asyncio.to_thread(finished.wait, 5)
    full = len(svc.extra["simulated"]._compose("A", "[1] " + "x " * 40).split(" "))
    assert seen["outcome"].status == "cancelled" and 0 < len(sent) < full + 10
    assert usage.spent_usd > 0  # tokens produits comptés


async def test_traces_never_contain_question_answer_or_user_ref(caplog) -> None:
    canary = "CANARI-7F3A"
    caplog.set_level(logging.DEBUG)
    async with client() as c:
        _, ev = await ask(c, f"{canary} Quelles pratiques d'IA sont interdites ?",
                          user="user-CANARI-REF")  # fmt: skip
        await ask(c, f"[[budget]] {canary} pratiques d'IA ?", user="user-CANARI-REF2")
        await c.post("/v1/questions", json=body(canary * 300), headers=KEY)
        await asyncio.sleep(0.1)
    answer_words = shown(ev).split()[3:9]
    logs = "\n".join(r.getMessage() for r in caplog.records)
    assert '"event": "question"' in logs
    assert canary not in logs and "CANARI-REF" not in logs
    assert " ".join(answer_words) not in logs
    excerpt = dict(ev)["sources"]["sources"][0]["excerpt"][:60]
    assert excerpt not in logs


async def test_articles_and_health() -> None:
    async with client() as c:
        r = await c.get("/v1/articles/AIA/5", headers=KEY)
        assert r.status_code == 200 and r.json()["title"].startswith("Article 5")
        assert r.json()["parts"] and r.json()["corpus_version"]
        r = await c.get("/v1/articles/RGPD/annI", headers=KEY)
        assert r.status_code == 404 and r.json()["type"] == "urn:aiact:problem:article-not-found"
        assert (await c.get("/v1/articles/AIA/5")).status_code == 401
        assert (await c.get("/health/live")).json() == {"status": "ok", "checks": {}}
        ready = (await c.get("/health/ready")).json()
        assert ready["status"] == "ready" and ready["checks"]["total_budget"] is True


async def test_simulated_mode_opens_no_network_connection(monkeypatch) -> None:
    import socket

    def blocked(*a, **k):
        raise AssertionError("connexion réseau en mode simulé")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    async with client() as c:
        _, ev = await ask(c, Q)
    assert dict(ev)["done"]


def test_modes_refuse_mixed_classes() -> None:
    from aiact.api.services import ModeError, build_simulated, check_mode

    svc = build_simulated(config())
    deps = svc.agent.deps
    check_mode("simulated", deps)
    with pytest.raises(ModeError):
        check_mode("aws", deps)
    deps.rerank = lambda q, ids: []
    with pytest.raises(ModeError):
        check_mode("simulated", deps)


def test_aws_mode_requires_secrets(monkeypatch) -> None:
    from aiact.api.app import create_app

    monkeypatch.delenv("AIACT_SERVICE_KEY", raising=False)
    with pytest.raises(RuntimeError, match="AIACT_SERVICE_KEY"):
        create_app(config(mode="aws"))


async def test_sse_ping_comment_while_waiting() -> None:
    async with client(
        config(ping_interval_s=0.05, simulated={"chunk_delay_s": 0, "slow_delay_s": 0.08})
    ) as c:
        r = await c.post("/v1/questions", json=body("[[lent]] Pratiques d'IA interdites ?"),
                         headers=KEY)  # fmt: skip
    assert ": ping" in r.text and parse(r.text)[-1][0] == "done"


async def test_done_carries_a_valid_classification_or_null() -> None:
    async with client() as c:
        _, ev = await ask(c, "[[classe]] Ce système est-il à haut risque ?")
        assert dict(ev)["done"]["classification"] == "haut risque"
        assert shown(ev).rstrip().endswith("Classification : haut risque")

        # formulation libre (g004) : l'agent l'affiche telle quelle, l'API ne la valide pas
        _, ev = await ask(c, "[[classe-libre]] Ce système est-il à haut risque ?")
        assert dict(ev)["done"]["classification"] is None
        assert "dans le domaine de la répression" in shown(ev)

        _, ev = await ask(c, Q)  # classification non demandée
        assert dict(ev)["done"]["classification"] is None

        _, ev = await ask(c, "[[refus]] [[classe]] Ce système est-il à haut risque ?")
        assert dict(ev)["done"]["classification"] is None
