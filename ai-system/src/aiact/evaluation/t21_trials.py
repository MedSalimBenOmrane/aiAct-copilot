"""T-21, essais réels de l'API (mode aws) : 10 questions de dev à la suite, 2 questions
simultanées, 1 déconnexion pendant le flux. Vrai serveur uvicorn local, quotas dans PostgreSQL
(schéma `t21_trials`), coûts sur un registre à part (`eval/runs/t21/cost_ledger.jsonl`,
plafond 1 $). Jamais de question du split test.

`uv run python -m aiact.evaluation.t21_trials`
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import secrets
import socket
import ssl
import threading
import time
import uuid
from typing import Any

from aiact.config import AI_SYSTEM_ROOT, database_url, load_config

RUN_DIR = AI_SYSTEM_ROOT / "eval" / "runs" / "t21"
BUDGET_USD = 1.0
GUARD_USD = 0.10  # au moins 0,10 $ sous le plafond avant chaque question
SCHEMA = "t21_trials"
HOSTS = ("bedrock-mantle.eu-central-1.api.aws", "bedrock-runtime.eu-central-1.amazonaws.com")


def amazon_certificates() -> bool:
    for host in HOSTS:
        with socket.create_connection((host, 443), timeout=10) as s:
            ctx = ssl.create_default_context()
            with ctx.wrap_socket(s, server_hostname=host) as t:
                issuer = dict(x[0] for x in t.getpeercert()["issuer"])
                if "Amazon" not in issuer.get("organizationName", ""):
                    return False
    return True


def pick_questions() -> dict[str, list[Any]]:
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split

    dev = select_split(load_gold(GOLD_V1_PATH), "dev")
    prio = {
        r["question_id"]: r
        for r in json.loads(
            (RUN_DIR.parent / "t18" / "dev_priority_answers.json").read_text(encoding="utf-8")
        )
    }
    simple = [q for q in dev if prio[q.id]["route"] == "simple" and not q.id.startswith("oc")]
    cross = [q for q in dev if prio[q.id]["route"] == "cross"]
    refused = [q for q in dev if q.id.startswith("oc") and prio[q.id]["answer"].startswith(
        "Les passages fournis ne permettent pas")]  # fmt: skip
    return {
        "sequential": simple[:7] + cross[:2] + refused[:1],
        "concurrent": simple[7:9],
        "disconnect": simple[9:10],
        "t18": prio,
    }


def run_server(app: Any, port: int) -> Any:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))

    def target() -> None:  # psycopg asynchrone : boucle Selector (Windows)
        asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)

    threading.Thread(target=target, daemon=True).start()
    for _ in range(600):
        if server.started:
            return server
        time.sleep(0.1)
    raise RuntimeError("serveur non démarré")


def ask(base: str, key: str, question: str, user: str, *, close_after_text: bool = False
        ) -> dict[str, Any]:  # fmt: skip
    import httpx

    rid = uuid.uuid4().hex
    out: dict[str, Any] = {"request_id": rid, "events": [], "first_text_s": None}
    t0 = time.perf_counter()
    body = {"question": question, "user_ref": user, "request_id": rid}
    with (
        httpx.Client(timeout=90) as c,
        c.stream("POST", f"{base}/v1/questions", json=body, headers={"X-Service-Key": key}) as r,
    ):
        out["http_status"] = r.status_code
        event = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event:
                data = json.loads(line[6:])
                if event == "text" and out["first_text_s"] is None:
                    out["first_text_s"] = time.perf_counter() - t0
                out["events"].append((event, data))
                if close_after_text and event == "text":
                    out["closed_s"] = time.perf_counter() - t0
                    break  # page fermée
    out["complete_s"] = time.perf_counter() - t0
    shown = ""
    for kind, data in out["events"]:
        if kind == "replaced":
            shown = ""
        elif kind in ("notice", "text"):
            shown += data["text"] + ("\n\n" if kind == "notice" else "")
    out["answer"] = shown
    return out


def main() -> int:
    import psycopg
    from alembic import command
    from alembic.config import Config

    from aiact.adapters.storage.quota_pg import PostgresQuotaStore, make_engine
    from aiact.api.app import create_app
    from aiact.api.quota import Limits
    from aiact.api.services import api_settings
    from aiact.api.usage import LockedJsonlLedger

    if not amazon_certificates():
        print("certificat AWS inattendu : arrêt, aucun appel payant")
        return 2
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    ledger = LockedJsonlLedger(RUN_DIR / "cost_ledger.jsonl", limit_usd=BUDGET_USD)
    start_total = ledger.total()
    cfg = copy.deepcopy(load_config())
    cfg["api"]["mode"] = "aws"
    os.environ["AIACT_MODE"] = "aws"
    os.environ.setdefault("AIACT_SERVICE_KEY", secrets.token_urlsafe(32))  # en mémoire seulement
    os.environ.setdefault("AIACT_USER_SALT", secrets.token_urlsafe(32))
    url = database_url(cfg)
    alembic_cfg = Config(str(AI_SYSTEM_ROOT / "alembic.ini"))
    alembic_cfg.attributes.update(url=url, schema=SCHEMA)
    command.upgrade(alembic_cfg, "head")
    limits = Limits.from_settings(api_settings(cfg))
    store = PostgresQuotaStore(make_engine(url, schema=SCHEMA), limits)
    app = create_app(cfg, quota=store, parent_ledger=ledger)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = run_server(app, port)
    base, key = f"http://127.0.0.1:{port}", os.environ["AIACT_SERVICE_KEY"]
    qs = pick_questions()
    results: dict[str, Any] = {"sequential": [], "concurrent": [], "disconnect": []}

    def guard() -> None:
        if ledger.total() + GUARD_USD > BUDGET_USD:
            raise SystemExit(f"plafond de {BUDGET_USD} $ trop proche : arrêt")

    for q in qs["sequential"]:
        guard()
        results["sequential"].append({"question_id": q.id, "question": q.question,
                                      **ask(base, key, q.question, "trial-a")})  # fmt: skip
    guard()
    pair: list[dict[str, Any]] = [{}, {}]

    def worker(i: int, q: Any) -> None:
        pair[i] = {"question_id": q.id, "question": q.question,
                   **ask(base, key, q.question, f"trial-{'bc'[i]}")}  # fmt: skip

    threads = [threading.Thread(target=worker, args=(i, q)) for i, q in enumerate(qs["concurrent"])]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    results["concurrent"] = pair
    results["concurrent_wall_s"] = time.perf_counter() - t0
    guard()
    for q in qs["disconnect"]:
        results["disconnect"].append({"question_id": q.id, "question": q.question,
                                      **ask(base, key, q.question, "trial-d",
                                            close_after_text=True)})  # fmt: skip
    time.sleep(5)  # l'agent remarque la fermeture, la question est réglée
    with psycopg.connect(url) as conn:
        rows = conn.execute(
            f'SELECT request_id, status, reserved_usd, spent_usd FROM "{SCHEMA}".api_usage'
        ).fetchall()
    usage = {r[0]: {"status": r[1], "reserved_usd": float(r[2]),
                    "spent_usd": None if r[3] is None else float(r[3])} for r in rows}  # fmt: skip
    for group in ("sequential", "concurrent", "disconnect"):
        for r in results[group]:
            r["usage"] = usage.get(r["request_id"])
            t18 = qs["t18"][r["question_id"]]
            done = dict(r["events"]).get("done", {})
            r["t18_route"], r["route"] = t18["route"], done.get("route")
            r["t18_refused"] = t18["answer"].startswith("Les passages fournis ne permettent pas")
    results["ledger_usd"] = {"before": start_total, "after": ledger.total()}
    server.should_exit = True
    (RUN_DIR / "trials.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                         encoding="utf-8")  # fmt: skip
    for group in ("sequential", "concurrent", "disconnect"):
        for r in results[group]:
            u = r["usage"] or {}
            print(json.dumps({
                "group": group, "id": r["question_id"], "http": r["http_status"],
                "first_text_s": None if r["first_text_s"] is None else round(r["first_text_s"], 2),
                "complete_s": round(r["complete_s"], 2), "route": r["route"],
                "t18_route": r["t18_route"], "status": u.get("status"),
                "spent_usd": u.get("spent_usd"), "events": [k for k, _ in r["events"]][-3:],
            }, ensure_ascii=False))  # fmt: skip
    print(json.dumps({"concurrent_wall_s": round(results["concurrent_wall_s"], 2),
                      "ledger_usd": results["ledger_usd"]}))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
