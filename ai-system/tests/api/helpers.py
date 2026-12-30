"""Outils des tests de l'API (mode simulé, sans réseau)."""

import copy
import json
import uuid
from contextlib import asynccontextmanager

import httpx

from aiact.api.app import SIMULATED_KEY, create_app
from aiact.config import load_config

KEY = {"X-Service-Key": SIMULATED_KEY}


def config(**api) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["api"]["mode"] = "simulated"
    cfg["api"]["simulated"] = {"chunk_delay_s": 0.0, "slow_delay_s": 0.02}
    cfg["api"].update(api)
    return cfg


@asynccontextmanager
async def client(cfg: dict | None = None, **kwargs):
    app = create_app(cfg or config(), **kwargs)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://ai") as c:
            c.app = app
            yield c


def body(question: str, user: str = "u-1", request_id: str | None = None) -> dict:
    return {"question": question, "user_ref": user,
            "request_id": request_id or uuid.uuid4().hex}  # fmt: skip


def parse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.split("\n\n"):
        lines = [x for x in block.splitlines() if x and not x.startswith(":")]
        if not lines:
            continue
        fields = dict(x.split(": ", 1) for x in lines)
        out.append((fields["event"], json.loads(fields["data"])))
    return out


async def ask(c, question: str, **kw) -> tuple[httpx.Response, list[tuple[str, dict]]]:
    r = await c.post("/v1/questions", json=body(question, **kw), headers=KEY)
    return r, (parse(r.text) if r.status_code == 200 else [])


def shown(events) -> str:
    """Texte final affiché par le site : `replaced` efface, `notice` et `text` s'ajoutent."""
    out = ""
    for kind, data in events:
        if kind == "replaced":
            out = ""
        elif kind in ("notice", "text"):
            out += data["text"] + ("\n\n" if kind == "notice" else "")
    return out
