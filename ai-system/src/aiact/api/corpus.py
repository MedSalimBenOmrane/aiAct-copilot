"""Version du corpus, titres et textes des articles (fichiers de `data/processed/`)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from aiact.config import AI_SYSTEM_ROOT

PROCESSED = AI_SYSTEM_ROOT / "data" / "processed"
_TOP = re.compile(r"^(?P<act>[A-Z]+):(?P<top>art\d+[a-z]?|ann[IVXLC]+|rec\d+)")
_CELEX_DATE = re.compile(r"-(\d{4})(\d{2})(\d{2})$")
_NUMBER = re.compile(r"^(?:\d{1,3}[a-z]?|ann[IVXLC]{1,6})$")


@lru_cache(maxsize=1)
def corpus_info() -> dict[str, Any]:
    m = json.loads((PROCESSED / "corpus_manifest.json").read_text(encoding="utf-8"))
    sources = []
    for s in m["sources"]:
        d = _CELEX_DATE.search(s["celex"])
        sources.append({"act": s["act"], "celex": s["celex"], "role": s["role"],
                        "date": "-".join(d.groups()) if d else None})  # fmt: skip
    return {"version": m["corpus_version"], "sources": sources}


@lru_cache(maxsize=1)
def units() -> dict[str, dict[str, Any]]:
    lines = (PROCESSED / "units.jsonl").read_text(encoding="utf-8").splitlines()
    return {u["id"]: u for u in (json.loads(x) for x in lines if x.strip())}


def top_unit(unit: str) -> str:
    m = _TOP.match(unit)
    return f"{m['act']}:{m['top']}" if m else unit


def title_for(unit: str) -> str | None:
    u = units().get(top_unit(unit))
    return u.get("title") if u else None


def article(act: str, number: str) -> dict[str, Any] | None:
    """Article (`5`, `50a`) ou annexe (`annIII`) d'un règlement, avec ses subdivisions."""
    if act not in ("AIA", "RGPD") or not _NUMBER.match(number):
        return None
    uid = f"{act}:{number}" if number.startswith("ann") else f"{act}:art{number}"
    u = units().get(uid)
    if u is None:
        return None
    parts = [{"id": x["id"], "text": x["text"]} for x in units().values() if x["parent"] == uid]
    version = corpus_info()["version"]
    return {"id": uid, "act": act, "title": u.get("title"), "path": u.get("path"),
            "text": u["text"], "parts": parts, "corpus_version": version}  # fmt: skip
