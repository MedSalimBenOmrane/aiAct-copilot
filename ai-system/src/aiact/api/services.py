"""Construction des dépendances de l'API selon le mode (`simulated` ou `aws`).

Les deux modes font tourner le MÊME agent (ADR-005), avec les réglages et les prompts lus
dans les protocoles figés de T-18 (`adapters/agent/setup.py`). Seuls changent les adaptateurs.
Un mode refuse toute classe de l'autre mode.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from aiact.adapters.agent.langgraph_graph import Agent, AgentDeps, build_agent
from aiact.adapters.agent.setup import DENSE_DEPTH, load_agent_protocol, worst_case_usd
from aiact.api.usage import CURRENT, ContextLedger
from aiact.domain.models import Chunk

MODES = ("simulated", "aws")
DEP_FIELDS = ("embed_query", "dense", "window", "rerank", "analyze", "answer", "fallback_answer")


class ModeError(RuntimeError):
    pass


def api_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    s = dict(config["api"])
    s["mode"] = os.environ.get("AIACT_MODE") or s["mode"]
    if s["mode"] not in MODES:
        raise ModeError(f"mode inconnu : {s['mode']!r} (attendu : {', '.join(MODES)})")
    return s


@dataclass
class Services:
    mode: str
    agent: Agent
    cmap: dict[str, Chunk]
    worst_case: Callable[[str], float]
    service_tier: str
    ready: Callable[[], dict[str, bool]]
    close: Callable[[], None] = lambda: None
    extra: dict[str, Any] = field(default_factory=dict)


def check_mode(mode: str, deps: AgentDeps) -> None:
    """Refuse le mélange : en mode simulé, toutes les dépendances sont simulées ; en mode aws,
    aucune ne l'est."""
    from aiact.adapters.simulated.services import SimulatedServices

    sim = [isinstance(getattr(getattr(deps, f), "__self__", None), SimulatedServices)
           for f in DEP_FIELDS]  # fmt: skip
    if mode == "simulated" and not all(sim):
        raise ModeError("mode simulé : une dépendance n'est pas simulée")
    if mode == "aws" and any(sim):
        raise ModeError("mode aws : une dépendance simulée est présente")


def _agent(deps_kwargs: dict[str, Any], chunks: list[Chunk]) -> tuple[Agent, AgentDeps]:
    p = load_agent_protocol()
    deps = AgentDeps(chunks=chunks, prompts=p.prompts, settings=p.settings, **deps_kwargs)
    return build_agent(deps), deps


def _record_stats(kind: str, stats: Mapping[str, Any]) -> None:
    usage = CURRENT.get()
    if usage is not None and stats:
        usage.calls.append({"kind": kind, **{k: v for k, v in stats.items() if k != "sent_at"}})


def build_simulated(config: Mapping[str, Any]) -> Services:
    from aiact.adapters.simulated.services import WORST_CASE_USD, SimulatedServices, load_corpus

    sim_cfg = api_settings(config).get("simulated", {})
    sim = SimulatedServices(
        load_corpus(),
        ledger=ContextLedger(),
        chunk_delay_s=float(sim_cfg.get("chunk_delay_s", 0.0)),
        slow_delay_s=float(sim_cfg.get("slow_delay_s", 0.5)),
    )
    kw = {f: getattr(sim, f) for f in DEP_FIELDS}
    agent, deps = _agent(kw, sim.chunks)
    check_mode("simulated", deps)
    return Services(
        mode="simulated",
        agent=agent,
        cmap=sim.cmap,
        worst_case=lambda question: WORST_CASE_USD,
        service_tier="simulated",
        ready=lambda: {"corpus": bool(sim.chunks)},
        extra={"simulated": sim},
    )


def build_aws(config: Mapping[str, Any], *, parent_ledger: Any = None) -> Services:
    """Adaptateurs réels : pgvector (pool), Cohere Embed v4 et Rerank 3.5, Gemma 4 31B en
    Priority (bedrock-mantle), repli Nova 2 Lite. Aucun cache de question (données
    personnelles possibles)."""
    import numpy as np

    from aiact.adapters.agent.setup import build_llm
    from aiact.adapters.embedding.bedrock import BEDROCK_EMBEDDERS, BedrockEmbedder, make_invoke
    from aiact.adapters.reranking.bedrock import BEDROCK_RERANKERS, BedrockReranker, make_client
    from aiact.adapters.storage.pgvector import PooledVectorSearch, make_pool
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.config import database_url
    from aiact.domain.models import ScoredChunk
    from aiact.domain.retrieval_ops import fill

    s = api_settings(config)
    p = load_agent_protocol()
    base, region = p.proto["baseline"], p.proto["region"]
    cloud = config.get("cloud", {})
    count = create_token_counter(config["token_counter"])
    ledger = ContextLedger()
    pool = make_pool(database_url(config), min_size=1, max_size=int(s["db_pool_size"]))
    search = PooledVectorSearch(pool, s["pgvector_index"])
    chunks = search.load_chunks()
    cmap = {c.id: c for c in chunks}
    espec = BEDROCK_EMBEDDERS[base["embedding"]]
    emb = BedrockEmbedder(espec, make_invoke(region), count=count, ledger=ledger, cache=None)
    rspec, rclient = BEDROCK_RERANKERS[base["reranker"]], make_client(region)
    win = base["window"]

    def rerank(question: str, ids: list[str]) -> list[tuple[str, float]]:
        rr = BedrockReranker(
            rspec, rclient, region=region, count=count, ledger=ledger,
            calibration=float(cloud.get("cost_calibration", {}).get(rspec.name, 1.0)),
            margin=float(cloud.get("cost_safety_margin", 1.0)),
        )  # fmt: skip
        out = rr.rerank(question, [ScoredChunk(cmap[i], 0.0) for i in ids], len(ids))
        return [(x.chunk.id, x.score) for x in out]

    llms = {}
    for role, st in p.llm_settings().items():
        llms[role] = build_llm(
            p.entry(st["entry"]), ledger=ledger, count=count, temperature=st["temperature"],
            max_tokens=st["max_tokens"], additional_fields=st["additional_fields"],
        )  # fmt: skip
    tier, premiums = p.tier
    for role in ("analysis", "answer"):
        llms[role].service_tier, llms[role].tier_premiums = tier, premiums
    an = p.proto["agent"]["start"]["analysis"]

    def analyze(question: str) -> str:
        stats: dict[str, Any] = {}
        try:
            user = an["user"].replace("{question}", question)
            return llms["analysis"].generate(an["system"], user, stats=stats).text
        finally:
            _record_stats("analysis", stats)

    def answer(system: str, user: str, on_text: Any) -> str:
        stats: dict[str, Any] = {}
        try:
            return llms["answer"].generate_stream(system, user, on_text=on_text, stats=stats).text
        finally:
            _record_stats("answer", stats)

    kw = {
        "embed_query": lambda text: emb._encode([text], "query")[0],
        "dense": lambda vec: search.search_ids(np.asarray(vec).tolist(), DENSE_DEPTH),
        "window": lambda ids: fill(ids, cmap, int(win["rerank_tokens"]), int(win["rerank_max"])),
        "rerank": rerank,
        "analyze": analyze,
        "answer": answer,
        "fallback_answer": lambda system, user: llms["fallback"].generate(system, user).text,
    }
    agent, deps = _agent(kw, chunks)
    check_mode("aws", deps)

    def worst(question: str) -> float:
        return worst_case_usd(p, count=count, question=question, cloud=cloud,
                              rerank_price_per_1000=rspec.price_per_1000,
                              embed_price_per_mtok=espec.price_per_mtok)["total"]  # fmt: skip

    def ready() -> dict[str, bool]:
        try:
            n = search.count()
        except Exception:
            return {"database": False, "index": False, "corpus": bool(chunks)}
        return {"database": True, "index": n == len(chunks) and n > 0, "corpus": bool(chunks)}

    return Services(
        mode="aws", agent=agent, cmap=cmap, worst_case=worst, service_tier=tier, ready=ready,
        close=pool.close, extra={"parent_ledger": parent_ledger},
    )  # fmt: skip


def build_services(config: Mapping[str, Any], **kwargs: Any) -> Services:
    mode = api_settings(config)["mode"]
    return build_simulated(config) if mode == "simulated" else build_aws(config, **kwargs)
