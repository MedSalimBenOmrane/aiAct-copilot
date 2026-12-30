"""Agent mesuré (ADR-005) construit depuis les protocoles figés de T-18, sans module
d'évaluation (ni scipy ni mlflow) : utilisé par l'évaluation (t18) ET par l'API (T-21), pour
que les deux ne divergent jamais (mêmes réglages, mêmes prompts, mêmes modèles, même tier).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from aiact.adapters.agent.langgraph_graph import AgentPrompts, AgentSettings
from aiact.config import AI_SYSTEM_ROOT

CONFIG_DIR = AI_SYSTEM_ROOT / "config"
FILES = {
    "proto": "t18_agent.yaml",
    "amend": "t18_amendment_1.yaml",
    "amend3": "t18_amendment_3.yaml",
    "p3": "phase3_generation.yaml",
}
DENSE_DEPTH = 400  # même profondeur que la mesure (phase4.DEPTH)
INPUT_TOKEN_MARGIN = 1.5  # adapters/llm/bedrock.py (provision d'entrée des LLM)
EMBED_MARGIN = 1.3  # adapters/embedding/bedrock.py


def tier_settings(amend3: Mapping[str, Any] | None) -> tuple[str, dict[str, float]]:
    """Niveau de service de Gemma (avenant n° 3) ; "default" sans avenant."""
    if not amend3:
        return "default", {}
    rule = amend3["rule"]
    premiums = {k: float(v) for k, v in (rule.get("tier_premiums") or {}).items()}
    return str(rule.get("gemma_service_tier", "default")), premiums


def agent_settings(proto: Mapping[str, Any], amend: Mapping[str, Any]) -> AgentSettings:
    a = proto["agent"]
    return AgentSettings(
        threshold=float(a["off_topic"]["threshold_s"]),
        analysis_timeout_s=float(a["start"]["analysis"]["timeout_s"]),
        budget_tokens=int(proto["baseline"]["context_budget_tokens"]),
        cited_budget_tokens=int(a["cited_article"]["budget_tokens"]),
        classification_words=tuple(a["classification_words"]),
        leak_words=int(amend["rule"]["leak_words"]),
        hold_words=int(amend["rule"]["hold_words"]),
    )


def agent_prompts(p3: Mapping[str, Any], amend: Mapping[str, Any]) -> AgentPrompts:
    return AgentPrompts(
        p3["prompts"]["A_libre"]["system"],
        p3["prompts"]["B_strict"]["system"],
        p3["user_template"],
        p3["refusal_sentence"],
        anti_leak=amend["rule"]["anti_leak"],
    )


def build_llm(entry: Mapping[str, Any], *, ledger: Any, count: Any, **settings: Any) -> Any:
    """LLM Bedrock d'une entrée du catalogue : bedrock-runtime (Converse) ou bedrock-mantle."""
    from aiact.adapters.llm.bedrock import BedrockLLM, LLMSpec, make_client
    from aiact.adapters.llm.mantle import MantleLLM, make_transport

    spec = LLMSpec(
        entry["name"],
        entry["model_id"],
        entry["region"],
        float(entry["input_per_mtok"]),
        float(entry["output_per_mtok"]),
    )
    if entry.get("endpoint") == "mantle":
        return MantleLLM(
            spec, make_transport(entry["region"]), count=count, ledger=ledger, **settings
        )
    return BedrockLLM(spec, make_client(entry["region"]), count=count, ledger=ledger, **settings)


@dataclass(frozen=True)
class AgentProtocol:
    """Les quatre fichiers figés qui définissent l'agent mesuré."""

    proto: dict[str, Any]
    amend: dict[str, Any]
    amend3: dict[str, Any]
    p3: dict[str, Any]

    @property
    def settings(self) -> AgentSettings:
        return agent_settings(self.proto, self.amend)

    @property
    def prompts(self) -> AgentPrompts:
        return agent_prompts(self.p3, self.amend)

    @property
    def tier(self) -> tuple[str, dict[str, float]]:
        return tier_settings(self.amend3)

    def entry(self, name: str) -> dict[str, Any]:
        return next(e for e in self.p3["catalog"] if e["name"] == name)

    def llm_settings(self) -> dict[str, dict[str, Any]]:
        """Réglages des trois LLM, exactement ceux de la mesure (t18.Services)."""
        an, gen = self.proto["agent"]["start"]["analysis"], self.p3["generation"]
        nova = next(c for c in self.p3["candidates"] if c["name"] == "nova-2-lite")
        return {
            "analysis": {
                "entry": an["llm"],
                "temperature": float(an["temperature"]),
                "max_tokens": int(an["max_tokens"]),
                "additional_fields": None,
            },
            "answer": {
                "entry": self.proto["baseline"]["llm"],
                "temperature": gen["temperature"],
                "max_tokens": int(gen["max_tokens"]),
                "additional_fields": None,
            },
            "fallback": {
                "entry": "nova-2-lite",
                "temperature": gen["temperature"],
                "max_tokens": int(gen["max_tokens"]),
                "additional_fields": nova.get("additional_fields") or None,
            },
        }


def load_agent_protocol(config_dir: Path = CONFIG_DIR) -> AgentProtocol:
    raw = {
        k: yaml.safe_load((config_dir / f).read_text(encoding="utf-8")) for k, f in FILES.items()
    }
    return AgentProtocol(**raw)


def worst_case_usd(
    protocol: AgentProtocol,
    *,
    count: Callable[[str], int],
    question: str,
    cloud: Mapping[str, Any],
    rerank_price_per_1000: float,
    embed_price_per_mtok: float,
) -> dict[str, float]:
    """Pire cas de la question ENTIÈRE (correction a), avec les mêmes provisions que les
    adaptateurs (marges d'entrée, tier Priority, étalonnage et marge du reranker) :
    analyse + 2 réponses Gemma + 2 replis Nova + 3 rerankings + 4 embeddings de requête.
    Calculé avec la question elle-même (connue avant la réservation) : une question réserve ce
    montant avant de commencer, elle n'est jamais coupée au milieu."""
    s, p, llm = protocol.settings, protocol.prompts, protocol.llm_settings()
    q_tokens = count(question)  # même compteur que les provisions des adaptateurs
    query_tokens = 300  # requêtes de l'analyse : 300 caractères au plus chacune
    tier, premiums = protocol.tier
    gemma_mult = 1.0 + premiums.get(tier, 0.0)

    def price(name: str, n_in: float, n_out: int, mult: float = 1.0) -> float:
        e = protocol.entry(name)
        return (
            (n_in * float(e["input_per_mtok"]) + n_out * float(e["output_per_mtok"])) / 1e6 * mult
        )

    an = protocol.proto["agent"]["start"]["analysis"]
    an_in = (count(an["system"]) + count(an["user"]) + q_tokens) * INPUT_TOKEN_MARGIN + 50
    system = max((p.system_a, p.system_b + "\n" + p.anti_leak), key=count)
    ans_in = count(system) + count(p.user_template) + s.budget_tokens + q_tokens
    ans_in = ans_in * INPUT_TOKEN_MARGIN + 50
    window = protocol.proto["baseline"]["window"]
    docs, tokens = int(window["rerank_max"]), int(window["rerank_tokens"])
    chunks = (docs * q_tokens + tokens) / 500 + docs  # borne de estimate_queries (500 tokens)
    units = math.ceil(chunks / 100)
    rr = units * rerank_price_per_1000 / 1000
    rr *= float(cloud.get("cost_calibration", {}).get(protocol.proto["baseline"]["reranker"], 1.0))
    rr *= float(cloud.get("cost_safety_margin", 1.0))
    la, lg = llm["analysis"], llm["answer"]
    out = {
        "analysis": price(la["entry"], an_in, la["max_tokens"], gemma_mult),
        "answers_gemma_x2": 2 * price(lg["entry"], ans_in, lg["max_tokens"], gemma_mult),
        "fallbacks_nova_x2": 2 * price("nova-2-lite", ans_in, llm["fallback"]["max_tokens"]),
        "reranks_x3": 3 * rr,
        "embeddings_x4": (q_tokens + 3 * query_tokens) * EMBED_MARGIN * embed_price_per_mtok / 1e6,
    }  # fmt: skip
    out["total"] = sum(out.values())
    return out
