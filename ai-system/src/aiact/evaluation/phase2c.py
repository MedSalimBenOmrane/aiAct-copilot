"""Phase 2c : rerankers cloud (Bedrock, eu-central-1) face à « aucun » et à Qwen3-Reranker.

Protocole : config/phase2c_cloud.yaml (commité avant tout appel payant). Étapes :
    uv run python -m aiact.evaluation.phase2c --controls       # 5 paires FR par modèle cloud
    uv run python -m aiact.evaluation.phase2c --run            # 4 lignes × 80 questions dev
    uv run python -m aiact.evaluation.phase2c --decide         # règle de choix
    uv run python -m aiact.evaluation.phase2c --cpu-embedding  # Qwen3-Embedding sur CPU

« none » et Qwen3-Reranker reprennent le cache de la phase 2 (mêmes clés) ; les appels
cloud sont mis en cache (réponses, latence d'origine, coût) et passent par le registre
de coûts, plafonné au budget du protocole.
"""

import json
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import yaml

from aiact.evaluation.stats import holm, paired_bootstrap_ci, wilcoxon_p

PROTOCOL = "phase2c_cloud.yaml"
RUN_DIR = ("eval", "runs", "phase2c")


def load_protocol() -> dict[str, Any]:
    from aiact.config import AI_SYSTEM_ROOT

    return yaml.safe_load((AI_SYSTEM_ROOT / "config" / PROTOCOL).read_text(encoding="utf-8"))


def candidate_params(proto: Mapping[str, Any], cand: Mapping[str, Any]) -> dict[str, Any]:
    """Paramètres au format de l'évaluateur de la phase 2 (mêmes clés de cache)."""
    params = {**proto["trio"], "task": proto["task"], "reranker": cand["reranker"]}
    if "rerank_task" in cand:
        params["rerank_task"] = cand["rerank_task"]
    params.update(proto["window"])
    params["token_budget"] = 4000
    return params


def decide(
    *,
    composites: Mapping[str, Sequence[float]],
    p95: Mapping[str, float],
    controls: Mapping[str, bool],
    guardrails: Mapping[str, bool],
    cloud: Sequence[str],
    none: str,
    reference: str,
    rule: Mapping[str, Any],
) -> dict[str, Any]:
    """Règle du protocole : contrôles, garde-fou, p95 <= max, gain significatif (Holm sur les
    modèles cloud testés), puis meilleur composite. Écart avec la référence locale en plus."""
    n, seed = int(rule["n_resamples"]), int(rule["seed"])
    excluded: dict[str, str] = {}
    tested = []
    for m in cloud:
        if not controls.get(m, False):
            excluded[m] = "échec aux contrôles (paires évidentes en français)"
        elif not guardrails.get(m, False):
            excluded[m] = "garde-fou article_recall@20 non tenu"
        else:
            tested.append(m)
    raw = {m: wilcoxon_p(composites[m], composites[none]) for m in tested}
    adjusted = holm(raw) if raw else {}
    tests = {}
    for m in tested:
        ci = paired_bootstrap_ci(composites[m], composites[none], n_resamples=n, seed=seed)
        tests[m] = {
            "diff": ci.mean,
            "low": ci.low,
            "high": ci.high,
            "p_value": raw[m],
            "p_holm": adjusted[m],
            "significant": bool(adjusted[m] < float(rule["alpha"]) and ci.mean > 0),
        }
    eligible = []
    for m in tested:
        if p95[m] > float(rule["latency_p95_max_s"]):
            excluded[m] = f"latence p95 {p95[m]:.2f} s > {rule['latency_p95_max_s']} s"
        elif not tests[m]["significant"]:
            excluded[m] = "gain face à « aucun » non significatif"
        else:
            eligible.append(m)
    winner = max(eligible, key=lambda m: float(np.mean(composites[m]))) if eligible else None
    vs_reference = {}
    for m in cloud:
        ci = paired_bootstrap_ci(composites[m], composites[reference], n_resamples=n, seed=seed)
        vs_reference[m] = {"diff": ci.mean, "low": ci.low, "high": ci.high}
    return {
        "winner": winner,
        "eligible": eligible,
        "excluded": excluded,
        "tests": tests,
        "vs_reference": vs_reference,
    }


# --------------------------------------------------------------------------- réel


class _Factory:
    """Recherche et rerankers locaux de la phase 2 ; rerankers cloud via Bedrock."""

    def __init__(self, config: dict[str, Any], proto: dict[str, Any]) -> None:
        from aiact.adapters.reranking.bedrock import CostLedger
        from aiact.adapters.tokens.tiktoken_counter import create_token_counter
        from aiact.config import AI_SYSTEM_ROOT
        from aiact.evaluation.phase2 import RealFactory

        self.local = RealFactory(config)
        self.proto = proto
        self.count = create_token_counter(config["token_counter"])
        self.cloud = config.get("cloud", {})
        self.ledger = CostLedger(
            AI_SYSTEM_ROOT.joinpath(*RUN_DIR, "cost_ledger.jsonl"),
            limit_usd=float(proto["budget_usd"]),
        )
        self._cloud: dict[str, Any] = {}

    def retriever(self, candidate: Any) -> Any:
        return self.local.retriever(candidate)

    def chunk_map(self, chunking: str, size: int) -> Any:
        return self.local.chunk_map(chunking, size)

    def reranker(self, name: str, task: str | None, embedding: str) -> Any:
        from aiact.adapters.reranking.bedrock import BEDROCK_RERANKERS, BedrockReranker, make_client

        if name not in BEDROCK_RERANKERS:
            return self.local.reranker(name, task, embedding)
        if name not in self._cloud:
            region = self.proto["region"]
            self._cloud[name] = BedrockReranker(
                BEDROCK_RERANKERS[name],
                make_client(region),
                region=region,
                count=self.count,
                ledger=self.ledger,
                calibration=float(self.cloud.get("cost_calibration", {}).get(name, 1.0)),
                margin=float(self.cloud.get("cost_safety_margin", 1.0)),
            )
        return self._cloud[name]


def _out(name: str) -> Any:
    from aiact.config import AI_SYSTEM_ROOT

    path = AI_SYSTEM_ROOT.joinpath(*RUN_DIR, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _controls(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    from aiact.evaluation.gold import load_unit_texts
    from aiact.evaluation.phase2 import control_check

    factory, texts = _Factory(config, proto), load_unit_texts()
    out = {}
    for c in proto["candidates"]:
        if c.get("cloud"):
            rr = factory.reranker(c["reranker"], None, proto["trio"]["embedding"])
            rows = control_check(lambda q, ts, rr=rr: rr.scores(q, ts), texts)
            out[c["name"]] = {"passed": sum(r["passed"] for r in rows), "rows": rows}
    out["cost_usd_total"] = factory.ledger.total()
    return out


def _run(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    from aiact.cache import JsonCache, resolve_cache_root
    from aiact.config import AI_SYSTEM_ROOT
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split, verify_frozen
    from aiact.evaluation.phase2 import make_rerank_evaluator
    from aiact.evaluation.protocol import Candidate, composite_score
    from aiact.evaluation.tracking import MlflowTracker

    controls = json.loads(_out("controls.json").read_text(encoding="utf-8"))
    verify_frozen(GOLD_V1_PATH)
    questions = select_split(load_gold(GOLD_V1_PATH), proto["split"])
    factory = _Factory(config, proto)
    evaluate = make_rerank_evaluator(
        factory,
        ks=(10, 20),
        ndcg_k=10,
        token_budgets=(4000,),
        cache=JsonCache(resolve_cache_root(config), "retrieval"),
    )
    weights = {k: float(v) for k, v in proto["composite"].items()}
    tracker = MlflowTracker(
        AI_SYSTEM_ROOT / config["tracking"]["db"], AI_SYSTEM_ROOT / config["tracking"]["artifacts"]
    )
    rows, summary = [], {}
    for c in proto["candidates"]:
        if c.get("cloud") and controls[c["name"]]["passed"] < int(proto["controls"]["required"]):
            summary[c["name"]] = {"skipped": "échec aux contrôles"}
            continue
        params = candidate_params(proto, c)
        cand = Candidate(c["name"], params)
        per_q = []
        for q in questions:
            r = evaluate(cand, q, 0)
            comp = composite_score(r.metrics, weights) if q.units else None
            per_q.append(
                {
                    "candidate": c["name"],
                    "question_id": q.id,
                    "metrics": r.metrics,
                    "composite": comp,
                    "latency": r.latency,
                    "cost": r.cost,
                    "rerank_latency": r.extra["rerank_latency"],
                }
            )
        rows += per_q
        scored = [x for x in per_q if x["composite"] is not None]
        lat = [x["latency"] for x in per_q]
        summary[c["name"]] = {
            "composite": float(np.mean([x["composite"] for x in scored])),
            "article_recall@4000tok": float(
                np.mean([x["metrics"]["article_recall@4000tok"] for x in scored])
            ),
            "article_recall@20": float(
                np.mean([x["metrics"]["article_recall@20"] for x in scored])
            ),
            "latency_median_s": float(np.median(lat)),
            "latency_p95_s": float(np.percentile(lat, 95)),
            "cost_usd": float(sum(x["cost"] for x in per_q)),
            "n_questions": len(per_q),
        }
        tracker.log_run(
            "phase2c_cloud",
            c["name"],
            params=params,
            tags={"split": proto["split"]},
            metrics={k: v for k, v in summary[c["name"]].items() if isinstance(v, float)},
            artifacts={"summary.json": summary[c["name"]]},
        )
    _out("results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    return {"summary": summary, "cost_usd_total": factory.ledger.total()}


def _mean(rows: Sequence[Mapping[str, Any]], metric: str) -> float:
    return float(np.mean([r["metrics"][metric] for r in rows]))


def _decide(proto: dict[str, Any]) -> dict[str, Any]:
    rows = [json.loads(x) for x in _out("results.jsonl").read_text(encoding="utf-8").splitlines()]
    controls = json.loads(_out("controls.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in proto["candidates"]]
    ran = sorted({r["candidate"] for r in rows}, key=names.index)
    qids = sorted({r["question_id"] for r in rows if r["composite"] is not None})
    by = {(r["candidate"], r["question_id"]): r for r in rows}
    comp = {m: [by[(m, q)]["composite"] for q in qids] for m in ran}
    lat = {m: [r["latency"] for r in rows if r["candidate"] == m] for m in ran}
    cloud = [c["name"] for c in proto["candidates"] if c.get("cloud")]
    floor = float(proto["guardrails"][0]["min"])
    guard = {
        m: float(np.mean([by[(m, q)]["metrics"]["article_recall@20"] for q in qids])) >= floor
        for m in ran
    }
    ok = {m: controls[m]["passed"] >= int(proto["controls"]["required"]) for m in cloud}
    d = decide(
        composites={m: comp.get(m, [0.0] * len(qids)) for m in [*ran, *cloud]},
        p95={m: float(np.percentile(lat[m], 95)) for m in ran},
        controls=ok,
        guardrails=guard,
        cloud=cloud,
        none="none",
        reference="qwen3-reranker-0.6b",
        rule=proto["rule"],
    )
    table = {}
    for m in ran:
        ci = paired_bootstrap_ci(comp[m], [0.0] * len(qids), n_resamples=10_000, seed=2026)
        cost = sum(r["cost"] for r in rows if r["candidate"] == m)
        table[m] = {
            "composite": ci.mean,
            "low": ci.low,
            "high": ci.high,
            "article_recall@4000tok": float(
                np.mean([by[(m, q)]["metrics"]["article_recall@4000tok"] for q in qids])
            ),
            "latency_median_s": float(np.median(lat[m])),
            "latency_p95_s": float(np.percentile(lat[m], 95)),
            "cost_usd_per_1000_questions": 1000 * cost / len(lat[m]),
        }
    return {**d, "table": table, "n_questions": len(qids)}


def _cpu_embedding(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    """Encodage d'une question par Qwen3-Embedding sur CPU (fp32), à chaud : Fargate sans GPU."""
    import os

    import torch

    from aiact.adapters.embedding.sentence_transformer import (
        EMBEDDING_MODELS,
        format_query,
        load_model,
    )
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split
    from aiact.hardware import HardwareConfig

    hw = HardwareConfig(
        device="cpu",
        batch_size=1,
        precision="fp32",
        max_vram_gb=float(config["hardware"]["max_vram_gb"]),
    )
    spec = EMBEDDING_MODELS[proto["trio"]["embedding"]]
    model = load_model(spec, hw)
    qs = [q.question for q in select_split(load_gold(GOLD_V1_PATH), proto["split"]) if q.units]
    prep = [format_query(spec, q, proto["task"]) for q in qs]
    for text in prep[:3]:
        model.encode([text], batch_size=1)
    times = []
    for text in prep[3:33]:
        start = time.perf_counter()
        model.encode([text], batch_size=1)
        times.append(time.perf_counter() - start)
    return {
        "device": "cpu",
        "precision": "fp32",
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "n": len(times),
        "median_s": float(np.median(times)),
        "p95_s": float(np.percentile(times, 95)),
        "max_s": float(max(times)),
    }


def main(argv: list[str] | None = None) -> int:
    from aiact.config import load_config

    args = sys.argv[1:] if argv is None else argv
    commands = ("--controls", "--run", "--decide", "--cpu-embedding")
    if len(args) != 1 or args[0] not in commands:
        print("usage : python -m aiact.evaluation.phase2c " + " | ".join(commands))
        return 2
    config, proto = load_config(), load_protocol()
    name = args[0][2:]
    if name == "controls":
        result = _controls(config, proto)
    elif name == "run":
        result = _run(config, proto)
    elif name == "decide":
        result = _decide(proto)
    else:
        result = _cpu_embedding(config, proto)
    _out(f"{name.replace('-', '_')}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
