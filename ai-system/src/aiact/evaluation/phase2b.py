"""Phase 2b : fenêtre du reranker pour l'usage interactif (config/phase2b_window.yaml).

Protocole écrit et commité avant tout score de fenêtre réduite. Étapes :
    uv run python -m aiact.evaluation.phase2b --check    # accélération : écart de probabilité
    uv run python -m aiact.evaluation.bench              # latences à chaud (cette machine)
    uv run python -m aiact.evaluation.phase2b --decide   # composites (cache) + règle

Les scores du reranker viennent du cache de la phase 2 (fenêtre de 19 000 tokens) : un
cross-encoder note chaque paire séparément, et une fenêtre plus petite est un préfixe de
la liste de recherche ; on réordonne ce préfixe par les scores en cache.
"""

import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import yaml

from aiact.domain.models import Chunk
from aiact.evaluation.bench import PHASE2B, _slug, latency_summary
from aiact.evaluation.phase2 import token_window
from aiact.evaluation.stats import paired_bootstrap_ci, wilcoxon_p

__all__ = ["choose_window", "latency_summary", "rank_window", "significance_vs_none"]

PHASE2_WINNER = "paragraph_header__qwen3-0.6b__qwen3-reranker-0.6b"
PHASE2_NONE = "paragraph_header__qwen3-0.6b__none"


def rank_window(
    retrieved: Sequence[str],
    scores: Mapping[str, float] | None,
    cmap: Mapping[str, Chunk],
    *,
    tokens: int,
    max_n: int,
) -> list[str]:
    """Fenêtre (préfixe de la recherche) réordonnée par score ; ordre de recherche si `None`."""
    ids = [c.id for c in token_window([cmap[i] for i in retrieved], tokens, max_n)]
    if scores is None:
        return ids
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-scores[ids[i]], i))]


def choose_window(p95: Mapping[int, float], *, max_s: float) -> int | None:
    """Plus grande fenêtre dont la latence p95 est <= `max_s` ; None s'il n'y en a aucune."""
    ok = [w for w, v in p95.items() if v <= max_s]
    return max(ok) if ok else None


def significance_vs_none(
    window: Sequence[float], none: Sequence[float], *, alpha: float, n_resamples: int, seed: int
) -> dict[str, Any]:
    """Un seul test : Wilcoxon apparié bilatéral, significatif si p < alpha et écart > 0."""
    ci = paired_bootstrap_ci(window, none, n_resamples=n_resamples, seed=seed)
    p = wilcoxon_p(window, none)
    return {
        "diff": ci.mean,
        "low": ci.low,
        "high": ci.high,
        "p_value": p,
        "significant": bool(p < alpha and ci.mean > 0),
    }


# --------------------------------------------------------------------------- réel


def _context() -> dict[str, Any]:
    from aiact.cache import JsonCache, resolve_cache_root
    from aiact.config import AI_SYSTEM_ROOT, load_config
    from aiact.evaluation.phase2 import RealFactory, _dev_questions, _spec, trio_of

    config = load_config()
    proto = yaml.safe_load((AI_SYSTEM_ROOT / "config" / PHASE2B).read_text(encoding="utf-8"))
    spec = _spec()
    winner = next(c for c in spec.candidates if c.name == PHASE2_WINNER)
    factory = RealFactory(config)
    p = winner.params
    return {
        "config": config,
        "proto": proto,
        "params": p,
        "trio": trio_of(winner),
        "cache": JsonCache(resolve_cache_root(config), "retrieval"),
        "cmap": factory.chunk_map(p["chunking"], int(p["chunk_tokens"])),
        "questions": [q for q in _dev_questions() if q.units],
        "root": AI_SYSTEM_ROOT,
    }


def _cached_lists(ctx: dict[str, Any], question: str) -> tuple[list[str], dict[str, float]]:
    """Liste de recherche (200) et scores du reranker en cache (fenêtre de 19 000 tokens)."""
    from aiact.evaluation.phase2 import rerank_key, retrieve_key

    p = ctx["params"]
    found = ctx["cache"].get(retrieve_key(ctx["trio"], question, int(p["rerank_max"])))
    if found is None:
        raise RuntimeError(f"cache de recherche de la phase 2 absent : {question[:40]}…")
    window = token_window(
        [ctx["cmap"][i] for i in found["ids"]], int(p["rerank_tokens"]), int(p["rerank_max"])
    )
    ranked = ctx["cache"].get(rerank_key(p, question, [c.id for c in window]))
    if ranked is None:
        raise RuntimeError(f"cache de reranking de la phase 2 absent : {question[:40]}…")
    return found["ids"], dict(zip(ranked["ids"], ranked["scores"], strict=True))


def _check(ctx: dict[str, Any]) -> dict[str, Any]:
    """Scores accélérés (tri par longueur, lots en tokens) contre les scores en cache."""
    import torch

    from aiact.adapters.reranking.cross_encoder import (
        RERANKER_MODELS,
        CrossEncoderReranker,
        load_reranker_model,
    )
    from aiact.hardware import HardwareConfig

    config, p = ctx["config"], ctx["params"]
    rspec = RERANKER_MODELS[p["reranker"]]
    hardware = HardwareConfig.from_config(config)
    rr = CrossEncoderReranker(
        rspec,
        load_reranker_model(rspec, hardware),
        batch_size=1,
        task=p["rerank_task"],
        max_batch_tokens=int(config["hardware"]["rerank_batch_tokens"]),
    )
    rr.scores("échauffement", ["passage"] * 2)
    diffs, seconds = [], []
    for q in ctx["questions"]:
        _, cached = _cached_lists(ctx, q.question)
        ids = list(cached)
        torch.cuda.synchronize()
        start = time.perf_counter()
        fast = rr.scores(q.question, [ctx["cmap"][i].text for i in ids])
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
        sig = lambda x: 1 / (1 + math.exp(-x))  # noqa: E731
        diffs += [abs(sig(a) - sig(cached[i])) for i, a in zip(ids, fast, strict=True)]
    limit = float(ctx["proto"]["acceleration"]["max_abs_prob_diff"])
    return {
        "pairs": len(diffs),
        "max_abs_prob_diff": max(diffs),
        "mean_abs_prob_diff": float(np.mean(diffs)),
        "limit": limit,
        "passed": max(diffs) <= limit,
        "rerank_19000": latency_summary(seconds),
        "rerank_batch_tokens": int(config["hardware"]["rerank_batch_tokens"]),
    }


def _decide(ctx: dict[str, Any]) -> dict[str, Any]:
    import torch

    from aiact.evaluation.metrics import retrieval_scores
    from aiact.evaluation.protocol import composite_score

    proto, rule = ctx["proto"], ctx["proto"]["rule"]
    weights = {k: float(v) for k, v in proto["composite"].items()}
    bench_path = (
        ctx["root"] / "eval" / "runs" / "bench" / f"{_slug(torch.cuda.get_device_name(0))}.json"
    )
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    max_n = int(proto["max_passages"])

    def composites(tokens: int | None) -> list[float]:
        out = []
        for q in ctx["questions"]:
            retrieved, scores = _cached_lists(ctx, q.question)
            ids = rank_window(
                retrieved,
                scores if tokens else None,
                ctx["cmap"],
                tokens=tokens or int(ctx["params"]["rerank_tokens"]),
                max_n=max_n,
            )
            m = retrieval_scores(
                [ctx["cmap"][i] for i in ids],
                q.units,
                ks=(10, 20),
                ndcg_k=10,
                token_budgets=(4000,),
            )
            out.append(composite_score(m, weights))
        return out

    none = composites(None)
    table = {}
    for w in proto["windows"]:
        comp = composites(int(w))
        ci = paired_bootstrap_ci(
            comp, [0.0] * len(comp), n_resamples=int(rule["n_resamples"]), seed=int(rule["seed"])
        )
        b = bench["windows"][str(w)]
        table[str(w)] = {
            "composite": ci.mean,
            "low": ci.low,
            "high": ci.high,
            "median_passages": b["median_passages"],
            "median_s": b["median_s"],
            "p95_s": b["p95_s"],
            "peak_vram_gb": b["peak_vram_gb"],
            "_comp": comp,
        }
    chosen = choose_window(
        {int(w): t["p95_s"] for w, t in table.items()}, max_s=float(rule["latency_p95_max_s"])
    )
    test = None
    if chosen is not None:
        test = significance_vs_none(
            table[str(chosen)]["_comp"],
            none,
            alpha=float(rule["alpha"]),
            n_resamples=int(rule["n_resamples"]),
            seed=int(rule["seed"]),
        )
    interactive = chosen if test and test["significant"] else None
    for t in table.values():
        t.pop("_comp")
    return {
        "device": bench["device"],
        "n_questions": len(none),
        "none_composite": float(np.mean(none)),
        "windows": table,
        "chosen_by_latency": chosen,
        "test_vs_none": test,
        "interactive_window": interactive,
        "deep_analysis_window": 19000,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args not in (["--check"], ["--decide"]):
        print("usage : python -m aiact.evaluation.phase2b --check | --decide")
        return 2
    ctx = _context()
    result = _check(ctx) if args == ["--check"] else _decide(ctx)
    out = ctx["root"] / "eval" / "runs" / "phase2b" / f"{args[0][2:]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    from aiact.evaluation.tracking import MlflowTracker

    config = ctx["config"]
    MlflowTracker(
        ctx["root"] / config["tracking"]["db"], ctx["root"] / config["tracking"]["artifacts"]
    ).log_run(
        "phase2b_window",
        args[0][2:],
        params={"split": "dev"},
        tags={"role": args[0][2:]},
        metrics={
            k: float(v)
            for k, v in result.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        },
        artifacts={f"{args[0][2:]}.json": result},
    )
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
