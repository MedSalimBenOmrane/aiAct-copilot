"""Phase 2c : règle de choix du reranker cloud (écrite avant les scores)."""

from pathlib import Path

import pytest

from aiact.cache import JsonCache
from aiact.evaluation.phase2c import candidate_params, decide, load_protocol

BASE = [0.5, 0.6, 0.7, 0.4, 0.55] * 6
RULE = {"alpha": 0.05, "latency_p95_max_s": 3.0, "n_resamples": 500, "seed": 0}


def _comp(delta: float) -> list[float]:
    return [b + delta for b in BASE]


def _decide(**over):
    args = {
        "composites": {
            "none": BASE,
            "qwen": _comp(0.12),
            "cohere": _comp(0.10),
            "amazon": _comp(0.05),
        },
        "p95": {"cohere": 1.0, "amazon": 0.8},
        "controls": {"cohere": True, "amazon": True},
        "guardrails": {"cohere": True, "amazon": True},
    }
    args.update(over)
    return decide(**args, cloud=("cohere", "amazon"), none="none", reference="qwen", rule=RULE)


def test_best_composite_among_fast_significant_cloud_models() -> None:
    d = _decide()
    assert d["winner"] == "cohere"
    assert d["tests"]["cohere"]["significant"] and d["tests"]["amazon"]["significant"]
    assert d["vs_reference"]["cohere"]["diff"] == pytest.approx(-0.02)


def test_latency_over_3s_excludes() -> None:
    assert _decide(p95={"cohere": 3.5, "amazon": 0.8})["winner"] == "amazon"


def test_failed_controls_exclude_before_the_test() -> None:
    d = _decide(controls={"cohere": True, "amazon": False})
    assert d["winner"] == "cohere" and "amazon" not in d["tests"]
    assert "contrôles" in d["excluded"]["amazon"]


def test_no_significant_gain_means_no_winner() -> None:
    noisy = [b + d for b, d in zip(BASE, [0.02, -0.02, 0.01, -0.01, 0.0] * 6, strict=True)]
    d = _decide(
        composites={"none": BASE, "qwen": _comp(0.1), "cohere": noisy, "amazon": _comp(-0.1)}
    )
    assert d["winner"] is None


def test_protocol_and_params() -> None:
    proto = load_protocol()
    assert proto["region"] == "eu-central-1" and proto["budget_usd"] == 2.0
    names = [c["name"] for c in proto["candidates"]]
    assert names == ["none", "qwen3-reranker-0.6b", "cohere-rerank-3.5", "amazon-rerank-1.0"]
    qwen = candidate_params(proto, proto["candidates"][1])
    assert qwen == {
        "chunking": "paragraph_header",
        "chunk_tokens": 384,
        "embedding": "qwen3-0.6b",
        "method": "dense",
        "task": proto["task"],
        "reranker": "qwen3-reranker-0.6b",
        "rerank_task": proto["task"],
        "rerank_tokens": 19000,
        "rerank_max": 200,
        "token_budget": 4000,
    }
    assert "rerank_task" not in candidate_params(proto, proto["candidates"][2])


def test_qwen_params_hit_the_phase2_cache_key() -> None:
    from aiact.evaluation.phase2 import _spec, rerank_key

    proto = load_protocol()
    phase2 = next(
        c
        for c in _spec().candidates
        if c.name == "paragraph_header__qwen3-0.6b__qwen3-reranker-0.6b"
    )
    ours = candidate_params(proto, proto["candidates"][1])
    assert rerank_key(ours, "q", ["a"]) == rerank_key(phase2.params, "q", ["a"])


def test_cost_flows_from_the_reranker_to_the_result(tmp_path: Path) -> None:
    from aiact.domain.models import Chunk, ScoredChunk
    from aiact.evaluation.gold import GoldQuestion
    from aiact.evaluation.phase2 import make_rerank_evaluator
    from aiact.evaluation.protocol import Candidate

    chunks = [
        Chunk(id=f"c{i}", text="t", source="AIA", n_tokens=100, units=(f"AIA:art{i}",))
        for i in range(5)
    ]

    class Paid:
        last_cost = 0.004

        def rerank(self, query, scored, top_n):
            return scored[:top_n]

    class Factory:
        def retriever(self, c):
            class R:
                def retrieve(self, q, k):
                    return [ScoredChunk(c, 1.0) for c in chunks[:k]]

            return R()

        def reranker(self, name, task, embedding):
            return Paid()

        def chunk_map(self, chunking, size):
            return {c.id: c for c in chunks}

    params = {
        "chunking": "paragraph_header",
        "chunk_tokens": 384,
        "embedding": "e",
        "method": "dense",
        "task": "t",
        "reranker": "cohere-rerank-3.5",
        "rerank_tokens": 1000,
        "rerank_max": 200,
    }
    ev = make_rerank_evaluator(Factory(), ks=(10,), ndcg_k=10, cache=JsonCache(tmp_path, "x"))
    q = GoldQuestion(id="q", question="q ?", lang="fr", type="factual", units=("AIA:art1",))
    assert ev(Candidate("c", params), q, 0).cost == pytest.approx(0.004)
    assert ev(Candidate("c", params), q, 0).cost == pytest.approx(0.004)  # relu du cache
