"""Phase 2 : rerankers sur les trios figés (évaluateur, plafond, contrôles, empreintes)."""

from pathlib import Path

import pytest

from aiact.cache import JsonCache
from aiact.domain.models import Chunk, ScoredChunk
from aiact.evaluation.gold import GoldQuestion
from aiact.evaluation.phase2 import (
    CONTROL_PAIRS,
    ceiling_recalls,
    control_check,
    footprints,
    make_rerank_evaluator,
    rerank_window_tokens,
    token_window,
    window_ceiling,
)
from aiact.evaluation.protocol import Candidate, load_phase

PHASE2 = Path(__file__).resolve().parents[2] / "config" / "phase2_reranking.yaml"
CHUNKS = [Chunk(id=f"c{i}", text=f"texte {i}", source="AIA", n_tokens=100, units=(f"AIA:art{i}",))
          for i in range(60)]  # fmt: skip
TRIO = {"chunking": "fixed", "chunk_tokens": 384, "embedding": "e5-large-instruct",
        "method": "dense", "task": "t"}  # fmt: skip


class FakeRetriever:
    calls = 0

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        FakeRetriever.calls += 1
        return [ScoredChunk(c, 1.0 - i / 100) for i, c in enumerate(CHUNKS[:k])]


class ReverseReranker:
    calls = 0

    def rerank(self, query, chunks, top_n):
        ReverseReranker.calls += 1
        return [ScoredChunk(s.chunk, float(i)) for i, s in enumerate(reversed(chunks))][:top_n]


class FakeFactory:
    def retriever(self, candidate: Candidate) -> FakeRetriever:
        return FakeRetriever()

    seen: list[tuple[str, str]] = []

    def reranker(self, name: str, task: str | None, embedding: str):
        assert name != "none"
        FakeFactory.seen.append((embedding, name))
        return ReverseReranker()

    def chunk_map(self, chunking: str, size: int) -> dict[str, Chunk]:
        return {c.id: c for c in CHUNKS}


def _q(units: tuple[str, ...]) -> GoldQuestion:
    return GoldQuestion(id="q1", question="quoi ?", lang="fr", type="factual", units=units)


def _cand(reranker: str) -> Candidate:
    extra = {"rerank_task": "t"} if reranker.startswith("qwen") else {}
    params = {**TRIO, "reranker": reranker, "rerank_tokens": 5000, "rerank_max": 200,
              "token_budget": 4000, **extra}  # fmt: skip
    return Candidate(f"fixed__{reranker}", params)


def test_none_keeps_retrieval_order_and_reranker_reorders(tmp_path: Path) -> None:
    ev = make_rerank_evaluator(FakeFactory(), ks=(10, 20), ndcg_k=10, token_budgets=(4000,),
                               cache=JsonCache(tmp_path, "x"))  # fmt: skip
    gold = _q(("AIA:art49",))  # 50e passage de la recherche
    none = ev(_cand("none"), gold, 0)
    rr = ev(_cand("mmarco-minilm"), gold, 0)
    assert none.extra["reranked_ids"][:2] == ["c0", "c1"] and len(none.extra["reranked_ids"]) == 50
    assert rr.extra["reranked_ids"][0] == "c49"
    assert none.metrics["article_recall@20"] == 0.0 and rr.metrics["article_recall@20"] == 1.0
    assert none.extra["rerank_latency"] == 0.0
    assert FakeFactory.seen[-1] == ("e5-large-instruct", "mmarco-minilm")  # lot propre au couple
    assert rr.latency == pytest.approx(rr.extra["retrieve_latency"] + rr.extra["rerank_latency"])


def test_retrieval_and_rerank_are_cached(tmp_path: Path) -> None:
    FakeRetriever.calls = ReverseReranker.calls = 0
    ev = make_rerank_evaluator(FakeFactory(), ks=(10,), ndcg_k=10, cache=JsonCache(tmp_path, "x"))
    for _ in range(2):
        ev(_cand("none"), _q(("AIA:art1",)), 0)
        ev(_cand("mmarco-minilm"), _q(("AIA:art1",)), 0)
    assert FakeRetriever.calls == 1  # une recherche partagée par les rerankers du trio
    assert ReverseReranker.calls == 1


def test_ceiling_recalls() -> None:
    qs = [_q(("AIA:art5",)), _q(("AIA:art30",)), _q(("AIA:art70",))]
    out = ceiling_recalls(FakeRetriever(), qs, ks=(20, 50))
    assert out == {
        "article_recall@20": pytest.approx(1 / 3),
        "article_recall@50": pytest.approx(2 / 3),
    }


def test_control_check() -> None:
    texts = {u: f"texte {u}" for p in CONTROL_PAIRS for u in (p.good, p.bad)}
    seen: list[list[str]] = []

    def good_first(q: str, ts: list[str]) -> list[float]:
        seen.append(ts)
        return [1.0, 0.0]

    assert all(r["passed"] for r in control_check(good_first, texts))
    assert seen[0] == [texts["AIA:art3(1)"], texts["RGPD:art33(1)"]]  # bon passage, puis l'autre
    assert not any(r["passed"] for r in control_check(lambda q, ts: [0.0, 1.0], texts))
    assert not any(r["passed"] for r in control_check(lambda q, ts: [1.0, 1.0], texts))


def test_control_pairs_are_distinct_units() -> None:
    assert len(CONTROL_PAIRS) == 5
    assert all(p.good != p.bad for p in CONTROL_PAIRS)


def test_footprints() -> None:
    from aiact.evaluation.protocol import DecisionRule, PhaseSpec

    spec = PhaseSpec("p", "dev", {"m": 1.0}, (), DecisionRule(),
                     (_cand("none"), _cand("mmarco-minilm")))  # fmt: skip
    probe = {"query_time": {"e5-large-instruct": {"none": 0.9, "mmarco-minilm": 1.4}}}
    assert footprints(spec, probe) == {"fixed__none": {"peak_vram_gb": 0.9},
                                       "fixed__mmarco-minilm": {"peak_vram_gb": 1.4}}  # fmt: skip


@pytest.mark.skipif(not PHASE2.exists(), reason="protocole pas encore écrit")
def test_phase2_settings() -> None:
    spec = load_phase(PHASE2)
    assert len(spec.candidates) == 12 and spec.split == "dev"
    assert spec.decision.tiebreak == ("peak_vram_gb", "latency")
    assert dict(spec.decision.tiebreak_tolerance) == {"latency": 0.20}
    assert spec.weights == {"article_recall@4000tok": 0.5, "paragraph_recall@4000tok": 0.25,
                            "article_ndcg@10": 0.25}  # fmt: skip
    assert {c.params["reranker"] for c in spec.candidates} == {
        "none",
        "mmarco-minilm",
        "bge-reranker-v2-m3",
        "qwen3-reranker-0.6b",
    }
    assert {c.params["rerank_max"] for c in spec.candidates} == {200}
    assert len({c.params["rerank_tokens"] for c in spec.candidates}) == 1
    assert spec.candidates[0].params["rerank_tokens"] % 1000 == 0
    trios = {(c.params["chunking"], c.params["embedding"]) for c in spec.candidates}
    assert trios == {("fixed", "e5-large-instruct"), ("paragraph_header", "qwen3-0.6b"),
                     ("paragraph_header", "e5-large-instruct")}  # fmt: skip


def test_token_window_keeps_whole_passages_within_budget() -> None:
    sizes = [400, 300, 300, 200, 500]
    chunks = [
        Chunk(id=f"w{i}", text="", source="AIA", n_tokens=n, units=()) for i, n in enumerate(sizes)
    ]
    assert [c.id for c in token_window(chunks, 1000, 200)] == ["w0", "w1", "w2"]
    assert [c.id for c in token_window(chunks, 1000, 2)] == ["w0", "w1"]  # plafond de passages
    assert [c.id for c in token_window(chunks, 5000, 200)] == [c.id for c in chunks]


def test_rerank_window_tokens_is_the_rounded_median_of_top50() -> None:
    class Sized:
        def __init__(self, n: int) -> None:
            self.n = n

        def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
            n = int(query)
            return [
                ScoredChunk(Chunk(id=str(i), text="", source="AIA", n_tokens=n, units=()), 1.0)
                for i in range(k)
            ]

    qs = [
        GoldQuestion(id=str(n), question=str(n), lang="fr", type="factual") for n in (300, 372, 390)
    ]
    # totaux des 50 premiers : 15 000, 18 600, 19 500 -> médiane 18 600 -> 19 000
    assert rerank_window_tokens(Sized(0), qs) == 19000


def test_window_ceiling() -> None:
    qs = [_q(("AIA:art5",)), _q(("AIA:art30",)), _q(("AIA:art70",))]
    out = window_ceiling(FakeRetriever(), qs, tokens=2500, max_n=200)  # 25 passages de 100 tokens
    assert out["article_recall@window"] == pytest.approx(1 / 3)
    assert out["median_passages"] == 25


def test_rerank_batch_per_embedding_and_reranker() -> None:
    from aiact.evaluation.phase2 import rerank_batch

    config = {
        "hardware": {
            "rerank_batch_size": {
                "e5-large-instruct": {"bge-reranker-v2-m3": 2},
                "qwen3-0.6b": {"bge-reranker-v2-m3": 8},
            }
        }
    }
    assert rerank_batch(config, "e5-large-instruct", "bge-reranker-v2-m3") == 2
    assert rerank_batch(config, "qwen3-0.6b", "bge-reranker-v2-m3") == 8
    with pytest.raises(KeyError):
        rerank_batch(config, "qwen3-0.6b", "mmarco-minilm")
