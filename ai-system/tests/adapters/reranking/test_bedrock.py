"""Reranker Bedrock (phase 2c), testé avec une doublure du client : aucun appel à AWS."""

from pathlib import Path

import pytest

from aiact.adapters.reranking.bedrock import (
    BEDROCK_RERANKERS,
    BedrockReranker,
    BudgetExceededError,
    CostLedger,
    estimate_queries,
)
from aiact.domain.models import Chunk, ScoredChunk


class FakeClient:
    """Score = nombre de mots de la requête présents dans le passage ; pagination possible."""

    def __init__(self, page: int | None = None) -> None:
        self.calls: list[dict] = []
        self.page = page

    def rerank(self, **kwargs):
        self.calls.append(kwargs)
        q = kwargs["queries"][0]["textQuery"]["text"]
        docs = [s["inlineDocumentSource"]["textDocument"]["text"] for s in kwargs["sources"]]
        results = sorted(
            (
                {"index": i, "relevanceScore": len(set(q.split()) & set(d.split())) / 10}
                for i, d in enumerate(docs)
            ),
            key=lambda r: -r["relevanceScore"],
        )
        start = int(kwargs.get("nextToken") or 0)
        if self.page is None:
            return {"results": results}
        chunk = results[start : start + self.page]
        out = {"results": chunk}
        if start + self.page < len(results):
            out["nextToken"] = str(start + self.page)
        return out


def words(text: str) -> int:
    return len(text.split())


def _scored(texts: list[str]) -> list[ScoredChunk]:
    return [
        ScoredChunk(Chunk(id=f"c{i}", text=t, source="AIA", n_tokens=5, units=()), 1.0 - i / 10)
        for i, t in enumerate(texts)
    ]


def _reranker(client, ledger=None, name="cohere-rerank-3.5") -> BedrockReranker:
    return BedrockReranker(
        BEDROCK_RERANKERS[name], client, region="eu-central-1", count=words, ledger=ledger
    )


def test_request_shape_and_model_arn() -> None:
    client = FakeClient()
    _reranker(client).scores("notation sociale", ["a", "b"])
    call = client.calls[0]
    assert call["queries"] == [{"type": "TEXT", "textQuery": {"text": "notation sociale"}}]
    assert call["sources"][1] == {
        "type": "INLINE",
        "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": "b"}},
    }
    cfg = call["rerankingConfiguration"]
    assert cfg["type"] == "BEDROCK_RERANKING_MODEL"
    assert cfg["bedrockRerankingConfiguration"]["numberOfResults"] == 2
    assert cfg["bedrockRerankingConfiguration"]["modelConfiguration"]["modelArn"] == (
        "arn:aws:bedrock:eu-central-1::foundation-model/cohere.rerank-v3-5:0"
    )


def test_reorders_by_score_and_keeps_input_order_for_scores() -> None:
    rr = _reranker(FakeClient())
    texts = ["autre", "notation sociale", "notation sociale interdite"]
    assert rr.scores("notation sociale interdite", texts) == pytest.approx([0.0, 0.2, 0.3])
    out = rr.rerank("notation sociale interdite", _scored(texts), top_n=2)
    assert [s.chunk.id for s in out] == ["c2", "c1"]


def test_pagination_collects_every_result() -> None:
    rr = _reranker(FakeClient(page=2))
    assert len(rr.scores("a", ["a", "b", "c", "a b"])) == 4


def test_estimate_queries_counts_100_chunks_per_query() -> None:
    assert estimate_queries([10] * 100, query_tokens=5) == 1
    assert estimate_queries([10] * 101, query_tokens=5) == 2
    assert estimate_queries([600] + [10] * 99, query_tokens=5) == 2  # 605 tokens = 2 morceaux


def test_cost_is_recorded_per_call(tmp_path: Path) -> None:
    ledger = CostLedger(tmp_path / "ledger.jsonl", limit_usd=2.0)
    rr = _reranker(FakeClient(), ledger, name="amazon-rerank-1.0")
    rr.scores("q", ["a"] * 150)
    assert rr.last_queries == 2 and rr.last_cost == pytest.approx(0.002)
    assert CostLedger(tmp_path / "ledger.jsonl", limit_usd=2.0).total() == pytest.approx(0.002)


def test_budget_stops_before_the_call(tmp_path: Path) -> None:
    client = FakeClient()
    ledger = CostLedger(tmp_path / "ledger.jsonl", limit_usd=0.003)
    rr = _reranker(client, ledger)  # 2 $ / 1000 requêtes
    rr.scores("q", ["a"])
    with pytest.raises(BudgetExceededError):
        rr.scores("q", ["a"])
    assert len(client.calls) == 1


def test_empty_input_makes_no_call() -> None:
    client = FakeClient()
    assert _reranker(client).scores("q", []) == []
    assert client.calls == []


def test_specs() -> None:
    assert BEDROCK_RERANKERS["cohere-rerank-3.5"].model_id == "cohere.rerank-v3-5:0"
    assert BEDROCK_RERANKERS["amazon-rerank-1.0"].model_id == "amazon.rerank-v1:0"
    assert BEDROCK_RERANKERS["cohere-rerank-3.5"].price_per_1000 == 2.0
    assert BEDROCK_RERANKERS["amazon-rerank-1.0"].price_per_1000 == 1.0


class ThrottledOnce(FakeClient):
    def __init__(self) -> None:
        super().__init__()
        self.throttled = False

    def rerank(self, **kwargs):
        from botocore.exceptions import ClientError

        if not self.throttled:
            self.throttled = True
            raise ClientError(
                {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Rerank"
            )
        return super().rerank(**kwargs)


def test_throttling_waits_retries_and_is_neither_billed_nor_timed(tmp_path: Path) -> None:
    waits: list[float] = []
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=2.0)
    rr = BedrockReranker(
        BEDROCK_RERANKERS["cohere-rerank-3.5"],
        ThrottledOnce(),
        region="eu-central-1",
        count=words,
        ledger=ledger,
        sleep=waits.append,
    )
    assert len(rr.scores("a", ["a", "b"])) == 2
    assert waits == [2.0]
    assert ledger.total() == pytest.approx(0.002)  # un seul appel facturé
    assert 0.0 <= rr.last_latency < 1.0  # appel réussi seulement, attente exclue


def test_other_errors_are_raised() -> None:
    from botocore.exceptions import ClientError

    class Denied(FakeClient):
        def rerank(self, **kwargs):
            raise ClientError(
                {"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "Rerank"
            )

    with pytest.raises(ClientError):
        _reranker(Denied()).scores("a", ["a"])


def test_cloud_cache_key_records_the_timing_method() -> None:
    from aiact.evaluation.phase2 import rerank_key

    base = {"chunking": "paragraph_header", "chunk_tokens": 384}
    assert rerank_key({**base, "reranker": "cohere-rerank-3.5"}, "q", ["a"])["timing"] == (
        "successful_call_only"
    )
    assert "timing" not in rerank_key({**base, "reranker": "qwen3-reranker-0.6b"}, "q", ["a"])


def test_calibrated_cost_with_margin_is_recorded_and_checked(tmp_path: Path) -> None:
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=2.0)
    rr = BedrockReranker(
        BEDROCK_RERANKERS["cohere-rerank-3.5"],
        FakeClient(),
        region="eu-central-1",
        count=words,
        ledger=ledger,
        calibration=1.41,
        margin=1.25,
    )
    rr.scores("q", ["a"])  # 1 requête estimée = 0,002 $ brut
    assert rr.last_cost == pytest.approx(0.002 * 1.41)  # coût attendu, étalonné
    assert ledger.total() == pytest.approx(0.002 * 1.41 * 1.25)  # provision, marge comprise


def test_calibrated_ledger_blocks_before_the_real_cap(tmp_path: Path) -> None:
    """Le coût réel (facteur 1,41) ne doit jamais atteindre le plafond avant le blocage."""
    client = FakeClient()
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=0.05)
    rr = BedrockReranker(
        BEDROCK_RERANKERS["cohere-rerank-3.5"],
        client,
        region="eu-central-1",
        count=words,
        ledger=ledger,
        calibration=1.41,
        margin=1.25,
    )
    with pytest.raises(BudgetExceededError):
        for _ in range(100):
            rr.scores("q", ["a"])
    real = len(client.calls) * 0.002 * 1.41
    assert real <= 0.05 / 1.25 + 1e-9


def test_calibration_from_billed_units() -> None:
    from aiact.adapters.reranking.bedrock import calibration_factors

    ledger = [
        {"model": "cohere-rerank-3.5", "queries": 230},
        {"model": "amazon-rerank-1.0", "queries": 198},
    ]
    factors = calibration_factors(ledger, {"cohere-rerank-3.5": 325, "amazon-rerank-1.0": 256})
    assert factors == {
        "cohere-rerank-3.5": pytest.approx(1.413, abs=1e-3),
        "amazon-rerank-1.0": pytest.approx(1.293, abs=1e-3),
    }
