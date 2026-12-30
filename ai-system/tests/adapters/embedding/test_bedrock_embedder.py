"""Embeddings cloud via Bedrock (Cohere Embed v4, Titan V2), phase 4 : appels simulés."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aiact.adapters.embedding.bedrock import BEDROCK_EMBEDDERS, BedrockEmbedder
from aiact.adapters.reranking.bedrock import BudgetExceededError, CostLedger
from aiact.cache import VectorCache


class FakeInvoke:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, model_id: str, body: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((model_id, body))
        if "texts" in body:  # Cohere
            n = len(body["texts"])
            return {"embeddings": {"float": [[float(i + 1)] * self.dim for i in range(n)]}}
        return {"embedding": [2.0] * self.dim, "inputTextTokenCount": 7}


def _count(text: str) -> int:
    return len(text.split())


def test_cohere_batches_and_input_types(tmp_path: Path) -> None:
    spec = BEDROCK_EMBEDDERS["cohere-embed-v4"]
    fake = FakeInvoke(spec.dim)
    emb = BedrockEmbedder(spec, fake, count=_count, batch_size=2)
    m = emb.embed_matrix(["a b", "c", "d"])
    assert m.shape == (3, spec.dim) and m.dtype == np.float32
    assert [len(b["texts"]) for _, b in fake.calls] == [2, 1]
    assert fake.calls[0][1]["input_type"] == "search_document"
    assert fake.calls[0][0] == "eu.cohere.embed-v4:0"
    emb.embed_queries(["q"])
    assert fake.calls[-1][1]["input_type"] == "search_query"
    assert np.allclose(np.linalg.norm(m, axis=1), 1.0)


def test_titan_one_text_per_call_real_cost(tmp_path: Path) -> None:
    spec = BEDROCK_EMBEDDERS["titan-embed-v2"]
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1.0)
    emb = BedrockEmbedder(spec, FakeInvoke(spec.dim), count=_count, ledger=ledger)
    emb.embed_matrix(["a", "b"])
    assert ledger.total() == pytest.approx(14 * spec.price_per_mtok / 1e6)


def test_cache_avoids_second_call(tmp_path: Path) -> None:
    spec = BEDROCK_EMBEDDERS["cohere-embed-v4"]
    fake = FakeInvoke(spec.dim)
    cache = VectorCache(tmp_path, "embeddings")
    BedrockEmbedder(spec, fake, count=_count, cache=cache).embed_matrix(["a", "b"])
    BedrockEmbedder(spec, fake, count=_count, cache=cache).embed_matrix(["a", "b"])
    assert len(fake.calls) == 1


def test_budget_checked_before_call(tmp_path: Path) -> None:
    spec = BEDROCK_EMBEDDERS["cohere-embed-v4"]
    fake = FakeInvoke(spec.dim)
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1e-9)
    with pytest.raises(BudgetExceededError):
        BedrockEmbedder(spec, fake, count=_count, ledger=ledger).embed_matrix(["a b c"])
    assert fake.calls == []
