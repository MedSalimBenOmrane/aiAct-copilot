"""Rerankers locaux (phase 2) : ordre par score, instruction, révisions figées."""

import numpy as np
import pytest

from aiact.adapters.reranking.cross_encoder import (
    RERANKER_MODELS,
    CrossEncoderReranker,
)
from aiact.domain.models import Chunk, ScoredChunk


class FakeCrossEncoder:
    """Score = nombre de mots de la requête présents dans le passage."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def predict(self, pairs, batch_size=32, prompt=None, show_progress_bar=None, **_):
        self.calls.append({"n": len(pairs), "batch_size": batch_size, "prompt": prompt})
        return np.array([len(set(q.split()) & set(d.split())) for q, d in pairs], dtype=np.float32)


def _scored(texts: list[str]) -> list[ScoredChunk]:
    return [
        ScoredChunk(Chunk(id=f"c{i}", text=t, source="AIA", n_tokens=5, units=(f"AIA:art{i}",)),
                    score=1.0 - i / 10)
        for i, t in enumerate(texts)
    ]  # fmt: skip


def test_reorders_by_reranker_score_and_cuts() -> None:
    model = FakeCrossEncoder()
    rr = CrossEncoderReranker(RERANKER_MODELS["mmarco-minilm"], model, batch_size=4)
    out = rr.rerank(
        "notation sociale interdite",
        _scored(["autre", "notation sociale", "notation sociale interdite"]),
        top_n=2,
    )
    assert [s.chunk.id for s in out] == ["c2", "c1"]
    assert out[0].score >= out[1].score
    assert model.calls[0]["batch_size"] == 4 and model.calls[0]["prompt"] is None


def test_ties_keep_retrieval_order() -> None:
    rr = CrossEncoderReranker(
        RERANKER_MODELS["bge-reranker-v2-m3"], FakeCrossEncoder(), batch_size=8
    )
    out = rr.rerank("x", _scored(["a", "b", "c"]), top_n=3)
    assert [s.chunk.id for s in out] == ["c0", "c1", "c2"]


def test_qwen_gets_the_task_instruction() -> None:
    model = FakeCrossEncoder()
    rr = CrossEncoderReranker(RERANKER_MODELS["qwen3-reranker-0.6b"], model, batch_size=8,
                              task="retrieve the legal provisions")  # fmt: skip
    rr.rerank("q", _scored(["a"]), top_n=1)
    assert model.calls[0]["prompt"] == "retrieve the legal provisions"


def test_instruction_required_for_qwen_only() -> None:
    with pytest.raises(ValueError):
        CrossEncoderReranker(
            RERANKER_MODELS["qwen3-reranker-0.6b"], FakeCrossEncoder(), batch_size=8
        )
    with pytest.raises(ValueError):
        CrossEncoderReranker(
            RERANKER_MODELS["mmarco-minilm"], FakeCrossEncoder(), batch_size=8, task="t"
        )


def test_empty_input() -> None:
    rr = CrossEncoderReranker(RERANKER_MODELS["mmarco-minilm"], FakeCrossEncoder(), batch_size=8)
    assert rr.rerank("q", [], top_n=5) == []


def test_pinned_revisions() -> None:
    assert RERANKER_MODELS["mmarco-minilm"].model_id == "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    assert RERANKER_MODELS["mmarco-minilm"].revision.startswith("1427fd652930")
    assert RERANKER_MODELS["bge-reranker-v2-m3"].revision.startswith("953dc6f6f85a")
    assert RERANKER_MODELS["qwen3-reranker-0.6b"].revision.startswith("e61197ed4502")
    assert {m.license for m in RERANKER_MODELS.values()} == {"apache-2.0"}


def test_token_batches_sort_by_length_and_cap_padded_tokens() -> None:
    from aiact.adapters.reranking.cross_encoder import token_batches

    lengths = [100, 500, 120, 480, 300]
    batches = token_batches(lengths, max_tokens=1000)
    assert [i for b in batches for i in b] == [0, 2, 4, 3, 1]  # longueur croissante
    assert all(len(b) * max(lengths[i] for i in b) <= 1000 for b in batches)
    assert token_batches([5000], max_tokens=1000) == [[0]]  # une paire trop longue reste seule


def test_token_batched_scores_keep_input_order() -> None:
    model = FakeCrossEncoder()
    plain = CrossEncoderReranker(RERANKER_MODELS["mmarco-minilm"], model, batch_size=2)
    fast = CrossEncoderReranker(RERANKER_MODELS["mmarco-minilm"], model, batch_size=2,
                                max_batch_tokens=6, length=lambda q, d: len(d.split()))  # fmt: skip
    texts = ["a b c d", "a", "a b", "x y z a b c"]
    assert fast.scores("a b c", texts) == plain.scores("a b c", texts)
    assert [c["n"] for c in model.calls] == [2, 1, 1, 4]  # rapide : (1, 2), 4, 6 mots ; puis fixe
