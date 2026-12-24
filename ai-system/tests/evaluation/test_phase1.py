"""Phase 1 : construction des retrievers depuis les candidats, contrôle du budget, protocole."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from aiact.adapters.chunking.legal import load_corpus
from aiact.adapters.retrieval.bm25 import BM25Retriever
from aiact.adapters.retrieval.dense import DenseRetriever
from aiact.adapters.retrieval.hybrid_rrf import HybridRRFRetriever
from aiact.evaluation.phase1 import RetrieverFactory, budget_recalls, saturated_budgets
from aiact.evaluation.protocol import Candidate, load_phase

FIXTURES = Path(__file__).parents[1] / "fixtures"
PHASE1 = Path(__file__).parents[2] / "config" / "phase1_indexation.yaml"


def words(text: str) -> int:
    return len(text.split())


class FakeEmbedder:
    def __init__(self) -> None:
        self.documents = 0

    def _m(self, texts: list[str]) -> np.ndarray:
        return np.array([[len(t) % 7 + 1.0, t.count("e") + 1.0] for t in texts], dtype=np.float32)

    def embed_matrix(self, texts: list[str]) -> np.ndarray:
        self.documents += 1
        return self._m(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._m(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._m([text])[0].tolist()


@pytest.fixture
def factory() -> RetrieverFactory:
    fakes: dict[str, FakeEmbedder] = {}
    return RetrieverFactory(
        load_corpus(FIXTURES / "mini_units.jsonl"),
        words,
        load_embedder=lambda name, task: fakes.setdefault(name, FakeEmbedder()),
    )


class TestFactory:
    def test_methods(self, factory: RetrieverFactory) -> None:
        bm25 = factory(Candidate("b", {"chunking": "paragraph", "method": "bm25"}))
        dense = factory(Candidate("d", {"chunking": "article", "method": "dense",
                                        "embedding": "bge-m3", "task": "t"}))  # fmt: skip
        hybrid = factory(Candidate("h", {"chunking": "article", "method": "hybrid_rrf",
                                         "embedding": "bge-m3", "task": "t",
                                         "rrf_k": 60}))  # fmt: skip
        assert isinstance(bm25, BM25Retriever)
        assert isinstance(dense, DenseRetriever)
        assert isinstance(hybrid, HybridRRFRetriever)
        assert bm25.retrieve("notation sociale", 1)[0].chunk.units == ("AIA:art5(2)",)

    def test_chunks_and_vectors_are_built_once(self, factory: RetrieverFactory) -> None:
        params = {"chunking": "paragraph", "embedding": "bge-m3", "task": "t"}
        factory(Candidate("d", {**params, "method": "dense"}))
        factory(Candidate("h", {**params, "method": "hybrid_rrf", "rrf_k": 60}))
        assert factory.embedders["bge-m3"].documents == 1

    def test_unknown_method(self, factory: RetrieverFactory) -> None:
        with pytest.raises(ValueError, match="méthode"):
            factory(Candidate("x", {"chunking": "paragraph", "method": "splade"}))


def test_budget_recalls_on_mini_set(factory: RetrieverFactory) -> None:
    from aiact.evaluation.gold import load_gold

    questions = [q for q in load_gold(FIXTURES / "mini_gold.yaml") if q.split == "dev"]
    recalls = budget_recalls(factory, questions, budgets=(5, 1000), chunking="paragraph")
    assert set(recalls) == {"article_recall@5tok", "paragraph_recall@5tok",
                            "article_recall@1000tok", "paragraph_recall@1000tok"}  # fmt: skip
    assert recalls["article_recall@1000tok"] == pytest.approx(1.0)  # tout le mini corpus tient
    assert recalls["article_recall@5tok"] < 1.0


@pytest.mark.skipif(not PHASE1.exists(), reason="protocole pas encore écrit")
class TestPhase1Protocol:
    def test_28_candidates(self) -> None:
        spec = load_phase(PHASE1)
        methods = Counter(c.params["method"] for c in spec.candidates)
        assert methods == {"bm25": 4, "dense": 12, "hybrid_rrf": 12}
        assert len({c.config_hash for c in spec.candidates}) == 28
        assert spec.split == "dev"

    def test_composite_weights(self) -> None:
        w = load_phase(PHASE1).weights
        budget = next(k for k in w if k.startswith("article_recall@")).split("@")[1]
        assert w == {f"article_recall@{budget}": 0.5, f"paragraph_recall@{budget}": 0.25,
                     "article_ndcg@10": 0.25}  # fmt: skip


def test_saturated_budgets() -> None:
    recalls = {"article_recall@2000tok": 0.9, "article_recall@4000tok": 0.96}
    assert saturated_budgets(recalls, (2000, 4000)) == [4000]
