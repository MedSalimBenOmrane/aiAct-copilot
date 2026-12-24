"""BM25, dense et hybride RRF (repris du dépôt de référence, adaptés au corpus juridique)."""

import numpy as np
import pytest

from aiact.adapters.retrieval.bm25 import BM25Retriever
from aiact.adapters.retrieval.dense import DenseRetriever
from aiact.adapters.retrieval.hybrid_rrf import HybridRRFRetriever
from aiact.domain.models import Chunk, ScoredChunk

TEXTS = {
    "c1": "Les techniques subliminales de manipulation sont interdites.",
    "c2": "Le registre des activités de traitement est tenu par écrit.",
    "c3": "Les systèmes de recrutement sont à haut risque.",
    "c4": "Le délégué à la protection des données est désigné.",
}


@pytest.fixture
def chunks() -> list[Chunk]:
    return [Chunk(id=i, text=t, source="AIA", n_tokens=len(t.split())) for i, t in TEXTS.items()]


class TestBM25:
    def test_exact_lexical_query(self, chunks: list[Chunk]) -> None:
        results = BM25Retriever(chunks).retrieve("techniques subliminales interdites", k=2)
        assert results[0].chunk.id == "c1" and len(results) == 2

    def test_no_overlap_scores_zero(self, chunks: list[Chunk]) -> None:
        assert all(r.score == 0.0 for r in BM25Retriever(chunks).retrieve("zzzz", k=4))

    def test_case_and_accents_kept_as_words(self, chunks: list[Chunk]) -> None:
        assert BM25Retriever(chunks).retrieve("DÉLÉGUÉ", k=1)[0].chunk.id == "c4"

    def test_empty_corpus(self) -> None:
        assert BM25Retriever([]).retrieve("x", k=3) == []


class FakeEmbedder:
    """Vecteurs one-hot par mot-clé : la requête « manipulation » vise c1, etc."""

    KEYS = ("subliminales", "registre", "recrutement", "délégué")

    def _vec(self, text: str) -> list[float]:
        v = [1.0 if k in text.casefold() else 0.0 for k in self.KEYS] + [0.1]
        return v

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class TestDense:
    def test_cosine_ranking(self, chunks: list[Chunk]) -> None:
        emb = FakeEmbedder()
        vectors = np.array(emb.embed([c.text for c in chunks]), dtype=np.float32)
        results = DenseRetriever(emb, chunks, vectors).retrieve("un outil de recrutement", k=3)
        assert results[0].chunk.id == "c3" and len(results) == 3
        assert results[0].score == pytest.approx(1.0)

    def test_shape_mismatch(self, chunks: list[Chunk]) -> None:
        with pytest.raises(ValueError):
            DenseRetriever(FakeEmbedder(), chunks, np.zeros((2, 5), dtype=np.float32))


class Fixed:
    def __init__(self, ids: list[str]) -> None:
        self.ids = ids

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return [
            ScoredChunk(Chunk(id=i, text=i, source="AIA", n_tokens=1), 1.0) for i in self.ids[:k]
        ]


class TestHybridRRF:
    def test_fusion_formula(self) -> None:
        hybrid = HybridRRFRetriever(Fixed(["a", "b", "c"]), Fixed(["b", "c", "d"]), rrf_k=60)
        results = hybrid.retrieve("q", k=4)
        assert [r.chunk.id for r in results] == ["b", "c", "a", "d"]
        assert results[0].score == pytest.approx(1 / 62 + 1 / 61)
        assert results[2].score == pytest.approx(1 / 61)

    def test_ties_are_broken_by_id(self) -> None:
        results = HybridRRFRetriever(Fixed(["x"]), Fixed(["a"]), rrf_k=60).retrieve("q", k=2)
        assert [r.chunk.id for r in results] == ["a", "x"]


class TestFrenchAnalysis:
    def test_lowercase_elisions_stopwords_stemming(self) -> None:
        from aiact.adapters.retrieval.bm25 import analyze

        assert analyze("L'Intelligence artificielle d'un système qu'il utilise") == [
            "intelligent", "artificiel", "system", "utilis",
        ]  # fmt: skip

    def test_inflections_meet(self) -> None:
        from aiact.adapters.retrieval.bm25 import analyze

        assert analyze("interdites") == analyze("interdite")
        assert analyze("systèmes") == analyze("système")
        assert analyze("données") == analyze("donnée")


class TestLuceneIdf:
    def test_idf_is_positive_and_decreasing(self) -> None:
        from aiact.adapters.retrieval.bm25 import idf

        values = [idf(n, 10) for n in range(1, 11)]
        assert all(v > 0 for v in values)
        assert values == sorted(values, reverse=True)

    def test_exact_passage_text_is_found_first(self, chunks: list[Chunk]) -> None:
        retriever = BM25Retriever(chunks)
        for c in chunks:
            assert retriever.retrieve(c.text, k=1)[0].chunk.id == c.id

    def test_frequent_word_cannot_outweigh_rare_one(self) -> None:
        docs = [Chunk(id=f"d{i}", text="données " + ("registre" if i == 0 else "autre"),
                      source="RGPD", n_tokens=2) for i in range(5)]  # fmt: skip
        top = BM25Retriever(docs).retrieve("données registre", k=1)[0]
        assert top.chunk.id == "d0"


class Recording(Fixed):
    def __init__(self, ids: list[str]) -> None:
        super().__init__(ids)
        self.asked: list[int] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.asked.append(k)
        return super().retrieve(query, k)


def test_rrf_depth_before_fusion() -> None:
    dense, sparse = Recording(["a", "b"]), Recording(["c"])
    HybridRRFRetriever(dense, sparse, rrf_k=60, depth=100).retrieve("q", k=10)
    assert dense.asked == [100] and sparse.asked == [100]
