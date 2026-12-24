"""Embedder sentence-transformers : format d'instruction de chaque modèle, cache des vecteurs."""

from pathlib import Path

import numpy as np
import pytest

from aiact.adapters.embedding.sentence_transformer import (
    EMBEDDING_MODELS,
    SentenceTransformerEmbedder,
    format_query,
)
from aiact.cache import VectorCache

TASK = "Given a question about EU law, retrieve the provisions that answer it"


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts, batch_size, normalize_embeddings, convert_to_numpy, **_):
        self.calls.append(list(texts))
        out = np.array([[len(t), 1.0] + [0.0] * 1022 for t in texts], dtype=np.float64)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class TestFormats:
    def test_pinned_revisions(self) -> None:
        assert EMBEDDING_MODELS["bge-m3"].revision.startswith("5617a9f61b02")
        assert EMBEDDING_MODELS["e5-large-instruct"].revision.startswith("274baa43b0e1")
        assert EMBEDDING_MODELS["qwen3-0.6b"].revision.startswith("97b0c614be4d")
        assert {m.dim for m in EMBEDDING_MODELS.values()} == {1024}

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("bge-m3", "Q ?"),
            ("e5-large-instruct", f"Instruct: {TASK}\nQuery: Q ?"),
            ("qwen3-0.6b", f"Instruct: {TASK}\nQuery:Q ?"),
        ],
    )
    def test_query_format(self, name: str, expected: str) -> None:
        assert format_query(EMBEDDING_MODELS[name], "Q ?", TASK) == expected

    def test_documents_have_no_instruction(self) -> None:
        model = FakeModel()
        emb = SentenceTransformerEmbedder(EMBEDDING_MODELS["qwen3-0.6b"], model, task=TASK)
        emb.embed(["doc un"])
        emb.embed_query("Q ?")
        assert model.calls == [["doc un"], [f"Instruct: {TASK}\nQuery:Q ?"]]


class TestCache:
    def test_documents_are_encoded_once(self, tmp_path: Path) -> None:
        model = FakeModel()
        cache = VectorCache(tmp_path, "vectors")
        spec = EMBEDDING_MODELS["bge-m3"]
        a = SentenceTransformerEmbedder(spec, model, task=TASK, cache=cache).embed_matrix(
            ["x", "yy"]
        )
        b = SentenceTransformerEmbedder(spec, FakeModel(), task=TASK, cache=cache).embed_matrix(
            ["x", "yy"]
        )
        assert len(model.calls) == 1 and a.dtype == np.float32
        np.testing.assert_array_equal(a, b)
        assert np.allclose(np.linalg.norm(a, axis=1), 1.0)

    def test_queries_are_cached_with_their_instruction(self, tmp_path: Path) -> None:
        cache = VectorCache(tmp_path, "vectors")
        spec = EMBEDDING_MODELS["e5-large-instruct"]
        m1, m2 = FakeModel(), FakeModel()
        SentenceTransformerEmbedder(spec, m1, task=TASK, cache=cache).embed_queries(["Q"])
        SentenceTransformerEmbedder(spec, m2, task="autre tâche", cache=cache).embed_queries(["Q"])
        assert len(m1.calls) == 1 and len(m2.calls) == 1  # la tâche fait partie de la clé
