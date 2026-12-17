"""Tests d'intégration du stockage pgvector (vraie base PostgreSQL, aucun mock).

Prérequis : `docker compose up -d` dans ai-system/ (ou le service Postgres de la CI).
Sans base joignable, ces tests sont ignorés en local, mais ils échouent en CI
(variable AIACT_REQUIRE_DB=1) pour ne jamais passer en silence.
"""

import os
import uuid
from collections.abc import Iterator

import numpy as np
import psycopg
import pytest

from aiact.adapters.storage.pgvector import PgVectorStore, connect
from aiact.config import DEFAULT_CONFIG_PATH, database_url, load_config
from aiact.domain.models import Chunk

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def conn() -> Iterator[psycopg.Connection]:
    url = database_url(load_config(DEFAULT_CONFIG_PATH))
    try:
        connection = connect(url)
    except psycopg.OperationalError as exc:
        if os.environ.get("AIACT_REQUIRE_DB") == "1":
            raise
        pytest.skip(f"PostgreSQL injoignable ({exc.__class__.__name__}) : docker compose up -d")
    yield connection
    connection.close()


@pytest.fixture
def store(conn: psycopg.Connection) -> Iterator[PgVectorStore]:
    s = PgVectorStore(conn, index_name=f"test_{uuid.uuid4().hex[:8]}")
    yield s
    s.drop_index()


def _chunk(i: int, units: tuple[str, ...]) -> Chunk:
    return Chunk(
        id=f"c{i}",
        text=f"passage {i}",
        source="AIA",
        n_tokens=3,
        units=units,
        metadata={"heading": f"Article {i}"},
    )


VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.7, 0.7, 0.0]]
CHUNKS = [_chunk(0, ("AIA:art5(1)",)), _chunk(1, ("AIA:art6(1)", "AIA:art6(2)")), _chunk(2, ())]


class TestPgVectorStore:
    def test_round_trip_preserves_chunk_fields(self, store: PgVectorStore) -> None:
        store.add(CHUNKS, VECTORS)
        result = store.search([0.0, 1.0, 0.0], k=1)[0]
        assert result.chunk == CHUNKS[1]
        assert result.score == pytest.approx(1.0)

    def test_scores_are_cosine_similarity_sorted_descending(self, store: PgVectorStore) -> None:
        store.add(CHUNKS, VECTORS)
        results = store.search([1.0, 0.0, 0.0], k=3)
        assert [r.chunk.id for r in results] == ["c0", "c2", "c1"]
        assert [r.score for r in results] == pytest.approx([1.0, 0.7071, 0.0], abs=1e-3)

    def test_matches_exact_in_memory_cosine_search(self, store: PgVectorStore) -> None:
        """Garantie promise : pgvector renvoie le même top-k que la recherche
        exacte en mémoire utilisée pendant la phase 1."""
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(50, 16)).astype(np.float32)
        chunks = [_chunk(i, ()) for i in range(50)]
        store.add(chunks, vectors.tolist())
        query = rng.normal(size=16).astype(np.float32)

        normed = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        sims = normed @ (query / np.linalg.norm(query))
        expected = [f"c{i}" for i in np.argsort(-sims)[:10]]

        assert [r.chunk.id for r in store.search(query.tolist(), k=10)] == expected

    def test_upsert_replaces_and_count(self, store: PgVectorStore) -> None:
        store.add(CHUNKS, VECTORS)
        store.add([CHUNKS[0]], [[0.0, 0.0, 1.0]])
        assert store.count() == 3
        assert store.search([0.0, 0.0, 1.0], k=1)[0].chunk.id == "c0"

    def test_indexes_are_isolated(self, conn: psycopg.Connection, store: PgVectorStore) -> None:
        store.add(CHUNKS, VECTORS)
        other = PgVectorStore(conn, index_name=f"other_{uuid.uuid4().hex[:8]}")
        try:
            assert other.count() == 0
            assert other.search([1.0, 0.0, 0.0], k=5) == []
        finally:
            other.drop_index()

    def test_length_mismatch_raises(self, store: PgVectorStore) -> None:
        with pytest.raises(ValueError):
            store.add(CHUNKS, VECTORS[:2])

    def test_mixed_dimensions_raise(self, store: PgVectorStore) -> None:
        with pytest.raises(ValueError):
            store.add(CHUNKS[:2], [[1.0, 0.0], [1.0, 0.0, 0.0]])

    def test_k_zero_returns_empty(self, store: PgVectorStore) -> None:
        store.add(CHUNKS, VECTORS)
        assert store.search([1.0, 0.0, 0.0], k=0) == []
