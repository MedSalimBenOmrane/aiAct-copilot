"""Stockage des passages et de leurs vecteurs dans PostgreSQL + pgvector.

Seul l'index retenu à la fin de la phase 1 est chargé ici (les combinaisons
candidates sont évaluées sur des vecteurs mis en cache). Une seule
implémentation est prévue : pas de port.

Choix de conception :
- Une table `chunks`, partitionnée logiquement par `index_name` (ex.
  "legal_unit__bge-m3") : plusieurs index peuvent coexister sans migration.
- La colonne `embedding` est de type `vector` sans dimension fixe, car la
  dimension dépend du modèle d'embedding retenu.
- Recherche exacte (pas d'index ANN) : 1 753 passages, environ 5 ms par requête ;
  un index HNSW ne ferait gagner que 3 ms et amputerait la fenêtre du reranker avec
  les réglages par défaut (T-14, `eval/reports/t14_hnsw_report.md`).
- Mêmes résultats que la recherche en mémoire de la phase 1 sur le jeu du test ; sur
  le corpus réel, des quasi-égalités de score changent parfois l'ordre (99,8 % de la
  fenêtre du reranker identique, voir T-14).
- Score renvoyé = similarité cosinus (1 - distance), plus haut = plus pertinent.
"""

import json
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from aiact.domain.models import Chunk, ScoredChunk

_SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    index_name TEXT        NOT NULL,
    chunk_id   TEXT        NOT NULL,
    text       TEXT        NOT NULL,
    source     TEXT        NOT NULL,
    n_tokens   INTEGER     NOT NULL,
    units      TEXT[]      NOT NULL DEFAULT '{}',
    metadata   JSONB       NOT NULL DEFAULT '{}'::jsonb,
    embedding  vector      NOT NULL,
    PRIMARY KEY (index_name, chunk_id)
);
"""


class PgVectorStore:
    """Passages et vecteurs d'un index nommé, dans PostgreSQL + pgvector."""

    def __init__(self, conn: psycopg.Connection, index_name: str) -> None:
        """
        Args:
            conn: Connexion psycopg ouverte (autocommit recommandé).
            index_name: Nom de l'index (combinaison découpage × embedding retenue).
        """
        self._conn = conn
        self._index_name = index_name
        self.ensure_schema()
        register_vector(conn)

    def ensure_schema(self) -> None:
        """Crée l'extension et la table si besoin (idempotent)."""
        with self._conn.cursor() as cur:
            cur.execute(_SCHEMA_SQL)
        self._conn.commit()

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Insère (ou remplace) des passages et leurs vecteurs.

        Raises:
            ValueError: Si `chunks` et `vectors` n'ont pas la même longueur, ou
                si les vecteurs n'ont pas tous la même dimension.
        """
        if len(chunks) != len(vectors):
            raise ValueError("chunks et vectors doivent avoir la même longueur")
        if not chunks:
            return
        if len({len(v) for v in vectors}) != 1:
            raise ValueError("tous les vecteurs d'un index doivent avoir la même dimension")
        rows = [
            (
                self._index_name,
                c.id,
                c.text,
                c.source,
                c.n_tokens,
                list(c.units),
                json.dumps(c.metadata, ensure_ascii=False),
                np.asarray(v, dtype=np.float32),
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks
                    (index_name, chunk_id, text, source, n_tokens, units, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (index_name, chunk_id) DO UPDATE SET
                    text = EXCLUDED.text, source = EXCLUDED.source,
                    n_tokens = EXCLUDED.n_tokens, units = EXCLUDED.units,
                    metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding
                """,
                rows,
            )
        self._conn.commit()

    def search(self, query_vector: list[float], k: int) -> list[ScoredChunk]:
        """Les k passages les plus proches (cosinus, recherche exacte), ordre stable."""
        if k <= 0:
            return []
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, text, source, n_tokens, units, metadata,
                       1 - (embedding <=> %s) AS score
                FROM chunks
                WHERE index_name = %s
                ORDER BY embedding <=> %s, chunk_id
                LIMIT %s
                """,
                (
                    np.asarray(query_vector, dtype=np.float32),
                    self._index_name,
                    np.asarray(query_vector, dtype=np.float32),
                    k,
                ),
            )
            rows = cur.fetchall()
        return [
            ScoredChunk(
                chunk=Chunk(
                    id=chunk_id,
                    text=text,
                    source=source,
                    n_tokens=n_tokens,
                    units=tuple(units),
                    metadata=_as_dict(metadata),
                ),
                score=float(score),
            )
            for chunk_id, text, source, n_tokens, units, metadata, score in rows
        ]

    def count(self) -> int:
        """Nombre de passages de l'index."""
        with self._conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM chunks WHERE index_name = %s", (self._index_name,))
            (n,) = cur.fetchone()  # type: ignore[misc]
        return int(n)

    def drop_index(self) -> None:
        """Supprime tous les passages de l'index (les autres index sont intacts)."""
        with self._conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE index_name = %s", (self._index_name,))
        self._conn.commit()


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return json.loads(value) if value else {}


def make_pool(database_url: str, *, min_size: int = 1, max_size: int = 8) -> Any:
    """Pool de connexions (T-21) : chaque recherche emprunte une connexion, plusieurs
    générations et recherches peuvent tourner en même temps."""
    from psycopg_pool import ConnectionPool

    return ConnectionPool(
        database_url,
        min_size=min_size,
        max_size=max_size,
        configure=register_vector,
        kwargs={"autocommit": True},
        open=True,
    )


class PooledVectorSearch:
    """Recherche exacte dans un index, sur un pool de connexions (même requête et même ordre
    que `PgVectorStore.search`)."""

    def __init__(self, pool: Any, index_name: str) -> None:
        self._pool = pool
        self._index_name = index_name

    def search_ids(self, query_vector: list[float], k: int) -> list[str]:
        if k <= 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id FROM chunks WHERE index_name = %s
                ORDER BY embedding <=> %s, chunk_id LIMIT %s
                """,
                (self._index_name, q, k),
            ).fetchall()
        return [r[0] for r in rows]

    def load_chunks(self) -> list[Chunk]:
        """Tous les passages de l'index (texte, tokens, unités, métadonnées), triés par id."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, text, source, n_tokens, units, metadata FROM chunks
                WHERE index_name = %s ORDER BY chunk_id
                """,
                (self._index_name,),
            ).fetchall()
        return [
            Chunk(id=i, text=t, source=s, n_tokens=n, units=tuple(u), metadata=_as_dict(m))
            for i, t, s, n, u, m in rows
        ]

    def count(self) -> int:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT count(*) FROM chunks WHERE index_name = %s", (self._index_name,)
            ).fetchone()
        return int(row[0])


def connect(database_url: str) -> psycopg.Connection:
    """Ouvre une connexion psycopg vers `database_url`."""
    return psycopg.connect(database_url)
