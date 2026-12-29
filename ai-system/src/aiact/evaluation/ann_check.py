"""T-14 : index HNSW de pgvector face à la recherche exacte, sur les questions de dev.

    cd ai-system
    uv run python -m aiact.evaluation.ann_check

Aucun appel payant : vecteurs des passages et des questions lus dans le cache local
(Qwen3-Embedding-0.6B, trio de production de l'ADR-002), base PostgreSQL locale.

- Charge l'index de production dans pgvector s'il est vide.
- Recherche exacte (parcours complet) puis HNSW (index partiel sur l'expression
  `embedding::vector(dim)`, la colonne n'ayant pas de dimension fixe), pour plusieurs
  valeurs de `hnsw.ef_search`.
- Mesures : part des mêmes passages que la recherche exacte à 10, 20 et sur la fenêtre
  envoyée au reranker (19 000 tokens, 200 passages au plus), latence par requête.
- Sur une petite table, PostgreSQL préfère le parcours complet : l'index est forcé
  (`enable_seqscan`, `enable_bitmapscan` et `enable_sort` à off) et le plan est
  vérifié, sinon la mesure est refusée.
- L'index HNSW est supprimé à la fin : la production reste en recherche exacte tant que
  l'utilisateur n'a pas décidé.
"""

import json
import statistics
import sys
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

EF_SEARCH = (40, 100, 200, 400)
TOP = 200  # au plus 200 passages dans la fenêtre du reranker


def overlap(exact: Sequence[str], approx: Sequence[str], k: int) -> float:
    """Part des k premiers passages exacts retrouvés parmi les k premiers approchés."""
    ref = set(exact[:k])
    return len(ref & set(approx[:k])) / len(ref) if ref else 1.0


def summarize(recalls: Sequence[float], latencies_s: Sequence[float]) -> dict[str, float]:
    lat = sorted(1000 * x for x in latencies_s)
    return {
        "recall_mean": float(np.mean(recalls)),
        "recall_min": float(min(recalls)),
        "identical": sum(r == 1.0 for r in recalls),
        "latency_ms_median": float(statistics.median(lat)),
        "latency_ms_p95": float(lat[max(0, int(0.95 * len(lat)) - 1)]),
    }


def hnsw_sql(index_name: str, dim: int) -> str:
    return (
        "CREATE INDEX IF NOT EXISTS chunks_hnsw_t14 ON chunks "
        f"USING hnsw ((embedding::vector({dim})) vector_cosine_ops) "
        f"WHERE index_name = '{index_name}'"
    )


_EXACT = (
    "SELECT chunk_id FROM chunks WHERE index_name = %s ORDER BY embedding <=> %s, chunk_id LIMIT %s"
)


def _hnsw_query(dim: int) -> str:
    return (
        f"SELECT chunk_id FROM chunks WHERE index_name = %s "
        f"ORDER BY embedding::vector({dim}) <=> %s::vector({dim}) LIMIT %s"
    )


def _timed(cur: Any, sql: str, args: tuple) -> tuple[list[str], float]:
    t = time.perf_counter()
    cur.execute(sql, args)
    ids = [r[0] for r in cur.fetchall()]
    return ids, time.perf_counter() - t


def run() -> dict[str, Any]:
    import psycopg
    from pgvector.psycopg import register_vector

    from aiact.adapters.storage.pgvector import PgVectorStore
    from aiact.config import load_config
    from aiact.evaluation import phase2c
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split
    from aiact.evaluation.phase2 import RealFactory, token_window

    config = load_config()
    p2c = phase2c.load_protocol()
    cand = next(c for c in p2c["candidates"] if c["name"] == "cohere-rerank-3.5")
    params = phase2c.candidate_params(p2c, cand)
    factory = RealFactory(config)
    chunks = factory.retrievers.chunks_for(params["chunking"], int(params["chunk_tokens"]))
    embedder = factory.retrievers.load_embedder(params["embedding"], params["task"])
    vectors = embedder.embed_matrix([c.text for c in chunks])  # cache local
    questions = select_split(load_gold(GOLD_V1_PATH), "dev")
    queries = embedder.embed_queries([q.question for q in questions])
    dim = int(vectors.shape[1])
    index_name = f"{params['chunking']}__{params['embedding']}"
    by_id = {c.id: c for c in chunks}
    tokens, max_n = int(params["rerank_tokens"]), int(params["rerank_max"])

    url = config["database"]["url"]
    with psycopg.connect(url, autocommit=True) as conn:
        store = PgVectorStore(conn, index_name)
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM chunks WHERE index_name = %s", (index_name,))
            loaded = cur.fetchone()[0]
        if loaded != len(chunks):
            store.add(chunks, [v for v in vectors])
        # référence : recherche en mémoire de la phase 1 (doit coïncider avec l'exacte)
        mem_top = np.argsort(-(vectors @ queries.T), axis=0, kind="stable")[:TOP].T
        with conn.cursor() as cur:
            cur.execute("DROP INDEX IF EXISTS chunks_hnsw_t14")
            for q in queries[:5]:  # échauffement
                _timed(cur, _EXACT, (index_name, q, TOP))
            exact, exact_lat = [], []
            for q in queries:
                ids, dt = _timed(cur, _EXACT, (index_name, q, TOP))
                exact.append(ids)
                exact_lat.append(dt)
            mem = [[chunks[i].id for i in mem_top[n]] for n in range(len(queries))]
            mem_win = [
                [c.id for c in token_window([by_id[i] for i in m], tokens, max_n)] for m in mem
            ]
            same_as_memory = {
                "same_order_top20": sum(e[:20] == m[:20] for e, m in zip(exact, mem, strict=True)),
                "same_set_top20": sum(
                    set(e[:20]) == set(m[:20]) for e, m in zip(exact, mem, strict=True)
                ),
                "window_overlap_mean": float(
                    np.mean([overlap(m, e, len(m)) for m, e in zip(mem_win, exact, strict=True)])
                ),
            }
            t = time.perf_counter()
            cur.execute(hnsw_sql(index_name, dim))
            build_s = time.perf_counter() - t
            cur.execute("SELECT pg_relation_size('chunks_hnsw_t14')")
            size = cur.fetchone()[0]
            windows = [
                [c.id for c in token_window([by_id[i] for i in ids], tokens, max_n)]
                for ids in exact
            ]
            out: dict[str, Any] = {
                "index_name": index_name,
                "passages": len(chunks),
                "dim": dim,
                "questions": len(questions),
                "exact_vs_memory": same_as_memory,
                "window_passages_median": statistics.median(len(w) for w in windows),
                "hnsw_build_s": build_s,
                "hnsw_size_mb": size / 1e6,
                "exact": summarize([1.0] * len(exact), exact_lat),
                "hnsw": {},
            }
            # petite table : le planificateur préfère le parcours complet ; on force l'index
            # pour mesurer HNSW (en production, il faudrait le même réglage)
            for knob in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
                cur.execute(f"SET {knob} = off")
            cur.execute("EXPLAIN " + _hnsw_query(dim), (index_name, queries[0], TOP))
            out["hnsw_plan_uses_index"] = any("chunks_hnsw_t14" in r[0] for r in cur.fetchall())
            if not out["hnsw_plan_uses_index"]:
                cur.execute("DROP INDEX IF EXISTS chunks_hnsw_t14")
                raise RuntimeError("le plan n'utilise pas l'index HNSW : mesure invalide")
            for ef in EF_SEARCH:
                cur.execute(f"SET hnsw.ef_search = {ef}")
                for q in queries[:5]:
                    _timed(cur, _hnsw_query(dim), (index_name, q, TOP))
                got, lat = [], []
                for q in queries:
                    ids, dt = _timed(cur, _hnsw_query(dim), (index_name, q, TOP))
                    got.append(ids)
                    lat.append(dt)
                res = {}
                for k in (10, 20):
                    res[f"@{k}"] = summarize(
                        [overlap(e, g, k) for e, g in zip(exact, got, strict=True)], lat
                    )
                res["window"] = summarize(
                    [overlap(w, g, len(w)) for w, g in zip(windows, got, strict=True)], lat
                )
                res["returned_median"] = statistics.median(len(g) for g in got)
                out["hnsw"][str(ef)] = res
            cur.execute("RESET hnsw.ef_search")
            for knob in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
                cur.execute(f"RESET {knob}")
            cur.execute("DROP INDEX IF EXISTS chunks_hnsw_t14")
    return out


def main() -> int:
    from aiact.config import AI_SYSTEM_ROOT

    result = run()
    folder = AI_SYSTEM_ROOT / "eval" / "runs" / "t14"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "hnsw_vs_exact.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), "utf-8"
    )
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
