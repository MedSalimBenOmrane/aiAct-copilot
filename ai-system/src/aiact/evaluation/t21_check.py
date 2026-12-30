"""T-21, vérification g : avant de brancher pgvector sur l'agent, l'ordre des passages renvoyé
par l'index `paragraph_header__cohere-embed-v4` doit être identique, sur les 80 questions de
dev, à celui de la matrice mesurée en T-18 (vecteurs du corpus en cache).

`uv run python -m aiact.evaluation.t21_check` ; coût : les vecteurs des 80 questions (Cohere,
quelques dixièmes de centime), sur le registre de T-21.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from aiact.config import AI_SYSTEM_ROOT

RUN_DIR = AI_SYSTEM_ROOT / "eval" / "runs" / "t21"
INDEX = "paragraph_header__cohere-embed-v4"
BUDGET_USD = 1.0


def compare_orders(
    matrix: Mapping[str, Sequence[str]], pg: Mapping[str, Sequence[str]]
) -> dict[str, Any]:
    """Nombre d'ordres identiques et, pour chaque différence, la première position."""
    diffs = []
    for qid, a in matrix.items():
        b = list(pg[qid])
        if list(a) == b:
            continue
        pos = next(
            (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
        )
        diffs.append({"question_id": qid, "position": pos, "matrix": list(a[pos : pos + 2]),
                      "pgvector": b[pos : pos + 2], "same_set": set(a) == set(b)})  # fmt: skip
    return {"n": len(matrix), "identical": len(matrix) - len(diffs), "differences": diffs}


def main() -> int:
    import psycopg

    from aiact.adapters.storage.pgvector import PgVectorStore
    from aiact.config import load_config
    from aiact.evaluation import phase4
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split

    config = load_config()
    run = phase4._StepA(config, phase4.load_protocol())
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    run.ledger = phase4.LockedLedger(RUN_DIR / "cost_ledger.jsonl", limit_usd=BUDGET_USD)
    emb = run._embedder("cohere-embed-v4")
    emb.ledger = run.ledger
    matrix = run.matrix("cohere-embed-v4")
    dev = select_split(load_gold(GOLD_V1_PATH), "dev")
    qvecs = emb.embed_queries([q.question for q in dev])
    by_matrix, by_pg = {}, {}
    with psycopg.connect(config["database"]["url"]) as conn:
        store = PgVectorStore(conn, INDEX)
        rows = conn.execute(
            "SELECT chunk_id, text, n_tokens, units FROM chunks WHERE index_name = %s", (INDEX,)
        ).fetchall()
        db = {r[0]: (r[1], r[2], tuple(r[3])) for r in rows}
        same_chunks = db == {c.id: (c.text, c.n_tokens, tuple(c.units)) for c in run.chunks}
        for q, v in zip(dev, qvecs, strict=True):
            by_matrix[q.id] = phase4.dense_rank(matrix, v, run.ids, phase4.DEPTH)
            by_pg[q.id] = [s.chunk.id for s in store.search(v.tolist(), phase4.DEPTH)]
    result = compare_orders(by_matrix, by_pg) | {
        "depth": phase4.DEPTH, "index": INDEX, "same_chunks": same_chunks,
        "cost_usd_total_t21": run.ledger.total(),
    }  # fmt: skip
    (RUN_DIR / "pgvector_check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "differences"}, ensure_ascii=False))
    for d in result["differences"][:10]:
        print(json.dumps(d, ensure_ascii=False))
    return 0 if result["identical"] == result["n"] and same_chunks else 1


if __name__ == "__main__":
    raise SystemExit(main())
