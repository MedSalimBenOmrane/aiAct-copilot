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


# ------------------------------------------------------------------ G2 (critère du 2026-12-30)
# Écrit APRÈS avoir vu les 2 inversions de G1 (g004, g055 : égalités à 1e-8, hors fenêtre).
# Ce qui compte : les passages envoyés au reranker. Route simple : la fenêtre ; route par
# règlement : les fenêtres par règlement, avec les requêtes de l'analyse de la mesure Priority.
TIE = 1e-6
WINDOW_TOKENS, WINDOW_MAX, RRF_K, FUSION_DEPTH = 19000, 200, 60, 400


def simple_window(order: Sequence[str], cmap: Mapping[str, Any], *, tokens: int = WINDOW_TOKENS,
                  max_n: int = WINDOW_MAX) -> list[str]:  # fmt: skip
    from aiact.domain.retrieval_ops import fill

    return fill(list(order), cmap, tokens, max_n)


def cross_windows(base: Sequence[str], extra: Sequence[Sequence[str]], acts: Sequence[str],
                  cmap: Mapping[str, Any], *, tokens: int = WINDOW_TOKENS,
                  max_n: int = WINDOW_MAX) -> dict[str, list[str]]:  # fmt: skip
    """Comme l'agent (route par règlement) : fusion RRF, puis une fenêtre par règlement."""
    from aiact.domain.retrieval_ops import rrf_fuse

    fused = rrf_fuse([list(base), *map(list, extra)], rrf_k=RRF_K, depth=FUSION_DEPTH)
    return {act: simple_window([i for i in fused if cmap[i].source == act], cmap,
                               tokens=tokens, max_n=max_n) for act in acts}  # fmt: skip


def _ties_only(a: Sequence[str], b: Sequence[str], score: Any) -> bool:
    return all(x == y or abs(score(x) - score(y)) < TIE for x, y in zip(a, b, strict=False))


def g2_compare(windows: Mapping[Any, tuple[list[str], list[str]]],
               lists: Mapping[str, Mapping[str, tuple[list[str], list[str]]]],
               score: Any) -> dict[str, Any]:  # fmt: skip
    """`windows[(qid, route)] = (matrice, pgvector)` ; `lists[qid][nom] = (matrice, pgvector)`
    (classements denses qui alimentent ces fenêtres) ; `score(qid, nom, id)` : score dense."""
    out: dict[str, Any] = {"n": len(windows), "identical": 0, "reordered_ties": [],
                           "reordered_not_tie": [], "set_changed": []}  # fmt: skip
    for key, (a, b) in windows.items():
        if a == b:
            out["identical"] += 1
        elif set(a) != set(b):
            out["set_changed"].append(key)
        else:
            qid = key[0]
            ties = all(
                _ties_only(lm, lp, lambda cid, n=name, q=qid: score(q, n, cid))
                for name, (lm, lp) in lists[qid].items()
            )
            out["reordered_ties" if ties else "reordered_not_tie"].append(key)
    return out


def decide_g2(result: Mapping[str, Any]) -> str:
    """pgvector si tout est identique, ou réordonné seulement entre égalités ; sinon secours."""
    return "fallback" if result["set_changed"] or result["reordered_not_tie"] else "pgvector"


def main_g2() -> int:
    """Vérification G2 complète, à relancer à chaque changement de corpus."""
    import numpy as np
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
    pos = {cid: k for k, cid in enumerate(run.ids)}
    dev = select_split(load_gold(GOLD_V1_PATH), "dev")
    prio = {
        r["question_id"]: r
        for r in json.loads(
            (RUN_DIR.parent / "t18" / "dev_priority_answers.json").read_text(encoding="utf-8")
        )
    }
    vec: dict[tuple[str, str], Any] = {}
    for q in dev:
        vec[(q.id, "base")] = emb.embed_queries([q.question])[0]
        r = prio[q.id]
        if r["route"] == "cross":
            for k, v in enumerate(emb.embed_queries(list(r["queries"]))):  # en cache
                vec[(q.id, f"query{k}")] = v
    windows: dict[Any, tuple[list[str], list[str]]] = {}
    lists: dict[str, dict[str, tuple[list[str], list[str]]]] = {}
    with psycopg.connect(config["database"]["url"]) as conn:
        store = PgVectorStore(conn, INDEX)
        for (qid, name), v in vec.items():
            lm = phase4.dense_rank(matrix, v, run.ids, phase4.DEPTH)
            lp = [s.chunk.id for s in store.search(v.tolist(), phase4.DEPTH)]
            lists.setdefault(qid, {})[name] = (lm, lp)
    cmap = run.cmap
    for q in dev:
        lm, lp = lists[q.id]["base"]
        windows[(q.id, "simple")] = (simple_window(lm, cmap), simple_window(lp, cmap))
        r = prio[q.id]
        if r["route"] == "cross":
            names = sorted(n for n in lists[q.id] if n != "base")
            wm = cross_windows(lm, [lists[q.id][n][0] for n in names], r["acts"], cmap)
            wp = cross_windows(lp, [lists[q.id][n][1] for n in names], r["acts"], cmap)
            for act in r["acts"]:
                windows[(q.id, f"cross:{act}")] = (wm[act], wp[act])

    def score(qid: str, name: str, cid: str) -> float:
        v = vec[(qid, name)]
        return float(matrix[pos[cid]] @ (v / (np.linalg.norm(v) or 1.0)))

    result = g2_compare(windows, lists, score)
    result |= {"decision": decide_g2(result), "criterion_date": "2026-12-30",
               "criterion_changed_after_seeing": "2 inversions de G1 (g004, g055)",
               "cross_questions": sorted({k[0] for k in windows if k[1].startswith("cross")}),
               "cost_usd_total_t21": run.ledger.total()}  # fmt: skip
    keys = ("reordered_ties", "reordered_not_tie", "set_changed")
    serial = {k: ([list(x) for x in v] if k in keys else v) for k, v in result.items()}
    (RUN_DIR / "pgvector_check_g2.json").write_text(
        json.dumps(serial, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(serial, ensure_ascii=False))
    return 0 if result["decision"] == "pgvector" else 1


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
    import sys

    raise SystemExit(main_g2() if "--g2" in sys.argv else main())
