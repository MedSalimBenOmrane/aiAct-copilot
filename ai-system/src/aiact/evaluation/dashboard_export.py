"""Export des résultats utiles à la présentation (T-27) vers `dashboard/data/`.

    cd ai-system
    uv run python -m aiact.evaluation.dashboard_export

Lit uniquement des fichiers locaux déjà produits par les phases (décisions, résultats,
registres de coûts, protocoles, jeu de test, caches) : aucun appel à AWS, aucun modèle
chargé, aucune base. Aucun chiffre n'est recopié à la main.

Rien des 40 questions de test n'est exporté : seules leur nombre total et la taille des
deux parties apparaissent ; l'explorateur ne contient que des questions de dev.
"""

import ast
import gzip
import json
import re
import statistics
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from aiact.config import AI_SYSTEM_ROOT

DATA_DIR = AI_SYSTEM_ROOT / "dashboard" / "data"
RUNS = AI_SYSTEM_ROOT / "eval" / "runs"
CONFIG = AI_SYSTEM_ROOT / "config"
PORT_DIRS = {
    "chunking": "Chunker",
    "embedding": "Embedder",
    "retrieval": "Retriever",
    "reranking": "Reranker",
    "llm": "LLM",
}
NAMES = {  # noms lisibles (affichage seulement)
    "bm25": "BM25",
    "dense": "dense",
    "hybrid": "hybride (RRF)",
    "hybrid_rrf": "hybride (RRF)",
    "qwen3-0.6b": "Qwen3-Embedding-0.6B",
    "e5-large-instruct": "multilingual-e5-large-instruct",
    "bge-m3": "BGE-M3",
    "none": "aucun",
    "qwen3-reranker-0.6b": "Qwen3-Reranker-0.6B",
    "bge-reranker-v2-m3": "BGE-Reranker-v2-m3",
    "mmarco-minilm": "mMARCO MiniLM",
    "cohere-rerank-3.5": "Cohere Rerank 3.5",
    "amazon-rerank-1.0": "Amazon Rerank 1.0",
    "gemma-4-31b": "Gemma 4 31B",
    "nova-2-lite": "Nova 2 Lite",
    "ministral-3-14b": "Ministral 3 14B",
    "A_libre": "A (libre)",
    "B_strict": "B (strict)",
}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def _yaml(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))


def label(name: str) -> str:
    return NAMES.get(name, name)


def pair_label(pair: str) -> str:
    """« gemma-4-31b / A_libre » → « Gemma 4 31B · prompt A (libre) »."""
    model, prompt = (x.strip() for x in pair.split("/"))
    return f"{label(model)} · prompt {label(prompt)}"


# --- Phases 1 et 2 -----------------------------------------------------------------------


def _comparison_rows(decision: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, cand in decision["candidates"].items():
        comp = decision["comparisons"][name]
        p = cand["params"]
        rows.append(
            {
                "id": name,
                "chunking": p["chunking"],
                "embedding": p.get("embedding", "—"),
                "method": p["method"],
                "reranker": p.get("reranker"),
                "composite": comp["mean"]["mean"],
                "low": comp["mean"]["low"],
                "high": comp["mean"]["high"],
                "diff_vs_best": comp["diff_vs_best"]["mean"],
                "diff_low": comp["diff_vs_best"]["low"],
                "diff_high": comp["diff_vs_best"]["high"],
                "p_holm": comp["p_holm"],
                "significant": comp["significant"],
                "article_recall_4000": cand["means"]["article_recall@4000tok"],
                "latency_s_mean": cand["latency_s"],
            }
        )
    return sorted(rows, key=lambda r: -r["composite"])


def export_phase1() -> dict[str, Any]:
    d1 = _json(RUNS / "phase1_indexation" / "decision.json")
    d2 = _json(RUNS / "phase2_reranking" / "decision.json")
    finalists = sorted(
        {
            f"{c['params']['chunking']}__{c['params']['embedding']}__{c['params']['method']}"
            for c in d2["candidates"].values()
        }
    )
    w2 = d2["candidates"][d2["winner"]]["params"]
    final = f"{w2['chunking']}__{w2['embedding']}__{w2['method']}"
    proto = _yaml("phase1_indexation.yaml")
    rows = _comparison_rows(d1)
    rank = {r["id"]: i + 1 for i, r in enumerate(rows)}
    return {
        "n": len(d1["candidates"]),
        "rows": rows,
        "ranks": {f: rank[f] for f in finalists},
        "added": sorted(set(finalists) - {d1["best"], d1["winner"]}),
        "max_finalists": proto["decision"]["max_finalists"],
        "tiebreak": proto["decision"]["tiebreak"],
        "best": d1["best"],
        "rule_winner": d1["winner"],
        "finalists": finalists,
        "final": final,
        "weights": proto["composite"]["weights"],
        "guardrails": proto["guardrails"],
        "alpha": proto["decision"]["alpha"],
    }


def export_phase2() -> dict[str, Any]:
    """5 rerankers et « aucun » sur le trio de production : phase 2c (aucun, Qwen3,
    Cohere, Amazon) et phase 2 pour les deux autres rerankers locaux."""
    d2c = _json(RUNS / "phase2c" / "decide.json")
    d2 = _json(RUNS / "phase2_reranking" / "decision.json")
    calib = yaml.safe_load((CONFIG / "default.yaml").read_text("utf-8"))["cloud"][
        "cost_calibration"
    ]
    p2c = _yaml("phase2c_cloud.yaml")
    trio = (p2c["trio"]["chunking"], p2c["trio"]["embedding"]) if "trio" in p2c else None
    rows = []
    for name, t in d2c["table"].items():
        est = float(t["cost_usd_per_1000_questions"])
        rows.append(
            {
                "id": name,
                "name": label(name),
                "where": "cloud (Bedrock, Francfort)"
                if name in calib
                else ("—" if name == "none" else "local (GPU)"),
                "composite": t["composite"],
                "low": t["low"],
                "high": t["high"],
                "article_recall_4000": t["article_recall@4000tok"],
                "latency_median_s": t["latency_median_s"],
                "latency_p95_s": t["latency_p95_s"],
                "cost_per_1000_usd": est * float(calib.get(name, 1.0)),
                "source": "phase 2c",
            }
        )
    checkpoint = _jsonl(RUNS / "phase2_reranking" / "checkpoint.jsonl")
    ref_trio = next(
        c["params"] for n, c in d2["candidates"].items() if n == d2["winner"]
    )  # trio de production, reranker Qwen3 (meilleur de la phase 2)
    for name, cand in d2["candidates"].items():
        p = cand["params"]
        same_trio = (p["chunking"], p["embedding"]) == (ref_trio["chunking"], ref_trio["embedding"])
        if not same_trio or p["reranker"] in d2c["table"]:
            continue
        comp = d2["comparisons"][name]
        lat = [r["latency"] for r in checkpoint if r["candidate"] == name]
        rows.append(
            {
                "id": p["reranker"],
                "name": label(p["reranker"]),
                "where": "local (GPU)",
                "composite": comp["mean"]["mean"],
                "low": comp["mean"]["low"],
                "high": comp["mean"]["high"],
                "article_recall_4000": cand["means"]["article_recall@4000tok"],
                "latency_median_s": statistics.median(lat),
                "latency_p95_s": sorted(lat)[max(0, int(0.95 * len(lat)) - 1)],
                "cost_per_1000_usd": 0.0,
                "source": "phase 2",
                "vs_qwen3_significant": comp["significant"],
                "vs_qwen3_p_holm": comp["p_holm"],
            }
        )
    winner = d2c["winner"]
    return {
        "trio": trio or (ref_trio["chunking"], ref_trio["embedding"]),
        "rows": sorted(rows, key=lambda r: -r["composite"]),
        "winner": winner,
        "excluded": d2c["excluded"],
        "vs_none": d2c["tests"],
        "vs_reference": d2c["vs_reference"],
        "reference": "qwen3-reranker-0.6b",
        "n_questions": d2c["n_questions"],
        "window": p2c.get("window"),
        "rule_phase2": {
            k: _yaml("phase2_reranking.yaml")["decision"][k]
            for k in ("max_finalists", "tiebreak", "tiebreak_tolerance")
        },
        "rule_phase2c": p2c["rule"],
    }


# --- Phase 3 ------------------------------------------------------------------------------


def judge_v1_coverage(results: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Réponses notées par le juge v1 ; les autres : refus complets non jugés, erreurs."""
    judged = [r for r in results if r.get("judge")]
    rest = [r for r in results if not r.get("judge")]
    return {
        "answers": len(results),
        "judged": len(judged),
        "full_refusals": sum(r["metrics"]["refusal"] == "full" for r in rest),
        "judge_errors": sum(bool(r.get("judge_error")) for r in rest),
    }


def export_phase3() -> dict[str, Any]:
    d = _json(RUNS / "phase3" / "decision_fallback.json")
    k2 = _json(RUNS / "phase3" / "judge_v2" / "kappa2.json")
    proto = _yaml("phase3_generation.yaml")
    fb = _yaml("phase3_fallback.yaml")
    comps = d["decision"]["comparisons"]
    rows = []
    for pair, m in d["table"].items():
        model, prompt = (x.strip() for x in pair.split("/"))
        c = comps.get(pair)
        rows.append(
            {
                "id": pair,
                "name": pair_label(pair),
                "model": label(model),
                "prompt": label(prompt),
                "score": m["score"],
                "low": m["score_ci"][0],
                "high": m["score_ci"][1],
                "diff_vs_best": c["diff_vs_best"][0] if c else None,
                "diff_low": c["diff_vs_best"][1] if c else None,
                "diff_high": c["diff_vs_best"][2] if c else None,
                "p_holm": c["p_holm"] if c else None,
                "significant": c["significant"] if c else None,
                "violations": d["violations"][pair],
                "flags": d["flags"][pair],
                **{
                    k: m[k]
                    for k in (
                        "citation_f1",
                        "citation_precision",
                        "citations_valid",
                        "correct_refusal",
                        "false_refusal",
                        "partial_refusal",
                        "macro_f1",
                        "macro_f1_ci",
                        "truncated",
                        "unrequested_classification",
                        "latency_median",
                        "latency_p95",
                        "cost_per_1000",
                        "by_type",
                    )
                },
            }
        )
    ind = d["judge_v1_indicative"]
    return {
        "rows": sorted(rows, key=lambda r: -r["score"]),
        "winner": d["decision"]["winner"],
        "tied": d["decision"]["tied"],
        "excluded": d["decision"]["excluded"],
        "guardrails": fb["guardrails"],
        "tie_max_diff": fb["rule"]["tie_max_diff"],
        "tiebreak": fb["rule"]["tiebreak"],
        "weights_judge": proto["composite"],
        "judge_kappa": {"claims": k2["claims"], "key_points": k2["key_points"]},
        "judge_v1_indicative": [
            {"id": p, "name": pair_label(p), **v} for p, v in ind["pairs"].items()
        ],
        "judge_v1_missing": ind["missing"],
        "winner_errors": d["winner_lowest"][:3],
        "judge_v1_coverage": judge_v1_coverage(_jsonl(RUNS / "phase3" / "results.jsonl")),
    }


# --- Évaluation ---------------------------------------------------------------------------


def export_evaluation() -> dict[str, Any]:
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold

    gold = load_gold(GOLD_V1_PATH)
    dev = [q for q in gold if q.split == "dev"]
    k1 = _json(RUNS / "phase3" / "kappa.json")
    k2 = _json(RUNS / "phase3" / "judge_v2" / "kappa2.json")
    tunes = []
    for f in sorted((RUNS / "phase3" / "judge_v2").glob("tune_*.json")):
        t = _json(f)
        tunes.append(
            {
                "judge": t["judge"],
                "prompt": t["prompt"],
                "faithful": t["kappa"]["faithful"]["kappa"],
                "complete": t["kappa"]["complete"]["kappa"],
                "cost_usd": t["cost_usd"],
            }
        )
    v2 = _yaml("phase3_judge_v2.yaml")
    return {
        "gold": {
            "total": len(gold),
            "splits": dict(Counter(q.split for q in gold)),
            "dev_types": dict(Counter(q.type for q in dev)),
            "dev_langs": dict(Counter(q.lang for q in dev)),
            "dev_in_corpus": sum(bool(q.units) for q in dev),
        },
        "judge": {
            "v1": {c: k1[c] for c in ("faithful", "complete")},
            "tuning": tunes,
            "selected": v2["selected"],
            "lot2": {
                "claims": k2["claims"],
                "key_points": k2["key_points"],
                "answer_level": k2["answer_level"],
            },
            "min_kappa": v2["verification"]["min_kappa"],
        },
        "phase1_weights": _yaml("phase1_indexation.yaml")["composite"]["weights"],
        "phase3_weights": _yaml("phase3_generation.yaml")["composite"],
        "alpha": _yaml("phase1_indexation.yaml")["decision"]["alpha"],
    }


# --- Coûts --------------------------------------------------------------------------------


def export_costs() -> dict[str, Any]:
    calib = yaml.safe_load((CONFIG / "default.yaml").read_text("utf-8"))["cloud"][
        "cost_calibration"
    ]
    ledger2c = _jsonl(RUNS / "phase2c" / "cost_ledger.jsonl")
    cost2c = sum(r["usd"] * float(calib.get(r["model"], 1.0)) for r in ledger2c)
    led3 = _jsonl(RUNS / "phase3" / "cost_ledger.jsonl")
    gen = sum(r["usd"] for r in led3 if r["model"] != "deepseek-v3.2")
    judge1 = sum(r["usd"] for r in led3 if r["model"] == "deepseek-v3.2")
    judge2 = sum(r["usd"] for r in _jsonl(RUNS / "phase3" / "judge_v2" / "cost_ledger.jsonl"))
    local = sum(
        c["cost_eur"]
        for f in ("phase1_indexation", "phase2_reranking")
        for c in _json(RUNS / f / "decision.json")["candidates"].values()
    )
    phases = [
        {
            "phase": "Phase 1 : découpage × embeddings × recherche",
            "usd": local,
            "where": "GPU local",
        },
        {"phase": "Phase 2 : rerankers locaux", "usd": 0.0, "where": "GPU local"},
        {"phase": "Phase 2c : rerankers cloud", "usd": cost2c, "where": "Bedrock"},
        {"phase": "Phase 3 : génération (3 LLM × 2 prompts)", "usd": gen, "where": "Bedrock"},
        {"phase": "Phase 3 : juge v1", "usd": judge1, "where": "Bedrock"},
        {"phase": "Phase 3 : juge v2 (mise au point, lot 2)", "usd": judge2, "where": "Bedrock"},
    ]
    return {"phases": phases, "total_usd": sum(p["usd"] for p in phases)}


# --- Architecture ---------------------------------------------------------------------------


def _first_line(doc: str | None) -> str:
    return (doc or "").strip().splitlines()[0] if doc else ""


def export_architecture() -> dict[str, Any]:
    src = AI_SYSTEM_ROOT / "src" / "aiact"
    tree = ast.parse((src / "domain" / "ports.py").read_text("utf-8"))
    ports = {
        n.name: _first_line(ast.get_docstring(n)) for n in tree.body if isinstance(n, ast.ClassDef)
    }
    adapters: dict[str, list[dict[str, str]]] = {p: [] for p in ports}
    for folder, port in PORT_DIRS.items():
        for f in sorted((src / "adapters" / folder).glob("*.py")):
            mod = ast.parse(f.read_text("utf-8"))
            for n in mod.body:
                if isinstance(n, ast.ClassDef) and n.name.endswith(port) and n.name != port:
                    adapters[port].append(
                        {
                            "class": n.name,
                            "module": f"adapters/{folder}/{f.name}",
                            "doc": _first_line(ast.get_docstring(n)),
                        }
                    )
    return {"ports": [{"name": p, "doc": d, "adapters": adapters[p]} for p, d in ports.items()]}


# --- Résumé et explorateur ------------------------------------------------------------------


def count_configurations() -> int:
    """Configurations différentes comparées dans les phases 1, 2, 2c et 3, chacune comptée
    une fois (un trio « sans reranker » de la phase 2 est déjà une configuration de la
    phase 1 ; Qwen3 et « aucun » de la phase 2c reprennent des lignes de la phase 2)."""
    d1 = _json(RUNS / "phase1_indexation" / "decision.json")
    d2 = _json(RUNS / "phase2_reranking" / "decision.json")
    d2c = _json(RUNS / "phase2c" / "decide.json")
    d3 = _json(RUNS / "phase3" / "decision_fallback.json")

    def trio(p: Mapping[str, Any]) -> tuple[str, str, str]:
        return (p["chunking"], p.get("embedding", "-"), p["method"])

    keys = {(*trio(c["params"]), "none", "-") for c in d1["candidates"].values()}
    keys |= {(*trio(c["params"]), c["params"]["reranker"], "-") for c in d2["candidates"].values()}
    prod = trio(d2["candidates"][d2["winner"]]["params"])
    keys |= {(*prod, r, "-") for r in d2c["table"]}
    keys |= {(*prod, d2c["winner"], pair) for pair in d3["table"]}
    return len(keys)


def export_summary(p2: Mapping, p3: Mapping, ev: Mapping, costs: Mapping) -> dict[str, Any]:
    proto3 = _yaml("phase3_generation.yaml")
    p2c = _yaml("phase2c_cloud.yaml")
    cpu = _json(RUNS / "phase2c" / "cpu_embedding.json")
    t14 = _json(RUNS / "t14" / "hnsw_vs_exact.json")
    rr = next(r for r in p2["rows"] if r["id"] == p2["winner"])
    llm = next(r for r in p3["rows"] if r["id"] == p3["winner"])
    steps = [
        {"step": "Encodage de la question", "what": label("qwen3-0.6b") + " (CPU)",
         "latency_s": cpu["median_s"]},
        {"step": "Recherche", "what": "dense exacte, pgvector "
         f"({t14['passages']} passages)", "latency_s": t14["exact"]["latency_ms_median"] / 1000},
        {"step": "Reranker", "what": f"{rr['name']} (fenêtre de "
         f"{p2c['window']['rerank_tokens']} tokens)", "latency_s": rr["latency_median_s"]},
        {"step": "LLM", "what": f"{llm['model']}, prompt {llm['prompt']} (extraits : "
         f"{proto3['context']['token_budget']} tokens)", "latency_s": llm["latency_median"]},
        {"step": "Citations", "what": "numéros d'extraits [n] convertis en articles",
         "latency_s": None},
    ]  # fmt: skip
    return {
        "pipeline": steps,
        "key_figures": {
            "configurations": count_configurations(),
            "questions": ev["gold"]["total"],
            "article_recall_4000": rr["article_recall_4000"],
            "cost_per_1000_usd": rr["cost_per_1000_usd"] + llm["cost_per_1000"],
            "latency_sum_medians_s": sum(s["latency_s"] or 0 for s in steps),
            "total_eval_usd": costs["total_usd"],
            "fallback_score": llm["score"],
        },
    }


def _labels(units: Sequence[str]) -> list[str]:
    from aiact.evaluation.answers import unit_label

    out = []
    for u in units:
        try:
            lab = unit_label(u)
        except Exception:  # unité non canonique : affichée telle quelle
            lab = u
        lab = latin_suffix(lab)
        if lab not in out:
            out.append(lab)
    return out


_LATIN = {"a": "bis", "b": "ter", "c": "quater", "d": "quinquies", "e": "sexies"}


def latin_suffix(label: str) -> str:
    """« art. 4a » → « art. 4 bis » (numérotation des articles insérés)."""
    return re.sub(r"\b(art\.|article) (\d+)([a-e])\b",
                  lambda m: f"{m[1]} {m[2]} {_LATIN[m[3]]}", label)  # fmt: skip


def export_explorer() -> dict[str, Any]:
    from aiact.cache import JsonCache, resolve_cache_root
    from aiact.config import load_config
    from aiact.evaluation import phase2c
    from aiact.evaluation.answers import parse_citations
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split
    from aiact.evaluation.phase2 import RealFactory, make_rerank_evaluator, token_window
    from aiact.evaluation.phase3 import _CacheOnly, load_frozen, load_protocol
    from aiact.evaluation.phase3_decision import _load_rows
    from aiact.evaluation.protocol import Candidate

    config = load_config()
    proto = load_protocol()
    frozen = load_frozen()
    p2c = phase2c.load_protocol()
    none = next(c for c in p2c["candidates"] if c["name"] == "none")
    params = phase2c.candidate_params(p2c, none)
    factory = _CacheOnly(RealFactory(config))  # cache seulement : aucun calcul
    evaluate = make_rerank_evaluator(
        factory, ks=(10,), ndcg_k=10, cache=JsonCache(resolve_cache_root(config), "retrieval")
    )
    cmap = factory.chunk_map(params["chunking"], int(params["chunk_tokens"]))
    budget = int(proto["context"]["token_budget"])
    dev = select_split(load_gold(GOLD_V1_PATH), "dev")
    rows = _load_rows()
    passages: dict[str, dict[str, Any]] = {}
    out = []
    for q in dev:
        dense = evaluate(Candidate("none", params), q, 0).extra["reranked_ids"]
        rank = {cid: i + 1 for i, cid in enumerate(dense)}
        before = token_window([cmap[c] for c in dense], budget, 200)
        after = frozen["questions"][q.id]["passages"]
        answers = []
        for r in sorted(
            (r for r in rows if r["question_id"] == q.id), key=lambda r: (r["model"], r["prompt"])
        ):
            m = r["metrics"]
            cited = sorted({n for n in parse_citations(r["answer"]) if 1 <= n <= len(after)})
            answers.append(
                {
                    "pair": f"{r['model']} / {r['prompt']}",
                    "name": pair_label(f"{r['model']} / {r['prompt']}"),
                    "text": r["answer"],
                    "refusal": m["refusal"],
                    "score": m["fallback"],
                    "classification": m.get("classification"),
                    "cited": [{"n": n, "labels": _labels(after[n - 1]["units"])} for n in cited],
                }
            )
        out.append(
            {
                "id": q.id,
                "question": q.question,
                "type": q.type,
                "lang": q.lang,
                "expected": _labels(q.units),
                "expected_risk": list(q.expected_risk),
                "before": [
                    {"rank": rank[c.id], "id": _keep(passages, c.id, c.units, c.text)}
                    for c in before
                ],
                "after": [
                    {
                        "n": i + 1,
                        "dense_rank": rank.get(p["id"]),
                        "id": _keep(passages, p["id"], p["units"], p["text"]),
                    }
                    for i, p in enumerate(after)
                ],
                "answers": answers,
            }
        )
    return {"questions": out, "passages": passages, "token_budget": budget, "max_chars": MAX_CHARS}


MAX_CHARS = 700  # extraits tronqués dans l'explorateur (fichier léger)


def _keep(store: dict[str, Any], cid: str, units: Sequence[str], text: str) -> str:
    """Chaque passage n'est stocké qu'une fois (tronqué) ; les listes gardent son id."""
    if cid not in store:
        short = text if len(text) <= MAX_CHARS else text[:MAX_CHARS].rsplit(" ", 1)[0] + " …"
        store[cid] = {"labels": _labels(units), "text": short}
    return cid


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=AI_SYSTEM_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except Exception:
        return "inconnu"


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p1, p2, p3 = export_phase1(), export_phase2(), export_phase3()
    ev, costs = export_evaluation(), export_costs()
    files = {
        "phase1.json": p1,
        "phase2.json": p2,
        "phase3.json": p3,
        "evaluation.json": ev,
        "costs.json": costs,
        "architecture.json": export_architecture(),
        "summary.json": export_summary(p2, p3, ev, costs) | {"source_commit": _git_commit()},
        "explorer.json": export_explorer(),
    }
    for name, payload in files.items():
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if name == "explorer.json":  # le plus gros : compressé (mtime 0, octets stables)
            with gzip.GzipFile(DATA_DIR / (name + ".gz"), "wb", mtime=0) as f:
                f.write(text.encode("utf-8"))
        else:
            (DATA_DIR / name).write_text(text, "utf-8")
    sizes = {p.name: round(p.stat().st_size / 1e3, 1) for p in sorted(DATA_DIR.iterdir())}
    print(json.dumps({"kB": sizes}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
