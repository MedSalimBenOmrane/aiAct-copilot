"""Phase 3 : mesures d'un couple (LLM, prompt), garde-fous et règle de décision.

- Règle principale (juge validé) : composite 0,40 couverture + 0,40 fidélité + 0,20
  précision des citations ; départage : fidélité, puis coût.
- Règle de secours (juge non validé, `phase3_fallback.yaml`) : score sans juge par
  question (`fallback_score`) ; départage : moins de refus à tort, puis coût.
- Dans les deux cas : chaque candidat éligible est comparé au meilleur (Wilcoxon apparié,
  Holm, IC par bootstrap apparié) ; égalité seulement si l'écart n'est pas significatif ET
  inférieur à `tie_max_diff`.
"""

import random
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from aiact.evaluation.answers import macro_f1
from aiact.evaluation.stats import compare_to_best


def fallback_score(m: Mapping[str, Any], *, in_corpus: bool, qtype: str) -> float:
    """Score sans juge d'une réponse, de 0 à 1."""
    if not in_corpus:
        return 1.0 if m.get("refused") else 0.0
    if m.get("refused"):
        return 0.0  # refus à tort
    f1 = float(m.get("citation_f1") or 0.0)
    if qtype == "classification":
        return (f1 + float(bool(m.get("classification_correct")))) / 2
    return f1


def _rate(values: Sequence[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def pair_metrics(
    rows: Sequence[Mapping[str, Any]], *, n_resamples: int = 10_000, seed: int = 2026
) -> dict[str, Any]:
    """Mesures sans juge d'un couple sur ses réponses (une par question)."""
    oc = [r for r in rows if r["type"] == "out_of_corpus"]
    ic = [r for r in rows if r["type"] != "out_of_corpus"]
    answered = [r for r in ic if not r["metrics"]["refused"]]
    cls = [r for r in rows if r["type"] == "classification"]
    gold = [r["expected_risk"][0] if r["expected_risk"] else "none" for r in cls]
    pred = [r["metrics"].get("classification") for r in cls]
    out: dict[str, Any] = {
        "n": len(rows),
        "correct_refusal": _rate([r["metrics"]["refused"] for r in oc]),
        "false_refusal": _rate([r["metrics"]["refused"] for r in ic]),
        "partial_refusal": _rate([r["metrics"]["refusal"] == "partial" for r in rows]),
        "citations_valid": _rate([bool(r["metrics"].get("citations_valid")) for r in answered]),
        "truncated": _rate([r.get("stop_reason") == "max_tokens" for r in rows]),
        "unrequested_classification": _rate(
            [bool(r["metrics"].get("unrequested_classification")) for r in rows]
        ),
        "latency_median": statistics.median(r["latency"] for r in rows),
        "latency_p95": sorted(r["latency"] for r in rows)[max(0, int(0.95 * len(rows)) - 1)],
        "cost_per_1000": 1000 * sum(r["cost"] for r in rows) / len(rows),
    }
    if cls:
        rng = random.Random(seed)
        idx = range(len(cls))
        boot = sorted(
            macro_f1([gold[i] for i in s], [pred[i] for i in s])
            for s in ([rng.choice(idx) for _ in idx] for _ in range(n_resamples))
        )
        out["macro_f1"] = macro_f1(gold, pred)
        out["macro_f1_ci"] = [boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot)) - 1]]
    return out


def check_guardrails(
    m: Mapping[str, Any], guards: Sequence[Mapping[str, Any]]
) -> tuple[list[str], list[str]]:
    """(garde-fous manqués, signalements). Macro-F1 : exclusion seulement si la borne haute
    de son IC 95 % est sous le seuil ; signalé si l'estimation est sous `flag_if_below`."""
    violations, flags = [], []
    for g in guards:
        name = g["metric"]
        if name == "classification_macro_f1":
            if "macro_f1" not in m:
                continue
            if m["macro_f1_ci"][1] < g["exclude_if_ci_high_below"]:
                violations.append(name)
            elif m["macro_f1"] < g["flag_if_below"]:
                flags.append(name)
            continue
        value = m.get(name)
        if value is None:
            continue
        if ("min" in g and value < g["min"]) or ("max" in g and value > g["max"]):
            violations.append(name)
    return violations, flags


def decide(
    scores: Mapping[str, Sequence[float]],
    tiebreak: Mapping[str, tuple],
    violations: Mapping[str, Sequence[str]],
    rule: Mapping[str, Any],
) -> dict[str, Any]:
    """Meilleur score moyen parmi les éligibles ; égalité si non significatif (Holm) ET
    écart < `tie_max_diff` ; gagnant = plus petite clé de départage (tuple croissant)."""
    excluded = {n: list(v) for n, v in violations.items() if v}
    eligible = {n: s for n, s in scores.items() if n not in excluded}
    if not eligible:
        raise RuntimeError(f"aucun candidat éligible : {excluded}")
    best, comps = compare_to_best(
        eligible, alpha=rule["alpha"], n_resamples=rule["n_resamples"], seed=rule["seed"]
    )
    tied = [
        n
        for n, c in comps.items()
        if n == best or (not c.significant and -c.diff_vs_best.mean < rule["tie_max_diff"])
    ]
    winner = min(tied, key=lambda n: (tiebreak[n], -comps[n].mean.mean, n))
    ranked = sorted(comps, key=lambda n: -comps[n].mean.mean)
    return {
        "best": best,
        "winner": winner,
        "tied": tied,
        "ranked": ranked,
        "excluded": excluded,
        "comparisons": comps,
    }


# --- Analyse de la campagne (réponses en cache, aucun appel payant) -----------------------

FALLBACK_PATH = "config/phase3_fallback.yaml"


def _load_rows() -> list[dict[str, Any]]:
    import json

    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split
    from aiact.evaluation.phase3 import RUN_DIR, load_frozen, load_protocol, score_answer

    proto = load_protocol()
    data = load_frozen()
    gold = {q.id: q for q in select_split(load_gold(GOLD_V1_PATH), proto["split"])}
    weights = {k: float(v) for k, v in proto["composite"].items()}
    lines = (RUN_DIR / "results.jsonl").read_text(encoding="utf-8").splitlines()
    rows = []
    for r in (json.loads(x) for x in lines if x.strip()):
        g = gold[r["question_id"]]
        m = score_answer(
            r["answer"],
            data["questions"][r["question_id"]]["passages"],
            units=g.units,
            qtype=g.type,
            expected_risk=g.expected_risk,
            judge=r.get("judge"),
            refusal_sentence=proto["refusal_sentence"],
            weights=weights,
        )
        m["fallback"] = fallback_score(m, in_corpus=bool(g.units), qtype=g.type)
        rows.append({**r, "metrics": m, "expected_risk": list(g.expected_risk)})
    return rows


def analyze() -> dict[str, Any]:
    """Règle de secours sur les 6 couples ; composite du juge v1 donné à part (indicatif)."""
    from pathlib import Path

    import numpy as np
    import yaml

    from aiact.config import AI_SYSTEM_ROOT
    from aiact.evaluation.stats import bootstrap_ci

    fb = yaml.safe_load(Path(AI_SYSTEM_ROOT / FALLBACK_PATH).read_text(encoding="utf-8"))
    rule = fb["rule"]
    rows = _load_rows()
    pairs = sorted({(r["model"], r["prompt"]) for r in rows})
    name = {p: f"{p[0]} / {p[1]}" for p in pairs}
    by = {p: sorted((r for r in rows if (r["model"], r["prompt"]) == p),
                    key=lambda r: r["question_id"]) for p in pairs}  # fmt: skip
    qids = [r["question_id"] for r in by[pairs[0]]]
    assert all([r["question_id"] for r in by[p]] == qids for p in pairs)
    table, scores, keys, viol, flags = {}, {}, {}, {}, {}
    for p in pairs:
        rs = by[p]
        m = pair_metrics(rs, n_resamples=rule["n_resamples"], seed=rule["seed"])
        s = [r["metrics"]["fallback"] for r in rs]
        ci = bootstrap_ci(s, n_resamples=rule["n_resamples"], seed=rule["seed"])
        ic = [r for r in rs if r["type"] != "out_of_corpus" and not r["metrics"]["refused"]]
        m |= {
            "score": ci.mean,
            "score_ci": [ci.low, ci.high],
            "citation_f1": float(np.mean([r["metrics"]["citation_f1"] for r in ic])),
            "citation_precision": float(np.mean([r["metrics"]["citation_precision"] for r in ic])),
            "by_type": {
                t: float(np.mean([r["metrics"]["fallback"] for r in rs if r["type"] == t]))
                for t in sorted({r["type"] for r in rs})
            },
        }
        v, f = check_guardrails(m, fb["guardrails"])
        table[name[p]], scores[name[p]], viol[name[p]], flags[name[p]] = m, s, v, f
        keys[name[p]] = (m["false_refusal"], m["cost_per_1000"])
    d = decide(scores, keys, viol, rule)
    # composite du juge v1 : indicatif, juge non validé ; g068 (juge en échec) manquante
    missing = {
        r["question_id"] for r in rows if r["type"] != "out_of_corpus"
        and r["metrics"]["composite"] is None
    }  # fmt: skip
    v1 = {}
    for p in pairs:
        rs = [r for r in by[p] if r["type"] != "out_of_corpus" and r["question_id"] not in missing]
        comp = [r["metrics"]["composite"] for r in rs]
        judged = [r for r in rs if r.get("judge")]
        v1[name[p]] = {
            "composite": float(np.mean(comp)),
            "coverage": float(np.mean([r["judge"].get("coverage") or 0.0 for r in judged])),
            "faithfulness": float(
                np.mean(
                    [
                        r["judge"]["faithfulness"]
                        for r in judged
                        if r["judge"].get("faithfulness") is not None
                    ]
                )
            ),
            "n": len(rs),
        }
    comps = d.pop("comparisons")
    d["comparisons"] = {
        n: {
            "mean": c.mean.mean,
            "diff_vs_best": [c.diff_vs_best.mean, c.diff_vs_best.low, c.diff_vs_best.high],
            "p": c.p_value,
            "p_holm": c.p_holm,
            "significant": c.significant,
        }
        for n, c in comps.items()
    }
    winner = next(p for p in pairs if name[p] == d["winner"])
    worst = sorted(by[winner], key=lambda r: (r["metrics"]["fallback"], r["question_id"]))
    return {
        "table": table,
        "violations": viol,
        "flags": flags,
        "decision": d,
        "judge_v1_indicative": {"missing": sorted(missing), "pairs": v1},
        "winner_lowest": [
            {
                "question_id": r["question_id"],
                "type": r["type"],
                "score": r["metrics"]["fallback"],
                "refusal": r["metrics"]["refusal"],
                "cited": r["metrics"].get("cited_labels"),
                "classification": r["metrics"].get("classification"),
                "expected_risk": r["expected_risk"],
            }
            for r in worst[:12]
        ],
    }


if __name__ == "__main__":
    import json
    import sys

    from aiact.evaluation.phase3 import RUN_DIR

    result = analyze()
    (RUN_DIR / "decision_fallback.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), "utf-8"
    )
    sys.stdout.write("ok\n")
