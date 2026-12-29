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
