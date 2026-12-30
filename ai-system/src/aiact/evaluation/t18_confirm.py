"""T-18, confirmation (avenant n° 4) : l'agent (Priority) contre la référence d'origine.

Une seule exécution. Chaque réponse est écrite sur disque dès qu'elle arrive ; après une
panne, la même exécution reprend (même code, mêmes réglages) sans refaire une question déjà
répondue. Une erreur technique est relancée ; une réponse obtenue n'est jamais refaite.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

MIN_RECALL_GAIN = 0.03
MIN_CORRECT_REFUSALS = 16  # sur les 20 questions hors corpus (0,80)


class TechnicalFailure(RuntimeError):
    """Une question échoue encore après toutes les relances : arrêt, reprise plus tard."""


class BudgetStop(RuntimeError):
    """Il reste moins que la réserve sous le plafond : arrêt propre avant la question.

    L'agent mesuré attrape toutes les erreurs de ses adaptateurs (replis : ordre dense, Nova,
    analyse en erreur), y compris l'erreur de budget ; on ne le modifie pas, on s'arrête donc
    AVANT la question pour qu'aucune réponse dégradée par le plafond ne soit enregistrée."""


class RunIdentityError(RuntimeError):
    """La reprise n'a pas le même code ou les mêmes réglages que l'exécution commencée."""


# ------------------------------------------------------------------ journal de reprise
class Checkpoint:
    """Journal JSONL : une ligne par réponse obtenue ou par erreur technique, écrite tout de
    suite (flush + fsync). Une dernière ligne coupée par une panne est ignorée."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries = self._read()

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # écriture interrompue par la panne
        return out

    def _write(self, entry: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write("\n" + json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._entries.append(entry)

    def append(self, system: str, row: Mapping[str, Any]) -> None:
        self._write({"kind": "answer", "system": system, "row": dict(row)})

    def error(self, system: str, question_id: str, error: str) -> None:
        self._write({"kind": "error", "system": system, "question_id": question_id,
                     "error": error})  # fmt: skip

    def done(self, system: str) -> set[str]:
        return {e["row"]["question_id"] for e in self._entries
                if e["kind"] == "answer" and e["system"] == system}  # fmt: skip

    def rows(self, system: str) -> list[dict[str, Any]]:
        return [e["row"] for e in self._entries if e["kind"] == "answer" and e["system"] == system]

    def errors(self) -> list[dict[str, Any]]:
        return [{k: e[k] for k in ("system", "question_id", "error")}
                for e in self._entries if e["kind"] == "error"]  # fmt: skip


def budget_guard(ledger: Any, *, limit_usd: float, reserve_usd: float) -> Callable[[str], None]:
    """Avant chaque question et chaque système : au moins `reserve_usd` sous le plafond."""

    def guard(system: str) -> None:
        left = limit_usd - ledger.total()
        if left < reserve_usd - 1e-12:
            raise BudgetStop(f"{system} : reste {left:.4f} $ sous le plafond de {limit_usd} $")

    return guard


def run_resumable(
    questions: Sequence[Any],
    systems: Mapping[str, Callable[[Any], Mapping[str, Any]]],
    checkpoint: Checkpoint,
    *,
    max_attempts: int = 3,
    guard: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_row: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> None:
    """Chaque question, chaque système, dans l'ordre ; saute ce qui est déjà répondu."""
    for q in questions:
        for name, system in systems.items():
            if q.id in checkpoint.done(name):
                continue  # réponse obtenue : jamais refaite
            for attempt in range(1, max_attempts + 1):
                if guard is not None:
                    guard(name)  # hors du try : un arrêt de budget n'est pas relancé
                try:
                    row = dict(system(q))
                except Exception as e:  # erreur technique : relancée
                    checkpoint.error(name, q.id, type(e).__name__)
                    if attempt == max_attempts:
                        raise TechnicalFailure(f"{name} {q.id} : {type(e).__name__}") from e
                    sleep(min(5.0 * attempt, 30.0))
                    continue
                row["technical_retries"] = attempt - 1
                checkpoint.append(name, row)
                if on_row is not None:
                    on_row(name, row)
                break


def check_identity(path: Path, identity: Mapping[str, Any]) -> None:
    """Première exécution : écrit l'identité (code, verrous) ; reprise : exige la même."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(identity), ensure_ascii=False, indent=2), encoding="utf-8")
        return
    started = json.loads(path.read_text(encoding="utf-8"))
    diff = sorted(k for k in set(started) | set(identity) if started.get(k) != identity.get(k))
    if diff:
        raise RunIdentityError(f"reprise refusée : code ou réglages différents ({', '.join(diff)})")


# ------------------------------------------------------------------ décision (avenant n° 4)
def decide_confirm(
    agent: Sequence[Mapping[str, Any]],
    reference: Sequence[Mapping[str, Any]],
    *,
    agent_violations: Sequence[str],
    n_resamples: int,
    seed: int,
    alpha: float,
) -> dict[str, Any]:
    """Rappel sur les questions du corpus, refus corrects sur les hors corpus, score sur toutes."""
    from aiact.evaluation.phase4 import compare_to_reference
    from aiact.evaluation.stats import paired_bootstrap_ci

    by_ref = {r["question_id"]: r for r in reference}
    pairs = [(a, by_ref[a["question_id"]]) for a in agent]
    corpus = [(a, b) for a, b in pairs if a["type"] != "out_of_corpus"]
    ra = [a["recall"]["recall"] for a, _ in corpus]
    rb = [b["recall"]["recall"] for _, b in corpus]
    ci = paired_bootstrap_ci(ra, rb, n_resamples=n_resamples, seed=seed)
    score = compare_to_reference(
        {"agent": [a["metrics"]["fallback"] for a, _ in pairs],
         "reference": [b["metrics"]["fallback"] for _, b in pairs]},
        "reference", alpha=alpha, n_resamples=n_resamples, seed=seed,
    )["agent"]  # fmt: skip
    oc = [a for a, _ in pairs if a["type"] == "out_of_corpus"]
    refusals = sum(bool(a["metrics"]["refused"]) for a in oc)
    conditions = {
        "recall_gain_ge_0_03": ci.mean >= MIN_RECALL_GAIN - 1e-9,
        "no_significant_score_drop": not (score["significant"] and score["diff"] < 0),
        "correct_refusals_ge_16_of_20": refusals >= MIN_CORRECT_REFUSALS,
        "no_guardrail_missed": not list(agent_violations),
    }
    return {
        "confirmed": all(conditions.values()),
        "conditions": conditions,
        "recall": {"n": len(corpus), "agent": float(np.mean(ra)), "reference": float(np.mean(rb)),
                   "diff": ci.mean, "low": ci.low, "high": ci.high},
        "score": score,
        "correct_refusals": {"n": len(oc), "agent": refusals, "min": MIN_CORRECT_REFUSALS},
    }  # fmt: skip


# ------------------------------------------------------------------ exécution réelle
def _paths() -> dict[str, Path]:
    from aiact.evaluation.t18 import RUN_DIR

    base = RUN_DIR / "confirm"
    return {"dir": base, "checkpoint": base / "checkpoint.jsonl", "identity": base / "run.json"}


def amendment4_paths() -> tuple[Path, Path]:
    from aiact.config import AI_SYSTEM_ROOT

    cfg = AI_SYSTEM_ROOT / "config"
    return cfg / "t18_amendment_4.yaml", cfg / "t18_amendment_4.lock.json"


def load_amendment4() -> dict[str, Any]:
    from aiact.evaluation.phase4 import check_lock
    from aiact.evaluation.phase4 import load_protocol as load

    path, lock = amendment4_paths()
    amend4 = load(path)
    check_lock(amend4, lock)
    return amend4


def _git(*args: str) -> str:
    import subprocess

    from aiact.config import AI_SYSTEM_ROOT

    out = subprocess.run(["git", *args], cwd=AI_SYSTEM_ROOT, capture_output=True, text=True,
                         check=True)  # fmt: skip
    return out.stdout.strip()


def run_identity(tier: str) -> dict[str, Any]:
    """Même code (commit, arbre propre) et mêmes réglages (verrous) pour toute l'exécution."""
    from aiact.evaluation import t18
    from aiact.evaluation.confirmation import CONFIRM_V2_PATH
    from aiact.evaluation.gold import manifest_path

    dirty = _git("status", "--porcelain", "--", "src", "config", "tests", "pyproject.toml",
                 "uv.lock")  # fmt: skip
    if dirty:
        raise RunIdentityError("code ou réglages non commités : confirmation refusée")
    locks = {}
    for name, lock in (("protocol", t18.LOCK_PATH), ("amendment_1", t18.AMENDMENT_LOCK),
                       ("amendment_2", t18.AMENDMENT2_LOCK), ("amendment_3", t18.AMENDMENT3_LOCK),
                       ("amendment_4", amendment4_paths()[1])):  # fmt: skip
        locks[name] = json.loads(lock.read_text(encoding="utf-8"))["protocol_hash"]
    commit = _git("rev-parse", "HEAD")
    manifest = json.loads(manifest_path(CONFIRM_V2_PATH).read_text(encoding="utf-8"))
    return {"run_id": f"t18-confirm-{commit[:12]}", "commit": commit, "locks": locks,
            "confirm_gold_hash": manifest["gold_hash"], "agent_service_tier": tier}  # fmt: skip


def build_systems(
    config: dict[str, Any], proto: dict[str, Any], budget_usd: float | None = None
) -> tuple[Any, dict[str, Callable[[Any], Mapping[str, Any]]]]:
    """L'agent (avenants 1 à 3, Priority) et la référence d'origine (Qwen3, 4 000 tokens,
    Gemma prompt A), tous deux sur le registre de coût de T-18."""
    from aiact.domain.legal import project_units
    from aiact.evaluation import phase4, t18

    amend, amend2, amend3 = t18.load_amendment(), t18.load_amendment2(), t18.load_amendment3()
    t18.check_locks(proto, amend, amend2)
    sv = t18.Services(config, proto, amend, amend3, budget_usd=budget_usd)
    traces: list[dict[str, Any]] = []
    agent = sv.agent(traces)
    sb = phase4._StepB(config, phase4.load_protocol())
    sb.run.ledger = sv.ledger  # reranking de la référence compté dans le registre de T-18
    ans = phase4._Answerer(config, sv.ledger)

    def agent_system(q: Any) -> Mapping[str, Any]:
        return t18.agent_row(sv, agent, traces, q, amend)

    def reference_system(q: Any) -> Mapping[str, Any]:
        before = sv.ledger.total()
        ids, pre = phase4.finalist_context(sb, q, "reference")
        r = ans.answer(q, [sb.run.cmap[i] for i in ids])
        gold = set(project_units(list(q.units), "article"))
        r.update(
            context=list(ids), pre_llm=pre, total_latency=pre + r["latency"],
            recall=phase4.recall_row(gold, ids, sb.run.cmap, tokens=10**6) if gold else None,
            context_tokens=sum(sb.run.cmap[i].n_tokens for i in ids),
            cost=sv.ledger.total() - before,
        )  # fmt: skip
        return r

    return sv, {"agent": agent_system, "reference": reference_system}


def summarize_confirm(
    proto: Mapping[str, Any],
    agent: Sequence[Mapping[str, Any]],
    reference: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    from aiact.evaluation.phase3_decision import check_guardrails, pair_metrics
    from aiact.evaluation.t18 import latency

    ev = proto["evaluation"]
    st = ev["stats"]["bootstrap"]
    n_res, seed = int(st["n_resamples"]), int(st["seed"])
    out: dict[str, Any] = {}
    for name, rows in (("agent", agent), ("reference", reference)):
        pm = pair_metrics(list(rows), n_resamples=n_res, seed=seed)
        viol, flags = check_guardrails(pm, ev["guardrails"])
        by_type = {}
        for t in sorted({r["type"] for r in rows}):
            rs = [r for r in rows if r["type"] == t]
            rec = [r["recall"]["recall"] for r in rs if r["recall"]]
            by_type[t] = {
                "n": len(rs),
                "recall": float(np.mean(rec)) if rec else None,
                "complete": sum(r["recall"]["recall"] >= 1 - 1e-9 for r in rs if r["recall"]),
                "score": float(np.mean([r["metrics"]["fallback"] for r in rs])),
                "refused": sum(bool(r["metrics"]["refused"]) for r in rs),
            }
        out[name] = {"guardrails": pm, "violations": viol, "flags": flags, "by_type": by_type,
                     "cost_usd": float(sum(r.get("cost") or 0.0 for r in rows))}  # fmt: skip
    out["agent"]["latency"] = {
        "first_display": latency([r["first_display_s"] or r["complete_s"] for r in agent]),
        "complete": latency([r["complete_s"] for r in agent]),
    }
    out["reference"]["latency"] = {"complete": latency([r["total_latency"] for r in reference])}
    decision = decide_confirm(
        agent, reference, agent_violations=out["agent"]["violations"], n_resamples=n_res,
        seed=seed, alpha=float(ev["stats"]["alpha"]),
    )  # fmt: skip
    by_ref = {r["question_id"]: r for r in reference}
    gained, lost = [], []
    for a in agent:
        b = by_ref[a["question_id"]]
        if a["recall"] and b["recall"]:
            d = a["recall"]["recall"] - b["recall"]["recall"]
        elif a["type"] == "out_of_corpus":
            d = float(bool(a["metrics"]["refused"])) - float(bool(b["metrics"]["refused"]))
        else:
            continue
        (gained if d > 1e-9 else lost if d < -1e-9 else []).append(a["question_id"])
    fallbacks = {
        a["question_id"]: {"fallbacks": list(a["fallbacks"]), "analysis": a["analysis_status"]}
        for a in agent
        if a["fallbacks"] or a["analysis_status"] != "ok"
    }
    lim = float(ev["latency_limits_s"]["complete_p95"])
    p95 = out["agent"]["latency"]["complete"]["p95_s"]
    return {"decision": decision, "summary": out, "gained": gained, "lost": lost,
            "latency_known_limit": p95 > lim, "n": len(agent),
            "agent_fallbacks_by_question": fallbacks}  # fmt: skip


def _ordered(cp: Checkpoint, name: str, questions: Sequence[Any]) -> list[dict[str, Any]]:
    by = {r["question_id"]: r for r in cp.rows(name)}
    return [by[q.id] for q in questions]


def _progress(name: str, row: Mapping[str, Any]) -> None:
    t = row.get("complete_s", row.get("total_latency")) or 0.0
    print(f"{row['question_id']} {name} {t:.2f}s", flush=True)


def run_confirm(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    """Une seule exécution sur confirm-v2 ; reprise possible après une panne."""
    from aiact.evaluation import t18
    from aiact.evaluation.confirmation import CONFIRM_V2_PATH, load_confirmation
    from aiact.evaluation.gold import gold_hash

    amend4 = load_amendment4()
    tier, _ = t18.tier_settings(t18.load_amendment3())
    ident = run_identity(tier)
    paths = _paths()
    result_path = paths["dir"] / "confirmation.json"
    if result_path.exists():
        raise RuntimeError("confirmation déjà faite : une seule fois (avenant n° 4)")
    check_identity(paths["identity"], ident)
    limit = float(amend4["budget"]["limit_usd"])
    sv, systems = build_systems(config, proto, budget_usd=limit)
    guard = budget_guard(
        sv.ledger, limit_usd=limit, reserve_usd=float(amend4["budget"]["reserve_usd"])
    )
    guard("avant l'ouverture du jeu")
    questions = load_confirmation(
        CONFIRM_V2_PATH, purpose="T-18 : confirmation de l'agent (Priority) contre la référence",
        run_id=ident["run_id"],
    )  # fmt: skip
    if gold_hash(questions) != ident["confirm_gold_hash"]:
        raise RuntimeError("jeu de confirmation modifié")
    cp = Checkpoint(paths["checkpoint"])
    run_resumable(questions, systems, cp, on_row=_progress, guard=guard)
    agent, ref = _ordered(cp, "agent", questions), _ordered(cp, "reference", questions)
    result = summarize_confirm(proto, agent, ref)
    result |= {
        "identity": ident,
        "technical_errors": cp.errors(),
        "cost_usd_total_t18": sv.ledger.total(),
        "amendment_4_date": amend4["date"],
    }
    (paths["dir"] / "confirmation_answers.json").write_text(
        json.dumps({"agent": agent, "reference": ref}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def rehearse(config: dict[str, Any], proto: dict[str, Any], n: int = 3) -> dict[str, Any]:
    """Répétition réelle sur `n` questions de dev (graine 2026), les deux systèmes ; ne touche
    pas au jeu de confirmation."""
    import random

    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split
    from aiact.evaluation.t18 import RUN_DIR

    dev = select_split(load_gold(GOLD_V1_PATH), "dev")
    questions = random.Random(2026).sample(dev, n)
    sv, systems = build_systems(config, proto)
    cp = Checkpoint(RUN_DIR / "rehearsal" / "checkpoint.jsonl")
    run_resumable(questions, systems, cp, on_row=_progress)
    agent, ref = _ordered(cp, "agent", questions), _ordered(cp, "reference", questions)
    keep = ("question_id", "type", "route", "attempts", "service_tier", "complete_s", "cost",
            "technical_retries")  # fmt: skip
    return {
        "agent": [{k: r.get(k) for k in keep} | {"fallback": r["metrics"]["fallback"]}
                  for r in agent],
        "reference": [{"question_id": r["question_id"], "total_latency": r["total_latency"],
                       "cost": r["cost"], "cache_hit": r.get("cache_hit"),
                       "fallback": r["metrics"]["fallback"]} for r in ref],
        "cost_usd_total_t18": sv.ledger.total(),
    }  # fmt: skip
