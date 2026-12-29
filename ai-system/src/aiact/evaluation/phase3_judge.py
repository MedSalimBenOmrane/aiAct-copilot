"""Phase 3, juge v2 : mise au point, verrouillage et vérification sur un lot neuf.

    uv run python -m aiact.evaluation.phase3_judge --tune JUGE VERSION   # lot 1 (30 notées)
    uv run python -m aiact.evaluation.phase3_judge --lock                # après `selected`
    uv run python -m aiact.evaluation.phase3_judge --lot2                # page du lot 2
    uv run python -m aiact.evaluation.phase3_judge --kappa2 NOTES.json   # après annotation

Le protocole de génération (phase3_generation.yaml) reste verrouillé et inchangé. Aucun
score par modèle n'est calculé ici. Plafond commun (mise au point + lot 2) dans un registre
de coûts séparé.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from aiact.config import AI_SYSTEM_ROOT
from aiact.evaluation.answers import refusal_kind
from aiact.evaluation.phase3 import RUN_DIR, freeze_digest

V2_PATH = AI_SYSTEM_ROOT / "config" / "phase3_judge_v2.yaml"
V2_LOCK = AI_SYSTEM_ROOT / "config" / "phase3_judge_v2.lock.json"
OUT = RUN_DIR / "judge_v2"
LOT1 = RUN_DIR / "annotation"
LOT2 = RUN_DIR / "annotation" / "lot2"


def load_v2() -> dict[str, Any]:
    return yaml.safe_load(V2_PATH.read_text(encoding="utf-8"))


def system_prompt(proto2: Mapping[str, Any], version: str) -> str:
    p = proto2["prompts"][version]
    return f"{p['preamble']}\n\n{proto2['instructions']}\n\n{p['format']}"


def lot2_pool(
    rows: Sequence[Mapping[str, Any]], lot1_key: Mapping[str, Any], sentence: str
) -> list[Mapping[str, Any]]:
    """Réponses éligibles au lot 2 : jamais notées, du corpus, pas un refus complet, jugées
    par le juge v1 sans erreur."""
    seen = {(k["model"], k["prompt"], k["question_id"]) for k in lot1_key.values()}
    return [
        r
        for r in rows
        if (r["model"], r["prompt"], r["question_id"]) not in seen
        and r.get("type") != "out_of_corpus"
        and not r.get("error")
        and r.get("judge")
        and not r.get("judge_error")
        and refusal_kind(r["answer"], sentence) != "full"
    ]


def _rows() -> list[dict[str, Any]]:
    lines = (RUN_DIR / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _judge(proto2: Mapping[str, Any], name: str, version: str) -> tuple[Any, Any]:
    from aiact.adapters.reranking.bedrock import CostLedger
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.cache import JsonCache, resolve_cache_root
    from aiact.config import load_config
    from aiact.evaluation.judge import EvidenceJudge
    from aiact.evaluation.phase3 import _cached, build_llm

    config = load_config()
    entry = next(j for j in proto2["judges"] if j["name"] == name)
    st = proto2["settings"]
    settings = {"temperature": st["temperature"], "max_tokens": int(st["max_tokens"])}
    ledger = CostLedger(OUT / "cost_ledger.jsonl", limit_usd=float(proto2["tuning"]["budget_usd"]))
    count = create_token_counter(config["token_counter"])
    cache = JsonCache(resolve_cache_root(config), "llm")
    llm = _cached(build_llm(entry, ledger=ledger, count=count, **settings), cache, entry, settings)
    return EvidenceJudge(llm, system_prompt(proto2, version), retries=int(st["retries"])), ledger


def _context() -> tuple[dict, dict, dict]:
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split
    from aiact.evaluation.phase3 import load_frozen, load_protocol

    proto = load_protocol()
    gold = {q.id: q for q in select_split(load_gold(GOLD_V1_PATH), proto["split"])}
    return proto, load_frozen(), gold


def _evaluate(judge: Any, row: Mapping[str, Any], data: Mapping, gold: Mapping) -> dict:
    q = data["questions"][row["question_id"]]
    return judge.evaluate(
        row["answer"],
        [p["text"] for p in q["passages"]],
        list(gold[row["question_id"]].key_points),
        question=q["question"],
    )


def _tune(proto2: dict[str, Any], name: str, version: str) -> dict[str, Any]:
    from aiact.adapters.reranking.bedrock import BudgetExceededError
    from aiact.evaluation.annotation import judge_labels, kappa_report

    _, data, gold = _context()
    key = json.loads((LOT1 / "cle_ne_pas_ouvrir.json").read_text("utf-8"))
    notes = json.loads((LOT1 / "annotations.json").read_text("utf-8"))
    ref = {r: dict(v) for r, v in notes.items()}
    for r in proto2["tuning"]["faithful_overrides"]:  # ligne « Classification » non comptée
        ref[r]["faithful"] = True
    rows = {(r["model"], r["prompt"], r["question_id"]): r for r in _rows()}
    judge, ledger = _judge(proto2, name, version)
    start = ledger.total()
    labels, errors, detail = {}, {}, {}
    for rid, k in sorted(key.items()):
        try:
            v = _evaluate(judge, rows[(k["model"], k["prompt"], k["question_id"])], data, gold)
        except BudgetExceededError:
            raise
        except Exception as e:  # sortie inutilisable après la nouvelle demande
            errors[rid] = f"{type(e).__name__}: {e}"[:300]
            continue
        labels[rid] = {"judge": judge_labels(v)}
        detail[rid] = {
            "labels": judge_labels(v),
            "reference": ref[rid],
            "unsupported": [c["text"] for c in v["claims"] if not c["supported"]],
            "key_points": v["key_points"],
            "unproven": v["unproven"],
            "attempts": v["attempts"],
        }
    report = kappa_report(ref, labels, min_kappa=float(proto2["verification"]["min_kappa"]))
    result = {
        "judge": name,
        "prompt": version,
        "kappa": report,
        "score": min(report[c]["kappa"] for c in ("faithful", "complete")),
        "errors": errors,
        "retries": sum(d["attempts"] > 1 for d in detail.values()),
        "unproven": sum(d["unproven"] for d in detail.values()),
        "cost_usd": round(ledger.total() - start, 5),
        "ledger_total_usd": round(ledger.total(), 5),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tune_{name}_{version}.json").write_text(
        json.dumps({**result, "detail": detail}, ensure_ascii=False, indent=1), "utf-8"
    )
    return result


def _lock(proto2: dict[str, Any]) -> dict[str, Any]:
    from aiact.evaluation.phase3 import check_lock, load_protocol

    check_lock(load_protocol())  # le protocole de génération n'a pas bougé
    if not proto2.get("selected"):
        raise SystemExit("`selected` vide : choisir le juge et le prompt avant de verrouiller")
    lock = {
        "protocol_hash": freeze_digest(proto2),
        "generation_lock": json.loads(
            (AI_SYSTEM_ROOT / "config" / "phase3_generation.lock.json").read_text("utf-8")
        )["protocol_hash"],
        "selected": proto2["selected"],
    }
    if V2_LOCK.exists():
        old = json.loads(V2_LOCK.read_text("utf-8"))
        if old["protocol_hash"] != lock["protocol_hash"]:
            raise SystemExit("protocole v2 déjà verrouillé avec une autre empreinte")
        return old
    V2_LOCK.write_text(json.dumps(lock, ensure_ascii=False, indent=1) + "\n", "utf-8")
    return lock


def _check_lock(proto2: Mapping[str, Any]) -> None:
    if not V2_LOCK.exists():
        raise SystemExit("protocole v2 non verrouillé (--lock)")
    if json.loads(V2_LOCK.read_text("utf-8"))["protocol_hash"] != freeze_digest(proto2):
        raise SystemExit("protocole v2 modifié depuis son verrouillage")


def _lot2(proto2: dict[str, Any]) -> dict[str, Any]:
    from aiact.evaluation.annotation import dumps, render_detail_html, select_items

    _check_lock(proto2)
    proto, data, gold = _context()
    lot1 = json.loads((LOT1 / "cle_ne_pas_ouvrir.json").read_text("utf-8"))
    pool = [
        {
            **r,
            "question": data["questions"][r["question_id"]]["question"],
            "passages": data["questions"][r["question_id"]]["passages"],
            "key_points": list(gold[r["question_id"]].key_points),
        }
        for r in lot2_pool(_rows(), lot1, proto["refusal_sentence"])
    ]
    items, key = select_items(pool, per_model=10, seed=int(proto["rule"]["seed"]) + 2)
    sel = proto2["selected"]
    judge, ledger = _judge(proto2, sel["judge"], sel["prompt"])
    start = ledger.total()
    by_rid = {(k["model"], k["prompt"], k["question_id"]): rid for rid, k in key.items()}
    errors = {}
    for item, a in zip(items, [_find(pool, key[i["id"]]) for i in items], strict=True):
        try:
            v = _evaluate(judge, a, data, gold)
        except Exception as e:
            errors[item["id"]] = f"{type(e).__name__}: {e}"[:300]
            v = {"claims": [], "key_points": [False] * len(item["key_points"]), "evidence": []}
        item["claims"] = [c["text"] for c in v["claims"]]
        rid = by_rid[(a["model"], a["prompt"], a["question_id"])]
        key[rid] |= {
            "judge_v1": key[rid].pop("judge"),
            "claims": [c["supported"] for c in v["claims"]],
            "key_points": v["key_points"],
            "evidence": v.get("evidence", []),
        }
    LOT2.mkdir(parents=True, exist_ok=True)
    (LOT2 / "annoter.html").write_text(render_detail_html(items, proto2["instructions"]), "utf-8")
    (LOT2 / "cle_ne_pas_ouvrir.json").write_text(dumps(key), "utf-8")
    return {
        "items": len(items),
        "claims": sum(len(i["claims"]) for i in items),
        "key_points": sum(len(i["key_points"]) for i in items),
        "errors": errors,
        "cost_usd": round(ledger.total() - start, 5),
        "ledger_total_usd": round(ledger.total(), 5),
        "page": str(LOT2 / "annoter.html"),
    }


def _find(pool: Sequence[Mapping[str, Any]], k: Mapping[str, Any]) -> Mapping[str, Any]:
    return next(
        a
        for a in pool
        if (a["model"], a["prompt"], a["question_id"])
        == (k["model"], k["prompt"], k["question_id"])
    )


def _kappa2(proto2: dict[str, Any], notes: str) -> dict[str, Any]:
    from aiact.evaluation.annotation import detail_kappa_report

    key = json.loads((LOT2 / "cle_ne_pas_ouvrir.json").read_text("utf-8"))
    human = json.loads(Path(notes).read_text(encoding="utf-8"))
    v = proto2["verification"]
    return detail_kappa_report(human, key, min_kappa=float(v["min_kappa"]), seed=2026)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tune", nargs=2, metavar=("JUGE", "VERSION"))
    group.add_argument("--lock", action="store_true")
    group.add_argument("--lot2", action="store_true")
    group.add_argument("--kappa2", metavar="NOTES_JSON")
    args = parser.parse_args(argv)
    proto2 = load_v2()
    if args.tune:
        result, name = _tune(proto2, *args.tune), None
    elif args.lock:
        result, name = _lock(proto2), "lock.json"
    elif args.lot2:
        result, name = _lot2(proto2), "lot2.json"
    else:
        result, name = _kappa2(proto2, args.kappa2), "kappa2.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if name:
        (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
