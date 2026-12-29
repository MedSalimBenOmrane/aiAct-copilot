"""Phase 3 : LLM × prompts sur des passages figés (préparation, sans appel payant).

- `--freeze` : fige, pour chaque question de dev, les passages réordonnés par Cohere Rerank
  3.5 (phase 2c) à partir du cache UNIQUEMENT (aucun appel à Bedrock : un passage absent du
  cache arrête la commande), puis garde les premiers passages entiers dans le budget de
  4 000 tokens (le même que la métrique de la phase 2). Tous les LLM liront exactement ces
  passages ; l'empreinte SHA-256 est vérifiée avant chaque essai.
- `--trial` : essai payant de contrôle, plafonné (`trial.budget_usd`) : 3 LLM × 2 prompts ×
  3 questions de dev (factuelle, classification, hors corpus), juge groupé compris.
- `--annotate RESULTATS.jsonl` : page HTML de notation à l'aveugle (30 réponses) + fichier clé.
- `--kappa ANNOTATIONS.json` : kappa de Cohen humain / juge.
- `--estimate` : estime le coût de la phase (génération et juge) pour chaque modèle du
  catalogue, à partir des passages figés et des hypothèses du YAML. Aucun appel.

Usage (depuis ai-system/) :
    uv run python -m aiact.evaluation.phase3 --freeze
    uv run python -m aiact.evaluation.phase3 --estimate
    uv run python -m aiact.evaluation.phase3 --trial
"""

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from aiact.config import AI_SYSTEM_ROOT
from aiact.domain.models import Chunk
from aiact.evaluation.answers import (
    citation_metrics,
    has_classification,
    parse_classification,
    refusal_kind,
)
from aiact.evaluation.phase2 import token_window

PROTOCOL_PATH = AI_SYSTEM_ROOT / "config" / "phase3_generation.yaml"
RUN_DIR = AI_SYSTEM_ROOT / "eval" / "runs" / "phase3"
PASSAGES_FILE = RUN_DIR / "passages_dev.json"
LOCK_PATH = PROTOCOL_PATH.with_suffix(".lock.json")


def load_protocol() -> dict[str, Any]:
    return yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))


def context_passages(ranked_ids: Sequence[str], cmap: Mapping[str, Chunk], budget: int) -> list:
    """Premiers passages entiers, dans l'ordre du reranker, dans le budget de tokens."""
    return token_window([cmap[i] for i in ranked_ids], budget, len(ranked_ids))


def format_passages(passages: Sequence[Chunk]) -> str:
    return "\n\n".join(f"[{i}] {p.text}" for i, p in enumerate(passages, start=1))


def build_user_prompt(template: str, question: str, passages: Sequence[Chunk]) -> str:
    return template.replace("{passages}", format_passages(passages)).replace("{question}", question)


def protocol_hash(proto: Mapping[str, Any]) -> str:
    return freeze_digest(proto)


def write_lock(proto: Mapping[str, Any], *, gold_hash: str, passages_sha256: str) -> dict:
    """Verrouille le protocole (avant tout appel de la campagne) ; refuse de réécrire un
    verrou existant pour un protocole différent."""
    current = {
        "protocol_hash": protocol_hash(proto),
        "gold_hash": gold_hash,
        "passages_sha256": passages_sha256,
    }
    if LOCK_PATH.exists():
        locked = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        if locked["protocol_hash"] != current["protocol_hash"]:
            raise RuntimeError("protocole déjà verrouillé avec un contenu différent")
        return locked
    current["locked_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    LOCK_PATH.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
    return current


def check_lock(proto: Mapping[str, Any]) -> dict:
    if not LOCK_PATH.exists():
        raise RuntimeError("protocole non verrouillé : lancer --lock et le commiter d'abord")
    locked = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if locked["protocol_hash"] != protocol_hash(proto):
        raise RuntimeError("protocole modifié depuis le verrouillage : arrêt")
    return locked


def freeze_digest(questions: Mapping[str, Any]) -> str:
    canonical = json.dumps(questions, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def estimate_answer_cost(n_in: float, n_out: float, in_mtok: float, out_mtok: float) -> float:
    return (n_in * in_mtok + n_out * out_mtok) / 1e6


def load_frozen() -> dict[str, Any]:
    """Passages figés, empreinte vérifiée contre le fichier et le YAML (si renseignée)."""
    data = json.loads(PASSAGES_FILE.read_text(encoding="utf-8"))
    digest = freeze_digest(data["questions"])
    expected = load_protocol()["context"].get("sha256")
    if digest != data["sha256"] or (expected and digest != expected):
        raise ValueError("passages figés modifiés : empreinte SHA-256 différente")
    return data


class _CacheOnly:
    """Fabrique qui interdit tout calcul : seul le cache de la phase 2c est lu."""

    def __init__(self, real: Any) -> None:
        self.real = real

    def chunk_map(self, chunking: str, size: int) -> Any:
        return self.real.chunk_map(chunking, size)

    def retriever(self, candidate: Any) -> Any:
        raise RuntimeError("recherche absente du cache : arrêt (aucun calcul en phase 3)")

    def reranker(self, name: str, task: str | None, embedding: str) -> Any:
        raise RuntimeError("reranking absent du cache : arrêt (aucun appel payant)")


def _freeze(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    from aiact.cache import JsonCache, resolve_cache_root
    from aiact.evaluation import phase2c
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split, verify_frozen
    from aiact.evaluation.phase2 import RealFactory, make_rerank_evaluator
    from aiact.evaluation.protocol import Candidate

    ctx = proto["context"]
    p2c = phase2c.load_protocol()
    cand = next(c for c in p2c["candidates"] if c["name"] == ctx["reranker"])
    params = phase2c.candidate_params(p2c, cand)
    factory = _CacheOnly(RealFactory(config))
    evaluate = make_rerank_evaluator(
        factory, ks=(10,), ndcg_k=10, cache=JsonCache(resolve_cache_root(config), "retrieval")
    )
    cmap = factory.chunk_map(params["chunking"], int(params["chunk_tokens"]))
    verify_frozen(GOLD_V1_PATH)
    questions: dict[str, Any] = {}
    for q in select_split(load_gold(GOLD_V1_PATH), proto["split"]):
        ranked = evaluate(Candidate(cand["name"], params), q, 0).extra["reranked_ids"]
        kept = context_passages(ranked, cmap, int(ctx["token_budget"]))
        questions[q.id] = {
            "question": q.question,
            "type": q.type,
            "passages": [
                {
                    "id": c.id,
                    "source": c.source,
                    "units": list(c.units),
                    "n_tokens": c.n_tokens,
                    "text": c.text,
                }
                for c in kept
            ],
        }
    out = {
        "reranker": cand["name"],
        "trio": p2c["trio"],
        "token_budget": int(ctx["token_budget"]),
        "split": proto["split"],
        "questions": questions,
        "sha256": freeze_digest(questions),
    }
    PASSAGES_FILE.parent.mkdir(parents=True, exist_ok=True)
    PASSAGES_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    sizes = [len(v["passages"]) for v in questions.values()]
    tokens = [sum(p["n_tokens"] for p in v["passages"]) for v in questions.values()]
    return {
        "questions": len(questions),
        "sha256": out["sha256"],
        "passages_median": statistics.median(sizes),
        "passages_min": min(sizes),
        "tokens_median": statistics.median(tokens),
        "tokens_max": max(tokens),
    }


def _estimate(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split

    count = create_token_counter(config["token_counter"])
    data = load_frozen()
    a = proto["cost_assumptions"]
    factor = float(a["tokenizer_factor"])
    gold = {q.id: q for q in select_split(load_gold(GOLD_V1_PATH), proto["split"])}
    prompts = proto["prompts"]
    n_q = len(data["questions"])
    gen_in = (
        statistics.mean(
            count(p["system"])
            + count(
                build_user_prompt(
                    proto["user_template"],
                    v["question"],
                    [Chunk(x["id"], x["text"], x["source"], x["n_tokens"]) for x in v["passages"]],
                )
            )
            for v in data["questions"].values()
            for p in prompts.values()
        )
        * factor
    )
    ctx = (
        statistics.mean(
            sum(x["n_tokens"] for x in v["passages"]) for v in data["questions"].values()
        )
        * factor
    )
    kp = statistics.mean(len(gold[i].key_points) for i in data["questions"])
    out_tok, think = float(a["answer_tokens"]), float(a["judge_reasoning_tokens"])
    claims = float(a["claims_per_answer"])
    # juge : extraction des affirmations + une vérification par affirmation (avec les
    # passages) + une vérification par élément attendu
    judge_in = (out_tok + 80) + claims * (ctx + 120) + kp * (out_tok + 80)
    judge_out = (claims * 15 + think) + claims * (10 + think) + kp * (10 + think)
    answers_per_model = n_q * len(prompts)
    rows = {}
    for m in proto["catalog"]:
        per = estimate_answer_cost(gen_in, out_tok, m["input_per_mtok"], m["output_per_mtok"])
        rows[m["name"]] = {
            "per_answer_usd": round(per, 5),
            "phase_usd": round(per * answers_per_model, 3),
        }
    judge = {}
    for m in proto["catalog"]:
        if m.get("judge_option"):
            per = estimate_answer_cost(
                judge_in, judge_out, m["input_per_mtok"], m["output_per_mtok"]
            )
            judge[m["name"]] = {
                "per_answer_usd": round(per, 5),
                "calibration_30_usd": round(per * 30, 3),
            }
    return {
        "questions": n_q,
        "prompts": len(prompts),
        "answers_per_model": answers_per_model,
        "generation_input_tokens": round(gen_in),
        "context_tokens": round(ctx),
        "key_points_mean": round(kp, 2),
        "judge_input_tokens_per_answer": round(judge_in),
        "judge_output_tokens_per_answer": round(judge_out),
        "generation": rows,
        "judge": judge,
    }


TRIAL_TYPES = ("factual", "classification", "out_of_corpus")


def trial_questions(questions: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Première question (ordre des identifiants) de chaque type de l'essai."""
    return [min(i for i, q in questions.items() if q["type"] == t) for t in TRIAL_TYPES]


def score_answer(
    text: str,
    passages: Sequence[Mapping[str, Any]],
    *,
    units: Sequence[str],
    qtype: str,
    expected_risk: Sequence[str],
    judge: Mapping[str, Any] | None,
    refusal_sentence: str,
    weights: Mapping[str, float],
) -> dict[str, Any]:
    """Mesures d'une réponse. Composite (questions du corpus seulement) : refus complet = 0 ;
    fidélité ou couverture absentes (None) comptées 0."""
    kind = refusal_kind(text, refusal_sentence)
    refused = kind == "full"
    in_corpus = bool(units)
    out: dict[str, Any] = {
        "refusal": kind,
        "refused": refused,
        "partial_refusal": kind == "partial",
        "correct_refusal": None if in_corpus else refused,  # hors corpus : refus complet seul
        "false_refusal": refused if in_corpus else None,
        # classification ajoutée alors que la question n'en demande pas (rapportée)
        "unrequested_classification": qtype != "classification" and has_classification(text),
    }
    if in_corpus and not refused:  # refus partiel : noté normalement
        out.update(citation_metrics(text, passages, units))
    if qtype == "classification":
        pred = parse_classification(text)
        out["classification"] = pred
        out["classification_correct"] = bool(expected_risk) and pred == expected_risk[0]
    if judge is not None:
        out["faithfulness"], out["coverage"] = judge.get("faithfulness"), judge.get("coverage")
    if not in_corpus:
        out["composite"] = None
    elif refused:
        out["composite"] = 0.0
    elif judge is None:
        out["composite"] = None
    else:
        out["composite"] = sum(w * float(out.get(k) or 0.0) for k, w in weights.items())
    return out


def build_llm(entry: Mapping[str, Any], *, ledger: Any, count: Any, **settings: Any) -> Any:
    """LLM Bedrock d'une entrée du catalogue : bedrock-runtime (Converse) ou bedrock-mantle."""
    from aiact.adapters.llm.bedrock import BedrockLLM, LLMSpec, make_client
    from aiact.adapters.llm.mantle import MantleLLM, make_transport

    spec = LLMSpec(
        entry["name"],
        entry["model_id"],
        entry["region"],
        float(entry["input_per_mtok"]),
        float(entry["output_per_mtok"]),
    )
    if entry.get("endpoint") == "mantle":
        return MantleLLM(
            spec, make_transport(entry["region"]), count=count, ledger=ledger, **settings
        )
    return BedrockLLM(spec, make_client(entry["region"]), count=count, ledger=ledger, **settings)


def _cached(llm: Any, cache: Any, entry: Mapping[str, Any], settings: Mapping[str, Any]) -> Any:
    from aiact.adapters.llm.cached import CachedLLM

    params = {
        "region": entry["region"],
        "endpoint": entry.get("endpoint", "runtime"),
        **{k: v for k, v in settings.items()},
    }
    return CachedLLM(llm, cache, model_id=entry["model_id"], params=params)


def _trial(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    data = load_frozen()
    qids = trial_questions(data["questions"])
    return _generate(config, proto, qids, float(proto["trial"]["budget_usd"]), "trial.jsonl")


def _run(config: dict[str, Any], proto: dict[str, Any]) -> dict[str, Any]:
    """Campagne complète (80 questions de dev) ; exige le protocole verrouillé. Ne renvoie
    aucun score : coût, nombre de réponses et erreurs seulement."""
    check_lock(proto)
    data = load_frozen()
    out = _generate(
        config, proto, sorted(data["questions"]), float(proto["budget_usd"]), "results.jsonl"
    )
    rows = [
        json.loads(line) for line in (RUN_DIR / "results.jsonl").read_text("utf-8").splitlines()
    ]
    errors = [
        {k: r.get(k) for k in ("model", "prompt", "question_id", "error", "judge_error")}
        for r in rows
        if r.get("error") or r.get("judge_error")
    ]
    return {
        "answers": len(rows),
        "errors": errors,
        "cost_usd": out["trial_usd"],
        "ledger_total_usd": out["ledger_total_usd"],
        "file": out["file"],
    }


def _generate(
    config: dict[str, Any], proto: dict[str, Any], qids: Sequence[str], cap: float, name: str
) -> dict[str, Any]:
    from aiact.adapters.reranking.bedrock import BudgetExceededError, CostLedger
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.cache import JsonCache, resolve_cache_root
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split
    from aiact.evaluation.judge import GroupedJudge, JudgeParseError

    count = create_token_counter(config["token_counter"])
    data = load_frozen()
    gold = {q.id: q for q in select_split(load_gold(GOLD_V1_PATH), proto["split"])}
    catalog = {m["name"]: m for m in proto["catalog"]}
    path = RUN_DIR / "cost_ledger.jsonl"
    spent = CostLedger(path, limit_usd=0).total()
    # plafond de la phase (registre cumulé) et, pour l'essai, plafond propre à l'essai
    limit = (
        float(proto["budget_usd"])
        if cap >= float(proto["budget_usd"])
        else min(float(proto["budget_usd"]), spent + cap)
    )
    ledger = CostLedger(path, limit_usd=limit)
    cache = JsonCache(resolve_cache_root(config), "llm")
    gen = proto["generation"]
    jcfg = proto["judge"]
    jentry = catalog[jcfg["model"]]
    jset = {"temperature": jcfg["temperature"], "max_tokens": int(jcfg["max_tokens"])}
    judge_llm = _cached(build_llm(jentry, ledger=ledger, count=count, **jset), cache, jentry, jset)
    judge = GroupedJudge(judge_llm)
    weights = {k: float(v) for k, v in proto["composite"].items()}
    rows = []
    for cand in proto["candidates"]:
        entry = catalog[cand["catalog"]]
        settings = {
            "temperature": gen["temperature"],
            "max_tokens": int(gen["max_tokens"]),
            "additional_fields": cand.get("additional_fields") or None,
        }
        llm = _cached(
            build_llm(entry, ledger=ledger, count=count, **settings), cache, entry, settings
        )
        for pname, prompt in proto["prompts"].items():
            for qid in qids:
                q, g = data["questions"][qid], gold[qid]
                chunks = [
                    Chunk(x["id"], x["text"], x["source"], x["n_tokens"], tuple(x["units"]))
                    for x in q["passages"]
                ]
                user = build_user_prompt(proto["user_template"], q["question"], chunks)
                try:
                    answer = llm.generate(prompt["system"], user)
                except BudgetExceededError:
                    raise
                except Exception as e:  # erreur d'API : notée, la reprise relit le cache
                    rows.append(
                        {
                            "model": cand["name"],
                            "prompt": pname,
                            "question_id": qid,
                            "type": g.type,
                            "error": f"{type(e).__name__}: {e}"[:500],
                        }
                    )
                    continue
                meta = dict(llm.last_meta)
                verdict, jmeta, jerror = None, None, None
                if refusal_kind(answer.text, proto["refusal_sentence"]) != "full":
                    try:
                        verdict = judge.evaluate(
                            answer.text, [c.text for c in chunks], list(g.key_points)
                        )
                    except BudgetExceededError:
                        raise
                    except (JudgeParseError, Exception) as e:
                        jerror = f"{type(e).__name__}: {e}"[:500]
                    jmeta = dict(judge_llm.last_meta)
                metrics = score_answer(
                    answer.text,
                    q["passages"],
                    units=g.units,
                    qtype=g.type,
                    expected_risk=g.expected_risk,
                    judge=verdict,
                    refusal_sentence=proto["refusal_sentence"],
                    weights=weights,
                )
                rows.append(
                    {
                        "model": cand["name"],
                        "prompt": pname,
                        "question_id": qid,
                        "type": g.type,
                        "answer": answer.text,
                        "input_tokens": answer.input_tokens,
                        "output_tokens": answer.output_tokens,
                        **meta,
                        "metrics": metrics,
                        "judge": verdict,
                        "judge_meta": jmeta,
                        "judge_error": jerror,
                    }
                )
    out_path = RUN_DIR / name
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    return {
        "rows": len(rows),
        "questions": qids,
        "ledger_total_usd": round(ledger.total(), 5),
        "trial_usd": round(ledger.total() - spent, 5),
        "file": str(out_path),
    }


def _lock(proto: dict[str, Any]) -> dict[str, Any]:
    from aiact.evaluation.gold import (
        GOLD_V1_PATH,
        gold_hash,
        load_gold,
        select_split,
        verify_frozen,
    )

    verify_frozen(GOLD_V1_PATH)
    data = load_frozen()
    dev = select_split(load_gold(GOLD_V1_PATH), proto["split"])
    return write_lock(proto, gold_hash=gold_hash(dev), passages_sha256=data["sha256"])


def _annotate(proto: dict[str, Any], results: str) -> dict[str, Any]:
    from aiact.evaluation.annotation import dumps, render_html, select_items
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split

    data = load_frozen()
    gold = {q.id: q for q in select_split(load_gold(GOLD_V1_PATH), proto["split"])}
    lines = Path(results).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    answers = [
        {
            **r,
            "question": data["questions"][r["question_id"]]["question"],
            "passages": data["questions"][r["question_id"]]["passages"],
            "key_points": list(gold[r["question_id"]].key_points),
            "judge": r.get("judge") or {},
        }
        for r in rows
    ]
    items, key = select_items(answers, per_model=10, seed=int(proto["rule"]["seed"]))
    folder = RUN_DIR / "annotation"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "annoter.html").write_text(render_html(items), "utf-8")
    (folder / "cle_ne_pas_ouvrir.json").write_text(dumps(key), "utf-8")
    return {"items": len(items), "page": str(folder / "annoter.html")}


def _kappa(proto: dict[str, Any], annotations: str) -> dict[str, Any]:
    from aiact.evaluation.annotation import kappa_report

    key = json.loads((RUN_DIR / "annotation" / "cle_ne_pas_ouvrir.json").read_text("utf-8"))
    human = json.loads(Path(annotations).read_text(encoding="utf-8"))
    return kappa_report(human, key, min_kappa=float(proto["judge"]["calibration"]["min_kappa"]))


def main(argv: list[str] | None = None) -> int:
    from aiact.config import load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--estimate", action="store_true")
    group.add_argument("--trial", action="store_true")
    group.add_argument("--lock", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--annotate", metavar="RESULTATS_JSONL")
    group.add_argument("--kappa", metavar="ANNOTATIONS_JSON")
    args = parser.parse_args(argv)
    config, proto = load_config(), load_protocol()
    if args.freeze:
        result, name = _freeze(config, proto), "freeze.json"
    elif args.lock:
        result, name = _lock(proto), "lock.json"
    elif args.run:
        result, name = _run(config, proto), "run_summary.json"
    elif args.trial:
        result, name = _trial(config, proto), "trial_summary.json"
    elif args.annotate:
        result, name = _annotate(proto, args.annotate), "annotate.json"
    elif args.kappa:
        result, name = _kappa(proto, args.kappa), "kappa.json"
    else:
        result, name = _estimate(config, proto), "estimate.json"
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / name).write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
