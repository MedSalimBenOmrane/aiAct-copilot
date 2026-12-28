"""Phase 3 : LLM × prompts sur des passages figés (préparation, sans appel payant).

- `--freeze` : fige, pour chaque question de dev, les passages réordonnés par Cohere Rerank
  3.5 (phase 2c) à partir du cache UNIQUEMENT (aucun appel à Bedrock : un passage absent du
  cache arrête la commande), puis garde les premiers passages entiers dans le budget de
  4 000 tokens (le même que la métrique de la phase 2). Tous les LLM liront exactement ces
  passages ; l'empreinte SHA-256 est vérifiée avant chaque essai.
- `--estimate` : estime le coût de la phase (génération et juge) pour chaque modèle du
  catalogue, à partir des passages figés et des hypothèses du YAML. Aucun appel.

Usage (depuis ai-system/) :
    uv run python -m aiact.evaluation.phase3 --freeze
    uv run python -m aiact.evaluation.phase3 --estimate
"""

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import yaml

from aiact.config import AI_SYSTEM_ROOT
from aiact.domain.models import Chunk
from aiact.evaluation.phase2 import token_window

PROTOCOL_PATH = AI_SYSTEM_ROOT / "config" / "phase3_generation.yaml"
RUN_DIR = AI_SYSTEM_ROOT / "eval" / "runs" / "phase3"
PASSAGES_FILE = RUN_DIR / "passages_dev.json"
_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def load_protocol() -> dict[str, Any]:
    return yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))


def context_passages(ranked_ids: Sequence[str], cmap: Mapping[str, Chunk], budget: int) -> list:
    """Premiers passages entiers, dans l'ordre du reranker, dans le budget de tokens."""
    return token_window([cmap[i] for i in ranked_ids], budget, len(ranked_ids))


def format_passages(passages: Sequence[Chunk]) -> str:
    return "\n\n".join(f"[{i}] {p.text}" for i, p in enumerate(passages, start=1))


def build_user_prompt(template: str, question: str, passages: Sequence[Chunk]) -> str:
    return template.replace("{passages}", format_passages(passages)).replace("{question}", question)


def parse_citations(text: str) -> list[int]:
    """Numéros d'extraits cités ([2], [1][3], [2, 4]), dans l'ordre d'apparition."""
    return [int(n) for g in _CITATION.findall(text) for n in re.split(r"\s*[,;]\s*", g)]


def is_refusal(text: str, sentence: str) -> bool:
    return text.strip().lower().startswith(sentence.strip().lower())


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


def main(argv: list[str] | None = None) -> int:
    from aiact.config import load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--estimate", action="store_true")
    args = parser.parse_args(argv)
    config, proto = load_config(), load_protocol()
    result = _freeze(config, proto) if args.freeze else _estimate(config, proto)
    name = "freeze.json" if args.freeze else "estimate.json"
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / name).write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
