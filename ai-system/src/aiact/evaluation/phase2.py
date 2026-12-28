"""Phase 2 : rerankers sur les trios figés en phase 1 (ADR-001), « aucun » compris.

Chaque candidat = un trio (découpage, embedding, recherche dense) + un reranker.
Le reranker reçoit une fenêtre de TEXTE de même taille pour chaque trio : les
premiers passages de la recherche tant que leur total reste sous `rerank_tokens`
(passages entiers, au plus `rerank_max` = 200) ; il les réordonne ; les métriques
(mêmes que la phase 1 : composite, budget de 4000 tokens) portent sur la liste
réordonnée.

Caches : la recherche (clé : trio, question, k) est partagée par les quatre
rerankers d'un trio ; le reranking est mis en cache par (modèle, révision,
instruction, découpage, question, passages). Latences d'origine comprises.

Commandes (depuis ai-system/) :
    uv run python -m aiact.evaluation.phase2 --ceiling   # rappel article @20/50/100 sans reranker
    uv run python -m aiact.evaluation.phase2 --probe     # troncatures, VRAM, lots, contrôles
    uv run python -m aiact.evaluation.phase2 --run       # verrouille et lance la phase (dev)
"""

import gc
import json
import math
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from aiact.cache import JsonCache
from aiact.domain.models import Chunk, ScoredChunk
from aiact.domain.ports import Retriever
from aiact.evaluation.gold import GoldQuestion
from aiact.evaluation.metrics import recall_at_k, retrieval_scores
from aiact.evaluation.protocol import Candidate
from aiact.evaluation.runner import Evaluate, QuestionResult

TRIO_KEYS = ("chunking", "chunk_tokens", "embedding", "method", "task")
VRAM_LIMIT_GB = 3.5  # hors contexte CUDA, reranker + embedding chargés ensemble (consigne phase 2)


class RerankerLike(Protocol):
    def rerank(self, query: str, chunks: list[ScoredChunk], top_n: int) -> list[ScoredChunk]: ...


class Phase2Factory(Protocol):
    def retriever(self, candidate: Candidate) -> Retriever: ...

    def reranker(self, name: str, task: str | None, embedding: str) -> RerankerLike: ...

    def chunk_map(self, chunking: str, size: int) -> dict[str, Chunk]: ...


def trio_of(candidate: Candidate) -> Candidate:
    return Candidate("trio", {k: candidate.params[k] for k in TRIO_KEYS})


def make_rerank_evaluator(
    factory: Phase2Factory,
    *,
    ks: Sequence[int],
    ndcg_k: int,
    token_budgets: Sequence[int] = (),
    cache: JsonCache | None = None,
) -> Evaluate:
    def cached(key: dict[str, Any], compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        return compute() if cache is None else cache.get_or_compute(key, compute)

    def evaluate(candidate: Candidate, question: GoldQuestion, rep: int) -> QuestionResult:
        p = candidate.params
        k = int(p["rerank_max"])
        trio = trio_of(candidate)
        cmap = factory.chunk_map(p["chunking"], int(p["chunk_tokens"]))

        def retrieve() -> dict[str, Any]:
            retriever = factory.retriever(trio)
            start = time.perf_counter()
            results = retriever.retrieve(question.question, k)
            latency = time.perf_counter() - start
            return {
                "ids": [r.chunk.id for r in results],
                "scores": [r.score for r in results],
                "latency": latency,
            }

        found = cached(retrieve_key(trio, question.question, k), retrieve)
        keep = len(token_window([cmap[i] for i in found["ids"]], int(p["rerank_tokens"]), k))
        found = {
            "ids": found["ids"][:keep],
            "scores": found["scores"][:keep],
            "latency": found["latency"],
        }
        name = p["reranker"]
        if name == "none":
            ranked = {"ids": found["ids"], "latency": 0.0}
        else:
            task = p.get("rerank_task")

            def rerank() -> dict[str, Any]:
                reranker = factory.reranker(name, task, p["embedding"])
                scored = [
                    ScoredChunk(cmap[i], s)
                    for i, s in zip(found["ids"], found["scores"], strict=True)
                ]
                start = time.perf_counter()
                out = reranker.rerank(question.question, scored, len(scored))
                latency = time.perf_counter() - start
                # reranker cloud : durée des appels réussis (attentes de quota exclues)
                latency = float(getattr(reranker, "last_latency", latency))
                return {
                    "ids": [s.chunk.id for s in out],
                    "scores": [s.score for s in out],
                    "latency": latency,
                    "cost": float(getattr(reranker, "last_cost", 0.0)),  # USD (cloud)
                }

            ranked = cached(rerank_key(p, question.question, found["ids"]), rerank)
        chunks = [cmap[i] for i in ranked["ids"]]
        metrics = retrieval_scores(
            chunks, question.units, ks=ks, ndcg_k=ndcg_k, token_budgets=token_budgets
        )
        return QuestionResult(
            metrics=metrics,
            cost=float(ranked.get("cost", 0.0)),
            latency=found["latency"] + ranked["latency"],
            extra={
                "reranked_ids": list(ranked["ids"]),
                "retrieve_latency": found["latency"],
                "rerank_latency": ranked["latency"],
            },
        )

    return evaluate


def retrieve_key(trio: Candidate, question: str, k: int) -> dict[str, Any]:
    """Clé du cache de recherche (partagée par les rerankers d'un trio)."""
    return {
        "stage": "phase2_retrieve",
        "config_hash": trio.config_hash,
        "question": question,
        "k": k,
    }


def rerank_key(params: Mapping[str, Any], question: str, ids: Sequence[str]) -> dict[str, Any]:
    """Clé du cache de reranking : modèle, révision, instruction, découpage, passages."""
    name = params["reranker"]
    timing = {"timing": "successful_call_only"} if _model_key(name).startswith("bedrock:") else {}
    return {
        **timing,
        "stage": "phase2_rerank",
        "reranker": name,
        "model": _model_key(name),
        "task": params.get("rerank_task"),
        "chunking": params["chunking"],
        "chunk_tokens": params["chunk_tokens"],
        "question": question,
        "ids": list(ids),
    }


def _model_key(name: str) -> str:
    from aiact.adapters.reranking.bedrock import BEDROCK_RERANKERS
    from aiact.adapters.reranking.cross_encoder import RERANKER_MODELS

    spec = RERANKER_MODELS.get(name)
    if spec:
        return f"{spec.model_id}@{spec.revision}"
    cloud = BEDROCK_RERANKERS.get(name)
    return f"bedrock:{cloud.model_id}" if cloud else name


def token_window(chunks: Sequence[Chunk], tokens: int, max_n: int) -> list[Chunk]:
    """Premiers passages entiers dont le total reste <= `tokens`, au plus `max_n`."""
    out: list[Chunk] = []
    total = 0
    for c in chunks[:max_n]:
        if total + c.n_tokens > tokens:
            break
        out.append(c)
        total += c.n_tokens
    return out


def rerank_window_tokens(
    retriever: Retriever, questions: Sequence[GoldQuestion], *, top: int = 50
) -> int:
    """Taille médiane (tokens) des `top` premiers passages, arrondie au millier."""
    totals = [sum(r.chunk.n_tokens for r in retriever.retrieve(q.question, top)) for q in questions]
    return math.floor(statistics.median(totals) / 1000 + 0.5) * 1000


def window_ceiling(
    retriever: Retriever, questions: Sequence[GoldQuestion], *, tokens: int, max_n: int
) -> dict[str, float]:
    """Rappel article de la fenêtre entière : le plafond d'un reranker de cette fenêtre."""
    recalls, sizes = [], []
    for q in questions:
        if not q.units:
            continue
        window = token_window(
            [r.chunk for r in retriever.retrieve(q.question, max_n)], tokens, max_n
        )
        sizes.append(len(window))
        recalls.append(recall_at_k(window, q.units, len(window), "article"))
    return {
        "article_recall@window": statistics.fmean(recalls),
        "median_passages": statistics.median(sizes),
    }


def ceiling_recalls(
    retriever: Retriever, questions: Sequence[GoldQuestion], *, ks: Sequence[int]
) -> dict[str, float]:
    """Rappel article à k sans reranker : le plafond d'un reranker des k premiers passages."""
    rows = [
        retrieval_scores(
            [r.chunk for r in retriever.retrieve(q.question, max(ks))], q.units, ks=ks, ndcg_k=1
        )
        for q in questions
        if q.units
    ]
    return {
        f"article_recall@{k}": statistics.fmean(r[f"article_recall@{k}"] for r in rows) for k in ks
    }


@dataclass(frozen=True)
class ControlPair:
    query: str
    good: str  # unité qui répond
    bad: str  # unité sans rapport


CONTROL_PAIRS = (
    ControlPair(
        "Qu'est-ce qu'un système d'IA au sens du règlement ?", "AIA:art3(1)", "RGPD:art33(1)"
    ),
    ControlPair("Qu'est-ce qu'une donnée à caractère personnel ?", "RGPD:art4(1)", "AIA:art99(3)"),
    ControlPair(
        "Dans quel délai faut-il notifier une violation de données à l'autorité de contrôle ?",
        "RGPD:art33(1)",
        "AIA:art3(1)",
    ),
    ControlPair(
        "La notation sociale des personnes par un système d'IA est-elle interdite ?",
        "AIA:art5(1)(c)",
        "RGPD:art4(1)",
    ),
    ControlPair(
        "Quel est le montant maximal des amendes pour les pratiques d'IA interdites ?",
        "AIA:art99(3)",
        "AIA:art5(1)(c)",
    ),
)


def control_check(
    score: Callable[[str, list[str]], list[float]], texts: Mapping[str, str]
) -> list[dict[str, Any]]:
    """Le bon passage doit obtenir un meilleur score que le passage sans rapport."""
    out = []
    for p in CONTROL_PAIRS:
        good, bad = score(p.query, [texts[p.good], texts[p.bad]])
        out.append(
            {
                "query": p.query,
                "good": p.good,
                "bad": p.bad,
                "score_good": good,
                "score_bad": bad,
                "passed": good > bad,
            }
        )
    return out


def footprints(spec: Any, probe: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """VRAM au pic à la requête (embedding + reranker chargés), mesurée par --probe."""
    return {
        c.name: {
            "peak_vram_gb": float(probe["query_time"][c.params["embedding"]][c.params["reranker"]])
        }
        for c in spec.candidates
    }


# --------------------------------------------------------------------------- réel


def rerank_batch(config: Mapping[str, Any], embedding: str, reranker: str) -> int:
    """Lot du reranker quand il est chargé avec cet embedding (hardware.rerank_batch_size)."""
    return int(config["hardware"]["rerank_batch_size"][embedding][reranker])


class RealFactory:
    """Un seul embedding et un seul reranker chargés à la fois (machine finale : 4 Go)."""

    def __init__(self, config: dict[str, Any]) -> None:
        from aiact.adapters.chunking.legal import load_corpus
        from aiact.adapters.tokens.tiktoken_counter import create_token_counter
        from aiact.evaluation.gold import UNITS_PATH
        from aiact.evaluation.phase1 import RetrieverFactory, real_loader
        from aiact.hardware import HardwareConfig

        self.hardware = HardwareConfig.from_config(config)
        self.config = config
        self.retrievers = RetrieverFactory(
            load_corpus(UNITS_PATH),
            create_token_counter(config["token_counter"]),
            load_embedder=real_loader(config),
        )
        self._reranker: tuple[tuple[str, str | None], Any] | None = None
        self._maps: dict[tuple[str, int], dict[str, Chunk]] = {}

    def retriever(self, candidate: Candidate) -> Retriever:
        name = candidate.params["embedding"]
        for other in [e for e in self.retrievers.embedders if e != name]:
            del self.retrievers.embedders[other]
            _free()
        return self.retrievers(candidate)

    def reranker(self, name: str, task: str | None, embedding: str) -> RerankerLike:
        from aiact.adapters.reranking.cross_encoder import (
            RERANKER_MODELS,
            CrossEncoderReranker,
            load_reranker_model,
        )

        if self._reranker is None or self._reranker[0] != (name, task):
            self._reranker = None
            _free()
            spec = RERANKER_MODELS[name]
            rr = CrossEncoderReranker(
                spec,
                load_reranker_model(spec, self.hardware),
                batch_size=1,
                task=task,
            )
            rr.scores("échauffement", ["passage d'échauffement"] * 2)  # hors mesure de latence
            self._reranker = ((name, task), rr)
        rr = self._reranker[1]
        rr.batch_size = rerank_batch(self.config, embedding, name)  # lot mesuré pour ce couple
        return rr

    def chunk_map(self, chunking: str, size: int) -> dict[str, Chunk]:
        if (chunking, size) not in self._maps:
            self._maps[(chunking, size)] = {
                c.id: c for c in self.retrievers.chunks_for(chunking, size)
            }
        return self._maps[(chunking, size)]


def _free() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover
        pass


def _spec() -> Any:
    from aiact.config import AI_SYSTEM_ROOT
    from aiact.evaluation.protocol import load_phase

    return load_phase(AI_SYSTEM_ROOT / "config" / "phase2_reranking.yaml")


def _dev_questions() -> list[GoldQuestion]:
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, select_split, verify_frozen

    verify_frozen(GOLD_V1_PATH)
    return select_split(load_gold(GOLD_V1_PATH), "dev")


def _trios(spec: Any) -> dict[str, Candidate]:
    out: dict[str, Candidate] = {}
    for c in spec.candidates:
        out.setdefault(f"{c.params['chunking']}__{c.params['embedding']}", trio_of(c))
    return out


def _ceiling(config: dict[str, Any]) -> dict[str, Any]:
    from aiact.config import AI_SYSTEM_ROOT
    from aiact.evaluation.tracking import MlflowTracker

    spec, questions = _spec(), _dev_questions()
    factory = RealFactory(config)
    trios = _trios(spec)
    reference = trios["fixed__e5-large-instruct"]
    tokens = rerank_window_tokens(factory.retriever(reference), questions)
    result = {}
    for name, trio in trios.items():
        retriever = factory.retriever(trio)
        result[name] = {
            **ceiling_recalls(retriever, questions, ks=(20, 50, 100)),
            **window_ceiling(retriever, questions, tokens=tokens, max_n=200),
        }
    tracker = MlflowTracker(
        AI_SYSTEM_ROOT / config["tracking"]["db"], AI_SYSTEM_ROOT / config["tracking"]["artifacts"]
    )
    for name, recalls in result.items():
        tracker.log_run(
            "phase2_ceiling",
            name,
            params={"split": "dev", "reranker": "none"},
            tags={"role": "ceiling"},
            artifacts={"ceiling.json": recalls},
            metrics=recalls,
        )
    return {
        "split": "dev",
        "n_questions": sum(1 for q in questions if q.units),
        "rerank_tokens": tokens,
        "rerank_max": 200,
        "ceiling": result,
    }


def _probe(config: dict[str, Any]) -> dict[str, Any]:
    """Troncatures (paires réelles du top 50 dev), VRAM seul et avec l'embedding, contrôles."""
    import torch

    from aiact.adapters.embedding.sentence_transformer import EMBEDDING_MODELS, load_model
    from aiact.adapters.reranking.cross_encoder import (
        RERANKER_MODELS,
        CrossEncoderReranker,
        load_reranker_model,
    )
    from aiact.cache import resolve_cache_root
    from aiact.config import AI_SYSTEM_ROOT
    from aiact.evaluation.gold import load_unit_texts
    from aiact.evaluation.model_probe import choose_batch
    from aiact.evaluation.tracking import MlflowTracker

    spec, questions = _spec(), _dev_questions()
    window_tokens = int(spec.candidates[0].params["rerank_tokens"])
    window_max = int(spec.candidates[0].params["rerank_max"])
    hardware_batch = int(config["hardware"]["batch_size"])
    factory = RealFactory(config)
    cache = JsonCache(resolve_cache_root(config), "retrieval")
    evaluate = make_rerank_evaluator(factory, ks=(10,), ndcg_k=10, cache=cache)
    pairs: list[tuple[str, str]] = []
    for name, trio in _trios(spec).items():
        cand = Candidate(
            name,
            {
                **trio.params,
                "reranker": "none",
                "rerank_tokens": window_tokens,
                "rerank_max": window_max,
            },
        )
        cmap = factory.chunk_map(trio.params["chunking"], int(trio.params["chunk_tokens"]))
        for q in questions:
            ids = evaluate(cand, q, 0).extra["reranked_ids"]
            pairs += [(q.question, cmap[i].text) for i in ids]
    factory.retrievers.embedders.clear()
    _free()
    task = spec.candidates[0].params["task"]
    texts = load_unit_texts()
    embeddings = sorted({c.params["embedding"] for c in spec.candidates})
    by_len: list[tuple[str, str]] = []

    def peak(run: Callable[[], Any]) -> float:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        run()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_reserved() / 1024**3

    query_time: dict[str, dict[str, float]] = {e: {} for e in embeddings}
    for e in embeddings:  # « aucun » : l'embedding seul, encodage des requêtes
        emb = load_model(EMBEDDING_MODELS[e], factory.hardware)
        query_time[e]["none"] = round(
            peak(
                lambda emb=emb: emb.encode(
                    [q.question for q in questions[:hardware_batch]], batch_size=hardware_batch
                )
            ),
            3,
        )
        del emb
        _free()

    models: dict[str, Any] = {}
    for name, rspec in RERANKER_MODELS.items():
        rtask = task if rspec.instruction else None
        model = load_reranker_model(rspec, factory.hardware)
        tok = model.tokenizer
        max_len = int(model.max_length or tok.model_max_length)
        overhead = 0
        if rspec.instruction:  # gabarit officiel : système + instruction + balises
            overhead = len(
                tok(_QWEN_TEMPLATE.format(task=rtask), add_special_tokens=False)["input_ids"]
            )
        lengths = [
            len(tok(q, d, add_special_tokens=True)["input_ids"]) + overhead for q, d in pairs
        ]
        truncated = sum(n > max_len for n in lengths)
        order = sorted(range(len(pairs)), key=lambda i: -lengths[i])
        by_len = [pairs[i] for i in order[:50]]
        rr = CrossEncoderReranker(rspec, model, batch_size=hardware_batch, task=rtask)

        def measure(batch: int, rr: Any = rr, by_len: list = by_len) -> float:
            rr.batch_size = batch
            return peak(lambda: rr.scores(by_len[0][0], [d for _, d in by_len]))

        alone_batch, alone_peak = choose_batch(
            measure, start=hardware_batch, limit_gb=VRAM_LIMIT_GB
        )
        controls = control_check(lambda q, ts, rr=rr: rr.scores(q, ts), texts)
        with_emb: dict[str, Any] = {}
        for e in embeddings:
            emb = load_model(EMBEDDING_MODELS[e], factory.hardware)

            def both(batch: int, rr: Any = rr, emb: Any = emb, by_len: list = by_len) -> float:
                rr.batch_size = batch
                return peak(
                    lambda: (
                        emb.encode([by_len[0][0]]),
                        rr.scores(by_len[0][0], [d for _, d in by_len]),
                    )
                )

            b, pk = choose_batch(both, start=hardware_batch, limit_gb=VRAM_LIMIT_GB)
            sequential = b is None
            if sequential:  # chargés l'un après l'autre : pic = max des deux
                pk = max(query_time[e]["none"], alone_peak)
            with_emb[e] = {"batch_size": b, "peak_vram_gb": round(pk, 3), "sequential": sequential}
            query_time[e][name] = round(pk, 3)
            del emb
            _free()
        models[name] = {
            "model_id": rspec.model_id,
            "revision": rspec.revision,
            "license": rspec.license,
            "max_length": max_len,
            "pairs": len(pairs),
            "truncated": truncated,
            "max_pair_tokens": max(lengths),
            "alone": {"batch_size": alone_batch, "peak_vram_gb": round(alone_peak, 3)},
            "with_embedding": with_emb,
            "controls": controls,
            "controls_passed": sum(r["passed"] for r in controls),
        }
        if rspec.instruction:
            models[name]["official_format_check"] = _qwen_official_check(rr, rspec, texts, rtask)
        del rr, model
        _free()
    result = {
        "device": torch.cuda.get_device_name(0),
        "precision": factory.hardware.precision,
        "vram_limit_gb": VRAM_LIMIT_GB,
        "batch_start": hardware_batch,
        "peak_definition": "torch.cuda.max_memory_reserved, poids compris, sans contexte CUDA",
        "models": models,
        "query_time": query_time,
    }
    out = AI_SYSTEM_ROOT / "eval" / "runs" / "phase2_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    tracker = MlflowTracker(
        AI_SYSTEM_ROOT / config["tracking"]["db"], AI_SYSTEM_ROOT / config["tracking"]["artifacts"]
    )
    for name, m in models.items():
        tracker.log_run(
            "phase2_probe",
            name,
            params={"revision": m["revision"], "max_length": m["max_length"]},
            tags={"role": "probe"},
            artifacts={"probe.json": m},
            metrics={
                "truncated": m["truncated"],
                "controls_passed": m["controls_passed"],
                "alone_peak_vram_gb": m["alone"]["peak_vram_gb"],
            },
        )
    return result


_QWEN_TEMPLATE = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n<Instruct>: {task}\n<Query>: \n<Document>: "
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


def _qwen_official_check(
    rr: Any, rspec: Any, texts: Mapping[str, str], task: str
) -> dict[str, Any]:
    """Compare l'intégration CrossEncoder au code de référence du dépôt Qwen (transformers)."""
    import math

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        rspec.model_id, revision=rspec.revision, padding_side="left"
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            rspec.model_id, revision=rspec.revision, torch_dtype=torch.float16
        )
        .cuda()
        .eval()
    )
    prefix = _QWEN_TEMPLATE.split("<Instruct>")[0]
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    diffs = []
    for p in CONTROL_PAIRS:
        docs = [texts[p.good], texts[p.bad]]
        ce = [1 / (1 + math.exp(-s)) for s in rr.scores(p.query, docs)]
        for d, ce_prob in zip(docs, ce, strict=True):
            text = prefix + f"<Instruct>: {task}\n<Query>: {p.query}\n<Document>: {d}" + suffix
            ids = tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = model(**ids).logits[0, -1, [no, yes]].float()
            ref = torch.softmax(logits, dim=0)[1].item()
            diffs.append(abs(ref - ce_prob))
    del model
    _free()
    return {"max_abs_prob_diff": round(max(diffs), 4), "n": len(diffs)}


def _run(config: dict[str, Any]) -> dict[str, Any]:
    from aiact.cache import resolve_cache_root
    from aiact.config import AI_SYSTEM_ROOT
    from aiact.evaluation.gold import GOLD_V1_PATH, load_gold, verify_frozen
    from aiact.evaluation.runner import PhaseRunner
    from aiact.evaluation.tracking import MlflowTracker

    verify_frozen(GOLD_V1_PATH)
    spec = _spec()
    if spec.split != "dev":
        raise ValueError("la phase 2 se lance sur dev")
    probe = json.loads((AI_SYSTEM_ROOT / "eval" / "runs" / "phase2_probe.json").read_text("utf-8"))
    factory = RealFactory(config)
    budget = int(spec.candidates[0].params["token_budget"])
    runner = PhaseRunner(
        spec,
        load_gold(GOLD_V1_PATH),  # le lanceur ne garde que dev ; test refusé sans allow_test
        make_rerank_evaluator(
            factory,
            ks=(10, 20),
            ndcg_k=10,
            token_budgets=(budget,),
            cache=JsonCache(resolve_cache_root(config), "retrieval"),
        ),
        run_dir=AI_SYSTEM_ROOT / config["tracking"]["runs_dir"] / spec.phase,
        tracker=MlflowTracker(
            AI_SYSTEM_ROOT / config["tracking"]["db"],
            AI_SYSTEM_ROOT / config["tracking"]["artifacts"],
        ),
        footprint=footprints(spec, probe),
    )
    report = runner.run()
    return {
        "winner": report.decision.winner,
        "tied": list(report.decision.tied),
        "reason": report.decision.reason,
    }


def main(argv: list[str] | None = None) -> int:
    from aiact.config import load_config

    args = sys.argv[1:] if argv is None else argv
    config = load_config()
    commands = {"--ceiling": _ceiling, "--probe": _probe, "--run": _run}
    if len(args) != 1 or args[0] not in commands:
        print("usage : python -m aiact.evaluation.phase2 --ceiling | --probe | --run")
        return 2
    print(json.dumps(commands[args[0]](config), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
