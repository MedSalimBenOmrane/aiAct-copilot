"""Phase 1 : découpage × embeddings × méthode de recherche, recherche seule.

`RetrieverFactory` construit le retriever d'un candidat de
`config/phase1_indexation.yaml` (paramètres ``chunking``, ``method``,
``embedding``, ``task``, ``rrf_k``). Passages, index BM25 et vecteurs sont
construits une fois par découpage (et par modèle) puis partagés entre
candidats ; les vecteurs sont aussi en cache disque.

Commandes (aucune ne lance les 28 configurations ni ne touche au split test) :

    uv run python -m aiact.evaluation.phase1 --budget-check   # rappel fenêtre fixe + BM25, dev
    uv run python -m aiact.evaluation.phase1 --dry-run        # 28 configs sur le mini jeu factice
    uv run python -m aiact.evaluation.phase1 --run            # verrouille et lance la phase (dev)
"""

import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from aiact.adapters.chunking.legal import CHUNK_TOKENS, make_chunker
from aiact.adapters.retrieval.bm25 import BM25Retriever
from aiact.adapters.retrieval.dense import DenseRetriever
from aiact.adapters.retrieval.hybrid_rrf import HybridRRFRetriever
from aiact.domain.models import Chunk, LegalUnit
from aiact.domain.ports import Retriever
from aiact.evaluation.gold import GoldQuestion
from aiact.evaluation.metrics import retrieval_scores
from aiact.evaluation.protocol import Candidate

METHODS = ("bm25", "dense", "hybrid_rrf")
BUDGETS = (2000, 4000, 6000)
SATURATION = 0.95  # au-delà, un budget ne départage plus les candidats


class MatrixEmbedder(Protocol):
    def embed_matrix(self, texts: list[str]) -> np.ndarray: ...
    def embed_queries(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> list[float]: ...


class RetrieverFactory:
    def __init__(
        self,
        corpus: Mapping[str, list[LegalUnit]],
        count: Callable[[str], int],
        *,
        load_embedder: Callable[[str, str], MatrixEmbedder],
    ) -> None:
        self.corpus = corpus
        self.count = count
        self.load_embedder = load_embedder
        self.chunks: dict[tuple[str, int], list[Chunk]] = {}
        self.embedders: dict[str, MatrixEmbedder] = {}
        self._bm25: dict[tuple[str, int], BM25Retriever] = {}
        self._vectors: dict[tuple[str, int, str, str], np.ndarray] = {}

    def chunks_for(self, chunking: str, size: int = CHUNK_TOKENS) -> list[Chunk]:
        if (chunking, size) not in self.chunks:
            chunker = make_chunker(chunking, self.count, size)
            self.chunks[(chunking, size)] = [
                c for act, units in self.corpus.items() for c in chunker.chunk(act, units)
            ]
        return self.chunks[(chunking, size)]

    def _bm25_for(self, chunking: str, size: int) -> BM25Retriever:
        if (chunking, size) not in self._bm25:
            self._bm25[(chunking, size)] = BM25Retriever(self.chunks_for(chunking, size))
        return self._bm25[(chunking, size)]

    def _dense_for(self, chunking: str, size: int, embedding: str, task: str) -> DenseRetriever:
        if embedding not in self.embedders:
            self.embedders[embedding] = self.load_embedder(embedding, task)
        embedder = self.embedders[embedding]
        key = (chunking, size, embedding, task)
        chunks = self.chunks_for(chunking, size)
        if key not in self._vectors:
            self._vectors[key] = embedder.embed_matrix([c.text for c in chunks])
        return DenseRetriever(embedder, chunks, self._vectors[key])  # type: ignore[arg-type]

    def __call__(self, candidate: Candidate) -> Retriever:
        p = candidate.params
        method = p.get("method")
        size = int(p.get("chunk_tokens", CHUNK_TOKENS))
        if method == "bm25":
            return self._bm25_for(p["chunking"], size)
        if method == "dense":
            return self._dense_for(p["chunking"], size, p["embedding"], p["task"])
        if method == "hybrid_rrf":
            dense = self._dense_for(p["chunking"], size, p["embedding"], p["task"])
            return HybridRRFRetriever(
                dense, self._bm25_for(p["chunking"], size), rrf_k=int(p["rrf_k"]),
                depth=int(p["rrf_depth"]),
            )  # fmt: skip
        raise ValueError(f"méthode inconnue : {method!r} ({list(METHODS)})")


def budget_recalls(
    factory: RetrieverFactory,
    questions: Sequence[GoldQuestion],
    *,
    budgets: Sequence[int] = BUDGETS,
    chunking: str = "fixed",
    retrieve_k: int = 200,
) -> dict[str, float]:
    """Rappel moyen (article, paragraphe) à budget de tokens, avec une config neutre : BM25."""
    retriever = factory(Candidate("budget", {"chunking": chunking, "method": "bm25"}))
    sums: dict[str, list[float]] = {}
    for q in questions:
        if not q.in_corpus:
            continue
        chunks = [r.chunk for r in retriever.retrieve(q.question, retrieve_k)]
        scores = retrieval_scores(chunks, q.units, ks=(), ndcg_k=10, token_budgets=budgets)
        for level in ("article", "paragraph"):
            for b in budgets:
                name = f"{level}_recall@{b}tok"
                sums.setdefault(name, []).append(float(scores[name]))  # type: ignore[arg-type]
    return {name: float(np.mean(values)) for name, values in sums.items()}


def saturated_budgets(recalls: Mapping[str, float], budgets: Sequence[int]) -> list[int]:
    """Budgets dont le rappel article dépasse 0,95 : ils ne départagent plus les candidats."""
    return [b for b in budgets if recalls[f"article_recall@{b}tok"] > SATURATION]


def real_loader(config: dict[str, Any]) -> Callable[[str, str], MatrixEmbedder]:
    from aiact.adapters.embedding.sentence_transformer import (
        EMBEDDING_MODELS,
        SentenceTransformerEmbedder,
        load_model,
    )
    from aiact.cache import VectorCache, resolve_cache_root
    from aiact.hardware import HardwareConfig

    hardware = HardwareConfig.from_config(config)
    cache = VectorCache(resolve_cache_root(config), "vectors")

    def load(name: str, task: str) -> MatrixEmbedder:
        spec = EMBEDDING_MODELS[name]
        return SentenceTransformerEmbedder(
            spec, load_model(spec, hardware), task=task, batch_size=hardware.batch_size,
            cache=cache,
        )  # fmt: skip

    return load


def _budget_check(config: dict[str, Any]) -> dict[str, Any]:
    from aiact.adapters.chunking.legal import load_corpus
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.config import AI_SYSTEM_ROOT
    from aiact.evaluation.gold import GOLD_V1_PATH, UNITS_PATH, load_gold, select_split
    from aiact.evaluation.tracking import MlflowTracker

    factory = RetrieverFactory(
        load_corpus(UNITS_PATH),
        create_token_counter(config["token_counter"]),
        load_embedder=lambda n, t: (_ for _ in ()).throw(RuntimeError("BM25 seul")),
    )
    dev = select_split(load_gold(GOLD_V1_PATH), "dev")  # jamais le split test
    recalls = budget_recalls(factory, dev)
    result = {
        "config": f"fixed {CHUNK_TOKENS}/{CHUNK_TOKENS // 8} + BM25 (analyse française)",
        "split": "dev",
        "n_questions": sum(q.in_corpus for q in dev),
        "recalls": recalls,
        "saturated_budgets": saturated_budgets(recalls, BUDGETS),
    }
    tracker = MlflowTracker(
        AI_SYSTEM_ROOT / config["tracking"]["db"], AI_SYSTEM_ROOT / config["tracking"]["artifacts"]
    )
    tracker.log_run(
        "phase1_budget_check",
        f"fixed_{CHUNK_TOKENS}+bm25_fr",
        params={
            "chunking": "fixed",
            "chunk_tokens": CHUNK_TOKENS,
            "method": "bm25",
            "analysis": "fr_snowball_lucene_idf",
            "budgets": list(BUDGETS),
        },
        tags={"role": "budget_check", "split": "dev"},
        metrics=recalls,
        artifacts={"budget_check.json": result},
    )
    return result


def footprints(spec: Any, probe: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Clés de départage par candidat : VRAM au pic (model_probe) et dimension des vecteurs."""
    from aiact.adapters.embedding.sentence_transformer import EMBEDDING_MODELS

    out: dict[str, dict[str, float]] = {}
    for c in spec.candidates:
        name = c.params.get("embedding")
        if c.params["method"] == "bm25" or name is None:
            out[c.name] = {"peak_vram_gb": 0.0, "dim": 0.0}
        else:
            out[c.name] = {
                "peak_vram_gb": float(probe["models"][name]["peak_vram_gb"]),
                "dim": float(EMBEDDING_MODELS[name].dim),
            }
    return out


def _evaluator(spec: Any, factory: RetrieverFactory, cache: Any = None) -> Any:
    from aiact.evaluation.retrieval_eval import make_retrieval_evaluator

    settings = spec.candidates[0].params
    return make_retrieval_evaluator(
        factory,
        retrieve_k=int(settings["retrieve_k"]),
        ks=(10, 20),
        ndcg_k=10,
        token_budgets=(int(settings["token_budget"]),),
        cache=cache,
    )


def _run(config: dict[str, Any]) -> dict[str, Any]:
    import json

    from aiact.adapters.chunking.legal import load_corpus
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.cache import JsonCache, resolve_cache_root
    from aiact.config import AI_SYSTEM_ROOT
    from aiact.evaluation.gold import GOLD_V1_PATH, UNITS_PATH, load_gold, verify_frozen
    from aiact.evaluation.protocol import load_phase
    from aiact.evaluation.runner import PhaseRunner
    from aiact.evaluation.tracking import MlflowTracker

    verify_frozen(GOLD_V1_PATH)
    spec = load_phase(AI_SYSTEM_ROOT / "config" / "phase1_indexation.yaml")
    if spec.split != "dev":
        raise ValueError("la phase 1 se lance sur dev")
    probe = json.loads((AI_SYSTEM_ROOT / "eval" / "runs" / "phase1_probe.json").read_text("utf-8"))
    factory = RetrieverFactory(
        load_corpus(UNITS_PATH),
        create_token_counter(config["token_counter"]),
        load_embedder=real_loader(config),
    )
    runner = PhaseRunner(
        spec,
        load_gold(GOLD_V1_PATH),  # le lanceur ne garde que dev ; test refusé sans allow_test
        _evaluator(spec, factory, JsonCache(resolve_cache_root(config), "retrieval")),
        run_dir=AI_SYSTEM_ROOT / config["tracking"]["runs_dir"] / spec.phase,
        tracker=MlflowTracker(
            AI_SYSTEM_ROOT / config["tracking"]["db"],
            AI_SYSTEM_ROOT / config["tracking"]["artifacts"],
        ),
        footprint=footprints(spec, probe),
    )
    report = runner.run()
    return {"winner": report.decision.winner, "finalists": list(report.decision.finalists),
            "tied": list(report.decision.tied), "reason": report.decision.reason}  # fmt: skip


def _dry_run(config: dict[str, Any]) -> dict[str, Any]:
    from aiact.adapters.chunking.legal import load_corpus
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.config import AI_SYSTEM_ROOT
    from aiact.evaluation.gold import load_gold
    from aiact.evaluation.protocol import load_phase
    from aiact.evaluation.runner import PhaseRunner
    from aiact.evaluation.tracking import MlflowTracker

    fixtures = AI_SYSTEM_ROOT / "tests" / "fixtures"
    spec = load_phase(AI_SYSTEM_ROOT / "config" / "phase1_indexation.yaml")
    factory = RetrieverFactory(
        load_corpus(fixtures / "mini_units.jsonl"),
        create_token_counter(config["token_counter"]),
        load_embedder=real_loader(config),
    )
    evaluate = _evaluator(spec, factory)
    # Windows : la base SQLite de MLflow reste ouverte jusqu'à la fin du processus.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        runner = PhaseRunner(
            spec,
            load_gold(fixtures / "mini_gold.yaml"),
            evaluate,
            run_dir=Path(tmp) / "run",
            tracker=MlflowTracker(Path(tmp) / "mlflow.db", Path(tmp) / "mlruns"),
            footprint=footprints(
                spec,
                {
                    "models": {
                        m: {"peak_vram_gb": 1.0}
                        for m in ("bge-m3", "e5-large-instruct", "qwen3-0.6b")
                    }
                },
            ),
        )
        report = runner.run()
    return {
        "winner": report.decision.winner,
        "finalists": list(report.decision.finalists),
        "n_candidates": len(report.candidates),
        "n_questions": len(report.question_ids),
    }


def main(argv: list[str] | None = None) -> int:
    import json

    from aiact.config import load_config

    args = argv if argv is not None else sys.argv[1:]
    config = load_config()
    if args == ["--budget-check"]:
        result = _budget_check(config)
    elif args == ["--dry-run"]:
        result = _dry_run(config)
    elif args == ["--run"]:
        result = _run(config)
    else:
        print("usage : python -m aiact.evaluation.phase1 --budget-check | --dry-run | --run")
        return 2
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
