"""Phase 1 : découpage × embeddings × méthode de recherche, recherche seule.

`RetrieverFactory` construit le retriever d'un candidat de
`config/phase1_indexation.yaml` (paramètres ``chunking``, ``method``,
``embedding``, ``task``, ``rrf_k``). Passages, index BM25 et vecteurs sont
construits une fois par découpage (et par modèle) puis partagés entre
candidats ; les vecteurs sont aussi en cache disque.

Commandes (aucune ne lance les 28 configurations ni ne touche au split test) :

    uv run python -m aiact.evaluation.phase1 --budget-check   # rappel fenêtre fixe + BM25, dev
    uv run python -m aiact.evaluation.phase1 --dry-run        # 28 configs sur le mini jeu factice
"""

import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from aiact.adapters.chunking.legal import make_chunker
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
        self.chunks: dict[str, list[Chunk]] = {}
        self.embedders: dict[str, MatrixEmbedder] = {}
        self._bm25: dict[str, BM25Retriever] = {}
        self._vectors: dict[tuple[str, str, str], np.ndarray] = {}

    def chunks_for(self, chunking: str) -> list[Chunk]:
        if chunking not in self.chunks:
            chunker = make_chunker(chunking, self.count)
            self.chunks[chunking] = [
                c for act, units in self.corpus.items() for c in chunker.chunk(act, units)
            ]
        return self.chunks[chunking]

    def _bm25_for(self, chunking: str) -> BM25Retriever:
        if chunking not in self._bm25:
            self._bm25[chunking] = BM25Retriever(self.chunks_for(chunking))
        return self._bm25[chunking]

    def _dense_for(self, chunking: str, embedding: str, task: str) -> DenseRetriever:
        if embedding not in self.embedders:
            self.embedders[embedding] = self.load_embedder(embedding, task)
        embedder = self.embedders[embedding]
        key = (chunking, embedding, task)
        chunks = self.chunks_for(chunking)
        if key not in self._vectors:
            self._vectors[key] = embedder.embed_matrix([c.text for c in chunks])
        return DenseRetriever(embedder, chunks, self._vectors[key])  # type: ignore[arg-type]

    def __call__(self, candidate: Candidate) -> Retriever:
        p = candidate.params
        method = p.get("method")
        if method == "bm25":
            return self._bm25_for(p["chunking"])
        if method == "dense":
            return self._dense_for(p["chunking"], p["embedding"], p["task"])
        if method == "hybrid_rrf":
            dense = self._dense_for(p["chunking"], p["embedding"], p["task"])
            return HybridRRFRetriever(dense, self._bm25_for(p["chunking"]), rrf_k=int(p["rrf_k"]))
        raise ValueError(f"méthode inconnue : {method!r} ({list(METHODS)})")


def budget_recalls(
    factory: RetrieverFactory,
    questions: Sequence[GoldQuestion],
    *,
    budgets: Sequence[int] = BUDGETS,
    chunking: str = "fixed_512_64",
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
        "config": "fixed_512_64 + BM25",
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
        "fixed_512_64+bm25",
        params={"chunking": "fixed_512_64", "method": "bm25", "budgets": list(BUDGETS)},
        tags={"role": "budget_check", "split": "dev"},
        metrics=recalls,
        artifacts={"budget_check.json": result},
    )
    return result


def _dry_run(config: dict[str, Any]) -> dict[str, Any]:
    from aiact.adapters.chunking.legal import load_corpus
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.config import AI_SYSTEM_ROOT
    from aiact.evaluation.gold import load_gold
    from aiact.evaluation.protocol import load_phase
    from aiact.evaluation.retrieval_eval import make_retrieval_evaluator
    from aiact.evaluation.runner import PhaseRunner
    from aiact.evaluation.tracking import MlflowTracker

    fixtures = AI_SYSTEM_ROOT / "tests" / "fixtures"
    spec = load_phase(AI_SYSTEM_ROOT / "config" / "phase1_indexation.yaml")
    factory = RetrieverFactory(
        load_corpus(fixtures / "mini_units.jsonl"),
        create_token_counter(config["token_counter"]),
        load_embedder=real_loader(config),
    )
    settings = spec.candidates[0].params
    evaluate = make_retrieval_evaluator(
        factory,
        retrieve_k=int(settings["retrieve_k"]),
        ks=(10, 20),
        ndcg_k=10,
        token_budgets=(int(settings["token_budget"]),),
    )
    # Windows : la base SQLite de MLflow reste ouverte jusqu'à la fin du processus.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        runner = PhaseRunner(
            spec,
            load_gold(fixtures / "mini_gold.yaml"),
            evaluate,
            run_dir=Path(tmp) / "run",
            tracker=MlflowTracker(Path(tmp) / "mlflow.db", Path(tmp) / "mlruns"),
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
    else:
        print("usage : python -m aiact.evaluation.phase1 --budget-check | --dry-run")
        return 2
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
