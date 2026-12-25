"""Banc de mesure autonome : latence et VRAM de la recherche + reranker (phase 2b).

Mesure, à chaud, sur les 67 questions du corpus du split dev de gold-v1, pour chaque
fenêtre du reranker : encodage de la requête + recherche dense + reranking de la fenêtre,
sans aucun cache de requête ni de reranking. Seuls les vecteurs des passages sont lus
dans le cache (`.cache/vectors`, portable) ou calculés s'ils manquent (le temps et le
pic de VRAM de l'indexation sont alors notés). N'utilise ni MLflow ni les scores.

Mode d'emploi (machine cible, ex. GTX 1050 Ti) :
    git clone <dépôt> && cd <dépôt>/ai-system && uv sync
    (facultatif) copier ai-system/.cache/vectors depuis la machine de développement
    uv run python -m aiact.evaluation.bench    # fenêtres de config/phase2b_window.yaml
    uv run python -m aiact.evaluation.bench --windows 5000,8000
    Résultat : eval/runs/bench/<carte graphique>.json (et un tableau à l'écran)
"""

import json
import re
import statistics
import sys
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import yaml

PHASE2B = "phase2b_window.yaml"


def latency_summary(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": len(arr),
        "median_s": float(np.median(arr)),
        "p95_s": float(np.percentile(arr, 95)),
        "mean_s": float(arr.mean()),
        "max_s": float(arr.max()),
    }


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def run(windows: Sequence[int] | None = None) -> dict[str, Any]:
    import torch

    from aiact.adapters.chunking.legal import load_corpus, make_chunker
    from aiact.adapters.embedding.sentence_transformer import (
        EMBEDDING_MODELS,
        SentenceTransformerEmbedder,
        load_model,
    )
    from aiact.adapters.reranking.cross_encoder import (
        RERANKER_MODELS,
        CrossEncoderReranker,
        load_reranker_model,
    )
    from aiact.adapters.retrieval.dense import DenseRetriever
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.cache import VectorCache, resolve_cache_root
    from aiact.config import AI_SYSTEM_ROOT, load_config
    from aiact.domain.models import ScoredChunk
    from aiact.evaluation.gold import GOLD_V1_PATH, UNITS_PATH, load_gold, select_split
    from aiact.evaluation.phase2 import token_window
    from aiact.hardware import HardwareConfig

    config = load_config()
    hardware = HardwareConfig.from_config(config)
    proto = yaml.safe_load((AI_SYSTEM_ROOT / "config" / PHASE2B).read_text(encoding="utf-8"))
    windows = list(windows or proto["windows"])
    max_n = int(proto["max_passages"])
    trio, task = proto["trio"], proto["task"]
    cuda = torch.cuda.is_available() and hardware.device != "cpu"

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    def peak() -> float | None:
        return round(torch.cuda.max_memory_reserved() / 1024**3, 3) if cuda else None

    def reset() -> None:
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    count = create_token_counter(config["token_counter"])
    chunker = make_chunker(trio["chunking"], count, int(trio["chunk_tokens"]))
    chunks = [c for act, u in load_corpus(UNITS_PATH).items() for c in chunker.chunk(act, u)]
    questions = [q for q in select_split(load_gold(GOLD_V1_PATH), "dev") if q.units]

    reset()
    spec = EMBEDDING_MODELS[trio["embedding"]]
    model = load_model(spec, hardware)
    cache = VectorCache(resolve_cache_root(config), "vectors")
    indexer = SentenceTransformerEmbedder(
        spec, model, task=task, batch_size=hardware.batch_size, cache=cache
    )
    start = time.perf_counter()
    vectors = indexer.embed_matrix([c.text for c in chunks])
    sync()
    index = {"seconds": round(time.perf_counter() - start, 1), "peak_vram_gb": peak()}
    live = SentenceTransformerEmbedder(spec, model, task=task, batch_size=1, cache=None)
    retriever = DenseRetriever(live, chunks, vectors)

    rspec = RERANKER_MODELS[proto["reranker"]]
    batch_tokens = int(config["hardware"]["rerank_batch_tokens"])
    reranker = CrossEncoderReranker(
        rspec,
        load_reranker_model(rspec, hardware),
        batch_size=1,
        task=task if rspec.instruction else None,
        max_batch_tokens=batch_tokens,
    )

    def answer(question: str, tokens: int) -> int:
        found = [r.chunk for r in retriever.retrieve(question, max_n)]
        window = token_window(found, tokens, max_n)
        reranker.rerank(question, [ScoredChunk(c, 0.0) for c in window], len(window))
        return len(window)

    for q in questions[:3]:  # échauffement, hors mesure
        answer(q.question, max(windows))
    results: dict[str, Any] = {}
    for tokens in windows:
        reset()
        latencies, sizes = [], []
        for q in questions:
            sync()
            start = time.perf_counter()
            sizes.append(answer(q.question, tokens))
            sync()
            latencies.append(time.perf_counter() - start)
        results[str(tokens)] = {
            **latency_summary(latencies),
            "median_passages": statistics.median(sizes),
            "peak_vram_gb": peak(),
            "latencies_s": [round(x, 4) for x in latencies],
        }
    device = torch.cuda.get_device_name(0) if cuda else "cpu"
    out = {
        "device": device,
        "torch": torch.__version__,
        "precision": hardware.precision,
        "rerank_batch_tokens": batch_tokens,
        "trio": trio,
        "reranker": {"name": rspec.name, "revision": rspec.revision},
        "n_questions": len(questions),
        "index": index,
        "peak_definition": "torch.cuda.max_memory_reserved, poids compris, sans contexte CUDA",
        "windows": results,
    }
    path = AI_SYSTEM_ROOT / "eval" / "runs" / "bench" / f"{_slug(device)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    out["path"] = str(path.relative_to(AI_SYSTEM_ROOT))
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    windows = None
    if args[:1] == ["--windows"] and len(args) == 2:
        windows = [int(x) for x in args[1].split(",")]
    elif args:
        print("usage : python -m aiact.evaluation.bench [--windows 5000,8000,...]")
        return 2
    out = run(windows)
    print(f"{out['device']} — {out['n_questions']} questions — résultat : {out['path']}")
    print(f"indexation : {out['index']['seconds']} s, pic {out['index']['peak_vram_gb']} Go")
    print("fenêtre | passages (méd.) | latence médiane (s) | p95 (s) | pic VRAM (Go)")
    for tokens, r in out["windows"].items():
        print(
            f"{tokens:>7} | {r['median_passages']:>15} | {r['median_s']:>19.2f} | "
            f"{r['p95_s']:>7.2f} | {r['peak_vram_gb']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
