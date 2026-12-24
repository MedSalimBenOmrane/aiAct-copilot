"""Mesures préalables à la phase 1 : VRAM, longueur maximale, troncature, durée estimée.

Pour chaque modèle d'embedding candidat (révision figée, précision de `hardware:`) :

- longueur maximale (`max_seq_length`) et nombre de passages tronqués, par
  découpage, mesuré avec le tokenizer du modèle ;
- pic de VRAM (`torch.cuda.max_memory_reserved`, poids compris, hors contexte
  CUDA) en encodant les passages les plus longs par lots de `hardware.batch_size` ;
  si le pic dépasse `hardware.max_vram_gb`, le lot est divisé par deux ; un
  modèle qui ne tient pas avec un lot de 1 est refusé ;
- débit sur un échantillon de chaque découpage, extrapolé au corpus pour estimer
  la durée des 28 configurations (les vecteurs servent au dense et à l'hybride).

Aucune question n'est évaluée ici. Résultat dans `eval/runs/phase1_probe.json`
et dans MLflow (expérience `phase1_probe`).

    uv run python -m aiact.evaluation.model_probe
"""

import gc
import json
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

SAMPLE_SIZE = 256


def truncation_counts(
    texts: Mapping[str, Sequence[str]], n_tokens: Callable[[str], int], max_len: int
) -> dict[str, tuple[int, int]]:
    """(passages tronqués, total) par découpage."""
    return {
        name: (sum(n_tokens(t) > max_len for t in group), len(group))
        for name, group in texts.items()
    }


def choose_batch(
    measure: Callable[[int], float], *, start: int, limit_gb: float
) -> tuple[int | None, float]:
    """Plus grand lot (start, start/2, …, 1) dont le pic tient dans la limite ; None sinon."""
    batch = start
    while True:
        peak = measure(batch)
        if peak <= limit_gb:
            return batch, peak
        if batch == 1:
            return None, peak
        batch = max(1, batch // 2)


def estimate_seconds(samples: Mapping[str, tuple[float, int, int]], *, fixed: float = 0.0) -> float:
    """Somme des durées extrapolées : (secondes mesurées, passages mesurés, passages totaux)."""
    return fixed + sum(sec * total / max(n, 1) for sec, n, total in samples.values())


def _probe_model(spec: Any, texts: dict[str, list[str]], hardware: Any) -> dict[str, Any]:
    import torch

    from aiact.adapters.embedding.sentence_transformer import load_model

    t0 = time.perf_counter()
    model = load_model(spec, hardware)
    load_s = time.perf_counter() - t0
    tokenizer = model.tokenizer
    max_len = int(model.max_seq_length)

    def n_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])

    lengths = {name: [n_tokens(t) for t in group] for name, group in texts.items()}
    truncated = {name: (sum(n > max_len for n in ls), len(ls)) for name, ls in lengths.items()}
    longest = sorted((t for group in texts.values() for t in group), key=n_tokens, reverse=True)

    def measure(batch: int) -> float:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            model.encode(longest[:batch], batch_size=batch, normalize_embeddings=True)
        except torch.OutOfMemoryError:
            return float("inf")
        return torch.cuda.max_memory_reserved() / 1024**3

    batch, peak = choose_batch(measure, start=hardware.batch_size, limit_gb=hardware.max_vram_gb)
    timings: dict[str, tuple[float, int, int]] = {}
    if batch is not None:
        rng = random.Random(0)
        model.encode(longest[-batch:], batch_size=batch)  # échauffement
        for name, group in texts.items():
            sample = rng.sample(group, min(SAMPLE_SIZE, len(group)))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.encode(sample, batch_size=batch, normalize_embeddings=True)
            torch.cuda.synchronize()
            timings[name] = (time.perf_counter() - t0, len(sample), len(group))
    torch.cuda.empty_cache()
    return {
        "model_id": spec.model_id,
        "revision": spec.revision,
        "max_seq_length": max_len,
        "max_tokens_seen": max(max(ls) for ls in lengths.values()),
        "truncated": truncated,
        "batch_size": batch,
        "peak_vram_gb": round(peak, 3),
        "accepted": batch is not None,
        "load_s": round(load_s, 1),
        "timings": timings,
        "embed_estimate_s": round(estimate_seconds(timings, fixed=load_s), 1),
    }


def main() -> int:
    import numpy as np

    from aiact.adapters.chunking.legal import CHUNKERS, load_corpus, make_chunker
    from aiact.adapters.embedding.sentence_transformer import EMBEDDING_MODELS
    from aiact.adapters.retrieval.bm25 import BM25Retriever
    from aiact.adapters.tokens.tiktoken_counter import create_token_counter
    from aiact.config import AI_SYSTEM_ROOT, load_config
    from aiact.evaluation.gold import GOLD_V1_PATH, UNITS_PATH, load_gold, select_split
    from aiact.evaluation.tracking import MlflowTracker
    from aiact.hardware import HardwareConfig

    config = load_config()
    hardware = HardwareConfig.from_config(config)
    count = create_token_counter(config["token_counter"])
    corpus = load_corpus(UNITS_PATH)
    chunks = {
        name: [
            c for act, units in corpus.items() for c in make_chunker(name, count).chunk(act, units)
        ]
        for name in CHUNKERS
    }
    texts = {name: [c.text for c in group] for name, group in chunks.items()}
    dev = [q for q in select_split(load_gold(GOLD_V1_PATH), "dev") if q.in_corpus]

    bm25_s = 0.0
    for group in chunks.values():
        t0 = time.perf_counter()
        retriever = BM25Retriever(group)
        for q in dev:
            retriever.retrieve(q.question, 20)
        bm25_s += time.perf_counter() - t0

    models = {}
    for name, spec in EMBEDDING_MODELS.items():
        models[name] = _probe_model(spec, texts, hardware)
        gc.collect()  # libère le modèle avant le suivant
    embed_s = sum(m["embed_estimate_s"] for m in models.values() if m["accepted"])
    # dense + hybride : requêtes encodées (négligeable) et produits scalaires en mémoire
    report = {
        "hardware": hardware.__dict__,
        "n_dev_questions_in_corpus": len(dev),
        "chunks": {
            name: {
                "n": len(group),
                "max_tokens_o200k": max(c.n_tokens for c in group),
                "mean_tokens_o200k": round(float(np.mean([c.n_tokens for c in group])), 1),
            }
            for name, group in chunks.items()
        },
        "models": models,
        "estimate_s": {
            "bm25_4_configs": round(bm25_s, 1),
            "embeddings_12_couples": round(embed_s, 1),
            "total_28_configs": round(bm25_s * 4 + embed_s, 1),  # BM25 rejoué dans les hybrides
        },
    }
    out = AI_SYSTEM_ROOT / "eval" / "runs" / "phase1_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tracker = MlflowTracker(
        AI_SYSTEM_ROOT / config["tracking"]["db"], AI_SYSTEM_ROOT / config["tracking"]["artifacts"]
    )
    for name, m in models.items():
        tracker.log_run(
            "phase1_probe",
            name,
            params={"model_id": m["model_id"], "revision": m["revision"], **hardware.__dict__},
            tags={"role": "probe", "accepted": str(m["accepted"])},
            metrics={
                "peak_vram_gb": m["peak_vram_gb"],
                "max_seq_length": m["max_seq_length"],
                "embed_estimate_s": m["embed_estimate_s"],
                **{f"truncated_{k}": v[0] for k, v in m["truncated"].items()},
            },
            artifacts={"probe.json": m},
        )
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
