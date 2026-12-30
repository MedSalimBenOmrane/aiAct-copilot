"""Embeddings cloud via Amazon Bedrock (traitement dans l'UE), phase 4 (T-28).

Modèles fournis par l'utilisateur : Cohere Embed v4 (profil d'inférence UE
`eu.cohere.embed-v4:0`) et Amazon Titan Text Embeddings V2 (à la demande à eu-central-1).
Le client boto3 lit les identifiants dans la configuration AWS locale ; ils ne passent
jamais par ce code. Port `Embedder` (+ `embed_matrix` / `embed_queries`, comme
l'adaptateur local), vecteurs normalisés et mis en cache (`.npy` float32).

Coût : Titan renvoie le nombre de tokens facturés (coût réel). Cohere n'en renvoie pas
toujours : estimation prudente (tokens o200k × marge) quand il manque. Le registre
`CostLedger` refuse un appel qui ferait dépasser le budget, AVANT l'appel.
"""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from aiact.adapters.reranking.bedrock import CostLedger
from aiact.cache import VectorCache, canonical_json

Invoke = Callable[[str, dict[str, Any]], dict[str, Any]]
ESTIMATE_MARGIN = 1.3  # tokens facturés estimés = tokens o200k × marge (prudent)


@dataclass(frozen=True)
class BedrockEmbedderSpec:
    name: str
    model_id: str
    family: str  # "cohere" ou "titan"
    dim: int
    price_per_mtok: float  # USD par million de tokens d'entrée (lu le 2026-12-30)


BEDROCK_EMBEDDERS: dict[str, BedrockEmbedderSpec] = {
    s.name: s
    for s in (
        BedrockEmbedderSpec("cohere-embed-v4", "eu.cohere.embed-v4:0", "cohere", 1536, 0.12),
        BedrockEmbedderSpec(
            "titan-embed-v2", "amazon.titan-embed-text-v2:0", "titan", 1024, 0.20
        ),
    )
}


def make_invoke(region: str) -> Invoke:
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "bedrock-runtime",
        region_name=region,
        config=Config(retries={"max_attempts": 10, "mode": "adaptive"}),
    )

    def invoke(model_id: str, body: dict[str, Any]) -> dict[str, Any]:
        r = client.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        return json.loads(r["body"].read())

    return invoke


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.where(norms == 0, 1.0, norms)).astype(np.float32)


class BedrockEmbedder:
    def __init__(
        self,
        spec: BedrockEmbedderSpec,
        invoke: Invoke,
        *,
        count: Callable[[str], int],
        ledger: CostLedger | None = None,
        cache: VectorCache | None = None,
        batch_size: int = 96,  # maximum de textes par appel Cohere
    ) -> None:
        self.spec = spec
        self.invoke = invoke
        self.count = count
        self.ledger = ledger
        self.cache = cache
        self.batch_size = batch_size
        self.last_latency = 0.0

    def _usd(self, tokens: float) -> float:
        return tokens * self.spec.price_per_mtok / 1e6

    def _check(self, texts: list[str]) -> None:
        if self.ledger is not None:
            self.ledger.check(self._usd(sum(self.count(t) for t in texts) * ESTIMATE_MARGIN))

    def _record(self, tokens: float, n: int) -> None:
        if self.ledger is not None:
            self.ledger.record(self.spec.name, self._usd(tokens), n)

    def _cohere(self, texts: list[str], input_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            self._check(batch)
            body = {
                "texts": batch,
                "input_type": input_type,
                "embedding_types": ["float"],
                "output_dimension": self.spec.dim,
            }
            start = time.perf_counter()
            r = self.invoke(self.spec.model_id, body)
            self.last_latency = time.perf_counter() - start
            billed = (r.get("meta") or {}).get("billed_units", {}).get("input_tokens")
            tokens = billed if billed else sum(self.count(t) for t in batch) * ESTIMATE_MARGIN
            self._record(float(tokens), len(batch))
            out.extend(r["embeddings"]["float"])
        return out

    def _titan(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            self._check([t])
            body = {"inputText": t, "dimensions": self.spec.dim, "normalize": True}
            start = time.perf_counter()
            r = self.invoke(self.spec.model_id, body)
            self.last_latency = time.perf_counter() - start
            self._record(float(r["inputTextTokenCount"]), 1)
            out.append(r["embedding"])
        return out

    def _encode(self, texts: list[str], kind: str) -> np.ndarray:
        if self.spec.family == "cohere":
            rows = self._cohere(texts, "search_query" if kind == "query" else "search_document")
        else:
            rows = self._titan(texts)
        m = np.asarray(rows, dtype=np.float32)
        if m.shape[1] != self.spec.dim:
            raise ValueError(f"{self.spec.name} : dimension {m.shape[1]} != {self.spec.dim}")
        return _normalize(m)

    def _cached(self, texts: list[str], kind: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.spec.dim), dtype=np.float32)
        if self.cache is None:
            return self._encode(texts, kind)
        key = {
            "stage": "embed",
            "kind": kind,
            "model": f"bedrock:{self.spec.model_id}",
            "dim": self.spec.dim,
            "texts": hashlib.sha256(canonical_json(texts).encode("utf-8")).hexdigest(),
            "n": len(texts),
        }
        return self.cache.get_or_compute(key, lambda: self._encode(texts, kind))

    def embed_matrix(self, texts: list[str]) -> np.ndarray:
        return self._cached(list(texts), "document")

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return self._cached(list(queries), "query")

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_matrix(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0].tolist()
