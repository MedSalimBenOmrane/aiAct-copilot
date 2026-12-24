"""Embeddings locaux via sentence-transformers.

Repris de `BgeM3Embedder` et `MultilingualE5Embedder` du dépôt de référence.

Le modèle est chargé par `load_model` (révision Hugging Face figée, appareil
et précision venus de `hardware:`), puis injecté. Format d'instruction de
chaque modèle, côté requête seulement (les passages sont encodés tels quels) :

- BAAI/bge-m3 (dense) : aucune instruction ;
- intfloat/multilingual-e5-large-instruct : ``Instruct: {tâche}\\nQuery: {question}`` ;
- Qwen/Qwen3-Embedding-0.6B : ``Instruct: {tâche}\\nQuery:{question}``.

Vecteurs normalisés, mis en cache (`VectorCache`, `.npy` float32) : clé =
modèle, révision, instruction et empreinte des textes (portable).
"""

import hashlib
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from aiact.cache import VectorCache, canonical_json
from aiact.hardware import HardwareConfig


@dataclass(frozen=True)
class EmbeddingModelSpec:
    name: str
    model_id: str
    revision: str
    query_template: str  # {task} et {query}
    dim: int = 1024  # dimension des vecteurs (départage de la phase 1)


EMBEDDING_MODELS = {
    "bge-m3": EmbeddingModelSpec(
        "bge-m3", "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "{query}"
    ),
    "e5-large-instruct": EmbeddingModelSpec(
        "e5-large-instruct",
        "intfloat/multilingual-e5-large-instruct",
        "274baa43b0e13e37fafa6428dbc7938e62e5c439",
        "Instruct: {task}\nQuery: {query}",
    ),
    "qwen3-0.6b": EmbeddingModelSpec(
        "qwen3-0.6b",
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "Instruct: {task}\nQuery:{query}",
    ),
}


def format_query(spec: EmbeddingModelSpec, query: str, task: str) -> str:
    return spec.query_template.format(task=task, query=query)


class EncodesText(Protocol):
    def encode(self, texts: list[str], **kwargs: Any) -> Any: ...


def load_model(spec: EmbeddingModelSpec, hardware: HardwareConfig) -> Any:
    """Charge le modèle à sa révision figée, sur l'appareil et dans la précision configurés."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = hardware.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if hardware.precision == "fp16" and device == "cuda" else torch.float32
    return SentenceTransformer(
        spec.model_id, revision=spec.revision, device=device, model_kwargs={"torch_dtype": dtype}
    )


def _texts_hash(texts: list[str]) -> str:
    return hashlib.sha256(canonical_json(texts).encode("utf-8")).hexdigest()


class SentenceTransformerEmbedder:
    """Port `Embedder` ; `embed_matrix` / `embed_queries` renvoient des matrices float32."""

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        model: EncodesText,
        *,
        task: str,
        batch_size: int = 16,
        cache: VectorCache | None = None,
    ) -> None:
        self.spec = spec
        self.model = model
        self.task = task
        self.batch_size = batch_size
        self.cache = cache

    def _encode(self, texts: list[str]) -> np.ndarray:
        out = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        matrix = np.asarray(out, dtype=np.float32)
        if matrix.shape[1] != self.spec.dim:
            raise ValueError(f"{self.spec.name} : dimension {matrix.shape[1]} != {self.spec.dim}")
        return matrix

    def _cached(self, kind: str, texts: list[str], prepared: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self.cache is None:
            return self._encode(prepared)
        key = {
            "stage": "embed",
            "kind": kind,
            "model": self.spec.model_id,
            "revision": self.spec.revision,
            "template": self.spec.query_template if kind == "query" else "",
            "task": self.task if kind == "query" else "",
            "texts": _texts_hash(texts),
            "n": len(texts),
        }
        return self.cache.get_or_compute(key, lambda: self._encode(prepared))

    def embed_matrix(self, texts: list[str]) -> np.ndarray:
        return self._cached("document", texts, list(texts))

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        prepared = [format_query(self.spec, q, self.task) for q in queries]
        return self._cached("query", queries, prepared)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_matrix(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0].tolist()
