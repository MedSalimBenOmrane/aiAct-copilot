"""Rerankers locaux de la phase 2, via `sentence_transformers.CrossEncoder`.

Candidats fournis par l'utilisateur (phase 2), révisions figées, licence Apache-2.0 :
- mmarco-minilm : cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (léger, 512 tokens) ;
- bge-reranker-v2-m3 : BAAI/bge-reranker-v2-m3 ;
- qwen3-reranker-0.6b : Qwen/Qwen3-Reranker-0.6B. Le dépôt Qwen fournit, à cette
  révision, son intégration CrossEncoder officielle (gabarit de chat « yes/no » du
  dépôt, instruction passée en `prompt`) ; le score est la différence des logits
  « yes » − « no », d'ordre identique à la probabilité du code de référence.

Les autres modèles n'ont pas d'instruction. L'ordre de sortie suit le score du
reranker ; à score égal, l'ordre de la recherche est conservé.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from aiact.domain.models import ScoredChunk
from aiact.hardware import HardwareConfig


@dataclass(frozen=True)
class RerankerSpec:
    name: str
    model_id: str
    revision: str
    license: str
    instruction: bool  # True : le modèle attend une instruction de tâche


RERANKER_MODELS: dict[str, RerankerSpec] = {
    s.name: s
    for s in (
        RerankerSpec("mmarco-minilm", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                     "1427fd652930e4ba29e8149678df786c240d8825", "apache-2.0", False),
        RerankerSpec("bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3",
                     "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", "apache-2.0", False),
        RerankerSpec("qwen3-reranker-0.6b", "Qwen/Qwen3-Reranker-0.6B",
                     "e61197ed45024b0ed8a2d74b80b4d909f1255473", "apache-2.0", True),
    )
}  # fmt: skip


class ScoresPairs(Protocol):
    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> Any: ...


def load_reranker_model(spec: RerankerSpec, hardware: HardwareConfig) -> Any:
    """Charge le modèle à sa révision figée, sur l'appareil et dans la précision configurés."""
    import torch
    from sentence_transformers import CrossEncoder

    device = hardware.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if hardware.precision == "fp16" and device == "cuda" else torch.float32
    return CrossEncoder(
        spec.model_id, revision=spec.revision, device=device, model_kwargs={"torch_dtype": dtype}
    )


def token_batches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Indices triés par longueur croissante, groupés pour que lot × plus longue paire
    reste <= `max_tokens` (complément compris) ; une paire trop longue forme un lot seule."""
    batches: list[list[int]] = []
    for i in sorted(range(len(lengths)), key=lambda j: (lengths[j], j)):
        if batches and (len(batches[-1]) + 1) * lengths[i] <= max_tokens:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


class CrossEncoderReranker:
    """Port `Reranker`."""

    def __init__(
        self,
        spec: RerankerSpec,
        model: ScoresPairs,
        *,
        batch_size: int,
        task: str | None = None,
        max_batch_tokens: int | None = None,
        length: Callable[[str, str], int] | None = None,
    ) -> None:
        """`max_batch_tokens` : lots par nombre de tokens, paires triées par longueur
        (même score par paire, moins de complément) ; sinon lots fixes de `batch_size`."""
        if spec.instruction != (task is not None):
            raise ValueError(
                f"{spec.name} : instruction {'requise' if spec.instruction else 'interdite'}"
            )
        self.spec = spec
        self.model = model
        self.batch_size = batch_size
        self.task = task
        self.max_batch_tokens = max_batch_tokens
        self.length = length or self._tokenized_length

    def _tokenized_length(self, query: str, text: str) -> int:
        return len(self.model.tokenizer(query, text)["input_ids"])  # type: ignore[attr-defined]

    def scores(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        if self.max_batch_tokens is not None:
            lengths = [self.length(query, t) for t in texts]
            out = [0.0] * len(texts)
            for batch in token_batches(lengths, self.max_batch_tokens):
                for i, v in zip(
                    batch, self._predict(query, [texts[i] for i in batch]), strict=True
                ):
                    out[i] = v
            return out
        return self._predict(query, texts)

    def _predict(self, query: str, texts: list[str]) -> list[float]:
        out = self.model.predict(
            [(query, t) for t in texts],
            batch_size=self.batch_size if self.max_batch_tokens is None else len(texts),
            prompt=self.task,
            show_progress_bar=False,
        )
        return [float(x) for x in np.asarray(out, dtype=np.float64).reshape(-1)]

    def rerank(self, query: str, chunks: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        values = self.scores(query, [s.chunk.text for s in chunks])
        order = sorted(range(len(chunks)), key=lambda i: (-values[i], i))
        return [ScoredChunk(chunks[i].chunk, values[i]) for i in order[:top_n]]
