"""Pipeline RAG du domaine : orchestre les ports, jamais d'adaptateur concret.

Chaîne complète (`run`) :
    garde-fou d'entrée -> retrieve -> rerank -> budget -> select -> prompt
    -> LLM -> garde-fou de sortie -> Answer

Différence avec le dépôt de référence (correction e.3) : les trois étages
sont aussi exposés séparément, pour que chaque phase d'évaluation n'exécute
que ce qu'elle mesure :
- phase 1 : `retrieve` seul (sans reranker, sans sélecteur, sans LLM) ;
- phase 2 : `rerank` sur les candidats figés de la phase 1 ;
- phase 3 : `generate` sur les passages figés des phases 1 et 2.

Toutes les dépendances sont injectées : ce module ne fait ni I/O, ni lecture
de configuration.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from aiact.domain.abstention import abstention_text, is_abstention
from aiact.domain.budget import Selector
from aiact.domain.guardrails import BasicGuardrail
from aiact.domain.models import Answer, Chunk, ScoredChunk
from aiact.domain.ports import LLM, Reranker, Retriever

CountTokens = Callable[[str], int]
AssemblePrompt = Callable[[list[Chunk], str], str]
LanguageOf = Callable[[str], str]


@dataclass(frozen=True)
class PipelineConfig:
    """Paramètres numériques du pipeline (jamais codés en dur).

    Attributes:
        retrieve_k: Nombre de passages récupérés (très inférieur à la taille du corpus).
        rerank_top_n: Nombre de passages conservés après reranking.
        budget_total: Budget total de tokens (système + contexte + question + réponse).
        reserve_answer: Tokens réservés à la réponse, soustraits avant la sélection.
    """

    retrieve_k: int
    rerank_top_n: int
    budget_total: int
    reserve_answer: int


def _units_in_rank_order(chunks: list[Chunk]) -> list[str]:
    """Unités couvertes, dans l'ordre des passages (doublons conservés : la
    projection et le dédoublonnage sont faits par les métriques)."""
    return [unit for chunk in chunks for unit in chunk.units]


class Pipeline:
    """Pipeline RAG linéaire : question -> Answer, sous budget de tokens strict."""

    def __init__(
        self,
        *,
        guardrail_input: BasicGuardrail,
        retriever: Retriever,
        reranker: Reranker,
        selector: Selector,
        llm: LLM,
        guardrail_output: BasicGuardrail,
        count_tokens: CountTokens,
        assemble_prompt: AssemblePrompt,
        system_prompt: str,
        config: PipelineConfig,
        language_of: LanguageOf = lambda _question: "fr",
    ) -> None:
        self._guardrail_input = guardrail_input
        self._retriever = retriever
        self._reranker = reranker
        self._selector = selector
        self._llm = llm
        self._guardrail_output = guardrail_output
        self._count_tokens = count_tokens
        self._assemble_prompt = assemble_prompt
        self._system_prompt = system_prompt
        self._config = config
        self._language_of = language_of

    # --- étages séparés ---------------------------------------------------

    def retrieve(self, question: str) -> list[ScoredChunk]:
        """Étage 1 : recherche des `retrieve_k` candidats."""
        return self._retriever.retrieve(question, self._config.retrieve_k)

    def rerank(self, question: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        """Étage 2 : reranking des candidats, `rerank_top_n` conservés, score décroissant."""
        reranked = self._reranker.rerank(question, candidates, self._config.rerank_top_n)
        return sorted(reranked, key=lambda scored: scored.score, reverse=True)

    def generate(self, question: str, reranked: list[ScoredChunk]) -> Answer:
        """Étage 3 : budget, sélection, génération et garde-fou de sortie.

        Args:
            question: La question (déjà validée par le garde-fou d'entrée).
            reranked: Passages ordonnés par l'étage 2 (ou lus depuis le cache).
        """
        start = time.perf_counter()
        language = self._language_of(question)
        system_tokens = self._count_tokens(self._system_prompt)
        context_budget = (
            self._config.budget_total
            - system_tokens
            - self._count_tokens(question)
            - self._config.reserve_answer
        )
        base_meta: dict[str, Any] = {
            "context_budget": context_budget,
            "language": language,
            "reranked_units": _units_in_rank_order([s.chunk for s in reranked]),
        }

        if context_budget <= 0:
            return self._abstain(language, "budget_exhausted", start, meta=base_meta)

        selected = self._selector.select(question, reranked, context_budget)
        if not selected:
            return self._abstain(language, "no_chunk_selected", start, meta=base_meta)

        prompt = self._assemble_prompt(selected, question)
        generation = self._llm.generate(self._system_prompt, prompt)

        tokens_used = generation.input_tokens + generation.output_tokens
        if tokens_used == 0:  # fournisseur sans usage : on compte nous-mêmes
            tokens_used = (
                system_tokens + self._count_tokens(prompt) + self._count_tokens(generation.text)
            )

        ok, reason = self._guardrail_output.check(generation.text)
        if not ok:
            # Le LLM a bien été appelé : ses tokens restent comptés (suivi des coûts).
            return self._abstain(
                language,
                "guardrail_output",
                start,
                selected=selected,
                meta={**base_meta, "model": generation.model},
                text=reason,
                tokens_used=tokens_used,
            )

        rank_of = {scored.chunk.id: rank for rank, scored in enumerate(reranked, start=1)}

        return Answer(
            text=generation.text,
            sources=sorted({chunk.source for chunk in selected}),
            units=sorted({unit for chunk in selected for unit in chunk.units}),
            selected_chunk_ids=[chunk.id for chunk in selected],
            tokens_used=tokens_used,
            abstained=is_abstention(generation.text),
            meta={
                **base_meta,
                "stage": "answered",
                "model": generation.model,
                "input_tokens": generation.input_tokens,
                "output_tokens": generation.output_tokens,
                "n_reranked": len(reranked),
                "n_selected": len(selected),
                "selected_units": _units_in_rank_order(selected),
                "selected_chunk_texts": [chunk.text for chunk in selected],
                "selected_chunk_ranks": [rank_of.get(chunk.id, 0) for chunk in selected],
                "latency_seconds": round(time.perf_counter() - start, 4),
            },
        )

    # --- chaîne complète --------------------------------------------------

    def run(self, question: str) -> Answer:
        """Exécute la chaîne complète pour une question."""
        start = time.perf_counter()
        language = self._language_of(question)

        ok, reason = self._guardrail_input.check(question)
        if not ok:
            return self._abstain(language, "guardrail_input", start, text=reason)

        retrieved = self.retrieve(question)
        reranked = self.rerank(question, retrieved)
        answer = self.generate(question, reranked)
        answer.meta["retrieved_units"] = _units_in_rank_order([s.chunk for s in retrieved])
        answer.meta["n_retrieved"] = len(retrieved)
        answer.meta["latency_seconds"] = round(time.perf_counter() - start, 4)
        return answer

    def _abstain(
        self,
        language: str,
        stage: str,
        start: float,
        *,
        selected: list[Chunk] | None = None,
        meta: dict[str, Any] | None = None,
        text: str | None = None,
        tokens_used: int = 0,
    ) -> Answer:
        """Construit une `Answer` d'abstention, quel que soit l'étage d'arrêt."""
        selected = selected or []
        return Answer(
            text=text or abstention_text(language),
            sources=sorted({chunk.source for chunk in selected}),
            units=sorted({unit for chunk in selected for unit in chunk.units}),
            selected_chunk_ids=[chunk.id for chunk in selected],
            tokens_used=tokens_used,
            abstained=True,
            meta={
                **(meta or {}),
                "stage": stage,
                "selected_units": _units_in_rank_order(selected),
                "selected_chunk_texts": [chunk.text for chunk in selected],
                "latency_seconds": round(time.perf_counter() - start, 4),
            },
        )
