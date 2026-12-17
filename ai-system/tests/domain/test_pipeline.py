"""Tests du Pipeline (adaptés du dépôt de référence).

Le dépôt de référence appelait un vrai serveur Ollama. Ici, les LLM sont dans
le cloud et payants : le domaine est testé avec des doublures des ports
(c'est précisément ce que les ports permettent), sans réseau. Les
implémentations réelles auront leurs propres tests d'adaptateur.
"""

from dataclasses import dataclass, field

from aiact.domain.abstention import ABSTENTION_TEXTS
from aiact.domain.budget import TopKSelector
from aiact.domain.guardrails import BasicGuardrail
from aiact.domain.models import Chunk, Generation, ScoredChunk
from aiact.domain.pipeline import Pipeline, PipelineConfig


def count_words(text: str) -> int:
    """Compteur de tokens déterministe pour rendre l'arithmétique du budget exacte."""
    return len(text.split())


SYSTEM_PROMPT = "Réponds uniquement à partir du contexte."  # 6 « tokens »

CORPUS = [
    Chunk(
        id="aia-art5",
        text="pratiques interdites manipulation subliminale",
        source="AIA",
        n_tokens=4,
        units=("AIA:art5(1)",),
    ),
    Chunk(
        id="aia-art6",
        text="systèmes à haut risque classification annexe",
        source="AIA",
        n_tokens=5,
        units=("AIA:art6(1)", "AIA:art6(2)"),
    ),
    Chunk(
        id="rgpd-art22",
        text="décision individuelle automatisée profilage",
        source="RGPD",
        n_tokens=4,
        units=("RGPD:art22(1)",),
    ),
]


class KeywordRetriever:
    """Doublure du port Retriever : score = mots communs avec la question."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self.calls = 0

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.calls += 1
        words = set(query.lower().split())
        scored = [ScoredChunk(c, float(len(words & set(c.text.split())))) for c in self._chunks]
        scored.sort(key=lambda s: (-s.score, s.chunk.id))
        return scored[:k]


class ExplodingRetriever:
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        raise AssertionError("le retriever ne doit pas être appelé")


class ReverseReranker:
    """Doublure du port Reranker : inverse l'ordre et attribue des scores croissants."""

    def rerank(self, query: str, chunks: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        reversed_chunks = list(reversed(chunks))
        n = len(reversed_chunks)
        return [ScoredChunk(s.chunk, float(n - i)) for i, s in enumerate(reversed_chunks)][:top_n]


class IdentityReranker:
    def rerank(self, query: str, chunks: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        return chunks[:top_n]


@dataclass
class ScriptedLLM:
    """Doublure du port LLM : renvoie un texte fixé et enregistre les prompts reçus."""

    text: str = "Les pratiques de manipulation subliminale sont interdites [AIA:art5(1)]."
    input_tokens: int = 120
    output_tokens: int = 30
    prompts: list[str] = field(default_factory=list)

    def generate(self, system: str, prompt: str) -> Generation:
        self.prompts.append(prompt)
        return Generation(self.text, "fake-llm", self.input_tokens, self.output_tokens)


def assemble(chunks: list[Chunk], question: str) -> str:
    context = "\n".join(f"[{','.join(c.units)}] {c.text}" for c in chunks)
    return f"CONTEXTE\n{context}\nQUESTION\n{question}"


def build(
    *,
    llm: ScriptedLLM | None = None,
    retriever: object | None = None,
    reranker: object | None = None,
    budget_total: int = 200,
    reserve_answer: int = 50,
    input_max: int = 2000,
    output_max: int = 4000,
    retrieve_k: int = 3,
    rerank_top_n: int = 3,
    language: str = "fr",
) -> tuple[Pipeline, ScriptedLLM]:
    llm = llm or ScriptedLLM()
    pipeline = Pipeline(
        guardrail_input=BasicGuardrail(input_max),
        retriever=retriever or KeywordRetriever(CORPUS),  # type: ignore[arg-type]
        reranker=reranker or IdentityReranker(),  # type: ignore[arg-type]
        selector=TopKSelector(),
        llm=llm,
        guardrail_output=BasicGuardrail(output_max),
        count_tokens=count_words,
        assemble_prompt=assemble,
        system_prompt=SYSTEM_PROMPT,
        config=PipelineConfig(retrieve_k, rerank_top_n, budget_total, reserve_answer),
        language_of=lambda _q: language,
    )
    return pipeline, llm


QUESTION = "Quelles pratiques de manipulation subliminale sont interdites ?"  # 8 mots


class TestGuardrailInput:
    def test_empty_question_abstains_without_calling_llm(self) -> None:
        pipeline, llm = build()
        answer = pipeline.run("")
        assert answer.abstained is True
        assert answer.meta["stage"] == "guardrail_input"
        assert answer.selected_chunk_ids == []
        assert answer.tokens_used == 0
        assert llm.prompts == []

    def test_oversized_question_abstains(self) -> None:
        pipeline, _ = build(input_max=10)
        answer = pipeline.run("a" * 11)
        assert answer.meta["stage"] == "guardrail_input"


class TestBudget:
    def test_budget_exhausted_abstains_without_calling_llm(self) -> None:
        pipeline, llm = build(budget_total=10, reserve_answer=5)
        answer = pipeline.run(QUESTION)
        assert answer.abstained is True
        assert answer.meta["stage"] == "budget_exhausted"
        assert answer.meta["context_budget"] <= 0
        assert answer.text == ABSTENTION_TEXTS["fr"]
        assert llm.prompts == []

    def test_selection_never_exceeds_a_tight_positive_budget(self) -> None:
        # 6 (système) + 8 (question) + 5 (réserve) = 19 ; total 24 -> 5 tokens de contexte.
        pipeline, _ = build(budget_total=24, reserve_answer=5)
        answer = pipeline.run(QUESTION)
        assert answer.meta["context_budget"] == 5
        assert answer.selected_chunk_ids == ["aia-art5"]  # 4 tokens ; le suivant (5) ne tient plus


class TestHappyPath:
    def test_grounded_answer_exposes_units_sources_and_usage(self) -> None:
        pipeline, llm = build()
        answer = pipeline.run(QUESTION)

        assert answer.abstained is False
        assert answer.meta["stage"] == "answered"
        assert answer.selected_chunk_ids[0] == "aia-art5"
        assert "AIA:art5(1)" in answer.units
        assert "AIA" in answer.sources
        assert answer.tokens_used == 150  # usage renvoyé par le fournisseur
        assert answer.meta["model"] == "fake-llm"
        assert answer.meta["n_retrieved"] == 3
        assert answer.meta["retrieved_units"][0] == "AIA:art5(1)"
        assert len(llm.prompts) == 1
        assert QUESTION in llm.prompts[0]

    def test_selected_chunk_ranks_follow_reranking_order(self) -> None:
        pipeline, _ = build()
        answer = pipeline.run(QUESTION)
        ranks = answer.meta["selected_chunk_ranks"]
        assert len(ranks) == len(answer.selected_chunk_ids)
        assert len(set(ranks)) == len(ranks)
        assert all(1 <= rank <= answer.meta["n_reranked"] for rank in ranks)

    def test_token_usage_is_counted_when_provider_reports_none(self) -> None:
        pipeline, llm = build(llm=ScriptedLLM(text="deux mots", input_tokens=0, output_tokens=0))
        answer = pipeline.run(QUESTION)
        expected = count_words(SYSTEM_PROMPT) + count_words(llm.prompts[0]) + 2
        assert answer.tokens_used == expected

    def test_llm_abstention_is_detected_in_english(self) -> None:
        llm = ScriptedLLM(text=ABSTENTION_TEXTS["en"])
        pipeline, _ = build(llm=llm, language="en")
        answer = pipeline.run("What is the capital of France?")
        assert answer.abstained is True
        assert answer.meta["stage"] == "answered"


class TestGuardrailOutput:
    def test_rejected_output_abstains_but_keeps_token_usage(self) -> None:
        pipeline, _ = build(output_max=1)
        answer = pipeline.run(QUESTION)
        assert answer.abstained is True
        assert answer.meta["stage"] == "guardrail_output"
        assert answer.tokens_used == 150  # le LLM a été appelé : le coût est conservé


class TestSeparateStages:
    def test_retrieve_returns_retrieve_k_candidates(self) -> None:
        pipeline, _ = build(retrieve_k=2)
        assert len(pipeline.retrieve(QUESTION)) == 2

    def test_rerank_sorts_by_score_and_cuts_to_top_n(self) -> None:
        pipeline, _ = build(reranker=ReverseReranker(), rerank_top_n=2)
        candidates = pipeline.retrieve(QUESTION)
        reranked = pipeline.rerank(QUESTION, candidates)
        assert len(reranked) == 2
        assert [s.score for s in reranked] == sorted((s.score for s in reranked), reverse=True)
        assert reranked[0].chunk.id == candidates[-1].chunk.id

    def test_generate_on_cached_passages_never_calls_the_retriever(self) -> None:
        cached = [ScoredChunk(CORPUS[0], 0.9), ScoredChunk(CORPUS[2], 0.4)]
        pipeline, llm = build(retriever=ExplodingRetriever())
        answer = pipeline.generate(QUESTION, cached)
        assert answer.abstained is False
        assert answer.meta["reranked_units"] == ["AIA:art5(1)", "RGPD:art22(1)"]
        assert len(llm.prompts) == 1
