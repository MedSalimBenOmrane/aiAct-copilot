"""Agent T-18 : graphe LangGraph qui orchestre le domaine (`aiact.domain.agent`) et les appels.

Nœuds : start (recherche simple et analyse en parallèle, article cité par le code) -> gate
(hors sujet) -> retrieve (route simple ou par règlement) -> answer (Gemma, prompt A, streaming)
-> verify (code) -> retry (prompt B, mêmes passages, une fois) -> finalize, ou refuse.

Toutes les dépendances sont injectées (recherche, reranker, LLM) : aucun appel réseau ici.
Traces par nœud sans aucun texte (question, passages, réponse). LangSmith est désactivé.
"""

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

# Aucune trace vers LangSmith : désactivé avant l'import de LangGraph, et à chaque construction.
_NO_TRACING = {
    "LANGSMITH_TRACING": "false",
    "LANGCHAIN_TRACING_V2": "false",
    "LANGCHAIN_TRACING": "false",
    "LANGSMITH_TRACING_V2": "false",
}


def disable_langsmith() -> None:
    os.environ.update(_NO_TRACING)


disable_langsmith()

from langgraph.graph import END, START, StateGraph  # noqa: E402

from aiact.adapters.agent.parallel import Background, parallel_map  # noqa: E402
from aiact.domain.agent import (  # noqa: E402
    Verdict,
    classification_requested,
    finalize,
    is_off_topic,
    off_topic_signal,
    route,
    verify,
)
from aiact.domain.analysis import (  # noqa: E402
    QueryAnalysis,
    failed_analysis,
    parse_analysis,
    safe_queries,
)
from aiact.domain.citations import find_cited, passages_for, resolve_cited  # noqa: E402
from aiact.domain.models import Chunk  # noqa: E402
from aiact.domain.prompting import build_user_prompt  # noqa: E402
from aiact.domain.retrieval_ops import compose_ranked, fill, rrf_fuse  # noqa: E402
from aiact.domain.streaming import StreamFilter  # noqa: E402

RRF_K = 60
FUSION_DEPTH = 400


@dataclass(frozen=True)
class AgentPrompts:
    system_a: str
    system_b: str
    user_template: str
    refusal: str
    anti_leak: str = ""  # ajouté au prompt B seulement après une fuite (avenant n° 1)


@dataclass(frozen=True)
class AgentSettings:
    threshold: float
    analysis_timeout_s: float
    budget_tokens: int
    cited_budget_tokens: int
    classification_words: Sequence[str]
    leak_words: int = 12
    hold_words: int = 11


@dataclass
class AgentDeps:
    chunks: Sequence[Chunk]
    embed_query: Callable[[str], Any]
    dense: Callable[[Any], list[str]]
    window: Callable[[Sequence[str]], list[str]]
    rerank: Callable[[str, list[str]], list[tuple[str, float]]]
    analyze: Callable[[str], str]
    answer: Callable[[str, str, Callable[[str], None]], str]
    fallback_answer: Callable[[str, str], str]
    prompts: AgentPrompts
    settings: AgentSettings
    trace: Callable[[dict[str, Any]], None] = lambda event: None
    display: Callable[[str], None] = lambda text: None
    clock: Callable[[], float] = time.perf_counter


@dataclass
class AgentResult:
    answer: str  # réponse finale du LLM (ou refus), sans l'avis du code
    display: str  # texte affiché à l'utilisateur (avis compris)
    notice: str | None
    context: list[str]
    route: str
    analysis_status: str
    acts: tuple[str, ...]
    queries: tuple[str, ...]
    top_score: float | None
    off_topic_refused: bool
    attempts: int
    model: str
    fallbacks: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    first_display_s: float | None = None
    complete_s: float = 0.0
    replaced: bool = False
    show_classification: bool = False
    first_token_s: float | None = None  # premier texte reçu du LLM (avant le filtre)
    stream_times: list[tuple[float, str]] = field(default_factory=list)


class State(TypedDict, total=False):
    question: str
    t0: float
    analysis: QueryAnalysis
    analysis_status: str
    ranked: list[tuple[str, float]]
    base_ids: list[str]
    top_score: float | None
    cited_ids: list[str]
    notice: str | None
    route: str
    context: list[str]
    show_classification: bool
    signal: bool
    attempts: int
    text: str
    verdict: Verdict
    model: str
    system: str
    answer: str
    off_topic_refused: bool
    fallbacks: list[str]
    flags: list[str]
    filter: StreamFilter


# Champs autorisés dans les traces (jamais de texte).
_SAFE = ("route", "analysis_status", "attempts", "model", "fallbacks", "flags", "off_topic_refused")


class Agent:
    def __init__(self, deps: AgentDeps) -> None:
        disable_langsmith()
        self.deps = deps
        self.cmap: Mapping[str, Chunk] = {c.id: c for c in deps.chunks}
        self.units = frozenset(u for c in deps.chunks for u in c.units)
        g = StateGraph(State)
        for name in (
            "start",
            "gate",
            "retrieve",
            "answer",
            "verify",
            "retry",
            "refuse",
            "finalize",
        ):
            g.add_node(name, self._traced(name, getattr(self, f"_{name}")))
        g.add_edge(START, "start")
        g.add_edge("start", "gate")
        g.add_conditional_edges("gate", self._after_gate, ["refuse", "retrieve"])
        g.add_edge("retrieve", "answer")
        g.add_edge("answer", "verify")
        g.add_conditional_edges("verify", self._after_verify, ["finalize", "retry", "refuse"])
        g.add_edge("retry", "verify")
        g.add_edge("refuse", END)
        g.add_edge("finalize", END)
        self.graph = g.compile()

    # -- traces sans texte
    def _traced(self, name: str, fn: Callable[[State], dict[str, Any]]) -> Callable:
        def node(state: State) -> dict[str, Any]:
            start = self.deps.clock()
            update = fn(state)
            event: dict[str, Any] = {
                "node": name,
                "duration_s": round(self.deps.clock() - start, 4),
            }
            event |= {k: update[k] for k in _SAFE if k in update}
            if "context" in update:
                event["n_passages"] = len(update["context"])
            if "verdict" in update:
                event["refusal_kind"] = update["verdict"].kind
                event["problems"] = list(update["verdict"].problems)
            self.deps.trace(event)
            return update

        return node

    # -- recherche
    def _rerank(
        self, question: str, ids: list[str], fallbacks: list[str]
    ) -> list[tuple[str, float]]:
        try:
            return self.deps.rerank(question, ids)
        except Exception:
            fallbacks.append("rerank_dense")
            return [(i, -k * 1e-6) for k, i in enumerate(ids)]

    # -- nœuds
    def _start(self, state: State) -> dict[str, Any]:
        d, q = self.deps, state["question"]
        job = Background(lambda: d.analyze(q))
        fallbacks: list[str] = []
        base = d.dense(d.embed_query(q))
        ranked = self._rerank(q, d.window(base), fallbacks)
        top = None if fallbacks else (ranked[0][1] if ranked else None)
        status, raw = job.result(state["t0"] + d.settings.analysis_timeout_s - d.clock())
        analysis = failed_analysis()
        if status == "ok":
            analysis = parse_analysis(raw or "")
            status = "ok" if analysis.ok else "unparsed"
        if status != "ok":
            fallbacks.append(f"analysis_{status}")
        cited_ids: list[str] = []
        notices: list[str] = []
        left = d.settings.cited_budget_tokens
        for cited in find_cited(q):
            unit, notice = resolve_cited(cited, self.units)
            if notice:
                notices.append(notice)
            if unit:
                ids = [i for i in passages_for(unit, d.chunks, budget=left) if i not in cited_ids]
                cited_ids += ids
                left -= sum(self.cmap[i].n_tokens for i in ids)
        return {
            "analysis": analysis,
            "analysis_status": status,
            "ranked": ranked,
            "base_ids": base,
            "top_score": top,
            "cited_ids": cited_ids,
            "notice": " ".join(notices) or None,
            "fallbacks": fallbacks,
            "route": route(analysis),
        }

    def _gate(self, state: State) -> dict[str, Any]:
        s = self.deps.settings
        a = state["analysis"]
        return {
            "off_topic_refused": is_off_topic(a, state["top_score"], s.threshold),
            "signal": off_topic_signal(a, state["top_score"], s.threshold),
            "show_classification": classification_requested(
                a, state["question"], s.classification_words
            ),
        }

    def _after_gate(self, state: State) -> str:
        return "refuse" if state["off_topic_refused"] else "retrieve"

    def _retrieve(self, state: State) -> dict[str, Any]:
        d, q = self.deps, state["question"]
        fallbacks = list(state["fallbacks"])
        cited = state["cited_ids"]
        budget = d.settings.budget_tokens - sum(self.cmap[i].n_tokens for i in cited)
        if state["route"] == "cross":
            queries = list(state["analysis"].queries)
            extra = parallel_map(lambda t: d.dense(d.embed_query(t)), queries)
            fused = rrf_fuse([state["base_ids"], *extra], rrf_k=RRF_K, depth=FUSION_DEPTH)
            acts = list(state["analysis"].acts)
            wins = [d.window([i for i in fused if self.cmap[i].source == act]) for act in acts]
            ranked = dict(
                zip(acts, parallel_map(lambda w: self._rerank(q, w, fallbacks), wins), strict=True)
            )
            rest = compose_ranked(ranked, self.cmap, budget)
        else:
            rest = fill([i for i, _ in state["ranked"]], self.cmap, budget, 10**6)
        context = list(cited) + [i for i in rest if i not in cited]
        s = d.settings
        flt = StreamFilter(
            len(context),
            state["show_classification"],
            refusal=d.prompts.refusal,
            system=d.prompts.system_a,
            leak_words=s.leak_words,
            hold_words=s.hold_words,
        )
        if state["notice"]:
            self._show(state["notice"] + "\n\n")  # avis du code, avant la réponse
        return {
            "context": context,
            "fallbacks": fallbacks,
            "attempts": 0,
            "flags": [],
            "filter": flt,
        }

    def _user(self, state: State, question: str | None = None) -> str:
        chunks = [self.cmap[i] for i in state["context"]]
        text = state["question"] if question is None else question
        return build_user_prompt(self.deps.prompts.user_template, text, chunks)

    def _safe_queries(self, state: State) -> tuple[str, ...]:
        a = state["analysis"]
        return safe_queries(a.queries) if a.ok else ()

    def _generate(
        self,
        state: State,
        system: str,
        fallback_system: str,
        *,
        stream: bool,
        question: str | None = None,
    ) -> tuple[str, str, str, list[str]]:
        """(texte, modèle, prompt réellement utilisé, replis)."""
        d = self.deps
        fallbacks = list(state["fallbacks"])
        sink = state["filter"].feed if stream else (lambda t: "")

        def on_text(delta: str) -> None:
            if stream:
                self._times.append((d.clock() - self._t0, delta))
            self._show(sink(delta))

        try:
            return (
                d.answer(system, self._user(state, question), on_text),
                "gemma",
                system,
                fallbacks,
            )
        except Exception:
            fallbacks.append("llm_nova")
            text = d.fallback_answer(fallback_system, self._user(state, question))
            return text, "nova", fallback_system, fallbacks

    def _answer(self, state: State) -> dict[str, Any]:
        p = self.deps.prompts
        text, model, system, fallbacks = self._generate(state, p.system_a, p.system_b, stream=True)
        return {
            "text": text,
            "model": model,
            "system": system,
            "fallbacks": fallbacks,
            "attempts": 1,
        }

    def _verify(self, state: State) -> dict[str, Any]:
        n = len(state["context"])
        d = self.deps
        flags = list(state["flags"])
        verdict = verify(
            state["text"],
            n,
            d.prompts.refusal,
            system=state["system"],
            leak_words=d.settings.leak_words,
        )
        if "prompt_leak" in verdict.problems:
            flags.append("prompt_leak")
        return {"verdict": verdict, "flags": flags}

    def _after_verify(self, state: State) -> str:
        if state["verdict"].valid:
            return "finalize"
        if not (state["attempts"] == 1 and state["model"] == "gemma"):
            return "refuse"
        if "prompt_leak" in state["verdict"].problems and not self._safe_queries(state):
            return "refuse"  # fuite et aucune requête sûre (ou analyse en échec)
        return "retry"

    def _retry(self, state: State) -> dict[str, Any]:
        """Une seule 2e tentative, prompt B, mêmes passages ; après une fuite (avenant n° 2) :
        phrase anti-fuite, et les requêtes sûres de l'analyse à la place de la question."""
        p = self.deps.prompts
        leak = "prompt_leak" in state["verdict"].problems
        system = p.system_b + "\n" + p.anti_leak if leak and p.anti_leak else p.system_b
        question = "\n".join(self._safe_queries(state)) if leak else None
        text, model, used, fallbacks = self._generate(
            state, system, system, stream=False, question=question
        )
        flag = "retry_prompt_b" + ("_anti_leak_queries" if leak else "")
        return {
            "text": text,
            "model": model,
            "system": used,
            "fallbacks": fallbacks,
            "attempts": 2,
            "flags": [*state["flags"], flag],
        }

    def _refuse(self, state: State) -> dict[str, Any]:
        flags = list(state.get("flags", []))
        verdict = state.get("verdict")
        if verdict and "prompt_leak" in verdict.problems and state.get("attempts") == 1:
            flags.append("leak_no_queries")
        return {
            "answer": self.deps.prompts.refusal,
            "attempts": state.get("attempts", 0),
            "flags": flags,
        }

    def _finalize(self, state: State) -> dict[str, Any]:
        text, flags = finalize(
            state["text"],
            state["verdict"],
            signal=state["signal"],
            show_classification=state["show_classification"],
            refusal=self.deps.prompts.refusal,
        )
        return {"answer": text, "flags": [*state["flags"], *flags]}

    # -- affichage
    def _show(self, text: str) -> None:
        if not text:
            return
        if self._first is None:
            self._first = self.deps.clock() - self._t0
        self._shown.append(text)
        self.deps.display(text)

    # -- exécution (un appel à la fois par instance)
    def run(self, question: str) -> AgentResult:
        d = self.deps
        self._t0, self._first, self._shown = d.clock(), None, []
        self._times: list[tuple[float, str]] = []
        final = self.graph.invoke({"question": question, "t0": self._t0}, config={"callbacks": []})
        answer = final["answer"]
        flt = final.get("filter")
        replaced = False
        if flt is None:  # refus avant la recherche
            if final.get("notice"):
                self._show(final["notice"] + "\n\n")
            self._show(answer)
        else:
            rest, replaced = flt.finish(answer)
            self._show(rest)
        return AgentResult(
            answer=answer,
            display="".join(self._shown),
            notice=final.get("notice"),
            context=final.get("context", []),
            route=final["route"],
            analysis_status=final["analysis_status"],
            acts=final["analysis"].acts,
            queries=final["analysis"].queries,
            top_score=final["top_score"],
            off_topic_refused=final["off_topic_refused"],
            attempts=final.get("attempts", 0),
            model=final.get("model", "none"),
            fallbacks=final["fallbacks"],
            flags=final.get("flags", []),
            first_display_s=self._first,
            complete_s=d.clock() - self._t0,
            replaced=replaced,
            show_classification=bool(final.get("show_classification")),
            first_token_s=self._times[0][0] if self._times else None,
            stream_times=list(self._times),
        )


def build_agent(deps: AgentDeps) -> Agent:
    return Agent(deps)
