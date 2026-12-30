"""Agent T-18 : graphe LangGraph qui orchestre le domaine (`aiact.domain.agent`) et les appels.

Nœuds : start (recherche simple et analyse en parallèle, article cité par le code) -> gate
(hors sujet) -> retrieve (route simple ou par règlement) -> answer (Gemma, prompt A, streaming)
-> verify (code) -> retry (prompt B, mêmes passages, une fois) -> finalize, ou refuse.

Toutes les dépendances sont injectées (recherche, reranker, LLM) : aucun appel réseau ici.
Traces par nœud sans aucun texte (question, passages, réponse). LangSmith est désactivé.

T-21 : l'état d'un appel (horloge, texte affiché, temps du flux, événements, annulation) vit
dans un `RunContext` propre à l'appel, donc plusieurs questions peuvent tourner en même temps
sur le même agent. Une erreur de budget ou une annulation n'est jamais transformée en repli.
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
from aiact.adapters.reranking.bedrock import BudgetExceededError  # noqa: E402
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
from aiact.domain.streaming import CORRECTED, StreamFilter  # noqa: E402

RRF_K = 60
FUSION_DEPTH = 400


class RunCancelled(Exception):
    """Le client a fermé la page : la question s'arrête, rien n'est enregistré comme réponse."""


# Jamais transformées en repli (ordre dense, Nova, analyse en erreur) : elles arrêtent la question.
NO_FALLBACK: tuple[type[BaseException], ...] = (BudgetExceededError, RunCancelled)

Emit = Callable[[str, dict[str, Any]], None]


@dataclass
class RunContext:
    """État propre à un appel de `Agent.run` (jamais partagé entre deux questions)."""

    t0: float
    emit: Emit
    cancelled: Callable[[], bool]
    first: float | None = None
    shown: list[str] = field(default_factory=list)
    times: list[tuple[float, str]] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)

    def check(self) -> None:
        if self.cancelled():
            raise RunCancelled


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
    node_traces: list[dict[str, Any]] = field(default_factory=list)  # traces de cet appel (T-21)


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
    ctx: RunContext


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
            state["ctx"].check()  # annulation entre deux nœuds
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
            state["ctx"].traces.append(event)
            self.deps.trace(event)
            return update

        return node

    # -- recherche
    def _rerank(
        self, question: str, ids: list[str], fallbacks: list[str]
    ) -> list[tuple[str, float]]:
        try:
            return self.deps.rerank(question, ids)
        except NO_FALLBACK:
            raise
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
        status, raw = job.result(
            state["t0"] + d.settings.analysis_timeout_s - d.clock(), reraise=NO_FALLBACK
        )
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
            self._notice(state["ctx"], state["notice"])  # avis du code, avant la réponse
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
        ctx = state["ctx"]
        fallbacks = list(state["fallbacks"])
        sink = state["filter"].feed if stream else (lambda t: "")

        def on_text(delta: str) -> None:
            ctx.check()  # page fermée : la lecture du flux s'arrête, la génération aussi
            if stream:
                ctx.times.append((d.clock() - ctx.t0, delta))
            self._show(ctx, sink(delta))

        try:
            return (
                d.answer(system, self._user(state, question), on_text),
                "gemma",
                system,
                fallbacks,
            )
        except NO_FALLBACK:
            raise
        except Exception:
            fallbacks.append("llm_nova")
            ctx.check()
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

    # -- affichage (texte reconstruit à l'identique à partir des événements)
    def _show(self, ctx: RunContext, text: str, kind: str = "text") -> None:
        if not text:
            return
        if ctx.first is None:
            ctx.first = self.deps.clock() - ctx.t0
        ctx.shown.append(text)
        self.deps.display(text)
        if kind == "text":
            ctx.emit("text", {"text": text})

    def _notice(self, ctx: RunContext, notice: str) -> None:
        ctx.emit("notice", {"text": notice})
        self._show(ctx, notice + "\n\n", kind="notice")

    @staticmethod
    def _refusal_reason(final: Mapping[str, Any]) -> str:
        if final.get("off_topic_refused"):
            return "off_topic"
        if "leak_no_queries" in final.get("flags", []):
            return "prompt_leak"
        return "insufficient_passages"

    # -- exécution (plusieurs appels simultanés possibles : tout l'état est dans le contexte)
    def run(
        self,
        question: str,
        *,
        on_event: Emit | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> AgentResult:
        d = self.deps
        ctx = RunContext(
            t0=d.clock(),
            emit=on_event or (lambda kind, data: None),
            cancelled=cancelled or (lambda: False),
        )
        ctx.check()
        final = self.graph.invoke(
            {"question": question, "t0": ctx.t0, "ctx": ctx}, config={"callbacks": []}
        )
        answer = final["answer"]
        flt = final.get("filter")
        replaced = False
        if flt is None:  # refus avant la recherche
            if final.get("notice"):
                self._notice(ctx, final["notice"])
            self._show(ctx, answer)
        else:
            rest, replaced = flt.finish(answer)
            if replaced:
                ctx.emit("replaced", {})
                self._show(ctx, CORRECTED, kind="replaced")
                self._show(ctx, rest[len(CORRECTED) :])
            else:
                self._show(ctx, rest)
        if answer == d.prompts.refusal:
            ctx.emit("refusal", {"reason": self._refusal_reason(final)})
        return AgentResult(
            answer=answer,
            display="".join(ctx.shown),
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
            first_display_s=ctx.first,
            complete_s=d.clock() - ctx.t0,
            replaced=replaced,
            show_classification=bool(final.get("show_classification")),
            first_token_s=ctx.times[0][0] if ctx.times else None,
            stream_times=list(ctx.times),
            node_traces=list(ctx.traces),
        )


def build_agent(deps: AgentDeps) -> Agent:
    return Agent(deps)
