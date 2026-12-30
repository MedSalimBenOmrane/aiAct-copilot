"""T-21 : agent appelé par l'API (contexte par appel, événements, budget, annulation).

Le comportement mesuré en T-18 ne change pas : les tests de test_langgraph_agent.py restent
inchangés ; ici, seulement ce qui s'ajoute.
"""

import threading
import time

import pytest

from aiact.adapters.agent.langgraph_graph import RunCancelled
from aiact.adapters.reranking.bedrock import BudgetExceededError
from aiact.domain.streaming import CORRECTED
from tests.adapters.agent.test_langgraph_agent import REFUSAL, Fake, make, plan


def rebuilt(events: list[tuple[str, dict]]) -> str:
    """Texte affiché reconstruit à partir des événements (même règle que le site)."""
    out = []
    for kind, data in events:
        if kind == "notice":
            out.append(data["text"] + "\n\n")
        elif kind == "text":
            out.append(data["text"])
        elif kind == "replaced":
            out.append(CORRECTED)
    return "".join(out)


@pytest.mark.parametrize(
    ("fake", "question"),
    [
        (Fake(), "Qu'est-ce qu'un fournisseur ?"),
        (Fake(answers=["Voir [9].", "Réponse corrigée [1]."]), "Fournisseur ?"),
        (Fake(), "Que dit l'article 120 de l'AI Act ?"),
        (Fake(analysis=plan(off_topic=True), score=0.01), "Recette de crêpes ?"),
        (Fake(answers=[REFUSAL]), "Question sans réponse ?"),
    ],
)
def test_events_rebuild_exactly_the_measured_display(fake, question) -> None:
    events: list[tuple[str, dict]] = []
    r = make(fake).run(question, on_event=lambda k, d: events.append((k, d)))
    assert rebuilt(events) == r.display
    assert [k for k, _ in events if k == "replaced"] == (["replaced"] if r.replaced else [])


def test_refusal_event_gives_a_coded_reason() -> None:
    events: list[tuple[str, dict]] = []
    make(Fake(analysis=plan(off_topic=True), score=0.01)).run(
        "Recette ?", on_event=lambda k, d: events.append((k, d))
    )
    assert ("refusal", {"reason": "off_topic"}) in events
    events.clear()
    make(Fake(answers=[REFUSAL])).run("Rien ?", on_event=lambda k, d: events.append((k, d)))
    assert ("refusal", {"reason": "insufficient_passages"}) in events


# ------------------------------------------------------------------ concurrence
class InterleavedFake(Fake):
    """Deux questions simultanées : chaque mot attend l'autre fil (entrelacement forcé)."""

    def __init__(self, barrier: threading.Barrier) -> None:
        super().__init__()
        self.barrier = barrier

    def answer(self, system, user, on_text):
        text = "ALPHA [1] un deux trois quatre cinq six sept huit neuf dix onze douze treize."
        if "BETA" in user:
            text = text.replace("ALPHA", "BETA")
        for word in text.split(" "):
            self.barrier.wait(timeout=5)
            on_text(word + " ")
        return text


def test_two_simultaneous_questions_never_mix() -> None:
    agent = make(InterleavedFake(threading.Barrier(2)))
    results, events = {}, {"ALPHA": [], "BETA": []}

    def ask(tag: str) -> None:
        results[tag] = agent.run(f"{tag} ?", on_event=lambda k, d: events[tag].append((k, d)))

    threads = [threading.Thread(target=ask, args=(t,)) for t in ("ALPHA", "BETA")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    for tag, other in (("ALPHA", "BETA"), ("BETA", "ALPHA")):
        r = results[tag]
        assert r.answer.startswith(tag) and other not in r.display
        assert rebuilt(events[tag]) == r.display and other not in rebuilt(events[tag])
        assert all(other not in delta for _, delta in r.stream_times)
        assert len(r.stream_times) == len(r.answer.split(" "))


# ------------------------------------------------------------------ erreur de budget
class BudgetFake(Fake):
    def __init__(self, where: str) -> None:
        super().__init__()
        self.where = where

    def rerank(self, question, ids):
        if self.where == "rerank":
            raise BudgetExceededError("plafond")
        return super().rerank(question, ids)

    def analyze(self, question):
        if self.where == "analysis":
            raise BudgetExceededError("plafond")
        return super().analyze(question)

    def answer(self, system, user, on_text):
        if self.where == "answer":
            raise BudgetExceededError("plafond")
        return super().answer(system, user, on_text)


@pytest.mark.parametrize("where", ["rerank", "analysis", "answer"])
def test_budget_error_propagates_without_silent_fallback(where) -> None:
    fake = BudgetFake(where)
    with pytest.raises(BudgetExceededError):
        make(fake).run("Qu'est-ce qu'un fournisseur ?")
    assert fake.nova_calls == 0


def test_technical_failures_keep_the_measured_fallbacks() -> None:
    assert "rerank_dense" in make(Fake(rerank_fail=True)).run("Fournisseur ?").fallbacks
    fake = Fake(gemma_fail=True)
    assert make(fake).run("Fournisseur ?").model == "nova" and fake.nova_calls == 1
    r = make(Fake(analysis_error=True)).run("Fournisseur ?")
    assert "analysis_error" in r.fallbacks and r.route == "simple"


# ------------------------------------------------------------------ annulation
class CountingFake(Fake):
    def __init__(self) -> None:
        super().__init__()
        self.sent = 0

    def answer(self, system, user, on_text):
        text = "Un fournisseur est défini [1]. " + " ".join(f"mot{i}" for i in range(195))
        for word in text.split(" "):
            self.sent += 1
            on_text(word + " ")
        return text


def test_cancel_stops_generation_and_records_nothing() -> None:
    fake = CountingFake()
    flag = {"stop": False}

    def on_event(kind, data):
        if kind == "text":
            flag["stop"] = True  # le client ferme la page dès le premier texte affiché

    with pytest.raises(RunCancelled):
        make(fake).run("Fournisseur ?", on_event=on_event, cancelled=lambda: flag["stop"])
    assert fake.sent < 200 and fake.nova_calls == 0


def test_cancel_before_start_calls_nothing() -> None:
    fake = Fake()
    with pytest.raises(RunCancelled):
        make(fake).run("Fournisseur ?", cancelled=lambda: True)
    assert fake.rerank_calls == [] and fake.systems == []


def test_default_display_callback_still_works() -> None:
    shown: list[str] = []
    fake = Fake()
    agent = make(fake)
    agent.deps.display = shown.append
    r = agent.run("Fournisseur ?")
    assert "".join(shown) == r.display
    time.sleep(0)


# ------------------------------------------------------------------ contexte de la requête
def test_node_traces_are_per_call_and_request_context_reaches_every_thread() -> None:
    """Chaque appel garde ses traces ; une variable de contexte (registre de la question,
    T-21) est visible dans l'analyse, le reranking et la réponse, même en parallèle."""
    import contextvars

    current = contextvars.ContextVar("current", default=None)
    seen: dict[str, set] = {"ALPHA": set(), "BETA": set()}

    class CtxFake(InterleavedFake):
        def analyze(self, question):
            seen[current.get()].add("analysis")
            return super().analyze(question)

        def rerank(self, question, ids):
            seen[current.get()].add("rerank")
            return super().rerank(question, ids)

        def answer(self, system, user, on_text):
            seen[current.get()].add("answer")
            return super().answer(system, user, on_text)

    agent = make(CtxFake(threading.Barrier(2)))
    results = {}

    def ask(tag):
        current.set(tag)
        results[tag] = agent.run(f"{tag} ?")

    threads = [threading.Thread(target=ask, args=(t,)) for t in ("ALPHA", "BETA")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert seen == {t: {"analysis", "rerank", "answer"} for t in seen}
    for r in results.values():
        nodes = [e["node"] for e in r.node_traces]
        assert nodes[0] == "start" and nodes.count("start") == 1 and "answer" in nodes
