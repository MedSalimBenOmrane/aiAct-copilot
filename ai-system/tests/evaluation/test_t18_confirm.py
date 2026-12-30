"""T-18, confirmation : reprise après panne, erreurs techniques, réouverture du jeu, décision."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from aiact.evaluation.t18_confirm import (
    Checkpoint,
    RunIdentityError,
    TechnicalFailure,
    check_identity,
    decide_confirm,
    run_resumable,
)


def qs(n: int) -> list[SimpleNamespace]:
    return [SimpleNamespace(id=f"q{i}") for i in range(n)]


class FakeSystem:
    """Répond « r-<id> » ; peut lever une erreur technique ou simuler une panne du processus."""

    def __init__(self, fail_on: dict[str, int] | None = None, crash_after: int | None = None):
        self.calls: list[str] = []
        self.fail_on = dict(fail_on or {})
        self.crash_after = crash_after

    def __call__(self, q) -> dict:
        self.calls.append(q.id)
        if self.crash_after is not None and len(self.calls) > self.crash_after:
            raise KeyboardInterrupt  # panne : le processus s'arrête
        if self.fail_on.get(q.id, 0) > 0:
            self.fail_on[q.id] -= 1
            raise ConnectionError("coupure réseau")
        return {"question_id": q.id, "answer": f"r-{q.id}"}


def test_each_answer_is_written_as_soon_as_it_arrives(tmp_path: Path) -> None:
    cp = Checkpoint(tmp_path / "cp.jsonl")
    seen = []

    def system(q):
        seen.append(len(Checkpoint(tmp_path / "cp.jsonl").rows("agent")))  # relu sur disque
        return {"question_id": q.id}

    run_resumable(qs(3), {"agent": system}, cp, sleep=lambda s: None)
    assert seen == [0, 1, 2] and len(cp.rows("agent")) == 3


def test_crash_then_resume_never_redoes_an_answer(tmp_path: Path) -> None:
    path = tmp_path / "cp.jsonl"
    agent, ref = FakeSystem(crash_after=2), FakeSystem()
    with pytest.raises(KeyboardInterrupt):
        run_resumable(
            qs(4), {"agent": agent, "reference": ref}, Checkpoint(path), sleep=lambda s: None
        )
    assert [r["question_id"] for r in Checkpoint(path).rows("agent")] == ["q0", "q1"]
    agent2, ref2 = FakeSystem(), FakeSystem()
    run_resumable(
        qs(4), {"agent": agent2, "reference": ref2}, Checkpoint(path), sleep=lambda s: None
    )
    assert agent2.calls == ["q2", "q3"] and ref2.calls == ["q2", "q3"]
    cp = Checkpoint(path)
    assert [r["question_id"] for r in cp.rows("agent")] == ["q0", "q1", "q2", "q3"]
    assert [r["question_id"] for r in cp.rows("reference")] == ["q0", "q1", "q2", "q3"]


def test_technical_error_is_retried_and_counted(tmp_path: Path) -> None:
    cp = Checkpoint(tmp_path / "cp.jsonl")
    agent = FakeSystem(fail_on={"q1": 2})
    run_resumable(qs(3), {"agent": agent}, cp, max_attempts=3, sleep=lambda s: None)
    assert agent.calls == ["q0", "q1", "q1", "q1", "q2"]
    row = next(r for r in cp.rows("agent") if r["question_id"] == "q1")
    assert row["technical_retries"] == 2
    assert cp.errors() == [{"system": "agent", "question_id": "q1", "error": "ConnectionError"}] * 2


def test_persistent_error_stops_then_resume_finishes(tmp_path: Path) -> None:
    path = tmp_path / "cp.jsonl"
    with pytest.raises(TechnicalFailure):
        run_resumable(
            qs(3),
            {"agent": FakeSystem(fail_on={"q1": 9})},
            Checkpoint(path),
            max_attempts=3,
            sleep=lambda s: None,
        )
    assert [r["question_id"] for r in Checkpoint(path).rows("agent")] == ["q0"]
    agent = FakeSystem()
    run_resumable(qs(3), {"agent": agent}, Checkpoint(path), sleep=lambda s: None)
    assert agent.calls == ["q1", "q2"]


def test_bad_answer_is_never_redone(tmp_path: Path) -> None:
    path = tmp_path / "cp.jsonl"
    cp = Checkpoint(path)
    cp.append(
        "agent", {"question_id": "q0", "answer": "mauvaise réponse", "metrics": {"fallback": 0}}
    )
    agent = FakeSystem()
    run_resumable(qs(2), {"agent": agent}, Checkpoint(path), sleep=lambda s: None)
    assert agent.calls == ["q1"]
    assert Checkpoint(path).rows("agent")[0]["answer"] == "mauvaise réponse"


def test_truncated_last_line_after_crash_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "cp.jsonl"
    Checkpoint(path).append("agent", {"question_id": "q0"})
    with path.open("a", encoding="utf-8") as f:
        f.write('{"kind": "answer", "system": "agent", "row": {"question_')  # écriture coupée
    agent = FakeSystem()
    run_resumable(qs(2), {"agent": agent}, Checkpoint(path), sleep=lambda s: None)
    assert agent.calls == ["q1"]


def test_resume_requires_same_code_and_settings(tmp_path: Path) -> None:
    ident = {"run_id": "t18-confirm-1", "commit": "abc", "locks": {"amendment_4": "h4"}}
    path = tmp_path / "run.json"
    check_identity(path, ident)  # première exécution : identité écrite
    check_identity(path, ident)  # reprise identique : acceptée
    assert json.loads(path.read_text(encoding="utf-8"))["commit"] == "abc"
    with pytest.raises(RunIdentityError):
        check_identity(path, ident | {"commit": "def"})
    with pytest.raises(RunIdentityError):
        check_identity(path, ident | {"locks": {"amendment_4": "autre"}})


# ------------------------------------------------------------------ réouverture du jeu
def _frozen(tmp_path: Path) -> Path:
    from aiact.evaluation.confirmation import freeze_confirmation
    from aiact.evaluation.gold import GOLD_V1_PATH

    src = tmp_path / "src.yaml"
    src.write_bytes(GOLD_V1_PATH.read_bytes())
    target = tmp_path / "set.yaml"
    freeze_confirmation(src, target)
    return target


def test_confirmation_set_reopens_only_for_the_same_run(tmp_path: Path) -> None:
    from aiact.evaluation.confirmation import ConfirmationUsedError, load_confirmation

    frozen, log = _frozen(tmp_path), tmp_path / "usage.jsonl"
    first = load_confirmation(frozen, purpose="T-18", usage_log=log, run_id="run-1")
    again = load_confirmation(frozen, purpose="T-18 reprise", usage_log=log, run_id="run-1")
    assert [q.id for q in again] == [q.id for q in first]
    entries = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert [e.get("resume", False) for e in entries] == [False, True]
    with pytest.raises(ConfirmationUsedError):
        load_confirmation(frozen, purpose="autre", usage_log=log, run_id="run-2")
    with pytest.raises(ConfirmationUsedError):
        load_confirmation(frozen, purpose="autre", usage_log=log)


# ------------------------------------------------------------------ décision (avenant n° 4)
def _rows(recalls, refused_oc, fallback=0.8):
    rows = []
    for i, rc in enumerate(recalls):
        rows.append(
            {
                "question_id": f"c{i}",
                "type": "cross_act",
                "recall": {"recall": rc},
                "metrics": {"fallback": fallback, "refused": False},
            }
        )
    for j, ref in enumerate(refused_oc):
        rows.append(
            {
                "question_id": f"o{j}",
                "type": "out_of_corpus",
                "recall": None,
                "metrics": {"fallback": 1.0 if ref else 0.0, "refused": ref},
            }
        )
    return rows


def _decide(agent, ref, violations=()):
    return decide_confirm(
        agent, ref, agent_violations=list(violations), n_resamples=2000, seed=2026, alpha=0.05
    )


def test_confirmed_when_recall_gain_ge_003_and_refusals_ok() -> None:
    agent = _rows([1.0] * 8 + [0.5] * 2, [True] * 17 + [False] * 3)
    ref = _rows([0.5] * 10, [True] * 17 + [False] * 3)
    d = _decide(agent, ref)
    assert d["confirmed"] is True and d["recall"]["diff"] == pytest.approx(0.4)
    assert d["correct_refusals"] == {"n": 20, "agent": 17, "min": 16}


def test_not_confirmed_below_gain_or_refusals_or_guardrail() -> None:
    same = _rows([0.5] * 10, [True] * 20)
    assert _decide(same, same)["confirmed"] is False  # gain 0 < 0,03
    agent = _rows([1.0] * 10, [True] * 15 + [False] * 5)
    ref = _rows([0.5] * 10, [True] * 20)
    assert _decide(agent, ref)["confirmed"] is False  # 15 refus corrects sur 20 < 16
    agent = _rows([1.0] * 10, [True] * 20)
    assert _decide(agent, ref, violations=["citations_valid"])["confirmed"] is False


# ------------------------------------------------------------------ plafond de budget
class FakeLedger:
    def __init__(self, total: float) -> None:
        self.spent = total

    def total(self) -> float:
        return self.spent


def test_budget_guard_stops_before_question_no_degraded_answer(tmp_path: Path) -> None:
    from aiact.evaluation.t18_confirm import BudgetStop, budget_guard

    ledger = FakeLedger(3.85)
    path = tmp_path / "cp.jsonl"

    class Spending(FakeSystem):
        def __call__(self, q):
            ledger.spent += 0.06  # chaque réponse coûte 0,06 $
            return super().__call__(q)

    agent, ref = Spending(), Spending()
    guard = budget_guard(ledger, limit_usd=4.0, reserve_usd=0.10)
    with pytest.raises(BudgetStop):
        run_resumable(
            qs(3),
            {"agent": agent, "reference": ref},
            Checkpoint(path),
            guard=guard,
            sleep=lambda s: None,
        )
    cp = Checkpoint(path)
    # 3,85 → agent q0 (3,91) ; avant la référence : reste 0,09 < 0,10 → arrêt avant la question
    assert agent.calls == ["q0"] and ref.calls == []
    assert [r["question_id"] for r in cp.rows("agent")] == ["q0"] and cp.rows("reference") == []
    assert cp.errors() == []  # l'arrêt de budget n'est ni relancé ni compté comme erreur
    ledger.spent = 1.0  # plafond relevé ou nouveau registre : la même exécution reprend
    run_resumable(
        qs(3),
        {"agent": agent, "reference": ref},
        Checkpoint(path),
        guard=budget_guard(ledger, limit_usd=4.0, reserve_usd=0.10),
        sleep=lambda s: None,
    )
    assert ref.calls == ["q0", "q1", "q2"] and agent.calls == ["q0", "q1", "q2"]
