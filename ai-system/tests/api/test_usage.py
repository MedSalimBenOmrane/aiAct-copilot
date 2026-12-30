import contextvars

import pytest

from aiact.adapters.reranking.bedrock import BudgetExceededError
from aiact.api.usage import CURRENT, ContextLedger, LockedJsonlLedger, RequestUsage


def test_request_usage_is_capped_by_its_reservation() -> None:
    u = RequestUsage(0.01)
    u.check(0.006)
    u.record("m", 0.006, 0)
    with pytest.raises(BudgetExceededError):
        u.check(0.005)
    assert u.spent_usd == pytest.approx(0.006) and u.calls[0]["model"] == "m"


def test_context_ledger_follows_the_current_question_and_refuses_outside() -> None:
    led = ContextLedger()
    with pytest.raises(BudgetExceededError):
        led.check(0.001)
    a, b = RequestUsage(1.0), RequestUsage(1.0)

    def spend(u, usd):
        CURRENT.set(u)
        led.check(usd)
        led.record("x", usd, 0)

    contextvars.copy_context().run(spend, a, 0.1)
    contextvars.copy_context().run(spend, b, 0.2)
    assert (a.spent_usd, b.spent_usd) == (pytest.approx(0.1), pytest.approx(0.2))


def test_parent_ledger_caps_real_trials(tmp_path) -> None:
    parent = LockedJsonlLedger(tmp_path / "l.jsonl", limit_usd=0.05)
    u = RequestUsage(1.0, parent=parent)
    u.record("x", 0.04, 0)
    with pytest.raises(BudgetExceededError):
        u.check(0.02)
    assert parent.total() == pytest.approx(0.04)
