import json
from pathlib import Path

import pytest

from aiact.adapters.llm.bedrock import LLMSpec
from aiact.adapters.llm.mantle import MantleHTTPError, MantleLLM, mantle_url
from aiact.adapters.reranking.bedrock import BudgetExceededError, CostLedger

SPEC = LLMSpec(
    name="gemma-4-31b",
    model_id="google.gemma-4-31b",
    region="eu-central-1",
    input_per_mtok=0.168,
    output_per_mtok=0.48,
)


def words(text: str) -> int:
    return len(text.split())


class FakeTransport:
    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, body: bytes) -> tuple[int, bytes]:
        self.calls.append((url, json.loads(body)))
        return self.responses.pop(0)


def ok(content="Réponse [1].", finish="stop", usage=None) -> tuple[int, bytes]:
    usage = usage or {
        "prompt_tokens": 1000,
        "completion_tokens": 120,
        "completion_tokens_details": {"reasoning_tokens": 20},
    }
    return 200, json.dumps(
        {
            "choices": [
                {"message": {"role": "assistant", "content": content}, "finish_reason": finish}
            ],
            "usage": usage,
        }
    ).encode()


def _llm(transport, ledger=None) -> MantleLLM:
    return MantleLLM(
        SPEC,
        transport,
        count=words,
        ledger=ledger,
        max_tokens=800,
        temperature=0.0,
        sleep=lambda s: None,
    )


def test_url_is_regional_and_eu() -> None:
    assert mantle_url("eu-central-1") == (
        "https://bedrock-mantle.eu-central-1.api.aws/openai/v1/chat/completions"
    )


def test_chat_completions_request_and_generation() -> None:
    t = FakeTransport([ok()])
    g = _llm(t).generate("système", "question")
    url, body = t.calls[0]
    assert url == mantle_url("eu-central-1")
    assert body == {
        "model": "google.gemma-4-31b",
        "max_tokens": 800,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": "système"},
            {"role": "user", "content": "question"},
        ],
    }
    assert (g.text, g.input_tokens, g.output_tokens) == ("Réponse [1].", 1000, 120)


def test_reasoning_tokens_truncation_and_cost(tmp_path: Path) -> None:
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1.0)
    llm = _llm(FakeTransport([ok(finish="length")]), ledger)
    llm.generate("s", "p")
    assert llm.last_reasoning_tokens == 20
    assert llm.last_stop_reason == "max_tokens"
    expected = (1000 * 0.168 + 120 * 0.48) / 1e6
    assert llm.last_cost == pytest.approx(expected) and ledger.total() == pytest.approx(expected)


def test_quota_429_is_retried_not_billed(tmp_path: Path) -> None:
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1.0)
    t = FakeTransport([(429, b'{"error": "rate"}'), ok()])
    _llm(t, ledger).generate("s", "p")
    assert len(t.calls) == 2 and len(ledger.rows()) == 1


def test_other_http_errors_raise_and_budget_blocks(tmp_path: Path) -> None:
    with pytest.raises(MantleHTTPError):
        _llm(FakeTransport([(403, b"denied")])).generate("s", "p")
    t = FakeTransport([ok()])
    with pytest.raises(BudgetExceededError):
        _llm(t, CostLedger(tmp_path / "l.jsonl", limit_usd=1e-7)).generate("s", "p")
    assert t.calls == []


# ------------------------------------------------------------------ streaming
def _sse(*events: dict) -> list[bytes]:
    return [b"data: " + json.dumps(e).encode() + b"\n" for e in events] + [b"data: [DONE]\n"]


def test_stream_measures_first_token_and_cost(tmp_path: Path) -> None:
    from aiact.adapters.llm.mantle import parse_sse

    lines = _sse(
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": ""}}]},
        {"choices": [{"delta": {"content": "Bonjour"}}]},
        {"choices": [{"delta": {"content": " [1]."}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 5}},
    )
    events = list(parse_sse(iter(lines)))
    assert [e.get("content") for e in events if e.get("content")] == ["Bonjour", " [1]."]

    ticks = iter([0.0, 0.7, 1.0, 1.5])
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1.0)
    llm = _llm(None, ledger)
    llm.stream_transport = lambda url, body: iter(lines)
    llm.clock = lambda: next(ticks)
    gen = llm.generate_stream("sys", "prompt")
    assert gen.text == "Bonjour [1]."
    assert llm.last_first_token == pytest.approx(0.7)
    assert llm.last_latency == pytest.approx(1.5)
    assert llm.last_stop_reason == "stop"
    assert ledger.total() == pytest.approx((100 * 0.168 + 5 * 0.48) / 1e6)


def test_stream_retries_dropped_connection_before_first_token(tmp_path: Path) -> None:
    import http.client

    lines = _sse({"choices": [{"delta": {"content": "Oui."}, "finish_reason": "stop"}]})
    calls = {"n": 0}

    def flaky(url: str, body: bytes):
        calls["n"] += 1
        if calls["n"] == 1:
            raise http.client.RemoteDisconnected("fermé")
        return iter(lines)

    llm = _llm(None, CostLedger(tmp_path / "l.jsonl", limit_usd=1.0))
    llm.stream_transport = flaky
    assert llm.generate_stream("s", "p").text == "Oui."
    assert llm.last_stream_retries == 1


def test_empty_stream_is_retried_not_counted_as_answer(tmp_path: Path) -> None:
    lines = _sse({"choices": [{"delta": {"content": "Oui."}, "finish_reason": "stop"}]})
    calls = {"n": 0}

    def empty_then_ok(url: str, body: bytes):
        calls["n"] += 1
        return iter([b"data: [DONE]\n"]) if calls["n"] == 1 else iter(lines)

    llm = _llm(None, CostLedger(tmp_path / "l.jsonl", limit_usd=1.0))
    llm.stream_transport = empty_then_ok
    assert llm.generate_stream("s", "p").text == "Oui."
    assert llm.last_stream_retries == 1


def test_stream_passes_each_text_delta_to_callback(tmp_path: Path) -> None:
    lines = _sse(
        {"choices": [{"delta": {"content": "Bon"}}]},
        {"choices": [{"delta": {"content": "jour."}, "finish_reason": "stop"}]},
    )
    llm = _llm(None, CostLedger(tmp_path / "l.jsonl", limit_usd=1.0))
    llm.stream_transport = lambda url, body: iter(lines)
    seen: list[str] = []
    assert llm.generate_stream("s", "p", on_text=seen.append).text == "Bonjour."
    assert seen == ["Bon", "jour."]


# --------------------------------------- T-18 avenant n° 3 : niveau Priority
def _tier_llm(transport, ledger=None, tier="priority") -> MantleLLM:
    llm = _llm(transport, ledger)
    llm.service_tier, llm.tier_premiums = tier, {"priority": 0.75}
    return llm


def test_priority_tier_sent_read_back_and_billed(tmp_path: Path) -> None:
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1.0)
    status, raw = ok(usage={"prompt_tokens": 1000, "completion_tokens": 100})
    body = json.loads(raw) | {"service_tier": "priority"}
    t = FakeTransport([(status, json.dumps(body).encode())])
    stats: dict = {}
    _tier_llm(t, ledger).generate("sys", "q", stats=stats)
    assert t.calls[0][1]["service_tier"] == "priority"
    assert stats["tier_requested"] == "priority" and stats["tier_returned"] == "priority"
    assert ledger.total() == pytest.approx((1000 * 0.168 + 100 * 0.48) * 1.75 / 1e6)


def test_default_tier_sends_nothing_and_standard_price(tmp_path: Path) -> None:
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1.0)
    t = FakeTransport([ok(usage={"prompt_tokens": 1000, "completion_tokens": 100})])
    stats: dict = {}
    _tier_llm(t, ledger, tier="default").generate("sys", "q", stats=stats)
    assert "service_tier" not in t.calls[0][1] and stats["tier_returned"] is None
    assert ledger.total() == pytest.approx((1000 * 0.168 + 100 * 0.48) / 1e6)


def test_other_tier_returned_is_noted() -> None:
    status, raw = ok()
    body = json.loads(raw) | {"service_tier": "default"}
    stats: dict = {}
    _tier_llm(FakeTransport([(status, json.dumps(body).encode())])).generate("s", "q", stats=stats)
    assert stats["tier_mismatch"] is True


def test_tier_refusal_is_noted_then_raised() -> None:
    t = FakeTransport([(400, b'{"error": "Unsupported service_tier value: priority"}')])
    stats: dict = {}
    with pytest.raises(MantleHTTPError):
        _tier_llm(t).generate("s", "q", stats=stats)
    assert stats["error_status"] == 400 and stats["tier_refused"] is True


def test_stream_stats_with_simulated_clock(tmp_path: Path) -> None:
    lines = _sse(
        {"choices": [{"delta": {"content": "Un"}}], "service_tier": "priority"},
        {"choices": [{"delta": {"content": " deux"}}]},
        {"choices": [{"delta": {"content": " trois"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 30}},
    )
    ticks = iter([10.0, 11.0, 12.0, 13.0, 13.5])  # envoi, 3 morceaux, fin
    llm = _tier_llm(None, CostLedger(tmp_path / "l.jsonl", limit_usd=1.0))
    llm.stream_transport = lambda url, body: iter(lines)
    llm.clock = lambda: next(ticks)
    stats: dict = {}
    llm.generate_stream("sys", "prompt", stats=stats)
    assert stats["sent_at"] == 10.0 and stats["first_chunk_s"] == pytest.approx(1.0)
    assert stats["stream_s"] == pytest.approx(2.0) and stats["chunks"] == 3
    assert stats["output_tokens"] == 30 and stats["tokens_per_s"] == pytest.approx(15.0)
    assert stats["chunks_per_s"] == pytest.approx(1.5) and stats["latency_s"] == pytest.approx(3.5)
    assert stats["tier_returned"] == "priority" and stats["tier_mismatch"] is False
    assert json.loads(json.dumps(stats)) == stats  # nombres et niveaux seulement, jamais de texte
    assert not any(isinstance(v, str) and len(v) > 12 for v in stats.values())


def test_stream_interrupted_by_callback_closes_and_counts_tokens(tmp_path: Path) -> None:
    """T-21 : page fermée pendant le flux -> le flux est fermé, rien n'est relancé, et les
    tokens déjà produits sont comptés (entrée estimée + sortie reçue)."""

    class Stop(Exception):
        pass

    closed = []
    lines = _sse(*[{"choices": [{"delta": {"content": f"mot{i} "}}]} for i in range(50)])

    def transport(url, body):
        try:
            yield from lines
        finally:
            closed.append(True)

    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1.0)
    llm = _llm(None, ledger)
    calls = []
    llm.stream_transport = lambda url, body: calls.append(1) or transport(url, body)
    seen = []

    def on_text(t):
        seen.append(t)
        if len(seen) == 3:
            raise Stop

    with pytest.raises(Stop):
        llm.generate_stream("sys", "prompt", on_text=on_text)
    assert closed == [True] and calls == [1]
    assert ledger.total() > 0  # entrée + 3 morceaux de sortie
    assert ledger.total() < llm.cost(10_000, llm.max_tokens)
