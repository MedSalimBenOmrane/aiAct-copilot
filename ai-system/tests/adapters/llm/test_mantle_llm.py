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
