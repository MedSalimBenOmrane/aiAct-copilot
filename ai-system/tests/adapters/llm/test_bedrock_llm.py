from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from aiact.adapters.llm.bedrock import BedrockLLM, LLMSpec
from aiact.adapters.reranking.bedrock import BudgetExceededError, CostLedger

SPEC = LLMSpec(
    name="nova-lite",
    model_id="eu.amazon.nova-lite-v1:0",
    region="eu-central-1",
    input_per_mtok=0.078,
    output_per_mtok=0.312,
)


def words(text: str) -> int:
    return len(text.split())


class FakeClient:
    def __init__(self, content=None, usage=(1000, 100), stop="end_turn") -> None:
        self.calls: list[dict] = []
        self.content = content or [{"text": "Réponse [1]."}]
        self.usage = usage
        self.stop = stop

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "output": {"message": {"role": "assistant", "content": self.content}},
            "usage": {"inputTokens": self.usage[0], "outputTokens": self.usage[1]},
            "stopReason": self.stop,
        }


def _llm(client, ledger=None, **kw) -> BedrockLLM:
    return BedrockLLM(
        SPEC,
        client,
        count=words,
        ledger=ledger,
        max_tokens=800,
        temperature=0.0,
        sleep=lambda s: None,
        **kw,
    )


def test_converse_request_and_generation() -> None:
    client = FakeClient()
    g = _llm(client).generate("système", "question")
    call = client.calls[0]
    assert call["modelId"] == "eu.amazon.nova-lite-v1:0"
    assert call["system"] == [{"text": "système"}]
    assert call["messages"] == [{"role": "user", "content": [{"text": "question"}]}]
    assert call["inferenceConfig"] == {"maxTokens": 800, "temperature": 0.0}
    assert (g.text, g.model, g.input_tokens, g.output_tokens) == (
        "Réponse [1].",
        "eu.amazon.nova-lite-v1:0",
        1000,
        100,
    )


def test_system_folded_into_user_message_when_unsupported() -> None:
    client = FakeClient()
    _llm(client, system_in_user=True).generate("système", "question")
    call = client.calls[0]
    assert "system" not in call
    assert call["messages"][0]["content"] == [{"text": "système\n\nquestion"}]


def test_reasoning_blocks_are_ignored() -> None:
    content = [
        {"reasoningContent": {"reasoningText": {"text": "je réfléchis"}}},
        {"text": '{"verdict": "yes"}'},
    ]
    assert _llm(FakeClient(content=content)).generate("s", "p").text == '{"verdict": "yes"}'


def test_real_cost_from_usage_is_recorded(tmp_path: Path) -> None:
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1.0)
    llm = _llm(FakeClient(usage=(1000, 100)), ledger)
    llm.generate("s", "p")
    expected = (1000 * 0.078 + 100 * 0.312) / 1e6
    assert llm.last_cost == pytest.approx(expected)
    assert ledger.total() == pytest.approx(expected)


def test_worst_case_is_checked_before_the_call(tmp_path: Path) -> None:
    client = FakeClient()
    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1e-7)
    with pytest.raises(BudgetExceededError):
        _llm(client, ledger).generate("s", "p")
    assert client.calls == []  # rien n'est envoyé


def test_truncated_answer_is_flagged() -> None:
    llm = _llm(FakeClient(stop="max_tokens"))
    llm.generate("s", "p")
    assert llm.last_stop_reason == "max_tokens"


def test_throttling_is_retried_and_not_billed(tmp_path: Path) -> None:
    class Throttled(FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.failed = False

        def converse(self, **kwargs):
            if not self.failed:
                self.failed = True
                raise ClientError(
                    {"Error": {"Code": "ThrottlingException", "Message": "x"}}, "Converse"
                )
            return super().converse(**kwargs)

    ledger = CostLedger(tmp_path / "l.jsonl", limit_usd=1.0)
    _llm(Throttled(), ledger).generate("s", "p")
    assert len(ledger.rows()) == 1


def test_other_errors_raise() -> None:
    class Denied(FakeClient):
        def converse(self, **kwargs):
            raise ClientError(
                {"Error": {"Code": "AccessDeniedException", "Message": "x"}}, "Converse"
            )

    with pytest.raises(ClientError):
        _llm(Denied()).generate("s", "p")


def test_model_specific_fields_disable_reasoning() -> None:
    client = FakeClient()
    _llm(client, additional_fields={"thinking": {"type": "disabled"}}).generate("s", "p")
    assert client.calls[0]["additionalModelRequestFields"] == {"thinking": {"type": "disabled"}}


def test_temperature_can_be_omitted_for_models_that_reject_it() -> None:
    client = FakeClient()
    BedrockLLM(SPEC, client, count=words, max_tokens=800, temperature=None).generate("s", "p")
    assert client.calls[0]["inferenceConfig"] == {"maxTokens": 800}


def test_reasoning_tokens_are_counted() -> None:
    content = [{"reasoningContent": {"reasoningText": {"text": "un deux trois"}}}, {"text": "ok"}]
    llm = _llm(FakeClient(content=content))
    llm.generate("s", "p")
    assert llm.last_reasoning_tokens == 3
