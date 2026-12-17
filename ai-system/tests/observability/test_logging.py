"""Tests de RequestLogger : une ligne JSON par requête, sans texte brut par défaut."""

import hashlib
import json
import logging

import pytest

from aiact.domain.models import Answer
from aiact.observability.logging import RequestLogger

_QUESTION = "Mon employeur peut-il analyser mes émotions ?"
_ANSWER = Answer(
    text="Les pratiques subliminales sont interdites [AIA:art5(1)].",
    sources=["AIA"],
    units=["AIA:art5(1)"],
    selected_chunk_ids=["c1"],
    tokens_used=42,
    abstained=False,
    meta={
        "context_budget": 800,
        "n_selected": 1,
        "selected_chunk_texts": ["texte du passage"],
    },
)


def _log(caplog: pytest.LogCaptureFixture, name: str, **kwargs: bool) -> dict:
    logger = RequestLogger(logging.getLogger(name), **kwargs)
    with caplog.at_level(logging.INFO, logger=name):
        logger.log_request(question=_QUESTION, answer=_ANSWER, latency_seconds=1.23456)
    assert len(caplog.records) == 1
    return json.loads(caplog.records[0].message)


class TestRequestLoggerDefault:
    def test_logs_structured_fields(self, caplog: pytest.LogCaptureFixture) -> None:
        event = _log(caplog, "test_logger_fields")
        assert event["sources"] == ["AIA"]
        assert event["units"] == ["AIA:art5(1)"]
        assert event["selected_chunk_ids"] == ["c1"]
        assert event["tokens_used"] == 42
        assert event["abstained"] is False
        assert event["latency_seconds"] == 1.2346  # arrondi à 4 décimales
        assert event["meta"] == {"context_budget": 800, "n_selected": 1}

    def test_never_logs_raw_text_by_default(self, caplog: pytest.LogCaptureFixture) -> None:
        event = _log(caplog, "test_logger_no_raw")
        raw = caplog.records[0].message
        assert "question" not in event
        assert "answer" not in event
        assert _QUESTION not in raw
        assert "texte du passage" not in raw
        assert _ANSWER.text not in raw

    def test_logs_fingerprint_and_lengths(self, caplog: pytest.LogCaptureFixture) -> None:
        event = _log(caplog, "test_logger_fingerprint")
        assert event["question_sha256"] == hashlib.sha256(_QUESTION.encode("utf-8")).hexdigest()
        assert event["question_len"] == len(_QUESTION)
        assert event["answer_len"] == len(_ANSWER.text)


class TestRequestLoggerRawText:
    def test_raw_text_only_when_explicitly_enabled(self, caplog: pytest.LogCaptureFixture) -> None:
        event = _log(caplog, "test_logger_raw", log_raw_text=True)
        assert event["question"] == _QUESTION
        assert event["answer"] == _ANSWER.text
        assert event["meta"]["selected_chunk_texts"] == ["texte du passage"]
