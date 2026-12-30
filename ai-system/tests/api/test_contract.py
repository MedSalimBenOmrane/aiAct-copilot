"""Le contrat OpenAPI commité est à jour et décrit les routes et les événements SSE."""

import json

from aiact.api.contract import CONTRACT, generate
from aiact.api.schemas import EVENT_MODELS


def test_committed_contract_is_up_to_date() -> None:
    assert CONTRACT.read_text(encoding="utf-8") == generate(), (
        "contrat périmé : uv run python -m aiact.api.contract"
    )


def test_contract_lists_routes_and_event_schemas() -> None:
    spec = json.loads(generate())
    assert set(spec["paths"]) == {
        "/v1/questions", "/v1/articles/{act}/{number}", "/health/live", "/health/ready"
    }  # fmt: skip
    schemas = spec["components"]["schemas"]
    assert {m.__name__ for m in EVENT_MODELS.values()} <= set(schemas)
    q = schemas["QuestionIn"]
    assert set(q["required"]) == {"question", "user_ref", "request_id"}
    assert q["properties"]["question"]["maxLength"] == 2000
    assert (
        "text/event-stream" in spec["paths"]["/v1/questions"]["post"]["responses"]["200"]["content"]
    )


def test_committed_stream_example_follows_the_event_schemas() -> None:
    from tests.api.helpers import parse

    example = CONTRACT.parent / "examples" / "question-stream-simulated.txt"
    events = parse(example.read_text(encoding="utf-8"))
    for kind, data in events:
        EVENT_MODELS[kind].model_validate(data)
    assert "classification" in dict(events)["done"]  # champ présent, null ici


def test_done_classification_is_an_enum_or_null() -> None:
    done = json.loads(generate())["components"]["schemas"]["DoneEvent"]
    variants = done["properties"]["classification"]["anyOf"]
    enum = next(v["enum"] for v in variants if "enum" in v)
    assert "haut risque" in enum and {"type": "null"} in variants
    assert "classification" in done["required"]  # toujours envoyé, éventuellement null
