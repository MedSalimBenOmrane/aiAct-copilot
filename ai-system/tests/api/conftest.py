"""Tests asynchrones de l'API : plugin anyio (fourni avec Starlette), boucle asyncio."""

import asyncio
import inspect
import sys

import pytest


def pytest_collection_modifyitems(items) -> None:
    for item in items:
        if inspect.iscoroutinefunction(getattr(item, "function", None)):
            item.add_marker(pytest.mark.anyio)


@pytest.fixture
def anyio_backend():
    # psycopg asynchrone refuse la boucle Proactor de Windows (développement local seulement)
    if sys.platform == "win32":
        return "asyncio", {"loop_factory": asyncio.SelectorEventLoop}
    return "asyncio"
