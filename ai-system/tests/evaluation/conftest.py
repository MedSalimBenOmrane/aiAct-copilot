"""Mini corpus factice et retrievers factices pour tester le cadre d'évaluation."""

import re
from pathlib import Path

import pytest
import yaml

from aiact.domain.models import Chunk, ScoredChunk
from aiact.evaluation.gold import GoldQuestion, load_gold

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.casefold()) if len(w) > 3}


class FakeRetriever:
    """Classe les passages par recouvrement de mots ; `reverse` inverse l'ordre."""

    def __init__(self, chunks: list[Chunk], ranking: str) -> None:
        self.chunks = chunks
        self.ranking = ranking
        self.calls = 0

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.calls += 1
        q = _words(query)
        scored = [ScoredChunk(c, float(len(q & _words(c.text)))) for c in self.chunks]
        scored.sort(key=lambda s: (-s.score, s.chunk.id))
        if self.ranking == "reverse":
            scored.reverse()
        return scored[:k]


@pytest.fixture
def mini_corpus() -> list[Chunk]:
    raw = yaml.safe_load((FIXTURES / "mini_corpus.yaml").read_text(encoding="utf-8"))
    return [
        Chunk(
            id=c["id"],
            text=c["text"],
            source=c["units"][0].split(":")[0],
            n_tokens=len(c["text"].split()),
            units=tuple(c["units"]),
        )
        for c in raw["chunks"]
    ]


@pytest.fixture
def mini_gold() -> list[GoldQuestion]:
    return load_gold(FIXTURES / "mini_gold.yaml")
