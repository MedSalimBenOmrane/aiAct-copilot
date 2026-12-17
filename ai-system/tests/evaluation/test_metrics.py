"""Tests des métriques par question."""

import math

import pytest

from aiact.domain.models import Chunk
from aiact.evaluation.metrics import (
    citation_scores,
    context_scores,
    extract_citations,
    mrr,
    ndcg_at_k,
    recall_at_k,
    recall_within_tokens,
    refusal_scores,
    retrieval_scores,
)


def _c(cid: str, *units: str, n_tokens: int = 10) -> Chunk:
    return Chunk(id=cid, text=cid, source="AIA", n_tokens=n_tokens, units=units)


RANKED = [
    _c("a", "AIA:art9(1)"),
    _c("b", "AIA:art5(2)"),  # même article que la cible, autre paragraphe
    _c("c", "AIA:art5(1)", "AIA:art5(3)"),
    _c("d", "RGPD:art22(1)"),
]
GOLD = ["AIA:art5(1)", "RGPD:art22(1)"]


class TestRecall:
    def test_article_vs_paragraph(self) -> None:
        # Au niveau article, `b` couvre déjà AIA:art5.
        assert recall_at_k(RANKED, GOLD, 2, "article") == 0.5
        assert recall_at_k(RANKED, GOLD, 2, "paragraph") == 0.0
        assert recall_at_k(RANKED, GOLD, 3, "paragraph") == 0.5
        assert recall_at_k(RANKED, GOLD, 4, "paragraph") == 1.0

    def test_no_gold_is_none(self) -> None:
        assert recall_at_k(RANKED, [], 3, "article") is None

    def test_token_budget(self) -> None:
        chunks = [_c("big", "AIA:art9(1)", n_tokens=90), _c("t", "AIA:art5(1)", n_tokens=20)]
        assert recall_within_tokens(chunks, ["AIA:art5(1)"], 100, "paragraph") == 0.0
        assert recall_within_tokens(chunks, ["AIA:art5(1)"], 110, "paragraph") == 1.0


class TestRanking:
    def test_mrr(self) -> None:
        assert mrr(RANKED, GOLD, "article") == 0.5
        assert mrr(RANKED, GOLD, "paragraph") == pytest.approx(1 / 3)
        assert mrr(RANKED, ["AIA:art99(1)"], "article") == 0.0

    def test_ndcg(self) -> None:
        expected = (1 / math.log2(1 + 3) + 1 / math.log2(1 + 4)) / 2
        assert ndcg_at_k(RANKED, GOLD, 10, "paragraph") == pytest.approx(expected)
        # Au-delà de k : la seconde unité ne compte plus.
        assert ndcg_at_k(RANKED, GOLD, 3, "paragraph") == pytest.approx(0.5 / math.log2(4))

    def test_ndcg_max_when_one_chunk_covers_all(self) -> None:
        chunks = [_c("all", "AIA:art5(1)", "RGPD:art22(1)")]
        assert ndcg_at_k(chunks, GOLD, 10, "paragraph") == 1.0

    def test_retrieval_scores_keys(self) -> None:
        scores = retrieval_scores(RANKED, GOLD, ks=(1, 3), ndcg_k=10, token_budgets=(25,))
        assert set(scores) == {
            f"{lvl}_{m}"
            for lvl in ("article", "paragraph")
            for m in ("recall@1", "recall@3", "recall@25tok", "mrr", "ndcg@10")
        }
        assert all(v is None for v in retrieval_scores(RANKED, [], ks=(1,), ndcg_k=10).values())


class TestContextAndRefusal:
    def test_context(self) -> None:
        s = context_scores(["AIA:art5(1)", "AIA:art9(1)"], GOLD, "paragraph")
        assert s == {"paragraph_context_recall": 0.5, "paragraph_context_precision": 0.5}
        empty = context_scores([], GOLD, "article")
        assert empty == {"article_context_recall": 0.0, "article_context_precision": 0.0}

    @pytest.mark.parametrize(
        ("abstained", "expects", "expected"),
        [
            (True, True, {"correct_refusal": 1.0, "false_refusal": None}),
            (False, True, {"correct_refusal": 0.0, "false_refusal": None}),
            (True, False, {"correct_refusal": None, "false_refusal": 1.0}),
            (False, False, {"correct_refusal": None, "false_refusal": 0.0}),
        ],
    )
    def test_refusal(self, abstained: bool, expects: bool, expected: dict) -> None:
        assert refusal_scores(abstained, expects) == expected


class TestCitations:
    def test_extract(self) -> None:
        text = "Interdit [AIA:art5(1)]. Voir aussi [AIA:art5(1); RGPD:art22(1)] et [note]."
        assert extract_citations(text) == ["AIA:art5(1)", "RGPD:art22(1)"]

    def test_scores(self) -> None:
        text = "A [AIA:art5(1)] B [AIA:art99] C [AIA:article5]"
        s = citation_scores(text, context_units=["AIA:art5(2)"], gold_units=GOLD)
        assert s["citation_validity"] == pytest.approx(2 / 3)
        # Au niveau article : art5 est dans le contexte, art99 est inventé.
        assert s["citation_precision"] == 0.5
        assert s["citation_recall"] == 0.5

    def test_no_citation(self) -> None:
        s = citation_scores("Sans citation.", ["AIA:art5(1)"], GOLD)
        assert s == {"citation_validity": None, "citation_precision": None, "citation_recall": 0.0}
