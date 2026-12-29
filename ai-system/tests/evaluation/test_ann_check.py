"""T-14 : index HNSW face à la recherche exacte (fonctions pures)."""

from aiact.evaluation.ann_check import hnsw_sql, overlap, summarize


def test_overlap_at_k_and_window() -> None:
    exact = ["a", "b", "c", "d"]
    assert overlap(exact, ["b", "a", "x", "d"], 2) == 1.0  # même ensemble, ordre libre
    assert overlap(exact, ["a", "x", "c", "d"], 2) == 0.5
    assert overlap(exact, ["a"], 4) == 0.25  # HNSW renvoie moins de résultats
    assert overlap([], [], 3) == 1.0


def test_summarize_latency_and_recall() -> None:
    s = summarize([0.5, 1.0, 0.75], [0.001, 0.003, 0.002])
    assert s["recall_mean"] == 0.75 and s["recall_min"] == 0.5 and s["identical"] == 1
    assert s["latency_ms_median"] == 2.0


def test_hnsw_sql_is_partial_expression_index() -> None:
    sql = hnsw_sql("paragraph_header__qwen3-0.6b", 1024)
    assert "USING hnsw ((embedding::vector(1024)) vector_cosine_ops)" in sql
    assert "WHERE index_name = 'paragraph_header__qwen3-0.6b'" in sql
