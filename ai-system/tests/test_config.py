"""Tests du chargement de configuration et de deep_merge (correction e.6)."""

from pathlib import Path

import pytest

from aiact.config import DEFAULT_CONFIG_PATH, database_url, deep_merge, load_config
from aiact.domain.budget import create_selector
from aiact.domain.guardrails import create_guardrail
from aiact.domain.pipeline import PipelineConfig


class TestDefaultConfig:
    def test_default_config_builds_domain_objects(self) -> None:
        config = load_config(DEFAULT_CONFIG_PATH)
        create_selector(config["selection"])
        create_guardrail(config["guardrails"]["input"])
        create_guardrail(config["guardrails"]["output"])
        PipelineConfig(
            retrieve_k=config["pipeline"]["retrieve_k"],
            rerank_top_n=config["pipeline"]["rerank_top_n"],
            budget_total=config["budget"]["total"],
            reserve_answer=config["budget"]["reserve_answer"],
        )

    def test_no_candidate_is_chosen_in_default_config(self) -> None:
        """Règle 3 : aucun candidat inventé. Ces choix appartiennent aux phases 1 à 3."""
        config = load_config(DEFAULT_CONFIG_PATH)
        for section in ("chunking", "embedding", "retrieval", "reranking", "llm"):
            assert section not in config

    def test_empty_file_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)


class TestDeepMerge:
    def test_keeps_sibling_keys(self) -> None:
        base = {"llm": {"model": "a", "temperature": 0.0}}
        assert deep_merge(base, {"llm": {"model": "b"}}) == {
            "llm": {"model": "b", "temperature": 0.0}
        }

    def test_never_mutates_base_or_override(self) -> None:
        base = {"retrieval": {"bm25": {"k1": 1.5}}}
        override = {"retrieval": {"bm25": {"k1": 0.9}}}
        merged = deep_merge(base, override)
        merged["retrieval"]["bm25"]["k1"] = 42
        assert base == {"retrieval": {"bm25": {"k1": 1.5}}}
        assert override == {"retrieval": {"bm25": {"k1": 0.9}}}

    def test_non_dict_value_replaces(self) -> None:
        assert deep_merge({"a": {"b": 1}}, {"a": [1, 2]}) == {"a": [1, 2]}


class TestDatabaseUrl:
    def test_env_var_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AIACT_DATABASE_URL", "postgresql://x@y/z")
        assert database_url({"database": {"url": "postgresql://default"}}) == "postgresql://x@y/z"

    def test_falls_back_to_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("AIACT_DATABASE_URL", raising=False)
        assert database_url({"database": {"url": "postgresql://default"}}) == "postgresql://default"
