"""Tests du compteur de tokens (vrai encodage tiktoken, adapté du dépôt de référence)."""

import pytest
import tiktoken

from aiact.adapters.tokens.tiktoken_counter import create_token_counter


class TestTokenCounter:
    def test_matches_real_encoding(self) -> None:
        count = create_token_counter({"encoding": "o200k_base"})
        text = "Article 6 : règles relatives à la classification des systèmes d'IA à haut risque."
        assert count(text) == len(tiktoken.get_encoding("o200k_base").encode(text))
        assert count(text) > 0

    def test_empty_text_is_zero(self) -> None:
        assert create_token_counter({"encoding": "o200k_base"})("") == 0

    def test_special_token_text_does_not_raise(self) -> None:
        # Un texte juridique ne doit jamais faire échouer le comptage.
        assert create_token_counter({"encoding": "o200k_base"})("<|endoftext|>") > 0

    def test_missing_encoding_raises(self) -> None:
        with pytest.raises(KeyError):
            create_token_counter({})
