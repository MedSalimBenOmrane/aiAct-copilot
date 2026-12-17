"""Comptage de tokens pour le budget de contexte.

Les LLM sont dans le cloud et leurs tokenizers diffèrent (et ne sont pas
toujours publics) : on compte avec un encodage tiktoken fixe, qui sert
d'unité commune et stable pour le budget. Le coût réel, lui, est calculé à
partir de l'usage renvoyé par chaque fournisseur (`Generation`).
"""

from typing import Any

from aiact.domain.pipeline import CountTokens


def create_token_counter(config: dict[str, Any]) -> CountTokens:
    """Renvoie une fonction texte -> nombre de tokens.

    Args:
        config: Section `token_counter`, avec `encoding` (ex. "o200k_base").

    Raises:
        KeyError: Si `encoding` est absent.
    """
    import tiktoken

    try:
        encoding_name = config["encoding"]
    except KeyError as exc:
        raise KeyError("config de token_counter invalide : 'encoding' est requis") from exc
    encoding = tiktoken.get_encoding(encoding_name)

    def count_tokens(text: str) -> int:
        return len(encoding.encode(text, disallowed_special=()))

    return count_tokens
