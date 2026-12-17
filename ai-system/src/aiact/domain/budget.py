"""Sélection des passages sous budget de tokens.

Repris du dépôt de référence : `TopKSelector`, réordonnancement anti
« lost in the middle » et `create_selector`. La sélection n'est pas une
famille de candidats comparés : il n'y a donc pas de port, seulement l'union
des deux stratégies disponibles (`Selector`).
"""

from typing import Any

from aiact.domain.models import Chunk, ScoredChunk
from aiact.domain.selection import RelativeThresholdSelector, SelectionConfig


def anti_lost_in_middle(selected: list[Chunk]) -> list[Chunk]:
    """Place le meilleur passage en tête et le 2e en queue.

    Les LLM sont moins attentifs au milieu d'un long contexte : le reste du
    classement (3e, 4e, …) est placé au milieu, dans son ordre d'origine.

    Returns:
        [meilleur, 3e, 4e, …, dernier, 2e].
    """
    if len(selected) <= 2:
        return selected
    return [selected[0], *selected[2:], selected[1]]


class TopKSelector:
    """Prend les passages par score décroissant et s'arrête au premier qui ne tient plus."""

    def select(self, query: str, chunks: list[ScoredChunk], context_budget: int) -> list[Chunk]:
        """Sélectionne sous `context_budget`, puis réordonne anti « lost in the middle »."""
        ordered = sorted(chunks, key=lambda scored: scored.score, reverse=True)
        selected: list[Chunk] = []
        total_tokens = 0
        for scored in ordered:
            if total_tokens + scored.chunk.n_tokens > context_budget:
                break
            selected.append(scored.chunk)
            total_tokens += scored.chunk.n_tokens
        return anti_lost_in_middle(selected)


Selector = TopKSelector | RelativeThresholdSelector

_RELATIVE_THRESHOLD_KEYS = ("min_abs_score", "log_margin", "drop_ratio", "max_chunks", "min_chunks")


def create_selector(config: dict[str, Any]) -> Selector:
    """Instancie la stratégie de sélection configurée.

    Args:
        config: Section `selection`, avec `strategy` parmi {"topk",
            "relative_threshold"} et, pour la seconde, une sous-section
            `relative_threshold` contenant les 5 clés de `SelectionConfig`.

    Raises:
        KeyError: Clé `strategy`, sous-section ou paramètre manquant.
        ValueError: Stratégie inconnue.
    """
    try:
        strategy = config["strategy"]
    except KeyError as exc:
        raise KeyError("config de sélection invalide : clé 'strategy' manquante") from exc

    if strategy == "topk":
        return TopKSelector()

    if strategy == "relative_threshold":
        try:
            rt_config = config["relative_threshold"]
        except KeyError as exc:
            raise KeyError(
                "config de sélection invalide : section 'relative_threshold' requise"
            ) from exc
        try:
            params = {key: rt_config[key] for key in _RELATIVE_THRESHOLD_KEYS}
        except KeyError as exc:
            raise KeyError(
                f"config de sélection invalide : clé {exc.args[0]!r} manquante dans "
                f"'selection.relative_threshold' (requis : {', '.join(_RELATIVE_THRESHOLD_KEYS)})"
            ) from exc
        return RelativeThresholdSelector(SelectionConfig(**params))

    raise ValueError(
        f"stratégie de sélection inconnue : {strategy!r} (attendu 'topk' ou 'relative_threshold')"
    )
