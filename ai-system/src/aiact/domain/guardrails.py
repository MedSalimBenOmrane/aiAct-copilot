"""Garde-fou minimal (texte vide ou trop long), repris du dépôt de référence.

Une seule implémentation, sans dépendance externe : il vit donc dans le
domaine, sans port. Les règles plus riches (injection de prompt, refus
juridiques) viendront avec le routeur de l'agent.
"""

from typing import Any


class BasicGuardrail:
    """Rejette un texte vide ou dépassant une longueur maximale (en caractères)."""

    def __init__(self, max_length: int) -> None:
        self._max_length = max_length

    def check(self, text: str) -> tuple[bool, str]:
        """Renvoie (ok, raison) ; la raison est vide si ok vaut True."""
        if not text or not text.strip():
            return False, "Le texte est vide."
        if len(text) > self._max_length:
            return False, (
                f"Le texte dépasse la longueur maximale autorisée ({self._max_length} caractères)."
            )
        return True, ""


def create_guardrail(config: dict[str, Any]) -> BasicGuardrail:
    """Instancie le garde-fou depuis une section de config contenant `max_length`.

    Raises:
        KeyError: Si `max_length` est absent.
    """
    try:
        max_length = config["max_length"]
    except KeyError as exc:
        raise KeyError("config de garde-fou invalide : 'max_length' est requis") from exc
    return BasicGuardrail(max_length=max_length)
