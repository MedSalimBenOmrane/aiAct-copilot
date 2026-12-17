"""Messages d'abstention bilingues et leur détection.

Les questions sont environ 80 % en français et 20 % en anglais, et la
réponse suit la langue de la question : l'abstention doit donc être
reconnue dans les deux langues (le dépôt de référence ne connaissait qu'un
message français).
"""

from typing import Literal

Language = Literal["fr", "en"]

ABSTENTION_TEXTS: dict[str, str] = {
    "fr": "Information non trouvée dans les textes.",
    "en": "Information not found in the texts.",
}


def abstention_text(language: str) -> str:
    """Message d'abstention dans la langue demandée (français par défaut)."""
    return ABSTENTION_TEXTS.get(language, ABSTENTION_TEXTS["fr"])


def is_abstention(text: str) -> bool:
    """True si `text` contient l'un des messages d'abstention (casse ignorée)."""
    lowered = text.casefold()
    return any(message.casefold() in lowered for message in ABSTENTION_TEXTS.values())
