"""Modèles de données du domaine (dataclasses standard, aucune dépendance externe)."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LegalUnit:
    """Plus petite unité annotée du corpus, produite par l'ingestion EUR-Lex.

    Attributes:
        id: Identifiant canonique (cf. `aiact.domain.legal`), ex. "AIA:art6(1)".
        text: Texte officiel de l'unité (version française).
        heading: Intitulé de l'article ou de l'annexe parente, s'il existe.
        kind: Type d'unité (article, paragraphe, point, annexe, point_annexe, considerant).
        parent: Identifiant de l'article ou de l'annexe parente (None au premier niveau).
        path: Chemin dans l'acte, ex. "Chapitre I › Article premier".
    """

    id: str
    text: str
    heading: str = ""
    kind: str = ""
    parent: str | None = None
    path: str = ""


@dataclass
class Chunk:
    """Un passage indexable, produit par une stratégie de découpage.

    Attributes:
        id: Identifiant unique du passage.
        text: Contenu textuel.
        source: Code de l'acte d'origine ("AIA", "RGPD").
        n_tokens: Nombre de tokens du texte.
        units: Identifiants canoniques des unités juridiques couvertes par le
            passage (au niveau paragraphe). C'est ce qui rend les métriques
            comparables entre stratégies de découpage.
        metadata: Métadonnées libres (titre, position…).
    """

    id: str
    text: str
    source: str
    n_tokens: int
    units: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredChunk:
    """Un passage associé à un score de pertinence (plus haut = plus pertinent)."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Generation:
    """Sortie brute d'un appel LLM, avec l'usage nécessaire au suivi coût/latence.

    Attributes:
        text: Texte généré.
        model: Identifiant du modèle réellement appelé.
        input_tokens: Tokens facturés en entrée (selon le fournisseur).
        output_tokens: Tokens facturés en sortie.
    """

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Answer:
    """La réponse produite par le pipeline pour une question.

    Attributes:
        text: Texte de la réponse (ou message d'abstention).
        sources: Actes cités par les passages retenus (ex. ["AIA", "RGPD"]).
        units: Unités juridiques couvertes par les passages retenus.
        selected_chunk_ids: Identifiants des passages transmis au LLM.
        tokens_used: Tokens consommés (entrée + sortie) ; 0 si le LLM n'a pas été appelé.
        abstained: True si le système s'est abstenu (refus ou information absente).
        meta: Diagnostics (étage d'arrêt, latence, sorties de chaque étage…).
    """

    text: str
    sources: list[str]
    units: list[str]
    selected_chunk_ids: list[str]
    tokens_used: int
    abstained: bool
    meta: dict[str, Any] = field(default_factory=dict)
