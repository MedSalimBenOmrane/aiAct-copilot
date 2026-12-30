"""Schémas Pydantic v2 : requête, événements du flux SSE, réponses (contrat OpenAPI)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Mêmes valeurs que aiact.domain.answer_checks.ALLOWED_CLASSIFICATIONS (vérifié par un test).
Classification = Literal[
    "interdit",
    "haut risque",
    "transparence",
    "risque minimal",
    "pas un système d'IA",
    "pas un modèle d'IA à usage général",
]

QUESTION_MAX_CHARS = 2000  # = api.question_max_chars (vérifié au démarrage)


class QuestionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=QUESTION_MAX_CHARS)
    user_ref: str = Field(
        min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$",
        description="Identifiant pseudonyme fourni par le backend web (jamais un e-mail)",
    )  # fmt: skip
    request_id: str = Field(
        pattern=r"^[A-Za-z0-9-]{8,64}$",
        description="Obligatoire ; renvoyé deux fois, il ne relance jamais de génération (409)",
    )

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question vide")
        return v


class Problem(BaseModel):
    type: str
    title: str
    status: int
    detail: str
    instance: str | None = None


class NoticeEvent(BaseModel):
    text: str = Field(description="Avis du code avant la réponse (article inexistant…)")


class TextEvent(BaseModel):
    text: str = Field(description="Morceau de texte à ajouter à l'affichage")


class ReplacedEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RefusalEvent(BaseModel):
    reason: Literal["off_topic", "insufficient_passages", "prompt_leak"]


class Source(BaseModel):
    n: int = Field(description="Numéro cité dans la réponse, [n]")
    chunk_id: str
    act: str
    unit: str
    article: str
    title: str | None
    excerpt: str = Field(description="Extrait du passage cité (jamais dans les traces)")


class SourcesEvent(BaseModel):
    sources: list[Source]


class CorpusSource(BaseModel):
    act: str
    celex: str
    role: str
    date: str | None


class Corpus(BaseModel):
    version: str
    sources: list[CorpusSource]


class DoneEvent(BaseModel):
    request_id: str
    route: str
    attempts: int
    model: str
    service_tier: str
    fallbacks: list[str]
    replaced: bool
    first_display_s: float | None
    complete_s: float
    classification: Classification | None = Field(
        description="Ligne « Classification » de la réponse affichée si sa valeur est l'une des "
        "valeurs autorisées par le prompt, sinon null (absente, non demandée ou formulation libre)"
    )
    corpus: Corpus


EVENT_MODELS: dict[str, type[BaseModel]] = {
    "notice": NoticeEvent,
    "text": TextEvent,
    "replaced": ReplacedEvent,
    "refusal": RefusalEvent,
    "sources": SourcesEvent,
    "error": Problem,
    "done": DoneEvent,
}


class ArticlePart(BaseModel):
    id: str
    text: str


class ArticleOut(BaseModel):
    id: str
    act: str
    title: str | None
    path: str | None
    text: str
    parts: list[ArticlePart]
    corpus_version: str


class Health(BaseModel):
    status: str
    checks: dict[str, bool] = {}
