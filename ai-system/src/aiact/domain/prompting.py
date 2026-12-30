"""Prompt utilisateur des réponses : extraits numérotés [n] puis question (format de la phase 3)."""

from collections.abc import Sequence

from aiact.domain.models import Chunk


def format_passages(passages: Sequence[Chunk]) -> str:
    return "\n\n".join(f"[{i}] {p.text}" for i, p in enumerate(passages, start=1))


def build_user_prompt(template: str, question: str, passages: Sequence[Chunk]) -> str:
    return template.replace("{passages}", format_passages(passages)).replace("{question}", question)
