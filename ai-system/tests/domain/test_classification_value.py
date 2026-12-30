"""Valeur de classification exposée par l'API (T-21) : une valeur autorisée ou None."""

import re

import pytest

from aiact.config import AI_SYSTEM_ROOT
from aiact.domain.answer_checks import ALLOWED_CLASSIFICATIONS, classification_value


def test_allowed_values_are_exactly_those_of_the_generation_prompt() -> None:
    raw = (AI_SYSTEM_ROOT / "config/phase3_generation.yaml").read_text("utf-8")
    listed = re.findall(r"exactement l'une de ces valeurs : (.+?)\.\s*$", raw, re.M)
    assert listed  # prompts A et B
    for values in listed:
        assert tuple(v.strip() for v in values.split(",")) == ALLOWED_CLASSIFICATIONS


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Réponse [1].\nClassification : haut risque", "haut risque"),
        ("Réponse [1].\n**Classification : interdit**", "interdit"),
        ("Réponse.\nclassification: Pas un système d’IA.", "pas un système d'IA"),
        (
            "Réponse.\nClassification : pas un modele d'IA a usage general",
            "pas un modèle d'IA à usage général",
        ),
        ("Réponse.\nClassification : risque minimal\n", "risque minimal"),
        # g004 (essai réel T-21) : formulation libre, hors des valeurs autorisées
        (
            "Non [2].\nClassification : pas un système d'IA à haut risque"
            " (dans le domaine de la répression)",
            None,
        ),
        ("Réponse sans ligne de classification [1].", None),
        ("Classification : interdit\nPuis : Classification : transparence", "interdit"),
        ("Classification : interdit\nClassification : transparence", "transparence"),
    ],
)
def test_classification_value(text: str, expected: str | None) -> None:
    assert classification_value(text) == expected


def test_contract_enum_matches_allowed_values() -> None:
    from typing import get_args

    from aiact.api.schemas import Classification

    assert get_args(Classification) == ALLOWED_CLASSIFICATIONS
