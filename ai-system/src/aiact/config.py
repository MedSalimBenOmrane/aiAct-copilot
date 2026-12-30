"""Chargement de la configuration YAML (aucune valeur codée en dur ailleurs)."""

import copy
import os
from pathlib import Path
from typing import Any

import yaml

AI_SYSTEM_ROOT = Path(os.environ.get("AIACT_ROOT") or Path(__file__).resolve().parents[2])
DEFAULT_CONFIG_PATH = AI_SYSTEM_ROOT / "config" / "default.yaml"
DATABASE_URL_ENV_VAR = "AIACT_DATABASE_URL"


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Lit un fichier YAML de configuration.

    Raises:
        ValueError: Si le fichier est vide ou n'est pas un dictionnaire.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"configuration vide ou mal formée : {path}")
    return raw


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Fusionne récursivement `override` dans une COPIE PROFONDE de `base`.

    Correction e.6 : le dépôt de référence utilisait `dict.copy()`
    (superficiel), si bien que chaque variante modifiait la configuration de
    base. Ici, `base` et `override` ne sont jamais modifiés.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def database_url(config: dict[str, Any]) -> str:
    """URL de la base : variable d'environnement prioritaire, sinon `database.url`."""
    return os.environ.get(DATABASE_URL_ENV_VAR) or config["database"]["url"]
