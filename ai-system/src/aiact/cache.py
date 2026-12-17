"""Caches disque portables pour tout ce qui coûte cher.

- Clé = SHA-256 du JSON canonique d'un objet décrivant le calcul (modèle,
  paramètres, texte…). Une clé ne doit contenir ni chemin absolu ni nom de
  machine : le même calcul donne la même clé sur toutes les machines.
- Valeurs JSON (résultats de recherche, réponses de LLM) ou tableaux `.npy`
  float32 little-endian sans pickle (vecteurs), lisibles sur toute plateforme.
- Racine relative à `ai-system/` (`cache.root` dans la config) : le dossier
  peut être copié tel quel d'une machine à l'autre.
- Écriture atomique (fichier temporaire puis `replace`) : un arrêt brutal ne
  laisse pas d'entrée corrompue.
"""

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

from aiact.config import AI_SYSTEM_ROOT

VECTOR_DTYPE = np.dtype("<f4")
_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]*$")


class NonPortableKeyError(ValueError):
    """La clé de cache contient un chemin absolu (dépend de la machine)."""


def _looks_absolute(value: str) -> bool:
    return PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _check_portable(obj: Any) -> None:
    if isinstance(obj, str):
        if _looks_absolute(obj):
            raise NonPortableKeyError(f"chemin absolu dans une clé de cache : {obj!r}")
    elif isinstance(obj, dict):
        for key, value in obj.items():
            _check_portable(key)
            _check_portable(value)
    elif isinstance(obj, list | tuple):
        for value in obj:
            _check_portable(value)


def canonical_json(obj: Any) -> str:
    """JSON stable : clés triées, sans espaces, UTF-8."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def cache_key(obj: Any) -> str:
    """Empreinte SHA-256 portable d'un objet JSON."""
    _check_portable(obj)
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def resolve_cache_root(config: dict[str, Any], base: Path = AI_SYSTEM_ROOT) -> Path:
    """Racine du cache : `cache.root`, obligatoirement relative à `ai-system/`."""
    root = config["cache"]["root"]
    if _looks_absolute(root):
        raise NonPortableKeyError(f"cache.root doit être relatif à ai-system/ : {root!r}")
    return base / root


def _atomic_write(path: Path, write: Callable[[Any], None], mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, mode, **({"encoding": "utf-8"} if "b" not in mode else {})) as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class _DiskCache:
    suffix = ""

    def __init__(self, root: Path, namespace: str) -> None:
        if not _NAMESPACE_RE.match(namespace):
            raise ValueError(f"espace de noms invalide : {namespace!r}")
        self.directory = root / namespace

    def path_for(self, key_obj: Any) -> Path:
        key = cache_key(key_obj)
        return self.directory / key[:2] / f"{key}{self.suffix}"

    def __contains__(self, key_obj: Any) -> bool:
        return self.path_for(key_obj).exists()

    def __len__(self) -> int:
        if not self.directory.exists():
            return 0
        return sum(1 for _ in self.directory.glob(f"*/*{self.suffix}"))


class JsonCache(_DiskCache):
    """Cache de valeurs JSON (résultats de recherche, réponses de LLM, verdicts du juge)."""

    suffix = ".json"

    def get(self, key_obj: Any) -> Any | None:
        path = self.path_for(key_obj)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["value"]

    def put(self, key_obj: Any, value: Any) -> None:
        record = {"key": key_obj, "value": value}
        text = json.dumps(record, ensure_ascii=False, sort_keys=True, indent=1)
        _atomic_write(self.path_for(key_obj), lambda f: f.write(text), "w")

    def get_or_compute(self, key_obj: Any, compute: Callable[[], Any]) -> Any:
        path = self.path_for(key_obj)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["value"]
        value = compute()
        self.put(key_obj, value)
        return value


class VectorCache(_DiskCache):
    """Cache de matrices de vecteurs, en `.npy` float32 little-endian, sans pickle."""

    suffix = ".npy"

    def get(self, key_obj: Any) -> np.ndarray | None:
        path = self.path_for(key_obj)
        if not path.exists():
            return None
        return np.load(path, allow_pickle=False)

    def put(self, key_obj: Any, vectors: np.ndarray) -> None:
        array = np.ascontiguousarray(vectors, dtype=VECTOR_DTYPE)
        _atomic_write(self.path_for(key_obj), lambda f: np.save(f, array, allow_pickle=False), "wb")

    def get_or_compute(self, key_obj: Any, compute: Callable[[], np.ndarray]) -> np.ndarray:
        cached = self.get(key_obj)
        if cached is not None:
            return cached
        self.put(key_obj, compute())
        cached = self.get(key_obj)
        assert cached is not None
        return cached
