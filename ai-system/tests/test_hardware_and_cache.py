"""Tests de la configuration matérielle et des caches portables."""

from pathlib import Path

import numpy as np
import pytest

from aiact.cache import (
    JsonCache,
    NonPortableKeyError,
    VectorCache,
    cache_key,
    resolve_cache_root,
)
from aiact.config import load_config
from aiact.hardware import HardwareConfig


class TestHardwareConfig:
    def test_default_config_targets_final_machine(self) -> None:
        hw = HardwareConfig.from_config(load_config())
        assert hw.max_vram_gb == 4.0
        assert hw.precision == "fp16"
        assert hw.batch_size >= 1

    @pytest.mark.parametrize(
        ("field", "value"),
        [("device", "tpu"), ("precision", "int3"), ("batch_size", 0), ("max_vram_gb", 0)],
    )
    def test_invalid_values_rejected(self, field: str, value: object) -> None:
        kwargs = {"device": "auto", "batch_size": 8, "precision": "fp16", "max_vram_gb": 4.0}
        kwargs[field] = value
        with pytest.raises(ValueError):
            HardwareConfig(**kwargs)  # type: ignore[arg-type]

    def test_fits_depends_on_precision(self) -> None:
        fp16 = HardwareConfig("auto", 8, "fp16", 4.0)
        fp32 = HardwareConfig("auto", 8, "fp32", 4.0)
        # ~568 M paramètres : 1,06 Go en fp16, 2,1 Go en fp32 (+50 % de marge).
        assert fp16.fits(568e6)
        assert fp32.fits(568e6)
        # 1,5 G paramètres en fp16 : 2,8 Go de poids, 4,2 Go avec la marge -> refusé.
        assert not fp16.fits(1.5e9)
        assert fp16.fits(1.2e9)
        assert not fp32.fits(1.2e9)


class TestCacheKey:
    def test_stable_and_order_independent(self) -> None:
        assert cache_key({"a": 1, "b": [1, 2]}) == cache_key({"b": [1, 2], "a": 1})
        assert cache_key({"a": 1}) != cache_key({"a": 2})

    @pytest.mark.parametrize("path", ["/home/u/model", "C:\\Users\\x\\m", "C:/models/x"])
    def test_absolute_paths_rejected(self, path: str) -> None:
        with pytest.raises(NonPortableKeyError):
            cache_key({"model": path})

    def test_relative_paths_and_model_ids_allowed(self) -> None:
        cache_key({"model": "org/model-name", "file": "data/corpus.json"})

    def test_cache_root_must_be_relative(self, tmp_path: Path) -> None:
        assert resolve_cache_root({"cache": {"root": ".cache"}}, tmp_path) == tmp_path / ".cache"
        with pytest.raises(NonPortableKeyError):
            resolve_cache_root({"cache": {"root": "/abs/cache"}}, tmp_path)


class TestJsonCache:
    def test_get_or_compute_calls_once(self, tmp_path: Path) -> None:
        cache = JsonCache(tmp_path, "llm")
        calls: list[int] = []

        def compute() -> dict:
            calls.append(1)
            return {"text": "réponse", "tokens": 3}

        key = {"model": "m", "prompt": "p"}
        assert cache.get(key) is None
        assert cache.get_or_compute(key, compute) == {"text": "réponse", "tokens": 3}
        assert cache.get_or_compute(key, compute) == {"text": "réponse", "tokens": 3}
        assert len(calls) == 1
        assert key in cache
        assert len(cache) == 1

    def test_files_are_relocatable(self, tmp_path: Path) -> None:
        """Copier le dossier du cache ailleurs (autre machine) le rend toujours utilisable."""
        JsonCache(tmp_path / "pc1", "search").put({"q": "x"}, [1, 2])
        (tmp_path / "pc1").rename(tmp_path / "pc2")
        assert JsonCache(tmp_path / "pc2", "search").get({"q": "x"}) == [1, 2]

    def test_invalid_namespace(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            JsonCache(tmp_path, "../evil")


class TestVectorCache:
    def test_round_trip_float32_little_endian(self, tmp_path: Path) -> None:
        cache = VectorCache(tmp_path, "embeddings")
        vectors = np.arange(12, dtype=np.float64).reshape(3, 4)
        result = cache.get_or_compute({"model": "m", "texts": ["a", "b", "c"]}, lambda: vectors)
        assert result.dtype == np.dtype("<f4")
        np.testing.assert_array_equal(result, vectors.astype(np.float32))

        path = cache.path_for({"model": "m", "texts": ["a", "b", "c"]})
        header = path.read_bytes()[:128]
        assert b"'descr': '<f4'" in header

    def test_no_pickle(self, tmp_path: Path) -> None:
        cache = VectorCache(tmp_path, "embeddings")
        with pytest.raises((TypeError, ValueError)):
            cache.put({"k": 1}, np.array([object()], dtype=object))
