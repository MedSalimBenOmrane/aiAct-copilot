"""Tests de la construction du corpus (units.jsonl + corpus_manifest.json)."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from aiact.ingestion.build import (
    UNIT_FIELDS,
    BuildError,
    build_corpus,
    compute_corpus_version,
    load_units,
)
from aiact.ingestion.download import Source, source_url, sync

FIXTURES = Path(__file__).parents[1] / "fixtures" / "eurlex"
SOURCES = [
    Source(celex="02024R1689-20260727", act="AIA", role="consolidated"),
    Source(celex="32024R1689", act="AIA", role="original"),
    Source(celex="32026R1744", act="OMNIBUS", role="control"),
]
EXPECTED = {"AIA": {"article": 4, "annexe": 4, "considerant": 2}}


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    consolidated = (FIXTURES / "mini_consolidated.html").read_bytes()
    pages = {
        source_url("02024R1689-20260727"): consolidated,
        source_url("32024R1689"): (FIXTURES / "mini_original.html").read_bytes(),
        source_url("32026R1744"): b"<html><body><p>Omnibus</p></body></html>",
    }
    raw = tmp_path / "raw"
    sync(SOURCES, raw, fetch=pages.__getitem__, now=lambda: "2026-12-21T00:00:00Z")
    return raw


def _build(raw: Path, out: Path, expected=EXPECTED):
    return build_corpus(SOURCES, raw, out, expected_counts=expected)


class TestBuild:
    def test_writes_units_and_manifest(self, raw_dir: Path, tmp_path: Path) -> None:
        out = tmp_path / "processed"
        result = _build(raw_dir, out)
        lines = (out / "units.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        assert list(records[0]) == [*UNIT_FIELDS, "corpus_version"]
        assert {r["corpus_version"] for r in records} == {result.corpus_version}
        # ordre : articles, annexes, puis considérants
        assert records[0]["id"] == "AIA:art1"
        assert records[-1]["id"] == "AIA:rec2"
        assert not any(r["act"] == "OMNIBUS" for r in records)  # contrôle seulement

        manifest = json.loads((out / "corpus_manifest.json").read_text(encoding="utf-8"))
        assert manifest["corpus_version"] == result.corpus_version
        assert manifest["counts"]["AIA"]["article"] == 4
        assert manifest["counts"]["AIA"]["considerant"] == 2
        assert manifest["total"] == len(records)
        assert [s["celex"] for s in manifest["sources"]] == ["02024R1689-20260727", "32024R1689"]

    def test_corpus_version_is_hash_without_the_field(self, raw_dir: Path, tmp_path: Path) -> None:
        out = tmp_path / "processed"
        result = _build(raw_dir, out)
        records = load_units(out / "units.jsonl")
        stripped = [{k: v for k, v in r.items() if k != "corpus_version"} for r in records]
        assert compute_corpus_version(stripped) == result.corpus_version
        payload = "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in stripped
        )
        assert result.corpus_version == hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def test_rebuild_is_byte_identical(self, raw_dir: Path, tmp_path: Path) -> None:
        out = tmp_path / "processed"
        _build(raw_dir, out)
        first = (out / "units.jsonl").read_bytes(), (out / "corpus_manifest.json").read_bytes()
        _build(raw_dir, out)
        second = (out / "units.jsonl").read_bytes(), (out / "corpus_manifest.json").read_bytes()
        assert first == second
        assert b"\r\n" not in first[0]

    def test_count_mismatch_fails(self, raw_dir: Path, tmp_path: Path) -> None:
        with pytest.raises(BuildError, match="article"):
            _build(raw_dir, tmp_path / "out", {"AIA": {"article": 5}})

    def test_missing_expected_counts_fails(self, raw_dir: Path, tmp_path: Path) -> None:
        with pytest.raises(BuildError, match="RGPD"):
            _build(raw_dir, tmp_path / "out", {**EXPECTED, "RGPD": {"article": 99}})

    def test_tampered_raw_file_fails(self, raw_dir: Path, tmp_path: Path) -> None:
        (raw_dir / "32024R1689.fra.html").write_bytes(b"<html></html>")
        with pytest.raises(BuildError, match="32024R1689"):
            _build(raw_dir, tmp_path / "out")
        assert not (tmp_path / "out" / "units.jsonl").exists()

    def test_missing_raw_file_fails(self, raw_dir: Path, tmp_path: Path) -> None:
        shutil.rmtree(raw_dir)
        with pytest.raises(BuildError):
            _build(raw_dir, tmp_path / "out")
