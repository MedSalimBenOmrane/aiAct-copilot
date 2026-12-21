"""Contrôles du corpus V1 versionné (data/processed), chantier A, étape 5."""

import json
from pathlib import Path

import pytest

from aiact.config import AI_SYSTEM_ROOT, load_config
from aiact.ingestion.build import (
    MANIFEST_FILE,
    UNITS_FILE,
    build_corpus,
    compute_corpus_version,
    load_units,
)
from aiact.ingestion.download import CORPUS_CONFIG_PATH, load_sources

CONFIG = load_config(CORPUS_CONFIG_PATH)
PROCESSED = AI_SYSTEM_ROOT / CONFIG["processed_dir"]
RAW = AI_SYSTEM_ROOT / CONFIG["raw_dir"]
OMNIBUS = "32026R1744"

pytestmark = pytest.mark.skipif(
    not (PROCESSED / UNITS_FILE).exists(), reason="corpus non construit"
)


@pytest.fixture(scope="module")
def units() -> dict[str, dict]:
    return {u["id"]: u for u in load_units(PROCESSED / UNITS_FILE)}


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((PROCESSED / MANIFEST_FILE).read_text(encoding="utf-8"))


def test_counts_match_table_of_contents(manifest: dict) -> None:
    for act, expected in CONFIG["expected_counts"].items():
        for unit_type, n in expected.items():
            assert manifest["counts"][act][unit_type] == n, (act, unit_type)
    assert manifest["counts"]["AIA"]["article"] == 113 + 6  # 4 bis, 60 bis, 75 bis-quinquies
    assert manifest["counts"]["AIA"]["considerant"] == 180
    assert manifest["counts"]["RGPD"] == manifest["counts"]["RGPD"] | {
        "article": 99,
        "considerant": 173,
    }


def test_corpus_version(units: dict[str, dict], manifest: dict) -> None:
    records = [{k: v for k, v in u.items() if k != "corpus_version"} for u in units.values()]
    version = compute_corpus_version(records)
    assert version == manifest["corpus_version"]
    assert {u["corpus_version"] for u in units.values()} == {version}
    assert manifest["total"] == len(units)


@pytest.mark.parametrize(
    ("unit_id", "unit_type", "snippet"),
    [
        ("AIA:art5(1)", "paragraphe", "Les pratiques en matière d'IA suivantes sont interdites"),
        ("AIA:art6(1)", "paragraphe", "est considéré comme étant à haut risque"),
        ("AIA:art4a", "article", "détection et à la correction des biais"),
        ("RGPD:art4(11)", "point", "«consentement» de la personne concernée"),
        ("RGPD:art33(1)", "paragraphe", "72 heures au plus tard"),
    ],
)
def test_known_units(units: dict[str, dict], unit_id: str, unit_type: str, snippet: str) -> None:
    unit = units[unit_id]
    assert unit["type"] == unit_type
    assert snippet in unit["text"]


def test_known_metadata(units: dict[str, dict]) -> None:
    assert units["AIA:art6(1)"]["path"] == "Chapitre III › Section 1 › Article 6"
    assert units["AIA:art6(1)"]["parent"] == "AIA:art6"
    assert units["AIA:art4a"]["title"].startswith("Article 4 bis — ")
    assert units["RGPD:art33(1)"]["path"] == "Chapitre IV › Section 2 › Article 33"


def test_omnibus_amendments(units: dict[str, dict]) -> None:
    touched = {uid for uid, u in units.items() if OMNIBUS in u["modified_by"]}
    assert {"AIA:art4a", "AIA:art4a(1)", "AIA:annXIV", "AIA:art5(1)"} <= touched
    assert not any(uid.startswith("RGPD:") for uid in touched)
    assert not any(units[uid]["type"] == "considerant" for uid in touched)


def test_clean_text(units: dict[str, dict]) -> None:
    for unit in units.values():
        assert unit["text"].strip(), unit["id"]
        assert not any(c in unit["text"] for c in "►◄▼\u00a0\u202f’"), unit["id"]


def test_rebuild_from_raw_is_identical(tmp_path: Path) -> None:
    build_corpus(load_sources(), RAW, tmp_path, expected_counts=CONFIG["expected_counts"])
    for name in (UNITS_FILE, MANIFEST_FILE):
        assert (tmp_path / name).read_bytes() == (PROCESSED / name).read_bytes(), name


def test_committed_report_is_up_to_date(manifest: dict) -> None:
    from aiact.ingestion.report import REPORT_PATH, build_report

    assert REPORT_PATH.read_text(encoding="utf-8") == build_report()
