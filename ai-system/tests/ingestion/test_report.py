"""Tests du rapport de contrôle du corpus (URL EUR-Lex, tirage, unités modifiées)."""

import pytest

from aiact.ingestion.report import eurlex_url, modified_by, sample

MANIFEST = {
    "sources": [
        {"celex": "02024R1689-20260727", "act": "AIA", "role": "consolidated"},
        {"celex": "32024R1689", "act": "AIA", "role": "original"},
        {"celex": "02016R0679-20160504", "act": "RGPD", "role": "consolidated"},
        {"celex": "32016R0679", "act": "RGPD", "role": "original"},
    ]
}
BASE = "https://eur-lex.europa.eu/legal-content/FR/TXT/HTML/?uri=CELEX:"


@pytest.mark.parametrize(
    ("unit_id", "expected"),
    [
        ("AIA:art5(1)", BASE + "02024R1689-20260727#art_5"),
        ("AIA:art4a", BASE + "02024R1689-20260727#art_4a"),
        ("AIA:annVIII(A.1)", BASE + "02024R1689-20260727#anx_VIII"),
        ("AIA:rec12", BASE + "32024R1689#rct_12"),
        ("RGPD:art4(11)", BASE + "02016R0679-20160504#art_4"),
    ],
)
def test_eurlex_url(unit_id: str, expected: str) -> None:
    assert eurlex_url(unit_id, MANIFEST) == expected


def _units(n: int) -> list[dict]:
    return [{"id": f"AIA:rec{i}", "modified_by": []} for i in range(1, n + 1)]


def test_sample_is_reproducible_and_without_repeats() -> None:
    units = _units(50)
    first = sample(units, 10, seed=1689)
    assert [u["id"] for u in first] == [u["id"] for u in sample(units, 10, seed=1689)]
    assert len({u["id"] for u in first}) == 10
    assert [u["id"] for u in first] != [u["id"] for u in sample(units, 10, seed=7)]


def test_modified_by() -> None:
    units = _units(3)
    units[1]["modified_by"] = ["32026R1744"]
    units[2]["modified_by"] = ["32024R1689R(01)", "32026R1744"]
    assert [u["id"] for u in modified_by(units, "32026R1744")] == ["AIA:rec2", "AIA:rec3"]


def test_render_report_markdown() -> None:
    from aiact.ingestion.report import render_report

    units = [
        {
            "id": f"AIA:rec{i}",
            "type": "considerant",
            "title": f"Considérant {i}",
            "text": f"Texte {i}.",
            "modified_by": ["32026R1744"] if i == 2 else [],
        }
        for i in range(1, 4)
    ]
    manifest = {
        **MANIFEST,
        "corpus_version": "abc",
        "total": 3,
        "counts": {"AIA": {"considerant": 3}},
    }
    text = render_report(units, manifest, n=2, seed=1, celex="32026R1744", known=("AIA:rec1",))
    assert text.startswith("# Rapport de contrôle du corpus\n")
    assert "`abc`" in text
    assert "| AIA | 0 | 0 | 0 | 3 | 0 | 0 | 3 |" in text
    assert "## 2 unités tirées au hasard (graine 1)" in text
    assert "## Unités modifiées par 32026R1744 (1)" in text
    assert f"[EUR-Lex]({BASE}32024R1689#rct_2)" in text
    assert text == render_report(
        units, manifest, n=2, seed=1, celex="32026R1744", known=("AIA:rec1",)
    )  # déterministe : pas d'horodatage
    assert text.endswith("\n") and "\r" not in text
