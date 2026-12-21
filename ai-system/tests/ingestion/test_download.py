"""Tests du téléchargement unique des sources EUR-Lex (Cellar)."""

import hashlib
import json
from pathlib import Path

import pytest

from aiact.ingestion.download import (
    DisallowedSourceError,
    MissingAmendmentError,
    Source,
    check_url,
    extract_metadata,
    load_sources,
    source_url,
    sync,
)

CONSOLIDATED = """<html><body>
<p class="hd-modifiers">Modifié par:</p>
<table><tr><td><p class="arrow">
<a href="http://publications.europa.eu/resource/celex/32026R1744" title="32026R1744">►M1</a>
</p></td><td><p class="title-fam-member-star">
<a href="http://publications.europa.eu/resource/celex/32026R1744" title="32026R1744">
RÈGLEMENT (UE) 2026/1744 DU PARLEMENT EUROPÉEN ET DU CONSEIL
 du 8 juillet 2026</a></p></td></tr></table>
<p class="hd-modifiers">Rectifié par:</p>
<table><tr><td><p class="arrow">
<a href="http://publications.europa.eu/resource/celex/32024R1689R%2803%29"
   title="32024R1689R(03)">►C1</a></p></td>
<td><p class="title-fam-member">
<a title="32024R1689R(03)">Rectificatif, JO L 1 du 1.1.2025, p. 1 (2024/1689)</a>
</p></td></tr></table>
<div class="eli-main-title" id="tit_1">
<p class="title-doc-first">RÈGLEMENT (UE) 2024/1689 DU PARLEMENT EUROPÉEN</p>
<p class="title-doc-first">du 13 juin 2024</p>
</div>
</body></html>"""

ORIGINAL = """<html><body>
<div class="eli-main-title" id="tit_1">
<p class="oj-doc-ti">RÈGLEMENT (UE) 2016/679 DU PARLEMENT EUROPÉEN</p>
</div></body></html>"""

AIA = Source(celex="02024R1689-20260727", act="AIA", role="consolidated")
RGPD = Source(celex="32016R0679", act="RGPD", role="original")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeFetch:
    def __init__(self, pages: dict[str, bytes]) -> None:
        self.pages = pages
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        return self.pages[url]


def _pages(**overrides: bytes) -> dict[str, bytes]:
    pages = {
        source_url(AIA.celex): CONSOLIDATED.encode(),
        source_url(RGPD.celex): ORIGINAL.encode(),
    }
    pages.update({source_url(k): v for k, v in overrides.items()})
    return pages


def _sync(raw: Path, fetch: FakeFetch, **kwargs):
    return sync([AIA, RGPD], raw, fetch=fetch, now=lambda: "2026-12-21T10:00:00Z", **kwargs)


class TestUrls:
    def test_source_url_uses_cellar_https(self) -> None:
        assert source_url("32016R0679R(02)") == (
            "https://publications.europa.eu/resource/celex/32016R0679R%2802%29"
        )

    @pytest.mark.parametrize(
        "url",
        [
            "https://publications.europa.eu/resource/celex/32024R1689",
            "http://publications.europa.eu/resource/cellar/abc/DOC_1",
            "https://eur-lex.europa.eu/legal-content/FR/TXT/HTML/?uri=CELEX:32024R1689",
        ],
    )
    def test_allowed_hosts(self, url: str) -> None:
        check_url(url)

    @pytest.mark.parametrize(
        "url",
        [
            "https://example.com/32024R1689",
            "https://publications.europa.eu.evil.com/x",
            "file:///etc/passwd",
            "ftp://publications.europa.eu/x",
        ],
    )
    def test_other_hosts_are_refused(self, url: str) -> None:
        with pytest.raises(DisallowedSourceError):
            check_url(url)


class TestMetadata:
    def test_consolidated(self) -> None:
        meta = extract_metadata(CONSOLIDATED.encode(), AIA)
        assert meta["title"] == "RÈGLEMENT (UE) 2024/1689 DU PARLEMENT EUROPÉEN du 13 juin 2024"
        assert meta["consolidation_date"] == "2026-07-27"
        assert meta["amended_by"] == [
            {
                "marker": "M1",
                "celex": "32026R1744",
                "title": "RÈGLEMENT (UE) 2026/1744 DU PARLEMENT EUROPÉEN ET DU CONSEIL "
                "du 8 juillet 2026",
            },
            {
                "marker": "C1",
                "celex": "32024R1689R(03)",
                "title": "Rectificatif, JO L 1 du 1.1.2025, p. 1 (2024/1689)",
            },
        ]

    def test_original_has_no_consolidation(self) -> None:
        meta = extract_metadata(ORIGINAL.encode(), RGPD)
        assert meta["consolidation_date"] is None
        assert meta["amended_by"] == []
        assert meta["title"] == "RÈGLEMENT (UE) 2016/679 DU PARLEMENT EUROPÉEN"

    def test_required_amendment_missing_is_refused(self, tmp_path: Path) -> None:
        source = Source(
            celex=AIA.celex, act="AIA", role="consolidated", require_amended_by=("32099R0001",)
        )
        with pytest.raises(MissingAmendmentError, match="32099R0001"):
            sync([source], tmp_path, fetch=FakeFetch(_pages()), now=lambda: "t")


class TestSync:
    def test_first_run_writes_files_and_manifest(self, tmp_path: Path) -> None:
        report = _sync(tmp_path, FakeFetch(_pages()))
        assert report.status == {AIA.celex: "new", RGPD.celex: "new"}
        assert (tmp_path / "02024R1689-20260727.fra.html").read_bytes() == CONSOLIDATED.encode()
        manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
        entry = manifest["sources"][AIA.celex]
        assert entry == {
            "celex": AIA.celex,
            "act": "AIA",
            "role": "consolidated",
            "title": "RÈGLEMENT (UE) 2024/1689 DU PARLEMENT EUROPÉEN du 13 juin 2024",
            "consolidation_date": "2026-07-27",
            "amended_by": entry["amended_by"],
            "language": "fra",
            "url": source_url(AIA.celex),
            "file": "02024R1689-20260727.fra.html",
            "downloaded_at": "2026-12-21T10:00:00Z",
            "sha256": _sha(CONSOLIDATED.encode()),
        }

    def test_second_run_is_idempotent(self, tmp_path: Path) -> None:
        _sync(tmp_path, FakeFetch(_pages()))
        before = (tmp_path / "manifest.json").read_bytes()
        report = sync(
            [AIA, RGPD], tmp_path, fetch=FakeFetch(_pages()), now=lambda: "2027-01-01T00:00:00Z"
        )
        assert report.status == {AIA.celex: "unchanged", RGPD.celex: "unchanged"}
        assert (tmp_path / "manifest.json").read_bytes() == before  # date inchangée

    def test_changed_source_warns_and_keeps_old_copy(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _sync(tmp_path, FakeFetch(_pages()))
        changed = CONSOLIDATED.replace("13 juin", "14 juin").encode()
        report = _sync(tmp_path, FakeFetch(_pages(**{AIA.celex: changed})))
        assert report.status[AIA.celex] == "changed"
        assert report.changed == [AIA.celex]
        assert "a changé" in caplog.text
        assert (tmp_path / "02024R1689-20260727.fra.html").read_bytes() == CONSOLIDATED.encode()

    def test_changed_source_can_be_accepted(self, tmp_path: Path) -> None:
        _sync(tmp_path, FakeFetch(_pages()))
        changed = CONSOLIDATED.replace("13 juin", "14 juin").encode()
        report = _sync(tmp_path, FakeFetch(_pages(**{AIA.celex: changed})), accept_changes=True)
        assert report.status[AIA.celex] == "updated"
        manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["sources"][AIA.celex]["sha256"] == _sha(changed)

    def test_offline_checks_local_files_without_network(self, tmp_path: Path) -> None:
        _sync(tmp_path, FakeFetch(_pages()))
        fetch = FakeFetch({})
        report = _sync(tmp_path, fetch, offline=True)
        assert fetch.calls == []
        assert report.status == {AIA.celex: "unchanged", RGPD.celex: "unchanged"}

    def test_offline_detects_local_tampering(self, tmp_path: Path) -> None:
        _sync(tmp_path, FakeFetch(_pages()))
        (tmp_path / "32016R0679.fra.html").write_bytes(b"<html>edited</html>")
        report = _sync(tmp_path, FakeFetch({}), offline=True)
        assert report.status[RGPD.celex] == "corrupted"

    def test_offline_missing_file(self, tmp_path: Path) -> None:
        report = _sync(tmp_path, FakeFetch({}), offline=True)
        assert report.status == {AIA.celex: "missing", RGPD.celex: "missing"}


class TestLoadSources:
    def test_project_config(self) -> None:
        sources = load_sources()
        by_celex = {s.celex: s for s in sources}
        assert by_celex["02024R1689-20260727"].require_amended_by == ("32026R1744",)
        assert by_celex["32026R1744"].role == "control"
        assert {s.act for s in sources} == {"AIA", "RGPD", "OMNIBUS"}
