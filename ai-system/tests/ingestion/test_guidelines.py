"""Tests des lignes directrices : téléchargement, extraction des cas, isolement du corpus."""

import json
from pathlib import Path

import pytest

from aiact.ingestion.download import DisallowedSourceError
from aiact.ingestion.guidelines import (
    GUIDELINE_HOSTS,
    Case,
    Guideline,
    extract_cases,
    load_guidelines,
    sync_guidelines,
)

DOC = Guideline(
    key="prohibited",
    title="Lignes directrices art. 5",
    topic="pratiques interdites",
    language="fra",
    page_url="https://digital-strategy.ec.europa.eu/en/library/x",
    url="https://ec.europa.eu/newsroom/dae/redirection/document/1",
)


class TestSync:
    def _sync(self, tmp_path: Path, data: bytes, **kw):
        return sync_guidelines(
            [DOC],
            tmp_path,
            fetch=lambda url: data,
            read_date=lambda data: "2025-07-29",
            count_pages=lambda data: 160,
            now=lambda: "2026-12-21T00:00:00Z",
            **kw,
        )

    def test_writes_pdf_and_manifest(self, tmp_path: Path) -> None:
        status = self._sync(tmp_path, b"%PDF-1.7 a")
        assert status == {"prohibited": "new"}
        assert (tmp_path / "prohibited.pdf").read_bytes() == b"%PDF-1.7 a"
        entry = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["documents"][
            "prohibited"
        ]
        assert entry["title"] == "Lignes directrices art. 5"
        assert entry["date"] == "2025-07-29"
        assert entry["url"] == DOC.url
        assert entry["pages"] == 160
        assert len(entry["sha256"]) == 64

    def test_idempotent_and_warns_on_change(self, tmp_path: Path) -> None:
        self._sync(tmp_path, b"%PDF-1.7 a")
        manifest = (tmp_path / "manifest.json").read_bytes()
        assert self._sync(tmp_path, b"%PDF-1.7 a") == {"prohibited": "unchanged"}
        assert (tmp_path / "manifest.json").read_bytes() == manifest
        assert self._sync(tmp_path, b"%PDF-1.7 b") == {"prohibited": "changed"}
        assert (tmp_path / "prohibited.pdf").read_bytes() == b"%PDF-1.7 a"

    def test_refuses_non_pdf(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="PDF"):
            self._sync(tmp_path, b"<html>erreur</html>")

    def test_refuses_other_hosts(self, tmp_path: Path) -> None:
        bad = Guideline(**{**DOC.__dict__, "url": "https://example.com/doc.pdf"})
        with pytest.raises(DisallowedSourceError):
            sync_guidelines([bad], tmp_path, fetch=lambda url: b"%PDF")

    def test_hosts(self) -> None:
        assert {"ec.europa.eu", "digital-strategy.ec.europa.eu"} <= GUIDELINE_HOSTS


class TestExtractCases:
    PAGES = [
        "(10) Texte courant, par exemple un renvoi.\n"
        "Exemples de traitement injustifié au titre de l'article 5\n"
        "— Une autorité fiscale classe les bénéficiaires\n"
        "selon leur nationalité.\n"
        "— Une banque note ses clients\n",
        "d'après leurs réseaux sociaux.\n"
        "(11) Paragraphe suivant, hors exemple.\n"
        "Example: A provider develops a credit scoring tool\n"
        "for companies only.\n"
        "2.6. Next section\n",
    ]

    def test_cases_with_page(self) -> None:
        cases = extract_cases(self.PAGES)
        assert [(c.page, c.heading, c.text) for c in cases] == [
            (
                1,
                "Exemples de traitement injustifié au titre de l'article 5",
                "Une autorité fiscale classe les bénéficiaires selon leur nationalité.",
            ),
            (
                1,
                "Exemples de traitement injustifié au titre de l'article 5",
                "Une banque note ses clients d'après leurs réseaux sociaux.",
            ),
            (2, "Example", "A provider develops a credit scoring tool for companies only."),
        ]

    def test_heading_at_page_bottom_before_footnotes(self) -> None:
        pages = [
            "Texte.\nExemples de traitements injustifiés par rapport au comportement\n"
            "social, interdits par l'article 5:\n \n"
            "122 Pour une comparaison, voir D. Hadwick.\n123 Ibid.\n",
            "— Une autorité classe les familles.\n(160) Suite.\n",
        ]
        assert extract_cases(pages) == [
            Case(
                2,
                "Exemples de traitements injustifiés par rapport au comportement "
                "social, interdits par l'article 5:",
                "Une autorité classe les familles.",
            )
        ]

    def test_lowercase_mentions_are_not_cases(self) -> None:
        assert extract_cases(["exemple, dans le cas d'un assistant virtuel.\n"]) == []


class TestProjectConfig:
    def test_seven_documents(self) -> None:
        docs = load_guidelines()
        assert len(docs) == 7
        assert all(d.url.startswith("https://ec.europa.eu/") for d in docs)


class TestSectionCases:
    """Mode « sections » : blocs « Practical examples… » rattachés à leur section."""

    PAGES = [
        "3.3.2. Point 3(a): AI systems intended to be used to determine access\n"
        "(219) Texte courant hors exemple.\n"
        "a) Practical examples of AI systems falling within the high-risk use case of point 3(a)\n"
        "- Automated admissions systems intended to be used to review student applications\n"
        "and decide on admission.\n"
        "- School assignment systems used by municipalities.\n",
        "51\n"
        "b) Practical examples of AI systems falling outside the high-risk use case of point 3(a)\n"
        "Information tools\n"
        "- Chatbot for admission information answering general questions.\n"
        "– AI systems for verification, such as:\n"
        "o AI based solutions to unlock a smartphone.\n"
        "o AI-based login authentication.\n"
        "c) Practical examples of AI systems falling within the use case but exempted "
        "by the filter\n"
        "mechanism in Article 6(3)\n"
        "- File handling tools that index applications.\n"
        "3.3.3. Point 3(b): AI systems intended to be used to evaluate learning outcomes\n"
        "(222) Suite.\n",
    ]

    def test_cases_with_section_category_and_page(self) -> None:
        from aiact.ingestion.guidelines import extract_section_cases

        cases = extract_section_cases(self.PAGES)
        rows = [(c.page, c.section, c.category, c.text) for c in cases]
        section = "3.3.2. Point 3(a): AI systems intended to be used to determine access"
        assert rows == [
            (1, section, "in", "Automated admissions systems intended to be used to review "
             "student applications and decide on admission."),
            (1, section, "in", "School assignment systems used by municipalities."),
            (2, section, "out", "Information tools — Chatbot for admission information "
             "answering general questions."),
            (2, section, "out", "AI systems for verification, such as: AI based solutions to "
             "unlock a smartphone."),
            (2, section, "out", "AI systems for verification, such as: AI-based login "
             "authentication."),
            (2, section, "filter", "File handling tools that index applications."),
        ]  # fmt: skip

    def test_example_without_bullet(self) -> None:
        from aiact.ingestion.guidelines import extract_section_cases

        pages = [
            "3.2.5. The supply of gas use case in critical infrastructure\n"
            "a) Practical example of an AI system falling outside of the high-risk use case "
            "of the supply\n"
            "of gas\n"
            "AI system used as a predictive maintenance tool for gas pipeline monitoring "
            "by analysing\n"
            "operational data. Such AI system does not directly control safety functions.\n"
            "3.2.6. The supply of heating use case in critical infrastructure\n"
        ]
        [case] = extract_section_cases(pages)
        assert case.category == "out"
        assert case.text.startswith("AI system used as a predictive maintenance tool")
        assert case.text.endswith("does not directly control safety functions.")


class TestCuratedCases:
    def test_load_and_validate(self, tmp_path: Path) -> None:
        from aiact.ingestion.guidelines import load_curated_cases

        path = tmp_path / "curated.yaml"
        path.write_text(
            "cases:\n"
            "  - doc: definition-ai-system\n"
            "    section: '5.2 Systèmes exclus'\n"
            "    page: 12\n"
            "    paragraph: 48\n"
            "    category: out\n"
            "    text: Programme d'échecs MiniMax sans apprentissage.\n",
            encoding="utf-8",
        )
        cases = load_curated_cases(path)
        assert cases["definition-ai-system"][0].category == "out"
        assert cases["definition-ai-system"][0].paragraph == 48

    def test_rejects_unknown_category(self, tmp_path: Path) -> None:
        from aiact.ingestion.guidelines import load_curated_cases

        path = tmp_path / "curated.yaml"
        path.write_text(
            "cases:\n  - {doc: d, section: s, page: 1, category: maybe, text: t}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="category"):
            load_curated_cases(path)


class TestGuidelineStatus:
    def test_project_drafts_are_marked(self) -> None:
        from aiact.ingestion.guidelines import load_guidelines

        drafts = {g.key for g in load_guidelines() if g.is_draft}
        assert drafts == {
            "draft-high-risk-general",
            "draft-high-risk-annex-i",
            "draft-high-risk-annex-iii",
        }

    def test_unknown_status_is_refused(self, tmp_path) -> None:
        from aiact.ingestion.guidelines import load_guidelines

        path = tmp_path / "g.yaml"
        path.write_text(
            "dir: x\ndocuments:\n  - {key: k, title: t, topic: t, language: fra,"
            " page_url: u, url: u, status: beta}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="status"):
            load_guidelines(path)
