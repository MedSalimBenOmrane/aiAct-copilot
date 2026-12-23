"""Les lignes directrices de la Commission n'entrent JAMAIS dans le corpus ni dans un index.

Trois garde-fous :
1. aucune phrase des PDF n'apparaît dans ``units.jsonl`` ;
2. les sources du corpus (``config/corpus.yaml``, ``corpus_manifest.json``) ne
   citent que des documents EUR-Lex ;
3. aucun module de ``src/aiact`` ne lit ``data/guidelines`` en dehors du module
   qui les télécharge (un futur indexeur qui s'y brancherait ferait échouer ce test).
   Seule exception : l'outil de relecture lit les métadonnées de
   ``config/guidelines.yaml`` (statut de projet) pour avertir le relecteur ; il ne
   touche ni aux PDF ni aux cas.
"""

import json
import re

import pytest

from aiact.config import AI_SYSTEM_ROOT
from aiact.ingestion.build import load_units
from aiact.ingestion.clean import normalize_text
from aiact.ingestion.download import load_sources
from aiact.ingestion.guidelines import (
    guidelines_dir,
    load_guidelines,
    load_guidelines_manifest,
    pdf_pages,
)

UNITS = AI_SYSTEM_ROOT / "data" / "processed" / "units.jsonl"
CORPUS_MANIFEST = AI_SYSTEM_ROOT / "data" / "processed" / "corpus_manifest.json"
SRC = AI_SYSTEM_ROOT / "src" / "aiact"
GUIDELINES = guidelines_dir()

pytestmark = pytest.mark.skipif(
    not (GUIDELINES / "manifest.json").exists() or not UNITS.exists(),
    reason="lignes directrices ou corpus absents",
)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", normalize_text(text)).casefold()


def _sentences(text: str, n: int = 40) -> list[str]:
    """Phrases longues d'un document, réparties sur tout le texte."""
    flat = " ".join(text.split())
    candidates = [s for s in re.split(r"(?<=[.;:])\s+", flat) if 80 <= len(s) <= 400]
    step = max(1, len(candidates) // n)
    return candidates[::step][:n]


def test_no_guideline_sentence_in_units() -> None:
    corpus = _squash(" ".join(u["text"] for u in load_units(UNITS)))
    for doc in load_guidelines():
        text = "\n".join(pdf_pages((GUIDELINES / doc.filename).read_bytes()))
        sentences = _sentences(text)
        assert len(sentences) >= 10, doc.key
        leaked = [s for s in sentences if _squash(s) in corpus]
        assert leaked == [], f"{doc.key} : phrases présentes dans units.jsonl : {leaked[:2]}"


def test_corpus_sources_are_eurlex_only() -> None:
    guideline_urls = {d.url for d in load_guidelines()}
    sources = load_sources()
    assert all(re.fullmatch(r"[0-9]{5}[A-Z][0-9]{4}(-[0-9]{8})?", s.celex) for s in sources)
    manifest = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    hashes = {d["sha256"] for d in load_guidelines_manifest(GUIDELINES)["documents"].values()}
    assert not hashes & {s["sha256"] for s in manifest["sources"]}
    assert {u["act"] for u in load_units(UNITS)} <= {"AIA", "RGPD"}
    assert not any(url in CORPUS_MANIFEST.read_text(encoding="utf-8") for url in guideline_urls)


# Métadonnées seulement (config/guidelines.yaml) : aucun accès aux PDF ni aux cas.
METADATA_ONLY = {SRC / "evaluation" / "review.py"}
CONTENT_ACCESS = ("guidelines_dir", "pdf_pages", "cases", "data/guidelines", "manifest")


def test_no_module_reads_guidelines_except_the_downloader() -> None:
    allowed = {SRC / "ingestion" / "guidelines.py", *METADATA_ONLY}
    offenders = [
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if path not in allowed
        and re.search(r"guidelines", path.read_text(encoding="utf-8"), re.IGNORECASE)
    ]
    assert offenders == []


def test_review_tool_reads_guideline_metadata_only() -> None:
    for path in METADATA_ONLY:
        text = path.read_text(encoding="utf-8")
        imports = re.findall(r"from aiact\.ingestion\.guidelines import ([^\n]+)", text)
        assert imports == ["Guideline, load_guidelines"], imports
        used = [
            name for name in CONTENT_ACCESS if re.search(rf"\bguidelines?\.{name}|{name}\(", text)
        ]
        assert used == [], f"{path.name} : accès au contenu des lignes directrices : {used}"
