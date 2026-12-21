"""Lignes directrices de la Commission : téléchargement et cas pratiques (chantier B).

Ces documents servent à écrire des questions de classification pour le jeu de
test. Ils ne font PAS partie du corpus : ils n'entrent jamais dans
``units.jsonl`` ni dans un index (``tests/ingestion/test_guidelines_isolation.py``).

- ``data/guidelines/<clé>.pdf`` + ``manifest.json`` (titre, date, URL, SHA-256) ;
- ``data/guidelines/cases.md`` : exemples et cas pratiques, avec leur page.

Usage : ``python -m aiact.ingestion.guidelines [--offline] [--accept-changes]``
"""

import argparse
import hashlib
import io
import json
import logging
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aiact.config import AI_SYSTEM_ROOT, load_config
from aiact.ingestion.download import check_url, fetch_http

logger = logging.getLogger(__name__)

GUIDELINES_CONFIG_PATH = AI_SYSTEM_ROOT / "config" / "guidelines.yaml"
GUIDELINE_HOSTS = frozenset({"ec.europa.eu", "digital-strategy.ec.europa.eu"})
CASES_FILE = "cases.md"

_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s*)?(?P<word>Exemples?|Examples?)\b(?P<rest>.*)$")
_BULLET_RE = re.compile(r"^[—–•▪\-]\s*")
_STOP_RE = re.compile(r"^\(\d+\)|^\d+(?:\.\d+)+\.?\s+\S|^\d+\.\s+[A-ZÉÈ«‘]")
_FOOTNOTE_RE = re.compile(r"^\d{1,3}\s+[^\d.\s]")  # « 122 Pour une comparaison… »
_NOISE_RE = re.compile(r"^(?:\d{1,3}|FR|EN)$")
_DATE_RE = re.compile(r"(?:Bruxelles, le|Brussels,)\s+(\d{1,2})\.(\d{1,2})\.(\d{4})")
_MAX_BLOCK_LINES = 60


@dataclass(frozen=True)
class Guideline:
    """Un document de ``config/guidelines.yaml``."""

    key: str
    title: str
    topic: str
    language: str
    page_url: str
    url: str
    date: str | None = None  # si le PDF n'est pas daté (projets)

    @property
    def filename(self) -> str:
        return f"{self.key}.pdf"


@dataclass(frozen=True)
class Case:
    """Un exemple ou cas pratique extrait d'un document."""

    page: int
    heading: str
    text: str


def load_guidelines(path: Path = GUIDELINES_CONFIG_PATH) -> list[Guideline]:
    config = load_config(path)
    return [Guideline(**{k: str(v) for k, v in doc.items()}) for doc in config["documents"]]


def guidelines_dir(path: Path = GUIDELINES_CONFIG_PATH) -> Path:
    return AI_SYSTEM_ROOT / load_config(path)["dir"]


# --------------------------------------------------------------------------- PDF


def pdf_pages(data: bytes) -> list[str]:
    """Texte de chaque page d'un PDF."""
    from pypdf import PdfReader

    return [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]


def pdf_date(data: bytes) -> str | None:
    """Date d'adoption lue en première page (« Bruxelles, le 29.7.2025 »)."""
    match = _DATE_RE.search(pdf_pages(data)[0])
    if not match:
        return None
    day, month, year = (int(g) for g in match.groups())
    return f"{year:04d}-{month:02d}-{day:02d}"


def pdf_page_count(data: bytes) -> int:
    return len(pdf_pages(data))


# ---------------------------------------------------------------------- download


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fetch_pdf(url: str) -> bytes:
    return fetch_http(url, accept="application/pdf", allowed_hosts=GUIDELINE_HOSTS)


def load_guidelines_manifest(directory: Path) -> dict[str, Any]:
    path = directory / "manifest.json"
    if not path.exists():
        return {"documents": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def sync_guidelines(
    documents: Sequence[Guideline],
    directory: Path,
    *,
    fetch: Callable[[str], bytes] = _fetch_pdf,
    read_date: Callable[[bytes], str | None] = pdf_date,
    count_pages: Callable[[bytes], int] = pdf_page_count,
    now: Callable[[], str] = _utc_now,
    accept_changes: bool = False,
) -> dict[str, str]:
    """Télécharge les PDF absents ; idempotent ; prévient si un document a changé.

    Returns:
        Statut par clé : ``new``, ``unchanged``, ``changed`` (non écrit), ``updated``.
    """
    for doc in documents:
        check_url(doc.url, GUIDELINE_HOSTS)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = load_guidelines_manifest(directory)
    status: dict[str, str] = {}
    dirty = False
    for doc in documents:
        data = fetch(doc.url)
        if not data.startswith(b"%PDF"):
            raise ValueError(f"{doc.key} : la réponse n'est pas un PDF")
        sha = _sha256(data)
        known = manifest["documents"].get(doc.key)
        path = directory / doc.filename
        if known and known["sha256"] == sha and path.exists():
            status[doc.key] = "unchanged"
            continue
        if known and known["sha256"] != sha and not accept_changes:
            status[doc.key] = "changed"
            logger.warning("%s : le document a changé ; copie locale conservée", doc.key)
            continue
        path.write_bytes(data)
        manifest["documents"][doc.key] = {
            "title": doc.title,
            "topic": doc.topic,
            "date": read_date(data) or doc.date,
            "language": doc.language,
            "page_url": doc.page_url,
            "url": doc.url,
            "file": doc.filename,
            "pages": count_pages(data),
            "downloaded_at": now(),
            "sha256": sha,
        }
        status[doc.key] = "new" if known is None else "updated"
        dirty = True
    if dirty:
        manifest["documents"] = dict(sorted(manifest["documents"].items()))
        text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        (directory / "manifest.json").write_text(text, encoding="utf-8", newline="\n")
    return status


# ------------------------------------------------------------------------- cas


def _join(lines: list[str]) -> str:
    text = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if text.endswith("-") and not text.endswith(" -"):
            text += line  # mot coupé en fin de ligne
        else:
            text += (" " if text else "") + line
    return " ".join(text.split())


def extract_cases(pages: Sequence[str]) -> list[Case]:
    """Blocs « Exemple(s) … » / « Example: … » et leurs items à puces, avec leur page.

    Un bloc commence par une ligne qui débute par « Exemple », « Exemples »,
    « Example » ou « Examples » (majuscule, éventuellement numérotée) et
    s'arrête au paragraphe numéroté suivant (« (12) »), à un titre de section
    ou à un nouveau bloc. Chaque item à puces (—, –, •) devient un cas ; un
    bloc sans puces donne un seul cas.
    """
    lines = [(i, line) for i, page in enumerate(pages, 1) for line in page.splitlines()]
    cases: list[Case] = []
    k = 0
    while k < len(lines):
        page, line = lines[k]
        match = _HEADING_RE.match(line.strip())
        if not match:
            k += 1
            continue
        rest = match["rest"].strip()
        inline = rest.startswith(":")
        heading_lines = [] if inline else [line.strip()]
        body_start_page = page
        items: list[tuple[int, list[str]]] = []
        loose: list[str] = [rest[1:].strip()] if inline else []
        k += 1
        count = 0
        while k < len(lines) and count < _MAX_BLOCK_LINES:
            page, raw = lines[k]
            text = raw.strip()
            if _HEADING_RE.match(text) or _STOP_RE.match(text):
                break
            if _FOOTNOTE_RE.match(text):
                # notes de bas de page : le bloc reprend à la page suivante
                while k < len(lines) and lines[k][0] == page:
                    k += 1
                continue
            k += 1
            count += 1
            if not text or _NOISE_RE.match(text):
                continue
            if _BULLET_RE.match(text):
                items.append((page, [_BULLET_RE.sub("", text)]))
            elif items:
                items[-1][1].append(text)
            elif inline:
                loose.append(text)
            else:
                heading_lines.append(text)  # titre sur plusieurs lignes
        heading = _join(heading_lines) if heading_lines else match["word"]
        if items:
            cases.extend(Case(p, heading, _join(body)) for p, body in items)
        elif loose and _join(loose):
            cases.append(Case(body_start_page, heading, _join(loose)))
    return [c for c in cases if c.text]


def write_cases_md(
    documents: Sequence[Guideline], directory: Path, manifest: dict[str, Any]
) -> int:
    """Écrit ``cases.md`` ; renvoie le nombre de cas."""
    out = [
        "# Cas pratiques des lignes directrices de la Commission",
        "",
        "Extraits automatiquement par `python -m aiact.ingestion.guidelines` : blocs",
        "« Exemple(s) » / « Example(s) » et leurs items, avec la page du PDF. Hors corpus :",
        "ces textes ne sont jamais indexés ; ils servent de source aux questions de",
        "classification du jeu de test (`source` = clé du document + page).",
        "",
    ]
    total = 0
    for doc in documents:
        entry = manifest["documents"][doc.key]
        cases = extract_cases(pdf_pages((directory / doc.filename).read_bytes()))
        total += len(cases)
        out += [
            f"## {doc.key} — {doc.topic}",
            "",
            f"{entry['title']} ({entry['date']}, {entry['language']}, {entry['pages']} pages) — "
            f"[PDF]({entry['url']})",
            "",
        ]
        heading = None
        for n, case in enumerate(cases, 1):
            if case.heading != heading:
                heading = case.heading
                out += [f"**{heading}**", ""]
            out.append(f"- `{doc.key}#{n}` (p. {case.page}) : {case.text}")
        out += ["" if cases else "Aucun bloc d'exemples repéré.", ""]
    text = "\n".join(out).rstrip("\n") + "\n"
    (directory / CASES_FILE).write_text(text, encoding="utf-8", newline="\n")
    return total


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="régénérer cases.md seulement")
    parser.add_argument("--accept-changes", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    documents = load_guidelines()
    directory = guidelines_dir()
    if not args.offline:
        for key, status in sync_guidelines(
            documents, directory, accept_changes=args.accept_changes
        ).items():
            print(f"{status:>10}  {key}")
    manifest = load_guidelines_manifest(directory)
    total = write_cases_md(documents, directory, manifest)
    print(f"{total} cas écrits dans {directory / CASES_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
