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

import yaml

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
CURATED_CASES_FILE = "cases_curated.yaml"
CASE_MODES = ("headings", "sections", "curated")
GUIDELINE_STATUSES = ("final", "draft")
CATEGORIES = {
    "in": "Dans le champ",
    "out": "Hors champ",
    "filter": "Dans le champ, mais exempté (article 6, paragraphe 3)",
    "other": "Autres cas",
}
_SECTION_RE = re.compile(r"^(?P<num>\d+(?:\.\d+)+)\.?\s+(?P<title>[A-Z‘'].*)$")
_FOOTNOTE_ZONE_LINES = 15
_PRACTICAL_RE = re.compile(r"^(?:[a-z]\)\s*)?Practical examples? of", re.IGNORECASE)
_EXAMPLES_PARA_RE = re.compile(r"^\(\d+\).*\bexamples of AI systems\b", re.IGNORECASE)
_SUB_BULLET_RE = re.compile(r"^o\s+")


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
    cases: tuple[str, ...] = ("headings",)  # modes d'extraction (CASE_MODES)
    status: str = "final"  # "draft" : projet non adopté (GUIDELINE_STATUSES)

    @property
    def is_draft(self) -> bool:
        return self.status == "draft"

    @property
    def filename(self) -> str:
        return f"{self.key}.pdf"


@dataclass(frozen=True)
class Case:
    """Un exemple ou cas pratique extrait d'un document."""

    page: int
    heading: str
    text: str
    section: str = ""
    category: str = ""
    paragraph: int | None = None


def load_guidelines(path: Path = GUIDELINES_CONFIG_PATH) -> list[Guideline]:
    config = load_config(path)
    documents = []
    for raw in config["documents"]:
        fields = {k: str(v) for k, v in raw.items() if k != "cases"}
        modes = tuple(raw.get("cases", ("headings",)))
        unknown = set(modes) - set(CASE_MODES)
        if unknown:
            raise ValueError(f"{raw['key']} : modes de cas inconnus {sorted(unknown)}")
        if fields.get("status", "final") not in GUIDELINE_STATUSES:
            raise ValueError(
                f"{raw['key']} : status {fields['status']!r} hors de {list(GUIDELINE_STATUSES)}"
            )
        documents.append(Guideline(**fields, cases=modes))
    return documents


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


def _category(header: str) -> str:
    text = header.casefold()
    if "exempt" in text or "filter" in text:
        return "filter"
    if "outside" in text or "not " in text or "would not" in text:
        return "out"
    if "within" in text or "falling" in text:
        return "in"
    return "other"


def extract_section_cases(pages: Sequence[str]) -> list[Case]:
    """Cas des blocs « Practical examples… » rattachés à leur section.

    Une section est un titre numéroté (« 3.3.2. Point 3(a): … »). Un bloc
    commence par « a) Practical examples of AI systems falling within | outside
    | … exempted by the filter… » (catégorie in, out, filter) ou par un
    paragraphe numéroté qui annonce des « examples of AI systems » ; il
    s'arrête au bloc suivant, au paragraphe numéroté suivant ou à une section.
    Chaque puce (-, –) est un cas ; une sous-puce « o » est un cas précédé de
    l'amorce de sa puce ; un intertitre court (« Information tools ») préfixe
    les cas qui le suivent.
    """
    lines = [(i, line.strip()) for i, page in enumerate(pages, 1) for line in page.splitlines()]
    cases: list[Case] = []
    section = ""
    block: str | None = None
    header_open = False
    subtitle = ""
    items: list[tuple[int, list[str], str]] = []  # page, lignes, préfixe
    lead = ""

    def flush() -> None:
        for page, body, prefix in items:
            text = _join(body)
            if text:
                cases.append(Case(page, "", f"{prefix}{text}", section, block or "other"))
        items.clear()

    def footnote_zone(start: int, page: int) -> bool:
        """Fin de page après une ligne vide : notes de bas de page (même sans numéro)."""
        rest = [t for pg, t in lines[start:] if pg == page and t and not _NOISE_RE.match(t)]
        return (
            0 < len(rest) <= _FOOTNOTE_ZONE_LINES
            and start < len(lines)
            and lines[-1][0] > page
            and not any(
                _BULLET_RE.match(t)
                or _SUB_BULLET_RE.match(t)
                or _SECTION_RE.match(t)
                or _PRACTICAL_RE.match(t)
                or re.match(r"^\(\d+\)", t)
                for t in rest
            )
        )

    k = 0
    while k < len(lines):
        page, text = lines[k]
        k += 1
        if not text and block is not None and items and footnote_zone(k, page):
            while k < len(lines) and lines[k][0] == page:
                k += 1
            continue
        if not text or _NOISE_RE.match(text) or "....." in text:
            continue
        if _FOOTNOTE_RE.match(text) and block is not None:
            while k < len(lines) and lines[k][0] == page:
                k += 1
            continue
        section_match = _SECTION_RE.match(text)
        if section_match and not text.endswith(":") and len(text) < 160:
            flush()
            block, section = None, text
            continue
        if _PRACTICAL_RE.match(text) or _EXAMPLES_PARA_RE.match(text):
            flush()
            block, header_open, subtitle, lead = _category(text), True, "", ""
            continue
        if text.startswith("(") and re.match(r"^\(\d+\)", text):
            flush()
            block = None
            continue
        if block is None:
            continue
        if _SUB_BULLET_RE.match(text):
            header_open = False
            if items and not lead and _join(items[-1][1]).endswith(":"):
                lead = _join(items.pop()[1])
            items.append((page, [_SUB_BULLET_RE.sub("", text)], f"{lead} " if lead else ""))
            continue
        if _BULLET_RE.match(text):
            header_open = False
            body = _BULLET_RE.sub("", text)
            if body.rstrip().endswith(":"):
                lead = body.strip()
                continue
            lead = ""
            items.append((page, [body], f"{subtitle} — " if subtitle else ""))
            continue
        previous = items[-1][1][-1] if items else ""
        is_subtitle = (
            len(text) < 75
            and text[:1].isupper()
            and not text.endswith((".", ";", ":", ","))
            and (not items or previous.rstrip().endswith((".", ";")))
        )
        short = len(text) < 60
        if header_open and short and text[:1].islower():
            continue  # suite du titre du bloc
        if header_open and is_subtitle:
            header_open, subtitle = False, text
            continue
        if header_open:
            # exemple rédigé sans puce, juste sous le titre du bloc
            header_open = False
            items.append((page, [text], f"{subtitle} — " if subtitle else ""))
            continue
        if is_subtitle:
            subtitle, lead = text, ""
            continue
        if lead and not items:
            lead = f"{lead} {text}"
        elif items:
            items[-1][1].append(text)
    flush()
    return cases


def load_curated_cases(path: Path) -> dict[str, list[Case]]:
    """Cas relevés à la lecture (``data/guidelines/cases_curated.yaml``), par document."""
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, list[Case]] = {}
    for row in raw.get("cases", []):
        category = str(row.get("category", "other"))
        if category not in CATEGORIES:
            raise ValueError(f"{path} : category {category!r} hors de {list(CATEGORIES)}")
        case = Case(
            page=int(row["page"]),
            heading="",
            text=" ".join(str(row["text"]).split()),
            section=str(row["section"]),
            category=category,
            paragraph=int(row["paragraph"]) if row.get("paragraph") is not None else None,
        )
        out.setdefault(str(row["doc"]), []).append(case)
    return out


def _grouped(cases: Sequence[Case], key: str, prefix: str) -> list[str]:
    out: list[str] = []
    section = category = None
    for n, case in enumerate(cases, 1):
        if case.section != section:
            section, category = case.section, None
            out += [f"**{section or '(sans section)'}**", ""]
        if case.category != category:
            category = case.category
            out += [f"*{CATEGORIES.get(category, category)}*", ""]
        para = f", § {case.paragraph}" if case.paragraph is not None else ""
        out.append(f"- `{key}#{prefix}{n}` (p. {case.page}{para}) : {case.text}")
    return out


def write_cases_md(
    documents: Sequence[Guideline], directory: Path, manifest: dict[str, Any]
) -> dict[str, int]:
    """Écrit ``cases.md`` ; renvoie le nombre de cas par document.

    Trois sources de cas, selon les modes du document (``cases:`` dans
    ``config/guidelines.yaml``), chacune avec ses propres identifiants stables :
    ``clé#n`` (blocs « Exemple(s) »), ``clé#sN`` (blocs « Practical examples »
    par section), ``clé#cN`` (cas relevés à la lecture, résumés, dans
    ``cases_curated.yaml``). Les pages sont celles du PDF.
    """
    curated = load_curated_cases(directory / CURATED_CASES_FILE)
    out = [
        "# Cas pratiques des lignes directrices de la Commission",
        "",
        "Généré par `python -m aiact.ingestion.guidelines`. Hors corpus : ces textes ne sont",
        "jamais indexés ; ils servent de source aux questions de classification du jeu de test",
        "(`source` = identifiant du cas + page). Pages du PDF.",
        "",
        "- `clé#n` : blocs « Exemple(s) » / « Example(s) » (extraction automatique, texte",
        "  d'origine) ;",
        "- `clé#sN` : blocs « Practical examples » rattachés à leur section (extraction",
        "  automatique, texte d'origine) ;",
        "- `clé#cN` : cas décrits dans le texte, relevés à la lecture section par section",
        "  (résumés en français, `cases_curated.yaml`).",
        "",
    ]
    counts: dict[str, int] = {}
    for doc in documents:
        entry = manifest["documents"][doc.key]
        pages = pdf_pages((directory / doc.filename).read_bytes())
        out += [
            f"## {doc.key} — {doc.topic}",
            "",
            f"{entry['title']} ({entry['date']}, {entry['language']}, {entry['pages']} pages) — "
            f"[PDF]({entry['url']})",
            "",
        ]
        total = 0
        if "headings" in doc.cases:
            cases = extract_cases(pages)
            total += len(cases)
            if cases:
                out += ["### Exemples sous un titre", ""]
            heading = None
            for n, case in enumerate(cases, 1):
                if case.heading != heading:
                    heading = case.heading
                    out += [f"**{heading}**", ""]
                out.append(f"- `{doc.key}#{n}` (p. {case.page}) : {case.text}")
            out += [""] if cases else []
        if "sections" in doc.cases:
            cases = extract_section_cases(pages)
            total += len(cases)
            out += [
                "### Cas par section (« Practical examples »)",
                "",
                *_grouped(cases, doc.key, "s"),
            ]
            out += [""]
        if "curated" in doc.cases:
            cases = curated.get(doc.key, [])
            total += len(cases)
            out += ["### Cas relevés à la lecture (résumés)", "", *_grouped(cases, doc.key, "c")]
            out += [""]
        if not total:
            out += ["Aucun cas repéré.", ""]
        counts[doc.key] = total
    text = "\n".join(out).rstrip("\n") + "\n"
    (directory / CASES_FILE).write_text(text, encoding="utf-8", newline="\n")
    return counts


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
    counts = write_cases_md(documents, directory, manifest)
    for key, n in counts.items():
        print(f"{n:>5}  {key}")
    print(f"{sum(counts.values())} cas écrits dans {directory / CASES_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
