"""Téléchargement unique des sources EUR-Lex dans ``data/raw/`` (chantier A).

EUR-Lex refuse les clients automatiques (réponse 202 vide) ; les mêmes
documents sont servis par les données ouvertes de l'Office des publications
(Cellar), par négociation de contenu : ``/resource/celex/<CELEX>`` en
XHTML et en français. Jamais le PDF.

Chaque fichier est décrit dans ``data/raw/manifest.json`` (CELEX, titre, date
de consolidation, actes modificatifs, langue, URL, date de téléchargement,
SHA-256). La commande est idempotente : si le document servi est identique,
rien n'est réécrit. S'il a changé, elle prévient et garde l'ancienne copie
(sauf ``--accept-changes``).

Usage : ``python -m aiact.ingestion.download [--offline] [--accept-changes]``
"""

import argparse
import hashlib
import json
import logging
import re
import sys
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from lxml import html

from aiact.config import AI_SYSTEM_ROOT, load_config

logger = logging.getLogger(__name__)

CORPUS_CONFIG_PATH = AI_SYSTEM_ROOT / "config" / "corpus.yaml"
CELLAR_CELEX_URL = "https://publications.europa.eu/resource/celex/"
# Seuls les domaines de l'UE sont acceptés, y compris après redirection.
ALLOWED_HOSTS = frozenset({"publications.europa.eu", "eur-lex.europa.eu"})
ROLES = ("consolidated", "original", "control")
MAX_BYTES = 50 * 1024 * 1024
TIMEOUT_S = 120
_CONSOLIDATION_RE = re.compile(r"-(?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})$")

Fetch = Callable[[str], bytes]


class DisallowedSourceError(ValueError):
    """URL hors des domaines autorisés de l'UE."""


class MissingAmendmentError(ValueError):
    """La version consolidée n'intègre pas un acte modificatif exigé."""


@dataclass(frozen=True)
class Source:
    """Un document à télécharger (cf. ``config/corpus.yaml``).

    Attributes:
        celex: Numéro CELEX (``02024R1689-20260727`` pour une consolidation).
        act: Code de l'acte (``AIA``, ``RGPD``, ``OMNIBUS``).
        role: ``consolidated`` (articles, annexes), ``original`` (considérants)
            ou ``control`` (téléchargé pour contrôle, jamais indexé).
        require_amended_by: CELEX des actes que l'en-tête « Modifié par » ou
            « Rectifié par » doit citer ; sinon le téléchargement échoue.
        language: Code de langue de l'Office des publications.
    """

    celex: str
    act: str
    role: str
    require_amended_by: tuple[str, ...] = ()
    language: str = "fra"

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"rôle inconnu : {self.role!r} (attendu {ROLES})")

    @property
    def filename(self) -> str:
        return f"{self.celex}.{self.language}.html"


@dataclass
class SyncReport:
    """Résultat d'une synchronisation, par CELEX.

    Statuts : ``new``, ``unchanged``, ``changed`` (non écrit), ``updated``
    (changement accepté), ``missing`` et ``corrupted`` (mode hors ligne).
    """

    status: dict[str, str] = field(default_factory=dict)

    @property
    def changed(self) -> list[str]:
        return [celex for celex, s in self.status.items() if s == "changed"]

    @property
    def ok(self) -> bool:
        return all(s in ("new", "unchanged", "updated") for s in self.status.values())


def source_url(celex: str) -> str:
    """URL Cellar d'un document par son CELEX."""
    return CELLAR_CELEX_URL + quote(celex, safe="")


def check_url(url: str, allowed_hosts: frozenset[str] = ALLOWED_HOSTS) -> None:
    """Vérifie qu'une URL pointe vers un domaine autorisé.

    Raises:
        DisallowedSourceError: Schéma autre que http(s) ou domaine non autorisé.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.hostname not in allowed_hosts:
        raise DisallowedSourceError(f"source non autorisée : {url!r}")


class _CheckedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse toute redirection hors des domaines autorisés."""

    def __init__(self, allowed_hosts: frozenset[str]) -> None:
        super().__init__()
        self.allowed_hosts = allowed_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        check_url(newurl, self.allowed_hosts)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_http(
    url: str,
    *,
    language: str = "fra",
    accept: str = "application/xhtml+xml",
    allowed_hosts: frozenset[str] = ALLOWED_HOSTS,
) -> bytes:
    """Télécharge un document Cellar en XHTML, dans la langue demandée.

    Cellar redirige vers ``http://publications.europa.eu/resource/cellar/…`` :
    l'URL finale est vérifiée à son tour, et l'intégrité est assurée par le
    SHA-256 du manifeste.
    """
    check_url(url, allowed_hosts)
    request = urllib.request.Request(
        url,
        headers={
            "Accept": accept,
            "Accept-Language": language,
            "User-Agent": "aiact-corpus/0.1",
        },
    )
    opener = urllib.request.build_opener(_CheckedRedirectHandler(allowed_hosts))
    with opener.open(request, timeout=TIMEOUT_S) as response:
        check_url(response.geturl(), allowed_hosts)
        if response.status != 200:
            raise RuntimeError(f"{url} : statut HTTP {response.status}")
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise RuntimeError(f"{url} : document trop volumineux")
    if not data.strip():
        raise RuntimeError(f"{url} : réponse vide")
    return data


def parse_html(data: bytes) -> Any:
    """Analyse un document EUR-Lex, toujours en UTF-8 (jamais deviné)."""
    return html.fromstring(data, parser=html.HTMLParser(encoding="utf-8"))


def _text(element: Any) -> str:
    return " ".join(element.text_content().split())


def extract_metadata(data: bytes, source: Source) -> dict[str, Any]:
    """Titre, date de consolidation et actes modificatifs d'un document."""
    root = parse_html(data)
    lines = root.xpath('//*[@id="tit_1"]//p[contains(@class, "title-doc-first")]')
    if not lines:
        lines = root.xpath('//p[contains(@class, "oj-doc-ti")]')
    title_parts = [_text(p) for p in lines if not _text(p).startswith("(Texte")]
    title = " ".join(title_parts)

    match = _CONSOLIDATION_RE.search(source.celex)
    consolidation_date = f"{match['y']}-{match['m']}-{match['d']}" if match else None

    amended_by: list[dict[str, str]] = []
    for header in root.xpath('//p[contains(@class, "hd-modifiers")]'):
        table = header.getnext()
        if table is None or table.tag != "table":
            continue
        for row in table.iter("tr"):
            arrows = row.xpath('.//p[contains(@class, "arrow")]/a')
            titles = row.xpath('.//p[contains(@class, "title-fam-member")]')
            if not arrows or not titles:
                continue
            amended_by.append(
                {
                    "marker": _text(arrows[0]).lstrip("►").strip(),
                    "celex": arrows[0].get("title", "").strip(),
                    "title": _text(titles[0]),
                }
            )
    return {"title": title, "consolidation_date": consolidation_date, "amended_by": amended_by}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_manifest(raw_dir: Path) -> dict[str, Any]:
    path = raw_dir / "manifest.json"
    if not path.exists():
        return {"sources": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(raw_dir: Path, manifest: dict[str, Any]) -> None:
    manifest["sources"] = dict(sorted(manifest["sources"].items()))
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (raw_dir / "manifest.json").write_text(text, encoding="utf-8", newline="\n")


def _entry(source: Source, data: bytes, now: str) -> dict[str, Any]:
    meta = extract_metadata(data, source)
    cited = {act["celex"] for act in meta["amended_by"]}
    missing = [celex for celex in source.require_amended_by if celex not in cited]
    if missing:
        raise MissingAmendmentError(
            f"{source.celex} ne cite pas {missing} parmi ses actes modificatifs "
            f"({sorted(cited)}) : version refusée"
        )
    return {
        "celex": source.celex,
        "act": source.act,
        "role": source.role,
        **meta,
        "language": source.language,
        "url": source_url(source.celex),
        "file": source.filename,
        "downloaded_at": now,
        "sha256": _sha256(data),
    }


def sync(
    sources: Sequence[Source],
    raw_dir: Path,
    *,
    fetch: Fetch | None = None,
    now: Callable[[], str] = _utc_now,
    accept_changes: bool = False,
    offline: bool = False,
) -> SyncReport:
    """Télécharge les sources absentes et vérifie les autres.

    Args:
        sources: Documents à synchroniser.
        raw_dir: Dossier de destination (``data/raw``).
        fetch: Fonction URL -> octets (par défaut : HTTP vers Cellar).
        now: Horodatage du téléchargement (injecté pour les tests).
        accept_changes: Remplace une copie locale dont la source a changé.
        offline: Ne fait aucune requête : vérifie seulement les fichiers
            locaux par rapport au manifeste.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(raw_dir)
    report = SyncReport()
    dirty = False
    for source in sources:
        path = raw_dir / source.filename
        known = manifest["sources"].get(source.celex)
        if offline:
            if known is None or not path.exists():
                report.status[source.celex] = "missing"
            elif _sha256(path.read_bytes()) != known["sha256"]:
                report.status[source.celex] = "corrupted"
                logger.error("%s : le fichier local ne correspond pas au manifeste", path.name)
            else:
                report.status[source.celex] = "unchanged"
            continue

        url = source_url(source.celex)
        data = fetch(url) if fetch is not None else fetch_http(url, language=source.language)
        sha = _sha256(data)
        if known is not None and known["sha256"] == sha and path.exists():
            report.status[source.celex] = "unchanged"
            continue
        if known is not None and known["sha256"] != sha and not accept_changes:
            report.status[source.celex] = "changed"
            logger.warning(
                "%s : la source a changé depuis le %s (SHA-256 %s… -> %s…) ; copie locale "
                "conservée, relancer avec --accept-changes pour la remplacer",
                source.celex,
                known["downloaded_at"],
                known["sha256"][:12],
                sha[:12],
            )
            continue
        entry = _entry(source, data, now())
        path.write_bytes(data)
        manifest["sources"][source.celex] = entry
        report.status[source.celex] = "new" if known is None else "updated"
        dirty = True
    if dirty:
        _write_manifest(raw_dir, manifest)
    return report


def load_sources(path: Path = CORPUS_CONFIG_PATH) -> list[Source]:
    """Lit la liste des sources dans ``config/corpus.yaml``."""
    config = load_config(path)
    language = config.get("language", "fra")
    return [
        Source(
            celex=str(item["celex"]),
            act=item["act"],
            role=item["role"],
            require_amended_by=tuple(item.get("require_amended_by", ())),
            language=language,
        )
        for item in config["sources"]
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="vérifier sans réseau")
    parser.add_argument(
        "--accept-changes", action="store_true", help="remplacer les sources qui ont changé"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(CORPUS_CONFIG_PATH)
    raw_dir = AI_SYSTEM_ROOT / config["raw_dir"]
    report = sync(load_sources(), raw_dir, accept_changes=args.accept_changes, offline=args.offline)
    for celex, status in report.status.items():
        print(f"{status:>10}  {celex}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
