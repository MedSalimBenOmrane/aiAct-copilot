"""Erreurs au format RFC 9457 (`application/problem+json`), sans donnée personnelle."""

from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse

PROBLEMS: dict[str, tuple[int, str]] = {
    "invalid-question": (422, "Requête invalide"),
    "unauthorized": (401, "Clé de service absente ou invalide"),
    "duplicate-request": (409, "request_id déjà utilisé"),
    "rate-limited": (429, "Trop de questions"),
    "budget-exhausted": (429, "Budget épuisé"),
    "article-not-found": (404, "Article introuvable"),
    "timeout": (504, "Durée maximale dépassée"),
    "upstream-unavailable": (503, "Service amont indisponible"),
    "not-ready": (503, "Service pas prêt"),
    "internal": (500, "Erreur interne"),
}


def problem(slug: str, detail: str, *, instance: str | None = None,
            status: int | None = None) -> dict[str, Any]:  # fmt: skip
    default_status, title = PROBLEMS[slug]
    out: dict[str, Any] = {"type": f"urn:aiact:problem:{slug}", "title": title,
                           "status": status or default_status, "detail": detail}  # fmt: skip
    if instance:
        out["instance"] = instance
    return out


def problem_response(slug: str, detail: str, *, instance: str | None = None,
                     status: int | None = None, retry_after: int | None = None,
                     extra: dict[str, Any] | None = None) -> JSONResponse:  # fmt: skip
    body = problem(slug, detail, instance=instance, status=status) | (extra or {})
    headers = {"Retry-After": str(retry_after)} if retry_after else None
    return JSONResponse(body, status_code=body["status"], headers=headers,
                        media_type="application/problem+json")  # fmt: skip
