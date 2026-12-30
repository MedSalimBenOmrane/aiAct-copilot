"""Plafonds et quotas (T-21, décisions du 2026-12-30), vérifiés de façon atomique AVANT toute
génération payante :

- `request_id` déjà vu : refus (409), jamais de seconde génération payante ;
- plafond TOTAL (20 $) qui ne se remet jamais à zéro tout seul : 503 ;
- plafond du jour UTC (2 $) : 429 jusqu'à minuit UTC ;
- par utilisateur : 1 question en cours, 10 questions par jour : 429.

La question réserve son pire cas entier ; à la fin, elle est réglée au coût réel. Une
réservation laissée par un plantage expire après `reservation_ttl_s` et reste comptée au pire
cas (l'argent a pu être dépensé). Port : deux implémentations réelles (mémoire pour le mode
simulé, PostgreSQL pour la production).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol


@dataclass(frozen=True)
class Limits:
    daily_budget_usd: float
    total_budget_usd: float
    user_daily_questions: int
    user_in_progress: int
    reservation_ttl_s: float

    @classmethod
    def from_settings(cls, s: dict) -> Limits:
        return cls(float(s["daily_budget_usd"]), float(s["total_budget_usd"]),
                   int(s["user_daily_questions"]), int(s["user_in_progress"]),
                   float(s["reservation_ttl_s"]))  # fmt: skip


class QuotaRefused(Exception):
    """`kind` : duplicate, total_budget, daily_budget, user_busy, user_daily."""

    def __init__(self, kind: str, retry_after_s: int | None = None) -> None:
        super().__init__(kind)
        self.kind = kind
        self.retry_after_s = retry_after_s


def seconds_to_utc_midnight(now: datetime) -> int:
    nxt = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((nxt - now).total_seconds()))


def decide(*, duplicate: bool, total_usd: float, day_usd: float, user_open: int,
           user_today: int, usd: float, limits: Limits, now: datetime) -> None:  # fmt: skip
    """Règles communes aux deux implémentations, dans l'ordre (lève `QuotaRefused`)."""
    if duplicate:
        raise QuotaRefused("duplicate")
    if total_usd + usd > limits.total_budget_usd + 1e-9:
        raise QuotaRefused("total_budget")
    if day_usd + usd > limits.daily_budget_usd + 1e-9:
        raise QuotaRefused("daily_budget", seconds_to_utc_midnight(now))
    if user_open >= limits.user_in_progress:
        raise QuotaRefused("user_busy", 5)
    if user_today >= limits.user_daily_questions:
        raise QuotaRefused("user_daily", seconds_to_utc_midnight(now))


class QuotaStore(Protocol):
    async def reserve(self, request_id: str, user_hash: str, usd: float, now: datetime) -> None: ...

    async def settle(self, request_id: str, spent_usd: float, status: str) -> None: ...

    async def totals(self, now: datetime) -> dict[str, float]: ...


@dataclass
class _Row:
    user_hash: str
    day: str
    reserved: float
    spent: float | None
    status: str  # reserved | done | cancelled | failed | expired
    expires_at: datetime

    @property
    def counted(self) -> float:
        return self.reserved if self.status == "reserved" else float(self.spent or 0.0)


class MemoryQuotaStore:
    """Mode simulé et tests : même règles, en mémoire (un seul processus)."""

    def __init__(self, limits: Limits) -> None:
        self.limits = limits
        self.rows: dict[str, _Row] = {}
        self._lock = asyncio.Lock()

    def _expire(self, now: datetime) -> None:
        for r in self.rows.values():
            if r.status == "reserved" and r.expires_at < now:
                r.status, r.spent = "expired", r.reserved

    async def reserve(self, request_id: str, user_hash: str, usd: float, now: datetime) -> None:
        async with self._lock:
            self._expire(now)
            day = now.date().isoformat()
            rows = self.rows.values()
            decide(
                duplicate=request_id in self.rows,
                total_usd=sum(r.counted for r in rows),
                day_usd=sum(r.counted for r in rows if r.day == day),
                user_open=sum(r.user_hash == user_hash and r.status == "reserved" for r in rows),
                user_today=sum(r.user_hash == user_hash and r.day == day for r in rows),
                usd=usd, limits=self.limits, now=now,
            )  # fmt: skip
            ttl = timedelta(seconds=self.limits.reservation_ttl_s)
            self.rows[request_id] = _Row(user_hash, day, usd, None, "reserved", now + ttl)

    async def settle(self, request_id: str, spent_usd: float, status: str) -> None:
        async with self._lock:
            r = self.rows[request_id]
            if r.status == "reserved":
                r.spent, r.status = spent_usd, status

    async def totals(self, now: datetime) -> dict[str, float]:
        async with self._lock:
            self._expire(now)
            day = now.date().isoformat()
            return {
                "total_usd": sum(r.counted for r in self.rows.values()),
                "day_usd": sum(r.counted for r in self.rows.values() if r.day == day),
            }


def utcnow() -> datetime:
    return datetime.now(UTC)
